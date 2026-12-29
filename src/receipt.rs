//! Per-turn receipts: the harness's own account of what a turn did.
//!
//! The model's final prose is a claim; the receipt is what the harness
//! observed — files it saw change, checks that actually ran (and whether they
//! passed), files still pending verification, and token/time usage. It is
//! built incrementally during a turn and rendered once at the end.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use colored::Colorize;
use serde::{Serialize, Serializer};
use similar::{capture_diff_slices_deadline, Algorithm, DiffOp};

/// Width of the receipt's box rules, in characters.
const RULE_WIDTH: usize = 48;
/// Width of the left-hand label column (`unverified` plus two spaces).
const LABEL_WIDTH: usize = 12;
/// Longest check command shown before truncation.
const MAX_COMMAND_CHARS: usize = 48;
/// Longest unverified reason shown before truncation.
const MAX_REASON_CHARS: usize = 60;
/// Upper bound on time spent diffing one file; past it the diff is approximate.
const DIFF_DEADLINE: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Created,
    Edited,
    Deleted,
    /// Detected via the harness's source-hash snapshot after a bash/git
    /// command, so line counts are unknown.
    Shell,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FileChange {
    /// Relative to the project root.
    #[serde(serialize_with = "serialize_path")]
    pub path: PathBuf,
    pub kind: ChangeKind,
    /// `None` when unknown (e.g. `Shell` changes).
    pub added: Option<usize>,
    pub removed: Option<usize>,
    /// The check that passed on the file's final contents, if any did.
    pub checked_by: Option<CheckKind>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckOrigin {
    /// The harness ran it in the verify gate.
    Gate,
    /// The model called smoke_run/bash itself.
    Model,
}

/// What a check looks at, weakest evidence first. Parsing, compiling, starting
/// and passing tests are very different claims, so the receipt names the one
/// that was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckKind {
    Syntax,
    Compile,
    Run,
    /// A command the user configured; only they know what it proves.
    Custom,
    Test,
}

impl CheckKind {
    /// What can be said of a file once a check of this kind has passed.
    fn proof(self) -> &'static str {
        match self {
            CheckKind::Syntax => "syntax only",
            CheckKind::Compile => "compiled",
            CheckKind::Run => "ran",
            CheckKind::Custom => "your check passed",
            CheckKind::Test => "tests passed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Check {
    pub command: String,
    pub kind: CheckKind,
    pub origin: CheckOrigin,
    pub passed: bool,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptStatus {
    NoChanges,
    Verified,
    Unverified,
    /// The turn ended in an error (iteration cap, provider failure, user declined).
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Unverified {
    #[serde(serialize_with = "serialize_path")]
    pub path: PathBuf,
    pub reason: String,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Receipt {
    pub model: String,
    pub status: ReceiptStatus,
    pub tool_calls: usize,
    pub changes: Vec<FileChange>,
    pub checks: Vec<Check>,
    /// Git commits made during the turn, as `<short hash> <subject>`. A commit of
    /// work that was already there changes no file, so it is not in `changes`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commits: Vec<String>,
    /// Files still pending at turn end, with the harness's reason.
    pub unverified: Vec<Unverified>,
    /// Why some checked files were not covered by a test run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untested: Option<String>,
    /// Suspicious prose claims flagged by the optional Jev claim checker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub claims: Vec<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cached_tokens: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reasoning_tokens: usize,
    /// KV-cache prefix bust reasons observed during this turn, if any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache_busts: Vec<String>,
    /// Output generation throughput in tokens/second across LLM calls in this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    /// Estimated USD cost of this turn when model pricing is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_cost_usd: Option<f64>,
    pub duration_ms: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ReceiptFormat {
    Text,
    Json,
    Off,
}

impl Receipt {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
            status: ReceiptStatus::NoChanges,
            tool_calls: 0,
            changes: Vec::new(),
            checks: Vec::new(),
            commits: Vec::new(),
            unverified: Vec::new(),
            untested: None,
            claims: Vec::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            reasoning_tokens: 0,
            cache_busts: Vec::new(),
            tokens_per_sec: None,
            estimated_cost_usd: None,
            duration_ms: 0,
        }
    }

    /// Record a file change, merging with an earlier entry for the same path.
    ///
    /// Counts are summed (and become unknown if either side is unknown). Kind
    /// rules: anything followed by `Deleted` is `Deleted`; `Created` followed by
    /// an edit stays `Created`; `Deleted` followed by a re-create/edit is an
    /// `Edited` (the file existed before and after); otherwise a `Shell` on
    /// either side makes it `Shell`, since its counts are no longer known.
    pub fn record_change(&mut self, change: FileChange) {
        let Some(existing) = self.changes.iter_mut().find(|c| c.path == change.path) else {
            self.changes.push(change);
            return;
        };
        use ChangeKind::*;
        let kind = match (&existing.kind, &change.kind) {
            (_, Deleted) => Deleted,
            (Created, _) => Created,
            (Deleted, Shell) => Shell,
            (Deleted, _) => Edited,
            (Shell, _) | (_, Shell) => Shell,
            _ => Edited,
        };
        existing.kind = kind;
        existing.checked_by = None; // that check saw the earlier contents
        existing.added = sum_opt(existing.added, change.added);
        existing.removed = sum_opt(existing.removed, change.removed);
    }

    pub fn record_check(&mut self, check: Check) {
        self.checks.push(check);
    }

    /// Note that a check of this kind passed on `path` as it now stands.
    pub fn record_proof(&mut self, path: &Path, kind: CheckKind) {
        if let Some(change) = self.changes.iter_mut().find(|c| c.path == path) {
            change.checked_by = Some(kind);
        }
    }

    #[cfg(test)]
    pub fn add_usage(&mut self, prompt: usize, completion: usize) {
        self.add_usage_details(prompt, completion, 0, 0);
    }

    pub fn add_usage_details(
        &mut self,
        prompt: usize,
        completion: usize,
        cached: usize,
        reasoning: usize,
    ) {
        self.prompt_tokens += prompt;
        self.completion_tokens += completion;
        self.cached_tokens += cached;
        self.reasoning_tokens += reasoning;
    }

    pub fn bump_tool_calls(&mut self) {
        self.tool_calls += 1;
    }

    /// Close the receipt: store the still-pending files and derive the status.
    pub fn finish(&mut self, unverified: Vec<Unverified>, failed: bool, duration_ms: u64) {
        self.unverified = unverified;
        self.duration_ms = duration_ms;
        self.status = if failed {
            ReceiptStatus::Failed
        } else if !self.unverified.is_empty() {
            ReceiptStatus::Unverified
        } else if self.changes.is_empty() {
            ReceiptStatus::NoChanges
        } else {
            ReceiptStatus::Verified
        };
    }

    /// `(covered, total)`: total is the number of changed files; covered
    /// excludes changed files that are still unverified.
    pub fn verified_counts(&self) -> (usize, usize) {
        let total = self.changes.len();
        let pending = self
            .changes
            .iter()
            .filter(|c| self.unverified.iter().any(|u| u.path == c.path))
            .count();
        (total - pending, total)
    }

    /// What the covered files' checks showed, strongest first: `tests passed`,
    /// or `tests passed: 2, syntax only: 1 (no tests found)` when they differ.
    fn proof_summary(&self) -> String {
        let mut counts: Vec<(Option<CheckKind>, usize)> = Vec::new();
        for change in &self.changes {
            if self.unverified.iter().any(|u| u.path == change.path) {
                continue;
            }
            match counts.iter_mut().find(|(kind, _)| *kind == change.checked_by) {
                Some((_, n)) => *n += 1,
                None => counts.push((change.checked_by, 1)),
            }
        }
        counts.sort_by(|a, b| b.0.cmp(&a.0));
        let label = |kind: Option<CheckKind>| kind.map_or("no check needed", CheckKind::proof);
        let mut summary = match counts.as_slice() {
            [(kind, _)] => label(*kind).to_string(),
            many => many
                .iter()
                .map(|(kind, n)| format!("{}: {n}", label(*kind)))
                .collect::<Vec<_>>()
                .join(", "),
        };
        let untested = counts.iter().any(|(kind, _)| kind.is_some_and(|k| k < CheckKind::Custom));
        if let Some(why) = self.untested.as_ref().filter(|_| untested) {
            summary.push_str(&format!(" ({why})"));
        }
        summary
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut value = serde_json::to_value(self).expect("receipt serializes to JSON");
        let (covered, total) = self.verified_counts();
        value["verified"] = serde_json::json!({ "covered": covered, "total": total });
        value
    }

    pub fn render_text(&self, color: bool) -> String {
        let failed = self.status == ReceiptStatus::Failed;
        if self.changes.is_empty()
            && self.checks.is_empty()
            && self.commits.is_empty()
            && self.unverified.is_empty()
            && self.claims.is_empty()
            && self.cache_busts.is_empty()
        {
            return self.render_compact(color, failed);
        }

        let mut rows: Vec<String> = Vec::new();

        // Column 2 (paths / commands) is shared by every row kind.
        let commands: Vec<String> = self
            .checks
            .iter()
            .map(|c| truncate_one_line(&c.command, MAX_COMMAND_CHARS))
            .collect();
        let col2 = self
            .changes
            .iter()
            .map(|c| display_path(&c.path).chars().count())
            .chain(commands.iter().map(|c| c.chars().count()))
            .chain(self.unverified.iter().map(|u| display_path(&u.path).chars().count()))
            .max()
            .unwrap_or(0);

        // changed rows: "+A −R" with A right-aligned and R left-aligned.
        let add_w = self
            .changes
            .iter()
            .filter_map(|c| c.added.map(|a| format!("+{a}").len()))
            .max()
            .unwrap_or(0);
        let rem_w = self
            .changes
            .iter()
            .filter_map(|c| c.removed.map(|r| format!("−{r}").chars().count()))
            .max()
            .unwrap_or(0);
        let counts_w = if add_w + rem_w > 0 { add_w + 1 + rem_w } else { 1 };
        for change in &self.changes {
            let counts = match (change.added, change.removed) {
                (Some(a), Some(r)) => format!(
                    "{}{} {}",
                    " ".repeat(add_w.saturating_sub(format!("+{a}").len())),
                    format!("+{a}"),
                    pad(&format!("−{r}"), rem_w)
                ),
                _ => center("~", counts_w),
            };
            let annotation = match change.kind {
                ChangeKind::Edited => "",
                ChangeKind::Created => "(created)",
                ChangeKind::Deleted => "(deleted)",
                ChangeKind::Shell => "(shell)",
            };
            let mut row = format!(
                "  {}{}  {}",
                pad("changed", LABEL_WIDTH),
                pad(&display_path(&change.path), col2),
                pad(&counts, counts_w)
            );
            if !annotation.is_empty() {
                row.push_str("   ");
                row.push_str(annotation);
            }
            rows.push(row.trim_end().to_string());
        }

        // checked rows.
        let durations: Vec<String> = self.checks.iter().map(|c| format_duration(c.duration_ms)).collect();
        let dur_w = durations.iter().map(|d| d.chars().count()).max().unwrap_or(0);
        for ((check, command), duration) in self.checks.iter().zip(&commands).zip(&durations) {
            let verdict = if check.passed { "ok" } else { "FAIL" };
            let lead = format!("  {}{}  ", pad("checked", LABEL_WIDTH), pad(command, col2));
            let tail = format!("   {}", pad_left(duration, dur_w));
            let model = if check.origin == CheckOrigin::Model { "   (model)" } else { "" };
            let verdict = pad(verdict, 4);
            let verdict = match (color, check.passed) {
                (false, _) => verdict,
                (true, true) => verdict.green().to_string(),
                (true, false) => verdict.red().bold().to_string(),
            };
            rows.push(format!("{lead}{verdict}{tail}{model}"));
        }

        for commit in &self.commits {
            rows.push(format!(
                "  {}{}",
                pad("committed", LABEL_WIDTH),
                truncate_one_line(commit, MAX_REASON_CHARS)
            ));
        }

        // unverified rows.
        for item in &self.unverified {
            let row = format!(
                "  {}{}  {}",
                pad("unverified", LABEL_WIDTH),
                pad(&display_path(&item.path), col2),
                truncate_one_line(&item.reason, MAX_REASON_CHARS)
            )
            .trim_end()
            .to_string();
            rows.push(if color { row.yellow().to_string() } else { row });
        }

        // claim rows (from optional judge claim checker).
        for claim in &self.claims {
            let row = format!(
                "  {}{}",
                pad("claim", LABEL_WIDTH),
                truncate_one_line(claim, MAX_REASON_CHARS)
            )
            .trim_end()
            .to_string();
            rows.push(if color { row.yellow().to_string() } else { row });
        }

        if !self.changes.is_empty() {
            let (covered, total) = self.verified_counts();
            let mut row = format!("  {}{covered}/{total} files", pad("verified", LABEL_WIDTH));
            if covered > 0 {
                row.push_str(&format!(" · {}", self.proof_summary()));
            }
            rows.push(if color { row.bold().to_string() } else { row });
        }

        let mut row = format!(
            "  {}{} · {} · {}",
            pad("tokens", LABEL_WIDTH),
            self.usage_summary(),
            self.model,
            format_duration(self.duration_ms)
        );
        if let Some(tps) = self.tokens_per_sec.filter(|v| v.is_finite() && *v > 0.0) {
            row.push_str(&format!(" · {:.1} tok/s", tps));
        }
        if let Some(cost) = self.estimated_cost_usd.filter(|v| v.is_finite() && *v > 0.0) {
            row.push_str(&format!(" · ~{}", crate::catalog::format_cost_usd(cost)));
        }
        rows.push(row);

        if !self.cache_busts.is_empty() {
            let row = format!(
                "  {}{} ({})",
                pad("cache", LABEL_WIDTH),
                plural(self.cache_busts.len(), "bust", "busts"),
                self.cache_busts.join("; ")
            );
            rows.push(if color { row.dimmed().to_string() } else { row });
        }

        let title = if failed { "── receipt (turn failed) " } else { "── receipt " };
        let header_fill = "─".repeat(RULE_WIDTH.saturating_sub(title.chars().count()));
        let footer = "─".repeat(RULE_WIDTH);

        let mut out = String::new();
        if color {
            if failed {
                out.push_str(&format!(
                    "{}{}{}",
                    "── receipt ".dimmed(),
                    "(turn failed)".red().bold(),
                    format!(" {header_fill}").dimmed()
                ));
            } else {
                out.push_str(&format!("{title}{header_fill}").dimmed().to_string());
            }
        } else {
            out.push_str(title);
            out.push_str(&header_fill);
        }
        out.push('\n');
        for row in rows {
            out.push_str(&row);
            out.push('\n');
        }
        out.push_str(&if color { footer.dimmed().to_string() } else { footer });
        out
    }

    fn render_compact(&self, color: bool, failed: bool) -> String {
        let state = if failed { "turn failed" } else { "no changes" };
        let tool_calls = plural(self.tool_calls, "tool call", "tool calls");
        let mut body = format!(
            "{state} · {tool_calls} · {} / {} out · {}",
            self.prompt_summary(),
            thousands(self.completion_tokens),
            format_duration(self.duration_ms)
        );
        if let Some(tps) = self.tokens_per_sec.filter(|v| v.is_finite() && *v > 0.0) {
            body.push_str(&format!(" · {:.1} tok/s", tps));
        }
        if let Some(cost) = self.estimated_cost_usd.filter(|v| v.is_finite() && *v > 0.0) {
            body.push_str(&format!(" · ~{}", crate::catalog::format_cost_usd(cost)));
        }
        if !color {
            return format!("── receipt · {body} ──");
        }
        let body = if failed { body.red().to_string() } else { body };
        format!("{}{}{}", "── receipt · ".dimmed(), body, " ──".dimmed())
    }

    fn prompt_summary(&self) -> String {
        if self.cached_tokens > 0 && self.prompt_tokens > 0 {
            let pct = ((self.cached_tokens as f64 / self.prompt_tokens as f64) * 100.0)
                .min(100.0)
                .round() as usize;
            format!(
                "{} in ({} cached, {}%)",
                thousands(self.prompt_tokens),
                thousands(self.cached_tokens),
                pct
            )
        } else if self.cached_tokens > 0 {
            format!(
                "{} in ({} cached)",
                thousands(self.prompt_tokens),
                thousands(self.cached_tokens)
            )
        } else {
            format!("{} in", thousands(self.prompt_tokens))
        }
    }

    /// `8,412 in / 391 out · 3 tool calls` (or with `(N cached)` when > 0)
    fn usage_summary(&self) -> String {
        format!(
            "{} / {} out · {}",
            self.prompt_summary(),
            thousands(self.completion_tokens),
            plural(self.tool_calls, "tool call", "tool calls")
        )
    }
}

/// Line-level `(added, removed)` counts between two optional file contents
/// (`None` = file absent), using a Myers diff so moved blocks count as
/// removed + added rather than cancelling out. A missing trailing newline does
/// not by itself count as a changed line, and `\r\n` is treated like `\n`.
pub fn diffstat(before: Option<&str>, after: Option<&str>) -> (usize, usize) {
    let old: Vec<&str> = before.map(|s| s.lines().collect()).unwrap_or_default();
    let new: Vec<&str> = after.map(|s| s.lines().collect()).unwrap_or_default();
    if old.is_empty() || new.is_empty() {
        return (new.len(), old.len());
    }
    let deadline = Some(Instant::now() + DIFF_DEADLINE);
    let ops = capture_diff_slices_deadline(Algorithm::Myers, &old, &new, deadline);
    ops.iter().fold((0, 0), |(added, removed), op| match *op {
        DiffOp::Equal { .. } => (added, removed),
        DiffOp::Delete { old_len, .. } => (added, removed + old_len),
        DiffOp::Insert { new_len, .. } => (added + new_len, removed),
        DiffOp::Replace { old_len, new_len, .. } => (added + new_len, removed + old_len),
    })
}

fn sum_opt(a: Option<usize>, b: Option<usize>) -> Option<usize> {
    Some(a? + b?)
}

fn display_path(path: &Path) -> String {
    let s = path.to_string_lossy();
    if cfg!(windows) {
        s.replace('\\', "/")
    } else {
        s.into_owned()
    }
}

fn serialize_path<S: Serializer>(path: &Path, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&display_path(path))
}

/// Left-align `s` in `width` display characters.
fn pad(s: &str, width: usize) -> String {
    let n = s.chars().count();
    format!("{s}{}", " ".repeat(width.saturating_sub(n)))
}

/// Right-align `s` in `width` display characters.
fn pad_left(s: &str, width: usize) -> String {
    let n = s.chars().count();
    format!("{}{s}", " ".repeat(width.saturating_sub(n)))
}

fn center(s: &str, width: usize) -> String {
    let n = s.chars().count();
    let left = width.saturating_sub(n) / 2;
    pad(&format!("{}{s}", " ".repeat(left)), width)
}

/// First line of `s`, cut to `max` characters with a trailing ellipsis.
fn truncate_one_line(s: &str, max: usize) -> String {
    let first = s.trim().lines().next().unwrap_or("").trim_end();
    let multi_line = s.trim().lines().nth(1).is_some();
    let len = first.chars().count();
    if len > max || (multi_line && len + 2 > max) {
        let cut: String = first.chars().take(max.saturating_sub(1)).collect();
        format!("{}…", cut.trim_end())
    } else if multi_line {
        format!("{first} …")
    } else {
        first.to_string()
    }
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// `1234567` -> `1,234,567`.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// `0.3s`, `14.2s`, `1m04s`.
fn format_duration(ms: u64) -> String {
    let tenths = (ms + 50) / 100;
    if tenths < 600 {
        return format!("{}.{}s", tenths / 10, tenths % 10);
    }
    let secs = (ms + 500) / 1000;
    format!("{}m{:02}s", secs / 60, secs % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(path: &str, kind: ChangeKind, added: Option<usize>, removed: Option<usize>) -> FileChange {
        FileChange {
            path: PathBuf::from(path),
            kind,
            added,
            removed,
            checked_by: None,
        }
    }

    fn check(command: &str, origin: CheckOrigin, passed: bool, duration_ms: u64) -> Check {
        Check {
            command: command.to_string(),
            kind: if command.contains("test") { CheckKind::Test } else { CheckKind::Run },
            origin,
            passed,
            duration_ms,
        }
    }

    fn sample_receipt() -> Receipt {
        let mut r = Receipt::new("mistral-small-latest");
        r.record_change(change("src/tools/mod.rs", ChangeKind::Edited, Some(14), Some(0)));
        r.record_change(change("src/tools/new_tool.rs", ChangeKind::Created, Some(40), Some(0)));
        r.record_change(change("scripts/run.sh", ChangeKind::Shell, None, None));
        r.record_check(check("cargo test parse_value", CheckOrigin::Gate, true, 2_100));
        r.record_check(check("python3 app.py", CheckOrigin::Model, false, 300));
        r.record_proof(Path::new("src/tools/mod.rs"), CheckKind::Test);
        r.record_proof(Path::new("src/tools/new_tool.rs"), CheckKind::Test);
        r.add_usage(8_000, 300);
        r.add_usage(412, 91);
        for _ in 0..3 {
            r.bump_tool_calls();
        }
        r.finish(
            vec![Unverified {
                path: PathBuf::from("scripts/run.sh"),
                reason: "the last check still failed (SyntaxError: invalid syntax)\nTraceback ...".into(),
            }],
            false,
            14_200,
        );
        r
    }

    fn row<'a>(text: &'a str, label: &str, needle: &str) -> &'a str {
        text.lines()
            .find(|l| l.trim_start().starts_with(label) && l.contains(needle))
            .unwrap_or_else(|| panic!("no `{label}` row containing `{needle}` in:\n{text}"))
    }

    #[test]
    fn diffstat_created_and_deleted_files() {
        assert_eq!(diffstat(None, Some("a\nb\nc\n")), (3, 0));
        assert_eq!(diffstat(Some("a\nb\nc\n"), None), (0, 3));
        assert_eq!(diffstat(None, Some("")), (0, 0));
        assert_eq!(diffstat(None, None), (0, 0));
    }

    #[test]
    fn diffstat_edited_file() {
        assert_eq!(diffstat(Some("a\nb\nc\n"), Some("a\nB\nc\n")), (1, 1));
        assert_eq!(diffstat(Some("a\nc\n"), Some("a\nb\nc\nd\n")), (2, 0));
        assert_eq!(diffstat(Some("a\nb\nc\n"), Some("a\nb\nc\n")), (0, 0));
    }

    #[test]
    fn diffstat_moved_block_counts_both_sides() {
        let before = "one\ntwo\nthree\nfour\nfive\n";
        let after = "four\nfive\none\ntwo\nthree\n";
        // A multiset difference would report (0, 0); a real diff sees the move.
        assert_eq!(diffstat(Some(before), Some(after)), (2, 2));
    }

    #[test]
    fn diffstat_handles_missing_trailing_newline_and_crlf() {
        assert_eq!(diffstat(Some("a\nb"), Some("a\nb\n")), (0, 0));
        assert_eq!(diffstat(Some("a\nb"), Some("a\nb\nc")), (1, 0));
        assert_eq!(diffstat(Some("a\r\nb\r\n"), Some("a\nb\n")), (0, 0));
        assert_eq!(diffstat(None, Some("only line")), (1, 0));
    }

    #[test]
    fn record_change_replaces_same_path_entry() {
        let mut r = Receipt::new("m");
        r.record_change(change("a.rs", ChangeKind::Edited, Some(1), Some(2)));
        r.record_change(change("b.rs", ChangeKind::Edited, Some(1), Some(0)));
        r.record_change(change("a.rs", ChangeKind::Edited, Some(3), Some(1)));
        assert_eq!(r.changes.len(), 2);
        assert_eq!(r.changes[0], change("a.rs", ChangeKind::Edited, Some(4), Some(3)));
    }

    #[test]
    fn record_change_created_then_edited_stays_created() {
        let mut r = Receipt::new("m");
        r.record_change(change("new.rs", ChangeKind::Created, Some(10), Some(0)));
        r.record_change(change("new.rs", ChangeKind::Edited, Some(2), Some(1)));
        assert_eq!(r.changes, vec![change("new.rs", ChangeKind::Created, Some(12), Some(1))]);
    }

    #[test]
    fn record_change_anything_then_deleted_is_deleted() {
        for first in [ChangeKind::Created, ChangeKind::Edited, ChangeKind::Shell] {
            let mut r = Receipt::new("m");
            r.record_change(change("x.rs", first, Some(1), Some(0)));
            r.record_change(change("x.rs", ChangeKind::Deleted, Some(0), Some(5)));
            assert_eq!(r.changes.len(), 1);
            assert_eq!(r.changes[0].kind, ChangeKind::Deleted);
        }
    }

    #[test]
    fn record_change_shell_makes_counts_unknown() {
        let mut r = Receipt::new("m");
        r.record_change(change("s.sh", ChangeKind::Edited, Some(3), Some(1)));
        r.record_change(change("s.sh", ChangeKind::Shell, None, None));
        assert_eq!(r.changes, vec![change("s.sh", ChangeKind::Shell, None, None)]);

        let mut r = Receipt::new("m");
        r.record_change(change("d.rs", ChangeKind::Deleted, Some(0), Some(4)));
        r.record_change(change("d.rs", ChangeKind::Created, Some(2), Some(0)));
        assert_eq!(r.changes, vec![change("d.rs", ChangeKind::Edited, Some(2), Some(4))]);
    }

    #[test]
    fn finish_derives_status() {
        let mut r = Receipt::new("m");
        r.finish(vec![], false, 10);
        assert_eq!(r.status, ReceiptStatus::NoChanges);
        assert_eq!(r.duration_ms, 10);

        r.record_change(change("a.rs", ChangeKind::Edited, Some(1), Some(1)));
        r.finish(vec![], false, 10);
        assert_eq!(r.status, ReceiptStatus::Verified);

        let pending = vec![Unverified { path: "a.rs".into(), reason: "no check ran".into() }];
        r.finish(pending.clone(), false, 10);
        assert_eq!(r.status, ReceiptStatus::Unverified);
        assert_eq!(r.unverified, pending);

        r.finish(pending, true, 10);
        assert_eq!(r.status, ReceiptStatus::Failed);
        let mut empty = Receipt::new("m");
        empty.finish(vec![], true, 10);
        assert_eq!(empty.status, ReceiptStatus::Failed);
    }

    #[test]
    fn finish_with_no_changes_but_pending_unverified_is_unverified() {
        let mut r = Receipt::new("m");
        let pending = vec![Unverified {
            path: PathBuf::from("app.go"),
            reason: "no automatic checker is wired up for the remaining files".into(),
        }];
        r.finish(pending.clone(), false, 250);
        assert_eq!(r.status, ReceiptStatus::Unverified);
        assert_eq!(r.unverified, pending);

        let json = r.to_json();
        assert_eq!(json["status"], "unverified");
        assert_eq!(json["changes"], serde_json::json!([]));
        assert_eq!(json["unverified"][0]["path"], "app.go");

        let text = r.render_text(false);
        assert!(text.starts_with("── receipt ──"), "expected full block:\n{text}");
        let unverified_row = row(&text, "unverified", "app.go");
        assert!(
            unverified_row.contains("no automatic checker is wired up"),
            "{unverified_row}"
        );
        assert!(!text.contains("\n  verified "), "no verified count without changes:\n{text}");

        // Failed still takes precedence over unverified when changes are empty.
        r.finish(pending, true, 250);
        assert_eq!(r.status, ReceiptStatus::Failed);
    }

    #[test]
    fn render_text_full_block() {
        let r = sample_receipt();
        let text = r.render_text(false);
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("── receipt ──"), "{text}");
        assert!(lines.last().unwrap().chars().all(|c| c == '─'));
        assert_eq!(lines[0].chars().count(), RULE_WIDTH);
        assert_eq!(lines.last().unwrap().chars().count(), RULE_WIDTH);
        assert!(!text.contains('\x1b'), "no ANSI codes without color");

        let edited = row(&text, "changed", "src/tools/mod.rs");
        assert!(edited.ends_with("+14 −0"), "{edited}");
        let created = row(&text, "changed", "new_tool.rs");
        assert!(created.contains("+40 −0") && created.ends_with("(created)"), "{created}");
        let shell = row(&text, "changed", "scripts/run.sh");
        assert!(shell.contains('~') && shell.ends_with("(shell)") && !shell.contains('+'), "{shell}");

        let gate = row(&text, "checked", "cargo test parse_value");
        assert!(gate.contains(" ok ") && gate.ends_with("2.1s"), "{gate}");
        let model = row(&text, "checked", "python3 app.py");
        assert!(model.contains("FAIL") && model.contains("0.3s") && model.ends_with("(model)"), "{model}");

        let pending = row(&text, "unverified", "scripts/run.sh");
        assert!(pending.contains("the last check still failed"), "{pending}");
        assert!(!pending.contains("Traceback"), "reason is cut to one line: {pending}");

        assert!(row(&text, "verified", "files").ends_with("2/3 files · tests passed"));
        let tokens = row(&text, "tokens", "in");
        assert!(tokens.contains("8,412 in / 391 out · 3 tool calls · mistral-small-latest · 14.2s"));

        // Path/command column and count column line up across row kinds.
        let col = |line: &str, needle: &str| line.find(needle).unwrap();
        assert_eq!(col(edited, "src/"), col(gate, "cargo"));
        assert_eq!(col(edited, "src/"), col(pending, "scripts"));
        assert_eq!(col(edited, "+14"), col(created, "+40"));
        assert_eq!(col(gate, "ok"), col(model, "FAIL"));
    }

    #[test]
    fn verified_row_says_how_files_were_checked() {
        let summary = |proofs: &[Option<CheckKind>], untested: Option<&str>| {
            let mut r = Receipt::new("m");
            for (i, proof) in proofs.iter().enumerate() {
                let path = format!("f{i}");
                r.record_change(change(&path, ChangeKind::Edited, Some(1), Some(0)));
                if let Some(kind) = proof {
                    r.record_proof(Path::new(&path), *kind);
                }
            }
            r.untested = untested.map(str::to_string);
            r.finish(vec![], false, 0);
            let text = r.render_text(false);
            row(&text, "verified", "files").split_once(" · ").unwrap().1.to_string()
        };
        use CheckKind::*;
        assert_eq!(summary(&[Some(Test)], None), "tests passed");
        assert_eq!(summary(&[Some(Run)], Some("no tests found")), "ran (no tests found)");
        assert_eq!(summary(&[Some(Compile), Some(Compile)], None), "compiled");
        assert_eq!(summary(&[None], None), "no check needed");
        assert_eq!(
            summary(&[Some(Syntax), Some(Test), None, Some(Test)], Some("no tests found")),
            "tests passed: 2, syntax only: 1, no check needed: 1 (no tests found)"
        );
        // The reason belongs to weaker checks; it would mislead beside these.
        assert_eq!(summary(&[Some(Test)], Some("no tests found")), "tests passed");
        assert_eq!(summary(&[Some(Custom)], Some("no tests found")), "your check passed");
    }

    #[test]
    fn editing_a_file_again_discards_its_proof() {
        let mut r = Receipt::new("m");
        r.record_change(change("a.py", ChangeKind::Edited, Some(1), Some(0)));
        r.record_proof(Path::new("a.py"), CheckKind::Test);
        assert_eq!(r.changes[0].checked_by, Some(CheckKind::Test));
        r.record_change(change("a.py", ChangeKind::Edited, Some(1), Some(0)));
        assert_eq!(r.changes[0].checked_by, None);
        r.record_proof(Path::new("elsewhere.py"), CheckKind::Run); // not in this turn: ignored
        assert_eq!(r.changes.len(), 1);
    }

    #[test]
    fn render_text_failed_header_and_color() {
        let mut r = sample_receipt();
        r.finish(vec![], true, 1_000);
        let plain = r.render_text(false);
        assert!(plain.starts_with("── receipt (turn failed) ──"), "{plain}");

        colored::control::set_override(true);
        let colored_text = r.render_text(true);
        colored::control::unset_override();
        assert!(colored_text.contains('\x1b'));
        assert!(colored_text.contains("turn failed"));
        assert!(colored_text.contains("FAIL") && colored_text.contains("ok"));
    }

    #[test]
    fn render_text_compact_when_nothing_happened() {
        let mut r = Receipt::new("mistral-small-latest");
        r.bump_tool_calls();
        r.bump_tool_calls();
        r.add_usage(1_204, 88);
        r.finish(vec![], false, 3_000);
        assert_eq!(
            r.render_text(false),
            "── receipt · no changes · 2 tool calls · 1,204 in / 88 out · 3.0s ──"
        );

        r.finish(vec![], true, 3_000);
        assert!(r.render_text(false).contains("· turn failed ·"));
    }

    #[test]
    fn render_text_checks_without_changes_use_full_block() {
        let mut r = Receipt::new("m");
        r.record_check(check("make test", CheckOrigin::Model, true, 65_000));
        r.finish(vec![], false, 70_000);
        assert_eq!(r.status, ReceiptStatus::NoChanges);
        let text = r.render_text(false);
        assert!(row(&text, "checked", "make test").contains("1m05s"));
        assert!(!text.contains("verified"), "no verified line without changes: {text}");
    }

    #[test]
    fn to_json_shape_and_enum_casing() {
        let r = sample_receipt();
        let json = r.to_json();
        assert_eq!(json["status"], "unverified");
        assert_eq!(json["model"], "mistral-small-latest");
        assert_eq!(json["tool_calls"], 3);
        assert_eq!(json["prompt_tokens"], 8_412);
        assert_eq!(json["completion_tokens"], 391);
        assert_eq!(json["duration_ms"], 14_200);
        assert_eq!(json["changes"][0]["path"], "src/tools/mod.rs");
        assert_eq!(json["changes"][0]["kind"], "edited");
        assert_eq!(json["changes"][1]["kind"], "created");
        assert_eq!(json["changes"][2]["kind"], "shell");
        assert!(json["changes"][2]["added"].is_null());
        assert_eq!(json["checks"][0]["origin"], "gate");
        assert_eq!(json["checks"][1]["origin"], "model");
        assert_eq!(json["checks"][1]["passed"], false);
        assert_eq!(json["unverified"][0]["path"], "scripts/run.sh");
        assert_eq!(json["verified"], serde_json::json!({ "covered": 2, "total": 3 }));

        let mut empty = Receipt::new("m");
        empty.finish(vec![], false, 0);
        assert_eq!(empty.to_json()["status"], "no_changes");
        assert!(empty.to_json().get("cached_tokens").is_none());
        assert!(empty.to_json().get("reasoning_tokens").is_none());
    }

    #[test]
    fn cached_and_reasoning_tokens_in_text_and_json() {
        let mut r = Receipt::new("mistral-small-latest");
        r.add_usage_details(8_000, 300, 3_500, 120);
        r.add_usage_details(412, 91, 500, 30);
        for _ in 0..3 {
            r.bump_tool_calls();
        }
        r.finish(vec![], false, 2_000);

        let compact = r.render_text(false);
        assert_eq!(
            compact,
            "── receipt · no changes · 3 tool calls · 8,412 in (4,000 cached, 48%) / 391 out · 2.0s ──"
        );
        let json = r.to_json();
        assert!(json.get("cache_busts").is_none());
        assert_eq!(json["cached_tokens"], 4_000);
        assert_eq!(json["reasoning_tokens"], 150);

        r.record_change(change("src/lib.rs", ChangeKind::Edited, Some(1), Some(0)));
        r.finish(vec![], false, 2_000);
        let full = r.render_text(false);
        assert!(
            row(&full, "tokens", "in")
                .contains("8,412 in (4,000 cached, 48%) / 391 out · 3 tool calls"),
            "{full}"
        );

        r.cache_busts = vec!["tools_changed (+mcp_foo)".to_string()];
        let bust_full = r.render_text(false);
        assert!(row(&bust_full, "cache", "bust").contains("1 bust (tools_changed (+mcp_foo))"), "{bust_full}");
        assert_eq!(r.to_json()["cache_busts"][0], "tools_changed (+mcp_foo)");

        let mut zero = Receipt::new("mistral-small-latest");
        zero.add_usage_details(100, 20, 0, 0);
        zero.finish(vec![], false, 1_000);
        let zjson = zero.to_json();
        assert!(zjson.get("cached_tokens").is_none());
        assert!(zjson.get("reasoning_tokens").is_none());
        assert!(!zero.render_text(false).contains("cached"));
    }

    #[test]
    fn claims_omitted_when_empty_and_rendered_when_present() {
        let mut empty = Receipt::new("m");
        empty.finish(vec![], false, 100);
        assert!(empty.to_json().get("claims").is_none());
        assert!(empty.render_text(false).starts_with("── receipt · no changes"));

        let mut flagged = Receipt::new("m");
        flagged.claims = vec![
            "claims tests/checks ran — no check observed".to_string(),
            "claims file edits — none observed".to_string(),
        ];
        flagged.finish(vec![], false, 200);
        let json = flagged.to_json();
        assert_eq!(
            json["claims"],
            serde_json::json!([
                "claims tests/checks ran — no check observed",
                "claims file edits — none observed",
            ])
        );
        let plain = flagged.render_text(false);
        assert!(plain.starts_with("── receipt ──"), "{plain}");
        assert!(row(&plain, "claim", "no check observed").contains("claims tests/checks ran"));
        assert!(row(&plain, "claim", "none observed").contains("claims file edits"));

        colored::control::set_override(true);
        let colored_text = flagged.render_text(true);
        colored::control::unset_override();
        assert!(colored_text.contains("\x1b[33m"), "claim rows should be yellow: {colored_text:?}");
    }

    #[test]
    fn formatting_helpers() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_000), "1,000");
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(format_duration(300), "0.3s");
        assert_eq!(format_duration(14_249), "14.2s");
        assert_eq!(format_duration(59_960), "1m00s");
        assert_eq!(format_duration(64_000), "1m04s");
        let long = "x".repeat(100);
        let cut = truncate_one_line(&long, MAX_REASON_CHARS);
        assert_eq!(cut.chars().count(), MAX_REASON_CHARS);
        assert!(cut.ends_with('…'));
        let multi = format!("{}\nsecond line", "y".repeat(59));
        assert!(truncate_one_line(&multi, MAX_REASON_CHARS).chars().count() <= MAX_REASON_CHARS);
        assert_eq!(truncate_one_line("short\nmore", MAX_REASON_CHARS), "short …");
    }

    #[test]
    fn tokens_per_sec_and_estimated_cost_render_when_present_and_omit_when_none() {
        let mut r = Receipt::new("mistral-small-latest");
        r.add_usage_details(10_000, 500, 0, 0);
        r.finish(vec![], false, 2_000);
        assert!(r.to_json().get("tokens_per_sec").is_none());
        assert!(r.to_json().get("estimated_cost_usd").is_none());
        assert!(!r.render_text(false).contains("tok/s"));

        r.tokens_per_sec = Some(48.5);
        r.estimated_cost_usd = Some(0.0042);
        let compact = r.render_text(false);
        assert!(compact.contains("48.5 tok/s"), "{compact}");
        assert!(compact.contains("~$0.0042"), "{compact}");
        let json = r.to_json();
        assert_eq!(json["tokens_per_sec"], 48.5);
        assert_eq!(json["estimated_cost_usd"], 0.0042);

        // Full receipt block also renders tok/s and cost on the tokens row
        r.record_change(change("src/main.rs", ChangeKind::Edited, Some(2), Some(1)));
        r.finish(vec![], false, 2_000);
        let full = r.render_text(false);
        let tok_row = row(&full, "tokens", "mistral-small-latest");
        assert!(tok_row.contains("48.5 tok/s"), "{tok_row}");
        assert!(tok_row.contains("~$0.0042"), "{tok_row}");
    }

    #[test]
    fn render_text_displays_cache_busts_on_read_only_turn() {
        let mut r = Receipt::new("mistral-small-latest");
        r.add_usage_details(4_000, 120, 0, 0);
        r.bump_tool_calls();
        r.cache_busts = vec!["system_prompt_changed".to_string()];
        r.finish(vec![], false, 800);

        let rendered = r.render_text(false);
        assert!(
            row(&rendered, "cache", "bust").contains("1 bust (system_prompt_changed)"),
            "expected cache bust row on read-only receipt, got:\n{rendered}"
        );
    }
}
