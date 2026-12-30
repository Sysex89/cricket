//! Declarative deny-first permission rules and per-session approvals.

use anyhow::{bail, Result};
use log::warn;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};

/// Maximum size in bytes of a permissions JSON file loaded from disk (1 MiB).
const MAX_PERMISSIONS_FILE_BYTES: u64 = 1024 * 1024;

/// Maximum symlink expansions allowed when normalizing a path component-by-component.
const MAX_SYMLINK_EXPANSIONS: usize = 40;

/// Outcome of evaluating a tool call against the active [`PermissionPolicy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Ask,
    Deny(String),
}

/// A parsed permission rule such as `bash`, `bash(cargo test:*)`, or `edit_file(src/**)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionRule {
    pub tool: String,
    pub pattern: Option<String>,
    pub raw: String,
}

impl PermissionRule {
    /// Parse a rule specification.
    ///
    /// Supports bare tool names (`"bash"`, `"*"`) and scoped glob patterns
    /// (`"bash(cargo test*)"`, `"bash(cargo test:*)"`, `"edit_file(src/**)"`,
    /// `"write_file(*.md)"`). A trailing `:*` inside parentheses is normalized
    /// to `*`.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail!("Permission rule cannot be empty");
        }

        let Some(open) = trimmed.find('(') else {
            if trimmed.contains(')') {
                bail!("Malformed permission rule '{}': unmatched ')'", trimmed);
            }
            if trimmed.chars().any(char::is_whitespace) {
                bail!("Malformed permission rule '{}': tool name cannot contain whitespace", trimmed);
            }
            return Ok(Self {
                tool: trimmed.to_string(),
                pattern: None,
                raw: trimmed.to_string(),
            });
        };

        let tool = &trimmed[..open];
        if tool.is_empty() {
            bail!("Malformed permission rule '{}': tool name cannot be empty", trimmed);
        }
        if tool.contains(')') || tool.chars().any(char::is_whitespace) {
            bail!("Malformed permission rule '{}': invalid tool name", trimmed);
        }

        let mut depth = 0usize;
        let mut close_idx = None;
        for (offset, ch) in trimmed[open..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    if depth == 0 {
                        bail!("Malformed permission rule '{}': unmatched ')'", trimmed);
                    }
                    depth -= 1;
                    if depth == 0 {
                        close_idx = Some(open + offset);
                        break;
                    }
                }
                _ => {}
            }
        }

        let Some(close) = close_idx else {
            bail!("Malformed permission rule '{}': unbalanced parentheses", trimmed);
        };
        if close != trimmed.len() - 1 {
            bail!("Malformed permission rule '{}': unexpected text after ')'", trimmed);
        }

        let inner = &trimmed[open + 1..close];
        if inner.is_empty() {
            bail!("Malformed permission rule '{}': pattern cannot be empty", trimmed);
        }

        let pattern = if let Some(prefix) = inner.strip_suffix(":*") {
            format!("{}*", prefix)
        } else {
            inner.to_string()
        };

        Ok(Self {
            tool: tool.to_string(),
            pattern: Some(pattern),
            raw: trimmed.to_string(),
        })
    }

    /// Return whether this rule matches the given tool call.
    pub fn matches(
        &self,
        tool_name: &str,
        args: &HashMap<String, Value>,
        codebase_root: &Path,
    ) -> bool {
        if self.tool != "*" && self.tool != tool_name {
            return false;
        }
        let Some(pattern) = &self.pattern else {
            return true;
        };
        if tool_name == "git_add" {
            return match git_add_targets(args, codebase_root) {
                GitAddTargets::All => glob_match(pattern, "-A", false),
                GitAddTargets::Paths(paths) => {
                    paths.iter().all(|target| glob_match(pattern, target, false))
                }
                GitAddTargets::Invalid => false,
            };
        }
        let Some(target) = primary_target(tool_name, args, codebase_root) else {
            return false;
        };
        glob_match(pattern, &target, is_command_tool(tool_name))
    }

    fn matches_target(&self, tool_name: &str, target: &str) -> bool {
        if self.tool != "*" && self.tool != tool_name {
            return false;
        }
        let Some(pattern) = &self.pattern else {
            return true;
        };
        glob_match(pattern, target, is_command_tool(tool_name))
    }

    fn denies_git_add_target(&self, target: &str, codebase_root: &Path) -> bool {
        if self.tool != "*" && self.tool != "git_add" {
            return false;
        }
        let Some(pattern) = &self.pattern else {
            return true;
        };
        if is_broad_git_add_target(target) {
            return true;
        }
        if glob_match(pattern, target, false) {
            return true;
        }
        let trimmed = target.trim_end_matches('/');
        if !trimmed.is_empty() {
            let dir_prefix = format!("{}/", trimmed);
            if pattern.starts_with(&dir_prefix) {
                return true;
            }
            if pattern.starts_with("**/") {
                let candidate = if Path::new(trimmed).is_absolute() {
                    PathBuf::from(trimmed)
                } else {
                    codebase_root.join(trimmed)
                };
                if std::fs::metadata(&candidate)
                    .map(|m| m.is_dir())
                    .unwrap_or(false)
                {
                    return true;
                }
            }
        }
        false
    }
}

/// Deny-first rule set plus interactive session approvals.
#[derive(Debug, Clone, Default)]
pub struct PermissionPolicy {
    deny: Vec<PermissionRule>,
    allow: Vec<PermissionRule>,
    session_allow_all: bool,
    session_allow_edits: bool,
}

impl PermissionPolicy {
    /// Load global rules from `cricket_home/permissions.json` and repo-scoped
    /// **deny** rules only from `codebase_root/.cricket/permissions.json`.
    ///
    /// Invalid JSON or malformed rule entries log warnings and are skipped.
    /// Any `"allow"` entries in a repository file are ignored with a warning so
    /// an untrusted repo cannot grant itself tool permissions.
    pub fn load_from_disk(cricket_home: &Path, codebase_root: &Path) -> Self {
        let mut policy = Self::default();
        policy.load_file(&cricket_home.join("permissions.json"), true);
        policy.load_file(&codebase_root.join(".cricket").join("permissions.json"), false);
        policy
    }

    fn load_file(&mut self, path: &Path, load_allow: bool) {
        let meta = match std::fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => return,
            Err(err) => {
                warn!("Could not stat permissions file {}: {}", path.display(), err);
                return;
            }
        };

        if meta.file_type().is_symlink() || !meta.is_file() {
            warn!(
                "Ignoring permissions file {}: must be a regular non-symlink file",
                path.display()
            );
            return;
        }
        if meta.len() > MAX_PERMISSIONS_FILE_BYTES {
            warn!(
                "Ignoring permissions file {}: exceeds {} bytes",
                path.display(),
                MAX_PERMISSIONS_FILE_BYTES
            );
            return;
        }

        let file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::NotFound => return,
            Err(err) => {
                warn!("Could not open permissions file {}: {}", path.display(), err);
                return;
            }
        };
        if let Ok(opened_meta) = file.metadata() {
            if !opened_meta.is_file() {
                warn!(
                    "Ignoring permissions file {}: must be a regular file",
                    path.display()
                );
                return;
            }
        }
        let mut buf = Vec::new();
        if let Err(err) = file
            .take(MAX_PERMISSIONS_FILE_BYTES + 1)
            .read_to_end(&mut buf)
        {
            warn!("Could not read permissions file {}: {}", path.display(), err);
            return;
        }
        if buf.len() as u64 > MAX_PERMISSIONS_FILE_BYTES {
            warn!(
                "Ignoring permissions file {}: exceeds {} bytes",
                path.display(),
                MAX_PERMISSIONS_FILE_BYTES
            );
            return;
        }
        let text = match String::from_utf8(buf) {
            Ok(text) => text,
            Err(err) => {
                warn!(
                    "Ignoring non-UTF-8 permissions file {}: {}",
                    path.display(),
                    err
                );
                return;
            }
        };

        let value: Value = match serde_json::from_str(&text) {
            Ok(value) => value,
            Err(err) => {
                warn!("Ignoring invalid JSON in permissions file {}: {}", path.display(), err);
                return;
            }
        };

        let Some(obj) = value.as_object() else {
            warn!("Ignoring permissions file {}: expected a JSON object", path.display());
            return;
        };

        if let Some(allow_val) = obj.get("allow") {
            if load_allow {
                load_rule_array(allow_val, "allow", path, &mut self.allow);
            } else {
                let non_empty = match allow_val {
                    Value::Array(items) => !items.is_empty(),
                    Value::Null => false,
                    _ => true,
                };
                if non_empty {
                    warn!(
                        "Ignoring 'allow' rules in repository permissions file {} (only 'deny' rules are honored from repos)",
                        path.display()
                    );
                }
            }
        }

        if let Some(deny_val) = obj.get("deny") {
            load_rule_array(deny_val, "deny", path, &mut self.deny);
        }
    }

    pub fn add_allow_rule(&mut self, spec: &str) -> Result<()> {
        self.allow.push(PermissionRule::parse(spec)?);
        Ok(())
    }

    pub fn add_deny_rule(&mut self, spec: &str) -> Result<()> {
        self.deny.push(PermissionRule::parse(spec)?);
        Ok(())
    }

    pub fn allow_all_for_session(&mut self) {
        self.session_allow_all = true;
    }

    pub fn allow_edits_for_session(&mut self) {
        self.session_allow_edits = true;
    }

    /// Evaluate a tool call with deny-first precedence.
    ///
    /// For `mcp_call(tool=..., arguments=...)`, both `mcp_call(...)` rules and
    /// direct rules targeting the underlying `mcp__<server>__<tool>` name are
    /// honored with strict deny-first precedence. Symmetrically, direct calls
    /// to `mcp__*` proxy tools are also checked against `mcp_call(...)` rules.
    pub fn evaluate(
        &self,
        tool_name: &str,
        args: &HashMap<String, Value>,
        codebase_root: &Path,
    ) -> Decision {
        if tool_name == "mcp_call" {
            let direct = self.evaluate_single(tool_name, args, codebase_root);
            let target = args
                .get("tool")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(target_tool) = target {
                let inner_args: HashMap<String, Value> = args
                    .get("arguments")
                    .and_then(Value::as_object)
                    .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default();
                let routed = self.evaluate_single(target_tool, &inner_args, codebase_root);
                return match (direct, routed) {
                    (Decision::Deny(rule), _) => Decision::Deny(rule),
                    (_, Decision::Deny(rule)) => Decision::Deny(rule),
                    (Decision::Allow, _) | (_, Decision::Allow) => Decision::Allow,
                    (Decision::Ask, Decision::Ask) => Decision::Ask,
                };
            }
            return direct;
        }
        if tool_name.starts_with("mcp__") {
            let direct = self.evaluate_single(tool_name, args, codebase_root);
            let mut synthetic_args = HashMap::with_capacity(1);
            synthetic_args.insert("tool".to_string(), Value::String(tool_name.to_string()));
            let via_mcp_call = self.evaluate_single("mcp_call", &synthetic_args, codebase_root);
            return match (direct, via_mcp_call) {
                (Decision::Deny(rule), _) => Decision::Deny(rule),
                (_, Decision::Deny(rule)) => Decision::Deny(rule),
                (Decision::Allow, _) | (_, Decision::Allow) => Decision::Allow,
                (Decision::Ask, Decision::Ask) => Decision::Ask,
            };
        }
        if tool_name == "git_add" {
            return self.evaluate_git_add(args, codebase_root);
        }
        self.evaluate_single(tool_name, args, codebase_root)
    }

    fn evaluate_git_add(
        &self,
        args: &HashMap<String, Value>,
        codebase_root: &Path,
    ) -> Decision {
        let targets = match git_add_targets(args, codebase_root) {
            GitAddTargets::All => vec!["-A".to_string()],
            GitAddTargets::Paths(paths) => paths,
            GitAddTargets::Invalid => {
                for rule in &self.deny {
                    if (rule.tool == "*" || rule.tool == "git_add") && rule.pattern.is_none() {
                        return Decision::Deny(rule.raw.clone());
                    }
                }
                if self.session_allow_all {
                    return Decision::Allow;
                }
                for rule in &self.allow {
                    if (rule.tool == "*" || rule.tool == "git_add") && rule.pattern.is_none() {
                        return Decision::Allow;
                    }
                }
                return Decision::Ask;
            }
        };

        for target in &targets {
            for rule in &self.deny {
                if rule.denies_git_add_target(target, codebase_root) {
                    return Decision::Deny(rule.raw.clone());
                }
            }
        }

        if self.session_allow_all {
            return Decision::Allow;
        }

        let all_allowed = targets.iter().all(|target| {
            self.allow
                .iter()
                .any(|rule| rule.matches_target("git_add", target))
        });
        if all_allowed {
            Decision::Allow
        } else {
            Decision::Ask
        }
    }

    fn evaluate_single(
        &self,
        tool_name: &str,
        args: &HashMap<String, Value>,
        codebase_root: &Path,
    ) -> Decision {
        for rule in &self.deny {
            if rule.matches(tool_name, args, codebase_root) {
                return Decision::Deny(rule.raw.clone());
            }
        }
        if self.session_allow_all {
            return Decision::Allow;
        }
        if self.session_allow_edits && matches!(tool_name, "edit_file" | "write_file") {
            return Decision::Allow;
        }
        for rule in &self.allow {
            if rule.matches(tool_name, args, codebase_root) {
                return Decision::Allow;
            }
        }
        Decision::Ask
    }

    /// Render a human-readable summary of active rules and isolation posture for `/permissions`.
    pub fn format_report(
        &self,
        auto_approve: bool,
        confine: bool,
        sandboxed: bool,
        allow_shell: bool,
    ) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        out.push_str("Active Permissions & Isolation:\n");
        let _ = writeln!(out, "  Auto-approve (-y):       {}", if auto_approve { "on" } else { "off" });
        let _ = writeln!(out, "  Session allow all:       {}", if self.session_allow_all { "on" } else { "off" });
        let _ = writeln!(out, "  Session allow edits:     {}", if self.session_allow_edits { "on" } else { "off" });
        let _ = writeln!(out, "  Path confinement:        {}", if confine { "on (--confine)" } else { "off" });
        let _ = writeln!(out, "  OS sandbox (bwrap):      {}", if sandboxed { "on (--sandbox)" } else { "off" });
        let _ = writeln!(out, "  Shell & git tools:       {}", if allow_shell { "enabled" } else { "disabled (--no-shell)" });

        out.push_str("\nDeny rules (always take precedence):\n");
        if self.deny.is_empty() {
            out.push_str("  (none)\n");
        } else {
            for rule in &self.deny {
                let _ = writeln!(out, "  - {}", rule.raw);
            }
        }

        out.push_str("\nAllow rules:\n");
        if self.allow.is_empty() {
            out.push_str("  (none)\n");
        } else {
            for rule in &self.allow {
                let _ = writeln!(out, "  - {}", rule.raw);
            }
        }

        out.trim_end().to_string()
    }
}

fn load_rule_array(value: &Value, field: &str, path: &Path, out: &mut Vec<PermissionRule>) {
    let Some(items) = value.as_array() else {
        warn!(
            "Ignoring '{}' in permissions file {}: expected an array of strings",
            field,
            path.display()
        );
        return;
    };
    for (idx, item) in items.iter().enumerate() {
        let Some(spec) = item.as_str() else {
            warn!(
                "Ignoring non-string {}[{}] in permissions file {}",
                field,
                idx,
                path.display()
            );
            continue;
        };
        match PermissionRule::parse(spec) {
            Ok(rule) => out.push(rule),
            Err(err) => {
                warn!(
                    "Ignoring invalid {}[{}] in permissions file {}: {}",
                    field,
                    idx,
                    path.display(),
                    err
                );
            }
        }
    }
}

fn is_command_tool(tool_name: &str) -> bool {
    matches!(tool_name, "bash" | "smoke_run" | "git" | "git_commit")
}

/// Extract the primary target string matched by a rule's glob pattern.
pub fn primary_target(
    tool_name: &str,
    args: &HashMap<String, Value>,
    codebase_root: &Path,
) -> Option<String> {
    match tool_name {
        "bash" | "smoke_run" | "git" => args.get("command")?.as_str().map(str::to_string),
        "read_file" | "write_file" | "edit_file" | "delete_file" | "list_files" | "grep" => args
            .get("path")?
            .as_str()
            .map(|p| normalize_target_path(p, codebase_root)),
        "repo_map" | "find_symbol" => {
            let raw = match args.get("path") {
                Some(v) => v.as_str()?,
                None => ".",
            };
            Some(normalize_target_path(raw, codebase_root))
        }
        "git_add" => match git_add_targets(args, codebase_root) {
            GitAddTargets::All => Some("-A".to_string()),
            GitAddTargets::Paths(mut paths) => {
                if paths.len() == 1 {
                    paths.pop()
                } else {
                    Some(paths.join(" "))
                }
            }
            GitAddTargets::Invalid => None,
        },
        "git_commit" => args.get("message")?.as_str().map(str::to_string),
        "mcp_call" => args
            .get("tool")?
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        _ => None,
    }
}

#[derive(Debug, Clone)]
enum PendingComp {
    Prefix(OsString),
    RootDir,
    CurDir,
    ParentDir,
    Normal(OsString),
}

impl PendingComp {
    fn from_component(comp: Component<'_>) -> Self {
        match comp {
            Component::Prefix(p) => Self::Prefix(p.as_os_str().to_os_string()),
            Component::RootDir => Self::RootDir,
            Component::CurDir => Self::CurDir,
            Component::ParentDir => Self::ParentDir,
            Component::Normal(s) => Self::Normal(s.to_os_string()),
        }
    }
}

/// Resolve paths component-by-component following symlinks (including
/// intermediate symlinks followed by `..` and dangling terminal symlinks) with
/// loop protection, matching OS kernel resolution for missing targets.
pub(crate) fn canonical_or_normalized(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let start = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        return lexical_normalize(path);
    };

    let mut queue: VecDeque<PendingComp> = start
        .components()
        .map(PendingComp::from_component)
        .collect();
    let mut resolved = PathBuf::new();
    let mut symlinks_followed = 0usize;

    while let Some(comp) = queue.pop_front() {
        match comp {
            PendingComp::Prefix(p) => resolved.push(p),
            PendingComp::RootDir => resolved.push(Component::RootDir.as_os_str()),
            PendingComp::CurDir => {}
            PendingComp::ParentDir => {
                if matches!(resolved.components().next_back(), Some(Component::Normal(_))) {
                    resolved.pop();
                } else if !resolved.is_absolute()
                    && !matches!(
                        resolved.components().next_back(),
                        Some(Component::RootDir | Component::Prefix(_))
                    )
                {
                    resolved.push(Component::ParentDir.as_os_str());
                }
            }
            PendingComp::Normal(name) => {
                resolved.push(&name);
                if let Ok(meta) = std::fs::symlink_metadata(&resolved) {
                    if meta.file_type().is_symlink() && symlinks_followed < MAX_SYMLINK_EXPANSIONS {
                        if let Ok(target) = std::fs::read_link(&resolved) {
                            symlinks_followed += 1;
                            resolved.pop();
                            if target.is_absolute() {
                                resolved.clear();
                            }
                            let target_comps: Vec<PendingComp> = target
                                .components()
                                .map(PendingComp::from_component)
                                .collect();
                            for tc in target_comps.into_iter().rev() {
                                queue.push_front(tc);
                            }
                        }
                    }
                }
            }
        }
    }

    if resolved.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        resolved
    }
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(
                    out.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                        out.pop();
                    } else if !out.is_absolute() {
                        out.push(comp.as_os_str());
                    }
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

enum GitAddTargets {
    All,
    Paths(Vec<String>),
    Invalid,
}

fn is_broad_git_add_target(target: &str) -> bool {
    target == "."
        || target == "-A"
        || target == "*"
        || target == "**"
        || target.starts_with(':')
}

fn git_add_targets(args: &HashMap<String, Value>, codebase_root: &Path) -> GitAddTargets {
    if args.get("all").and_then(|v| v.as_bool()).unwrap_or(false) {
        return GitAddTargets::All;
    }
    let Some(files) = args.get("files").and_then(|v| v.as_str()) else {
        return GitAddTargets::Invalid;
    };
    let Ok(words) = crate::tools::git_tools::parse_git_words(files) else {
        return GitAddTargets::Invalid;
    };
    if words.is_empty() {
        return GitAddTargets::Invalid;
    }
    let base_dir = match args
        .get("cwd")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        Some(dir) => {
            let p = Path::new(dir);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                codebase_root.join(p)
            }
        }
        None => codebase_root.to_path_buf(),
    };
    let normalized = words
        .into_iter()
        .map(|w| {
            if w.starts_with(':') {
                w
            } else {
                normalize_target_path_from(&w, &base_dir, codebase_root)
            }
        })
        .collect();
    GitAddTargets::Paths(normalized)
}

fn normalize_target_path(raw: &str, codebase_root: &Path) -> String {
    normalize_target_path_from(raw, codebase_root, codebase_root)
}

fn normalize_target_path_from(raw: &str, base_dir: &Path, codebase_root: &Path) -> String {
    let raw_path = Path::new(raw);
    let joined = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        base_dir.join(raw_path)
    };
    let canon_root = canonical_or_normalized(codebase_root);
    let resolved = canonical_or_normalized(&joined);
    match resolved.strip_prefix(&canon_root) {
        Ok(rel) if rel.as_os_str().is_empty() => ".".to_string(),
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => resolved.to_string_lossy().replace('\\', "/"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobToken {
    Literal(char),
    AnyChar,
    Star,
    DoubleStar,
    DoubleStarSlash,
}

fn tokenize_glob(pattern: &str, cross_slash: bool) -> Vec<GlobToken> {
    let mut tokens = Vec::new();
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '*' => {
                let mut is_double = false;
                while chars.peek() == Some(&'*') {
                    chars.next();
                    is_double = true;
                }
                if cross_slash {
                    tokens.push(GlobToken::DoubleStar);
                } else if is_double {
                    let at_segment_boundary = matches!(
                        tokens.last(),
                        None | Some(GlobToken::Literal('/')) | Some(GlobToken::DoubleStarSlash)
                    );
                    if at_segment_boundary && chars.peek() == Some(&'/') {
                        chars.next();
                        tokens.push(GlobToken::DoubleStarSlash);
                    } else {
                        tokens.push(GlobToken::DoubleStar);
                    }
                } else {
                    tokens.push(GlobToken::Star);
                }
            }
            '?' => tokens.push(GlobToken::AnyChar),
            other => tokens.push(GlobToken::Literal(other)),
        }
    }
    tokens
}

/// Iterative, non-backtracking O(P * T) glob matcher supporting `*`, `**`, and `?`.
///
/// When `cross_slash` is true (commands and commit messages), `*` and `?` match
/// any character including `/`. When false (paths), `*` and `?` do not cross
/// `/`, `**` matches across `/`, and `**/` matches zero or more directory
/// segments.
pub(crate) fn glob_match(pattern: &str, target: &str, cross_slash: bool) -> bool {
    let tokens = tokenize_glob(pattern, cross_slash);
    let target_chars: Vec<char> = target.chars().collect();
    let n = target_chars.len();

    let mut dp = vec![false; n + 1];
    let mut next = vec![false; n + 1];
    dp[0] = true;

    for token in tokens {
        next.fill(false);
        match token {
            GlobToken::Literal(ch) => {
                for j in 1..=n {
                    if dp[j - 1] && target_chars[j - 1] == ch {
                        next[j] = true;
                    }
                }
            }
            GlobToken::AnyChar => {
                for j in 1..=n {
                    if dp[j - 1] && (cross_slash || target_chars[j - 1] != '/') {
                        next[j] = true;
                    }
                }
            }
            GlobToken::Star => {
                let mut active = false;
                for j in 0..=n {
                    if dp[j] {
                        active = true;
                    } else if j > 0 && target_chars[j - 1] == '/' {
                        active = false;
                    }
                    next[j] = active;
                }
            }
            GlobToken::DoubleStar => {
                let mut active = false;
                for j in 0..=n {
                    if dp[j] {
                        active = true;
                    }
                    next[j] = active;
                }
            }
            GlobToken::DoubleStarSlash => {
                let mut seen_true = false;
                for j in 0..=n {
                    if dp[j] {
                        seen_true = true;
                    }
                    if dp[j] || (seen_true && j > 0 && target_chars[j - 1] == '/') {
                        next[j] = true;
                    }
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }

    dp[n]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args_map(pairs: &[(&str, Value)]) -> HashMap<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect()
    }

    #[test]
    fn parse_valid_and_invalid_rules() {
        assert_eq!(
            PermissionRule::parse("bash").unwrap(),
            PermissionRule {
                tool: "bash".into(),
                pattern: None,
                raw: "bash".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("bash(cargo test*)").unwrap(),
            PermissionRule {
                tool: "bash".into(),
                pattern: Some("cargo test*".into()),
                raw: "bash(cargo test*)".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("bash(cargo test:*)").unwrap(),
            PermissionRule {
                tool: "bash".into(),
                pattern: Some("cargo test*".into()),
                raw: "bash(cargo test:*)".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("edit_file(src/**)").unwrap(),
            PermissionRule {
                tool: "edit_file".into(),
                pattern: Some("src/**".into()),
                raw: "edit_file(src/**)".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("write_file(*.md)").unwrap(),
            PermissionRule {
                tool: "write_file".into(),
                pattern: Some("*.md".into()),
                raw: "write_file(*.md)".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("git(status*)").unwrap(),
            PermissionRule {
                tool: "git".into(),
                pattern: Some("status*".into()),
                raw: "git(status*)".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("*").unwrap(),
            PermissionRule {
                tool: "*".into(),
                pattern: None,
                raw: "*".into(),
            }
        );
        assert_eq!(
            PermissionRule::parse("bash(echo (hi))").unwrap().pattern.as_deref(),
            Some("echo (hi)")
        );

        for bad in [
            "",
            "   ",
            "()",
            "(cargo test)",
            "bash()",
            "bash(cargo test",
            "bash)cargo(",
            "bash(a))",
            "bash(a)(b)",
            "bash(a)extra",
            "bash (cargo)",
            "two words",
        ] {
            assert!(PermissionRule::parse(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn glob_matching_for_commands_and_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        let cmd_prefix = PermissionRule::parse("bash(cargo test:*)").unwrap();
        assert!(cmd_prefix.matches("bash", &args_map(&[("command", json!("cargo test"))]), &root));
        assert!(cmd_prefix.matches("bash", &args_map(&[("command", json!("cargo test --lib"))]), &root));
        assert!(cmd_prefix.matches("bash", &args_map(&[("command", json!("cargo test path/to/mod"))]), &root));
        assert!(!cmd_prefix.matches("bash", &args_map(&[("command", json!("cargo build"))]), &root));
        assert!(!cmd_prefix.matches("smoke_run", &args_map(&[("command", json!("cargo test"))]), &root));

        let cmd_star = PermissionRule::parse("bash(cargo test*)").unwrap();
        assert!(cmd_star.matches("bash", &args_map(&[("command", json!("cargo test -- --nocapture"))]), &root));
        assert!(!cmd_star.matches("Bash", &args_map(&[("command", json!("cargo test"))]), &root));

        let edit_src = PermissionRule::parse("edit_file(src/**)").unwrap();
        assert!(edit_src.matches("edit_file", &args_map(&[("path", json!("src/a/b.rs"))]), &root));
        assert!(edit_src.matches("edit_file", &args_map(&[("path", json!("src/main.rs"))]), &root));
        assert!(edit_src.matches(
            "edit_file",
            &args_map(&[("path", json!(root.join("src/sub/mod.rs").to_string_lossy()))]),
            &root
        ));
        assert!(!edit_src.matches("edit_file", &args_map(&[("path", json!("src2/main.rs"))]), &root));
        assert!(!edit_src.matches("edit_file", &args_map(&[("path", json!("src/../README.md"))]), &root));

        let root_md = PermissionRule::parse("write_file(*.md)").unwrap();
        assert!(root_md.matches("write_file", &args_map(&[("path", json!("README.md"))]), &root));
        assert!(root_md.matches("write_file", &args_map(&[("path", json!("./README.md"))]), &root));
        assert!(!root_md.matches("write_file", &args_map(&[("path", json!("src/README.md"))]), &root));

        let any_md = PermissionRule::parse("write_file(**/*.md)").unwrap();
        assert!(any_md.matches("write_file", &args_map(&[("path", json!("README.md"))]), &root));
        assert!(any_md.matches("write_file", &args_map(&[("path", json!("src/README.md"))]), &root));
        assert!(any_md.matches("write_file", &args_map(&[("path", json!("a/b/c.md"))]), &root));

        let single_dir_rs = PermissionRule::parse("read_file(src/*.rs)").unwrap();
        assert!(single_dir_rs.matches("read_file", &args_map(&[("path", json!("src/main.rs"))]), &root));
        assert!(!single_dir_rs.matches("read_file", &args_map(&[("path", json!("src/a/b.rs"))]), &root));

        let wildcard_tool = PermissionRule::parse("*").unwrap();
        assert!(wildcard_tool.matches("bash", &args_map(&[]), &root));
        assert!(wildcard_tool.matches("search_docs", &args_map(&[]), &root));

        let patterned_unknown = PermissionRule::parse("search_docs(sdl*)").unwrap();
        assert!(!patterned_unknown.matches("search_docs", &args_map(&[("query", json!("sdl"))]), &root));

        let git_add_all = PermissionRule::parse("git_add(-A)").unwrap();
        assert!(git_add_all.matches("git_add", &args_map(&[("all", json!(true))]), &root));
        assert!(!git_add_all.matches("git_add", &args_map(&[("files", json!("src/main.rs"))]), &root));

        let git_commit_msg = PermissionRule::parse("git_commit(wip*)").unwrap();
        assert!(git_commit_msg.matches("git_commit", &args_map(&[("message", json!("wip: test"))]), &root));
        assert!(!git_commit_msg.matches("git_commit", &args_map(&[("message", json!("fix: bug"))]), &root));
    }

    #[test]
    fn glob_matcher_handles_question_mark_and_avoids_backtracking() {
        assert!(glob_match("src/?.rs", "src/a.rs", false));
        assert!(!glob_match("src/?.rs", "src/ab.rs", false));
        assert!(!glob_match("src/a?b", "src/a/b", false));
        assert!(glob_match("a?b", "a/b", true));

        let pathological_pattern = "a*a*a*a*a*a*a*a*a*a*b";
        let pathological_target = "a".repeat(200);
        assert!(!glob_match(pathological_pattern, &pathological_target, true));
        assert!(!glob_match(pathological_pattern, &pathological_target, false));
    }

    #[test]
    fn double_star_slash_only_matches_zero_chars_at_segment_boundary() {
        // Not at start or after `/`: `**/` must still require a literal `/`.
        assert!(glob_match("src**/main.rs", "src/main.rs", false));
        assert!(glob_match("src**/main.rs", "src/a/main.rs", false));
        assert!(glob_match("src**/main.rs", "srcfoo/main.rs", false));
        assert!(glob_match("src**/main.rs", "srcfoo/bar/main.rs", false));
        assert!(!glob_match("src**/main.rs", "srcmain.rs", false));

        // At pattern start or after `/`: `**/` still matches zero or more segments.
        assert!(glob_match("**/main.rs", "main.rs", false));
        assert!(glob_match("**/main.rs", "a/b/main.rs", false));
        assert!(glob_match("a/**/main.rs", "a/main.rs", false));
        assert!(glob_match("a/**/main.rs", "a/b/c/main.rs", false));
        assert!(!glob_match("a/**/main.rs", "amain.rs", false));
        assert!(glob_match("**/**/main.rs", "main.rs", false));
    }

    #[test]
    fn git_add_normalizes_paths_evaluates_all_targets_and_blocks_broad_deny_bypass() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("secrets")).unwrap();

        // Multi-target allow & normalization semantics (no deny rules yet).
        let mut allow_src = PermissionPolicy::default();
        allow_src.add_allow_rule("git_add(src/**)").unwrap();

        assert_eq!(
            allow_src.evaluate("git_add", &args_map(&[("files", json!("./src/main.rs"))]), &root),
            Decision::Allow
        );
        assert_eq!(
            allow_src.evaluate(
                "git_add",
                &args_map(&[("files", json!("src/a.rs 'src/b file.rs'"))]),
                &root,
            ),
            Decision::Allow
        );
        assert_eq!(
            allow_src.evaluate(
                "git_add",
                &args_map(&[("files", json!("src/a.rs README.md"))]),
                &root,
            ),
            Decision::Ask
        );
        assert_eq!(
            allow_src.evaluate(
                "git_add",
                &args_map(&[("files", json!("src/../README.md"))]),
                &root,
            ),
            Decision::Ask
        );
        // Adding a second allow rule covering *.md allows the combined call.
        allow_src.add_allow_rule("git_add(*.md)").unwrap();
        assert_eq!(
            allow_src.evaluate(
                "git_add",
                &args_map(&[("files", json!("src/a.rs README.md"))]),
                &root,
            ),
            Decision::Allow
        );

        // Path-scoped deny rule catches normalized, absolute, quoted, multi-file,
        // cwd-relative, directory, and broad (`all=true`, `.`, `./`, `:/`) bypasses.
        let mut policy = PermissionPolicy::default();
        policy.add_allow_rule("git_add(**)").unwrap();
        policy.add_allow_rule("git_add(-A)").unwrap();
        policy.add_deny_rule("git_add(.env)").unwrap();
        policy.add_deny_rule("git_add(secrets/**)").unwrap();

        let abs_env = root.join(".env").to_string_lossy().into_owned();
        for denied_args in [
            args_map(&[("files", json!(".env"))]),
            args_map(&[("files", json!("./.env"))]),
            args_map(&[("files", json!("src/../.env"))]),
            args_map(&[("files", json!(abs_env))]),
            args_map(&[("files", json!("src/a.rs ./.env"))]),
            args_map(&[("files", json!("'src/a.rs' 'secrets/api key.txt'"))]),
            args_map(&[("files", json!("token.txt")), ("cwd", json!("secrets"))]),
            args_map(&[("files", json!("secrets"))]),
            args_map(&[("all", json!(true))]),
            args_map(&[("files", json!("."))]),
            args_map(&[("files", json!("./"))]),
            args_map(&[("files", json!("src/.."))]),
            args_map(&[("files", json!("src/a.rs ."))]),
            args_map(&[("files", json!(":/"))]),
        ] {
            assert!(
                matches!(policy.evaluate("git_add", &denied_args, &root), Decision::Deny(_)),
                "expected Deny for git_add args: {denied_args:?}"
            );
        }

        // Safe file outside denied paths remains allowed.
        assert_eq!(
            policy.evaluate("git_add", &args_map(&[("files", json!("src/lib.rs"))]), &root),
            Decision::Allow
        );

        // Without any `git_add` deny rules, `git_add(-A)` and `git_add(*)` allow rules still work,
        // even when unrelated tool deny rules exist.
        let mut all_ok = PermissionPolicy::default();
        all_ok.add_allow_rule("git_add(-A)").unwrap();
        all_ok.add_deny_rule("bash(rm -rf*)").unwrap();
        assert_eq!(
            all_ok.evaluate("git_add", &args_map(&[("all", json!(true))]), &root),
            Decision::Allow
        );

        let mut star_ok = PermissionPolicy::default();
        star_ok.add_allow_rule("git_add(*)").unwrap();
        assert_eq!(
            star_ok.evaluate("git_add", &args_map(&[("all", json!(true))]), &root),
            Decision::Allow
        );
        assert_eq!(
            star_ok.evaluate("git_add", &args_map(&[("files", json!("."))]), &root),
            Decision::Allow
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(root.join("secrets/real.key"), root.join("src/sneaky")).unwrap();
            assert_eq!(
                policy.evaluate("git_add", &args_map(&[("files", json!("src/sneaky"))]), &root),
                Decision::Deny("git_add(secrets/**)".into())
            );
        }
    }

    #[test]
    fn deny_first_and_session_approval_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let mut policy = PermissionPolicy::default();
        policy.add_allow_rule("bash(cargo*)").unwrap();
        policy.add_deny_rule("bash(cargo publish*)").unwrap();

        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("cargo test"))]), &root),
            Decision::Allow
        );
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("cargo publish --dry-run"))]), &root),
            Decision::Deny("bash(cargo publish*)".into())
        );
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
            Decision::Ask
        );

        policy.allow_edits_for_session();
        assert_eq!(
            policy.evaluate("edit_file", &args_map(&[("path", json!("src/lib.rs"))]), &root),
            Decision::Allow
        );
        assert_eq!(
            policy.evaluate("write_file", &args_map(&[("path", json!("new.rs"))]), &root),
            Decision::Allow
        );
        assert_eq!(
            policy.evaluate("delete_file", &args_map(&[("path", json!("old.rs"))]), &root),
            Decision::Ask
        );
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
            Decision::Ask
        );

        policy.allow_all_for_session();
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
            Decision::Allow
        );
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("cargo publish"))]), &root),
            Decision::Deny("bash(cargo publish*)".into())
        );
    }

    #[test]
    fn load_from_disk_ignores_repo_allow_and_handles_invalid_entries() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(repo.path()).unwrap();

        std::fs::write(
            home.path().join("permissions.json"),
            r#"{"allow": ["bash(cargo test:*)", "bad("], "deny": ["bash(rm -rf*)"]}"#,
        )
        .unwrap();

        std::fs::create_dir_all(root.join(".cricket")).unwrap();
        std::fs::write(
            root.join(".cricket/permissions.json"),
            r#"{"allow": ["*"], "deny": ["edit_file(locked/**)", 42, "bash(curl*)"]}"#,
        )
        .unwrap();

        let policy = PermissionPolicy::load_from_disk(home.path(), &root);
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("cargo test --lib"))]), &root),
            Decision::Allow
        );
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("rm -rf /tmp/x"))]), &root),
            Decision::Deny("bash(rm -rf*)".into())
        );
        assert_eq!(
            policy.evaluate("edit_file", &args_map(&[("path", json!("locked/a.rs"))]), &root),
            Decision::Deny("edit_file(locked/**)".into())
        );
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("curl example.com"))]), &root),
            Decision::Deny("bash(curl*)".into())
        );
        // Repo "allow": ["*"] must never be honored.
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("echo hi"))]), &root),
            Decision::Ask
        );

        // Corrupt JSON degrades safely without crashing.
        std::fs::write(home.path().join("permissions.json"), "{not json").unwrap();
        let degraded = PermissionPolicy::load_from_disk(home.path(), &root);
        assert_eq!(
            degraded.evaluate("bash", &args_map(&[("command", json!("curl example.com"))]), &root),
            Decision::Deny("bash(curl*)".into())
        );
    }

    #[test]
    fn mcp_call_trims_tool_name_and_blocks_direct_mcp_proxy_bypass() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        let mut policy = PermissionPolicy::default();
        policy.add_allow_rule("*").unwrap();
        policy.add_deny_rule("mcp_call(mcp__srv__danger)").unwrap();

        // Whitespace around tool name in mcp_call must still match the deny rule.
        assert_eq!(
            policy.evaluate(
                "mcp_call",
                &args_map(&[("tool", json!("  mcp__srv__danger \t"))]),
                &root,
            ),
            Decision::Deny("mcp_call(mcp__srv__danger)".into())
        );
        assert_eq!(
            primary_target("mcp_call", &args_map(&[("tool", json!("   "))]), &root),
            None
        );

        // Direct proxy invocation `mcp__srv__danger` must also be caught by `mcp_call(...)` deny rule.
        assert_eq!(
            policy.evaluate("mcp__srv__danger", &args_map(&[]), &root),
            Decision::Deny("mcp_call(mcp__srv__danger)".into())
        );

        // Unrelated MCP tool remains allowed by `*`.
        assert_eq!(
            policy.evaluate("mcp__srv__safe", &args_map(&[]), &root),
            Decision::Allow
        );

        // `allow: ["mcp_call(mcp__srv__safe)"]` applies to direct `mcp__srv__safe` too,
        // while direct `deny: ["mcp__srv__safe"]` still wins.
        let mut allow_policy = PermissionPolicy::default();
        allow_policy.add_allow_rule("mcp_call(mcp__srv__safe)").unwrap();
        assert_eq!(
            allow_policy.evaluate("mcp__srv__safe", &args_map(&[]), &root),
            Decision::Allow
        );
        allow_policy.add_deny_rule("mcp__srv__safe").unwrap();
        assert_eq!(
            allow_policy.evaluate("mcp__srv__safe", &args_map(&[]), &root),
            Decision::Deny("mcp__srv__safe".into())
        );
    }

    #[cfg(unix)]
    #[test]
    fn canonical_or_normalized_resolves_intermediate_symlink_dotdot_and_dangling_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(root.join("safe")).unwrap();
        std::fs::create_dir_all(root.join("secrets/sub")).unwrap();

        // Intermediate symlink + `..` to a non-existent file inside `secrets/`.
        symlink(root.join("secrets/sub"), root.join("safe/link")).unwrap();
        let via_dotdot = canonical_or_normalized(&root.join("safe/link/../new.txt"));
        assert_eq!(via_dotdot, root.join("secrets/new.txt"));

        // Dangling terminal symlink pointing to a non-existent file inside `secrets/`.
        symlink("../secrets/dangling_new.txt", root.join("safe/dangling")).unwrap();
        let via_dangling = canonical_or_normalized(&root.join("safe/dangling"));
        assert_eq!(via_dangling, root.join("secrets/dangling_new.txt"));

        // Policy deny rule on `secrets/**` must catch both write targets.
        let mut policy = PermissionPolicy::default();
        policy.add_allow_rule("write_file(safe/**)").unwrap();
        policy.add_deny_rule("write_file(secrets/**)").unwrap();

        assert_eq!(
            policy.evaluate(
                "write_file",
                &args_map(&[("path", json!("safe/link/../new.txt"))]),
                &root,
            ),
            Decision::Deny("write_file(secrets/**)".into())
        );
        assert_eq!(
            policy.evaluate(
                "write_file",
                &args_map(&[("path", json!("safe/dangling"))]),
                &root,
            ),
            Decision::Deny("write_file(secrets/**)".into())
        );

        // Symlink loop must terminate safely without hanging or panicking.
        symlink("loop_b", root.join("loop_a")).unwrap();
        symlink("loop_a", root.join("loop_b")).unwrap();
        let _ = canonical_or_normalized(&root.join("loop_a"));
    }

    #[test]
    fn load_file_rejects_symlinks_non_regular_files_and_oversized_files() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(repo.path()).unwrap();
        std::fs::create_dir_all(root.join(".cricket")).unwrap();

        // Directory at permissions.json path is ignored cleanly.
        std::fs::create_dir_all(home.path().join("permissions.json")).unwrap();
        let policy = PermissionPolicy::load_from_disk(home.path(), &root);
        assert_eq!(
            policy.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
            Decision::Ask
        );
        std::fs::remove_dir_all(home.path().join("permissions.json")).unwrap();

        // Oversized (> 1 MiB) permissions.json is ignored cleanly.
        let huge_padding = " ".repeat((MAX_PERMISSIONS_FILE_BYTES as usize) + 64);
        std::fs::write(
            home.path().join("permissions.json"),
            format!(r#"{{"allow": ["bash"]{huge_padding}}}"#),
        )
        .unwrap();
        let oversized = PermissionPolicy::load_from_disk(home.path(), &root);
        assert_eq!(
            oversized.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
            Decision::Ask
        );
        std::fs::remove_file(home.path().join("permissions.json")).unwrap();

        // Symlinked permissions.json (e.g. pointing to /dev/zero or another file) is ignored.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let real_rules = repo.path().join("real_rules.json");
            std::fs::write(&real_rules, r#"{"deny": ["bash"]}"#).unwrap();
            symlink(&real_rules, root.join(".cricket/permissions.json")).unwrap();
            let sym_policy = PermissionPolicy::load_from_disk(home.path(), &root);
            assert_eq!(
                sym_policy.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
                Decision::Ask
            );
            std::fs::remove_file(root.join(".cricket/permissions.json")).unwrap();

            // Symlink to /dev/zero must not hang or OOM.
            if Path::new("/dev/zero").exists() {
                symlink("/dev/zero", root.join(".cricket/permissions.json")).unwrap();
                let zero_policy = PermissionPolicy::load_from_disk(home.path(), &root);
                assert_eq!(
                    zero_policy.evaluate("bash", &args_map(&[("command", json!("ls"))]), &root),
                    Decision::Ask
                );
            }
        }
    }
}
