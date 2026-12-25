//! Approval previews: what a destructive tool call would do, shown before the
//! `[y/N]` prompt so the user approves a concrete change rather than a
//! truncated argument list.
//!
//! Previews are computed from the current file contents and the call's
//! arguments without running the tool. They mirror the tools' own rules (an
//! `edit_file` whose `old_string` is missing or ambiguous is reported as a
//! call that will fail) so the prompt never promises a change the tool would
//! refuse.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use colored::Colorize;
use serde_json::Value;
use similar::TextDiff;

/// Longest preview shown before it is cut with a "more lines" marker.
pub const MAX_PREVIEW_LINES: usize = 60;
/// Unified-diff context lines around each change.
const CONTEXT_RADIUS: usize = 3;

/// Build the preview for a destructive tool call, or `None` for tools that
/// have nothing useful to show. `root` anchors relative paths the same way the
/// agent does; `confine` enforces `--confine` path boundaries before reading
/// any file; `color` enables ANSI colouring of diff lines.
pub fn render(
    name: &str,
    args: &HashMap<String, Value>,
    root: &Path,
    confine: bool,
    color: bool,
) -> Option<String> {
    let text = match name {
        "write_file" => preview_write(args, root, confine)?,
        "edit_file" => preview_edit(args, root, confine)?,
        "delete_file" => preview_delete(args, root, confine)?,
        "bash" | "smoke_run" => preview_command(args, "command")?,
        "git" => preview_command(args, "command").map(|c| c.replacen("$ ", "$ git ", 1))?,
        "git_commit" => preview_git_commit(args),
        "git_add" => preview_git_add(args),
        "mcp_call" => preview_mcp_call(args),
        _ => return None,
    };
    Some(colorize(&truncate(&text), color))
}

/// Resolve a file-tool path for previewing, refusing out-of-root paths under
/// `confine` and credential/secret paths so preview never reads or leaks them.
fn resolve_for_preview(root: &Path, path: &str, confine: bool) -> Result<PathBuf, String> {
    let raw_abs = resolve(root, path);
    let label = safe_label(root, &raw_abs);
    let abs = if confine {
        match crate::sandbox::confine(root, Path::new(path)) {
            Ok(resolved) => resolved,
            Err(_) => {
                return Err(format!(
                    "{}: path is outside the allowed directory (blocked).",
                    label
                ));
            }
        }
    } else {
        raw_abs.clone()
    };
    if crate::security::is_secret_path(&raw_abs) || crate::security::is_secret_path(&abs) {
        return Err(format!("{}: access to secrets/keys is blocked.", label));
    }
    Ok(abs)
}

fn preview_write(args: &HashMap<String, Value>, root: &Path, confine: bool) -> Option<String> {
    let path = str_arg(args, "path")?;
    let content = str_arg(args, "content")?;
    let overwrite = args.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
    let abs = match resolve_for_preview(root, path, confine) {
        Ok(p) => p,
        Err(notice) => return Some(notice),
    };
    let label = display(root, &abs);
    if abs.is_dir() {
        return Some(format!("{} is a directory: the call will fail.", label));
    }
    match std::fs::read_to_string(&abs) {
        Ok(current) if !overwrite => Some(format!(
            "{} already exists and overwrite is not set: the call will fail ({} lines would be replaced).",
            label,
            current.lines().count()
        )),
        Ok(current) if current == content => Some(format!("{}: content is identical, no change.", label)),
        Ok(current) => Some(format!("overwrite {}\n{}", label, unified(&current, content, &label))),
        Err(_) if abs.exists() || std::fs::symlink_metadata(&abs).is_ok() => {
            if !overwrite {
                Some(format!(
                    "{} already exists and overwrite is not set: the call will fail.",
                    label
                ))
            } else {
                let n = content.lines().count();
                Some(format!(
                    "overwrite {} (existing file is binary or unreadable, replacing with {} line{})",
                    label,
                    n,
                    plural(n)
                ))
            }
        }
        Err(_) => {
            let n = content.lines().count();
            let body: String = content.lines().map(|l| format!("+{}\n", l)).collect();
            Some(format!("new file {} ({} line{})\n{}", label, n, plural(n), body))
        }
    }
}

fn preview_edit(args: &HashMap<String, Value>, root: &Path, confine: bool) -> Option<String> {
    use crate::tools::file_tools::{plan_edit, EditPlanError};

    let path = str_arg(args, "path")?;
    let old = str_arg(args, "old_string");
    let new = str_arg(args, "new_string")?;
    let replace_all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
    let start_anchor = str_arg(args, "start_anchor").filter(|s| !s.trim().is_empty());
    let end_anchor = str_arg(args, "end_anchor").filter(|s| !s.trim().is_empty());
    let abs = match resolve_for_preview(root, path, confine) {
        Ok(p) => p,
        Err(notice) => return Some(notice),
    };
    let label = display(root, &abs);
    let current = match std::fs::read_to_string(&abs) {
        Ok(c) => c,
        Err(_) if abs.is_dir() => return Some(format!("{} is a directory: the call will fail.", label)),
        Err(_) if abs.exists() => return Some(format!("{} is binary or unreadable: the call will fail.", label)),
        Err(_) => return Some(format!("{} not found: the call will fail.", label)),
    };
    let outcome = match plan_edit(&current, old, new, replace_all, start_anchor, end_anchor) {
        Ok(outcome) => outcome,
        Err(err) => {
            if let Some(edit_err) = err.downcast_ref::<EditPlanError>() {
                let msg = match edit_err {
                    EditPlanError::EmptyOldString => "old_string is empty: the call will fail.".into(),
                    EditPlanError::Identical => "old_string and new_string are identical: the call will fail.".into(),
                    EditPlanError::NotFound => format!("old_string not found in {}: the call will fail.", label),
                    EditPlanError::Ambiguous { count } => format!(
                        "old_string matches {} places in {} and replace_all is not set: the call will fail.",
                        count, label
                    ),
                };
                return Some(msg);
            }
            return Some(format!("{}: the call will fail.", err.to_string().trim_end_matches('.')));
        }
    };
    let mut header = if replace_all && outcome.replacements > 1 {
        format!("edit {} ({} replacements)", label, outcome.replacements)
    } else {
        format!("edit {}", label)
    };
    if let Some(note) = outcome.note {
        header.push_str(&format!(" [{}]", note));
    }
    Some(format!("{}\n{}", header, unified(&current, &outcome.updated, &label)))
}

fn preview_delete(args: &HashMap<String, Value>, root: &Path, confine: bool) -> Option<String> {
    let path = str_arg(args, "path")?;
    let abs = match resolve_for_preview(root, path, confine) {
        Ok(p) => p,
        Err(notice) => return Some(notice),
    };
    let label = display(root, &abs);
    Some(match std::fs::read_to_string(&abs) {
        Ok(current) => {
            let n = current.lines().count();
            format!("delete {} ({} line{})", label, n, plural(n))
        }
        Err(_) if abs.is_dir() => format!("{} is a directory: the call will fail.", label),
        Err(_) if abs.exists() => format!("delete {} (binary or unreadable)", label),
        Err(_) if std::fs::symlink_metadata(&abs).is_ok_and(|m| m.file_type().is_symlink()) => {
            format!("delete {} (dangling symlink)", label)
        }
        Err(_) => format!("{} not found: the call will fail.", label),
    })
}

fn preview_command(args: &HashMap<String, Value>, key: &str) -> Option<String> {
    let command = str_arg(args, key)?;
    let mut text = format!("$ {}", command.trim_end());
    if let Some(cwd) = str_arg(args, "cwd") {
        text.push_str(&format!("\n(in {})", cwd));
    }
    Some(text)
}

fn preview_mcp_call(args: &HashMap<String, Value>) -> String {
    let tool = str_arg(args, "tool").unwrap_or("<missing tool>");
    let payload = args
        .get("arguments")
        .map(|v| serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string()))
        .unwrap_or_else(|| "{}".to_string());
    format!("MCP tool: {}\narguments:\n{}", tool, indent(&payload))
}

fn preview_git_add(args: &HashMap<String, Value>) -> String {
    let all = args.get("all").and_then(Value::as_bool).unwrap_or(false);
    let mut text = if all {
        "stage: all changes (-A)".to_string()
    } else if let Some(files) = str_arg(args, "files").filter(|s| !s.trim().is_empty()) {
        format!("stage: {}", files)
    } else {
        return "missing files parameter: the call will fail.".to_string();
    };
    if let Some(cwd) = str_arg(args, "cwd") {
        text.push_str(&format!("\n(in {})", cwd));
    }
    text
}

fn preview_git_commit(args: &HashMap<String, Value>) -> String {
    let Some(message) = str_arg(args, "message") else {
        return "missing message parameter: the call will fail.".to_string();
    };
    let all = args.get("all").and_then(Value::as_bool).unwrap_or(false);
    let amend = args.get("amend").and_then(Value::as_bool).unwrap_or(false);
    let mut flags = Vec::new();
    if all {
        flags.push("all");
    }
    if amend {
        flags.push("amend");
    }
    let header = if flags.is_empty() {
        "commit message:".to_string()
    } else {
        format!("commit message ({}):", flags.join(", "))
    };
    let mut text = format!("{}\n{}", header, indent(message));
    if let Some(cwd) = str_arg(args, "cwd") {
        if !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&format!("(in {})", cwd));
    }
    text
}

fn unified(old: &str, new: &str, label: &str) -> String {
    let diff = TextDiff::from_lines(old, new);
    let mut out = diff
        .unified_diff()
        .context_radius(CONTEXT_RADIUS)
        .header(&format!("a/{}", label), &format!("b/{}", label))
        .to_string();
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn str_arg<'a>(args: &'a HashMap<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn resolve(root: &Path, path: &str) -> PathBuf {
    let p = PathBuf::from(path);
    if p.is_absolute() { p } else { root.join(p) }
}

/// Format a blocked path without touching the filesystem (no canonicalize),
/// so refusal notices never follow symlinks or disclose external targets.
fn safe_label(root: &Path, raw_abs: &Path) -> String {
    let shown = raw_abs
        .strip_prefix(root)
        .map(Path::to_path_buf)
        .unwrap_or_else(|_| raw_abs.to_path_buf());
    shown.to_string_lossy().replace('\\', "/")
}

/// Show paths relative to the root when they are inside it.
fn display(root: &Path, abs: &Path) -> String {
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let canonical = std::fs::canonicalize(abs).unwrap_or_else(|_| abs.to_path_buf());
    let shown = canonical
        .strip_prefix(&canonical_root)
        .or_else(|_| abs.strip_prefix(root))
        .map(Path::to_path_buf)
        .unwrap_or_else(|_| abs.to_path_buf());
    shown.to_string_lossy().replace('\\', "/")
}

fn indent(text: &str) -> String {
    text.lines().map(|l| format!("    {}\n", l)).collect()
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// Keep the first `MAX_PREVIEW_LINES` lines and say how many were dropped.
fn truncate(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= MAX_PREVIEW_LINES {
        return text.to_string();
    }
    let mut out: String = lines[..MAX_PREVIEW_LINES].iter().map(|l| format!("{}\n", l)).collect();
    out.push_str(&format!("… ({} more lines)\n", lines.len() - MAX_PREVIEW_LINES));
    out
}

/// Colour diff lines by their leading marker; everything else is left alone.
fn colorize(text: &str, color: bool) -> String {
    if !color {
        return text.to_string();
    }
    text.lines()
        .map(|line| {
            let painted = if line.starts_with("+++") || line.starts_with("---") {
                line.bold().to_string()
            } else if line.starts_with("@@") {
                line.cyan().to_string()
            } else if line.starts_with('+') {
                line.green().to_string()
            } else if line.starts_with('-') {
                line.red().to_string()
            } else if line.starts_with("… (") {
                line.dimmed().to_string()
            } else {
                line.to_string()
            };
            format!("{}\n", painted)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(pairs: &[(&str, Value)]) -> HashMap<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cricket-preview-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn write_new_file_lists_content_as_additions() {
        let root = temp_root("new");
        let p = render("write_file", &args(&[("path", json!("a.py")), ("content", json!("x = 1\nprint(x)\n"))]), &root, false, false).unwrap();
        assert!(p.starts_with("new file a.py (2 lines)\n"), "{p}");
        assert!(p.contains("+x = 1\n+print(x)\n"), "{p}");
    }

    #[test]
    fn write_existing_without_overwrite_warns_the_call_will_fail() {
        let root = temp_root("exists");
        std::fs::write(root.join("a.txt"), "old\n").unwrap();
        let p = render("write_file", &args(&[("path", json!("a.txt")), ("content", json!("new\n"))]), &root, false, false).unwrap();
        assert!(p.contains("overwrite is not set: the call will fail"), "{p}");
    }

    #[test]
    fn write_overwrite_shows_unified_diff() {
        let root = temp_root("overwrite");
        std::fs::write(root.join("a.txt"), "one\ntwo\nthree\n").unwrap();
        let p = render(
            "write_file",
            &args(&[("path", json!("a.txt")), ("content", json!("one\n2\nthree\n")), ("overwrite", json!(true))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(p.starts_with("overwrite a.txt\n--- a/a.txt\n+++ b/a.txt\n"), "{p}");
        assert!(p.contains("-two\n+2\n"), "{p}");
    }

    #[test]
    fn edit_shows_diff_of_the_replacement() {
        let root = temp_root("edit");
        std::fs::write(root.join("src.rs"), "fn a() {}\nfn b() {}\nfn c() {}\n").unwrap();
        let p = render(
            "edit_file",
            &args(&[("path", json!("src.rs")), ("old_string", json!("fn b() {}")), ("new_string", json!("fn b() { todo!() }"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(p.starts_with("edit src.rs\n"), "{p}");
        assert!(p.contains("-fn b() {}\n+fn b() { todo!() }\n"), "{p}");
        assert!(p.contains(" fn a() {}\n"), "context line kept: {p}");
    }

    #[test]
    fn edit_reports_missing_and_ambiguous_matches() {
        let root = temp_root("edit-fail");
        std::fs::write(root.join("x.txt"), "dup\ndup\n").unwrap();
        let missing = render("edit_file", &args(&[("path", json!("x.txt")), ("old_string", json!("nope")), ("new_string", json!("y"))]), &root, false, false).unwrap();
        assert!(missing.contains("old_string not found"), "{missing}");
        let ambiguous = render("edit_file", &args(&[("path", json!("x.txt")), ("old_string", json!("dup")), ("new_string", json!("y"))]), &root, false, false).unwrap();
        assert!(ambiguous.contains("matches 2 places"), "{ambiguous}");
        let all = render(
            "edit_file",
            &args(&[("path", json!("x.txt")), ("old_string", json!("dup")), ("new_string", json!("y")), ("replace_all", json!(true))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(all.starts_with("edit x.txt (2 replacements)\n"), "{all}");
        let absent = render("edit_file", &args(&[("path", json!("gone.txt")), ("old_string", json!("a")), ("new_string", json!("b"))]), &root, false, false).unwrap();
        assert!(absent.contains("not found: the call will fail"), "{absent}");
    }

    #[test]
    fn delete_reports_line_count_or_absence() {
        let root = temp_root("delete");
        std::fs::write(root.join("d.txt"), "1\n2\n3\n").unwrap();
        let p = render("delete_file", &args(&[("path", json!("d.txt"))]), &root, false, false).unwrap();
        assert_eq!(p, "delete d.txt (3 lines)");
        let gone = render("delete_file", &args(&[("path", json!("none.txt"))]), &root, false, false).unwrap();
        assert!(gone.contains("not found"), "{gone}");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("missing-target.txt"), root.join("dangling-del")).unwrap();
            let dangling = render("delete_file", &args(&[("path", json!("dangling-del"))]), &root, false, false).unwrap();
            assert_eq!(dangling, "delete dangling-del (dangling symlink)");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn shell_commands_are_shown_in_full_with_cwd() {
        let root = temp_root("shell");
        let long = "x".repeat(200);
        let p = render("bash", &args(&[("command", json!(long.clone())), ("cwd", json!("sub"))]), &root, false, false).unwrap();
        assert_eq!(p, format!("$ {}\n(in sub)", long));
        let g = render("git", &args(&[("command", json!("push --force origin main"))]), &root, false, false).unwrap();
        assert_eq!(g, "$ git push --force origin main");
    }

    #[test]
    fn long_previews_are_truncated_with_a_count() {
        let root = temp_root("long");
        let content: String = (0..100).map(|i| format!("line {}\n", i)).collect();
        let p = render("write_file", &args(&[("path", json!("big.txt")), ("content", json!(content))]), &root, false, false).unwrap();
        assert_eq!(p.lines().count(), MAX_PREVIEW_LINES + 1);
        assert!(p.ends_with("… (41 more lines)\n"), "{p}");
    }

    #[test]
    fn unknown_tools_have_no_preview() {
        let root = temp_root("none");
        assert!(render("read_file", &args(&[("path", json!("a"))]), &root, false, false).is_none());
    }

    #[test]
    fn colour_marks_added_and_removed_lines() {
        colored::control::set_override(true);
        let root = temp_root("color");
        std::fs::write(root.join("c.txt"), "a\n").unwrap();
        let p = render(
            "write_file",
            &args(&[("path", json!("c.txt")), ("content", json!("b\n")), ("overwrite", json!(true))]),
            &root,
            false,
            true,
        )
        .unwrap();
        colored::control::unset_override();
        assert!(p.contains("\x1b[32m+b"), "green addition: {p:?}");
        assert!(p.contains("\x1b[31m-a"), "red removal: {p:?}");
    }

    #[test]
    fn secret_files_are_not_read_or_leaked_in_previews() {
        let root = temp_root("secrets");
        std::fs::write(root.join(".env"), "API_KEY=SUPER_SECRET_ENV_VALUE\nOTHER=2\n").unwrap();
        std::fs::write(root.join("key.mistral"), "SUPER_SECRET_KEY_VALUE\n").unwrap();
        std::fs::write(root.join(".env.example"), "API_KEY=placeholder\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join(".env"), root.join("alias.txt")).unwrap();
            std::os::unix::fs::symlink(root.join("key.openai"), root.join("dangling.txt")).unwrap();
        }

        let mut targets = vec![".env", "key.mistral"];
        #[cfg(unix)]
        {
            targets.push("alias.txt");
            targets.push("dangling.txt");
        }

        for target in targets {
            for confine in [false, true] {
                let w = render(
                    "write_file",
                    &args(&[("path", json!(target)), ("content", json!("")), ("overwrite", json!(true))]),
                    &root,
                    confine,
                    false,
                )
                .unwrap();
                let e = render(
                    "edit_file",
                    &args(&[("path", json!(target)), ("old_string", json!("API_KEY")), ("new_string", json!("X"))]),
                    &root,
                    confine,
                    false,
                )
                .unwrap();
                let d = render("delete_file", &args(&[("path", json!(target))]), &root, confine, false).unwrap();

                for (op, out) in [("write", w), ("edit", e), ("delete", d)] {
                    assert!(
                        out.contains("blocked"),
                        "{op}({target}, confine={confine}) should be blocked: {out}"
                    );
                    assert!(
                        !out.contains("SUPER_SECRET") && !out.contains("2 lines") && !out.contains("1 line"),
                        "{op}({target}, confine={confine}) leaked secret content or line count: {out}"
                    );
                }
            }
        }

        // Safe template files remain previewable.
        let ok = render(
            "edit_file",
            &args(&[("path", json!(".env.example")), ("old_string", json!("placeholder")), ("new_string", json!("demo"))]),
            &root,
            true,
            false,
        )
        .unwrap();
        assert!(ok.contains("-API_KEY=placeholder\n+API_KEY=demo\n"), "{ok}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn confined_previews_refuse_paths_outside_root() {
        let parent = temp_root("confine-parent");
        let root = parent.join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let outside = parent.join("outside.txt");
        std::fs::write(&outside, "OUTSIDE_CONFIDENTIAL_CONTENT\nline2\n").unwrap();
        std::fs::write(root.join("inside.txt"), "safe\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("escape.txt")).unwrap();
            std::os::unix::fs::symlink(&parent, root.join("escape_dir")).unwrap();
        }

        let mut escaped = vec![
            outside.to_string_lossy().into_owned(),
            "../outside.txt".to_string(),
        ];
        #[cfg(unix)]
        {
            escaped.push("escape.txt".to_string());
            escaped.push("escape_dir/outside.txt".to_string());
        }

        for target in &escaped {
            let w = render(
                "write_file",
                &args(&[("path", json!(target)), ("content", json!("")), ("overwrite", json!(true))]),
                &root,
                true,
                false,
            )
            .unwrap();
            let e = render(
                "edit_file",
                &args(&[("path", json!(target)), ("old_string", json!("OUTSIDE")), ("new_string", json!("X"))]),
                &root,
                true,
                false,
            )
            .unwrap();
            let d = render("delete_file", &args(&[("path", json!(target))]), &root, true, false).unwrap();

            for (op, out) in [("write", w), ("edit", e), ("delete", d)] {
                assert!(out.contains("blocked"), "{op}({target}) should be blocked: {out}");
                assert!(
                    !out.contains("OUTSIDE_CONFIDENTIAL_CONTENT") && !out.contains("2 lines"),
                    "{op}({target}) leaked outside file data: {out}"
                );
            }
        }

        // In-root files still preview normally under confinement.
        let inside = render(
            "edit_file",
            &args(&[("path", json!("inside.txt")), ("old_string", json!("safe")), ("new_string", json!("updated"))]),
            &root,
            true,
            false,
        )
        .unwrap();
        assert!(inside.contains("-safe\n+updated\n"), "{inside}");

        let _ = std::fs::remove_dir_all(&parent);
    }

    #[test]
    fn git_add_preview_reads_files_all_cwd_and_warns_when_missing() {
        let root = temp_root("git-add");

        let files = render("git_add", &args(&[("files", json!("src/main.rs"))]), &root, false, false).unwrap();
        assert_eq!(files, "stage: src/main.rs");

        let files_cwd = render(
            "git_add",
            &args(&[("files", json!("src/main.rs Cargo.toml")), ("cwd", json!("sub"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(files_cwd, "stage: src/main.rs Cargo.toml\n(in sub)");

        let all = render("git_add", &args(&[("all", json!(true))]), &root, false, false).unwrap();
        assert_eq!(all, "stage: all changes (-A)");

        let all_cwd = render(
            "git_add",
            &args(&[("all", json!(true)), ("cwd", json!("nested"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(all_cwd, "stage: all changes (-A)\n(in nested)");

        let missing = render("git_add", &args(&[]), &root, false, false).unwrap();
        assert!(missing.contains("missing files parameter: the call will fail"), "{missing}");

        // Wrong legacy parameter names must not be misread as valid staging args.
        let wrong_param = render("git_add", &args(&[("paths", json!("src/main.rs"))]), &root, false, false).unwrap();
        assert!(wrong_param.contains("missing files parameter: the call will fail"), "{wrong_param}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn git_commit_preview_includes_flags_and_cwd() {
        let root = temp_root("git-commit");

        let basic = render("git_commit", &args(&[("message", json!("Fix bug"))]), &root, false, false).unwrap();
        assert_eq!(basic, "commit message:\n    Fix bug\n");

        let flagged = render(
            "git_commit",
            &args(&[
                ("message", json!("Amend all")),
                ("all", json!(true)),
                ("amend", json!(true)),
                ("cwd", json!("sub")),
            ]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(flagged, "commit message (all, amend):\n    Amend all\n(in sub)");

        let missing = render("git_commit", &args(&[]), &root, false, false).unwrap();
        assert!(missing.contains("missing message parameter: the call will fail"), "{missing}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn write_preview_handles_binary_files_dangling_symlinks_and_directories() {
        let root = temp_root("write-non-text");
        std::fs::write(root.join("blob.bin"), [0xff_u8, 0xfe, 0x00, 0x80]).unwrap();
        std::fs::create_dir_all(root.join("subdir")).unwrap();

        let bin_no_overwrite = render(
            "write_file",
            &args(&[("path", json!("blob.bin")), ("content", json!("text\n"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(
            bin_no_overwrite.contains("already exists and overwrite is not set: the call will fail"),
            "{bin_no_overwrite}"
        );
        assert!(!bin_no_overwrite.contains("new file"), "{bin_no_overwrite}");

        let bin_overwrite = render(
            "write_file",
            &args(&[("path", json!("blob.bin")), ("content", json!("line1\nline2\n")), ("overwrite", json!(true))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(
            bin_overwrite,
            "overwrite blob.bin (existing file is binary or unreadable, replacing with 2 lines)"
        );
        assert!(!bin_overwrite.contains("new file"), "{bin_overwrite}");

        for overwrite in [false, true] {
            let dir = render(
                "write_file",
                &args(&[("path", json!("subdir")), ("content", json!("x\n")), ("overwrite", json!(overwrite))]),
                &root,
                false,
                false,
            )
            .unwrap();
            assert_eq!(dir, "subdir is a directory: the call will fail.");
            assert!(!dir.contains("new file"), "{dir}");
        }

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("missing-target.txt"), root.join("dangling-link")).unwrap();
            let dangling = render(
                "write_file",
                &args(&[("path", json!("dangling-link")), ("content", json!("x\n"))]),
                &root,
                false,
                false,
            )
            .unwrap();
            assert!(!dangling.contains("new file"), "{dangling}");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn edit_preview_warns_on_identical_strings_directories_and_binary_files() {
        let root = temp_root("edit-edge");
        std::fs::write(root.join("code.rs"), "let x = 1;\n").unwrap();
        std::fs::write(root.join("blob.bin"), [0xff_u8, 0x00, 0xfe]).unwrap();
        std::fs::create_dir_all(root.join("dir")).unwrap();

        let identical = render(
            "edit_file",
            &args(&[
                ("path", json!("code.rs")),
                ("old_string", json!("let x = 1;")),
                ("new_string", json!("let x = 1;")),
            ]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(identical, "old_string and new_string are identical: the call will fail.");

        let dir = render(
            "edit_file",
            &args(&[("path", json!("dir")), ("old_string", json!("a")), ("new_string", json!("b"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(dir, "dir is a directory: the call will fail.");

        let bin = render(
            "edit_file",
            &args(&[("path", json!("blob.bin")), ("old_string", json!("a")), ("new_string", json!("b"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert_eq!(bin, "blob.bin is binary or unreadable: the call will fail.");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn edit_preview_supports_anchored_and_whitespace_tolerant_edits() {
        use crate::tools::file_tools::line_hash;

        let root = temp_root("edit-smart");
        std::fs::write(root.join("lib.rs"), "fn main() {\n    let x = 1;\n    let y = 2;\n}\n").unwrap();

        let a2 = format!("2:{}", line_hash("    let x = 1;"));
        let anchored = render(
            "edit_file",
            &args(&[("path", json!("lib.rs")), ("start_anchor", json!(a2)), ("new_string", json!("    let x = 9;"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(anchored.starts_with("edit lib.rs [anchored]\n"), "{anchored}");
        assert!(anchored.contains("-    let x = 1;\n+    let x = 9;\n"), "{anchored}");

        let stale = render(
            "edit_file",
            &args(&[("path", json!("lib.rs")), ("start_anchor", json!("2:zz")), ("new_string", json!("x"))]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(stale.contains("Invalid start_anchor") && stale.contains("the call will fail"), "{stale}");

        let ws = render(
            "edit_file",
            &args(&[
                ("path", json!("lib.rs")),
                ("old_string", json!("let x = 1;\nlet y = 2;")),
                ("new_string", json!("let x = 42;\nlet y = 99;")),
            ]),
            &root,
            false,
            false,
        )
        .unwrap();
        assert!(ws.starts_with("edit lib.rs [matched with whitespace normalization]\n"), "{ws}");
        assert!(ws.contains("-    let x = 1;\n-    let y = 2;\n+    let x = 42;\n+    let y = 99;\n"), "{ws}");

        let _ = std::fs::remove_dir_all(&root);
    }
}
