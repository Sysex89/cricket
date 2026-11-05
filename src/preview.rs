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
/// agent does; `color` enables ANSI colouring of diff lines.
pub fn render(name: &str, args: &HashMap<String, Value>, root: &Path, color: bool) -> Option<String> {
    let text = match name {
        "write_file" => preview_write(args, root)?,
        "edit_file" => preview_edit(args, root)?,
        "delete_file" => preview_delete(args, root)?,
        "bash" | "smoke_run" => preview_command(args, "command")?,
        "git" => preview_command(args, "command").map(|c| c.replacen("$ ", "$ git ", 1))?,
        "git_commit" => {
            let message = str_arg(args, "message").unwrap_or("");
            format!("commit message:\n{}", indent(message))
        }
        "git_add" => format!("stage: {}", str_arg(args, "paths").or(str_arg(args, "path")).unwrap_or(".")),
        _ => return None,
    };
    Some(colorize(&truncate(&text), color))
}

fn preview_write(args: &HashMap<String, Value>, root: &Path) -> Option<String> {
    let path = str_arg(args, "path")?;
    let content = str_arg(args, "content")?;
    let overwrite = args.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
    let abs = resolve(root, path);
    let label = display(root, &abs);
    match std::fs::read_to_string(&abs) {
        Ok(current) if !overwrite => Some(format!(
            "{} already exists and overwrite is not set: the call will fail ({} lines would be replaced).",
            label,
            current.lines().count()
        )),
        Ok(current) if current == content => Some(format!("{}: content is identical, no change.", label)),
        Ok(current) => Some(format!("overwrite {}\n{}", label, unified(&current, content, &label))),
        Err(_) => {
            let n = content.lines().count();
            let body: String = content.lines().map(|l| format!("+{}\n", l)).collect();
            Some(format!("new file {} ({} line{})\n{}", label, n, plural(n), body))
        }
    }
}

fn preview_edit(args: &HashMap<String, Value>, root: &Path) -> Option<String> {
    let path = str_arg(args, "path")?;
    let old = str_arg(args, "old_string")?;
    let new = str_arg(args, "new_string")?;
    let replace_all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
    let abs = resolve(root, path);
    let label = display(root, &abs);
    let Ok(current) = std::fs::read_to_string(&abs) else {
        return Some(format!("{} not found: the call will fail.", label));
    };
    if old.is_empty() {
        return Some("old_string is empty: the call will fail.".into());
    }
    let count = current.matches(old).count();
    if count == 0 {
        return Some(format!("old_string not found in {}: the call will fail.", label));
    }
    if count > 1 && !replace_all {
        return Some(format!(
            "old_string matches {} places in {} and replace_all is not set: the call will fail.",
            count, label
        ));
    }
    let updated = if replace_all { current.replace(old, new) } else { current.replacen(old, new, 1) };
    let header = if replace_all && count > 1 {
        format!("edit {} ({} replacements)", label, count)
    } else {
        format!("edit {}", label)
    };
    Some(format!("{}\n{}", header, unified(&current, &updated, &label)))
}

fn preview_delete(args: &HashMap<String, Value>, root: &Path) -> Option<String> {
    let path = str_arg(args, "path")?;
    let abs = resolve(root, path);
    let label = display(root, &abs);
    Some(match std::fs::read_to_string(&abs) {
        Ok(current) => {
            let n = current.lines().count();
            format!("delete {} ({} line{})", label, n, plural(n))
        }
        Err(_) if abs.is_dir() => format!("{} is a directory: the call will fail.", label),
        Err(_) if abs.exists() => format!("delete {} (binary or unreadable)", label),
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
        let p = render("write_file", &args(&[("path", json!("a.py")), ("content", json!("x = 1\nprint(x)\n"))]), &root, false).unwrap();
        assert!(p.starts_with("new file a.py (2 lines)\n"), "{p}");
        assert!(p.contains("+x = 1\n+print(x)\n"), "{p}");
    }

    #[test]
    fn write_existing_without_overwrite_warns_the_call_will_fail() {
        let root = temp_root("exists");
        std::fs::write(root.join("a.txt"), "old\n").unwrap();
        let p = render("write_file", &args(&[("path", json!("a.txt")), ("content", json!("new\n"))]), &root, false).unwrap();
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
        let missing = render("edit_file", &args(&[("path", json!("x.txt")), ("old_string", json!("nope")), ("new_string", json!("y"))]), &root, false).unwrap();
        assert!(missing.contains("old_string not found"), "{missing}");
        let ambiguous = render("edit_file", &args(&[("path", json!("x.txt")), ("old_string", json!("dup")), ("new_string", json!("y"))]), &root, false).unwrap();
        assert!(ambiguous.contains("matches 2 places"), "{ambiguous}");
        let all = render(
            "edit_file",
            &args(&[("path", json!("x.txt")), ("old_string", json!("dup")), ("new_string", json!("y")), ("replace_all", json!(true))]),
            &root,
            false,
        )
        .unwrap();
        assert!(all.starts_with("edit x.txt (2 replacements)\n"), "{all}");
        let absent = render("edit_file", &args(&[("path", json!("gone.txt")), ("old_string", json!("a")), ("new_string", json!("b"))]), &root, false).unwrap();
        assert!(absent.contains("not found: the call will fail"), "{absent}");
    }

    #[test]
    fn delete_reports_line_count_or_absence() {
        let root = temp_root("delete");
        std::fs::write(root.join("d.txt"), "1\n2\n3\n").unwrap();
        let p = render("delete_file", &args(&[("path", json!("d.txt"))]), &root, false).unwrap();
        assert_eq!(p, "delete d.txt (3 lines)");
        let gone = render("delete_file", &args(&[("path", json!("none.txt"))]), &root, false).unwrap();
        assert!(gone.contains("not found"), "{gone}");
    }

    #[test]
    fn shell_commands_are_shown_in_full_with_cwd() {
        let root = temp_root("shell");
        let long = "x".repeat(200);
        let p = render("bash", &args(&[("command", json!(long.clone())), ("cwd", json!("sub"))]), &root, false).unwrap();
        assert_eq!(p, format!("$ {}\n(in sub)", long));
        let g = render("git", &args(&[("command", json!("push --force origin main"))]), &root, false).unwrap();
        assert_eq!(g, "$ git push --force origin main");
    }

    #[test]
    fn long_previews_are_truncated_with_a_count() {
        let root = temp_root("long");
        let content: String = (0..100).map(|i| format!("line {}\n", i)).collect();
        let p = render("write_file", &args(&[("path", json!("big.txt")), ("content", json!(content))]), &root, false).unwrap();
        assert_eq!(p.lines().count(), MAX_PREVIEW_LINES + 1);
        assert!(p.ends_with("… (41 more lines)\n"), "{p}");
    }

    #[test]
    fn unknown_tools_have_no_preview() {
        let root = temp_root("none");
        assert!(render("read_file", &args(&[("path", json!("a"))]), &root, false).is_none());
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
            true,
        )
        .unwrap();
        colored::control::unset_override();
        assert!(p.contains("\x1b[32m+b"), "green addition: {p:?}");
        assert!(p.contains("\x1b[31m-a"), "red removal: {p:?}");
    }
}
