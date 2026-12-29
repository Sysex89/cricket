//! Off-index `GIT_INDEX_FILE` + `git write-tree` workspace snapshots for `/undo`.
//!
//! Captures the entire working tree (including `bash`/codegen changes and
//! untracked non-ignored files, excluding `.cricket/` scratch/state) into a
//! git tree object using a temporary `GIT_INDEX_FILE` so the user's real
//! `.git/index` and `HEAD` are never modified. Tree SHAs are stored in
//! [`crate::session::Session::git_undo_stack`] so `/undo` survives `--resume`.

use anyhow::{anyhow, bail, Context, Result};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use crate::session::{is_valid_git_sha, GitUndoEntry};

/// Summary of workspace paths restored or removed by a git-tree undo.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RestoreSummary {
    pub restored: Vec<String>,
    pub removed: Vec<String>,
}

/// Preview of what `/undo` will revert, including affected paths and unified
/// diff lines (capped and secret-redacted).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UndoPreview {
    pub restored: Vec<String>,
    pub removed: Vec<String>,
    pub diff_lines: Vec<String>,
}

const MAX_DIFF_PREVIEW_LINES: usize = 600;

fn git_cmd(repo_root: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(repo_root);
    // Isolate from ambient git hook env vars so we always target `repo_root`.
    cmd.env_remove("GIT_INDEX_FILE");
    cmd.env_remove("GIT_DIR");
    cmd.env_remove("GIT_WORK_TREE");
    cmd
}

/// The commit `HEAD` points to in the repository containing `dir`, if any.
pub fn head_commit(dir: &Path) -> Option<String> {
    let out = git_cmd(dir)
        .args(["rev-parse", "--verify", "--quiet", "HEAD"])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let sha = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !sha.is_empty()).then_some(sha)
}

/// Commits on `HEAD` made at or after `since` (Unix seconds) that `before` does
/// not have, oldest first, as `<short hash> <subject>`. The time keeps out older
/// commits that a checkout, pull or merge brought in. At most 20.
pub fn commits_since(dir: &Path, before: Option<&str>, since: u64) -> Vec<String> {
    let head = head_commit(dir);
    if head.is_none() || head.as_deref() == before {
        return Vec::new();
    }
    let range = before.map_or("HEAD".to_string(), |sha| format!("{sha}..HEAD"));
    let Ok(out) = git_cmd(dir)
        .args(["log", "--no-show-signature", "--no-color", "--format=%h %s", "--max-count=20"])
        .arg(format!("--since=@{since}"))
        .args([&range, "--"])
        .stderr(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout).lines().rev().map(str::to_string).collect()
}

/// Return the canonical repository root if `codebase_path` is the top-level
/// working tree of a git repository (including linked `--worktree` checkouts).
/// Returns `None` outside a git repo or when `codebase_path` is only a
/// subdirectory of a larger repository (avoiding touching sibling files outside `-p`).
pub fn git_repo_root(codebase_path: &Path) -> Option<PathBuf> {
    let canon_codebase = std::fs::canonicalize(codebase_path).ok()?;
    let output = git_cmd(&canon_codebase)
        .args(["rev-parse", "--show-toplevel"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8(output.stdout).ok()?;
    let toplevel = raw.trim();
    if toplevel.is_empty() {
        return None;
    }
    let canon_toplevel = std::fs::canonicalize(toplevel).ok()?;
    if canon_toplevel == canon_codebase {
        Some(canon_codebase)
    } else {
        None
    }
}

/// Capture the current working tree into a git tree object via an off-index
/// temporary `GIT_INDEX_FILE`, excluding `.cricket/` scratch/state and never
/// touching the repository's real `.git/index` or `HEAD`.
pub fn capture_tree(repo_root: &Path) -> Result<String> {
    let tmp_dir = tempfile::tempdir().context("Failed to create temp dir for git undo index")?;
    let index_path = tmp_dir.path().join("index");

    // Seed the temporary index from the repository's real index (or HEAD if no
    // index file exists yet) so tracked-but-gitignored files remain tracked
    // across `git add -A` while untracked ignored files stay ignored.
    let git_path_out = git_cmd(repo_root)
        .args(["rev-parse", "--git-path", "index"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to locate git index path for undo snapshot")?;
    if !git_path_out.status.success() {
        let stderr = String::from_utf8_lossy(&git_path_out.stderr);
        bail!("git rev-parse --git-path index failed: {}", stderr.trim());
    }
    let raw_index_path = String::from_utf8(git_path_out.stdout)
        .context("Non-UTF-8 output from git rev-parse --git-path index")?;
    let raw_index_path = raw_index_path.trim();
    let real_index = if raw_index_path.is_empty() {
        None
    } else {
        let p = PathBuf::from(raw_index_path);
        Some(if p.is_absolute() {
            p
        } else {
            repo_root.join(p)
        })
    };

    let seed_tree = if let Some(real_index) = real_index.filter(|p| p.is_file()) {
        // Materialize a tree from a temporary copy of the real index rather than
        // running `git add -A` directly on the copy: copying `.git/index` gives
        // the new file a fresher mtime while preserving old stat-cache entries,
        // which breaks Git's racy-git check for same-second, same-size edits.
        // Populating `index_path` via `git read-tree` zeroes all stat metadata.
        let seed_index = tmp_dir.path().join("seed_index");
        std::fs::copy(&real_index, &seed_index).with_context(|| {
            format!(
                "Failed to copy git index '{}' for undo snapshot",
                real_index.display()
            )
        })?;
        let rm_out = git_cmd(repo_root)
            .env("GIT_INDEX_FILE", &seed_index)
            .args([
                "rm",
                "-r",
                "-f",
                "--cached",
                "--ignore-unmatch",
                "-q",
                "--",
                ".cricket",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .context("Failed to exclude .cricket from temp git undo index")?;
        if !rm_out.status.success() {
            let stderr = String::from_utf8_lossy(&rm_out.stderr);
            bail!(
                "git rm --cached .cricket for undo snapshot failed: {}",
                stderr.trim()
            );
        }
        let seed_tree_out = git_cmd(repo_root)
            .env("GIT_INDEX_FILE", &seed_index)
            .arg("write-tree")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .context("Failed to materialize seed tree from git index")?;
        if seed_tree_out.status.success() {
            let sha = String::from_utf8(seed_tree_out.stdout)
                .context("Non-UTF-8 output from git write-tree (seed)")?
                .trim()
                .to_string();
            is_valid_git_sha(&sha).then_some(sha)
        } else {
            // Fall back to HEAD if the user's real index has unmerged conflict stages.
            git_cmd(repo_root)
                .args(["rev-parse", "--verify", "-q", "HEAD"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|_| "HEAD".to_string())
        }
    } else {
        git_cmd(repo_root)
            .args(["rev-parse", "--verify", "-q", "HEAD"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|_| "HEAD".to_string())
    };

    if let Some(treeish) = seed_tree {
        let read_out = git_cmd(repo_root)
            .env("GIT_INDEX_FILE", &index_path)
            .args(["read-tree", &treeish])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .context("Failed to seed temp git index from tree")?;
        if !read_out.status.success() {
            let stderr = String::from_utf8_lossy(&read_out.stderr);
            bail!(
                "git read-tree for undo snapshot failed: {}",
                stderr.trim()
            );
        }
        if treeish == "HEAD" {
            let rm_out = git_cmd(repo_root)
                .env("GIT_INDEX_FILE", &index_path)
                .args([
                    "rm",
                    "-r",
                    "-f",
                    "--cached",
                    "--ignore-unmatch",
                    "-q",
                    "--",
                    ".cricket",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .context("Failed to exclude .cricket from temp git undo index")?;
            if !rm_out.status.success() {
                let stderr = String::from_utf8_lossy(&rm_out.stderr);
                bail!(
                    "git rm --cached .cricket for undo snapshot failed: {}",
                    stderr.trim()
                );
            }
        }
    }

    let add_out = git_cmd(repo_root)
        .env("GIT_INDEX_FILE", &index_path)
        .args(["add", "-A", "--", ".", ":(exclude).cricket"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to run git add for undo snapshot")?;
    if !add_out.status.success() {
        let stderr = String::from_utf8_lossy(&add_out.stderr);
        bail!("git add for undo snapshot failed: {}", stderr.trim());
    }

    let tree_out = git_cmd(repo_root)
        .env("GIT_INDEX_FILE", &index_path)
        .arg("write-tree")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to run git write-tree for undo snapshot")?;
    if !tree_out.status.success() {
        let stderr = String::from_utf8_lossy(&tree_out.stderr);
        bail!("git write-tree for undo snapshot failed: {}", stderr.trim());
    }

    let sha = String::from_utf8(tree_out.stdout)
        .context("Non-UTF-8 output from git write-tree")?
        .trim()
        .to_string();
    if !is_valid_git_sha(&sha) {
        bail!("Invalid tree SHA returned by git write-tree: '{}'", sha);
    }
    Ok(sha)
}

/// Validate a relative path from `git diff-tree` before mutating disk.
fn validate_rel_path(rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    let mut comps = p.components();
    let first = comps
        .next()
        .ok_or_else(|| anyhow!("Empty path in git undo diff"))?;
    match first {
        Component::Normal(name) => {
            if name == ".git" || name == ".cricket" {
                bail!("Refusing to modify protected path '{}' during undo", rel);
            }
        }
        _ => bail!("Unsafe path '{}' in git undo diff", rel),
    }
    for comp in comps {
        if !matches!(comp, Component::Normal(_)) {
            bail!("Unsafe path '{}' in git undo diff", rel);
        }
    }
    Ok(p.to_path_buf())
}

/// Remove empty parent directories strictly between `start` and `repo_root`.
fn prune_empty_parents(repo_root: &Path, start: &Path) {
    let mut cur = start;
    while cur != repo_root && cur.starts_with(repo_root) {
        if let Some(name) = cur.file_name().and_then(|n| n.to_str()) {
            if name == ".git" || name == ".cricket" {
                break;
            }
        }
        match std::fs::remove_dir(cur) {
            Ok(()) => {
                let Some(parent) = cur.parent() else {
                    break;
                };
                cur = parent;
            }
            Err(_) => break,
        }
    }
}

/// Restore the workspace from `entry.before_tree` after verifying that the
/// current working tree still matches `entry.after_tree` (no external edits).
/// Never modifies `.git/`, `.git/index`, `HEAD`, or `.cricket/`.
pub fn restore_tree(repo_root: &Path, entry: &GitUndoEntry) -> Result<RestoreSummary> {
    if !is_valid_git_sha(&entry.before_tree) || !is_valid_git_sha(&entry.after_tree) {
        bail!("Invalid git tree SHA in undo entry");
    }

    // Ensure the target tree object still exists in the repo object store.
    let kind_out = git_cmd(repo_root)
        .args(["cat-file", "-t", &entry.before_tree])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to inspect saved git undo tree")?;
    if !kind_out.status.success()
        || String::from_utf8_lossy(&kind_out.stdout).trim() != "tree"
    {
        bail!(
            "Cannot undo: saved git snapshot '{}' is no longer available in this repository.",
            &entry.before_tree[..entry.before_tree.len().min(12)]
        );
    }

    // Guard against clobbering external changes made since the turn ended.
    let current_tree = capture_tree(repo_root)?;
    if current_tree != entry.after_tree {
        bail!("Cannot undo: workspace was modified externally since the last turn.");
    }

    let diff_out = git_cmd(repo_root)
        .args([
            "diff-tree",
            "-r",
            "-z",
            "--raw",
            "--no-renames",
            &entry.before_tree,
            &entry.after_tree,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to diff git undo snapshots")?;
    if !diff_out.status.success() {
        let stderr = String::from_utf8_lossy(&diff_out.stderr);
        bail!("git diff-tree failed: {}", stderr.trim());
    }

    // Parse NUL-delimited pairs:
    // `:<old_mode> <new_mode> <old_sha> <new_sha> <status>\0<path>\0...`
    let mut fields = diff_out
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty());
    let mut to_remove: Vec<String> = Vec::new();
    let mut to_restore: Vec<String> = Vec::new();
    let mut type_changed: Vec<String> = Vec::new();

    while let Some(meta_bytes) = fields.next() {
        let Some(path_bytes) = fields.next() else {
            bail!("Truncated git diff-tree --raw output");
        };
        let meta = std::str::from_utf8(meta_bytes)
            .context("Non-UTF-8 metadata in git diff-tree")?;
        let rel = std::str::from_utf8(path_bytes)
            .context("Non-UTF-8 path in git diff-tree")?;
        let header = meta
            .strip_prefix(':')
            .ok_or_else(|| anyhow!("Unexpected git diff-tree --raw header: '{}'", meta))?;
        let mut parts = header.split_whitespace();
        let old_mode = parts
            .next()
            .ok_or_else(|| anyhow!("Missing old mode in git diff-tree --raw: '{}'", meta))?;
        let new_mode = parts
            .next()
            .ok_or_else(|| anyhow!("Missing new mode in git diff-tree --raw: '{}'", meta))?;
        let _old_sha = parts
            .next()
            .ok_or_else(|| anyhow!("Missing old SHA in git diff-tree --raw: '{}'", meta))?;
        let _new_sha = parts
            .next()
            .ok_or_else(|| anyhow!("Missing new SHA in git diff-tree --raw: '{}'", meta))?;
        let status = parts
            .next()
            .ok_or_else(|| anyhow!("Missing status in git diff-tree --raw: '{}'", meta))?;

        let _ = validate_rel_path(rel)?;
        if old_mode == "160000" || new_mode == "160000" {
            bail!(
                "Cannot undo: nested git repository or submodule '{}' was changed; revert it manually.",
                rel
            );
        }
        match status.chars().next() {
            Some('A') => to_remove.push(rel.to_string()),
            Some('M') | Some('D') => to_restore.push(rel.to_string()),
            Some('T') => {
                type_changed.push(rel.to_string());
                to_restore.push(rel.to_string());
            }
            _ => to_restore.push(rel.to_string()),
        }
    }

    // 1. Remove files newly created in the turn (and type-changed entries before checkout).
    for rel in to_remove.iter().chain(type_changed.iter()) {
        let full = repo_root.join(rel);
        if let Ok(meta) = std::fs::symlink_metadata(&full) {
            if meta.file_type().is_dir() {
                std::fs::remove_dir_all(&full)
                    .with_context(|| format!("Failed to remove directory '{}'", rel))?;
            } else {
                std::fs::remove_file(&full)
                    .with_context(|| format!("Failed to remove file '{}'", rel))?;
            }
            if let Some(parent) = full.parent() {
                prune_empty_parents(repo_root, parent);
            }
        }
    }

    // 2. Restore modified/deleted/type-changed files from `before_tree` via off-index checkout.
    if !to_restore.is_empty() {
        let tmp_dir =
            tempfile::tempdir().context("Failed to create temp dir for git undo checkout")?;
        let index_path = tmp_dir.path().join("index");

        let read_out = git_cmd(repo_root)
            .env("GIT_INDEX_FILE", &index_path)
            .args(["read-tree", &entry.before_tree])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .context("Failed to run git read-tree for undo restore")?;
        if !read_out.status.success() {
            let stderr = String::from_utf8_lossy(&read_out.stderr);
            bail!("git read-tree failed: {}", stderr.trim());
        }

        let mut child = git_cmd(repo_root)
            .env("GIT_INDEX_FILE", &index_path)
            .args(["checkout-index", "-f", "-z", "--stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to spawn git checkout-index for undo restore")?;

        let mut write_err: Option<std::io::Error> = None;
        if let Some(mut stdin) = child.stdin.take() {
            for rel in &to_restore {
                if let Err(e) = stdin
                    .write_all(rel.as_bytes())
                    .and_then(|()| stdin.write_all(&[0]))
                {
                    if e.kind() != ErrorKind::BrokenPipe {
                        write_err = Some(e);
                    }
                    break;
                }
            }
            drop(stdin);
        }

        let out = child
            .wait_with_output()
            .context("Failed to wait for git checkout-index")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!("git checkout-index failed: {}", stderr.trim());
        }
        if let Some(err) = write_err {
            return Err(err).context("Failed to write paths to git checkout-index stdin");
        }
    }

    to_restore.sort();
    to_remove.sort();
    Ok(RestoreSummary {
        restored: to_restore,
        removed: to_remove,
    })
}

/// Parse a single Git C-quoted path (`"..."`), decoding standard C escapes and
/// octal byte sequences (`\303\251` -> UTF-8 `é`). Returns the decoded path
/// and the unparsed remainder of `input`.
fn parse_git_c_quoted(input: &str) -> Option<(String, &str)> {
    let bytes = input.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let decoded = String::from_utf8_lossy(&out).into_owned();
                return Some((decoded, &input[i + 1..]));
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    b'\\' => out.push(b'\\'),
                    b'"' => out.push(b'"'),
                    b'a' => out.push(0x07),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0c),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'v' => out.push(0x0b),
                    b'0'..=b'7' => {
                        let mut val = (bytes[i] - b'0') as u16;
                        for _ in 0..2 {
                            if i + 1 < bytes.len() && matches!(bytes[i + 1], b'0'..=b'7') {
                                i += 1;
                                val = val * 8 + (bytes[i] - b'0') as u16;
                            } else {
                                break;
                            }
                        }
                        out.push((val & 0xff) as u8);
                    }
                    other => out.push(other),
                }
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    // Unterminated quote: return best-effort decoded prefix so secret checks still run.
    Some((String::from_utf8_lossy(&out).into_owned(), ""))
}

/// Extract the unquoted file paths (without leading `a/` or `b/`) from the
/// portion of a unified diff header following `"diff --git "`.
fn parse_diff_git_header_paths(rest: &str) -> Vec<String> {
    let strip_ab = |s: &str| -> String {
        s.strip_prefix("a/")
            .or_else(|| s.strip_prefix("b/"))
            .unwrap_or(s)
            .to_string()
    };

    let rest = rest.trim();
    if rest.is_empty() {
        return Vec::new();
    }

    // Case 1: Left path is C-quoted (`"a/..." ...`).
    if rest.starts_with('"') {
        let mut paths = Vec::new();
        if let Some((left, rem)) = parse_git_c_quoted(rest) {
            paths.push(strip_ab(&left));
            let rem = rem.trim_start();
            if !rem.is_empty() {
                if rem.starts_with('"') {
                    if let Some((right, _)) = parse_git_c_quoted(rem) {
                        paths.push(strip_ab(&right));
                    }
                } else {
                    paths.push(strip_ab(rem));
                }
            }
        }
        return paths;
    }

    // Case 2: Left path is unquoted, right path is C-quoted (`a/... "b/..."`).
    if let Some(quote_idx) = rest.find('"') {
        let mut paths = Vec::new();
        let left = rest[..quote_idx].trim_end();
        if !left.is_empty() {
            paths.push(strip_ab(left));
        }
        if let Some((right, _)) = parse_git_c_quoted(&rest[quote_idx..]) {
            paths.push(strip_ab(&right));
        }
        return paths;
    }

    // Case 3: Both paths are unquoted (`a/<p> b/<q>`).
    // Fast exact match when old and new paths are identical (handles spaces and
    // even filenames containing `" b/"`).
    if rest.len() % 2 == 1 {
        let mid = rest.len() / 2;
        if rest.as_bytes()[mid] == b' ' {
            let left = &rest[..mid];
            let right = &rest[mid + 1..];
            if let (Some(l), Some(r)) = (left.strip_prefix("a/"), right.strip_prefix("b/")) {
                if l == r {
                    return vec![l.to_string()];
                }
            }
        }
    }

    // Fallback for unquoted renames (`a/<old> b/<new>`): collect candidate splits at `" b/"`.
    let mut paths = Vec::new();
    let mut search_from = 0;
    while let Some(rel_idx) = rest[search_from..].find(" b/") {
        let split_at = search_from + rel_idx;
        let left = &rest[..split_at];
        let right = &rest[split_at + 1..];
        paths.push(strip_ab(left));
        paths.push(strip_ab(right));
        search_from = split_at + 3;
    }
    if !paths.is_empty() {
        return paths;
    }

    // Last resort: whitespace split.
    rest.split_whitespace().map(strip_ab).collect()
}

/// Filter a unified git diff to redact any secret-named file sections and
/// apply runtime secret redaction, capping output at [`MAX_DIFF_PREVIEW_LINES`].
fn sanitize_unified_diff(repo_root: &Path, raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip_secret_section = false;
    let mut truncated = false;

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            skip_secret_section = parse_diff_git_header_paths(rest)
                .iter()
                .any(|p| crate::security::is_secret_path_in(repo_root, Path::new(p)));
            if skip_secret_section {
                out.push("[secret file diff redacted]".to_string());
                continue;
            }
        }
        if skip_secret_section {
            continue;
        }
        if out.len() >= MAX_DIFF_PREVIEW_LINES {
            truncated = true;
            break;
        }
        out.push(crate::security::redact(line, None));
    }

    if truncated {
        out.push(format!(
            "… (truncated at {MAX_DIFF_PREVIEW_LINES} lines)"
        ));
    }
    out
}

/// Preview what restoring `entry` would revert without modifying the workspace.
pub fn preview_restore(repo_root: &Path, entry: &GitUndoEntry) -> Result<UndoPreview> {
    if !is_valid_git_sha(&entry.before_tree) || !is_valid_git_sha(&entry.after_tree) {
        bail!("Invalid git tree SHA in undo entry");
    }

    let kind_out = git_cmd(repo_root)
        .args(["cat-file", "-t", &entry.before_tree])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to inspect saved git undo tree")?;
    if !kind_out.status.success()
        || String::from_utf8_lossy(&kind_out.stdout).trim() != "tree"
    {
        bail!(
            "Cannot undo: saved git snapshot '{}' is no longer available in this repository.",
            &entry.before_tree[..entry.before_tree.len().min(12)]
        );
    }

    let current_tree = capture_tree(repo_root)?;
    if current_tree != entry.after_tree {
        bail!("Cannot undo: workspace was modified externally since the last turn.");
    }

    let name_out = git_cmd(repo_root)
        .args([
            "diff-tree",
            "-r",
            "-z",
            "--name-status",
            "--no-renames",
            &entry.before_tree,
            &entry.after_tree,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to diff git undo snapshots")?;
    if !name_out.status.success() {
        let stderr = String::from_utf8_lossy(&name_out.stderr);
        bail!("git diff-tree failed: {}", stderr.trim());
    }

    let mut fields = name_out
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty());
    let mut restored = Vec::new();
    let mut removed = Vec::new();
    while let Some(status_bytes) = fields.next() {
        let Some(path_bytes) = fields.next() else {
            break;
        };
        let status = std::str::from_utf8(status_bytes)
            .context("Non-UTF-8 status in git diff-tree")?;
        let rel = std::str::from_utf8(path_bytes)
            .context("Non-UTF-8 path in git diff-tree")?;
        let _ = validate_rel_path(rel)?;
        match status.chars().next() {
            Some('A') => removed.push(rel.to_string()),
            _ => restored.push(rel.to_string()),
        }
    }
    restored.sort();
    removed.sort();

    // Reverse patch (`after_tree -> before_tree`) shows exactly what undo applies.
    let patch_out = git_cmd(repo_root)
        .args([
            "-c",
            "core.quotePath=false",
            "diff-tree",
            "-p",
            "--no-renames",
            &entry.after_tree,
            &entry.before_tree,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to render git undo preview diff")?;
    let diff_lines = if patch_out.status.success() {
        sanitize_unified_diff(repo_root, &String::from_utf8_lossy(&patch_out.stdout))
    } else {
        Vec::new()
    };

    Ok(UndoPreview {
        restored,
        removed,
        diff_lines,
    })
}

/// Produce a secret-redacted workspace git diff (`HEAD` vs working tree, plus
/// untracked non-ignored files excluding `.cricket/`).
pub fn workspace_diff(repo_root: &Path) -> Result<Vec<String>> {
    let has_head = git_cmd(repo_root)
        .args(["rev-parse", "--verify", "HEAD"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    let mut lines = Vec::new();
    if has_head {
        let out = git_cmd(repo_root)
            .args([
                "-c",
                "core.quotePath=false",
                "diff",
                "HEAD",
                "--",
                ".",
                ":(exclude).cricket",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .context("Failed to run git diff HEAD")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!("git diff HEAD failed: {}", stderr.trim());
        }
        lines.extend(sanitize_unified_diff(repo_root, &String::from_utf8_lossy(&out.stdout)));
    } else {
        // Unborn branch: combine staged and unstaged diffs.
        for args in [
            &[
                "-c",
                "core.quotePath=false",
                "diff",
                "--cached",
                "--",
                ".",
                ":(exclude).cricket",
            ][..],
            &[
                "-c",
                "core.quotePath=false",
                "diff",
                "--",
                ".",
                ":(exclude).cricket",
            ][..],
        ] {
            let out = git_cmd(repo_root)
                .args(args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .context("Failed to run git diff")?;
            if out.status.success() {
                lines.extend(sanitize_unified_diff(repo_root, &String::from_utf8_lossy(&out.stdout)));
            }
        }
    }

    // List untracked non-ignored files (excluding .cricket/ and secrets).
    let status_out = git_cmd(repo_root)
        .args([
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            ".",
            ":(exclude).cricket",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("Failed to list untracked files")?;
    if status_out.status.success() {
        let mut untracked: Vec<String> = status_out
            .stdout
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .filter_map(|b| std::str::from_utf8(b).ok())
            .filter(|p| !crate::security::is_secret_path_in(repo_root, Path::new(p)))
            .map(str::to_string)
            .collect();
        untracked.sort();
        if !untracked.is_empty() {
            if !lines.is_empty() {
                lines.push(String::new());
            }
            lines.push(format!("Untracked files ({}):", untracked.len()));
            for rel in untracked {
                lines.push(format!("+ {rel}  (new file)"));
            }
        }
    }

    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn init_repo(dir: &Path) {
        let run = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(args)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run(&["init", "-q"]);
        run(&["config", "user.email", "test@cricket.local"]);
        run(&["config", "user.name", "Cricket Test"]);
    }

    #[test]
    fn capture_and_restore_reverts_mutations_without_touching_real_index_or_dotcricket() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        std::fs::write(root.join("edited.txt"), "v0\n").unwrap();
        std::fs::write(root.join("deleted.txt"), "keep\n").unwrap();
        std::fs::write(root.join("staged.txt"), "staged-v1\n").unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["add", "edited.txt", "deleted.txt"])
            .output()
            .unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["commit", "-q", "-m", "init"])
            .output()
            .unwrap();
        // Stage a file in the user's real .git/index so we verify it stays untouched.
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["add", "staged.txt"])
            .output()
            .unwrap();

        let index_before = Sha256::digest(std::fs::read(root.join(".git/index")).unwrap());
        assert_eq!(git_repo_root(&root), Some(root.clone()));

        let before_tree = capture_tree(&root).unwrap();

        // Simulate shell/codegen mutations + .cricket scratch state.
        std::fs::create_dir_all(root.join(".cricket/scratch")).unwrap();
        std::fs::write(root.join(".cricket/scratch/keep.txt"), "scratch-data").unwrap();
        std::fs::create_dir_all(root.join("gen/nested")).unwrap();
        std::fs::write(root.join("gen/nested/new.txt"), "created\n").unwrap();
        std::fs::write(root.join("edited.txt"), "v1\n").unwrap();
        std::fs::remove_file(root.join("deleted.txt")).unwrap();

        let after_tree = capture_tree(&root).unwrap();
        assert_ne!(before_tree, after_tree);

        let entry = GitUndoEntry {
            before_tree,
            after_tree,
        };
        let summary = restore_tree(&root, &entry).unwrap();
        assert_eq!(summary.restored, vec!["deleted.txt", "edited.txt"]);
        assert_eq!(summary.removed, vec!["gen/nested/new.txt"]);

        assert_eq!(std::fs::read_to_string(root.join("edited.txt")).unwrap(), "v0\n");
        assert_eq!(std::fs::read_to_string(root.join("deleted.txt")).unwrap(), "keep\n");
        assert!(!root.join("gen/nested/new.txt").exists());
        assert!(!root.join("gen").exists(), "empty created dirs should be pruned");
        assert_eq!(
            std::fs::read_to_string(root.join(".cricket/scratch/keep.txt")).unwrap(),
            "scratch-data"
        );
        let index_after = Sha256::digest(std::fs::read(root.join(".git/index")).unwrap());
        assert_eq!(index_before, index_after, "real .git/index must never be modified");
    }

    #[test]
    fn non_repo_and_subdirectory_return_none() {
        let non_repo = tempfile::tempdir().unwrap();
        assert!(git_repo_root(non_repo.path()).is_none());

        let repo = tempfile::tempdir().unwrap();
        init_repo(repo.path());
        let sub = repo.path().join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        assert!(git_repo_root(&sub).is_none());
    }

    #[test]
    fn preview_restore_and_workspace_diff_show_changes_and_redact_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        std::fs::write(root.join("app.rs"), "fn main() { println!(\"v0\"); }\n").unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["add", "app.rs"])
            .output()
            .unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["commit", "-q", "-m", "init"])
            .output()
            .unwrap();

        let before_tree = capture_tree(&root).unwrap();
        std::fs::write(root.join("app.rs"), "fn main() { println!(\"v1\"); }\n").unwrap();
        std::fs::write(root.join("extra.txt"), "new file\n").unwrap();
        std::fs::write(root.join(".env"), "TOP_SECRET=do-not-leak\n").unwrap();
        let after_tree = capture_tree(&root).unwrap();

        let diff = workspace_diff(&root).unwrap().join("\n");
        assert!(diff.contains("-fn main() { println!(\"v0\"); }"), "{diff}");
        assert!(diff.contains("+fn main() { println!(\"v1\"); }"), "{diff}");
        assert!(diff.contains("extra.txt"), "{diff}");
        assert!(!diff.contains("TOP_SECRET"), "secret file must not leak: {diff}");

        let entry = GitUndoEntry {
            before_tree,
            after_tree,
        };
        let preview = preview_restore(&root, &entry).unwrap();
        assert_eq!(preview.restored, vec!["app.rs"]);
        assert!(preview.removed.contains(&"extra.txt".to_string()));
        let preview_text = preview.diff_lines.join("\n");
        assert!(preview_text.contains("-fn main() { println!(\"v1\"); }"), "{preview_text}");
        assert!(preview_text.contains("+fn main() { println!(\"v0\"); }"), "{preview_text}");
        assert!(
            !preview_text.contains("TOP_SECRET"),
            "secret content must be redacted in undo preview: {preview_text}"
        );
        // Preview must not have modified disk.
        assert_eq!(
            std::fs::read_to_string(root.join("app.rs")).unwrap(),
            "fn main() { println!(\"v1\"); }\n"
        );
    }

    #[test]
    fn sanitize_unified_diff_redacts_secret_paths_with_spaces_and_c_quoting() {
        let raw = "\
diff --git a/my dir/.env b/my dir/.env
--- a/my dir/.env
+++ b/my dir/.env
@@ -1 +1 @@
+SPACE_SECRET=leak1
diff --git \"a/my dir/.env\" \"b/my dir/.env\"
--- \"a/my dir/.env\"
+++ \"b/my dir/.env\"
@@ -1 +1 @@
+QUOTED_SPACE_SECRET=leak2
diff --git \"a/caf\\303\\251/.env\" \"b/caf\\303\\251/.env\"
--- \"a/caf\\303\\251/.env\"
+++ \"b/caf\\303\\251/.env\"
@@ -1 +1 @@
+NON_ASCII_SECRET=leak3
diff --git \"a/caf\\303\\251/my key.pem\" \"b/caf\\303\\251/my key.pem\"
--- \"a/caf\\303\\251/my key.pem\"
+++ \"b/caf\\303\\251/my key.pem\"
@@ -1 +1 @@
+PEM_SECRET=leak4
diff --git a/my dir/safe.rs b/my dir/safe.rs
--- a/my dir/safe.rs
+++ b/my dir/safe.rs
@@ -1 +1 @@
+pub fn ok() {}
diff --git \"a/caf\\303\\251/safe.rs\" \"b/caf\\303\\251/safe.rs\"
--- \"a/caf\\303\\251/safe.rs\"
+++ \"b/caf\\303\\251/safe.rs\"
@@ -1 +1 @@
+pub fn cafe_ok() {}
";

        let sanitized = sanitize_unified_diff(Path::new("."), raw).join("\n");
        for leak in ["SPACE_SECRET", "QUOTED_SPACE_SECRET", "NON_ASCII_SECRET", "PEM_SECRET"] {
            assert!(
                !sanitized.contains(leak),
                "secret {leak} leaked through sanitize_unified_diff:\n{sanitized}"
            );
        }
        assert_eq!(
            sanitized.matches("[secret file diff redacted]").count(),
            4,
            "expected all 4 secret sections redacted:\n{sanitized}"
        );
        assert!(sanitized.contains("pub fn ok() {}"));
        assert!(sanitized.contains("pub fn cafe_ok() {}"));
    }

    #[test]
    fn workspace_diff_and_preview_restore_redact_spaced_and_non_ascii_secret_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        let spaced_dir = root.join("my dir");
        let utf8_dir = root.join("café");
        std::fs::create_dir_all(&spaced_dir).unwrap();
        std::fs::create_dir_all(&utf8_dir).unwrap();
        std::fs::write(spaced_dir.join(".env"), "OLD_SPACE=1\n").unwrap();
        std::fs::write(utf8_dir.join(".env"), "OLD_UTF8=1\n").unwrap();
        std::fs::write(utf8_dir.join("note.txt"), "hello v0\n").unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["add", "."])
            .output()
            .unwrap();
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["commit", "-q", "-m", "init"])
            .output()
            .unwrap();

        let before_tree = capture_tree(&root).unwrap();
        std::fs::write(spaced_dir.join(".env"), "NEW_SPACE_SECRET=leak\n").unwrap();
        std::fs::write(utf8_dir.join(".env"), "NEW_UTF8_SECRET=leak\n").unwrap();
        std::fs::write(utf8_dir.join("note.txt"), "hello v1\n").unwrap();
        let after_tree = capture_tree(&root).unwrap();

        let diff = workspace_diff(&root).unwrap().join("\n");
        assert!(!diff.contains("NEW_SPACE_SECRET"), "spaced .env leaked: {diff}");
        assert!(!diff.contains("NEW_UTF8_SECRET"), "non-ASCII .env leaked: {diff}");
        assert!(diff.contains("+hello v1"), "non-secret UTF-8 file should show: {diff}");

        let entry = GitUndoEntry {
            before_tree,
            after_tree,
        };
        let preview = preview_restore(&root, &entry).unwrap().diff_lines.join("\n");
        assert!(!preview.contains("NEW_SPACE_SECRET"), "spaced .env leaked in preview: {preview}");
        assert!(!preview.contains("NEW_UTF8_SECRET"), "non-ASCII .env leaked in preview: {preview}");
        assert!(preview.contains("+hello v0"), "non-secret UTF-8 file should show in preview: {preview}");
    }

    #[cfg(unix)]
    #[test]
    fn workspace_diff_anchors_secret_checks_to_repo_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        std::fs::write(root.join("README.md"), "init\n").unwrap();
        assert!(git_cmd(&root).args(["add", "-A"]).output().unwrap().status.success());
        assert!(git_cmd(&root).args(["commit", "-m", "init"]).output().unwrap().status.success());

        // Untracked symlink inside `repo_root` pointing to `.env` (not present in process cwd).
        std::fs::write(root.join(".env"), "REPO_ONLY_SECRET=1\n").unwrap();
        std::os::unix::fs::symlink(".env", root.join("public_alias.txt")).unwrap();
        // Tracked normal file + untracked normal file inside a `key/` directory.
        std::fs::create_dir_all(root.join("src/key")).unwrap();
        std::fs::write(root.join("src/key/mod.rs"), "pub fn ok() {}\n").unwrap();

        let diff = workspace_diff(&root).unwrap().join("\n");
        assert!(
            !diff.contains("public_alias.txt"),
            "symlink to .env inside repo_root must be filtered from untracked listing:\n{diff}"
        );
        assert!(
            !diff.contains(".env"),
            ".env must be filtered from untracked listing:\n{diff}"
        );
        assert!(
            diff.contains("src/key/mod.rs"),
            "normal file under src/key/ should still appear:\n{diff}"
        );

        // Also verify diff sections for a repo-relative symlink to a secret are redacted.
        let raw_diff = "\
diff --git a/public_alias.txt b/public_alias.txt
--- a/public_alias.txt
+++ b/public_alias.txt
@@ -1 +1 @@
+LEAKED_VIA_SYMLINK=1
";
        let sanitized = sanitize_unified_diff(&root, raw_diff).join("\n");
        assert!(!sanitized.contains("LEAKED_VIA_SYMLINK"), "got:\n{sanitized}");
        assert!(sanitized.contains("[secret file diff redacted]"));
    }

    #[test]
    fn capture_and_restore_preserves_tracked_gitignored_files_and_excludes_untracked_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        // (a) Commit a file first, then add a .gitignore rule matching it.
        std::fs::write(root.join("committed_ignored.log"), "committed-v0\n").unwrap();
        std::fs::write(root.join("app.txt"), "app-v0\n").unwrap();
        assert!(git_cmd(&root).args(["add", "committed_ignored.log", "app.txt"]).output().unwrap().status.success());
        assert!(git_cmd(&root).args(["commit", "-q", "-m", "init"]).output().unwrap().status.success());

        std::fs::write(root.join(".gitignore"), "*.log\n").unwrap();
        assert!(git_cmd(&root).args(["add", ".gitignore"]).output().unwrap().status.success());
        assert!(git_cmd(&root).args(["commit", "-q", "-m", "ignore logs"]).output().unwrap().status.success());

        // (b) Stage an ignored file via `git add -f`.
        std::fs::write(root.join("staged_ignored.log"), "staged-v0\n").unwrap();
        assert!(git_cmd(&root).args(["add", "-f", "staged_ignored.log"]).output().unwrap().status.success());

        // Also force-stage a `.cricket/` file to verify `.cricket/` is always excluded.
        std::fs::create_dir_all(root.join(".cricket")).unwrap();
        std::fs::write(root.join(".cricket/state.txt"), "cricket-v0\n").unwrap();
        assert!(git_cmd(&root).args(["add", "-f", ".cricket/state.txt"]).output().unwrap().status.success());

        // (c) Create an untracked ignored file (must stay ignored).
        std::fs::write(root.join("untracked_ignored.log"), "untracked-v0\n").unwrap();

        let index_before = Sha256::digest(std::fs::read(root.join(".git/index")).unwrap());

        let before_tree = capture_tree(&root).unwrap();

        // Modifying ONLY an untracked ignored file must not change the snapshot tree.
        std::fs::write(root.join("untracked_ignored.log"), "untracked-v1\n").unwrap();
        assert_eq!(
            capture_tree(&root).unwrap(),
            before_tree,
            "untracked ignored file must remain excluded from snapshot"
        );

        // Now mutate tracked-but-ignored files, `.cricket/state.txt`, and normal files.
        std::fs::write(root.join("committed_ignored.log"), "committed-v1\n").unwrap();
        std::fs::write(root.join("staged_ignored.log"), "staged-v1\n").unwrap();
        std::fs::write(root.join(".cricket/state.txt"), "cricket-v1\n").unwrap();
        std::fs::write(root.join("app.txt"), "app-v1\n").unwrap();

        let after_tree = capture_tree(&root).unwrap();
        assert_ne!(before_tree, after_tree);

        let entry = GitUndoEntry {
            before_tree,
            after_tree,
        };
        let summary = restore_tree(&root, &entry).unwrap();
        assert_eq!(
            summary.restored,
            vec!["app.txt", "committed_ignored.log", "staged_ignored.log"]
        );
        assert!(summary.removed.is_empty());

        assert_eq!(
            std::fs::read_to_string(root.join("committed_ignored.log")).unwrap(),
            "committed-v0\n"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("staged_ignored.log")).unwrap(),
            "staged-v0\n"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("untracked_ignored.log")).unwrap(),
            "untracked-v1\n",
            "untracked ignored file must not be touched by undo"
        );
        assert_eq!(
            std::fs::read_to_string(root.join(".cricket/state.txt")).unwrap(),
            "cricket-v1\n",
            ".cricket/ must never be reverted even if tracked in the real index"
        );
        let index_after = Sha256::digest(std::fs::read(root.join(".git/index")).unwrap());
        assert_eq!(index_before, index_after, "real .git/index must never be modified");

        // Also verify deleting a tracked-but-gitignored file is undone cleanly.
        let before_del = capture_tree(&root).unwrap();
        std::fs::remove_file(root.join("committed_ignored.log")).unwrap();
        let after_del = capture_tree(&root).unwrap();
        assert_ne!(before_del, after_del);
        restore_tree(
            &root,
            &GitUndoEntry {
                before_tree: before_del,
                after_tree: after_del,
            },
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("committed_ignored.log")).unwrap(),
            "committed-v0\n"
        );
    }

    #[test]
    fn capture_and_restore_works_on_unborn_repo() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        // No commits and no `.git/index` yet.
        assert!(!root.join(".git/index").exists());
        std::fs::write(root.join("draft.txt"), "v0\n").unwrap();
        let before_tree = capture_tree(&root).unwrap();

        std::fs::write(root.join("draft.txt"), "v1\n").unwrap();
        std::fs::write(root.join("extra.txt"), "added\n").unwrap();
        let after_tree = capture_tree(&root).unwrap();

        let summary = restore_tree(
            &root,
            &GitUndoEntry {
                before_tree,
                after_tree,
            },
        )
        .unwrap();
        assert_eq!(summary.restored, vec!["draft.txt"]);
        assert_eq!(summary.removed, vec!["extra.txt"]);
        assert_eq!(std::fs::read_to_string(root.join("draft.txt")).unwrap(), "v0\n");
        assert!(!root.join("extra.txt").exists());
        assert!(!root.join(".git/index").exists());

        // Unborn repo with a force-staged ignored file (`.git/index` exists, still no HEAD).
        std::fs::write(root.join(".gitignore"), "*.secret\n").unwrap();
        std::fs::write(root.join("forced.secret"), "s0\n").unwrap();
        assert!(git_cmd(&root).args(["add", "-f", "forced.secret"]).output().unwrap().status.success());

        let before2 = capture_tree(&root).unwrap();
        std::fs::write(root.join("forced.secret"), "s1\n").unwrap();
        let after2 = capture_tree(&root).unwrap();
        restore_tree(
            &root,
            &GitUndoEntry {
                before_tree: before2,
                after_tree: after2,
            },
        )
        .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("forced.secret")).unwrap(), "s0\n");
    }

    #[test]
    fn restore_tree_fails_closed_on_changed_or_added_gitlink_without_mutating_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        // Set up an initial tracked file and a nested git repo committed as a 160000 gitlink.
        std::fs::write(root.join("keep.txt"), "v0\n").unwrap();
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        init_repo(&sub);
        std::fs::write(sub.join("inner.txt"), "inner-v0\n").unwrap();
        assert!(git_cmd(&sub).args(["add", "inner.txt"]).output().unwrap().status.success());
        assert!(git_cmd(&sub).args(["commit", "-q", "-m", "sub init"]).output().unwrap().status.success());

        assert!(git_cmd(&root).args(["add", "keep.txt", "sub"]).output().unwrap().status.success());
        assert!(git_cmd(&root).args(["commit", "-q", "-m", "root init"]).output().unwrap().status.success());

        // Case A: modified gitlink (160000 -> 160000) alongside regular edits and a new file.
        let before_mod = capture_tree(&root).unwrap();
        std::fs::write(root.join("keep.txt"), "v1\n").unwrap();
        std::fs::write(root.join("new_file.txt"), "created\n").unwrap();
        std::fs::write(sub.join("inner.txt"), "inner-v1\n").unwrap();
        assert!(git_cmd(&sub).args(["add", "inner.txt"]).output().unwrap().status.success());
        assert!(git_cmd(&sub).args(["commit", "-q", "-m", "sub v1"]).output().unwrap().status.success());
        let after_mod = capture_tree(&root).unwrap();

        let err = restore_tree(
            &root,
            &GitUndoEntry {
                before_tree: before_mod,
                after_tree: after_mod,
            },
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            err,
            "Cannot undo: nested git repository or submodule 'sub' was changed; revert it manually."
        );
        // Must have failed BEFORE mutating any other files.
        assert_eq!(std::fs::read_to_string(root.join("keep.txt")).unwrap(), "v1\n");
        assert!(root.join("new_file.txt").exists());
        assert_eq!(std::fs::read_to_string(sub.join("inner.txt")).unwrap(), "inner-v1\n");

        // Case B: newly added nested git repo (000000 -> 160000, status A).
        let before_add = capture_tree(&root).unwrap();
        std::fs::write(root.join("keep.txt"), "v2\n").unwrap();
        let nested_new = root.join("nested_new");
        std::fs::create_dir_all(&nested_new).unwrap();
        init_repo(&nested_new);
        std::fs::write(nested_new.join("important.txt"), "precious\n").unwrap();
        assert!(git_cmd(&nested_new).args(["add", "important.txt"]).output().unwrap().status.success());
        assert!(git_cmd(&nested_new).args(["commit", "-q", "-m", "nested init"]).output().unwrap().status.success());
        let after_add = capture_tree(&root).unwrap();

        let err_add = restore_tree(
            &root,
            &GitUndoEntry {
                before_tree: before_add,
                after_tree: after_add,
            },
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            err_add,
            "Cannot undo: nested git repository or submodule 'nested_new' was changed; revert it manually."
        );
        // Nested repo must NOT have been deleted by remove_dir_all, and keep.txt untouched.
        assert_eq!(
            std::fs::read_to_string(nested_new.join("important.txt")).unwrap(),
            "precious\n"
        );
        assert_eq!(std::fs::read_to_string(root.join("keep.txt")).unwrap(), "v2\n");
    }

    #[test]
    fn restore_tree_reaps_checkout_index_and_surfaces_stderr_on_broken_pipe() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        init_repo(&root);

        // Create >600 files with long paths (~150 bytes each => >90 KiB total,
        // exceeding the 64 KiB Linux pipe buffer) so early child exit triggers
        // EPIPE while `restore_tree` is still writing paths to `checkout-index --stdin`.
        let sub_dir = root.join(format!("dir_{}", "a".repeat(120)));
        std::fs::create_dir_all(&sub_dir).unwrap();
        let count = 650usize;
        for i in 0..count {
            std::fs::write(
                sub_dir.join(format!("file_{i:04}.txt")),
                format!("before-{i}\n"),
            )
            .unwrap();
        }

        let before_tree = capture_tree(&root).unwrap();

        // Find the loose blob SHA for the first file in `before_tree` and remove it
        // after capturing `after_tree` so `checkout-index` fails immediately on the
        // very first path while `diff-tree` and `read-tree` still succeed.
        let first_rel = format!("dir_{}/file_0000.txt", "a".repeat(120));
        let blob_out = git_cmd(&root)
            .args(["rev-parse", &format!("{before_tree}:{first_rel}")])
            .output()
            .unwrap();
        assert!(blob_out.status.success());
        let blob_sha = String::from_utf8(blob_out.stdout).unwrap().trim().to_string();

        for i in 0..count {
            std::fs::write(
                sub_dir.join(format!("file_{i:04}.txt")),
                format!("after-{i}\n"),
            )
            .unwrap();
        }
        let after_tree = capture_tree(&root).unwrap();

        let loose_blob = root
            .join(".git/objects")
            .join(&blob_sha[..2])
            .join(&blob_sha[2..]);
        assert!(loose_blob.is_file(), "expected loose blob at {}", loose_blob.display());
        // Make writable before removing (git writes loose objects 0o444).
        let mut perms = std::fs::metadata(&loose_blob).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&loose_blob, perms).unwrap();
        std::fs::remove_file(&loose_blob).unwrap();

        let err = restore_tree(
            &root,
            &GitUndoEntry {
                before_tree,
                after_tree,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("git checkout-index failed:"),
            "expected git checkout-index stderr instead of BrokenPipe, got: {err}"
        );
        assert!(
            !err.to_ascii_lowercase().contains("broken pipe"),
            "must surface git stderr rather than BrokenPipe, got: {err}"
        );
    }
}
