use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::{offload::truncate_or_offload, Tool};

/// Hard cap on characters returned from a grep search, regardless of match count
/// (guards against minified files or very long lines blowing up context).
const MAX_GREP_OUTPUT_CHARS: usize = 16_000;

/// Tool for searching files with patterns (grep-like functionality)
#[derive(Debug, Clone)]
pub struct GrepTool;

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &str {
        "grep"
    }

    fn description(&self) -> &str {
        "Search for a pattern in files"
    }

    fn parameters(&self) -> &str {
        r#"{"pattern": "string (required) - Regex pattern to search for", "path": "string (required) - Path to search (file or directory)", "max_matches": "number (optional, default: 50) - Maximum number of matches to return", "recursive": "boolean (optional, default: true) - Search recursively in directories", "case_sensitive": "boolean (optional, default: false) - Case-sensitive search", "include": "string (optional) - Glob ('*'/'?', relative path if containing '/') or relative-path substring to include (e.g., '*.rs')", "exclude": "string (optional) - Glob ('*'/'?', relative path if containing '/') or relative-path substring to exclude (e.g., '*.log')"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern to search for"},
                "path": {"type": "string", "description": "File or directory to search"},
                "max_matches": {"type": "integer", "description": "Maximum matches to return"},
                "recursive": {"type": "boolean", "description": "Recurse into directories"},
                "case_sensitive": {"type": "boolean", "description": "Case-sensitive search"},
                "include": {"type": "string", "description": "Only search files matching this glob (supports '*' and '?'; matches relative path if it contains '/') or relative-path substring (e.g. '*.rs', 'src/*.rs', '.rs')"},
                "exclude": {"type": "string", "description": "Skip files or directories matching this glob (supports '*' and '?'; matches relative path if it contains '/') or relative-path substring (e.g. '*.log', 'b*')"}
            },
            "required": ["pattern", "path"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let pattern = args
            .get("pattern")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: pattern"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'pattern' must be a string"))?;

        let search_path = args
            .get("path")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: path"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?;

        let max_matches = args
            .get("max_matches")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(50);

        let recursive = args
            .get("recursive")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let case_sensitive = args
            .get("case_sensitive")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let include_pattern = args
            .get("include")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let exclude_pattern = args
            .get("exclude")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        grep_search(
            pattern,
            search_path,
            max_matches,
            recursive,
            case_sensitive,
            include_pattern.as_deref(),
            exclude_pattern.as_deref(),
        )
        .await
    }
}

/// Search for a pattern in files
pub async fn grep_search(
    pattern: &str,
    path: &str,
    max_matches: usize,
    recursive: bool,
    case_sensitive: bool,
    include_pattern: Option<&str>,
    exclude_pattern: Option<&str>,
) -> Result<String> {
    let search_path = Path::new(path);
    if crate::security::is_secret_path(search_path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    if !search_path.exists() {
        return Err(anyhow::anyhow!("Path not found: {}", path));
    }

    let matcher = PatternMatcher::new(pattern, case_sensitive);
    let mut results = Vec::new();
    let mut truncated = false;
    let mut extra_matches = 0usize;
    let mut unscanned_files = false;

    if search_path.is_file() {
        // Search in a single file
        let content = fs::read_to_string(search_path)
            .with_context(|| format!("Failed to read file: {}", path))?;

        let matches =
            find_matches_with_matcher(&matcher, &content, &search_path.to_string_lossy());
        if matches.len() > max_matches {
            truncated = true;
            extra_matches = matches.len() - max_matches;
        }
        results.extend(matches.into_iter().take(max_matches));
    } else if search_path.is_dir() {
        // Search in directory
        let mut files_to_search = Vec::new();
        collect_files(
            search_path,
            search_path,
            &mut files_to_search,
            recursive,
            include_pattern,
            exclude_pattern,
        )?;
        files_to_search.sort();

        for (idx, file_path) in files_to_search.iter().enumerate() {
            let content = match fs::read_to_string(file_path) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("Failed to read file {}: {}", file_path.display(), e);
                    continue;
                }
            };

            let matches =
                find_matches_with_matcher(&matcher, &content, &file_path.to_string_lossy());

            let remaining = max_matches.saturating_sub(results.len());
            if matches.len() > remaining {
                truncated = true;
                extra_matches += matches.len() - remaining;
                results.extend(matches.into_iter().take(remaining));
                if idx + 1 < files_to_search.len() {
                    unscanned_files = true;
                }
                break;
            }

            results.extend(matches);
        }
    }

    // Format results
    let mut output = String::new();
    let search_type = if case_sensitive {
        "case-sensitive"
    } else {
        "case-insensitive"
    };

    if truncated {
        let seen_total = results.len() + extra_matches;
        let plus = if unscanned_files { "+" } else { "" };
        output.push_str(&format!(
            "=== Showing {} of {}{} matches for '{}' in '{}' ({} search) ===\n",
            results.len(),
            seen_total,
            plus,
            pattern,
            path,
            search_type
        ));
    } else {
        output.push_str(&format!(
            "=== Found {} matches for '{}' in '{}' ({} search) ===\n",
            results.len(),
            pattern,
            path,
            search_type
        ));
    }

    if results.is_empty() && !truncated {
        output.push_str("No matches found.");
    } else {
        for (file, line_num, line) in &results {
            output.push_str(&format!("{}:{}: {}\n", file, line_num, line));
        }

        if truncated {
            let plus = if unscanned_files { "+" } else { "" };
            let match_word = if extra_matches == 1 && !unscanned_files {
                "match"
            } else {
                "matches"
            };
            if results.is_empty() {
                output.push_str(&format!(
                    "... ({}{} {} truncated; max_matches is 0)",
                    extra_matches, plus, match_word
                ));
            } else if unscanned_files {
                output.push_str(&format!(
                    "\n... ({}+ more {} truncated; stopped at max_matches={})",
                    extra_matches, match_word, max_matches
                ));
            } else {
                output.push_str(&format!(
                    "\n... ({} more {} truncated)",
                    extra_matches, match_word
                ));
            }
        }
    }

    Ok(truncate_or_offload("grep", &output, MAX_GREP_OUTPUT_CHARS))
}

enum PatternMatcher<'a> {
    Regex(regex::Regex),
    LiteralSensitive(&'a str),
    LiteralInsensitive(String),
}

impl<'a> PatternMatcher<'a> {
    fn new(pattern: &'a str, case_sensitive: bool) -> Self {
        let regex_pattern = if case_sensitive {
            pattern.to_string()
        } else {
            format!(r"(?i){}", pattern)
        };

        match regex::Regex::new(&regex_pattern) {
            Ok(re) => Self::Regex(re),
            Err(_) if case_sensitive => Self::LiteralSensitive(pattern),
            Err(_) => Self::LiteralInsensitive(pattern.to_lowercase()),
        }
    }

    fn is_match(&self, line: &str) -> bool {
        match self {
            Self::Regex(re) => re.is_match(line),
            Self::LiteralSensitive(needle) => line.contains(needle),
            Self::LiteralInsensitive(needle) => line.to_lowercase().contains(needle),
        }
    }
}

/// Find matches in file content using a pre-compiled matcher
fn find_matches_with_matcher(
    matcher: &PatternMatcher<'_>,
    content: &str,
    file_path: &str,
) -> Vec<(String, usize, String)> {
    let mut results = Vec::new();
    for (i, line) in content.lines().enumerate() {
        let line_num = i + 1;
        if matcher.is_match(line) {
            results.push((file_path.to_string(), line_num, line.to_string()));
        }
    }

    results
}

#[cfg(test)]
fn find_matches_in_content(
    pattern: &str,
    content: &str,
    case_sensitive: bool,
    file_path: &str,
) -> Vec<(String, usize, String)> {
    let matcher = PatternMatcher::new(pattern, case_sensitive);
    find_matches_with_matcher(&matcher, content, file_path)
}

/// Match `text` against a simple glob supporting `*` (any sequence of
/// characters) and `?` (any single character). Uses an iterative two-pointer
/// algorithm to avoid catastrophic backtracking.
fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }

    pi == p.len()
}

fn matches_filter(pattern: &str, name: &str, rel_path: &str) -> bool {
    if pattern.contains('*') || pattern.contains('?') {
        if pattern.contains('/') {
            glob_match(pattern, rel_path)
        } else {
            glob_match(pattern, name)
        }
    } else {
        rel_path.contains(pattern)
    }
}

/// Collect files to search recursively
fn collect_files(
    root: &Path,
    dir: &Path,
    files: &mut Vec<PathBuf>,
    recursive: bool,
    include_pattern: Option<&str>,
    exclude_pattern: Option<&str>,
) -> Result<()> {
    let entries = fs::read_dir(dir)?;

    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                log::warn!("Failed to read directory entry in {}: {}", dir.display(), e);
                continue;
            }
        };
        let path = entry.path();
        // Never follow recursive symlinks: they can escape the root or cycle.
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(e) => {
                log::warn!("Failed to inspect {}: {}", path.display(), e);
                continue;
            }
        };
        if file_type.is_symlink() || crate::security::is_secret_path(&path) {
            continue;
        }

        let name = path
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        // Skip hidden files/directories and well-known build/dependency dirs.
        if !name.is_empty()
            && (name.starts_with('.') || (file_type.is_dir() && super::is_ignored_dir(&name)))
        {
            continue;
        }

        let rel_path = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");

        // Check exclude pattern
        if let Some(exclude) = exclude_pattern {
            if matches_filter(exclude, &name, &rel_path) {
                continue;
            }
        }

        if file_type.is_dir() {
            if recursive {
                if let Err(e) = collect_files(
                    root,
                    &path,
                    files,
                    recursive,
                    include_pattern,
                    exclude_pattern,
                ) {
                    log::warn!("Failed to read directory {}: {}", path.display(), e);
                }
            }
        } else if file_type.is_file() {
            // Check include pattern
            let include = include_pattern
                .map(|p| matches_filter(p, &name, &rel_path))
                .unwrap_or(true);
            if include {
                files.push(path);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fixture() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("cricket-grep-{}-{}", std::process::id(), n));
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("a.rs"), "fn main() {\n    // TODO: refactor\n}\n").unwrap();
        fs::write(dir.join("b.txt"), "nothing to see\nTODO lowercase test todo\n").unwrap();
        fs::write(dir.join("sub/c.rs"), "// TODO deeper\nlet x = 1;\n").unwrap();
        dir
    }

    #[tokio::test]
    async fn finds_matches_with_file_and_line() {
        let dir = fixture();
        let out = grep_search("TODO", dir.to_str().unwrap(), 50, true, true, None, None)
            .await
            .unwrap();
        assert!(out.contains("a.rs:2"));
        assert!(out.contains("c.rs:1"));
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn build_dirs_are_not_searched() {
        let dir = fixture();
        // A match buried in target/ must be skipped during a recursive search.
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::write(dir.join("target/generated.rs"), "// TODO in build output\n").unwrap();

        let out = grep_search("TODO", dir.to_str().unwrap(), 50, true, true, None, None)
            .await
            .unwrap();
        assert!(out.contains("a.rs"));
        assert!(!out.contains("generated.rs"), "should not search target/");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn case_sensitivity_is_respected() {
        let dir = fixture();
        // Case-sensitive "todo" should match only the lowercase occurrence.
        let sensitive = grep_search("todo", dir.to_str().unwrap(), 50, true, true, None, None)
            .await
            .unwrap();
        assert!(sensitive.contains("b.txt"));
        assert!(!sensitive.contains("a.rs"));
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn include_filter_limits_files() {
        let dir = fixture();
        let out = grep_search("TODO", dir.to_str().unwrap(), 50, true, false, Some(".rs"), None)
            .await
            .unwrap();
        assert!(out.contains("a.rs"));
        assert!(!out.contains("b.txt"));
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn no_matches_reports_cleanly() {
        let dir = fixture();
        let out = grep_search("zzz_not_here", dir.to_str().unwrap(), 50, true, false, None, None)
            .await
            .unwrap();
        assert!(out.contains("No matches found"));
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn regex_pattern_works() {
        let dir = fixture();
        let out = grep_search(r"fn \w+\(", dir.to_str().unwrap(), 50, true, true, None, None)
            .await
            .unwrap();
        assert!(out.contains("a.rs:1"));
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn searching_a_single_file_works() {
        let dir = fixture();
        let file = dir.join("a.rs");
        let out = grep_search("main", file.to_str().unwrap(), 50, false, true, None, None)
            .await
            .unwrap();
        assert!(out.contains("a.rs:1"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn invalid_regex_fallback_case_sensitive() {
        let content = "call Foo(1)\ncall foo(2)\ncall FOO(3)\nlet v = args[i];\nlet w = ARGS[I];\n";

        let paren_matches = find_matches_in_content("Foo(", content, true, "test.rs");
        assert_eq!(paren_matches.len(), 1);
        assert_eq!(paren_matches[0].1, 1);
        assert!(paren_matches[0].2.contains("Foo(1)"));

        let bracket_matches = find_matches_in_content("args[i", content, true, "test.rs");
        assert_eq!(bracket_matches.len(), 1);
        assert_eq!(bracket_matches[0].1, 4);
    }

    #[test]
    fn invalid_regex_fallback_case_insensitive() {
        let content = "call Foo(1)\ncall foo(2)\ncall FOO(3)\nno match here\n";

        let matches = find_matches_in_content("foo(", content, false, "test.rs");
        let lines: Vec<usize> = matches.iter().map(|m| m.1).collect();
        assert_eq!(lines, vec![1, 2, 3]);

        let upper_query = find_matches_in_content("FOO(", content, false, "test.rs");
        let upper_lines: Vec<usize> = upper_query.iter().map(|m| m.1).collect();
        assert_eq!(upper_lines, vec![1, 2, 3]);
    }

    #[tokio::test]
    async fn single_file_respects_max_matches_and_reports_truncation() {
        let dir = fixture();
        let file = dir.join("many.txt");
        fs::write(
            &file,
            "hit 1\nhit 2\nhit 3\nhit 4\nhit 5\n",
        )
        .unwrap();

        let out = grep_search("hit", file.to_str().unwrap(), 2, false, true, None, None)
            .await
            .unwrap();
        let file_prefix = format!("{}:", file.to_string_lossy());
        let match_lines: Vec<&str> = out.lines().filter(|l| l.starts_with(&file_prefix)).collect();
        assert_eq!(match_lines.len(), 2, "should cap output to max_matches: {out}");
        assert!(out.contains("hit 1") && out.contains("hit 2"));
        assert!(!out.contains("hit 3"));
        assert!(
            out.contains("3 more matches truncated"),
            "should report exact omitted count: {out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn directory_grep_truncates_within_single_file_and_reports_notice() {
        let dir = std::env::temp_dir().join(format!(
            "cricket-grep-dir-one-{}-{}",
            std::process::id(),
            1
        ));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("only.txt"), "hit 1\nhit 2\nhit 3\nhit 4\n").unwrap();

        let out = grep_search("hit", dir.to_str().unwrap(), 2, true, true, None, None)
            .await
            .unwrap();
        let match_lines: Vec<&str> = out.lines().filter(|l| l.contains("only.txt:")).collect();
        assert_eq!(match_lines.len(), 2, "got: {out}");
        assert!(
            out.contains("2 more matches truncated"),
            "directory search must emit truncation notice: {out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn directory_grep_truncates_across_multiple_files_and_reports_notice() {
        let dir = std::env::temp_dir().join(format!(
            "cricket-grep-dir-multi-{}-{}",
            std::process::id(),
            1
        ));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("01.txt"), "hit a1\nhit a2\n").unwrap();
        fs::write(dir.join("02.txt"), "hit b1\nhit b2\n").unwrap();
        fs::write(dir.join("03.txt"), "hit c1\n").unwrap();

        // Exact boundary on file 1 (2 matches), with additional matches in file 2 & 3.
        let out_boundary = grep_search("hit", dir.to_str().unwrap(), 2, true, true, None, None)
            .await
            .unwrap();
        let match_lines: Vec<&str> = out_boundary.lines().filter(|l| l.contains(".txt:")).collect();
        assert_eq!(match_lines.len(), 2, "got: {out_boundary}");
        assert!(
            out_boundary.contains("truncated"),
            "must report truncation when later files also match: {out_boundary}"
        );

        // Mid-file overflow in file 2 with unscanned file 3 remaining.
        let out_mid = grep_search("hit", dir.to_str().unwrap(), 3, true, true, None, None)
            .await
            .unwrap();
        let match_lines_mid: Vec<&str> = out_mid.lines().filter(|l| l.contains(".txt:")).collect();
        assert_eq!(match_lines_mid.len(), 3, "got: {out_mid}");
        assert!(
            out_mid.contains("1+ more matches truncated"),
            "should indicate unscanned files may contain more matches: {out_mid}"
        );

        // Exact fit (5 matches total, max_matches = 5): no truncation notice.
        let out_exact = grep_search("hit", dir.to_str().unwrap(), 5, true, true, None, None)
            .await
            .unwrap();
        assert!(
            !out_exact.contains("truncated"),
            "should not claim truncation when all matches fit: {out_exact}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn max_matches_zero_is_handled_without_misleading_output() {
        let dir = fixture();
        let file = dir.join("a.rs");

        // File has matches, but max_matches == 0: must not claim "No matches found."
        let with_hits = grep_search("TODO", file.to_str().unwrap(), 0, false, true, None, None)
            .await
            .unwrap();
        assert!(!with_hits.contains("No matches found"), "got: {with_hits}");
        assert!(!with_hits.contains("a.rs:2"), "should emit zero match lines: {with_hits}");
        assert!(with_hits.contains("truncated"), "got: {with_hits}");

        // File has no matches and max_matches == 0: legitimately no matches.
        let no_hits = grep_search("zzz_absent", file.to_str().unwrap(), 0, false, true, None, None)
            .await
            .unwrap();
        assert!(no_hits.contains("No matches found"), "got: {no_hits}");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn long_matching_lines_are_bounded_by_output_cap() {
        let dir = fixture();
        let file = dir.join("minified.js");
        let long_line = format!("const needle = \"{}\";\n", "x".repeat(40_000));
        fs::write(&file, &long_line).unwrap();

        let out = grep_search("needle", file.to_str().unwrap(), 50, false, true, None, None)
            .await
            .unwrap();
        assert!(
            out.chars().count() <= MAX_GREP_OUTPUT_CHARS + 200,
            "output length {} exceeded cap",
            out.chars().count()
        );
        assert!(
            out.contains("characters truncated"),
            "expected output truncation marker, got len={}",
            out.len()
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn glob_match_basic_and_non_backtracking() {
        assert!(glob_match("*.rs", "main.rs"));
        assert!(glob_match("*.rs", ".rs"));
        assert!(!glob_match("*.rs", "notes.rs.bak"));
        assert!(glob_match("sub/*.rs", "sub/lib.rs"));
        assert!(!glob_match("sub/*.rs", "other/lib.rs"));
        assert!(glob_match("a?c", "abc"));
        assert!(!glob_match("a?c", "ac"));
        assert!(!glob_match("a?c", "abbc"));
        assert!(glob_match("***", ""));
        assert!(!glob_match("a*a*a*a*a*b", &"a".repeat(30)));
    }

    #[tokio::test]
    async fn include_glob_matches_extension_and_skips_suffix_variants() {
        let dir = fixture();
        fs::write(dir.join("notes.rs.bak"), "// TODO backup\n").unwrap();

        let out = grep_search("TODO", dir.to_str().unwrap(), 50, true, false, Some("*.rs"), None)
            .await
            .unwrap();
        assert!(out.contains("a.rs:2"), "got: {out}");
        assert!(out.contains("c.rs:1"), "got: {out}");
        assert!(!out.contains("b.txt"), "got: {out}");
        assert!(!out.contains("notes.rs.bak"), "got: {out}");

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn include_glob_with_slash_matches_relative_path() {
        let dir = fixture();
        let out = grep_search(
            "TODO",
            dir.to_str().unwrap(),
            50,
            true,
            false,
            Some("sub/*.rs"),
            None,
        )
        .await
        .unwrap();
        assert!(out.contains("c.rs:1"), "got: {out}");
        assert!(!out.contains("a.rs"), "got: {out}");
        assert!(!out.contains("b.txt"), "got: {out}");

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn include_substring_ignores_search_root_directory_name() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cricket-grep-root.rs-{}-{}",
            std::process::id(),
            n
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("match.rs"), "// TODO rust\n").unwrap();
        fs::write(dir.join("ignore.txt"), "// TODO text\n").unwrap();

        let out = grep_search("TODO", dir.to_str().unwrap(), 50, true, false, Some(".rs"), None)
            .await
            .unwrap();
        assert!(out.contains("match.rs:1"), "got: {out}");
        assert!(!out.contains("ignore.txt"), "got: {out}");

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn exclude_glob_skips_matching_files_and_dirs() {
        let dir = fixture();
        fs::write(dir.join("app.log"), "TODO log\n").unwrap();
        fs::create_dir_all(dir.join("build_cache")).unwrap();
        fs::write(dir.join("build_cache/out.rs"), "// TODO cached\n").unwrap();

        let no_logs = grep_search("TODO", dir.to_str().unwrap(), 50, true, false, None, Some("*.log"))
            .await
            .unwrap();
        assert!(no_logs.contains("a.rs"), "got: {no_logs}");
        assert!(!no_logs.contains("app.log"), "got: {no_logs}");

        let no_b = grep_search("TODO", dir.to_str().unwrap(), 50, true, false, None, Some("b*"))
            .await
            .unwrap();
        assert!(no_b.contains("a.rs"), "got: {no_b}");
        assert!(!no_b.contains("b.txt"), "got: {no_b}");
        assert!(!no_b.contains("build_cache"), "got: {no_b}");

        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn skips_unreadable_subdirectory_and_keeps_sibling_results() {
        use std::os::unix::fs::PermissionsExt;

        let dir = fixture();
        let locked = dir.join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::write(locked.join("hidden.rs"), "// TODO locked\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

        // When running as root (or with CAP_DAC_OVERRIDE), 0o000 may remain readable.
        if fs::read_dir(&locked).is_ok() {
            fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
            fs::remove_dir_all(&dir).ok();
            return;
        }

        let res = grep_search("TODO", dir.to_str().unwrap(), 50, true, false, None, None).await;
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        let out = res.unwrap();
        assert!(out.contains("a.rs:2"), "got: {out}");
        assert!(out.contains("c.rs:1"), "got: {out}");
        assert!(!out.contains("hidden.rs"), "got: {out}");

        fs::remove_dir_all(&dir).ok();
    }
}
