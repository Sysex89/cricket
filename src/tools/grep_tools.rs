use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::Tool;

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
        r#"{"pattern": "string (required) - Regex pattern to search for", "path": "string (required) - Path to search (file or directory)", "max_matches": "number (optional, default: 50) - Maximum number of matches to return", "recursive": "boolean (optional, default: true) - Search recursively in directories", "case_sensitive": "boolean (optional, default: false) - Case-sensitive search", "include": "string (optional) - File pattern to include (e.g., '*.rs')", "exclude": "string (optional) - File pattern to exclude"}"#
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
                "include": {"type": "string", "description": "Only search paths containing this substring (e.g. '.rs')"},
                "exclude": {"type": "string", "description": "Skip names containing this substring"}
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

    let mut results = Vec::new();
    let mut total_matches = 0usize;

    if search_path.is_file() {
        // Search in a single file
        let content = fs::read_to_string(search_path)
            .with_context(|| format!("Failed to read file: {}", path))?;

        let matches = find_matches_in_content(pattern, &content, case_sensitive, &search_path.to_string_lossy());
        results.extend(matches);
        total_matches += results.len();
    } else if search_path.is_dir() {
        // Search in directory
        let mut files_to_search = Vec::new();
        collect_files(search_path, &mut files_to_search, recursive, include_pattern, exclude_pattern)?;

        for file_path in files_to_search {
            if total_matches >= max_matches {
                break;
            }

            let content = match fs::read_to_string(&file_path) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("Failed to read file {}: {}", file_path.display(), e);
                    continue;
                }
            };

            let matches = find_matches_in_content(
                pattern,
                &content,
                case_sensitive,
                &file_path.to_string_lossy(),
            );

            let remaining = max_matches.saturating_sub(total_matches);
            let new_matches: Vec<_> = matches.into_iter().take(remaining).collect();
            let new_matches_len = new_matches.len();
            results.extend(new_matches);
            total_matches += new_matches_len;
        }
    }

    // Format results
    let mut output = String::new();
    let search_type = if case_sensitive {
        "case-sensitive"
    } else {
        "case-insensitive"
    };
    output.push_str(&format!(
        "=== Found {} matches for '{}' in '{}' ({} search) ===\n",
        results.len(),
        pattern,
        path,
        search_type
    ));

    if results.is_empty() {
        output.push_str("No matches found.");
    } else {
        for (file, line_num, line) in results {
            output.push_str(&format!("{}:{}: {}\n", file, line_num, line));
        }

        if total_matches > max_matches {
            output.push_str(&format!("\n... ({} more matches truncated)", total_matches - max_matches));
        }
    }

    Ok(output)
}

/// Find matches in file content
fn find_matches_in_content(
    pattern: &str,
    content: &str,
    case_sensitive: bool,
    file_path: &str,
) -> Vec<(String, usize, String)> {
    use regex::Regex;

    let regex_pattern = if case_sensitive {
        pattern.to_string()
    } else {
        format!(r"(?i){}", pattern)
    };

    let regex = match Regex::new(&regex_pattern) {
        Ok(r) => r,
        Err(_) => {
            // Fall back to simple string search
            let needle = if case_sensitive {
                pattern.to_lowercase()
            } else {
                pattern.to_string()
            };

            let mut results = Vec::new();
            for (i, line) in content.lines().enumerate() {
                let line_num = i + 1;
                if line.contains(&needle) {
                    results.push((file_path.to_string(), line_num, line.to_string()));
                }
            }
            return results;
        }
    };

    let mut results = Vec::new();
    for (i, line) in content.lines().enumerate() {
        let line_num = i + 1;
        if regex.is_match(line) {
            results.push((file_path.to_string(), line_num, line.to_string()));
        }
    }

    results
}

/// Collect files to search recursively
fn collect_files(
    dir: &Path,
    files: &mut Vec<PathBuf>,
    recursive: bool,
    include_pattern: Option<&str>,
    exclude_pattern: Option<&str>,
) -> Result<()> {
    let entries = fs::read_dir(dir)?;

    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        // Never follow recursive symlinks: they can escape the root or cycle.
        if entry.file_type()?.is_symlink() || crate::security::is_secret_path(&path) {
            continue;
        }

        // Skip hidden files/directories and well-known build/dependency dirs.
        if let Some(name_os) = path.file_name() {
            if let Some(name) = name_os.to_str() {
                if name.starts_with('.') || (path.is_dir() && super::is_ignored_dir(name)) {
                    continue;
                }
            }
        }

        // Check exclude pattern
        if let Some(exclude) = exclude_pattern {
            if let Some(name_os) = path.file_name() {
                if let Some(name) = name_os.to_str() {
                    if name.contains(exclude) {
                        continue;
                    }
                }
            }
        }

        if path.is_dir() {
            if recursive {
                collect_files(&path, files, recursive, include_pattern, exclude_pattern)?;
            }
        } else if path.is_file() {
            // Check include pattern
            let include = include_pattern
                .map(|p| path.to_string_lossy().contains(p))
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
}
