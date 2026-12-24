use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;

use super::{truncate_output, Tool};
use crate::security::is_secret_path;

/// Default number of lines returned when no explicit limit is given, so a huge
/// file doesn't blow the token budget. The model can request more via offset.
const DEFAULT_READ_LINES: usize = 2_000;

/// Hard cap on characters returned from a read, regardless of line count
/// (guards against files with very long lines).
const MAX_FILE_OUTPUT_CHARS: usize = 16_000;

/// Tool for reading files
#[derive(Debug, Clone)]
pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        "Read the content of a file"
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - Path to the file", "offset": "number (optional, default: 0) - Line number to start from", "limit": "number (optional, default: null) - Maximum number of lines to read"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "offset": {"type": "integer", "description": "Line number to start from (0-based)"},
                "limit": {"type": "integer", "description": "Maximum number of lines to read"}
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = args
            .get("path")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: path"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?;

        if is_secret_path(std::path::Path::new(path)) {
            anyhow::bail!("Access to secrets/keys is blocked");
        }

        let offset: Option<usize> = args
            .get("offset")
            .and_then(|v| v.as_u64())
            .map(|v| usize::try_from(v).unwrap_or(usize::MAX));

        let limit: Option<usize> = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|v| usize::try_from(v).unwrap_or(usize::MAX));

        read_file(path, offset.unwrap_or(0), limit).await
    }
}

/// Tool for writing files
#[derive(Debug, Clone)]
pub struct WriteFileTool;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }

    fn description(&self) -> &str {
        "Write content to a file"
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - Path to the file", "content": "string (required) - Content to write", "overwrite": "boolean (optional, default: false) - Whether to overwrite existing file"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "content": {"type": "string", "description": "Full content to write"},
                "overwrite": {"type": "boolean", "description": "Overwrite if the file already exists"}
            },
            "required": ["path", "content"]
        })
    }

    fn is_destructive(&self) -> bool {
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = args
            .get("path")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: path"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?;

        if is_secret_path(std::path::Path::new(path)) {
            anyhow::bail!("Access to secrets/keys is blocked");
        }

        let content = args
            .get("content")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: content"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'content' must be a string"))?;

        let overwrite = args
            .get("overwrite")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        write_file(path, content, overwrite).await
    }
}

/// Tool for making a targeted, in-place edit to an existing file.
#[derive(Debug, Clone)]
pub struct EditFileTool;

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &str {
        "edit_file"
    }

    fn description(&self) -> &str {
        "Replace an exact snippet of text in an existing file. Prefer this over \
         write_file for changes to a file you have already read — it is cheaper \
         and safer than rewriting the whole file."
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - Path to the file", "old_string": "string (required) - Exact text to find (include surrounding context so it is unique)", "new_string": "string (required) - Replacement text", "replace_all": "boolean (optional, default: false) - Replace every occurrence"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to edit"},
                "old_string": {"type": "string", "description": "Exact text to find. Include enough surrounding lines to be unique unless replace_all is set."},
                "new_string": {"type": "string", "description": "Text to replace it with"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of requiring a single unique match"}
            },
            "required": ["path", "old_string", "new_string"]
        })
    }

    fn is_destructive(&self) -> bool {
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = args
            .get("path")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: path"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?;

        let old_string = args
            .get("old_string")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: old_string"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'old_string' must be a string"))?;

        let new_string = args
            .get("new_string")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: new_string"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'new_string' must be a string"))?;

        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        edit_file(path, old_string, new_string, replace_all).await
    }
}

/// Tool for listing files in a directory
#[derive(Debug, Clone)]
pub struct ListFilesTool;

#[async_trait]
impl Tool for ListFilesTool {
    fn name(&self) -> &str {
        "list_files"
    }

    fn description(&self) -> &str {
        "List files in a directory"
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - Path to the directory", "recursive": "boolean (optional, default: false) - List recursively", "pattern": "string (optional) - Filter by pattern"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the directory"},
                "recursive": {"type": "boolean", "description": "List recursively"},
                "pattern": {"type": "string", "description": "Only show names containing this substring"}
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = args
            .get("path")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: path"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?;

        let recursive = args
            .get("recursive")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let pattern = args
            .get("pattern")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        list_files(path, recursive, pattern.as_deref()).await
    }
}

/// Tool for deleting files
#[derive(Debug, Clone)]
pub struct DeleteFileTool;

#[async_trait]
impl Tool for DeleteFileTool {
    fn name(&self) -> &str {
        "delete_file"
    }

    fn description(&self) -> &str {
        "Delete a file"
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - Path to the file to delete"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to delete"}
            },
            "required": ["path"]
        })
    }

    fn is_destructive(&self) -> bool {
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = args
            .get("path")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: path"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?;

        delete_file(path).await
    }
}

/// Read a file with optional offset and limit
pub async fn read_file(path: &str, offset: usize, limit: Option<usize>) -> Result<String> {
    let path = PathBuf::from(path);
    if is_secret_path(&path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    if !path.exists() {
        return Err(anyhow::anyhow!("File not found: {}", path.display()));
    }

    if !path.is_file() {
        return Err(anyhow::anyhow!("Path is not a file: {}", path.display()));
    }

    let mut file = fs::File::open(&path)
        .with_context(|| format!("Failed to open file: {}", path.display()))?;

    let _metadata = fs::metadata(&path)?;

    let mut contents = String::new();
    file.read_to_string(&mut contents)?;

    // Apply offset and limit (working with lines, not bytes for text files)
    let lines: Vec<&str> = contents.lines().collect();

    let line_count = lines.len();
    let start = offset.min(line_count);
    let end = match limit {
        Some(l) => start.saturating_add(l).min(line_count),
        None => start.saturating_add(DEFAULT_READ_LINES).min(line_count),
    };

    let selected_lines: Vec<&str> = lines[start..end].to_vec();
    let result = selected_lines.join("\n");

    let mut output = String::new();
    if start == end {
        output.push_str(&format!(
            "=== File: {} ({} lines total, showing 0 lines) ===\n",
            path.display(),
            line_count,
        ));
    } else {
        let showing_start = start + 1;
        let showing_end = end;
        output.push_str(&format!(
            "=== File: {} ({} lines total, showing lines {}-{}) ===\n",
            path.display(),
            line_count,
            showing_start,
            showing_end
        ));
    }
    output.push_str(&result);

    // Add indicator if not all lines were shown.
    if end < line_count {
        output.push_str(&format!(
            "\n... ({} more lines; use offset={} to continue)",
            line_count - end,
            end
        ));
    }

    Ok(truncate_output(&output, MAX_FILE_OUTPUT_CHARS))
}

/// Write content to a file
pub async fn write_file(path: &str, content: &str, overwrite: bool) -> Result<String> {
    let path = PathBuf::from(path);
    if is_secret_path(&path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    // Check if file exists and overwrite is false
    if path.exists() && !overwrite {
        return Err(anyhow::anyhow!(
            "File already exists: {}. Use overwrite=true to replace it.",
            path.display()
        ));
    }

    // Create parent directories if they don't exist
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory: {}", parent.display()))?;
        }
    }

    fs::write(&path, content)
        .with_context(|| format!("Failed to write file: {}", path.display()))?;

    Ok(format!("Successfully wrote {} bytes to {}", content.len(), path.display()))
}

/// Apply a find-and-replace edit to an existing file.
///
/// By default the match must be unique: this protects against an ambiguous
/// `old_string` silently rewriting the wrong location. Pass `replace_all` to
/// change every occurrence.
pub async fn edit_file(
    path: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<String> {
    let path = PathBuf::from(path);
    if is_secret_path(&path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    if !path.exists() {
        return Err(anyhow::anyhow!("File not found: {}", path.display()));
    }
    if !path.is_file() {
        return Err(anyhow::anyhow!("Path is not a file: {}", path.display()));
    }
    if old_string.is_empty() {
        return Err(anyhow::anyhow!(
            "old_string must not be empty. To create a file, use write_file."
        ));
    }
    if old_string == new_string {
        return Err(anyhow::anyhow!(
            "old_string and new_string are identical; nothing to change."
        ));
    }

    let content = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read file: {}", path.display()))?;

    let count = content.matches(old_string).count();
    if count == 0 {
        return Err(anyhow::anyhow!(
            "old_string not found in {}. It must match the file exactly, \
             including whitespace and indentation.",
            path.display()
        ));
    }

    let updated = if replace_all {
        content.replace(old_string, new_string)
    } else {
        if count > 1 {
            return Err(anyhow::anyhow!(
                "old_string is not unique in {} ({} matches). Add surrounding \
                 lines to make it unique, or set replace_all=true.",
                path.display(),
                count
            ));
        }
        content.replacen(old_string, new_string, 1)
    };

    fs::write(&path, &updated)
        .with_context(|| format!("Failed to write file: {}", path.display()))?;

    let plural = if count == 1 { "" } else { "s" };
    Ok(format!(
        "Edited {} ({} replacement{}).",
        path.display(),
        count,
        plural
    ))
}

/// List files in a directory
pub async fn list_files(path: &str, recursive: bool, pattern: Option<&str>) -> Result<String> {
    let path = PathBuf::from(path);
    if is_secret_path(&path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    if !path.exists() {
        return Err(anyhow::anyhow!("Directory not found: {}", path.display()));
    }

    if !path.is_dir() {
        return Err(anyhow::anyhow!("Path is not a directory: {}", path.display()));
    }

    let mut output = String::new();
    output.push_str(&format!("=== Contents of {} ===\n", path.display()));

    if recursive {
        list_files_recursive(&path, &mut output, pattern, 0)?;
    } else {
        list_files_single(&path, &mut output, pattern)?;
    }

    Ok(truncate_output(&output, MAX_FILE_OUTPUT_CHARS))
}

fn list_files_single(dir: &PathBuf, output: &mut String, pattern: Option<&str>) -> Result<()> {
    let mut entries: Vec<std::fs::DirEntry> = fs::read_dir(dir)?
        .map(|e| e.map_err(|e| anyhow::anyhow!(e)))
        .collect::<Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();

        // Filter by pattern if provided
        if let Some(p) = pattern {
            if !name_str.contains(p) {
                continue;
            }
        }

        let prefix = if path.is_dir() { "📁 " } else { "📄 " };
        output.push_str(&format!("{}{}\n", prefix, name_str));
    }

    Ok(())
}

fn list_files_recursive(
    dir: &PathBuf,
    output: &mut String,
    pattern: Option<&str>,
    depth: usize,
) -> Result<()> {
    let entries = fs::read_dir(dir)?;
    let mut entries: Vec<std::fs::DirEntry> = entries
        .map(|e| e.map_err(|e| anyhow::anyhow!(e)))
        .collect::<Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());

    let indent = "  ".repeat(depth);

    for entry in entries {
        let path = entry.path();
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        let file_type = entry.file_type()?;
        let name_matches = pattern.map_or(true, |p| name.contains(p));

        if file_type.is_symlink() {
            if name_matches {
                output.push_str(&format!("{}{} (symlink, not expanded)\n", indent, name));
            }
            continue;
        }

        if file_type.is_dir() {
            // Show build/dependency dirs (when matched) but don't descend into
            // them — recursing would bury real files and waste tokens.
            if super::is_ignored_dir(&name) {
                if name_matches {
                    output.push_str(&format!("{}📁 {}/ (not expanded)\n", indent, name));
                }
                continue;
            }

            if pattern.is_some() {
                let mut child_output = String::new();
                let read_err =
                    list_files_recursive(&path, &mut child_output, pattern, depth + 1).err();
                if name_matches || !child_output.is_empty() {
                    output.push_str(&format!("{}📁 {}\n", indent, name));
                    output.push_str(&child_output);
                    if let Some(e) = read_err {
                        output.push_str(&format!("{}Error reading {}: {}\n", indent, name, e));
                    }
                }
            } else {
                output.push_str(&format!("{}📁 {}\n", indent, name));
                if let Err(e) = list_files_recursive(&path, output, pattern, depth + 1) {
                    output.push_str(&format!("{}Error reading {}: {}\n", indent, name, e));
                }
            }
        } else if name_matches {
            output.push_str(&format!("{}📄 {}\n", indent, name));
        }
    }

    Ok(())
}

/// Delete a file
pub async fn delete_file(path: &str) -> Result<String> {
    let path = PathBuf::from(path);
    if is_secret_path(&path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    if !path.exists() {
        return Err(anyhow::anyhow!("File not found: {}", path.display()));
    }

    if path.is_dir() {
        return Err(anyhow::anyhow!(
            "Path is a directory. Use a different tool to delete directories."
        ));
    }

    fs::remove_file(&path)
        .with_context(|| format!("Failed to delete file: {}", path.display()))?;

    Ok(format!("Successfully deleted {}", path.display()))
}

/// Collection of file-related tools
#[derive(Debug, Clone)]
pub struct FileTools;

impl FileTools {
    pub fn create_tools() -> Vec<Arc<dyn Tool>> {
        vec![
            Arc::new(ReadFileTool),
            Arc::new(WriteFileTool),
            Arc::new(ListFilesTool),
            Arc::new(DeleteFileTool),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cricket-file-{}-{}-{}",
            tag,
            std::process::id(),
            n
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn write_then_read_round_trips() {
        let dir = temp_dir("rw");
        let file = dir.join("note.txt");
        let p = file.to_str().unwrap();

        let msg = write_file(p, "hello\nworld", false).await.unwrap();
        assert!(msg.contains("wrote"));

        let out = read_file(p, 0, None).await.unwrap();
        assert!(out.contains("hello"));
        assert!(out.contains("world"));
        assert!(out.contains("2 lines total"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn write_refuses_existing_without_overwrite() {
        let dir = temp_dir("nooverwrite");
        let file = dir.join("a.txt");
        let p = file.to_str().unwrap();

        write_file(p, "first", false).await.unwrap();
        assert!(write_file(p, "second", false).await.is_err());

        // With overwrite it succeeds and replaces content.
        write_file(p, "second", true).await.unwrap();
        let out = read_file(p, 0, None).await.unwrap();
        assert!(out.contains("second") && !out.contains("first"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn write_creates_parent_directories() {
        let dir = temp_dir("nested");
        let file = dir.join("deep/inner/file.txt");
        let p = file.to_str().unwrap();

        write_file(p, "x", false).await.unwrap();
        assert!(file.exists());

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn read_applies_offset_and_limit() {
        let dir = temp_dir("offset");
        let file = dir.join("lines.txt");
        let p = file.to_str().unwrap();
        let body: String = (1..=10).map(|i| format!("L{}\n", i)).collect();
        write_file(p, &body, false).await.unwrap();

        let out = read_file(p, 2, Some(3)).await.unwrap();
        assert!(out.contains("L3") && out.contains("L5"));
        assert!(!out.contains("\nL2") && !out.contains("L6"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn read_caps_huge_files_and_hints_offset() {
        let dir = temp_dir("cap");
        let file = dir.join("big.txt");
        let p = file.to_str().unwrap();
        let body: String = (0..5000).map(|i| format!("{}\n", i)).collect();
        write_file(p, &body, false).await.unwrap();

        let out = read_file(p, 0, None).await.unwrap();
        assert!(out.contains("more lines"));
        assert!(out.contains("offset=2000"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn read_missing_file_errors() {
        assert!(read_file("/nonexistent/cricket/xyz.txt", 0, None).await.is_err());
    }

    #[tokio::test]
    async fn read_large_limit_and_offset_do_not_overflow() {
        let dir = temp_dir("overflow");
        let file = dir.join("lines.txt");
        let p = file.to_str().unwrap();
        write_file(p, "L1\nL2\nL3\nL4\nL5\n", false).await.unwrap();

        let from_start = read_file(p, 0, Some(usize::MAX)).await.unwrap();
        assert!(from_start.contains("showing lines 1-5"));
        assert!(from_start.contains("L1") && from_start.contains("L5"));
        assert!(!from_start.contains("more lines"));

        let from_offset = read_file(p, 2, Some(usize::MAX)).await.unwrap();
        assert!(from_offset.contains("showing lines 3-5"));
        assert!(from_offset.contains("L3") && from_offset.contains("L5"));
        assert!(!from_offset.contains("L1") && !from_offset.contains("L2"));
        assert!(!from_offset.contains("more lines"));

        let past_eof = read_file(p, usize::MAX, Some(usize::MAX)).await.unwrap();
        assert!(past_eof.contains("showing 0 lines"));

        let past_eof_default = read_file(p, usize::MAX, None).await.unwrap();
        assert!(past_eof_default.contains("showing 0 lines"));

        let mut args = HashMap::new();
        args.insert("path".to_string(), json!(p));
        args.insert("offset".to_string(), json!(2));
        args.insert("limit".to_string(), json!(u64::MAX));
        let tool_out = ReadFileTool.execute(args).await.unwrap();
        assert!(tool_out.contains("showing lines 3-5"));
        assert!(tool_out.contains("L3") && tool_out.contains("L5"));

        let empty = dir.join("empty.txt");
        let ep = empty.to_str().unwrap();
        write_file(ep, "", false).await.unwrap();
        let empty_out = read_file(ep, 0, None).await.unwrap();
        assert!(empty_out.contains("0 lines total, showing 0 lines"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn list_files_recursive_pattern_descends_and_prunes_non_matching_dirs() {
        let dir = temp_dir("list-rec-pattern");
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::create_dir_all(dir.join("a/b")).unwrap();
        fs::create_dir_all(dir.join("a/c")).unwrap();
        fs::create_dir_all(dir.join("unrelated")).unwrap();
        fs::create_dir_all(dir.join("empty")).unwrap();
        fs::create_dir_all(dir.join("target/debug")).unwrap();
        fs::create_dir_all(dir.join("node_modules/pkg")).unwrap();

        write_file(dir.join("alpha.rs").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("beta.txt").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("sub/gamma.rs").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("a/b/deep.rs").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("a/c/notes.txt").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("unrelated/readme.md").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("target/debug/gen.rs").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("node_modules/pkg/mod.rs").to_str().unwrap(), "x", false).await.unwrap();

        let p = dir.to_str().unwrap();
        let out = list_files(p, true, Some(".rs")).await.unwrap();

        assert!(out.contains("📄 alpha.rs"), "output:\n{out}");
        assert!(out.contains("📁 sub\n  📄 gamma.rs"), "output:\n{out}");
        assert!(out.contains("📁 a\n  📁 b\n    📄 deep.rs"), "output:\n{out}");

        assert!(!out.contains("beta.txt"), "output:\n{out}");
        assert!(!out.contains("notes.txt"), "output:\n{out}");
        assert!(!out.contains("📁 c"), "output:\n{out}");
        assert!(!out.contains("unrelated"), "output:\n{out}");
        assert!(!out.contains("readme.md"), "output:\n{out}");
        assert!(!out.contains("empty"), "output:\n{out}");
        assert!(!out.contains("target"), "output:\n{out}");
        assert!(!out.contains("gen.rs"), "output:\n{out}");
        assert!(!out.contains("node_modules"), "output:\n{out}");
        assert!(!out.contains("mod.rs"), "output:\n{out}");

        // A directory whose own name matches is still emitted even if its children don't.
        let dir_match = list_files(p, true, Some("unrelated")).await.unwrap();
        assert!(dir_match.contains("📁 unrelated"), "output:\n{dir_match}");
        assert!(!dir_match.contains("readme.md"), "output:\n{dir_match}");
        assert!(!dir_match.contains("alpha.rs"), "output:\n{dir_match}");

        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn list_files_recursive_pattern_respects_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = temp_dir("list-rec-symlink");
        let outside = temp_dir("list-rec-outside");
        write_file(outside.join("secret.rs").to_str().unwrap(), "x", false).await.unwrap();
        symlink(&outside, dir.join("linked_dir")).unwrap();
        symlink(outside.join("secret.rs"), dir.join("alias.rs")).unwrap();

        let out = list_files(dir.to_str().unwrap(), true, Some(".rs")).await.unwrap();
        assert!(!out.contains("linked_dir"), "output:\n{out}");
        assert!(!out.contains("secret.rs"), "output:\n{out}");
        assert!(out.contains("alias.rs (symlink, not expanded)"), "output:\n{out}");

        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[tokio::test]
    async fn list_files_single_recursive_and_pattern() {
        let dir = temp_dir("list");
        fs::create_dir_all(dir.join("sub")).unwrap();
        write_file(dir.join("alpha.rs").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("beta.txt").to_str().unwrap(), "x", false).await.unwrap();
        write_file(dir.join("sub/gamma.rs").to_str().unwrap(), "x", false).await.unwrap();

        let p = dir.to_str().unwrap();

        let single = list_files(p, false, None).await.unwrap();
        assert!(single.contains("alpha.rs") && single.contains("beta.txt"));
        assert!(!single.contains("gamma.rs")); // non-recursive

        let recursive = list_files(p, true, None).await.unwrap();
        assert!(recursive.contains("gamma.rs"));

        // Build/dependency dirs are shown but not expanded.
        fs::create_dir_all(dir.join("node_modules/pkg")).unwrap();
        write_file(dir.join("node_modules/pkg/index.js").to_str().unwrap(), "x", false)
            .await
            .unwrap();
        let with_ignored = list_files(p, true, None).await.unwrap();
        assert!(with_ignored.contains("node_modules") && with_ignored.contains("not expanded"));
        assert!(!with_ignored.contains("index.js"));

        let filtered = list_files(p, false, Some(".rs")).await.unwrap();
        assert!(filtered.contains("alpha.rs") && !filtered.contains("beta.txt"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn edit_file_replaces_unique_match() {
        let dir = temp_dir("edit");
        let file = dir.join("code.rs");
        let p = file.to_str().unwrap();
        write_file(p, "fn main() {\n    let x = 1;\n}\n", false).await.unwrap();

        let msg = edit_file(p, "let x = 1;", "let x = 42;", false).await.unwrap();
        assert!(msg.contains("1 replacement"));

        let out = read_file(p, 0, None).await.unwrap();
        assert!(out.contains("let x = 42;") && !out.contains("let x = 1;"));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn edit_file_requires_unique_match_unless_replace_all() {
        let dir = temp_dir("edit-ambig");
        let file = dir.join("dup.txt");
        let p = file.to_str().unwrap();
        write_file(p, "a\na\na\n", false).await.unwrap();

        // Ambiguous match is rejected.
        let err = edit_file(p, "a", "b", false).await.unwrap_err().to_string();
        assert!(err.contains("not unique") && err.contains("3 matches"));

        // replace_all rewrites every occurrence.
        let msg = edit_file(p, "a", "b", true).await.unwrap();
        assert!(msg.contains("3 replacement"));
        let body = fs::read_to_string(&file).unwrap();
        assert_eq!(body, "b\nb\nb\n");

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn edit_file_reports_missing_and_identical_strings() {
        let dir = temp_dir("edit-miss");
        let file = dir.join("f.txt");
        let p = file.to_str().unwrap();
        write_file(p, "hello world", false).await.unwrap();

        assert!(edit_file(p, "goodbye", "hi", false).await.is_err());
        assert!(edit_file(p, "hello", "hello", false).await.is_err());
        assert!(edit_file(p, "", "x", false).await.is_err());
        // Editing a nonexistent file errors rather than creating it.
        assert!(edit_file(dir.join("nope.txt").to_str().unwrap(), "a", "b", false)
            .await
            .is_err());

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn delete_file_behaviors() {
        let dir = temp_dir("del");
        let file = dir.join("gone.txt");
        let p = file.to_str().unwrap();
        write_file(p, "bye", false).await.unwrap();

        assert!(delete_file(p).await.is_ok());
        assert!(!file.exists());

        // Missing file and directory both error.
        assert!(delete_file(p).await.is_err());
        assert!(delete_file(dir.to_str().unwrap()).await.is_err());

        fs::remove_dir_all(&dir).ok();
    }
}
