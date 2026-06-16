use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;

use super::{truncate_output, Tool};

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

        let offset: Option<usize> = args
            .get("offset")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let limit: Option<usize> = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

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

    let start = offset.min(lines.len());
    let end = match limit {
        Some(l) => (start + l).min(lines.len()),
        None => (start + DEFAULT_READ_LINES).min(lines.len()),
    };

    let selected_lines: Vec<&str> = lines[start..end].to_vec();
    let result = selected_lines.join("\n");

    let line_count = lines.len();
    let showing_start = start + 1;
    let showing_end = end;

    let mut output = String::new();
    output.push_str(&format!(
        "=== File: {} ({} lines total, showing lines {}-{}) ===\n",
        path.display(),
        line_count,
        showing_start,
        showing_end
    ));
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

/// List files in a directory
pub async fn list_files(path: &str, recursive: bool, pattern: Option<&str>) -> Result<String> {
    let path = PathBuf::from(path);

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

    Ok(output)
}

fn list_files_single(dir: &PathBuf, output: &mut String, pattern: Option<&str>) -> Result<()> {
    let entries = fs::read_dir(dir)?;

    for entry in entries {
        let entry = entry?;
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
    entries.sort_by(|a: &std::fs::DirEntry, b: &std::fs::DirEntry| {
        a.file_name().cmp(&b.file_name())
    });

    for entry in entries {
        let entry: std::fs::DirEntry = entry;
        let path = entry.path();
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();

        // Filter by pattern if provided
        if let Some(p) = pattern {
            if !name.contains(p) {
                continue;
            }
        }

        let indent = "  ".repeat(depth);
        let prefix = if path.is_dir() { "📁 " } else { "📄 " };
        output.push_str(&format!("{}{}{}\n", indent, prefix, name));

        if path.is_dir() {
            if let Err(e) = list_files_recursive(&path, output, pattern, depth + 1) {
                output.push_str(&format!("{}Error reading {}: {}\n", indent, name, e));
            }
        }
    }

    Ok(())
}

/// Delete a file
pub async fn delete_file(path: &str) -> Result<String> {
    let path = PathBuf::from(path);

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
