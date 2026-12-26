use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{offload::truncate_or_offload, Tool};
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
        "Read the content of a file. Lines are returned in LINE:HASH|content format for referencing and editing."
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
        "Edit an existing file using either exact text replacement (old_string) or \
         hash-verified line anchors (start_anchor/end_anchor from read_file's \
         LINE:HASH|content output). Prefer this over write_file for targeted changes."
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - Path to the file", "old_string": "string (optional) - Text to find (include surrounding context so it is unique; omit when using start_anchor)", "new_string": "string (required) - Replacement text (empty string deletes matched text/lines)", "replace_all": "boolean (optional, default: false) - Replace every occurrence (old_string mode only)", "start_anchor": "string (optional) - First line anchor as LINE:HASH from read_file (alternative to old_string)", "end_anchor": "string (optional) - Last line anchor as LINE:HASH (defaults to start_anchor)"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to edit"},
                "old_string": {"type": "string", "description": "Text to find. Include enough surrounding lines to be unique unless replace_all is set. Omit when using start_anchor."},
                "new_string": {"type": "string", "description": "Replacement text. Pass an empty string to delete matched text or anchored lines."},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of requiring a single unique match (old_string mode only)"},
                "start_anchor": {"type": "string", "description": "First line anchor in LINE:HASH format from read_file (alternative to old_string)"},
                "end_anchor": {"type": "string", "description": "Last line anchor in LINE:HASH format from read_file (defaults to start_anchor)"}
            },
            "required": ["path", "new_string"]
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

        let old_string = match args.get("old_string") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| anyhow::anyhow!("Parameter 'old_string' must be a string"))?,
            ),
        };

        let new_string = args
            .get("new_string")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: new_string"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'new_string' must be a string"))?;

        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let start_anchor = match args.get("start_anchor") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("Parameter 'start_anchor' must be a string"))?;
                (!s.trim().is_empty()).then_some(s)
            }
        };

        let end_anchor = match args.get("end_anchor") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("Parameter 'end_anchor' must be a string"))?;
                (!s.trim().is_empty()).then_some(s)
            }
        };

        edit_file_with_anchors(
            path,
            old_string,
            new_string,
            replace_all,
            start_anchor,
            end_anchor,
        )
        .await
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

/// Deterministic 2-hex-char FNV-1a hash of a single line (without trailing EOL),
/// folded to 1 byte for compact `LINE:HASH|content` anchors.
pub fn line_hash(line: &str) -> String {
    let mut h: u32 = 0x811c_9dc5;
    for &b in line.as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    let folded = ((h ^ (h >> 16) ^ (h >> 8)) & 0xff) as u8;
    format!("{:02x}", folded)
}

/// Planned result of applying an edit to file text, shared between execution and preview.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditOutcome {
    pub updated: String,
    pub replacements: usize,
    pub note: Option<&'static str>,
}

/// Structured errors from [`plan_edit`] so callers can tailor path-aware or
/// preview-specific phrasing without duplicating matching logic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditPlanError {
    EmptyOldString,
    Identical,
    NotFound,
    Ambiguous { count: usize },
}

impl std::fmt::Display for EditPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EditPlanError::EmptyOldString => {
                write!(f, "old_string must not be empty. To create a file, use write_file.")
            }
            EditPlanError::Identical => {
                write!(f, "old_string and new_string are identical; nothing to change.")
            }
            EditPlanError::NotFound => write!(
                f,
                "old_string not found. It must match the file exactly, including whitespace and indentation."
            ),
            EditPlanError::Ambiguous { count } => write!(
                f,
                "old_string is not unique ({} matches). Add surrounding lines to make it unique, or set replace_all=true.",
                count
            ),
        }
    }
}

impl std::error::Error for EditPlanError {}

struct RawLine<'a> {
    text: &'a str,
    eol: &'a str,
    start: usize,
    end_with_eol: usize,
}

fn split_raw_lines(s: &str) -> Vec<RawLine<'_>> {
    let mut lines = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0;
    while start < bytes.len() {
        let mut i = start;
        while i < bytes.len() && bytes[i] != b'\n' {
            i += 1;
        }
        let (text_end, eol, end_with_eol) = if i < bytes.len() {
            if i > start && bytes[i - 1] == b'\r' {
                (i - 1, "\r\n", i + 1)
            } else {
                (i, "\n", i + 1)
            }
        } else {
            (i, "", i)
        };
        lines.push(RawLine {
            text: &s[start..text_end],
            eol,
            start,
            end_with_eol,
        });
        start = end_with_eol;
    }
    lines
}

fn format_anchor_context(lines: &[RawLine<'_>], target_line: usize) -> String {
    let start = target_line.saturating_sub(1).max(1);
    let end = target_line.saturating_add(1).min(lines.len());
    let mut out = String::new();
    for line_num in start..=end {
        let marker = if line_num == target_line { '>' } else { ' ' };
        let text = lines[line_num - 1].text;
        out.push_str(&format!("\n{} {}:{}|{}", marker, line_num, line_hash(text), text));
    }
    out
}

fn parse_anchor(label: &str, raw: &str, lines: &[RawLine<'_>]) -> Result<usize> {
    let trimmed = raw.trim();
    let Some((line_part, hash_part)) = trimmed.split_once(':') else {
        anyhow::bail!(
            "Invalid {} '{}': expected 'LINE:HASH' (e.g. '12:a3').",
            label,
            raw
        );
    };
    let line_num: usize = line_part.trim().parse().map_err(|_| {
        anyhow::anyhow!(
            "Invalid {} '{}': line number must be a positive integer.",
            label,
            raw
        )
    })?;
    let hash_str = hash_part.trim();
    if hash_str.len() != 2 || !hash_str.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!(
            "Invalid {} '{}': hash must be 2 hexadecimal characters.",
            label,
            raw
        );
    }
    if lines.is_empty() {
        anyhow::bail!("Cannot apply {} '{}': file is empty.", label, raw);
    }
    if line_num == 0 || line_num > lines.len() {
        let last = lines.len();
        let last_text = lines[last - 1].text;
        anyhow::bail!(
            "{} '{}' is out of range (file has {} line{}). Last line is {}:{}|{}",
            label,
            raw,
            last,
            if last == 1 { "" } else { "s" },
            last,
            line_hash(last_text),
            last_text
        );
    }
    let actual_text = lines[line_num - 1].text;
    let actual_hash = line_hash(actual_text);
    if !hash_str.eq_ignore_ascii_case(&actual_hash) {
        anyhow::bail!(
            "{} '{}' does not match line {} (expected '{}:{}'). Current lines:{}",
            label,
            raw,
            line_num,
            line_num,
            actual_hash,
            format_anchor_context(lines, line_num)
        );
    }
    Ok(line_num)
}

fn strip_line_hash_prefix(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i + 3 >= bytes.len() {
        return None;
    }
    if bytes[i] == b':'
        && bytes[i + 1].is_ascii_hexdigit()
        && bytes[i + 2].is_ascii_hexdigit()
        && bytes[i + 3] == b'|'
    {
        Some(&line[i + 4..])
    } else {
        None
    }
}

fn try_strip_prefixes(text: &str) -> Option<String> {
    let raw = split_raw_lines(text);
    let mut saw_non_empty = false;
    let mut out = String::with_capacity(text.len());
    for line in raw {
        if line.text.is_empty() {
            out.push_str(line.eol);
            continue;
        }
        let stripped = strip_line_hash_prefix(line.text)?;
        saw_non_empty = true;
        out.push_str(stripped);
        out.push_str(line.eol);
    }
    saw_non_empty.then_some(out)
}

fn leading_ws(s: &str) -> &str {
    &s[..s.len() - s.trim_start().len()]
}

enum IndentDelta<'a> {
    None,
    Add(&'a str),
    Remove(&'a str),
}

fn compute_indent_delta<'a>(
    file_lines: &[RawLine<'a>],
    old_lines: &[RawLine<'a>],
) -> IndentDelta<'a> {
    let mut pairs = file_lines
        .iter()
        .zip(old_lines.iter())
        .filter(|(_, o)| !o.text.trim().is_empty());

    let Some((first_file, first_old)) = pairs.next() else {
        return IndentDelta::None;
    };
    let f0 = leading_ws(first_file.text);
    let o0 = leading_ws(first_old.text);
    if f0 == o0 {
        return IndentDelta::None;
    }

    if let Some(added) = f0.strip_prefix(o0) {
        if pairs.all(|(f, o)| leading_ws(f.text).strip_prefix(leading_ws(o.text)) == Some(added)) {
            return IndentDelta::Add(added);
        }
    } else if let Some(removed) = o0.strip_prefix(f0) {
        if pairs.all(|(f, o)| leading_ws(o.text).strip_prefix(leading_ws(f.text)) == Some(removed)) {
            return IndentDelta::Remove(removed);
        }
    }

    IndentDelta::None
}

fn apply_indent_delta(replacement: &str, delta: IndentDelta<'_>) -> String {
    if replacement.is_empty() || matches!(delta, IndentDelta::None) {
        return replacement.to_string();
    }
    let body = replacement
        .strip_suffix("\r\n")
        .or_else(|| replacement.strip_suffix('\n'))
        .unwrap_or(replacement);
    let trailing = &replacement[body.len()..];

    let lines: Vec<&str> = body.split('\n').collect();
    if let IndentDelta::Remove(prefix) = delta {
        let all_have_prefix = lines
            .iter()
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .filter(|l| !l.trim().is_empty())
            .all(|l| l.starts_with(prefix));
        if !all_have_prefix {
            return replacement.to_string();
        }
    }

    let mut out = String::with_capacity(replacement.len() + 16);
    for (idx, raw_line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let (line, cr) = match raw_line.strip_suffix('\r') {
            Some(l) => (l, "\r"),
            None => (*raw_line, ""),
        };
        if line.trim().is_empty() {
            out.push_str(line);
        } else {
            match delta {
                IndentDelta::None => out.push_str(line),
                IndentDelta::Add(prefix) => {
                    out.push_str(prefix);
                    out.push_str(line);
                }
                IndentDelta::Remove(prefix) => {
                    out.push_str(line.strip_prefix(prefix).unwrap_or(line));
                }
            }
        }
        out.push_str(cr);
    }
    out.push_str(trailing);
    out
}

fn replace_line_span(
    content: &str,
    lines: &[RawLine<'_>],
    start_idx: usize,
    end_idx: usize,
    replacement: &str,
) -> String {
    let prefix = &content[..lines[start_idx].start];
    let suffix = &content[lines[end_idx].end_with_eol..];
    let span_end_eol = lines[end_idx].eol;

    if replacement.is_empty() {
        let trimmed_prefix = if span_end_eol.is_empty() {
            prefix
                .strip_suffix("\r\n")
                .or_else(|| prefix.strip_suffix('\n'))
                .unwrap_or(prefix)
        } else {
            prefix
        };
        return format!("{}{}", trimmed_prefix, suffix);
    }

    let eol = lines[start_idx..=end_idx]
        .iter()
        .chain(lines.iter())
        .map(|l| l.eol)
        .find(|e| !e.is_empty())
        .unwrap_or("\n");

    let has_trailing_eol = replacement.ends_with("\r\n") || replacement.ends_with('\n');
    let body = replacement
        .strip_suffix("\r\n")
        .or_else(|| replacement.strip_suffix('\n'))
        .unwrap_or(replacement);

    let normalized = body
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect::<Vec<_>>()
        .join(eol);

    let trailing_eol = if !span_end_eol.is_empty() {
        span_end_eol
    } else if has_trailing_eol {
        eol
    } else {
        ""
    };

    format!("{}{}{}{}", prefix, normalized, trailing_eol, suffix)
}

/// Pure edit planner shared by `edit_file` / `edit_file_with_anchors` and
/// `preview::preview_edit` so previews and execution never diverge.
pub fn plan_edit(
    content: &str,
    old_string: Option<&str>,
    new_string: &str,
    replace_all: bool,
    start_anchor: Option<&str>,
    end_anchor: Option<&str>,
) -> Result<EditOutcome> {
    if let Some(raw_start) = start_anchor {
        let lines = split_raw_lines(content);
        let start_line = parse_anchor("start_anchor", raw_start, &lines)?;
        let raw_end = end_anchor.unwrap_or(raw_start);
        let end_line = parse_anchor("end_anchor", raw_end, &lines)?;
        if end_line < start_line {
            anyhow::bail!(
                "end_anchor line {} precedes start_anchor line {}.",
                end_line,
                start_line
            );
        }
        let updated = replace_line_span(content, &lines, start_line - 1, end_line - 1, new_string);
        if updated == content {
            anyhow::bail!("Edit produced no changes.");
        }
        return Ok(EditOutcome {
            updated,
            replacements: 1,
            note: Some("anchored"),
        });
    }

    let old = old_string.ok_or_else(|| anyhow::anyhow!("Provide either old_string or start_anchor."))?;
    if old.is_empty() {
        return Err(EditPlanError::EmptyOldString.into());
    }
    if old == new_string {
        return Err(EditPlanError::Identical.into());
    }

    // Step 1: exact match.
    let exact_count = content.matches(old).count();
    if exact_count >= 1 {
        if exact_count > 1 && !replace_all {
            return Err(EditPlanError::Ambiguous { count: exact_count }.into());
        }
        let updated = if replace_all {
            content.replace(old, new_string)
        } else {
            content.replacen(old, new_string, 1)
        };
        return Ok(EditOutcome {
            updated,
            replacements: exact_count,
            note: None,
        });
    }

    // Step 2: strip accidentally copied LINE:HASH| prefixes and retry exact match.
    let stripped_old = try_strip_prefixes(old);
    let stripped_new = stripped_old.as_ref().and_then(|_| try_strip_prefixes(new_string));
    let effective_old = stripped_old.as_deref().unwrap_or(old);
    let effective_new = stripped_new.as_deref().unwrap_or(new_string);

    if let Some(ref s_old) = stripped_old {
        if s_old.is_empty() {
            return Err(EditPlanError::EmptyOldString.into());
        }
        if s_old == effective_new {
            return Err(EditPlanError::Identical.into());
        }
        let stripped_count = content.matches(s_old.as_str()).count();
        if stripped_count >= 1 {
            if stripped_count > 1 && !replace_all {
                return Err(EditPlanError::Ambiguous { count: stripped_count }.into());
            }
            let updated = if replace_all {
                content.replace(s_old.as_str(), effective_new)
            } else {
                content.replacen(s_old.as_str(), effective_new, 1)
            };
            return Ok(EditOutcome {
                updated,
                replacements: stripped_count,
                note: Some("stripped line:hash prefixes"),
            });
        }
    }

    // Step 3: whitespace-tolerant line-block fallback (single-match only).
    if replace_all {
        return Err(EditPlanError::NotFound.into());
    }

    let file_lines = split_raw_lines(content);
    let old_lines = split_raw_lines(effective_old);
    if old_lines.is_empty() || old_lines.len() > file_lines.len() {
        return Err(EditPlanError::NotFound.into());
    }

    let mut matches = Vec::new();
    for i in 0..=(file_lines.len() - old_lines.len()) {
        if (0..old_lines.len()).all(|k| file_lines[i + k].text.trim() == old_lines[k].text.trim()) {
            matches.push(i);
        }
    }

    match matches.as_slice() {
        [] => Err(EditPlanError::NotFound.into()),
        [start_idx] => {
            let end_idx = start_idx + old_lines.len() - 1;
            let delta = compute_indent_delta(&file_lines[*start_idx..=end_idx], &old_lines);
            let adjusted_new = apply_indent_delta(effective_new, delta);
            let updated = replace_line_span(content, &file_lines, *start_idx, end_idx, &adjusted_new);
            if updated == content {
                anyhow::bail!("Edit produced no changes.");
            }
            Ok(EditOutcome {
                updated,
                replacements: 1,
                note: Some("matched with whitespace normalization"),
            })
        }
        many => Err(EditPlanError::Ambiguous { count: many.len() }.into()),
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

    let file = fs::File::open(&path)
        .with_context(|| format!("Failed to open file: {}", path.display()))?;

    let _metadata = fs::metadata(&path)?;

    // Stream lines with a reusable buffer, retaining only the requested window
    // while counting total lines. Match str::lines() semantics (strip trailing
    // '\n' and optional '\r'; a trailing newline adds no empty line).
    let window_limit = limit.unwrap_or(DEFAULT_READ_LINES);
    let window_end = offset.saturating_add(window_limit);
    let mut reader = BufReader::new(file);
    let mut line_buf = String::new();
    let mut selected_lines: Vec<String> = Vec::new();
    let mut line_count: usize = 0;

    loop {
        line_buf.clear();
        let bytes_read = reader.read_line(&mut line_buf)?;
        if bytes_read == 0 {
            break;
        }
        if line_count >= offset && line_count < window_end {
            let line = match line_buf.strip_suffix('\n') {
                Some(without_nl) => without_nl.strip_suffix('\r').unwrap_or(without_nl),
                None => line_buf.as_str(),
            };
            selected_lines.push(line.to_owned());
        }
        line_count += 1;
    }

    let start = offset.min(line_count);
    let end = start.saturating_add(window_limit).min(line_count);
    let result = selected_lines
        .iter()
        .enumerate()
        .map(|(idx, line)| format!("{}:{}|{}", start + 1 + idx, line_hash(line), line))
        .collect::<Vec<_>>()
        .join("\n");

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

    Ok(truncate_or_offload("read_file", &output, MAX_FILE_OUTPUT_CHARS))
}

/// Atomically write `content` to `path` via a uniquely named temporary file
/// (`create_new(true)`) in the same parent directory, preserving existing file
/// permissions when overwriting a regular file and cleaning up the temp file on
/// any failure. Existing symlinks resolve to their target when possible (or
/// fall back to direct writes for dangling links) so symlink semantics remain
/// intact.
fn atomic_write_file(path: &Path, content: &str) -> Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let target: PathBuf = match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => match fs::canonicalize(path) {
            Ok(resolved) if resolved.is_file() => resolved,
            _ => {
                fs::write(path, content)?;
                return Ok(());
            }
        },
        _ => path.to_path_buf(),
    };

    let existing_perms = fs::symlink_metadata(&target)
        .ok()
        .filter(|m| m.file_type().is_file())
        .map(|m| m.permissions());

    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let pid = std::process::id();
    let (mut file, tmp_path) = {
        let mut created = None;
        for _ in 0..128 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut rand_bytes = [0u8; 4];
            let _ = getrandom::getrandom(&mut rand_bytes);
            let rand_hex = u32::from_ne_bytes(rand_bytes);
            let candidate = parent.join(format!(".cricket-tmp-{pid}-{seq}-{rand_hex:08x}"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => {
                    created = Some((f, candidate));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        created.ok_or_else(|| {
            anyhow::anyhow!(
                "Failed to create unique temporary file in {}",
                parent.display()
            )
        })?
    };

    let write_res: Result<()> = (|| {
        if let Some(perms) = existing_perms {
            file.set_permissions(perms)?;
        }
        file.write_all(content.as_bytes())?;
        file.flush()?;
        Ok(())
    })();

    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, &target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    Ok(())
}

/// Write content to a file
pub async fn write_file(path: &str, content: &str, overwrite: bool) -> Result<String> {
    let path = PathBuf::from(path);
    if is_secret_path(&path) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    // Check if path exists (including dangling symlinks) and overwrite is false
    if (path.exists() || fs::symlink_metadata(&path).is_ok()) && !overwrite {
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

    atomic_write_file(&path, content)
        .with_context(|| format!("Failed to write file: {}", path.display()))?;

    let mut msg = format!("Successfully wrote {} bytes to {}", content.len(), path.display());
    if let Some(warning) = super::ast::check_syntax(&path, content) {
        msg.push_str("\n\n");
        msg.push_str(&warning);
    }
    Ok(msg)
}

/// Apply a find-and-replace or hash-anchored edit to an existing file.
pub async fn edit_file_with_anchors(
    path: &str,
    old_string: Option<&str>,
    new_string: &str,
    replace_all: bool,
    start_anchor: Option<&str>,
    end_anchor: Option<&str>,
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

    let content = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read file: {}", path.display()))?;

    let outcome = plan_edit(
        &content,
        old_string,
        new_string,
        replace_all,
        start_anchor,
        end_anchor,
    )
    .map_err(|err| match err.downcast_ref::<EditPlanError>() {
        Some(EditPlanError::NotFound) => anyhow::anyhow!(
            "old_string not found in {}. It must match the file exactly, \
             including whitespace and indentation.",
            path.display()
        ),
        Some(EditPlanError::Ambiguous { count }) => anyhow::anyhow!(
            "old_string is not unique in {} ({} matches). Add surrounding \
             lines to make it unique, or set replace_all=true.",
            path.display(),
            count
        ),
        _ => err,
    })?;

    atomic_write_file(&path, &outcome.updated)
        .with_context(|| format!("Failed to write file: {}", path.display()))?;

    let plural = if outcome.replacements == 1 { "" } else { "s" };
    let mut msg = format!(
        "Edited {} ({} replacement{}).",
        path.display(),
        outcome.replacements,
        plural
    );
    if let Some(note) = outcome.note {
        msg.push_str(&format!(" [{}]", note));
    }
    if let Some(warning) = super::ast::check_syntax(&path, &outcome.updated) {
        msg.push_str("\n\n");
        msg.push_str(&warning);
    }
    Ok(msg)
}

/// Apply a find-and-replace edit to an existing file.
///
/// By default the match must be unique: this protects against an ambiguous
/// `old_string` silently rewriting the wrong location. Pass `replace_all` to
/// change every occurrence.
#[cfg(test)]
pub async fn edit_file(
    path: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<String> {
    edit_file_with_anchors(path, Some(old_string), new_string, replace_all, None, None).await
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

    Ok(truncate_or_offload("list_files", &output, MAX_FILE_OUTPUT_CHARS))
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

    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow::anyhow!("File not found: {}", path.display()));
        }
        Err(e) => {
            return Err(e).with_context(|| format!("Failed to inspect path: {}", path.display()));
        }
    };

    if meta.is_dir() {
        return Err(anyhow::anyhow!(
            "Path is a directory. Use a different tool to delete directories."
        ));
    }

    fs::remove_file(&path)
        .with_context(|| format!("Failed to delete file: {}", path.display()))?;

    Ok(format!("Successfully deleted {}", path.display()))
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

    #[cfg(unix)]
    #[tokio::test]
    async fn write_file_refuses_dangling_symlink_without_overwrite() {
        let dir = temp_dir("write-dangling");
        let target = dir.join("missing-target.txt");
        let link = dir.join("dangling.txt");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let err = write_file(link.to_str().unwrap(), "payload", false)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("already exists"), "got: {err}");
        assert!(!target.exists(), "must not create symlink target");
        assert!(fs::symlink_metadata(&link).is_ok());

        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn delete_file_removes_dangling_symlink() {
        let dir = temp_dir("delete-dangling");
        let target = dir.join("missing-target.txt");
        let link = dir.join("dangling.txt");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        delete_file(link.to_str().unwrap()).await.unwrap();
        assert!(fs::symlink_metadata(&link).is_err());

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn read_file_handles_crlf_trailing_newlines_and_invalid_utf8() {
        let dir = temp_dir("read-stream-edge");

        let crlf = dir.join("crlf.txt");
        fs::write(&crlf, "alpha\r\nbeta\r\n").unwrap();
        let out = read_file(crlf.to_str().unwrap(), 0, None).await.unwrap();
        assert_eq!(
            out,
            format!(
                "=== File: {} (2 lines total, showing lines 1-2) ===\n1:{}|alpha\n2:{}|beta",
                crlf.display(),
                line_hash("alpha"),
                line_hash("beta")
            )
        );

        let no_nl = dir.join("no_nl.txt");
        fs::write(&no_nl, "one\ntwo").unwrap();
        let out = read_file(no_nl.to_str().unwrap(), 0, None).await.unwrap();
        assert_eq!(
            out,
            format!(
                "=== File: {} (2 lines total, showing lines 1-2) ===\n1:{}|one\n2:{}|two",
                no_nl.display(),
                line_hash("one"),
                line_hash("two")
            )
        );

        let invalid = dir.join("invalid.bin");
        fs::write(&invalid, [0xff_u8, 0xfe, b'\n']).unwrap();
        assert!(read_file(invalid.to_str().unwrap(), 0, None).await.is_err());

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn read_file_formats_line_hash_with_offset() {
        let dir = temp_dir("read-hash-offset");
        let file = dir.join("sample.txt");
        fs::write(&file, "zero\none\ntwo\nthree\n").unwrap();

        let out = read_file(file.to_str().unwrap(), 2, Some(2)).await.unwrap();
        assert_eq!(
            out,
            format!(
                "=== File: {} (4 lines total, showing lines 3-4) ===\n3:{}|two\n4:{}|three",
                file.display(),
                line_hash("two"),
                line_hash("three")
            )
        );
        assert_eq!(line_hash("two").len(), 2);
        assert!(line_hash("two").bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn edit_file_hash_anchored_single_multi_delete_and_stale_error() {
        let dir = temp_dir("edit-anchors");
        let file = dir.join("anchored.txt");
        let p = file.to_str().unwrap();

        // Single-line replacement (with uppercase hex hash to verify case-insensitivity)
        fs::write(&file, "alpha\nbeta\ngamma\n").unwrap();
        let a2 = format!("2:{}", line_hash("beta").to_ascii_uppercase());
        let msg = edit_file_with_anchors(p, None, "BETA", false, Some(&a2), None)
            .await
            .unwrap();
        assert!(msg.contains("[anchored]"), "got: {msg}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "alpha\nBETA\ngamma\n");

        // Multi-line replacement preserving CRLF and lack of trailing newline
        fs::write(&file, "a\r\nb\r\nc\r\nd").unwrap();
        let start = format!("2:{}", line_hash("b"));
        let end = format!("4:{}", line_hash("d"));
        edit_file_with_anchors(p, None, "B1\nB2", false, Some(&start), Some(&end))
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\r\nB1\r\nB2");

        // Multi-line replacement on final line without trailing newline preserves explicit trailing newline (in file's EOL style)
        fs::write(&file, "a\r\nb\r\nc\r\nd").unwrap();
        edit_file_with_anchors(p, None, "B1\nB2\n", false, Some(&start), Some(&end))
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\r\nB1\r\nB2\r\n");

        // Editing final line without trailing newline: replacing with "\n", "b\n", or "x\n" preserves the newline
        fs::write(&file, "a\nb").unwrap();
        let b2 = format!("2:{}", line_hash("b"));
        edit_file_with_anchors(p, None, "\n", false, Some(&b2), None)
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\n\n");

        fs::write(&file, "a\nb").unwrap();
        edit_file_with_anchors(p, None, "b\n", false, Some(&b2), None)
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\nb\n");

        fs::write(&file, "a\nb").unwrap();
        edit_file_with_anchors(p, None, "x\n", false, Some(&b2), None)
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\nx\n");

        // Deletion leaves no spurious blank line (trailing newline preserved)
        fs::write(&file, "a\nb\nc\n").unwrap();
        let del = format!("2:{}", line_hash("b"));
        edit_file_with_anchors(p, None, "", false, Some(&del), None)
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\nc\n");

        // Deleting last line without trailing newline preserves absence of trailing newline
        fs::write(&file, "a\nb\nc").unwrap();
        let del_last = format!("3:{}", line_hash("c"));
        edit_file_with_anchors(p, None, "", false, Some(&del_last), None)
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\nb");

        // Stale anchor error includes actual line:hash|content and neighbors
        fs::write(&file, "alpha\nbeta\ngamma\n").unwrap();
        let wrong_hash = if line_hash("beta") == "00" { "ff" } else { "00" };
        let err = edit_file_with_anchors(
            p,
            None,
            "new",
            false,
            Some(&format!("2:{}", wrong_hash)),
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains(&format!("1:{}|alpha", line_hash("alpha"))), "got: {err}");
        assert!(err.contains(&format!("2:{}|beta", line_hash("beta"))), "got: {err}");
        assert!(err.contains(&format!("3:{}|gamma", line_hash("gamma"))), "got: {err}");

        // Out-of-range line and reversed range fail cleanly
        assert!(edit_file_with_anchors(p, None, "x", false, Some("9:00"), None).await.is_err());
        let s3 = format!("3:{}", line_hash("gamma"));
        let e1 = format!("1:{}", line_hash("alpha"));
        assert!(edit_file_with_anchors(p, None, "x", false, Some(&s3), Some(&e1)).await.is_err());

        // No-op anchored edit is rejected
        let s2 = format!("2:{}", line_hash("beta"));
        assert!(edit_file_with_anchors(p, None, "beta", false, Some(&s2), None).await.is_err());

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn edit_file_whitespace_tolerant_reindents_and_rejects_ambiguity() {
        let dir = temp_dir("edit-ws");
        let file = dir.join("indent.rs");
        let p = file.to_str().unwrap();

        fs::write(
            &file,
            "fn main() {\n    if true {\n        let x = 1;\n        let y = 2;\n    }\n}\n",
        )
        .unwrap();

        let msg = edit_file(
            p,
            "let x = 1;\nlet y = 2;",
            "let x = 10;\n    let y = 20;",
            false,
        )
        .await
        .unwrap();
        assert!(msg.contains("whitespace normalization"), "got: {msg}");
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn main() {\n    if true {\n        let x = 10;\n            let y = 20;\n    }\n}\n"
        );

        // Dedent case: old_string has extra uniform indentation compared to file
        let msg2 = edit_file(
            p,
            "            let x = 10;\n                let y = 20;",
            "            let x = 100;\n                let y = 200;",
            false,
        )
        .await
        .unwrap();
        assert!(msg2.contains("whitespace normalization"), "got: {msg2}");
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn main() {\n    if true {\n        let x = 100;\n            let y = 200;\n    }\n}\n"
        );

        // Ambiguous whitespace-tolerant matches must be rejected
        fs::write(&file, "    foo();\n        foo();\n").unwrap();
        let err = edit_file(p, "foo();", "bar();", false)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("not unique") && err.contains("2 matches"), "got: {err}");

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn edit_file_strips_copied_line_hash_prefixes() {
        let dir = temp_dir("edit-strip");
        let file = dir.join("strip.rs");
        let p = file.to_str().unwrap();

        fs::write(&file, "fn a() {\n    let x = 1;\n}\n").unwrap();

        // Prefixes on old_string only
        let old = format!(
            "1:{}|fn a() {{\n2:{}|    let x = 1;\n",
            line_hash("fn a() {"),
            line_hash("    let x = 1;")
        );
        let msg = edit_file(p, &old, "fn a() {\n    let x = 2;\n", false)
            .await
            .unwrap();
        assert!(msg.contains("stripped line:hash prefixes"), "got: {msg}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "fn a() {\n    let x = 2;\n}\n");

        // Prefixes on both old_string and new_string
        let old2 = format!(
            "1:{}|fn a() {{\n2:{}|    let x = 2;\n",
            line_hash("fn a() {"),
            line_hash("    let x = 2;")
        );
        let new2 = "1:aa|fn a() {\n2:bb|    let x = 3;\n";
        let msg2 = edit_file(p, &old2, new2, false).await.unwrap();
        assert!(msg2.contains("stripped line:hash prefixes"), "got: {msg2}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "fn a() {\n    let x = 3;\n}\n");

        // Partial prefixes on new_string must NOT be stripped from new_string
        let old3 = format!("2:{}|    let x = 3;", line_hash("    let x = 3;"));
        let new3 = "2:aa|    let x = 4;\n    // keep literal";
        edit_file(p, &old3, new3, false).await.unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn a() {\n2:aa|    let x = 4;\n    // keep literal\n}\n"
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_writes_preserve_permissions_symlinks_and_clean_up_temps() {
        use std::os::unix::fs::PermissionsExt;

        let dir = temp_dir("atomic-write");
        let script = dir.join("run.sh");
        let p = script.to_str().unwrap();

        write_file(p, "#!/bin/sh\necho v1\n", false).await.unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        // Overwriting via write_file preserves mode and leaves no temp files.
        write_file(p, "#!/bin/sh\necho v2\n", true).await.unwrap();
        assert_eq!(fs::read_to_string(&script).unwrap(), "#!/bin/sh\necho v2\n");
        assert_eq!(fs::metadata(&script).unwrap().permissions().mode() & 0o777, 0o755);

        // Editing via edit_file preserves mode and leaves no temp files.
        edit_file(p, "echo v2", "echo v3", false).await.unwrap();
        assert_eq!(fs::read_to_string(&script).unwrap(), "#!/bin/sh\necho v3\n");
        assert_eq!(fs::metadata(&script).unwrap().permissions().mode() & 0o777, 0o755);

        // Symlink overwrite updates target atomically without replacing the symlink itself.
        let link = dir.join("alias.sh");
        std::os::unix::fs::symlink(&script, &link).unwrap();
        write_file(link.to_str().unwrap(), "#!/bin/sh\necho v4\n", true)
            .await
            .unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert_eq!(fs::read_to_string(&script).unwrap(), "#!/bin/sh\necho v4\n");
        assert_eq!(fs::metadata(&script).unwrap().permissions().mode() & 0o777, 0o755);

        // Failed rename over a directory cleans up its temp file.
        let sub = dir.join("a_dir");
        fs::create_dir(&sub).unwrap();
        assert!(write_file(sub.to_str().unwrap(), "nope", true).await.is_err());

        // No stray `.cricket-tmp-*` files remain.
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".cricket-tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn post_edit_and_write_syntax_sensor_warns_on_broken_and_is_silent_on_valid() {
        let dir = temp_dir("syntax-sensor");

        // Rust: valid write is silent; broken edit appends [syntax warning] while succeeding
        let rs_file = dir.join("lib.rs");
        let rs_path = rs_file.to_str().unwrap();
        let valid_write = write_file(rs_path, "pub fn ok() -> i32 {\n    42\n}\n", false)
            .await
            .unwrap();
        assert!(!valid_write.contains("[syntax warning]"), "{valid_write}");

        let broken_edit = edit_file(rs_path, "    42", "    let x = ;", false)
            .await
            .unwrap();
        assert!(broken_edit.contains("Edited"), "{broken_edit}");
        assert!(broken_edit.contains("[syntax warning]"), "{broken_edit}");
        assert!(broken_edit.contains("line 2"), "{broken_edit}");
        // File was still written so the model can see and fix it immediately.
        assert!(fs::read_to_string(&rs_file).unwrap().contains("let x = ;"));

        // Fixing the edit clears the syntax warning
        let fixed_edit = edit_file(rs_path, "    let x = ;", "    let x = 7;\n    x", false)
            .await
            .unwrap();
        assert!(!fixed_edit.contains("[syntax warning]"), "{fixed_edit}");

        // Python & JS/TS broken write_file calls emit syntax warnings
        for (fname, broken_src) in [
            ("app.py", "def broken(\n    pass\n"),
            ("index.js", "function f() { const a = ; }\n"),
            ("typed.ts", "export function g(x: ): number { return x; }\n"),
        ] {
            let p = dir.join(fname);
            let out = write_file(p.to_str().unwrap(), broken_src, false)
                .await
                .unwrap();
            assert!(out.contains("Successfully wrote"), "{fname}: {out}");
            assert!(out.contains("[syntax warning]"), "{fname}: {out}");
            assert!(out.contains("line "), "{fname}: {out}");
        }

        fs::remove_dir_all(&dir).ok();
    }
}
