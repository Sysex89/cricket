use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

use crate::llm::ToolSpec;

pub mod agent_tools;
pub mod ast;
pub mod docs_tools;
pub mod file_tools;
pub mod git_tools;
pub mod grep_tools;
pub mod map_tools;
pub mod offload;
pub mod shell_tools;
pub mod symbol_tools;

/// Trait for all tools that can be executed by the agent
#[async_trait]
pub trait Tool: Send + Sync {
    /// Get the name of the tool
    fn name(&self) -> &str;

    /// Get a description of what the tool does
    fn description(&self) -> &str;

    /// Get the human-readable schema of parameters this tool accepts
    #[allow(dead_code)]
    fn parameters(&self) -> &str;

    /// JSON Schema object for the tool's parameters, sent to the model for
    /// native function calling. Defaults to a free-form object; tools should
    /// override this with a precise, terse schema (cheap models do better with
    /// fewer, simpler parameters).
    fn input_schema(&self) -> Value {
        json!({ "type": "object", "properties": {}, "additionalProperties": true })
    }

    /// Whether running this tool can modify the system or filesystem. Used to
    /// gate execution behind an approval prompt in interactive mode.
    fn is_destructive(&self) -> bool {
        false
    }

    /// Execute the tool with the given arguments
    async fn execute(&self, args: HashMap<String, Value>) -> Result<String>;
}

/// Tool registry that holds all available tools
#[derive(Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        ToolRegistry {
            tools: HashMap::new(),
        }
    }

    /// Register a tool
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    /// Get a tool by name
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    /// List all available tools
    pub fn list_tools(&self) -> Vec<(String, String)> {
        self.tools
            .iter()
            .map(|(name, tool)| (name.clone(), tool.description().to_string()))
            .collect()
    }

    /// Build the tool specs advertised to the model. Only the named tools are
    /// included (in the given order), keeping the advertised set lean so cheap
    /// models stay focused and we spend fewer prompt tokens.
    pub fn tool_specs<S: AsRef<str>>(&self, allow: &[S]) -> Vec<ToolSpec> {
        allow
            .iter()
            .filter_map(|name| self.tools.get(name.as_ref()))
            .map(|tool| ToolSpec {
                name: tool.name().to_string(),
                description: tool.description().to_string(),
                parameters: tool.input_schema(),
            })
            .collect()
    }

    /// Whether the named tool is destructive (modifies the system).
    pub fn is_destructive(&self, name: &str) -> bool {
        self.tools.get(name).map(|t| t.is_destructive()).unwrap_or(false)
    }

    /// Execute a tool by name with arguments
    pub async fn execute(&self, name: &str, args: HashMap<String, Value>) -> Result<String> {
        let tool = self
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tool '{}' not found", name))?;

        tool.execute(args).await.context(format!("Failed to execute tool '{}'", name))
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Directory names that recursive `grep`/`list_files` skip by default. These
/// hold build artifacts, dependencies, or VCS data — searching them wastes
/// tokens and buries real results in noise.
pub const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "dist",
    "build",
    "vendor",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".next",
    ".gradle",
    ".terraform",
];

/// Whether a directory with this name should be skipped during recursive walks.
pub fn is_ignored_dir(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

/// Truncate tool output to at most `max_chars`, keeping the head and tail with
/// an elision marker in the middle. Bounds how many tokens a single
/// observation (file read, shell output) can spend, which matters because the
/// agent re-sends history on every tool iteration.
pub fn truncate_output(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }

    // Keep more of the head than the tail; both ends usually carry signal.
    let head_len = max_chars * 2 / 3;
    let tail_len = max_chars.saturating_sub(head_len);
    let chars: Vec<char> = text.chars().collect();
    let head: String = chars[..head_len].iter().collect();
    let tail: String = chars[total - tail_len..].iter().collect();
    let omitted = total - head_len - tail_len;

    format!(
        "{head}\n\n... [{omitted} characters truncated to save tokens; \
         narrow the request to see more] ...\n\n{tail}"
    )
}

/// Parse a tool call from a string like "read_file(path='src/main.rs', limit=100)"
pub fn parse_tool_call(input: &str) -> Option<(String, HashMap<String, Value>)> {
    let input = input.trim();
    let open_idx = input.find('(')?;
    let name = &input[..open_idx];
    if !is_valid_tool_name(name) {
        return None;
    }

    // Scan from the opening '(' tracking quotes and balanced (), [], {} so we
    // reject trailing prose or chained calls like `read_file(...) and read_file(...)`.
    let mut paren_depth: usize = 1;
    let mut bracket_depth: usize = 0;
    let mut brace_depth: usize = 0;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut matched_close: Option<usize> = None;

    for (rel_idx, ch) in input[open_idx + 1..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match quote {
            Some(q) => {
                if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    quote = None;
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '(' => paren_depth += 1,
                ')' => {
                    if bracket_depth != 0 || brace_depth != 0 {
                        return None;
                    }
                    paren_depth -= 1;
                    if paren_depth == 0 {
                        matched_close = Some(open_idx + 1 + rel_idx);
                        break;
                    }
                }
                '[' => bracket_depth += 1,
                ']' => {
                    if bracket_depth == 0 {
                        return None;
                    }
                    bracket_depth -= 1;
                }
                '{' => brace_depth += 1,
                '}' => {
                    if brace_depth == 0 {
                        return None;
                    }
                    brace_depth -= 1;
                }
                _ => {}
            },
        }
    }

    let args_str = if let Some(close_idx) = matched_close {
        if close_idx + 1 != input.len() {
            return None;
        }
        &input[open_idx + 1..close_idx]
    } else if quote.is_some()
        && paren_depth == 1
        && bracket_depth == 0
        && brace_depth == 0
        && input.ends_with(')')
    {
        // Preserve lenient handling for unbalanced quotes inside a single call
        // (e.g. `foo(x=")`), without panicking.
        &input[open_idx + 1..input.len() - 1]
    } else {
        return None;
    };

    let mut args = HashMap::new();

    // Parse key=value pairs separated by commas outside quotes and nested delimiters
    for pair in split_args(args_str) {
        let pair = pair.trim();
        if let Some((key, value_str)) = pair.split_once('=') {
            let key = key.trim().to_string();
            let value = parse_value(value_str.trim());
            args.insert(key, value);
        }
    }

    Some((name.to_string(), args))
}

/// Split comma-separated tool arguments without splitting inside `'...'` or
/// `"..."` strings or nested `{...}` / `[...]` / `(...)` expressions.
/// Backslash escapes are respected inside both single and double quotes.
fn split_args(args_str: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut brace_depth: usize = 0;
    let mut start = 0;

    for (i, ch) in args_str.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match quote {
            Some(q) => {
                if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    quote = None;
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '(' => paren_depth += 1,
                ')' => paren_depth = paren_depth.saturating_sub(1),
                '[' => bracket_depth += 1,
                ']' => bracket_depth = bracket_depth.saturating_sub(1),
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                ',' if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                    parts.push(&args_str[start..i]);
                    start = i + 1;
                }
                _ => {}
            },
        }
    }

    parts.push(&args_str[start..]);
    parts
}

/// Unescape `\"`, `\'`, and `\\` inside a quoted argument value while
/// leaving other backslash sequences (such as `\n`) verbatim.
fn unescape_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some(esc @ ('"' | '\'' | '\\')) => out.push(esc),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_valid_tool_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parse a value string into a JSON Value
fn parse_value(s: &str) -> Value {
    let s = s.trim();

    // Remove surrounding quotes if present
    if let Some(inner) = s
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    {
        return Value::String(unescape_quoted(inner));
    }
    if let Some(inner) = s
        .strip_prefix('\'')
        .and_then(|rest| rest.strip_suffix('\''))
    {
        return Value::String(unescape_quoted(inner));
    }

    // Try to parse JSON objects or arrays
    if s.starts_with('{') || s.starts_with('[') {
        if let Ok(val) = serde_json::from_str::<Value>(s) {
            return val;
        }
    }

    // Try to parse as boolean
    if s.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if s.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }

    // Try to parse as number
    if let Ok(num) = s.parse::<i64>() {
        return Value::from(num);
    }
    if let Ok(num) = s.parse::<f64>() {
        if num.is_finite() {
            return Value::from(num);
        }
    }

    // Default to string
    Value::String(s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_tool_call() {
        let result = parse_tool_call("read_file(path='src/main.rs', limit=100)");
        assert!(result.is_some());
        let (name, args) = result.unwrap();
        assert_eq!(name, "read_file");
        assert_eq!(args.get("path"), Some(&Value::String("src/main.rs".to_string())));
        assert_eq!(args.get("limit"), Some(&Value::from(100)));
    }

    #[test]
    fn test_parse_tool_call_with_quotes() {
        let result = parse_tool_call(r#"grep(pattern="TODO", path="src/")"#);
        assert!(result.is_some());
    }

    #[test]
    fn test_parse_tool_call_valid_forms() {
        let (name, args) = parse_tool_call("checkpoint_probe()").unwrap();
        assert_eq!(name, "checkpoint_probe");
        assert!(args.is_empty());

        let (name, args) =
            parse_tool_call(r#"bash(command="printf 'if true\n' > broken.sh")"#).unwrap();
        assert_eq!(name, "bash");
        assert_eq!(
            args.get("command"),
            Some(&Value::String(r"printf 'if true\n' > broken.sh".to_string()))
        );

        let (name, args) = parse_tool_call("  list_files(path='.', recursive=true)  ").unwrap();
        assert_eq!(name, "list_files");
        assert_eq!(args.get("path"), Some(&Value::String(".".to_string())));
        assert_eq!(args.get("recursive"), Some(&Value::Bool(true)));
    }

    #[test]
    fn test_parse_tool_call_rejects_inverted_parens_without_panicking() {
        for input in [
            "1) explain fn main(",
            ":) check foo(",
            ")(",
            "a)(b",
            "read_file)",
            "read_file(",
        ] {
            assert_eq!(parse_tool_call(input), None, "expected None for {input:?}");
        }
    }

    #[test]
    fn test_parse_tool_call_rejects_non_call_prose() {
        for input in [
            r#"why does foo(x=") crash?"#,
            "read_file(path='src/main.rs') fails on binary files",
            "explain read_file(path='src/main.rs')",
            "bash (help)",
            "()",
            "123(x=1)",
        ] {
            assert_eq!(parse_tool_call(input), None, "expected None for {input:?}");
        }
    }

    #[test]
    fn test_parse_tool_call_single_quote_values_do_not_panic() {
        let (name, args) = parse_tool_call(r#"foo(x=")"#).unwrap();
        assert_eq!(name, "foo");
        assert_eq!(args.get("x"), Some(&Value::String("\"".to_string())));

        let (name, args) = parse_tool_call("foo(x=')").unwrap();
        assert_eq!(name, "foo");
        assert_eq!(args.get("x"), Some(&Value::String("'".to_string())));
    }

    #[test]
    fn test_parse_value_single_and_empty_quotes() {
        assert_eq!(parse_value("\""), Value::String("\"".to_string()));
        assert_eq!(parse_value("'"), Value::String("'".to_string()));
        assert_eq!(parse_value("\"\""), Value::String(String::new()));
        assert_eq!(parse_value("''"), Value::String(String::new()));
        assert_eq!(parse_value("\"'"), Value::String("\"'".to_string()));
        assert_eq!(parse_value("  \"hello\"  "), Value::String("hello".to_string()));
        assert_eq!(parse_value("  'hello'  "), Value::String("hello".to_string()));
    }

    #[test]
    fn test_parse_tool_call_preserves_commas_and_escapes_in_quotes() {
        let (name, args) = parse_tool_call(r#"bash(command="echo a, b")"#).unwrap();
        assert_eq!(name, "bash");
        assert_eq!(args.get("command"), Some(&Value::String("echo a, b".to_string())));

        let (name, args) =
            parse_tool_call(r#"write_file(path="a.txt", content="x=1, y=2")"#).unwrap();
        assert_eq!(name, "write_file");
        assert_eq!(args.get("path"), Some(&Value::String("a.txt".to_string())));
        assert_eq!(args.get("content"), Some(&Value::String("x=1, y=2".to_string())));

        let (name, args) =
            parse_tool_call(r#"edit_file(path="a.rs", old_string="f(a, b)", new_string="f(a, b, c)")"#)
                .unwrap();
        assert_eq!(name, "edit_file");
        assert_eq!(args.get("path"), Some(&Value::String("a.rs".to_string())));
        assert_eq!(args.get("old_string"), Some(&Value::String("f(a, b)".to_string())));
        assert_eq!(args.get("new_string"), Some(&Value::String("f(a, b, c)".to_string())));

        let (name, args) = parse_tool_call(r#"bash(command="echo \"a, b\"")"#).unwrap();
        assert_eq!(name, "bash");
        assert_eq!(args.get("command"), Some(&Value::String(r#"echo "a, b""#.to_string())));

        let (name, args) =
            parse_tool_call(r#"write_file(path="a\\", content="it\'s a\\nb, c")"#).unwrap();
        assert_eq!(name, "write_file");
        assert_eq!(args.get("path"), Some(&Value::String(r"a\".to_string())));
        assert_eq!(args.get("content"), Some(&Value::String(r"it's a\nb, c".to_string())));

        let (name, args) = parse_tool_call("edit_file(path='a.rs', old_string='f(a, b)')").unwrap();
        assert_eq!(name, "edit_file");
        assert_eq!(args.get("path"), Some(&Value::String("a.rs".to_string())));
        assert_eq!(args.get("old_string"), Some(&Value::String("f(a, b)".to_string())));

        // Unbalanced quotes still do not panic.
        let (name, args) = parse_tool_call(r#"foo(x="a, y=2)"#).unwrap();
        assert_eq!(name, "foo");
        assert_eq!(args.get("x"), Some(&Value::String("\"a, y=2".to_string())));
    }

    #[test]
    fn test_parse_tool_call_rejects_chained_and_unbalanced_calls() {
        for input in [
            "read_file(path='a.rs') and read_file(path='b.rs')",
            "read_file(path='a.rs') && list_files(path='.')",
            "read_file(path='a.rs'))",
            "foo(a=(1, 2)",
            "foo(a=[1, 2)",
            "foo(a={1: 2)",
            "foo(a=1])",
            "foo(a=1})",
        ] {
            assert_eq!(parse_tool_call(input), None, "expected None for {input:?}");
        }
    }

    #[test]
    fn test_parse_tool_call_single_quoted_escapes_and_json_values() {
        let (name, args) = parse_tool_call(
            r"edit_file(path='a\\b.rs', old_string='it\'s, ok', new_string='done\n')",
        )
        .unwrap();
        assert_eq!(name, "edit_file");
        assert_eq!(args.get("path"), Some(&Value::String(r"a\b.rs".to_string())));
        assert_eq!(args.get("old_string"), Some(&Value::String("it's, ok".to_string())));
        assert_eq!(args.get("new_string"), Some(&Value::String(r"done\n".to_string())));

        let (name, args) = parse_tool_call(
            r#"update_plan(items=[{"task":"a, b","status":"pending"},{"task":"c","status":"done"}])"#,
        )
        .unwrap();
        assert_eq!(name, "update_plan");
        assert_eq!(
            args.get("items"),
            Some(&json!([
                {"task": "a, b", "status": "pending"},
                {"task": "c", "status": "done"}
            ]))
        );

        let (name, args) = parse_tool_call(
            r#"mcp_call(tool='t', arguments={"a":1,"b":2,"nested":{"c":[3,4]}})"#,
        )
        .unwrap();
        assert_eq!(name, "mcp_call");
        assert_eq!(args.get("tool"), Some(&Value::String("t".to_string())));
        assert_eq!(
            args.get("arguments"),
            Some(&json!({"a": 1, "b": 2, "nested": {"c": [3, 4]}}))
        );
    }

    #[test]
    fn test_parse_value_non_finite_floats_stay_strings() {
        for raw in ["inf", "-inf", "+inf", "infinity", "-Infinity", "nan", "NaN"] {
            assert_eq!(
                parse_value(raw),
                Value::String(raw.to_string()),
                "expected {raw:?} to remain a string"
            );
        }
        assert_eq!(parse_value("3.5"), json!(3.5));
        assert_eq!(parse_value("-0.25"), json!(-0.25));
    }

    #[test]
    fn truncate_output_passes_through_short_text() {
        let text = "small output";
        assert_eq!(truncate_output(text, 100), text);
    }

    #[test]
    fn truncate_output_elides_long_text_keeping_head_and_tail() {
        let text: String = (0..1000).map(|i| format!("line {}\n", i)).collect();
        let out = truncate_output(&text, 200);
        assert!(out.chars().count() < text.chars().count());
        assert!(out.contains("characters truncated"));
        assert!(out.starts_with("line 0"));
        assert!(out.trim_end().ends_with("line 999"));
    }
}
