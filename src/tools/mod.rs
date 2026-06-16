use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

use crate::llm::ToolSpec;

pub mod file_tools;
pub mod git_tools;
pub mod grep_tools;
pub mod shell_tools;

/// Trait for all tools that can be executed by the agent
#[async_trait]
pub trait Tool: Send + Sync {
    /// Get the name of the tool
    fn name(&self) -> &str;

    /// Get a description of what the tool does
    fn description(&self) -> &str;

    /// Get the human-readable schema of parameters this tool accepts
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
    pub fn tool_specs(&self, allow: &[&str]) -> Vec<ToolSpec> {
        allow
            .iter()
            .filter_map(|name| self.tools.get(*name))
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

/// Parse a tool call from a string like "read_file(path='src/main.rs', limit=100)"
pub fn parse_tool_call(input: &str) -> Option<(String, HashMap<String, Value>)> {
    // Try to parse as function call
    let input = input.trim();

    // Find opening parenthesis
    if let Some(open_idx) = input.find('(') {
        let name = &input[..open_idx].trim();
        let args_str = &input[open_idx + 1..input.rfind(')')?];

        let mut args = HashMap::new();

        // Parse key=value pairs separated by commas
        for pair in args_str.split(',') {
            let pair = pair.trim();
            if let Some(eq_idx) = pair.find('=') {
                let key = pair[..eq_idx].trim().to_string();
                let value_str = pair[eq_idx + 1..].trim();

                // Parse the value
                let value = parse_value(value_str);
                args.insert(key, value);
            }
        }

        return Some((name.to_string(), args));
    }

    None
}

/// Parse a value string into a JSON Value
fn parse_value(s: &str) -> Value {
    let s = s.trim();

    // Remove surrounding quotes if present
    if s.starts_with('"') && s.ends_with('"') || s.starts_with('\'') && s.ends_with('\'') {
        return Value::String(s[1..s.len() - 1].to_string());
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
        return Value::from(num);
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
}
