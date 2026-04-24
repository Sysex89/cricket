use anyhow::{Context, Result};
use log::{debug, info};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

use crate::config::Config;
use crate::llm::providers::LLMProvider;
use crate::llm::{Conversation, RequestBuilder};
use crate::tools::parse_tool_call;
use crate::tools::ToolRegistry;

/// The main agent that orchestrates tool usage and LLM interaction
pub struct Agent {
    config: Config,
    tool_registry: ToolRegistry,
    #[allow(dead_code)]
    llm_provider: Arc<dyn LLMProvider + Send + Sync>,
    conversation: Conversation,
    history_enabled: bool,
}

impl Agent {
    /// Create a new agent
    pub fn new(
        config: Config,
        llm_provider: Arc<dyn LLMProvider>,
    ) -> Result<Self> {
        let mut tool_registry = ToolRegistry::new();

        // Register all tools
        Self::register_default_tools(&mut tool_registry);

        Ok(Agent {
            config: config.clone(),
            tool_registry,
            llm_provider,
            conversation: Conversation::new(50), // Keep 50 messages in history
            history_enabled: true,
        })
    }

    /// Get the agent's configuration
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// List all available tools
    pub fn list_tools(&self) -> Vec<(String, String)> {
        let mut tools = self.tool_registry.list_tools();
        tools.sort_by(|a, b| a.0.cmp(&b.0));
        tools
    }

    /// Execute a command (can be natural language or explicit tool call)
    pub async fn execute_command(&mut self, input: &str) -> Result<String> {
        // Try to parse as explicit tool call first
        if let Some((tool_name, args)) = parse_tool_call(input) {
            debug!("Parsed as tool call: {} with args {:?}", tool_name, args);
            return self.execute_tool(&tool_name, args).await;
        }

        // Otherwise, treat as natural language and use LLM to understand intent
        // For now, we'll try to map natural language to tool calls
        self.execute_natural_language(input).await
    }

    /// Execute a natural language command
    pub async fn execute_natural_language(&mut self, input: &str) -> Result<String> {
        info!("Processing natural language request: {}", input);

        // Try to map to tool calls based on patterns
        let result = self.map_natural_language_to_tool(input).await;

        if let Some(tool_result) = result {
            return tool_result;
        }

        // If we can't map to a tool, and we have LLM, ask the LLM
        // For now, just return a message about available tools
        let response = self.handle_with_llm(input).await?;
        Ok(response)
    }

    /// Try to map natural language to tool calls
    async fn map_natural_language_to_tool(&mut self, input: &str) -> Option<Result<String>> {
        let input_lower = input.to_lowercase();
        let input_lower = input_lower.trim();

        // Check for file read patterns
        if input_lower.starts_with("read ") || input_lower.contains("read file") {
            let path = extract_path_from_input(input);
            if let Some(p) = path {
                let mut args = HashMap::new();
                args.insert("path".to_string(), Value::String(p));
                return Some(self.execute_tool("read_file", args).await);
            }
        }

        // Check for grep/search patterns
        if input_lower.contains("search for")
            || input_lower.contains("grep")
            || input_lower.contains("find")
        {
            return self.handle_search_request(input).await;
        }

        // Check for list files patterns
        if input_lower.starts_with("list ")
            || input_lower.contains("list files")
            || input_lower.contains("ls")
        {
            let path = extract_path_from_input(input)
                .unwrap_or_else(|| self.config.codebase_path.to_string_lossy().into_owned());
            let mut args = HashMap::new();
            args.insert("path".to_string(), Value::String(path));
            args.insert("recursive".to_string(), Value::Bool(false));
            return Some(self.execute_tool("list_files", args).await);
        }

        // Check for bash/shell patterns
        if input_lower.starts_with("run ")
            || input_lower.starts_with("exec ")
            || input_lower.starts_with("sh ")
            || input_lower.starts_with("bash ")
        {
            let command = input.trim().split_whitespace().skip(1).collect::<Vec<_>>().join(" ");
            if !command.is_empty() {
                let mut args = HashMap::new();
                args.insert("command".to_string(), Value::String(command));
                return Some(self.execute_tool("bash", args).await);
            }
        }

        // Check for git patterns
        if input_lower.starts_with("git ") || input_lower == "git" {
            let command = if input_lower.len() > 4 {
                &input[4..]
            } else {
                "status"
            };
            let mut args = HashMap::new();
            args.insert("command".to_string(), Value::String(command.trim().to_string()));
            return Some(self.execute_tool("git", args).await);
        }

        // Check for write file patterns
        if input_lower.starts_with("write ")
            || input_lower.contains("create file")
            || input_lower.contains("write to")
        {
            return Some(Err(anyhow::anyhow!(
                "File write operations require explicit tool call. Use: write_file(path='...', content='...')"
            )));
        }

        None
    }

    /// Handle search requests
    async fn handle_search_request(&mut self, input: &str) -> Option<Result<String>> {
        let input_lower = input.to_lowercase();

        // Extract pattern and path
        let (pattern, path) = if input_lower.contains("search for") {
            let parts: Vec<&str> = input.splitn(3, "search for ").collect();
            if parts.len() >= 2 {
                let pattern_part = parts[1];
                // Split by " in " or " at " to get path
                if let Some(in_idx) = pattern_part.to_lowercase().find(" in ") {
                    let (pattern, path) = pattern_part.split_at(in_idx);
                    (pattern.trim().to_string(), path[4..].trim().to_string())
                } else {
                    (pattern_part.trim().to_string(), self.config.codebase_path.to_string_lossy().into_owned())
                }
            } else {
                return None;
            }
        } else if input_lower.contains("grep") {
            let parts: Vec<&str> = input.splitn(2, "grep").collect();
            if parts.len() >= 2 {
                let args = parts[1].trim();
                let args_parts: Vec<&str> = args.split_whitespace().collect();
                if args_parts.len() >= 2 {
                    (args_parts[0].to_string(), args_parts[1..].join(" "))
                } else if args_parts.len() == 1 {
                    (args_parts[0].to_string(), self.config.codebase_path.to_string_lossy().into_owned())
                } else {
                    return None;
                }
            } else {
                return None;
            }
        } else {
            return None;
        };

        // Sanitize path - if it's not a valid path, use codebase path
        let search_path = std::path::PathBuf::from(&path);
        let final_path = if search_path.exists() {
            path
        } else {
            self.config.codebase_path.to_string_lossy().into_owned()
        };

        let mut args = HashMap::new();
        args.insert("pattern".to_string(), Value::String(pattern));
        args.insert("path".to_string(), Value::String(final_path));
        args.insert("case_sensitive".to_string(), Value::Bool(false));
        args.insert("recursive".to_string(), Value::Bool(true));

        Some(self.execute_tool("grep", args).await)
    }

    /// Execute a tool by name with arguments
    pub async fn execute_tool(
        &mut self,
        tool_name: &str,
        args: HashMap<String, Value>,
    ) -> Result<String> {
        debug!("Executing tool: {} with args {:?}", tool_name, args);

        // Convert relative paths to absolute if needed
        let mut args_clone = args.clone();
        if let Some(path_val) = args_clone.get_mut("path") {
            if let Some(path_str) = path_val.as_str() {
                let path = std::path::PathBuf::from(path_str);
                if !path.is_absolute() {
                    let absolute = self.config.codebase_path.join(path);
                    if let Some(abs_str) = absolute.to_str() {
                        *path_val = Value::String(abs_str.to_string());
                    }
                }
            }
        }

        // Add to conversation history first (with original args)
        if self.history_enabled {
            let user_content = format!("Tool call: {}({:?})", tool_name, args);
            self.conversation.add_message("user", &user_content);
        }

        // Execute the tool
        let result = self
            .tool_registry
            .execute(&tool_name, args_clone)
            .await
            .context(format!("Failed to execute tool: {}", tool_name))?;

        // Add to conversation history
        if self.history_enabled {
            self.conversation.add_message("assistant", &result);
        }

        Ok(result)
    }

    /// Handle input with LLM
    pub async fn handle_with_llm(&mut self, input: &str) -> Result<String> {
        // Add user message to conversation
        self.conversation.add_message("user", input);

        // Build system message
        let system_prompt = self.config.get_system_prompt();

        // Build request
        let request = RequestBuilder::new()
            .with_model(&self.config.model)
            .with_max_tokens(self.config.max_tokens)
            .with_temperature(self.config.temperature)
            .with_stream(false)
            .add_system_message(&system_prompt)
            .with_messages(self.conversation.get_messages())
            .build();

        // Send to LLM
        let response = self
            .llm_provider
            .chat(request)
            .await
            .context("Failed to get response from LLM")?;

        // Add assistant response to conversation
        self.conversation
            .add_message("assistant", &response.content);

        // Return the response
        Ok(response.content)
    }

    /// Register all default tools
    fn register_default_tools(tool_registry: &mut ToolRegistry) {
        use std::sync::Arc;

        // File tools
        tool_registry.register(Arc::new(crate::tools::file_tools::ReadFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::WriteFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::ListFilesTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::DeleteFileTool));

        // Shell tool
        tool_registry.register(Arc::new(crate::tools::shell_tools::ShellTool));

        // Grep tool
        tool_registry.register(Arc::new(crate::tools::grep_tools::GrepTool));

        // Git tools
        tool_registry.register(Arc::new(crate::tools::git_tools::GitTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitStatusTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitDiffTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitLogTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitAddTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitCommitTool));
    }

    /// Clear conversation history
    pub fn clear_history(&mut self) {
        self.conversation.clear();
    }

    /// Enable or disable history
    pub fn set_history_enabled(&mut self, enabled: bool) {
        self.history_enabled = enabled;
    }
}

/// Extract path from input string
fn extract_path_from_input(input: &str) -> Option<String> {
    // Look for quotes or typical path patterns
    if input.contains('"') {
        let parts: Vec<&str> = input.split('"').collect();
        for (i, part) in parts.iter().enumerate() {
            if i % 2 == 1 {
                // This is inside quotes
                return Some(part.to_string());
            }
        }
    }

    if input.contains('\'') {
        let parts: Vec<&str> = input.split('\'').collect();
        for (i, part) in parts.iter().enumerate() {
            if i % 2 == 1 {
                return Some(part.to_string());
            }
        }
    }

    // Try to extract last word that looks like a path (contains / or \)
    for word in input.split_whitespace().rev() {
        if word.contains('/') || word.contains('\\') || word.ends_with(".rs") || word.ends_with(".py") || word.ends_with(".js") {
            return Some(word.to_string());
        }
    }

    None
}
