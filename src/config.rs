use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

use crate::Provider;

/// Configuration for the Cricket agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Path to the codebase directory
    pub codebase_path: PathBuf,
    /// LLM provider to use
    pub provider: Provider,
    /// Model to use
    pub model: String,
    /// API key for the LLM provider
    pub api_key: Option<String>,
    /// API endpoint URL
    pub api_url: Option<String>,
    /// Maximum tokens in response
    pub max_tokens: usize,
    /// Temperature for sampling (0.0 to 1.0)
    pub temperature: f32,
    /// Timeout for API requests in seconds
    pub timeout: u64,
    /// Whether to stream responses
    pub stream: bool,
    /// Additional headers for API requests
    pub extra_headers: Vec<(String, String)>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            codebase_path: PathBuf::from("."),
            provider: Provider::Mistral,
            model: "mistral-tiny".to_string(),
            api_key: None,
            api_url: None,
            max_tokens: 4096,
            temperature: 0.7,
            timeout: 30,
            stream: false,
            extra_headers: Vec::new(),
        }
    }
}

impl Config {
    /// Validate the configuration
    pub fn validate(&self) -> Result<()> {
        // Check that codebase path exists
        if !self.codebase_path.exists() {
            return Err(anyhow::anyhow!(
                "Codebase path does not exist: {}",
                self.codebase_path.display()
            ));
        }

        if !self.codebase_path.is_dir() {
            return Err(anyhow::anyhow!(
                "Codebase path is not a directory: {}",
                self.codebase_path.display()
            ));
        }

        // Validate temperature
        if self.temperature < 0.0 || self.temperature > 1.0 {
            return Err(anyhow::anyhow!(
                "Temperature must be between 0.0 and 1.0, got: {}",
                self.temperature
            ));
        }

        // Validate max_tokens
        if self.max_tokens == 0 {
            return Err(anyhow::anyhow!(
                "max_tokens must be greater than 0"
            ));
        }

        Ok(())
    }

    /// Get the API endpoint URL for the current provider
    pub fn get_api_url(&self) -> String {
        match self.provider {
            Provider::Mistral => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.mistral.ai/v1/chat/completions".to_string())
            }
            Provider::Openai => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.openai.com/v1/chat/completions".to_string())
            }
            Provider::Anthropic => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.anthropic.com/v1/messages".to_string())
            }
            Provider::Ollama => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "http://localhost:11434/api/chat".to_string())
            }
            Provider::Qwen => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.qwen.ai/v1/chat/completions".to_string())
            }
            Provider::Codestral => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.codestral.ai/v1/chat/completions".to_string())
            }
            Provider::Openrouter => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://openrouter.ai/api/v1/chat/completions".to_string())
            }
        }
    }

    /// Get provider-specific headers
    pub fn get_headers(&self) -> Vec<(String, String)> {
        let mut headers = self.extra_headers.clone();

        // Add content type
        headers.push(("Content-Type".to_string(), "application/json".to_string()));

        // Add authorization if API key is provided
        if let Some(ref api_key) = self.api_key {
            let auth_header = match self.provider {
                Provider::Mistral
                | Provider::Openai
                | Provider::Qwen
                | Provider::Codestral
                | Provider::Openrouter => {
                    format!("Bearer {}", api_key)
                }
                Provider::Anthropic => {
                    format!("Bearer {}", api_key)
                }
                Provider::Ollama => {
                    // Ollama doesn't typically need API key
                    String::new()
                }
            };
            if !auth_header.is_empty() {
                headers.push(("Authorization".to_string(), auth_header));
            }
        }

        // Provider-specific headers
        match self.provider {
            Provider::Anthropic => {
                headers.push(("x-api-key".to_string(), self.api_key.clone().unwrap_or_default()));
                headers.push(("anthropic-version".to_string(), "2023-06-01".to_string()));
            }
            _ => {}
        }

        headers
    }

    /// Get the system prompt for the agent
    pub fn get_system_prompt(&self) -> String {
        format!(
            r#"You are Cricket, a CLI coding agent that helps developers navigate and modify codebases.

Your capabilities include:
- Reading, writing, and searching files
- Executing shell commands
- Running git operations
- Searching for patterns in code

You are currently operating in the directory: {}

Guidelines:
1. Always confirm file operations before making changes
2. Use tools to gather information before answering
3. Be concise and precise in your responses
4. When asked to modify code, read the file first to understand context
5. For complex tasks, break them down into steps and confirm with the user

Available tools (use these for precise operations):
- read_file(path="...", offset=0, limit=100)
- write_file(path="...", content="...", overwrite=true/false)
- grep(pattern="...", path="...", max_matches=20)
- bash(command="...", timeout=30)
- git(command="..."): git status, git diff, git log, etc.

For natural language requests, I will translate them to tool calls.
"#,
            self.codebase_path.display()
        )
    }
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Config {{ codebase_path: {}, provider: {:?}, model: {}, max_tokens: {}, temperature: {} }}",
            self.codebase_path.display(),
            self.provider,
            self.model,
            self.max_tokens,
            self.temperature
        )
    }
}
