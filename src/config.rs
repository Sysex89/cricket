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
    /// Optional cheaper model used for internal summarization (compaction)
    #[serde(default)]
    pub summary_model: Option<String>,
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
            model: "mistral-small-latest".to_string(),
            summary_model: None,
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

    /// Model to use for internal summarization, falling back to the main model.
    pub fn summary_model(&self) -> &str {
        self.summary_model.as_deref().unwrap_or(&self.model)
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
                Provider::Mistral | Provider::Openai => {
                    format!("Bearer {}", api_key)
                }
                Provider::Anthropic => {
                    // Anthropic authenticates via the x-api-key header (added
                    // below), not Authorization: Bearer.
                    String::new()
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

    /// Get the system prompt for the agent.
    ///
    /// Kept short and directive: smaller open-weights models follow a terse,
    /// tool-focused prompt more reliably and it costs fewer tokens every turn.
    /// Tool schemas are sent separately via the API's native tools field, so
    /// they are not duplicated here.
    pub fn get_system_prompt(&self) -> String {
        format!(
            r#"You are Cricket, a CLI coding agent working in: {}

Use the provided tools to inspect and modify the codebase. Work in small steps:
- Call one or more tools to gather facts before answering; don't guess file contents.
- Read a file before editing it.
- When you have enough information, reply with a final answer and no tool call.

If a tool is unavailable for the response format, emit a single JSON object
{{"name": "<tool>", "arguments": {{...}}}} and nothing else.

Be concise. Stop calling tools once the task is done."#,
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
