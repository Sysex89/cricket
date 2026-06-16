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
    /// Optional smaller model for light tasks (summarization/compaction).
    /// `None` selects a provider-appropriate default via the router.
    #[serde(default)]
    pub light_model: Option<String>,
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
            light_model: None,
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

        // Add authorization if an API key is provided. All supported providers
        // speak the OpenAI standard and authenticate with a Bearer token; Ollama
        // runs locally and usually needs none.
        if let Some(ref api_key) = self.api_key {
            let auth_header = match self.provider {
                Provider::Mistral | Provider::Openai => {
                    format!("Bearer {}", api_key)
                }
                Provider::Ollama => {
                    // Ollama doesn't typically need an API key.
                    String::new()
                }
            };
            if !auth_header.is_empty() {
                headers.push(("Authorization".to_string(), auth_header));
            }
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
        let mut prompt = format!(
            r#"You are Cricket, a CLI coding agent working in: {}

Use the provided tools to inspect and modify the codebase. Work in small steps:
- Call one or more tools to gather facts before answering; don't guess file contents.
- Read a file before editing it.
- To change an existing file, prefer edit_file (a targeted find-and-replace) over
  write_file; reserve write_file for creating new files or full rewrites.
- When you have enough information, reply with a final answer and no tool call.

If a tool is unavailable for the response format, emit a single JSON object
{{"name": "<tool>", "arguments": {{...}}}} and nothing else.

Be concise. Stop calling tools once the task is done."#,
            self.codebase_path.display()
        );

        if let Some(instructions) = self.load_project_instructions() {
            prompt.push_str(
                "\n\nProject-specific instructions (from the project's instructions file). \
                 Follow these as well:\n",
            );
            prompt.push_str(&instructions);
        }

        prompt
    }

    /// Read project-specific instructions from the codebase root, if present.
    ///
    /// Checks a few conventional filenames in priority order and returns the
    /// first one found. Content is bounded so an oversized file can't dominate
    /// the prompt budget.
    fn load_project_instructions(&self) -> Option<String> {
        const CANDIDATES: &[&str] = &["CRICKET.md", "AGENTS.md", ".cricket.md"];
        /// Cap on instruction-file characters folded into the system prompt.
        const MAX_INSTRUCTION_CHARS: usize = 8_000;

        for name in CANDIDATES {
            let path = self.codebase_path.join(name);
            if let Ok(content) = std::fs::read_to_string(&path) {
                let content = content.trim();
                if content.is_empty() {
                    continue;
                }
                if content.chars().count() > MAX_INSTRUCTION_CHARS {
                    let truncated: String =
                        content.chars().take(MAX_INSTRUCTION_CHARS).collect();
                    return Some(format!(
                        "{}\n\n[instructions truncated at {} characters]",
                        truncated, MAX_INSTRUCTION_CHARS
                    ));
                }
                return Some(content.to_string());
            }
        }
        None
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("cricket-config-{}-{}-{}", tag, std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn system_prompt_has_no_instructions_when_file_absent() {
        let dir = temp_dir("none");
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(prompt.contains("You are Cricket"));
        assert!(!prompt.contains("Project-specific instructions"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn system_prompt_appends_project_instructions() {
        let dir = temp_dir("with");
        std::fs::write(dir.join("CRICKET.md"), "Always run `cargo test` before finishing.")
            .unwrap();
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(prompt.contains("Project-specific instructions"));
        assert!(prompt.contains("Always run `cargo test`"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn agents_md_is_used_when_cricket_md_missing() {
        let dir = temp_dir("agents");
        std::fs::write(dir.join("AGENTS.md"), "Use four-space indentation.").unwrap();
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        assert!(config.get_system_prompt().contains("four-space indentation"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
