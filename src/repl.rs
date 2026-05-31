use anyhow::{Context, Result};
use colored::*;
use log::debug;
use rustyline::{DefaultEditor, Result as RLResult};
use std::path::PathBuf;
use std::sync::Arc;

use crate::config::Config;
use crate::llm::providers::{create_provider, LLMProvider};
use crate::llm::{LLMRequest, Message};

/// A simple REPL for direct LLM interaction
pub struct Repl {
    config: Config,
    llm_provider: Arc<dyn LLMProvider>,
    conversation: Vec<Message>,
}

impl Repl {
    /// Create a new REPL instance
    pub async fn new(provider: Option<String>, model: Option<String>, api_key: Option<String>, api_url: Option<String>) -> Result<Self> {
        // Use provided values or defaults
        let provider = provider.unwrap_or_else(|| "qwen".to_string());
        let model = model.unwrap_or_else(|| "qwen3.5-9b".to_string());
        
        // Parse provider enum
        let provider_enum: crate::Provider = match provider.to_lowercase().as_str() {
            "mistral" => crate::Provider::Mistral,
            "openai" => crate::Provider::Openai,
            "anthropic" => crate::Provider::Anthropic,
            "ollama" => crate::Provider::Ollama,
            "qwen" => crate::Provider::Qwen,
            "codestral" => crate::Provider::Codestral,
            "openrouter" => crate::Provider::Openrouter,
            _ => {
                eprintln!("Unknown provider: {}. Using qwen.", provider);
                crate::Provider::Qwen
            }
        };

        let config = Config {
            codebase_path: PathBuf::from("."),
            provider: provider_enum,
            model,
            api_key,
            api_url,
            max_tokens: 4096,
            temperature: 0.7,
            timeout: 60,
            stream: false,
            extra_headers: Vec::new(),
        };

        let llm_provider = create_provider(&config)
            .await
            .context("Failed to create LLM provider")?;

        Ok(Repl {
            config,
            llm_provider,
            conversation: Vec::new(),
        })
    }

    /// Run the REPL
    pub async fn run(&mut self) -> Result<()> {
        println!("{}", "=== Cricket LLM REPL ===".bright_green());
        println!("Provider: {}", self.config.provider);
        println!("Model: {}", self.config.model);
        println!("Type 'exit', 'quit', or 'q' to exit.");
        println!("Type 'clear' to clear conversation history.");
        println!();

        let mut rl = DefaultEditor::new()?;
        let history_file = dirs::home_dir()
            .map(|p| p.join(".cricket_repl_history"))
            .unwrap_or_else(|| PathBuf::from(".cricket_repl_history"));

        if rl.load_history(&history_file).is_err() {
            debug!("No REPL history file found");
        }

        loop {
            let prompt = self.get_prompt();
            let readline = rl.readline(&prompt);

            match readline {
                RLResult::Ok(line) => {
                    let line = line.trim();
                    
                    if line.is_empty() {
                        continue;
                    }

                    rl.add_history_entry(line)?;
                    rl.save_history(&history_file)?;

                    // Handle built-in commands
                    match line.to_lowercase().as_str() {
                        "exit" | "quit" | "q" => {
                            println!("{} Goodbye!", "→".bright_blue());
                            break;
                        }
                        "clear" | "cls" | "reset" => {
                            self.conversation.clear();
                            println!("{}", "Conversation cleared.".bright_yellow());
                            continue;
                        }
                        "help" | "?" => {
                            self.print_help();
                            continue;
                        }
                        "history" => {
                            self.print_conversation_history();
                            continue;
                        }
                        _ => {}
                    }

                    // Process the input
                    let response = self.process_input(line).await?;
                    println!("{}", response);
                    println!();
                }
                RLResult::Err(e) => {
                    if !e.to_string().contains("EOF") {
                        eprintln!("Error: {}", e);
                    }
                    break;
                }
            }
        }

        Ok(())
    }

    /// Get the current prompt
    fn get_prompt(&self) -> String {
        match self.config.provider {
            crate::Provider::Qwen => "qwen> ".bright_cyan().to_string(),
            crate::Provider::Codestral => "codestral> ".bright_magenta().to_string(),
            crate::Provider::Mistral => "mistral> ".bright_yellow().to_string(),
            crate::Provider::Openai => "openai> ".bright_white().to_string(),
            crate::Provider::Anthropic => "anthropic> ".bright_blue().to_string(),
            crate::Provider::Ollama => "ollama> ".bright_green().to_string(),
            crate::Provider::Openrouter => "openrouter> ".bright_cyan().to_string(),
        }
    }

    /// Process user input and get LLM response
    pub async fn process_input(&mut self, input: &str) -> Result<String> {
        // Add user message to conversation
        self.conversation.push(Message::new("user", input));

        // Build request
        let request = LLMRequest {
            model: self.config.model.clone(),
            messages: self.conversation.clone(),
            max_tokens: self.config.max_tokens,
            temperature: self.config.temperature,
            stream: self.config.stream,
            tools: Vec::new(),
        };

        debug!("Sending request to LLM: {:?}", request);

        // Get response from LLM
        let response = self.llm_provider.chat(request).await?;

        // Add assistant response to conversation
        self.conversation.push(Message::new("assistant", &response.content));

        Ok(response.content)
    }

    /// Print help message
    fn print_help(&self) {
        println!("{}", "\n=== REPL Commands ===".bright_green());
        println!("  exit, quit, q    - Exit the REPL");
        println!("  clear, cls       - Clear conversation history");
        println!("  history          - Show conversation history");
        println!("  help, ?          - Show this help message");
        println!("  <message>        - Send a message to the LLM");
        println!();
        println!("Provider: {}", self.config.provider);
        println!("Model: {}", self.config.model);
        println!();
    }

    /// Print conversation history
    fn print_conversation_history(&self) {
        if self.conversation.is_empty() {
            println!("{} No conversation history.", "ℹ".bright_blue());
            return;
        }

        println!("{}", "\n=== Conversation History ===".bright_green());
        for (i, msg) in self.conversation.iter().enumerate() {
            let role_indicator = match msg.role.as_str() {
                "user" => "👤".bright_cyan(),
                "assistant" => "🤖".bright_magenta(),
                "system" => "⚙".bright_yellow(),
                _ => "?".bright_white(),
            };
            println!("{} [{}] {}: {}", role_indicator, i + 1, msg.role, msg.content);
        }
        println!();
    }
}

/// Run a standalone REPL
pub async fn run_standalone_repl(
    provider: Option<String>,
    model: Option<String>,
    api_key: Option<String>,
    api_url: Option<String>,
) -> Result<()> {
    let mut repl = Repl::new(provider, model, api_key, api_url).await?;
    repl.run().await?;
    Ok(())
}
