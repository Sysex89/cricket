use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use dirs;
use env_logger;
use log::{debug, error, info};
use rustyline::{DefaultEditor, Result as RLResult};
use std::path::PathBuf;
use std::sync::Arc;
use std::fs;

mod agent;
mod config;
mod harness;
mod llm;
mod models;
mod rag;
mod repl;
mod tools;

use agent::Agent;
use config::Config;

/// Cricket - A CLI coding agent for codebase operations
#[derive(Parser, Debug)]
#[command(name = "cricket")]
#[command(author = "Cricket Agent")]
#[command(version = "0.1.0")]
#[command(about = "A CLI coding agent that helps you navigate and modify codebases", long_about = None)]
struct Args {
    /// Path to the codebase directory (default: current directory)
    #[arg(short, long, value_name = "DIRECTORY")]
    path: Option<PathBuf>,

    /// LLM provider to use
    #[arg(long, value_enum, default_value = "mistral")]
    provider: Provider,

    /// Model to use
    #[arg(long, default_value = "mistral-small")]
    model: String,

    /// API key for the LLM provider (overrides key files and LLM_API_KEY env var)
    #[arg(short, long)]
    api_key: Option<String>,

    /// API endpoint URL (overrides default for provider)
    #[arg(long, env = "LLM_API_URL")]
    api_url: Option<String>,

    /// Maximum tokens in response
    #[arg(long, default_value_t = 4096)]
    max_tokens: usize,

    /// Temperature for sampling
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,

    /// Start in interactive mode (default)
    #[arg(short, long)]
    interactive: bool,

    /// Execute a single command and exit
    #[arg(short, long, value_name = "COMMAND")]
    command: Option<String>,

    /// Auto-approve destructive tool calls (write/delete/bash/git) without prompting
    #[arg(short = 'y', long)]
    yes: bool,

    /// List available tools and exit
    #[arg(long)]
    list_tools: bool,

    /// Start in REPL mode (direct LLM chat)
    #[arg(long)]
    repl: bool,
}

#[derive(
    Copy,
    Clone,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    ValueEnum,
    Debug,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum Provider {
    /// Mistral AI API
    Mistral,
    /// OpenAI API
    Openai,
    /// Anthropic API
    Anthropic,
    /// Local Ollama instance
    Ollama,
    /// Qwen API
    Qwen,
    /// Codestral API
    Codestral,
    /// OpenRouter API (multi-model gateway)
    Openrouter,
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Provider::Mistral => write!(f, "mistral"),
            Provider::Openai => write!(f, "openai"),
            Provider::Anthropic => write!(f, "anthropic"),
            Provider::Ollama => write!(f, "ollama"),
            Provider::Qwen => write!(f, "qwen"),
            Provider::Codestral => write!(f, "codestral"),
            Provider::Openrouter => write!(f, "openrouter"),
        }
    }
}

/// Read a `key.<provider>` file, returning the trimmed contents if non-empty.
fn read_provider_key_file(provider: Provider) -> Option<String> {
    let path = format!("key.{}", provider);
    fs::read_to_string(&path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Read the generic `key` file (legacy fallback).
fn read_generic_key_file() -> Option<String> {
    fs::read_to_string("key")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Keys loaded for every known provider. Built once at startup so future
/// routing logic can dispatch to whichever provider it picks.
#[derive(Debug, Clone, Default)]
struct ProviderKeys {
    keys: std::collections::HashMap<Provider, String>,
}

impl ProviderKeys {
    /// Load keys for all providers from `key.<provider>` files.
    fn load_all() -> Self {
        let mut keys = std::collections::HashMap::new();
        for p in [
            Provider::Mistral,
            Provider::Openai,
            Provider::Anthropic,
            Provider::Qwen,
            Provider::Codestral,
            Provider::Openrouter,
        ] {
            if let Some(k) = read_provider_key_file(p) {
                keys.insert(p, k);
            }
        }
        ProviderKeys { keys }
    }

    fn get(&self, provider: Provider) -> Option<&String> {
        self.keys.get(&provider)
    }

    fn set(&mut self, provider: Provider, key: String) {
        self.keys.insert(provider, key);
    }

    fn loaded_providers(&self) -> Vec<Provider> {
        let mut v: Vec<_> = self.keys.keys().copied().collect();
        v.sort();
        v
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    // Initialize logging
    if args.verbose {
        env_logger::Builder::new()
            .filter_level(log::LevelFilter::Debug)
            .init();
    } else {
        env_logger::Builder::new()
            .filter_level(log::LevelFilter::Info)
            .init();
    }

    info!("Starting Cricket CLI Agent");
    debug!("Args: {:?}", args);

    // Resolve the active model: registry lookup wins, otherwise fall back to
    // the raw --provider/--model values supplied on the CLI.
    let (active_provider, active_model_id) = match models::lookup(&args.model) {
        Some(m) => (m.provider, m.model_id.to_string()),
        None => (args.provider, args.model.clone()),
    };

    // Load keys for every provider that has a key.<provider> file. This is
    // groundwork for cross-provider routing — even unused keys stay loaded.
    let mut keys = ProviderKeys::load_all();

    // Active-provider overrides: --api-key > LLM_API_KEY > generic `key` file.
    if let Some(cli_key) = args.api_key.clone() {
        keys.set(active_provider, cli_key);
    } else if let Ok(env_key) = std::env::var("LLM_API_KEY") {
        if !env_key.is_empty() {
            keys.set(active_provider, env_key);
        }
    } else if keys.get(active_provider).is_none() {
        if let Some(generic) = read_generic_key_file() {
            keys.set(active_provider, generic);
        }
    }

    info!(
        "Loaded keys for: {:?}; active: {} ({})",
        keys.loaded_providers(),
        active_provider,
        active_model_id
    );

    let config = Config {
        codebase_path: args.path.clone().unwrap_or_else(|| PathBuf::from(".")),
        provider: active_provider,
        model: active_model_id,
        api_key: keys.get(active_provider).cloned(),
        api_url: args.api_url.clone(),
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        ..Default::default()
    };

    debug!("Configuration: {:?}", config);

    // Validate configuration
    config.validate().context("Invalid configuration")?;

    // Initialize LLM client
    let llm_provider = llm::providers::create_provider(&config)
        .await
        .context("Failed to create LLM provider")?;

    // Choose a confirmation policy for destructive tool calls: --yes approves
    // everything; interactive sessions prompt; non-interactive (-c) declines.
    let confirmer: Arc<dyn agent::Confirmer> = if args.yes {
        Arc::new(agent::AllowAll)
    } else if args.command.is_some() {
        Arc::new(agent::DenyAll)
    } else {
        Arc::new(agent::StdinConfirmer)
    };

    // Create agent
    let mut agent = Agent::new(config.clone(), llm_provider)?.with_confirmer(confirmer);

    // List tools and exit if requested
    if args.list_tools {
        println!("Available tools:");
        for (name, description) in agent.list_tools() {
            println!("  {}: {}", name, description);
        }
        return Ok(());
    }

    // REPL mode (direct LLM chat)
    if args.repl {
        return repl::run_standalone_repl(
            Some(args.provider.to_string()),
            Some(args.model.clone()),
            args.api_key.clone(),
            args.api_url.clone(),
        )
        .await;
    }

    // Handle single command mode
    if let Some(command) = args.command {
        info!("Executing command: {}", command);
        let result = agent.execute_command(&command).await;
        match result {
            Ok(response) => println!("{}", response),
            Err(e) => error!("Command failed: {}", e),
        }
        return Ok(());
    }
    let interactive = args.interactive || args.command.is_none();
    // Interactive mode
    if interactive {
        run_interactive_mode(&mut agent).await?;
    }

    Ok(())
}

async fn run_interactive_mode(agent: &mut Agent) -> Result<()> {
    info!("Starting interactive mode. Type 'exit', 'quit', or 'q' to exit.");
    info!("Type 'help' for available commands.");

    let mut rl = DefaultEditor::new()?;
    let history_file = dirs::home_dir()
        .map(|p| p.join(".cricket_history"))
        .unwrap_or_else(|| PathBuf::from(".cricket_history"));

    if rl.load_history(&history_file).is_err() {
        debug!("No history file found, starting fresh");
    }

    loop {
        let prompt = format!("{} > ", agent.config().codebase_path.display());
        let readline = rl.readline(&prompt);

        match readline {
            RLResult::Ok(line) => {
                rl.add_history_entry(line.as_str())?;
                rl.save_history(&history_file)?;

                if line.trim().is_empty() {
                    continue;
                }

                match line.trim() {
                    "exit" | "quit" | "q" => {
                        info!("Goodbye!");
                        break;
                    }
                    "help" | "?" => {
                        print_help();
                        continue;
                    }
                    "clear" | "cls" => {
                        // Clear screen - simple approach
                        println!("\x1bc");
                        continue;
                    }
                    "tools" | "list-tools" => {
                        println!("Available tools:");
                        for (name, description) in agent.list_tools() {
                            println!("  {}: {}", name, description);
                        }
                        continue;
                    }
                    _ => {}
                }

                // Process the command
                let response = agent.execute_command(&line).await;
                match response {
                    Ok(output) => {
                        println!("{}", output);
                    }
                    Err(e) => {
                        error!("Error: {}", e);
                    }
                }
            }
            RLResult::Err(e) => {
                error!("Readline error: {}", e);
                break;
            }
        }
    }

    Ok(())
}

fn print_help() {
    println!("Cricket CLI Agent - Interactive Mode");
    println!();
    println!("Commands:");
    println!("  help, ?          - Show this help message");
    println!("  exit, quit, q    - Exit the agent");
    println!("  clear, cls       - Clear the screen");
    println!("  tools            - List available tools");
    println!("  <command>        - Execute a command or natural language request");
    println!();
    println!("Tool Usage:");
    println!("  Use natural language to request operations:");
    println!("    - 'read src/main.rs'");
    println!("    - 'search for TODO comments'");
    println!("    - 'run git status'");
    println!("    - 'list files in src/'");
    println!("  Or use explicit tool calls:");
    println!("    - 'read_file(path=\"src/main.rs\")'");
    println!("    - 'grep(pattern=\"TODO\", path=\"src/\")'");
    println!("    - 'bash(command=\"git status\")'");
    println!();
}
