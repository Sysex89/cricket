use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use dirs;
use env_logger;
use log::{debug, error, info, warn};
use rustyline::{DefaultEditor, Result as RLResult};
use std::io::IsTerminal;
use std::path::PathBuf;

mod agent;
mod cache_audit;
mod config;
mod hooks;
mod judge;
mod llm;
mod mcp;
mod obs;
mod permissions;
mod preview;
mod receipt;
mod router;
mod sandbox;
mod security;
mod session;
mod skills;
mod tools;
mod worktree;

use agent::Agent;
use config::Config;
use receipt::ReceiptFormat;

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
    #[arg(long, default_value = "mistral-small-latest")]
    model: String,

    /// Smaller model for light tasks like compaction summaries
    /// (default: ministral-3b-2512 on Mistral)
    #[arg(long, alias = "summary-model")]
    light_model: Option<String>,

    /// API key for the LLM provider
    #[arg(short, long, env = "LLM_API_KEY")]
    api_key: Option<String>,

    /// API endpoint URL (overrides default for provider)
    #[arg(long, env = "LLM_API_URL")]
    api_url: Option<String>,

    /// Maximum tokens in response
    #[arg(long, default_value_t = 4096)]
    max_tokens: usize,

    /// Temperature for sampling. Low by default for consistent tool-use
    /// decisions; raise it for more varied prose.
    #[arg(long, default_value_t = 0.2)]
    temperature: f32,

    /// Timeout for LLM API requests in seconds
    #[arg(long, value_name = "SECS", default_value_t = 30)]
    timeout: u64,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,

    /// Start in interactive mode (default)
    #[arg(short, long)]
    interactive: bool,

    /// Execute a single command and exit
    #[arg(short, long, value_name = "COMMAND")]
    command: Option<String>,

    /// Maximum LLM<->tool round trips per user turn
    #[arg(long, default_value_t = 10)]
    max_iterations: usize,

    /// Auto-approve destructive tool calls without prompting
    #[arg(short = 'y', long)]
    yes: bool,

    /// Start in read-only plan mode (investigate and propose a plan only)
    #[arg(long)]
    plan: bool,

    /// Disable streaming of assistant output
    #[arg(long)]
    no_stream: bool,

    /// Send OpenAI-style strict JSON schemas for tool definitions
    #[arg(long)]
    strict_tools: bool,

    /// Optional opt-in prompt cache routing key sent to OpenAI-compatible endpoints
    #[arg(long, value_name = "KEY")]
    prompt_cache_key: Option<String>,

    /// Run this session inside a new isolated git worktree (branch cricket/<name>)
    #[arg(long, value_name = "NAME", num_args = 0..=1, default_missing_value = "auto")]
    worktree: Option<String>,

    /// Resume a saved session by id
    #[arg(long, value_name = "SESSION_ID")]
    resume: Option<String>,

    /// Resume the most recently updated session
    #[arg(long = "continue")]
    continue_last: bool,

    /// List saved sessions and exit
    #[arg(long)]
    list_sessions: bool,

    /// Do not auto-save the session to disk
    #[arg(long)]
    no_save: bool,

    /// Disable automatic conversation compaction
    #[arg(long)]
    no_compact: bool,

    /// Context-token threshold that triggers automatic compaction
    /// (Stage 1 observation masking triggers at 75% of this value; default: 6000)
    #[arg(long, value_name = "TOKENS")]
    compact_threshold: Option<usize>,

    /// Don't force a tool call on the first turn (lets the model answer or ask
    /// for clarification without inspecting the codebase first)
    #[arg(long)]
    no_force_first_tool: bool,

    /// Confine all tool file access to the codebase directory (-p). Paths that
    /// resolve outside it (absolute, .., or via symlinks) are rejected, and
    /// bash/git run with their working directory inside it.
    #[arg(long)]
    confine: bool,

    /// Run shell, smoke_run, and git tools inside a Linux bubblewrap (bwrap) OS
    /// sandbox (implies --confine). Fails closed if bwrap is unavailable or
    /// unprivileged user namespaces are disabled.
    #[arg(long)]
    sandbox: bool,

    /// Allow network access inside --sandbox (default: network namespace unshared)
    #[arg(long)]
    sandbox_allow_network: bool,

    /// Disable the code-running tools (`bash`, `smoke_run`) and all Git helpers
    /// entirely. Combine with --confine to restrict built-in file tools to a single dir.
    #[arg(long)]
    no_shell: bool,

    /// Rewrite a terse first request into a tighter, scope-preserving task
    /// statement (printed for you to see) before the agent acts on it.
    #[arg(long)]
    reprompt: bool,

    /// Disable the verify-before-done gate. By default, when the agent writes
    /// runnable code it must pass a deterministic check before it may declare
    /// the task done; this flag turns that enforcement off.
    #[arg(long)]
    no_verify: bool,

    /// Override the verify-gate's check command, run verbatim after the agent
    /// writes code (e.g. "make test"). Takes precedence over auto-detection and
    /// over CRICKET_VERIFY / a .cricket/verify file in the project root.
    #[arg(long, value_name = "CMD")]
    verify_cmd: Option<String>,

    /// How to print the per-turn receipt: what the harness saw change, which
    /// checks ran, what is still unverified, and token use.
    #[arg(long, value_enum, value_name = "FORMAT", default_value = "text")]
    receipt: ReceiptFormat,

    /// Optional TypeSafe Jev receipt claim checker mode
    #[arg(long, value_enum, default_value = "off")]
    judge: judge::JudgeMode,

    /// TypeSafe Jev API endpoint URL
    #[arg(long, env = "TYPESAFE_API_URL")]
    judge_url: Option<String>,

    /// TypeSafe Jev model name
    #[arg(long, default_value = "jev-1.14.0")]
    judge_model: String,

    /// TypeSafe Jev API key
    #[arg(long, env = "TYPESAFE_API_KEY")]
    judge_api_key: Option<String>,

    /// Connect an allowlisted stdio MCP server from ~/.cricket/mcp.json (repeatable)
    #[arg(long = "mcp", value_name = "SERVER_NAME")]
    mcp: Vec<String>,

    /// Always allow matching tool calls (repeatable, e.g. --allow "bash(cargo test:*)")
    #[arg(long = "allow", value_name = "RULE")]
    allow: Vec<String>,

    /// Always deny matching tool calls (repeatable, overrides --allow and -y)
    #[arg(long = "deny", value_name = "RULE")]
    deny: Vec<String>,

    /// List available tools and exit
    #[arg(long)]
    list_tools: bool,
}

#[derive(
    Copy,
    Clone,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    ValueEnum,
    Debug,
    serde::Serialize,
    serde::Deserialize,
)]
enum Provider {
    /// Mistral AI API
    Mistral,
    /// OpenAI-compatible API
    Openai,
    /// Local Ollama instance
    Ollama,
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Provider::Mistral => write!(f, "mistral"),
            Provider::Openai => write!(f, "openai"),
            Provider::Ollama => write!(f, "ollama"),
        }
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
    debug!("Provider: {}, model: {}", args.provider, args.model);

    // Build configuration. Resolve the API key first against the original
    // codebase root (gitignored key.<provider> files are not in fresh worktrees).
    let original_path = args.path.clone().unwrap_or_else(|| PathBuf::from("."));
    let api_key = config::resolve_api_key(args.provider, args.api_key.clone(), &original_path);

    let active_worktree = if let Some(ref wt_name) = args.worktree {
        let wt = worktree::WorktreeSession::create(&original_path, Some(wt_name.as_str()))
            .context("Failed to create isolated git worktree")?;
        eprintln!(
            "Using isolated worktree {} (branch {})",
            wt.worktree_path.display(),
            wt.branch
        );
        Some(wt)
    } else {
        None
    };
    let codebase_path = active_worktree
        .as_ref()
        .map(|wt| wt.worktree_path.clone())
        .unwrap_or(original_path);

    let config = Config {
        codebase_path,
        provider: args.provider,
        model: args.model.clone(),
        light_model: args.light_model.clone(),
        api_key,
        api_url: args.api_url.clone(),
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        timeout: args.timeout,
        strict_tools: args.strict_tools,
        prompt_cache_key: args.prompt_cache_key.clone(),
        ..Default::default()
    };

    debug!("Configuration: {:?}", config);

    // Validate configuration
    config.validate().context("Invalid configuration")?;

    // Initialize LLM client
    let llm_provider = llm::providers::create_provider(&config)
        .await
        .context("Failed to create LLM provider")?;

    // Create agent
    let mut agent = Agent::new(config.clone(), llm_provider)?;
    agent.set_max_iterations(args.max_iterations);
    agent.set_auto_approve(args.yes);
    agent.set_stream(!args.no_stream);
    agent.set_auto_save(!args.no_save);
    agent.set_compaction(!args.no_compact);
    if let Some(tokens) = args.compact_threshold {
        agent.set_compact_threshold(tokens);
    }
    agent.set_plan_mode(args.plan);
    agent.set_force_first_tool(!args.no_force_first_tool);
    agent.set_confine(args.confine);
    if args.sandbox {
        agent
            .enable_os_sandbox(args.sandbox_allow_network)
            .context("Failed to initialize OS sandbox")?;
        if let Some(common_dir) = active_worktree.as_ref().and_then(|wt| wt.git_common_dir.clone()) {
            agent
                .add_sandbox_writable_path(common_dir)
                .context("Failed to mount git metadata for sandboxed worktree")?;
        }
    }
    agent.set_allow_shell(!args.no_shell);
    agent.set_judge(judge::JudgeConfig {
        mode: args.judge,
        api_url: args.judge_url.unwrap_or_default(),
        api_key: args.judge_api_key,
        model: args.judge_model,
        timeout_secs: 5,
    });
    if !args.mcp.is_empty() {
        agent
            .connect_mcp_servers(&args.mcp)
            .await
            .context("Failed to connect MCP servers")?;
    }
    agent.set_reprompt(args.reprompt);
    agent.set_verify(!args.no_verify);
    agent.set_verify_cmd(args.verify_cmd.clone());
    for rule in &args.allow {
        agent
            .add_allow_rule(rule)
            .with_context(|| format!("Invalid --allow rule '{}'", rule))?;
    }
    for rule in &args.deny {
        agent
            .add_deny_rule(rule)
            .with_context(|| format!("Invalid --deny rule '{}'", rule))?;
    }

    // List sessions and exit if requested
    if args.list_sessions {
        let sessions = session::list_sessions().context("Failed to list sessions")?;
        if sessions.is_empty() {
            println!("No saved sessions.");
        } else {
            println!("Saved sessions (most recent first):");
            for meta in sessions {
                println!("  {}  ({} msgs)  {}", meta.id, meta.message_count, meta.preview);
            }
        }
        return Ok(());
    }

    // List tools and exit if requested
    if args.list_tools {
        println!("Available tools:");
        for (name, description) in agent.list_tools() {
            println!("  {}: {}", name, description);
        }
        return Ok(());
    }

    // Resume a session if requested (explicit id wins over --continue).
    let resume_id = args
        .resume
        .clone()
        .or_else(|| if args.continue_last { session::latest_session_id() } else { None });
    if let Some(id) = resume_id {
        let loaded = session::Session::load(&id)
            .with_context(|| format!("Could not resume session {}", id))?;
        let count = loaded.messages.len();
        agent.resume(loaded)?;
        info!("Resumed session {} ({} messages)", id, count);
    }

    // Handle single command mode
    if let Some(command) = args.command {
        info!("Executing command: {}", security::redact(&command, config.api_key.as_deref()));
        let result = agent.execute_command(&command).await;
        match result {
            // Streamed answers are already on stdout and come back empty.
            Ok(response) => {
                if !response.is_empty() {
                    println!("{}", response);
                }
            }
            Err(e) => {
                // Error first, then the receipt of what the harness saw happen.
                // Exit directly so anyhow doesn't print a second "Error:" line.
                eprintln!("Error: {:#}", e);
                emit_receipt(&mut agent, args.receipt);
                drop(agent);
                if let Some(wt) = &active_worktree {
                    eprintln!("{}", wt.finish());
                }
                use std::io::Write;
                let _ = std::io::stdout().flush();
                std::process::exit(1);
            }
        }
        emit_receipt(&mut agent, args.receipt);
        let unverified = agent.last_turn_unverified();
        drop(agent);
        if let Some(wt) = &active_worktree {
            eprintln!("{}", wt.finish());
        }
        if unverified {
            anyhow::bail!("Changes remain unverified");
        }
        return Ok(());
    }
    let interactive = args.interactive || args.command.is_none();
    // Interactive mode
    if interactive {
        let res = run_interactive_mode(&mut agent, args.receipt).await;
        drop(agent);
        if let Some(wt) = &active_worktree {
            eprintln!("{}", wt.finish());
        }
        res?;
    }

    Ok(())
}

async fn run_interactive_mode(agent: &mut Agent, receipt_format: ReceiptFormat) -> Result<()> {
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
        let mode = if agent.plan_mode() { " (plan)" } else { "" };
        let prompt = format!("{}{} > ", agent.config().codebase_path.display(), mode);
        let readline = rl.readline(&prompt);

        match readline {
            RLResult::Ok(line) => {
                rl.add_history_entry(line.as_str())?;
                if let Err(e) = rl.save_history(&history_file) {
                    warn!("Could not save history: {}", e);
                }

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
                    "sessions" => {
                        match session::list_sessions() {
                            Ok(sessions) if sessions.is_empty() => println!("No saved sessions."),
                            Ok(sessions) => {
                                for meta in sessions {
                                    println!(
                                        "  {}  ({} msgs)  {}",
                                        meta.id, meta.message_count, meta.preview
                                    );
                                }
                            }
                            Err(e) => error!("Could not list sessions: {}", e),
                        }
                        continue;
                    }
                    "save" => {
                        match agent.save_session() {
                            Ok(path) => println!("Saved session to {}", path.display()),
                            Err(e) => error!("Could not save session: {}", e),
                        }
                        continue;
                    }
                    "new" => {
                        agent.new_session()?;
                        println!("Started new session {}", agent.session_id());
                        continue;
                    }
                    "compact" | "/compact" => {
                        match agent.compact_now().await {
                            Ok(msg) => println!("{}", msg),
                            Err(e) => error!("Could not compact conversation: {}", e),
                        }
                        continue;
                    }
                    "undo" | "/undo" => {
                        match agent.undo_last_turn() {
                            Ok(msg) => println!("{}", msg),
                            Err(e) => error!("Could not undo: {}", e),
                        }
                        continue;
                    }
                    "cache" | "/cache" => {
                        println!("{}", agent.cache_report());
                        continue;
                    }
                    "plan" => {
                        agent.set_plan_mode(true);
                        println!("Plan mode ON - read-only. Describe the task; I'll propose a plan.");
                        continue;
                    }
                    "plan off" | "execute" => {
                        agent.set_plan_mode(false);
                        println!("Plan mode OFF - changes are now allowed.");
                        continue;
                    }
                    _ => {}
                }

                // Process the command
                let was_plan = agent.plan_mode();
                let response = run_command_cancellable(agent, &line).await;
                let turn_succeeded = match response {
                    Ok(output) => {
                        // Streamed answers are already printed and return empty.
                        if !output.is_empty() {
                            println!("{}", output);
                        }
                        true
                    }
                    Err(e) => {
                        error!("Error: {}", e);
                        false
                    }
                };
                emit_receipt(agent, receipt_format);

                // After producing a plan, offer to carry it out.
                if should_offer_plan_execution(was_plan, agent.plan_mode(), turn_succeeded)
                    && prompt_yes_no("\nExecute this plan now?")
                {
                    agent.set_plan_mode(false);
                    println!("Switching to execution mode...");
                    match run_command_cancellable(
                        agent,
                        "Proceed with the implementation as planned.",
                    )
                    .await
                    {
                        Ok(output) => {
                            if !output.is_empty() {
                                println!("{}", output);
                            }
                        }
                        Err(e) => error!("Error: {}", e),
                    }
                    emit_receipt(agent, receipt_format);
                }
            }
            RLResult::Err(rustyline::error::ReadlineError::Interrupted) => {
                println!("^C");
                continue;
            }
            RLResult::Err(rustyline::error::ReadlineError::Eof) => {
                info!("Goodbye!");
                break;
            }
            RLResult::Err(e) => {
                error!("Readline error: {}", e);
                break;
            }
        }
    }

    Ok(())
}

/// Run an interactive command with a scoped Ctrl-C watcher that cancels the
/// agent's turn token instead of killing the REPL process.
async fn run_command_cancellable(agent: &mut Agent, input: &str) -> Result<String> {
    let token = agent.cancel_token();
    token.reset();
    let watcher = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            token.cancel();
        }
    });
    let result = agent.execute_command(input).await;
    watcher.abort();
    result
}

/// Print the last command's receipt in the chosen format and log it to obs.
fn emit_receipt(agent: &mut Agent, format: ReceiptFormat) {
    let Some(receipt) = agent.take_receipt() else { return };
    let json = receipt.to_json();
    obs::log_receipt(&json);
    match format {
        ReceiptFormat::Text => {
            println!("\n{}", receipt.render_text(std::io::stdout().is_terminal()))
        }
        ReceiptFormat::Json => match serde_json::to_string(&json) {
            Ok(line) => println!("{}", line),
            Err(e) => error!("Could not serialize receipt: {}", e),
        },
        ReceiptFormat::Off => {}
    }
}

/// Offer to execute a plan only when the turn started and remained in plan
/// mode and succeeded.
fn should_offer_plan_execution(was_plan: bool, is_plan: bool, turn_succeeded: bool) -> bool {
    turn_succeeded && was_plan && is_plan
}

/// Prompt the user for a yes/no answer, defaulting to no.
fn prompt_yes_no(question: &str) -> bool {
    use std::io::{self, Write};
    print!("{} [y/N] ", question);
    let _ = io::stdout().flush();
    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return false;
    }
    matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
}

fn print_help() {
    println!("Cricket CLI Agent - Interactive Mode");
    println!();
    println!("Commands:");
    println!("  help, ?          - Show this help message");
    println!("  exit, quit, q    - Exit the agent");
    println!("  clear, cls       - Clear the screen");
    println!("  tools            - List available tools");
    println!("  sessions         - List saved sessions");
    println!("  save             - Save the current session to disk");
    println!("  new              - Start a fresh session");
    println!("  compact, /compact - Mask stale tool outputs and summarize older history");
    println!("  undo, /undo      - Revert file edits made in the last turn");
    println!("  cache, /cache    - Show KV-cache prefix stability and hit rate");
    println!("  plan             - Enter read-only plan mode");
    println!("  plan off         - Leave plan mode (allow changes)");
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
    println!("After each request a receipt shows what the harness saw: files changed,");
    println!("checks run (ok/FAIL), files still unverified, and tokens used.");
    println!("Choose its format at startup with --receipt text|json|off.");
    println!();
}

#[cfg(test)]
mod tests {
    use super::should_offer_plan_execution;

    #[test]
    fn offers_plan_execution_only_when_plan_turn_succeeded() {
        assert!(should_offer_plan_execution(true, true, true));
        assert!(!should_offer_plan_execution(true, true, false));
        assert!(!should_offer_plan_execution(true, false, true));
        assert!(!should_offer_plan_execution(false, true, true));
        assert!(!should_offer_plan_execution(false, false, true));
        assert!(!should_offer_plan_execution(false, false, false));
    }
}
