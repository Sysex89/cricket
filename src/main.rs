use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use dirs;
use env_logger;
use log::{debug, error, info, warn};
use rustyline::{DefaultEditor, Result as RLResult};
use std::io::{IsTerminal, Write as _};
use std::path::{Path, PathBuf};

mod agent;
mod auth;
mod banner;
mod cache_audit;
mod catalog;
mod commands;
mod config;
mod endpoints;
mod git_undo;
mod hooks;
mod judge;
mod llm;
mod local;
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
mod test_suite;
mod tools;
mod tui;
mod ui;
mod worktree;

use agent::Agent;
use catalog::CatalogProvider;
use commands::{
    AuthAction, LocalTarget, ModelAction, PlanAction, ReplInput, SetupAction, SlashCommand,
};
use config::{Config, UserConfig};
pub(crate) use config::Provider;
use receipt::ReceiptFormat;

/// Cricket - A CLI coding agent for codebase operations
#[derive(Parser, Debug)]
#[command(name = "cricket")]
#[command(author = "Cricket Agent")]
#[command(version = "0.1.0")]
#[command(about = "A CLI coding agent that helps you navigate and modify codebases", long_about = None)]
struct Args {
    #[command(subcommand)]
    subcommand: Option<CliCommand>,

    /// Path to the codebase directory (default: current directory)
    #[arg(short, long, value_name = "DIRECTORY")]
    path: Option<PathBuf>,

    /// Named self-hosted/remote GPU endpoint from `[endpoints.<name>]` in ~/.cricket/config.toml
    #[arg(short = 'e', long, value_name = "NAME", env = "CRICKET_ENDPOINT")]
    endpoint: Option<String>,

    /// LLM provider to use [default: mistral]
    #[arg(long, value_enum, env = "CRICKET_PROVIDER")]
    provider: Option<Provider>,

    /// Model to use [default: mistral-small-latest]
    #[arg(long, env = "CRICKET_MODEL")]
    model: Option<String>,

    /// Smaller model for light tasks like compaction summaries
    /// (default: ministral-3b-2512 on Mistral)
    #[arg(long, alias = "summary-model")]
    light_model: Option<String>,

    /// API key for the LLM provider (overrides LLM_API_KEY, provider env vars, auth.json, and key files)
    #[arg(short, long)]
    api_key: Option<String>,

    /// API endpoint URL (overrides default for provider)
    #[arg(long, env = "LLM_API_URL")]
    api_url: Option<String>,

    /// Maximum tokens in a response, thinking included [default: 16384]
    #[arg(long)]
    max_tokens: Option<usize>,

    /// Temperature for sampling [default: 0.2]. Low by default for consistent
    /// tool-use decisions; raise it for more varied prose.
    #[arg(long)]
    temperature: Option<f32>,

    /// Timeout for LLM API requests in seconds [default: 30]
    #[arg(long, value_name = "SECS")]
    timeout: Option<u64>,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,

    /// Start in interactive mode (default)
    #[arg(short, long)]
    interactive: bool,

    /// Use classic plain-text REPL instead of the full-screen TUI
    #[arg(long, env = "CRICKET_NO_TUI")]
    no_tui: bool,

    /// Execute a single command and exit
    #[arg(short, long, value_name = "COMMAND")]
    command: Option<String>,

    /// Maximum LLM<->tool round trips per user turn [default: 50]
    #[arg(long)]
    max_iterations: Option<usize>,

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

    /// Context window size for local providers (e.g. Ollama `num_ctx`; default: 16384 for Ollama)
    #[arg(long, value_name = "TOKENS", env = "CRICKET_NUM_CTX")]
    num_ctx: Option<usize>,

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
    /// (Stage 1 observation masking triggers at 75% of this value; default: based on the model's context size, or 6000 if unknown)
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
    /// checks ran, what is still unverified, and token use [default: text].
    #[arg(long, value_enum, value_name = "FORMAT")]
    receipt: Option<ReceiptFormat>,

    /// Optional TypeSafe Jev claim checker & verify-failure triage mode
    #[arg(long, value_enum, default_value = "off")]
    judge: judge::JudgeMode,

    /// TypeSafe Jev API endpoint URL
    #[arg(long, env = "TYPESAFE_API_URL")]
    judge_url: Option<String>,

    /// TypeSafe Jev model name
    #[arg(long, default_value = "jev-1.14.0")]
    judge_model: String,

    /// TypeSafe Jev API key (overrides JEV_API_KEY, TYPESAFE_API_KEY, auth.json, and key.jev)
    #[arg(long)]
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

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
enum CliCommand {
    /// Manage provider authentication and inspect key resolution
    Auth {
        #[command(subcommand)]
        action: AuthCliAction,
    },
    /// Probe local Ollama, llama.cpp, and saved GPU endpoints (or add/remove remote GPUs)
    Local {
        /// Discover online Tailscale peers (`tailscale status --json`)
        #[arg(long)]
        tailscale: bool,
        #[command(subcommand)]
        action: Option<LocalCliAction>,
    },
}

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
enum AuthCliAction {
    /// Log in to a provider (OpenRouter OAuth PKCE or guided masked key paste)
    Login {
        /// Provider name (openrouter, mistral, openai, jev, custom, ...)
        provider: Option<String>,
        /// Avoid opening a browser (use manual code paste for SSH/headless)
        #[arg(long)]
        no_browser: bool,
    },
    /// Show configured providers and API key resolution sources
    Status,
    /// Remove stored credentials for a provider from auth.json
    Logout {
        /// Provider name (openrouter, mistral, openai, jev, custom, ...)
        provider: String,
    },
}

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
enum LocalCliAction {
    /// Show concurrent status of local Ollama, llama-server, and saved GPU endpoints
    Status,
    /// Probe local Ollama only
    Ollama,
    /// Probe local llama-server only
    #[command(alias = "llama.cpp", alias = "llama-cpp", alias = "llama-server")]
    Llamacpp,
    /// List online Tailscale peers (`tailscale status --json`)
    Tailscale,
    /// Auto-probe a self-hosted GPU host/URL (or register an SSH tunnel) and save to config.toml
    Add {
        /// Hostname or URL (e.g. winpc-ts, https://gpu.tailnet.ts.net, http://192.168.1.42:8000)
        host: Option<String>,
        /// Friendly endpoint name for `-e <name>` (default: derived from host)
        #[arg(long)]
        name: Option<String>,
        /// Override auto-detected provider (`llamacpp`, `ollama`, `openai`)
        #[arg(long)]
        provider: Option<String>,
        /// Pin a default model name for this endpoint
        #[arg(long)]
        model: Option<String>,
        /// SSH destination (`user@gpu-box`) for an ephemeral `ssh -N -L` tunnel
        #[arg(long)]
        ssh: Option<String>,
        /// Remote localhost port to forward over `--ssh` (default: 8080)
        #[arg(long)]
        remote_port: Option<u16>,
        /// Save without probing (useful for offline hosts or SSH-only profiles)
        #[arg(long)]
        no_probe: bool,
    },
    /// Remove a saved `[endpoints.<name>]` profile and its stored bearer token
    #[command(alias = "rm")]
    Remove {
        /// Saved endpoint name to remove
        name: String,
    },
}

/// Merged runtime settings resolved with strict precedence:
/// CLI flags > selected `--endpoint` > env vars > `~/.cricket/config.toml` > compiled defaults.
#[derive(Debug, Clone)]
struct EffectiveSettings {
    endpoint_name: Option<String>,
    endpoint_profile: Option<config::EndpointProfile>,
    provider: Provider,
    model: String,
    light_model: Option<String>,
    api_url: Option<String>,
    max_tokens: usize,
    temperature: f32,
    timeout: u64,
    max_iterations: usize,
    stream: bool,
    strict_tools: bool,
    prompt_cache_key: Option<String>,
    num_ctx: Option<usize>,
    auto_save: bool,
    compact: bool,
    pinned_compact_threshold: Option<usize>,
    default_compact_threshold: Option<usize>,
    verify: bool,
    verify_cmd: Option<String>,
    receipt: ReceiptFormat,
    no_tui: bool,
}

fn parse_receipt_format(raw: &str) -> Result<ReceiptFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(ReceiptFormat::Text),
        "json" => Ok(ReceiptFormat::Json),
        "off" => Ok(ReceiptFormat::Off),
        other => anyhow::bail!(
            "Invalid receipt format '{other}' in config.toml (expected: text, json, off)"
        ),
    }
}

fn resolve_effective_settings(args: &Args, user_cfg: &UserConfig) -> Result<EffectiveSettings> {
    let selected_endpoint = match args.endpoint.as_deref() {
        Some(raw) => {
            let key = raw.trim().to_ascii_lowercase();
            let profile = user_cfg.endpoints.get(&key).cloned().ok_or_else(|| {
                if user_cfg.endpoints.is_empty() {
                    anyhow::anyhow!(
                        "Unknown endpoint '{raw}'. No `[endpoints.<name>]` profiles exist in ~/.cricket/config.toml yet; add one with `cricket local add <host-or-url>`."
                    )
                } else {
                    let names: Vec<&str> = user_cfg.endpoints.keys().map(String::as_str).collect();
                    anyhow::anyhow!(
                        "Unknown endpoint '{raw}'. Saved endpoints: {}",
                        names.join(", ")
                    )
                }
            })?;
            Some((key, profile))
        }
        None => None,
    };

    let endpoint_provider = match selected_endpoint.as_ref() {
        Some((_, prof)) => Some(prof.catalog_provider()?),
        None => None,
    };

    let config_catalog_provider = match user_cfg.provider.as_deref() {
        Some(raw) => Some(CatalogProvider::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid provider '{raw}' in config.toml (expected: mistral, openai, openrouter, ollama, llamacpp)"
            )
        })?),
        None => None,
    };

    let provider = args
        .provider
        .or_else(|| endpoint_provider.map(CatalogProvider::to_runtime_provider))
        .or_else(|| config_catalog_provider.map(CatalogProvider::to_runtime_provider))
        .unwrap_or(Provider::Mistral);

    let endpoint_api_url = selected_endpoint.as_ref().and_then(|(_, prof)| {
        if prof.uses_ssh_tunnel() {
            None
        } else {
            prof.url
                .as_deref()
                .map(|u| config::normalize_endpoint_chat_url(provider, u))
        }
    });

    let api_url = args
        .api_url
        .clone()
        .or(endpoint_api_url)
        .or_else(|| user_cfg.api_url.clone())
        .or_else(|| {
            // If `config.toml` selected `openrouter` and CLI did not override
            // `--provider`, populate its canonical OpenRouter endpoint.
            if args.provider.is_none() && selected_endpoint.is_none() {
                match config_catalog_provider {
                    Some(cp @ CatalogProvider::OpenRouter) => {
                        Some(cp.default_api_url().to_string())
                    }
                    _ => None,
                }
            } else {
                None
            }
        });

    let endpoint_model = selected_endpoint
        .as_ref()
        .and_then(|(_, prof)| prof.model.clone());
    let model = args
        .model
        .clone()
        .or(endpoint_model)
        .or_else(|| user_cfg.model.clone())
        .unwrap_or_else(|| "mistral-small-latest".to_string());

    let catalog_provider = CatalogProvider::from_config(provider, api_url.as_deref());
    let preset = catalog::find_preset_for_provider(catalog_provider, &model);

    let light_model = args
        .light_model
        .clone()
        .or_else(|| {
            selected_endpoint
                .as_ref()
                .and_then(|(_, prof)| prof.light_model.clone())
        })
        .or_else(|| user_cfg.light_model.clone());

    let num_ctx = args
        .num_ctx
        .or_else(|| selected_endpoint.as_ref().and_then(|(_, prof)| prof.num_ctx))
        .or(user_cfg.num_ctx)
        .or_else(|| preset.and_then(|p| p.num_ctx))
        .or_else(|| {
            (provider == Provider::Ollama).then_some(llm::providers::DEFAULT_OLLAMA_NUM_CTX)
        });

    let pinned_compact_threshold = args
        .compact_threshold
        .or_else(|| {
            selected_endpoint
                .as_ref()
                .and_then(|(_, prof)| prof.compact_threshold)
        })
        .or(user_cfg.compact_threshold);
    let default_compact_threshold = preset
        .map(|p| p.compact_threshold)
        .or_else(|| {
            selected_endpoint
                .as_ref()
                .and_then(|(_, prof)| prof.num_ctx)
                .map(local::compact_threshold_for_n_ctx)
        })
        .or_else(|| {
            (provider == Provider::Ollama).then(|| {
                local::compact_threshold_for_n_ctx(
                    num_ctx.unwrap_or(llm::providers::DEFAULT_OLLAMA_NUM_CTX),
                )
            })
        });

    let receipt = match args.receipt {
        Some(fmt) => fmt,
        None => match user_cfg.receipt.as_deref() {
            Some(raw) => parse_receipt_format(raw)?,
            None => ReceiptFormat::Text,
        },
    };

    let (endpoint_name, endpoint_profile) = match selected_endpoint {
        Some((n, p)) => (Some(n), Some(p)),
        None => (None, None),
    };

    Ok(EffectiveSettings {
        endpoint_name,
        endpoint_profile,
        provider,
        model,
        light_model,
        api_url,
        max_tokens: args.max_tokens.or(user_cfg.max_tokens).unwrap_or(llm::DEFAULT_MAX_TOKENS),
        temperature: args.temperature.or(user_cfg.temperature).unwrap_or(0.2),
        timeout: args.timeout.or(user_cfg.timeout).unwrap_or(30),
        max_iterations: args
            .max_iterations
            .or(user_cfg.max_iterations)
            .unwrap_or(agent::DEFAULT_MAX_ITERATIONS),
        stream: if args.no_stream {
            false
        } else {
            user_cfg.stream.unwrap_or(true)
        },
        strict_tools: args.strict_tools || user_cfg.strict_tools.unwrap_or(false),
        prompt_cache_key: args
            .prompt_cache_key
            .clone()
            .or_else(|| user_cfg.prompt_cache_key.clone()),
        num_ctx,
        auto_save: if args.no_save {
            false
        } else {
            user_cfg.auto_save.unwrap_or(true)
        },
        compact: if args.no_compact {
            false
        } else {
            user_cfg.compact.unwrap_or(true)
        },
        pinned_compact_threshold,
        default_compact_threshold,
        verify: if args.no_verify {
            false
        } else {
            user_cfg.verify.unwrap_or(true)
        },
        verify_cmd: args
            .verify_cmd
            .clone()
            .or_else(|| user_cfg.verify_cmd.clone()),
        receipt,
        no_tui: args.no_tui || user_cfg.no_tui.unwrap_or(false),
    })
}

/// Strict gate controlling whether interactive mode enters the full-screen
/// `ratatui` TUI or stays on `PlainFrontend` (`rustyline` REPL / pipe).
fn should_use_tui(
    stdin_is_tty: bool,
    stdout_is_tty: bool,
    no_tui: bool,
    is_single_command: bool,
    receipt_format: ReceiptFormat,
) -> bool {
    stdin_is_tty
        && stdout_is_tty
        && !no_tui
        && !is_single_command
        && receipt_format != ReceiptFormat::Json
}

/// Keeps log lines off the terminal while the TUI is drawing on it, where they
/// would overwrite the interface. With stderr sent to a file they are kept.
struct ScreenAwareLogger {
    inner: env_logger::Logger,
    shares_screen: bool,
}

impl log::Log for ScreenAwareLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        !(self.shares_screen && tui::on_screen()) && self.inner.enabled(metadata)
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            self.inner.log(record);
        }
    }

    fn flush(&self) {
        self.inner.flush();
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    // Initialize logging
    let level = if args.verbose { log::LevelFilter::Debug } else { log::LevelFilter::Info };
    log::set_boxed_logger(Box::new(ScreenAwareLogger {
        inner: env_logger::Builder::new().filter_level(level).build(),
        shares_screen: std::io::stderr().is_terminal(),
    }))?;
    log::set_max_level(level);

    // Load optional persistent defaults from $CRICKET_HOME/config.toml (rejecting symlinks).
    let user_cfg = config::load_user_config().context("Failed to load config.toml")?;
    // Pre-register any stored tokens from $CRICKET_HOME/auth.json for redaction.
    auth::register_stored_secrets();
    let effective = resolve_effective_settings(&args, &user_cfg)?;
    let original_path = args.path.clone().unwrap_or_else(|| PathBuf::from("."));

    // Handle setup/diagnostic subcommands early without creating worktrees,
    // initializing an LLM client, or printing the banner.
    if let Some(sub) = &args.subcommand {
        return handle_cli_subcommand(sub, &args, &effective, &original_path).await;
    }

    info!("Starting Cricket CLI Agent");
    debug!("Provider: {}, model: {}", effective.provider, effective.model);

    // If a named `[endpoints.<name>]` profile was selected via `-e/--endpoint`,
    // open any configured SSH tunnel and resolve its isolated bearer token
    // (never falling back to cloud LLM_API_KEY / key files).
    let mut effective_api_url = effective.api_url.clone();
    let mut effective_model = effective.model.clone();
    let mut effective_num_ctx = effective.num_ctx;
    let mut effective_default_compact = effective.default_compact_threshold;
    let mut startup_ssh_tunnel: Option<endpoints::SshTunnel> = None;

    let api_key = if let Some(ref ep_name) = effective.endpoint_name {
        let (tok, _) = config::resolve_endpoint_api_key_with_source(
            ep_name,
            args.api_key.clone(),
            &session::cricket_home(),
        );
        if let Some(ref prof) = effective.endpoint_profile {
            if prof.uses_ssh_tunnel() && args.api_url.is_none() {
                let ssh = prof.ssh.as_deref().unwrap_or("");
                let port = prof.remote_port.unwrap_or(8080);
                let tunnel = endpoints::SshTunnel::open(ssh, port, !args.no_shell)
                    .await
                    .with_context(|| format!("Failed to open SSH tunnel for endpoint '{ep_name}'"))?;
                let local_base = tunnel.local_base_url();
                effective_api_url = Some(config::normalize_endpoint_chat_url(
                    effective.provider,
                    &local_base,
                ));
                startup_ssh_tunnel = Some(tunnel);
            }
            // Best-effort probe when model or context wasn't explicitly set.
            if args.model.is_none() && (prof.model.is_none() || effective_num_ctx.is_none()) {
                if let Some(ref url) = effective_api_url {
                    let probe = endpoints::probe_remote_url(
                        url,
                        tok.as_deref(),
                        endpoints::DEFAULT_PROBE_TIMEOUT_SECS,
                    )
                    .await;
                    if prof.model.is_none() {
                        if let Some(first) = probe.primary_model_id() {
                            effective_model = first;
                        }
                    }
                    if effective_num_ctx.is_none() {
                        if let Some(ctx) = probe.n_ctx {
                            effective_num_ctx = Some(ctx);
                            if effective.pinned_compact_threshold.is_none() {
                                effective_default_compact =
                                    Some(local::compact_threshold_for_n_ctx(ctx));
                            }
                        }
                    }
                }
            }
        }
        tok
    } else {
        config::resolve_api_key_for_endpoint(
            effective.provider,
            effective_api_url.as_deref(),
            args.api_key.clone(),
            &original_path,
        )
    };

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
        .unwrap_or_else(|| original_path.clone());

    let config = Config {
        codebase_path,
        provider: effective.provider,
        model: effective_model,
        light_model: effective.light_model.clone(),
        api_key,
        api_url: effective_api_url,
        max_tokens: effective.max_tokens,
        temperature: effective.temperature,
        timeout: effective.timeout,
        strict_tools: effective.strict_tools,
        prompt_cache_key: effective.prompt_cache_key.clone(),
        num_ctx: effective_num_ctx,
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
    agent.set_active_endpoint(effective.endpoint_name.clone(), startup_ssh_tunnel);
    agent.set_max_iterations(effective.max_iterations);
    agent.set_auto_approve(args.yes);
    agent.set_stream(effective.stream);
    agent.set_auto_save(effective.auto_save);
    agent.set_compaction(effective.compact);
    if let Some(tokens) = effective.pinned_compact_threshold {
        agent.set_compact_threshold(tokens);
    } else if let Some(tokens) = effective_default_compact {
        agent.apply_default_compact_threshold(tokens);
    } else if matches!(config.provider, Provider::Mistral | Provider::Openai) {
        agent.set_context_size_unknown();
    }
    if args.temperature.is_some_and(|t| t != 1.0) && catalog::has_fixed_temperature(&config.model) {
        warn!("{} sets its own temperature; ignoring --temperature", config.model);
    }
    agent.set_plan_mode(args.plan);
    agent.set_force_first_tool(!args.no_force_first_tool);
    agent.set_confine(args.confine);
    if args.sandbox {
        agent
            .enable_os_sandbox(args.sandbox_allow_network)
            .context("Failed to initialize OS sandbox")?;
        if let Some(common_dir) = active_worktree
            .as_ref()
            .and_then(|wt| wt.git_common_dir.clone())
        {
            agent
                .add_sandbox_writable_path(common_dir)
                .context("Failed to mount git metadata for sandboxed worktree")?;
        }
    }
    agent.set_allow_shell(!args.no_shell);
    let judge_api_key = judge::resolve_judge_api_key(args.judge_api_key.clone(), &original_path);
    let judge_url = args
        .judge_url
        .clone()
        .or_else(|| judge::resolve_judge_api_url_from_auth(&session::cricket_home()))
        .unwrap_or_default();
    agent.set_judge(judge::JudgeConfig {
        mode: args.judge,
        api_url: judge_url,
        api_key: judge_api_key,
        model: args.judge_model.clone(),
        timeout_secs: 5,
    });
    if !args.mcp.is_empty() {
        agent
            .connect_mcp_servers(&args.mcp)
            .await
            .context("Failed to connect MCP servers")?;
    }
    agent.set_reprompt(args.reprompt);
    agent.set_verify(effective.verify);
    agent.set_verify_cmd(effective.verify_cmd.clone());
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

    // List sessions and exit if requested (banner strictly suppressed).
    if args.list_sessions {
        let sessions = session::list_sessions().context("Failed to list sessions")?;
        if sessions.is_empty() {
            println!("No saved sessions.");
        } else {
            println!("Saved sessions (most recent first):");
            for meta in sessions {
                println!(
                    "  {}  ({} msgs)  {}",
                    meta.display_label(),
                    meta.message_count,
                    meta.preview
                );
            }
        }
        return Ok(());
    }

    // List tools and exit if requested (banner strictly suppressed).
    if args.list_tools {
        println!("Available tools:");
        for (name, description) in agent.list_tools() {
            println!("  {}: {}", name, description);
        }
        return Ok(());
    }

    // Best-effort local runtime metadata inspection (Ollama `/api/show` and
    // `llama-server` `/props`) for auto-scaling unpinned `compact_threshold`
    // and surfacing actionable tool/context/--jinja warnings.
    let use_tui = should_use_tui(
        std::io::stdin().is_terminal(),
        std::io::stdout().is_terminal(),
        effective.no_tui,
        args.command.is_some(),
        effective.receipt,
    );
    let mut startup_warnings = Vec::new();
    if matches!(config.provider, Provider::Ollama | Provider::Llamacpp) {
        let local_warnings = agent.sync_local_runtime_metadata().await;
        let show_stderr = args.command.is_none() && !use_tui && std::io::stderr().is_terminal();
        for w in local_warnings {
            warn!("{w}");
            if show_stderr {
                eprintln!("Warning: {w}");
            } else if use_tui {
                startup_warnings.push(w);
            }
        }
    }

    // Resume a session if requested (explicit id wins over --continue).
    let resume_id = args.resume.clone().or_else(|| {
        if args.continue_last {
            session::latest_session_id()
        } else {
            None
        }
    });
    if let Some(id) = resume_id {
        let loaded = session::Session::load(&id)
            .with_context(|| format!("Could not resume session {}", id))?;
        let count = loaded.messages.len();
        agent.resume(loaded)?;
        info!("Resumed session {} ({} messages)", id, count);
    }

    // Handle single command mode (always PlainFrontend; banner strictly suppressed).
    if let Some(command) = args.command {
        info!(
            "Executing command: {}",
            security::redact(&command, config.api_key.as_deref())
        );
        let (tx, rx) = ui::event_channel();
        agent.set_event_sender(Some(tx));
        let frontend = ui::PlainFrontend::spawn_stdio(rx);
        let result = agent.execute_command(&command).await;
        agent.set_event_sender(None);
        let _ = frontend.await;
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
                emit_receipt(&mut agent, effective.receipt);
                drop(agent);
                if let Some(wt) = &active_worktree {
                    eprintln!("{}", wt.finish());
                }
                let _ = std::io::stdout().flush();
                std::process::exit(1);
            }
        }
        emit_receipt(&mut agent, effective.receipt);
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
    if interactive {
        if use_tui {
            let wt_branch = active_worktree.as_ref().map(|wt| wt.branch.clone());
            let res = tui::run_tui(
                agent,
                effective.receipt,
                &original_path,
                args.api_key.as_deref(),
                args.judge_api_key.as_deref(),
                wt_branch,
                startup_warnings,
            )
            .await;
            if let Some(wt) = &active_worktree {
                eprintln!("{}", wt.finish());
            }
            res?;
        } else {
            let res = run_interactive_mode(
                &mut agent,
                effective.receipt,
                &original_path,
                args.api_key.as_deref(),
                args.judge_api_key.as_deref(),
            )
            .await;
            drop(agent);
            if let Some(wt) = &active_worktree {
                eprintln!("{}", wt.finish());
            }
            res?;
        }
    }

    Ok(())
}

async fn handle_cli_subcommand(
    subcommand: &CliCommand,
    args: &Args,
    effective: &EffectiveSettings,
    original_path: &Path,
) -> Result<()> {
    match subcommand {
        CliCommand::Auth { action } => {
            let mapped = match action {
                AuthCliAction::Login {
                    provider,
                    no_browser,
                } => AuthAction::Login {
                    provider: provider.clone(),
                    no_browser: *no_browser,
                },
                AuthCliAction::Status => AuthAction::Status,
                AuthCliAction::Logout { provider } => AuthAction::Logout {
                    provider: provider.clone(),
                },
            };
            let output = commands::handle_auth_action(
                &mapped,
                effective.provider,
                effective.api_url.as_deref(),
                original_path,
                &session::cricket_home(),
                args.api_key.as_deref(),
                args.judge_api_key.as_deref(),
            )
            .await?;
            println!("{output}");
            Ok(())
        }
        CliCommand::Local { tailscale, action } => {
            if *tailscale || matches!(action, Some(LocalCliAction::Tailscale)) {
                let peers = endpoints::discover_tailscale_peers().await?;
                println!("{}", endpoints::format_tailscale_peers(&peers));
                if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
                    let online: Vec<&endpoints::TailscalePeer> =
                        peers.iter().filter(|p| p.online).collect();
                    if !online.is_empty() {
                        println!("\nProbe an online Tailscale peer:");
                        for (idx, p) in online.iter().enumerate() {
                            println!("  {}) {}", idx + 1, p.probe_host());
                        }
                        let raw = auth::prompt_tty_line(&format!(
                            "Select a peer to probe & save [1-{}, Enter to skip]: ",
                            online.len()
                        ))?;
                        if let Ok(n) = raw.trim().parse::<usize>() {
                            if n >= 1 && n <= online.len() {
                                let host = online[n - 1].probe_host().to_string();
                                handle_cli_local_add(
                                    Some(&host),
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    false,
                                    args.api_key.as_deref(),
                                )
                                .await?;
                            }
                        }
                    }
                }
                return Ok(());
            }

            if let Some(LocalCliAction::Add {
                host,
                name,
                provider,
                model,
                ssh,
                remote_port,
                no_probe,
            }) = action
            {
                return handle_cli_local_add(
                    host.as_deref(),
                    name.as_deref(),
                    provider.as_deref(),
                    model.as_deref(),
                    ssh.as_deref(),
                    *remote_port,
                    *no_probe,
                    args.api_key.as_deref(),
                )
                .await;
            }

            if let Some(LocalCliAction::Remove { name }) = action {
                let removed =
                    endpoints::remove_endpoint_profile_in(&session::cricket_home(), name)?;
                if removed {
                    println!("Removed endpoint '{name}' from ~/.cricket/config.toml.");
                } else {
                    println!("Endpoint '{name}' not found in ~/.cricket/config.toml.");
                }
                return Ok(());
            }

            let local_target = match action {
                None => LocalTarget::Wizard,
                Some(LocalCliAction::Status) => LocalTarget::Status,
                Some(LocalCliAction::Ollama) => LocalTarget::Ollama,
                Some(LocalCliAction::Llamacpp) => LocalTarget::Llamacpp,
                Some(
                    LocalCliAction::Tailscale
                    | LocalCliAction::Add { .. }
                    | LocalCliAction::Remove { .. },
                ) => unreachable!(),
            };
            let ollama_base = if effective.provider == Provider::Ollama {
                effective
                    .api_url
                    .as_deref()
                    .unwrap_or(local::DEFAULT_OLLAMA_BASE_URL)
            } else {
                local::DEFAULT_OLLAMA_BASE_URL
            };
            let llamacpp_base = if CatalogProvider::from_config(
                effective.provider,
                effective.api_url.as_deref(),
            ) == CatalogProvider::Llamacpp
            {
                effective
                    .api_url
                    .as_deref()
                    .unwrap_or(local::DEFAULT_LLAMACPP_BASE_URL)
            } else {
                local::DEFAULT_LLAMACPP_BASE_URL
            };
            let requested_num_ctx = effective
                .num_ctx
                .unwrap_or(llm::providers::DEFAULT_OLLAMA_NUM_CTX);
            let outcome = commands::probe_local_target(
                &local_target,
                ollama_base,
                llamacpp_base,
                requested_num_ctx,
            )
            .await;
            println!("{}", outcome.report);

            if local_target != LocalTarget::Status
                && std::io::stdin().is_terminal()
                && std::io::stdout().is_terminal()
            {
                let mut choices = local::build_local_choices(
                    outcome.ollama.as_ref(),
                    outcome.llamacpp.as_ref(),
                    requested_num_ctx,
                );
                choices.extend(endpoints::build_endpoint_choices(
                    &outcome.endpoints,
                    requested_num_ctx,
                ));
                if let Some(selection) = local::prompt_local_selection(&choices)? {
                    for w in &selection.warnings {
                        println!("Warning: {w}");
                    }
                    if selection.persist_to_config {
                        let path = local::persist_local_selection(&selection)?;
                        println!(
                            "Saved local default ({} / {}) to {} (0o600).",
                            selection.target.catalog_provider.as_str(),
                            selection.target.model,
                            path.display()
                        );
                    }
                    if let Some(ref ep) = selection.target.endpoint_name {
                        println!(
                            "Start Cricket with: cricket -e {ep} --model {}",
                            selection.target.model
                        );
                    } else if let Some(ref url) = selection.target.api_url {
                        println!(
                            "Start Cricket with: cricket --provider {} --api-url {} --model {}",
                            selection.target.provider,
                            config::redact_url_for_debug(url),
                            selection.target.model
                        );
                    } else {
                        println!(
                            "Start Cricket with: cricket --provider {} --model {}",
                            selection.target.provider, selection.target.model
                        );
                    }
                }
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_cli_local_add(
    host: Option<&str>,
    name: Option<&str>,
    provider_override: Option<&str>,
    model_override: Option<&str>,
    ssh: Option<&str>,
    remote_port: Option<u16>,
    no_probe: bool,
    explicit_token: Option<&str>,
) -> Result<()> {
    let is_tty = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();

    // Case A: SSH-tunnel endpoint (`--ssh user@gpu-box --remote-port 8080`).
    if let Some(ssh_dest) = ssh {
        let valid_ssh = endpoints::validate_ssh_target(ssh_dest)?;
        let port = remote_port.unwrap_or(8080);
        let ep_name = match name {
            Some(n) => config::validate_endpoint_name(n)?,
            None => endpoints::suggest_endpoint_name(&valid_ssh),
        };
        let provider_str = provider_override.unwrap_or("llamacpp").to_string();
        let _ = CatalogProvider::parse(&provider_str).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --provider '{provider_str}' (expected: llamacpp, ollama, openai)"
            )
        })?;
        let profile = config::EndpointProfile {
            url: None,
            provider: provider_str.clone(),
            model: model_override.map(str::to_string),
            light_model: None,
            num_ctx: None,
            compact_threshold: None,
            ssh: Some(valid_ssh.clone()),
            remote_port: Some(port),
        };
        let path = endpoints::save_endpoint_profile_in(
            &session::cricket_home(),
            &ep_name,
            profile,
            explicit_token,
        )?;
        println!(
            "Saved SSH GPU endpoint '{ep_name}' (ssh://{valid_ssh}:{port}, {provider_str}) to {} (0o600).",
            path.display()
        );
        println!("Connect with: cricket -e {ep_name}  or  /local use {ep_name}");
        return Ok(());
    }

    // Case B: Direct host / URL (Tailscale, LAN, reverse proxy, cloud pod).
    let raw_host = host.ok_or_else(|| {
        anyhow::anyhow!(
            "Missing <host-or-url> (or pass --ssh <user@host> --remote-port <port>). \
             Example: cricket local add https://winpc-ts.tailnet.ts.net"
        )
    })?;
    let ep_name = match name {
        Some(n) => config::validate_endpoint_name(n)?,
        None => endpoints::suggest_endpoint_name(raw_host),
    };

    if no_probe {
        let provider_str = provider_override.unwrap_or("openai").to_string();
        let _ = CatalogProvider::parse(&provider_str).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --provider '{provider_str}' (expected: llamacpp, ollama, openai)"
            )
        })?;
        let candidates = endpoints::expand_candidate_urls(raw_host)?;
        let base_url = candidates
            .into_iter()
            .next()
            .unwrap_or_else(|| raw_host.to_string());
        let profile = config::EndpointProfile {
            url: Some(base_url.clone()),
            provider: provider_str.clone(),
            model: model_override.map(str::to_string),
            light_model: None,
            num_ctx: None,
            compact_threshold: None,
            ssh: None,
            remote_port: None,
        };
        let path = endpoints::save_endpoint_profile_in(
            &session::cricket_home(),
            &ep_name,
            profile,
            explicit_token,
        )?;
        println!(
            "Saved endpoint '{ep_name}' ({}, {provider_str}) to {} (0o600).",
            config::redact_url_for_debug(&base_url),
            path.display()
        );
        println!("Connect with: cricket -e {ep_name}");
        return Ok(());
    }

    let (probe, token) =
        endpoints::probe_with_optional_auth_prompt(raw_host, explicit_token, is_tty).await?;

    let backend = match probe.backend.as_ref() {
        Some(b) => b.clone(),
        None => {
            if let Some(prov) = provider_override {
                let cp = CatalogProvider::parse(prov).ok_or_else(|| {
                    anyhow::anyhow!("Invalid --provider '{prov}' (expected: llamacpp, ollama, openai)")
                })?;
                match cp {
                    CatalogProvider::Llamacpp => endpoints::DetectedBackend::Llamacpp,
                    CatalogProvider::Ollama => endpoints::DetectedBackend::Ollama,
                    _ => endpoints::DetectedBackend::OpenAiCompatible { server_hint: None },
                }
            } else {
                anyhow::bail!(
                    "Could not fingerprint an LLM server at '{}': {}\n\
                     Pass --no-probe --provider <llamacpp|ollama|openai> to save it anyway.",
                    config::redact_url_for_debug(&probe.base_url),
                    probe.error.unwrap_or_else(|| "unreachable".to_string())
                );
            }
        }
    };

    let provider_str = provider_override
        .map(str::to_string)
        .unwrap_or_else(|| backend.config_provider_str().to_string());
    let chosen_model = model_override
        .map(str::to_string)
        .or_else(|| probe.primary_model_id());

    let profile = config::EndpointProfile {
        url: Some(probe.base_url.clone()),
        provider: provider_str,
        model: chosen_model.clone(),
        light_model: None,
        num_ctx: probe.n_ctx,
        compact_threshold: None,
        ssh: None,
        remote_port: None,
    };
    let path = endpoints::save_endpoint_profile_in(
        &session::cricket_home(),
        &ep_name,
        profile,
        token.as_deref(),
    )?;

    println!(
        "Detected {} at {}",
        backend.display_label(),
        config::redact_url_for_debug(&probe.base_url)
    );
    if let Some(ctx) = probe.n_ctx {
        println!(
            "  Context window: {} tokens (recommended compact threshold: {})",
            ctx,
            local::compact_threshold_for_n_ctx(ctx)
        );
    }
    if !probe.models.is_empty() {
        let preview: Vec<&str> = probe.models.iter().take(5).map(|m| m.id.as_str()).collect();
        println!("  Models ({}): {}", probe.models.len(), preview.join(", "));
    }
    for w in &probe.warnings {
        println!("  ! {w}");
    }
    if token.is_some() {
        println!(
            "  Bearer token saved to ~/.cricket/auth.json [{}].",
            config::endpoint_auth_key(&ep_name)
        );
    }
    println!(
        "Saved endpoint '{ep_name}' to {} (0o600).",
        path.display()
    );
    println!("Connect with: cricket -e {ep_name}  or  /local use {ep_name}");
    Ok(())
}

async fn run_interactive_mode(
    agent: &mut Agent,
    receipt_format: ReceiptFormat,
    original_root: &Path,
    explicit_api_key: Option<&str>,
    explicit_judge_key: Option<&str>,
) -> Result<()> {
    let stdout_is_tty = std::io::stdout().is_terminal();
    if banner::should_show_banner(stdout_is_tty, false, false, false, receipt_format) {
        let width = banner::terminal_width();
        let use_color = std::env::var_os("NO_COLOR").is_none();
        println!(
            "{}",
            banner::render_startup_banner(width, use_color, true)
        );
        let cp = CatalogProvider::from_config(
            agent.config().provider,
            agent.config().api_url.as_deref(),
        );
        println!(
            "Cricket v{}  |  {} ({})  |  /help for commands, ! <cmd> for shell, Ctrl-D to exit\n",
            env!("CARGO_PKG_VERSION"),
            agent.config().model,
            cp.display_name()
        );
    }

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

                match commands::parse_repl_input(&line) {
                    ReplInput::Empty => continue,
                    ReplInput::UnknownCommand { name, suggestions } => {
                        println!("{}", commands::format_unknown_command(&name, &suggestions));
                        continue;
                    }
                    ReplInput::InvalidUsage { message, .. } => {
                        println!("{message}");
                        continue;
                    }
                    ReplInput::Shell(shell_cmd) => {
                        match run_user_shell_cancellable(agent, &shell_cmd).await {
                            Ok((code, output)) => {
                                if !output.is_empty() {
                                    print!("{output}");
                                    if !output.ends_with('\n') {
                                        println!();
                                    }
                                }
                                if code != 0 {
                                    println!("[exit status {code}]");
                                }
                            }
                            Err(e) => error!("Shell error: {:#}", e),
                        }
                        continue;
                    }
                    ReplInput::Command(cmd) => {
                        if handle_slash_command(
                            cmd,
                            agent,
                            original_root,
                            explicit_api_key,
                            explicit_judge_key,
                            stdout_is_tty,
                        )
                        .await?
                        {
                            break;
                        }
                        continue;
                    }
                    ReplInput::Prompt(prompt_text) => {
                        let was_plan = agent.plan_mode();
                        let response = run_command_cancellable(agent, &prompt_text).await;
                        let turn_succeeded = match response {
                            Ok(output) => {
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

/// Handle a parsed `/` command inside the REPL. Returns `Ok(true)` to exit.
async fn handle_slash_command(
    cmd: SlashCommand,
    agent: &mut Agent,
    original_root: &Path,
    explicit_api_key: Option<&str>,
    explicit_judge_key: Option<&str>,
    stdout_is_tty: bool,
) -> Result<bool> {
    match cmd {
        SlashCommand::Quit => {
            info!("Goodbye!");
            return Ok(true);
        }
        SlashCommand::Help => {
            print!("{}", commands::format_help());
        }
        SlashCommand::About => {
            let width = banner::terminal_width();
            let use_color = stdout_is_tty && std::env::var_os("NO_COLOR").is_none();
            println!("{}", banner::render_ansi_banner(width, use_color));
            println!();
            println!(
                "Cricket v{} — CLI coding agent tuned for small & open-weights LLMs",
                env!("CARGO_PKG_VERSION")
            );
            println!(
                "Active: {} ({})  |  Workspace: {}",
                agent.config().model,
                agent.config().provider,
                agent.config().codebase_path.display()
            );
            println!("Wordmark typeface: Orbitron ExtraBold (SIL Open Font License 1.1)");
        }
        SlashCommand::Clear => {
            print!("\x1b[2J\x1b[H");
            let _ = std::io::stdout().flush();
        }
        SlashCommand::Tools => {
            println!("Available tools:");
            for (name, description) in agent.list_tools() {
                println!("  {}: {}", name, description);
            }
        }
        SlashCommand::Sessions(action) => match action {
            commands::SessionsAction::List => match session::list_sessions() {
                Ok(sessions) if sessions.is_empty() => println!("No saved sessions."),
                Ok(sessions) => {
                    for meta in sessions {
                        println!(
                            "  {}  ({} msgs)  {}",
                            meta.display_label(),
                            meta.message_count,
                            meta.preview
                        );
                    }
                }
                Err(e) => error!("Could not list sessions: {}", e),
            },
            commands::SessionsAction::Search(query) => match session::list_sessions() {
                Ok(sessions) => {
                    let matched: Vec<_> = sessions
                        .into_iter()
                        .filter(|m| m.matches_query(&query))
                        .collect();
                    if matched.is_empty() {
                        println!("No sessions matching '{}'.", query);
                    } else {
                        for meta in matched {
                            println!(
                                "  {}  ({} msgs)  {}",
                                meta.display_label(),
                                meta.message_count,
                                meta.preview
                            );
                        }
                    }
                }
                Err(e) => error!("Could not list sessions: {}", e),
            },
            commands::SessionsAction::Rename { target, title } => {
                let res = if target.eq_ignore_ascii_case("current") || target == agent.session_id()
                {
                    agent.rename_current_session(title.as_deref())
                } else {
                    session::rename_session(&target, title.as_deref())
                };
                match res {
                    Ok(Some(t)) => println!("Renamed session '{}' to '{}'.", target, t),
                    Ok(None) => println!("Cleared title for session '{}'.", target),
                    Err(e) => error!("Could not rename session '{}': {}", target, e),
                }
            }
            commands::SessionsAction::Delete(id) => {
                if id == agent.session_id() {
                    println!("Cannot delete the active session (run /new or resume another first).");
                } else {
                    match session::delete_session(&id) {
                        Ok(()) => println!("Deleted session {}.", id),
                        Err(e) => error!("Could not delete session {}: {}", id, e),
                    }
                }
            }
        },
        SlashCommand::Resume(target) => {
            let id = if target.eq_ignore_ascii_case("latest") {
                match session::latest_session_id() {
                    Some(id) => id,
                    None => {
                        println!("No saved sessions to resume.");
                        return Ok(false);
                    }
                }
            } else {
                target
            };
            match session::Session::load(&id) {
                Ok(loaded) => {
                    let count = loaded.messages.len();
                    match agent.resume(loaded) {
                        Ok(()) => println!("Resumed session {} ({} messages).", id, count),
                        Err(e) => error!("Could not resume session {}: {}", id, e),
                    }
                }
                Err(e) => error!("Could not load session {}: {}", id, e),
            }
        }
        SlashCommand::Save => match agent.save_session() {
            Ok(path) => println!("Saved session to {}", path.display()),
            Err(e) => error!("Could not save session: {}", e),
        },
        SlashCommand::New => {
            agent.new_session()?;
            println!("Started new session {}", agent.session_id());
        }
        SlashCommand::Compact => match agent.compact_now().await {
            Ok(msg) => println!("{}", msg),
            Err(e) => error!("Could not compact conversation: {}", e),
        },
        SlashCommand::Diff => match agent.workspace_diff() {
            Ok(lines) if lines.is_empty() => {
                println!("Working tree is clean — no changes to diff.");
            }
            Ok(lines) => {
                for line in lines {
                    println!("{line}");
                }
            }
            Err(e) => error!("Could not compute diff: {}", e),
        },
        SlashCommand::Copy(target) => {
            let messages = agent.conversation_messages();
            match tui::clipboard::resolve_messages_copy(&messages, target) {
                Ok((text, label)) => match tui::clipboard::copy_via_osc52(&text) {
                    Ok(()) => println!("Copied {label} to clipboard (OSC 52)."),
                    Err(e) => println!("Clipboard copy failed: {e}"),
                },
                Err(e) => println!("{e}"),
            }
        }
        SlashCommand::Undo { preview_only } => {
            if preview_only {
                match agent.preview_undo_last_turn() {
                    Ok(Some(preview)) => {
                        if !preview.restored.is_empty() {
                            println!(
                                "Will restore ({}): {}",
                                preview.restored.len(),
                                preview.restored.join(", ")
                            );
                        }
                        if !preview.removed.is_empty() {
                            println!(
                                "Will remove ({}): {}",
                                preview.removed.len(),
                                preview.removed.join(", ")
                            );
                        }
                        for line in preview.diff_lines {
                            println!("{line}");
                        }
                    }
                    Ok(None) => println!("Nothing to undo."),
                    Err(e) => error!("Could not preview undo: {}", e),
                }
            } else {
                match agent.undo_last_turn() {
                    Ok(msg) => println!("{}", msg),
                    Err(e) => error!("Could not undo: {}", e),
                }
            }
        }
        SlashCommand::Cache => {
            println!("{}", agent.cache_report());
        }
        SlashCommand::Status => {
            println!("{}", agent.status_report());
        }
        SlashCommand::Permissions => {
            println!("{}", agent.permissions_report());
        }
        SlashCommand::Plan(action) => match action {
            PlanAction::On => {
                agent.set_plan_mode(true);
                println!("Plan mode ON - read-only. Describe the task; I'll propose a plan.");
            }
            PlanAction::Off => {
                agent.set_plan_mode(false);
                println!("Plan mode OFF - changes are now allowed.");
            }
            PlanAction::Status => {
                println!(
                    "Plan mode is currently {}.",
                    if agent.plan_mode() { "ON" } else { "OFF" }
                );
            }
        },
        SlashCommand::Model(action) => match action {
            ModelAction::Show => {
                let cp = CatalogProvider::from_config(
                    agent.config().provider,
                    agent.config().api_url.as_deref(),
                );
                println!("Active model:      {}", agent.config().model);
                println!("Provider:          {} ({})", cp.display_name(), agent.config().provider);
                println!("Light model:       {}", agent.router().light_model());
                println!("Compact threshold: {} tokens", agent.compact_threshold());
                if let Some(nc) = agent.config().num_ctx {
                    println!("num_ctx:           {} tokens", nc);
                }
                println!(
                    "Endpoint:          {}",
                    config::redact_url_for_debug(&agent.config().get_api_url())
                );
                let presets = catalog::presets_for_provider(cp);
                if !presets.is_empty() {
                    println!("\nCurated presets for {}:", cp.display_name());
                    for p in presets {
                        let mark = if p.id == agent.config().model { "*" } else { " " };
                        println!(
                            " {mark} {:<30} ctx {:>4}k  ({})",
                            p.id,
                            p.context_window / 1000,
                            p.notes
                        );
                    }
                }
                println!("\nUse /model <id> to hot-swap, /model list for all presets, or /model discover to query the server.");
            }
            ModelAction::List => {
                let cp = CatalogProvider::from_config(
                    agent.config().provider,
                    agent.config().api_url.as_deref(),
                );
                println!("{}", catalog::format_presets_table(cp, &agent.config().model));
            }
            ModelAction::Discover => {
                let endpoint = catalog::models_endpoint_for(
                    agent.config().provider,
                    agent.config().api_url.as_deref(),
                );
                match catalog::discover_models(agent.config()).await {
                    Ok(models) => {
                        println!(
                            "{}",
                            catalog::format_discovered_models(
                                &endpoint,
                                &models,
                                &agent.config().model
                            )
                        );
                    }
                    Err(e) => error!("Model discovery failed: {:#}", e),
                }
            }
            ModelAction::Select(spec) => {
                match catalog::resolve_model_target(
                    &spec,
                    agent.config().provider,
                    agent.config().api_url.as_deref(),
                ) {
                    Ok(target) => match agent
                        .switch_model(target, original_root, explicit_api_key)
                        .await
                    {
                        Ok(msg) => println!("{msg}"),
                        Err(e) => error!("Could not switch model: {:#}", e),
                    },
                    Err(e) => println!("{e}"),
                }
            }
        },
        SlashCommand::Auth(action) => {
            let mutates_creds = matches!(
                action,
                AuthAction::Login { .. } | AuthAction::Logout { .. }
            );
            match commands::handle_auth_action(
                &action,
                agent.config().provider,
                agent.config().api_url.as_deref(),
                original_root,
                &session::cricket_home(),
                explicit_api_key,
                explicit_judge_key,
            )
            .await
            {
                Ok(msg) => {
                    println!("{msg}");
                    if mutates_creds {
                        match agent
                            .refresh_auth(original_root, explicit_api_key, explicit_judge_key)
                            .await
                        {
                            Ok(true) => {
                                println!("Refreshed active session credentials.");
                            }
                            Ok(false) => {}
                            Err(e) => warn!("Could not hot-refresh session credentials: {:#}", e),
                        }
                    }
                }
                Err(e) => error!("Auth error: {:#}", e),
            }
        }
        SlashCommand::Local(target) => match target {
            LocalTarget::Add { host, name } => {
                if let Err(e) = handle_cli_local_add(
                    Some(&host),
                    name.as_deref(),
                    None,
                    None,
                    None,
                    None,
                    false,
                    explicit_api_key,
                )
                .await
                {
                    error!("Could not add endpoint '{}': {:#}", host, e);
                }
            }
            LocalTarget::Use(ep_name) => {
                match agent
                    .switch_to_endpoint(&ep_name, original_root, explicit_api_key)
                    .await
                {
                    Ok(msg) => println!("{msg}"),
                    Err(e) => error!("Could not connect to endpoint '{}': {:#}", ep_name, e),
                }
            }
            LocalTarget::Remove(ep_name) => {
                match endpoints::remove_endpoint_profile_in(&session::cricket_home(), &ep_name) {
                    Ok(true) => println!("Removed endpoint '{ep_name}' from config.toml."),
                    Ok(false) => println!("Endpoint '{ep_name}' not found in config.toml."),
                    Err(e) => error!("Could not remove endpoint '{}': {:#}", ep_name, e),
                }
            }
            other => {
                let ollama_base = if agent.config().provider == Provider::Ollama {
                    agent
                        .config()
                        .api_url
                        .as_deref()
                        .unwrap_or(local::DEFAULT_OLLAMA_BASE_URL)
                } else {
                    local::DEFAULT_OLLAMA_BASE_URL
                };
                let llamacpp_base = if CatalogProvider::from_config(
                    agent.config().provider,
                    agent.config().api_url.as_deref(),
                ) == CatalogProvider::Llamacpp
                {
                    agent
                        .config()
                        .api_url
                        .as_deref()
                        .unwrap_or(local::DEFAULT_LLAMACPP_BASE_URL)
                } else {
                    local::DEFAULT_LLAMACPP_BASE_URL
                };
                let requested_num_ctx = agent
                    .config()
                    .num_ctx
                    .unwrap_or(llm::providers::DEFAULT_OLLAMA_NUM_CTX);
                let outcome = commands::probe_local_target(
                    &other,
                    ollama_base,
                    llamacpp_base,
                    requested_num_ctx,
                )
                .await;
                println!("{}", outcome.report);

                if !matches!(other, LocalTarget::Status | LocalTarget::Tailscale)
                    && std::io::stdin().is_terminal()
                    && stdout_is_tty
                {
                    let mut choices = local::build_local_choices(
                        outcome.ollama.as_ref(),
                        outcome.llamacpp.as_ref(),
                        requested_num_ctx,
                    );
                    choices.extend(endpoints::build_endpoint_choices(
                        &outcome.endpoints,
                        requested_num_ctx,
                    ));
                    match local::prompt_local_selection(&choices) {
                        Ok(Some(selection)) => {
                            let persist = selection.persist_to_config;
                            let selection_for_save = selection.clone();
                            match agent
                                .switch_model(selection.target, original_root, explicit_api_key)
                                .await
                            {
                                Ok(msg) => {
                                    println!("{msg}");
                                    if persist {
                                        match local::persist_local_selection(&selection_for_save) {
                                            Ok(path) => println!(
                                                "Saved local default to {} (0o600).",
                                                path.display()
                                            ),
                                            Err(e) => {
                                                error!("Could not save config.toml: {:#}", e)
                                            }
                                        }
                                    }
                                }
                                Err(e) => error!("Could not switch to local model: {:#}", e),
                            }
                        }
                        Ok(None) => {}
                        Err(e) => error!("Local selection cancelled: {:#}", e),
                    }
                }
            }
        },
        SlashCommand::Setup(action) => match action {
            SetupAction::Show => {
                let loaded = config::load_user_config().ok();
                let path = config::user_config_path();
                println!(
                    "{}",
                    commands::format_setup_summary(
                        agent.config(),
                        agent.compact_threshold(),
                        loaded.as_ref(),
                        &path,
                        original_root,
                        explicit_api_key,
                    )
                );
            }
            SetupAction::Save => {
                save_agent_defaults_to_config(agent);
            }
            SetupAction::Wizard => {
                let loaded = config::load_user_config().ok();
                let path = config::user_config_path();
                println!(
                    "{}",
                    commands::format_setup_summary(
                        agent.config(),
                        agent.compact_threshold(),
                        loaded.as_ref(),
                        &path,
                        original_root,
                        explicit_api_key,
                    )
                );
                if std::io::stdin().is_terminal() && stdout_is_tty {
                    if let Err(e) = run_interactive_setup_wizard(
                        agent,
                        original_root,
                        explicit_api_key,
                        explicit_judge_key,
                    )
                    .await
                    {
                        error!("Setup wizard cancelled: {:#}", e);
                    }
                }
            }
        },
    }
    Ok(false)
}

fn save_agent_defaults_to_config(agent: &Agent) {
    let mut next = config::load_user_config().unwrap_or_default();
    let cp = CatalogProvider::from_config(
        agent.config().provider,
        agent.config().api_url.as_deref(),
    );
    next.provider = Some(cp.as_str().to_string());
    next.model = Some(agent.config().model.clone());
    next.light_model = agent.config().light_model.clone();
    next.api_url = agent.config().api_url.clone();
    next.compact_threshold = Some(agent.compact_threshold());
    next.num_ctx = agent.config().num_ctx;
    next.max_tokens = Some(agent.config().max_tokens);
    next.temperature = Some(agent.config().temperature);
    next.timeout = Some(agent.config().timeout);
    match config::save_user_config(&next) {
        Ok(path) => println!("Saved defaults to {} (0o600).", path.display()),
        Err(e) => error!("Could not save config.toml: {:#}", e),
    }
}

/// Guided interactive `/setup` flow for provider selection, authentication
/// (OpenRouter OAuth PKCE or masked key paste), model selection, and optional
/// `config.toml` persistence.
pub(crate) async fn run_interactive_setup_wizard(
    agent: &mut Agent,
    original_root: &Path,
    explicit_api_key: Option<&str>,
    explicit_judge_key: Option<&str>,
) -> Result<()> {
    if !prompt_yes_no("\nRun guided provider/auth & config.toml setup now?") {
        return Ok(());
    }

    println!("\nChoose a provider to configure:");
    println!("  1) OpenRouter (OAuth 2.0 PKCE or API key)");
    println!("  2) Mistral");
    println!("  3) OpenAI");
    println!("  4) Ollama (local)");
    println!("  5) llama.cpp / llama-server (local)");
    println!("  6) TypeSafe Jev (receipt claim checker)");
    println!("  7) Keep current provider");
    let choice = auth::prompt_tty_line("Provider [1-7, Enter to keep current]: ")?;

    let cricket_home = session::cricket_home();
    let selected_provider: Option<&str> = match choice.to_ascii_lowercase().as_str() {
        "" | "7" => None,
        "1" | "openrouter" | "or" => Some("openrouter"),
        "2" | "mistral" => Some("mistral"),
        "3" | "openai" => Some("openai"),
        "4" | "ollama" => Some("ollama"),
        "5" | "llamacpp" | "llama.cpp" => Some("llamacpp"),
        "6" | "jev" | "typesafe" => Some("jev"),
        other => anyhow::bail!("Unknown selection '{other}'"),
    };

    if let Some("jev") = selected_provider {
        let res = auth::run_interactive_login(&cricket_home, Some("jev"), false).await?;
        println!("{}", res.summary);
        if agent
            .refresh_auth(original_root, explicit_api_key, explicit_judge_key)
            .await?
        {
            println!("Refreshed active session Jev credentials.");
        }
        return Ok(());
    }

    let target_cp = match selected_provider {
        Some(p) => CatalogProvider::parse(p).unwrap_or_else(|| {
            CatalogProvider::from_config(agent.config().provider, agent.config().api_url.as_deref())
        }),
        None => CatalogProvider::from_config(agent.config().provider, agent.config().api_url.as_deref()),
    };

    if !matches!(target_cp, CatalogProvider::Ollama | CatalogProvider::Llamacpp) {
        let (existing_key, source) = config::resolve_provider_api_key_with_source(
            target_cp.as_str(),
            None,
            original_root,
            &cricket_home,
        );
        let should_login = if existing_key.is_some() {
            println!("Existing {} credentials found via {source}.", target_cp.display_name());
            prompt_yes_no("Update/re-authenticate credentials?")
        } else {
            println!("No {} credentials configured yet.", target_cp.display_name());
            prompt_yes_no("Authenticate now?")
        };
        if should_login {
            let login_target = if target_cp == CatalogProvider::OpenRouter {
                let mode = auth::prompt_tty_line(
                    "OpenRouter login method: [1] OAuth 2.0 PKCE (recommended), [2] Manual API key [1]: ",
                )?;
                if mode == "2" {
                    "openrouter-key"
                } else {
                    "openrouter"
                }
            } else {
                target_cp.as_str()
            };
            let res = auth::run_interactive_login(&cricket_home, Some(login_target), false).await?;
            println!("{}", res.summary);
        }
    }

    let presets = catalog::presets_for_provider(target_cp);
    let default_model = if target_cp
        == CatalogProvider::from_config(agent.config().provider, agent.config().api_url.as_deref())
    {
        agent.config().model.clone()
    } else if let Some(first) = presets.first() {
        first.id.to_string()
    } else {
        agent.config().model.clone()
    };

    if !presets.is_empty() {
        println!("\nCurated presets for {}:", target_cp.display_name());
        for p in &presets {
            println!("  - {:<30} ({})", p.id, p.notes);
        }
    }
    let entered_model =
        auth::prompt_tty_line(&format!("Model [Enter for {default_model}]: "))?;
    let chosen_model = if entered_model.is_empty() {
        default_model
    } else {
        entered_model
    };

    let spec = format!("{}:{}", target_cp.as_str(), chosen_model);
    let target = catalog::resolve_model_target(
        &spec,
        agent.config().provider,
        agent.config().api_url.as_deref(),
    )?;
    let msg = agent
        .switch_model(target, original_root, explicit_api_key)
        .await?;
    println!("{msg}");
    let _ = agent
        .refresh_auth(original_root, explicit_api_key, explicit_judge_key)
        .await?;

    if prompt_yes_no("\nSave these defaults to ~/.cricket/config.toml (0o600)?") {
        save_agent_defaults_to_config(agent);
    }

    Ok(())
}

/// Run an interactive command with a scoped Ctrl-C watcher that cancels the
/// agent's turn token instead of killing the REPL process.
async fn run_command_cancellable(agent: &mut Agent, input: &str) -> Result<String> {
    let token = agent.cancel_token();
    token.reset();
    let (tx, rx) = ui::event_channel();
    agent.set_event_sender(Some(tx));
    let frontend = ui::PlainFrontend::spawn_stdio(rx);
    let watcher = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            token.cancel();
        }
    });
    let result = agent.execute_command(input).await;
    watcher.abort();
    agent.set_event_sender(None);
    let _ = frontend.await;
    result
}

/// Run a direct `! <cmd>` user shell command with Ctrl-C cancellation support.
async fn run_user_shell_cancellable(agent: &Agent, command: &str) -> Result<(i32, String)> {
    tokio::select! {
        res = agent.run_user_shell(command) => res,
        ctrl = tokio::signal::ctrl_c() => {
            if ctrl.is_ok() {
                anyhow::bail!("Shell command interrupted (^C)");
            }
            agent.run_user_shell(command).await
        }
    }
}

/// Print the last command's receipt in the chosen format and log it to obs.
fn emit_receipt(agent: &mut Agent, format: ReceiptFormat) {
    let Some(receipt) = agent.take_receipt() else {
        return;
    };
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
    use std::io;
    print!("{} [y/N] ", question);
    let _ = io::stdout().flush();
    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return false;
    }
    matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offers_plan_execution_only_when_plan_turn_succeeded() {
        assert!(should_offer_plan_execution(true, true, true));
        assert!(!should_offer_plan_execution(true, true, false));
        assert!(!should_offer_plan_execution(true, false, true));
        assert!(!should_offer_plan_execution(false, true, true));
        assert!(!should_offer_plan_execution(false, false, true));
        assert!(!should_offer_plan_execution(false, false, false));
    }

    #[test]
    fn cli_subcommands_coexist_with_default_and_single_command_invocations() {
        // Default interactive invocation
        let bare = Args::try_parse_from(["cricket"]).unwrap();
        assert!(bare.subcommand.is_none());
        assert!(bare.command.is_none());

        // Single command & eval runner flags
        let eval_args = Args::try_parse_from([
            "cricket",
            "-y",
            "--no-save",
            "--confine",
            "--receipt",
            "json",
            "-c",
            "list_files(path='src')",
        ])
        .unwrap();
        assert!(eval_args.subcommand.is_none());
        assert_eq!(eval_args.command.as_deref(), Some("list_files(path='src')"));
        assert_eq!(eval_args.receipt, Some(ReceiptFormat::Json));

        // --list-tools
        let lt = Args::try_parse_from(["cricket", "--list-tools"]).unwrap();
        assert!(lt.subcommand.is_none());
        assert!(lt.list_tools);

        // cricket auth login [<provider>] [--no-browser]
        let login = Args::try_parse_from([
            "cricket",
            "auth",
            "login",
            "openrouter",
            "--no-browser",
        ])
        .unwrap();
        assert_eq!(
            login.subcommand,
            Some(CliCommand::Auth {
                action: AuthCliAction::Login {
                    provider: Some("openrouter".to_string()),
                    no_browser: true,
                }
            })
        );

        let login_default = Args::try_parse_from(["cricket", "auth", "login"]).unwrap();
        assert_eq!(
            login_default.subcommand,
            Some(CliCommand::Auth {
                action: AuthCliAction::Login {
                    provider: None,
                    no_browser: false,
                }
            })
        );

        // cricket auth status & logout
        let status = Args::try_parse_from(["cricket", "auth", "status"]).unwrap();
        assert_eq!(
            status.subcommand,
            Some(CliCommand::Auth {
                action: AuthCliAction::Status
            })
        );
        let logout = Args::try_parse_from(["cricket", "auth", "logout", "mistral"]).unwrap();
        assert_eq!(
            logout.subcommand,
            Some(CliCommand::Auth {
                action: AuthCliAction::Logout {
                    provider: "mistral".to_string()
                }
            })
        );

        // cricket local [status | ollama | llamacpp | tailscale | add | remove]
        let local_default = Args::try_parse_from(["cricket", "local"]).unwrap();
        assert_eq!(
            local_default.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: None,
            })
        );
        let local_status = Args::try_parse_from(["cricket", "local", "status"]).unwrap();
        assert_eq!(
            local_status.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: Some(LocalCliAction::Status),
            })
        );
        let local_ollama = Args::try_parse_from(["cricket", "local", "ollama"]).unwrap();
        assert_eq!(
            local_ollama.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: Some(LocalCliAction::Ollama),
            })
        );
        let local_llama = Args::try_parse_from(["cricket", "local", "llamacpp"]).unwrap();
        assert_eq!(
            local_llama.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: Some(LocalCliAction::Llamacpp),
            })
        );
        let local_llama_alias =
            Args::try_parse_from(["cricket", "local", "llama-server"]).unwrap();
        assert_eq!(
            local_llama_alias.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: Some(LocalCliAction::Llamacpp),
            })
        );
        let local_ts_flag = Args::try_parse_from(["cricket", "local", "--tailscale"]).unwrap();
        assert_eq!(
            local_ts_flag.subcommand,
            Some(CliCommand::Local {
                tailscale: true,
                action: None,
            })
        );
        let local_add = Args::try_parse_from([
            "cricket",
            "local",
            "add",
            "https://winpc-ts.tailnet.ts.net",
            "--name",
            "home-gpu",
        ])
        .unwrap();
        assert_eq!(
            local_add.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: Some(LocalCliAction::Add {
                    host: Some("https://winpc-ts.tailnet.ts.net".to_string()),
                    name: Some("home-gpu".to_string()),
                    provider: None,
                    model: None,
                    ssh: None,
                    remote_port: None,
                    no_probe: false,
                }),
            })
        );
        let local_rm = Args::try_parse_from(["cricket", "local", "rm", "home-gpu"]).unwrap();
        assert_eq!(
            local_rm.subcommand,
            Some(CliCommand::Local {
                tailscale: false,
                action: Some(LocalCliAction::Remove {
                    name: "home-gpu".to_string(),
                }),
            })
        );
        let with_ep = Args::try_parse_from(["cricket", "-e", "home-gpu"]).unwrap();
        assert_eq!(with_ep.endpoint.as_deref(), Some("home-gpu"));

        // Endpoint resolution applies [endpoints.<name>] while CLI flags still override
        let mut ep_cfg = UserConfig::default();
        ep_cfg.endpoints.insert(
            "home-gpu".to_string(),
            config::EndpointProfile {
                url: Some("https://winpc-ts.tailnet.ts.net".to_string()),
                provider: "llamacpp".to_string(),
                model: Some("qwen3-coder-30b".to_string()),
                light_model: None,
                num_ctx: Some(32_768),
                compact_threshold: None,
                ssh: None,
                remote_port: None,
            },
        );
        let eff_ep = resolve_effective_settings(&with_ep, &ep_cfg).unwrap();
        assert_eq!(eff_ep.endpoint_name.as_deref(), Some("home-gpu"));
        assert_eq!(eff_ep.provider, Provider::Llamacpp);
        assert_eq!(eff_ep.model, "qwen3-coder-30b");
        assert_eq!(
            eff_ep.api_url.as_deref(),
            Some("https://winpc-ts.tailnet.ts.net/v1/chat/completions")
        );
        assert_eq!(eff_ep.num_ctx, Some(32_768));

        let with_ep_override =
            Args::try_parse_from(["cricket", "-e", "home-gpu", "--model", "override-m"]).unwrap();
        let eff_override = resolve_effective_settings(&with_ep_override, &ep_cfg).unwrap();
        assert_eq!(eff_override.model, "override-m");

        let unknown_ep = Args::try_parse_from(["cricket", "-e", "missing"]).unwrap();
        assert!(resolve_effective_settings(&unknown_ep, &ep_cfg).is_err());

        // Dedicated Provider::Llamacpp CLI aliases and --num-ctx flag
        for alias in ["llamacpp", "llama.cpp", "llama-cpp", "llama-server"] {
            let parsed =
                Args::try_parse_from(["cricket", "--provider", alias, "--num-ctx", "32768"])
                    .unwrap();
            assert_eq!(parsed.provider, Some(Provider::Llamacpp), "alias {alias}");
            assert_eq!(parsed.num_ctx, Some(32_768));
        }
    }

    #[test]
    fn config_precedence_cli_beats_config_toml_beats_defaults() {
        let user_cfg = UserConfig {
            provider: Some("openrouter".to_string()),
            model: Some("qwen/qwen3-coder".to_string()),
            max_tokens: Some(8192),
            temperature: Some(0.5),
            timeout: Some(60),
            compact_threshold: Some(12_000),
            stream: Some(false),
            receipt: Some("off".to_string()),
            ..Default::default()
        };

        // Without CLI overrides, config.toml beats compiled defaults.
        let args_from_cfg = Args::try_parse_from(["cricket"]).unwrap();
        let eff = resolve_effective_settings(&args_from_cfg, &user_cfg).unwrap();
        assert_eq!(eff.provider, Provider::Openai);
        assert_eq!(
            eff.api_url.as_deref(),
            Some("https://openrouter.ai/api/v1/chat/completions")
        );
        assert_eq!(eff.model, "qwen/qwen3-coder");
        assert_eq!(eff.max_tokens, 8192);
        assert!((eff.temperature - 0.5).abs() < 1e-6);
        assert_eq!(eff.timeout, 60);
        assert_eq!(eff.pinned_compact_threshold, Some(12_000));
        assert!(!eff.stream);
        assert_eq!(eff.receipt, ReceiptFormat::Off);

        // Room to write a whole file when nothing else is configured.
        let plain = resolve_effective_settings(&args_from_cfg, &UserConfig::default()).unwrap();
        assert_eq!(plain.max_tokens, 16_384);

        // Explicit CLI flags beat config.toml.
        let args_override = Args::try_parse_from([
            "cricket",
            "--provider",
            "ollama",
            "--model",
            "qwen2.5-coder:7b",
            "--max-tokens",
            "2048",
            "--compact-threshold",
            "9000",
            "--receipt",
            "json",
        ])
        .unwrap();
        let eff2 = resolve_effective_settings(&args_override, &user_cfg).unwrap();
        assert_eq!(eff2.provider, Provider::Ollama);
        assert_eq!(eff2.api_url, None);
        assert_eq!(eff2.model, "qwen2.5-coder:7b");
        assert_eq!(eff2.max_tokens, 2048);
        assert_eq!(eff2.pinned_compact_threshold, Some(9000));
        assert_eq!(eff2.receipt, ReceiptFormat::Json);
    }

    #[test]
    fn num_ctx_precedence_and_llamacpp_provider_resolution() {
        // 1. Ollama defaults to 16384 when neither CLI, env, config.toml, nor preset specifies it.
        let args_custom_ollama = Args::try_parse_from([
            "cricket",
            "--provider",
            "ollama",
            "--model",
            "custom-local:latest",
        ])
        .unwrap();
        let eff_default =
            resolve_effective_settings(&args_custom_ollama, &UserConfig::default()).unwrap();
        assert_eq!(eff_default.provider, Provider::Ollama);
        assert_eq!(eff_default.num_ctx, Some(16_384));
        assert_eq!(eff_default.default_compact_threshold, Some(4_096));

        // 2. Catalog preset num_ctx (32768 for devstral:24b) overrides generic 16384 default.
        let args_preset = Args::try_parse_from([
            "cricket",
            "--provider",
            "ollama",
            "--model",
            "devstral:24b",
        ])
        .unwrap();
        let eff_preset = resolve_effective_settings(&args_preset, &UserConfig::default()).unwrap();
        assert_eq!(eff_preset.num_ctx, Some(32_768));

        // 3. config.toml num_ctx beats catalog preset.
        let cfg_with_ctx = UserConfig {
            provider: Some("ollama".to_string()),
            model: Some("devstral:24b".to_string()),
            num_ctx: Some(24_576),
            ..Default::default()
        };
        let args_bare = Args::try_parse_from(["cricket"]).unwrap();
        let eff_cfg = resolve_effective_settings(&args_bare, &cfg_with_ctx).unwrap();
        assert_eq!(eff_cfg.num_ctx, Some(24_576));

        // 4. CLI --num-ctx beats config.toml.
        let args_cli = Args::try_parse_from(["cricket", "--num-ctx", "65536"]).unwrap();
        let eff_cli = resolve_effective_settings(&args_cli, &cfg_with_ctx).unwrap();
        assert_eq!(eff_cli.num_ctx, Some(65_536));

        // 5. config.toml provider = "llama-server" resolves directly to Provider::Llamacpp.
        let llama_cfg = UserConfig {
            provider: Some("llama-server".to_string()),
            model: Some("qwen3-8b".to_string()),
            ..Default::default()
        };
        let eff_llama = resolve_effective_settings(&args_bare, &llama_cfg).unwrap();
        assert_eq!(eff_llama.provider, Provider::Llamacpp);
        assert_eq!(eff_llama.api_url, None);
        assert_eq!(eff_llama.num_ctx, Some(16_384));
    }

    #[test]
    fn tui_eligibility_and_no_tui_flag_preserve_plain_contracts() {
        // Interactive TTY defaults to full-screen TUI
        assert!(should_use_tui(true, true, false, false, ReceiptFormat::Text));
        assert!(should_use_tui(true, true, false, false, ReceiptFormat::Off));

        // --no-tui, -c, non-TTY pipes, and --receipt json stay strictly on PlainFrontend
        assert!(!should_use_tui(true, true, true, false, ReceiptFormat::Text));
        assert!(!should_use_tui(true, true, false, true, ReceiptFormat::Text));
        assert!(!should_use_tui(false, true, false, false, ReceiptFormat::Text));
        assert!(!should_use_tui(true, false, false, false, ReceiptFormat::Text));
        assert!(!should_use_tui(true, true, false, false, ReceiptFormat::Json));

        // CLI --no-tui flag and config.toml no_tui = true both resolve to effective.no_tui
        let args_no_tui = Args::try_parse_from(["cricket", "--no-tui"]).unwrap();
        let eff_cli = resolve_effective_settings(&args_no_tui, &UserConfig::default()).unwrap();
        assert!(eff_cli.no_tui);

        let args_default = Args::try_parse_from(["cricket"]).unwrap();
        let cfg_no_tui = UserConfig {
            no_tui: Some(true),
            ..Default::default()
        };
        let eff_cfg = resolve_effective_settings(&args_default, &cfg_no_tui).unwrap();
        assert!(eff_cfg.no_tui);
    }
}
