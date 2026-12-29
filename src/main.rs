use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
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

/// Tracks which CLI options were supplied explicitly on the command line
/// (`ValueSource::CommandLine`) rather than via environment variables so
/// precedence `CLI flag > selected --endpoint > env var > config.toml > default`
/// is enforced accurately.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CliArgSources {
    provider: bool,
    model: bool,
    api_url: bool,
    num_ctx: bool,
    light_model: bool,
    compact_threshold: bool,
}

impl CliArgSources {
    fn from_matches(matches: &clap::ArgMatches) -> Self {
        let is_cli = |id: &str| {
            matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine)
        };
        Self {
            provider: is_cli("provider"),
            model: is_cli("model"),
            api_url: is_cli("api_url"),
            num_ctx: is_cli("num_ctx"),
            light_model: is_cli("light_model"),
            compact_threshold: is_cli("compact_threshold"),
        }
    }
}

#[cfg(test)]
fn parse_args_from<I, T>(itr: I) -> clap::error::Result<(Args, CliArgSources)>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let matches = Args::command().try_get_matches_from(itr)?;
    let sources = CliArgSources::from_matches(&matches);
    let args = Args::from_arg_matches(&matches)?;
    Ok((args, sources))
}

fn default_model_for_provider(cp: CatalogProvider) -> &'static str {
    catalog::presets_for_provider(cp)
        .first()
        .map(|p| p.id)
        .unwrap_or(match cp {
            CatalogProvider::Openai => "gpt-4o-mini",
            _ => "mistral-small-latest",
        })
}

fn should_open_ssh_tunnel(
    prof: &config::EndpointProfile,
    cli_sources: &CliArgSources,
) -> bool {
    prof.uses_ssh_tunnel() && !cli_sources.api_url
}

/// RAII guard that ensures an isolated `--worktree` created during startup
/// is cleaned up via `WorktreeSession::finish()` on any early return (such as
/// `--list-tools`, validation/provider/sandbox/MCP/resume errors, or panics).
struct WorktreeGuard {
    session: Option<worktree::WorktreeSession>,
}

impl WorktreeGuard {
    fn new(session: worktree::WorktreeSession) -> Self {
        Self {
            session: Some(session),
        }
    }

    fn session(&self) -> Option<&worktree::WorktreeSession> {
        self.session.as_ref()
    }

    /// Explicitly finalize the worktree and disarm the drop guard, returning
    /// the human-readable status message.
    fn finish_and_disarm(&mut self) -> Option<String> {
        self.session.take().map(|wt| wt.finish())
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        if let Some(wt) = self.session.take() {
            eprintln!("{}", wt.finish());
        }
    }
}

fn resolve_effective_settings(
    args: &Args,
    sources: &CliArgSources,
    user_cfg: &UserConfig,
) -> Result<EffectiveSettings> {
    let cli_provider = sources.provider.then_some(args.provider).flatten();
    let env_provider = (!sources.provider).then_some(args.provider).flatten();
    let cli_model = sources.model.then(|| args.model.clone()).flatten();
    let env_model = (!sources.model).then(|| args.model.clone()).flatten();
    let cli_api_url = sources.api_url.then(|| args.api_url.clone()).flatten();
    let env_api_url = (!sources.api_url).then(|| args.api_url.clone()).flatten();
    let cli_num_ctx = sources.num_ctx.then_some(args.num_ctx).flatten();
    let env_num_ctx = (!sources.num_ctx).then_some(args.num_ctx).flatten();
    let cli_light_model = sources.light_model.then(|| args.light_model.clone()).flatten();
    let env_light_model = (!sources.light_model).then(|| args.light_model.clone()).flatten();
    let cli_compact_threshold = sources
        .compact_threshold
        .then_some(args.compact_threshold)
        .flatten();
    let env_compact_threshold = (!sources.compact_threshold)
        .then_some(args.compact_threshold)
        .flatten();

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

    // Precedence: CLI --provider > selected --endpoint > env CRICKET_PROVIDER > config.toml > default.
    let provider = cli_provider
        .or_else(|| endpoint_provider.map(CatalogProvider::to_runtime_provider))
        .or(env_provider)
        .or_else(|| config_catalog_provider.map(CatalogProvider::to_runtime_provider))
        .unwrap_or(Provider::Mistral);

    // Determine whether config.toml's provider-scoped fields (`api_url`, `model`,
    // `light_model`, `num_ctx`, `compact_threshold`) still belong to the
    // effectively selected provider. Checking `CatalogProvider` ensures switching
    // from `openrouter` in config.toml to `--provider openai` does not leak
    // OpenRouter's URL/model/limits.
    let config_effective_cp = match config_catalog_provider {
        Some(CatalogProvider::OpenRouter) => CatalogProvider::OpenRouter,
        Some(cp) => {
            CatalogProvider::from_config(cp.to_runtime_provider(), user_cfg.api_url.as_deref())
        }
        None => CatalogProvider::Mistral,
    };
    let explicit_provider = cli_provider.or(env_provider);
    let explicit_api_url = cli_api_url.as_deref().or(env_api_url.as_deref());
    let same_provider_as_config = if selected_endpoint.is_some() {
        false
    } else if let Some(p) = explicit_provider {
        CatalogProvider::from_config(p, explicit_api_url) == config_effective_cp
    } else if let Some(url) = explicit_api_url {
        CatalogProvider::from_config(provider, Some(url)) == config_effective_cp
    } else {
        true
    };

    // Precedence: CLI --api-url > selected --endpoint > env LLM_API_URL > config.toml (same provider) > canonical default.
    let api_url = if let Some((_, ref prof)) = selected_endpoint {
        cli_api_url.or_else(|| {
            if prof.uses_ssh_tunnel() {
                None
            } else {
                prof.url
                    .as_deref()
                    .map(|u| config::normalize_endpoint_chat_url(provider, u))
                    .or(env_api_url)
            }
        })
    } else {
        cli_api_url
            .or(env_api_url)
            .or_else(|| same_provider_as_config.then(|| user_cfg.api_url.clone()).flatten())
            .or_else(|| {
                // If `config.toml` selected `openrouter` and we are still on it,
                // populate its canonical OpenRouter endpoint.
                if same_provider_as_config
                    && config_catalog_provider == Some(CatalogProvider::OpenRouter)
                {
                    Some(CatalogProvider::OpenRouter.default_api_url().to_string())
                } else {
                    None
                }
            })
    };

    let catalog_provider = CatalogProvider::from_config(provider, api_url.as_deref());

    let endpoint_model = selected_endpoint
        .as_ref()
        .and_then(|(_, prof)| prof.model.clone());
    let config_model = same_provider_as_config
        .then(|| user_cfg.model.clone())
        .flatten();
    let model_was_specified = cli_model.is_some()
        || endpoint_model.is_some()
        || env_model.is_some()
        || config_model.is_some();
    let model = cli_model
        .or(endpoint_model)
        .or(env_model)
        .or(config_model)
        .unwrap_or_else(|| default_model_for_provider(catalog_provider).to_string());

    // When `-e <endpoint>` has no pinned/CLI/env model, defer preset `num_ctx`
    // locking so startup probing can adopt the remote server's real `n_ctx`.
    let preset = if selected_endpoint.is_some() && !model_was_specified {
        None
    } else {
        catalog::find_preset_for_provider(catalog_provider, &model)
    };

    let light_model = cli_light_model
        .or_else(|| {
            selected_endpoint
                .as_ref()
                .and_then(|(_, prof)| prof.light_model.clone())
        })
        .or(env_light_model)
        .or_else(|| {
            same_provider_as_config
                .then(|| user_cfg.light_model.clone())
                .flatten()
        });

    let num_ctx = cli_num_ctx
        .or_else(|| selected_endpoint.as_ref().and_then(|(_, prof)| prof.num_ctx))
        .or(env_num_ctx)
        .or_else(|| same_provider_as_config.then_some(user_cfg.num_ctx).flatten())
        .or_else(|| preset.and_then(|p| p.num_ctx))
        .or_else(|| {
            (provider == Provider::Ollama).then_some(llm::providers::DEFAULT_OLLAMA_NUM_CTX)
        });

    let pinned_compact_threshold = cli_compact_threshold
        .or_else(|| {
            selected_endpoint
                .as_ref()
                .and_then(|(_, prof)| prof.compact_threshold)
        })
        .or(env_compact_threshold)
        .or_else(|| {
            same_provider_as_config
                .then_some(user_cfg.compact_threshold)
                .flatten()
        });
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
    let matches = Args::command().get_matches();
    let cli_sources = CliArgSources::from_matches(&matches);
    let args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());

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
    let effective = resolve_effective_settings(&args, &cli_sources, &user_cfg)?;
    let original_path = args.path.clone().unwrap_or_else(|| PathBuf::from("."));

    // Handle setup/diagnostic subcommands early without creating worktrees,
    // initializing an LLM client, or printing the banner.
    if let Some(sub) = &args.subcommand {
        return handle_cli_subcommand(sub, &args, &effective, &original_path).await;
    }

    // List sessions and exit early before endpoint/tunnel/worktree/provider
    // setup so `--worktree --list-sessions` never leaks a worktree or branch.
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
            if should_open_ssh_tunnel(prof, &cli_sources) {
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
            let need_model_probe = prof.model.is_none() && args.model.is_none();
            let need_ctx_probe = effective_num_ctx.is_none() && !cli_sources.model;
            if need_model_probe || need_ctx_probe {
                if let Some(ref url) = effective_api_url {
                    let probe = endpoints::probe_remote_url(
                        url,
                        tok.as_deref(),
                        endpoints::DEFAULT_PROBE_TIMEOUT_SECS,
                    )
                    .await;
                    if need_model_probe {
                        if let Some(first) = probe.primary_model_id() {
                            effective_model = first;
                        }
                    }
                    if effective_num_ctx.is_none() {
                        if let Some(ctx) =
                            probe.effective_n_ctx_for_model(Some(effective_model.as_str()))
                        {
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

    let mut active_worktree = if let Some(ref wt_name) = args.worktree {
        let wt = worktree::WorktreeSession::create(&original_path, Some(wt_name.as_str()))
            .context("Failed to create isolated git worktree")?;
        eprintln!(
            "Using isolated worktree {} (branch {})",
            wt.worktree_path.display(),
            wt.branch
        );
        Some(WorktreeGuard::new(wt))
    } else {
        None
    };
    let codebase_path = active_worktree
        .as_ref()
        .and_then(WorktreeGuard::session)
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
            .and_then(WorktreeGuard::session)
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
    let judge_config = judge::JudgeConfig {
        mode: args.judge,
        api_url: judge_url,
        api_key: judge_api_key,
        model: args.judge_model.clone(),
        timeout_secs: 5,
    };
    if let Some(missing) = judge::missing_setting(&judge_config) {
        warn!("--judge will be skipped: it needs {missing}");
    }
    agent.set_judge(judge_config);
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

    // List tools and exit if requested (banner strictly suppressed).
    // `WorktreeGuard` automatically cleans up any `--worktree` on return.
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
                if let Some(msg) = active_worktree
                    .as_mut()
                    .and_then(WorktreeGuard::finish_and_disarm)
                {
                    eprintln!("{msg}");
                }
                let _ = std::io::stdout().flush();
                std::process::exit(1);
            }
        }
        emit_receipt(&mut agent, effective.receipt);
        let unverified = agent.last_turn_unverified();
        drop(agent);
        if let Some(msg) = active_worktree
            .as_mut()
            .and_then(WorktreeGuard::finish_and_disarm)
        {
            eprintln!("{msg}");
        }
        if unverified {
            anyhow::bail!("Changes remain unverified");
        }
        return Ok(());
    }

    let interactive = args.interactive || args.command.is_none();
    if interactive {
        if use_tui {
            let wt_branch = active_worktree
                .as_ref()
                .and_then(WorktreeGuard::session)
                .map(|wt| wt.branch.clone());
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
            if let Some(msg) = active_worktree
                .as_mut()
                .and_then(WorktreeGuard::finish_and_disarm)
            {
                eprintln!("{msg}");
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
            if let Some(msg) = active_worktree
                .as_mut()
                .and_then(WorktreeGuard::finish_and_disarm)
            {
                eprintln!("{msg}");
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
                        ))
                        .await?;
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
                if let Some(selection) = local::prompt_local_selection(&choices).await? {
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
    let chosen_n_ctx = probe.effective_n_ctx_for_model(chosen_model.as_deref());

    let profile = config::EndpointProfile {
        url: Some(probe.base_url.clone()),
        provider: provider_str,
        model: chosen_model.clone(),
        light_model: None,
        num_ctx: chosen_n_ctx,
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
    if let Some(ctx) = chosen_n_ctx {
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
                            && prompt_yes_no("\nExecute this plan now?").await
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
                let is_current =
                    target.eq_ignore_ascii_case("current") || target == agent.session_id();
                let res = if is_current {
                    agent.rename_current_session(title.as_deref())
                } else {
                    session::rename_session(&target, title.as_deref()).map(|t| (t, true))
                };
                match res {
                    Ok((saved_title, persisted)) => {
                        let label = if target.eq_ignore_ascii_case("current") {
                            agent.session_id()
                        } else {
                            target.as_str()
                        };
                        println!(
                            "{}",
                            format_session_rename_message(label, saved_title.as_deref(), persisted)
                        );
                    }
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
                    None,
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
                    match local::prompt_local_selection(&choices).await {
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
                        agent.active_endpoint(),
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
                        agent.active_endpoint(),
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

pub(crate) fn save_agent_defaults_to_config_in(
    cfg: &Config,
    compact_threshold: usize,
    has_active_ssh_tunnel: bool,
    active_endpoint: Option<&str>,
    cricket_home: &Path,
) -> Result<String> {
    // Load existing config without swallowing parse/symlink/IO errors so we
    // never overwrite a corrupt config.toml (`NotFound` returns Ok(Default)).
    let mut next = config::load_user_config_from(cricket_home)
        .context("Refusing to overwrite unreadable or corrupt config.toml")?;
    let cp = CatalogProvider::from_config(
        cfg.provider,
        if has_active_ssh_tunnel {
            None
        } else {
            cfg.api_url.as_deref()
        },
    );
    next.provider = Some(cp.as_str().to_string());
    next.model = Some(cfg.model.clone());
    next.light_model = cfg.light_model.clone();
    next.api_url = if has_active_ssh_tunnel {
        None
    } else {
        cfg.api_url.clone()
    };
    next.compact_threshold = Some(compact_threshold);
    next.num_ctx = cfg.num_ctx;
    next.max_tokens = Some(cfg.max_tokens);
    next.temperature = Some(cfg.temperature);
    next.timeout = Some(cfg.timeout);
    let path = config::save_user_config_in(cricket_home, &next)?;
    if has_active_ssh_tunnel {
        let ep_hint = match active_endpoint {
            Some(ep) => format!(" (reconnect with `cricket -e {ep}`)"),
            None => String::new(),
        };
        Ok(format!(
            "Saved defaults to {} (0o600). Omitted ephemeral SSH tunnel URL{ep_hint}.",
            path.display()
        ))
    } else {
        Ok(format!("Saved defaults to {} (0o600).", path.display()))
    }
}

fn save_agent_defaults_to_config(agent: &Agent) {
    match save_agent_defaults_to_config_in(
        agent.config(),
        agent.compact_threshold(),
        agent.has_active_ssh_tunnel(),
        agent.active_endpoint(),
        &session::cricket_home(),
    ) {
        Ok(msg) => println!("{msg}"),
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
    if !prompt_yes_no("\nRun guided provider/auth & config.toml setup now?").await {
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
    let choice = auth::prompt_tty_line("Provider [1-7, Enter to keep current]: ").await?;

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
            prompt_yes_no("Update/re-authenticate credentials?").await
        } else {
            println!("No {} credentials configured yet.", target_cp.display_name());
            prompt_yes_no("Authenticate now?").await
        };
        if should_login {
            let login_target = if target_cp == CatalogProvider::OpenRouter {
                let mode = auth::prompt_tty_line(
                    "OpenRouter login method: [1] OAuth 2.0 PKCE (recommended), [2] Manual API key [1]: ",
                )
                .await?;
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
        auth::prompt_tty_line(&format!("Model [Enter for {default_model}]: ")).await?;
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

    if prompt_yes_no("\nSave these defaults to ~/.cricket/config.toml (0o600)?").await {
        save_agent_defaults_to_config(agent);
    }

    Ok(())
}

/// Format the user-facing notice after renaming (or clearing the title of) a
/// session, distinguishing persisted renames from in-memory `--no-save` updates.
pub(crate) fn format_session_rename_message(
    id: &str,
    title: Option<&str>,
    persisted: bool,
) -> String {
    match (title, persisted) {
        (Some(t), true) => format!("Renamed session '{id}' to '{t}'."),
        (None, true) => format!("Cleared title for session '{id}'."),
        (Some(t), false) => format!(
            "Updated in-memory title for '{id}' to '{t}' (unsaved under --no-save; run /save to persist)."
        ),
        (None, false) => format!(
            "Cleared in-memory title for '{id}' (unsaved under --no-save; run /save to persist)."
        ),
    }
}

/// Finish awaiting the plain-text frontend task after dropping its event sender.
/// When the turn was cancelled by Ctrl-C, bound the wait with a short grace
/// timeout and abort so a blocked `stdin().read_line()` approval prompt never
/// hangs the REPL.
async fn await_frontend_shutdown(
    mut frontend: tokio::task::JoinHandle<()>,
    cancelled: bool,
) {
    if cancelled {
        if tokio::time::timeout(std::time::Duration::from_millis(250), &mut frontend)
            .await
            .is_err()
        {
            frontend.abort();
        }
    } else {
        let _ = frontend.await;
    }
}

/// Run an interactive command with a scoped Ctrl-C watcher that cancels the
/// agent's turn token instead of killing the REPL process.
async fn run_command_cancellable(agent: &mut Agent, input: &str) -> Result<String> {
    let token = agent.cancel_token();
    token.reset();
    let (tx, rx) = ui::event_channel();
    agent.set_event_sender(Some(tx));
    let frontend = ui::PlainFrontend::spawn_stdio(rx);
    let watcher_token = token.clone();
    let watcher = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            watcher_token.cancel();
        }
    });
    let result = agent.execute_command(input).await;
    watcher.abort();
    agent.set_event_sender(None);
    await_frontend_shutdown(frontend, token.is_cancelled()).await;
    result
}

/// Wait for Ctrl-C, or stay pending forever if signal registration fails so a
/// `tokio::select!` branch never falsely cancels or re-runs sibling work.
async fn wait_for_ctrl_c_from<F>(ctrl_c: F)
where
    F: std::future::Future<Output = std::io::Result<()>>,
{
    if ctrl_c.await.is_err() {
        std::future::pending::<()>().await;
    }
}

async fn wait_for_ctrl_c() {
    wait_for_ctrl_c_from(tokio::signal::ctrl_c()).await;
}

/// Run a direct `! <cmd>` user shell command with Ctrl-C cancellation support.
async fn run_user_shell_cancellable(agent: &Agent, command: &str) -> Result<(i32, String)> {
    tokio::select! {
        res = agent.run_user_shell(command) => res,
        () = wait_for_ctrl_c() => {
            anyhow::bail!("Shell command interrupted (^C)");
        }
    }
}

/// Print the last command's receipt in the chosen format.
fn emit_receipt(agent: &mut Agent, format: ReceiptFormat) {
    let Some(receipt) = agent.take_receipt() else {
        return;
    };
    match format {
        ReceiptFormat::Text => {
            println!("\n{}", receipt.render_text(std::io::stdout().is_terminal()))
        }
        ReceiptFormat::Json => match serde_json::to_string(&receipt.to_json()) {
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

/// Prompt the user for a yes/no answer, defaulting to no. Cancellable via
/// Ctrl-C even after `tokio::signal::ctrl_c()` has installed Tokio's SIGINT handler.
async fn prompt_yes_no(question: &str) -> bool {
    prompt_yes_no_with_ctrl_c(question, tokio::signal::ctrl_c()).await
}

async fn prompt_yes_no_with_ctrl_c<F>(question: &str, ctrl_c: F) -> bool
where
    F: std::future::Future<Output = std::io::Result<()>>,
{
    use std::io;
    print!("{} [y/N] ", question);
    let _ = io::stdout().flush();
    match ui::read_stdin_line_cancellable(ctrl_c).await {
        Ok(ui::ReadLineOutcome::Line(line)) => {
            matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
        }
        Ok(ui::ReadLineOutcome::Cancelled) => {
            println!();
            false
        }
        Ok(ui::ReadLineOutcome::Eof) | Err(_) => false,
    }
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
        let _env = ScopedEnvVars::cleared();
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
        let (with_ep, with_ep_src) = parse_args_from(["cricket", "-e", "home-gpu"]).unwrap();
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
        let eff_ep = resolve_effective_settings(&with_ep, &with_ep_src, &ep_cfg).unwrap();
        assert_eq!(eff_ep.endpoint_name.as_deref(), Some("home-gpu"));
        assert_eq!(eff_ep.provider, Provider::Llamacpp);
        assert_eq!(eff_ep.model, "qwen3-coder-30b");
        assert_eq!(
            eff_ep.api_url.as_deref(),
            Some("https://winpc-ts.tailnet.ts.net/v1/chat/completions")
        );
        assert_eq!(eff_ep.num_ctx, Some(32_768));

        let (with_ep_override, with_ep_override_src) =
            parse_args_from(["cricket", "-e", "home-gpu", "--model", "override-m"]).unwrap();
        let eff_override =
            resolve_effective_settings(&with_ep_override, &with_ep_override_src, &ep_cfg).unwrap();
        assert_eq!(eff_override.model, "override-m");

        let (unknown_ep, unknown_ep_src) = parse_args_from(["cricket", "-e", "missing"]).unwrap();
        assert!(resolve_effective_settings(&unknown_ep, &unknown_ep_src, &ep_cfg).is_err());

        // Dedicated Provider::Llamacpp CLI aliases and --num-ctx flag
        for alias in ["llamacpp", "llama.cpp", "llama-cpp", "llama-server"] {
            let (parsed, src) =
                parse_args_from(["cricket", "--provider", alias, "--num-ctx", "32768"]).unwrap();
            assert_eq!(parsed.provider, Some(Provider::Llamacpp), "alias {alias}");
            assert_eq!(parsed.num_ctx, Some(32_768));
            assert!(src.provider);
            assert!(src.num_ctx);
        }
    }

    #[test]
    fn config_precedence_cli_beats_config_toml_beats_defaults() {
        let _env = ScopedEnvVars::cleared();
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
        let (args_from_cfg, src_from_cfg) = parse_args_from(["cricket"]).unwrap();
        let eff = resolve_effective_settings(&args_from_cfg, &src_from_cfg, &user_cfg).unwrap();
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
        let plain =
            resolve_effective_settings(&args_from_cfg, &src_from_cfg, &UserConfig::default())
                .unwrap();
        assert_eq!(plain.max_tokens, 16_384);

        // Explicit CLI flags beat config.toml.
        let (args_override, src_override) = parse_args_from([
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
        let eff2 = resolve_effective_settings(&args_override, &src_override, &user_cfg).unwrap();
        assert_eq!(eff2.provider, Provider::Ollama);
        assert_eq!(eff2.api_url, None);
        assert_eq!(eff2.model, "qwen2.5-coder:7b");
        assert_eq!(eff2.max_tokens, 2048);
        assert_eq!(eff2.pinned_compact_threshold, Some(9000));
        assert_eq!(eff2.receipt, ReceiptFormat::Json);
    }

    #[test]
    fn num_ctx_precedence_and_llamacpp_provider_resolution() {
        let _env = ScopedEnvVars::cleared();
        // 1. Ollama defaults to 16384 when neither CLI, env, config.toml, nor preset specifies it.
        let (args_custom_ollama, src_custom_ollama) = parse_args_from([
            "cricket",
            "--provider",
            "ollama",
            "--model",
            "custom-local:latest",
        ])
        .unwrap();
        let eff_default = resolve_effective_settings(
            &args_custom_ollama,
            &src_custom_ollama,
            &UserConfig::default(),
        )
        .unwrap();
        assert_eq!(eff_default.provider, Provider::Ollama);
        assert_eq!(eff_default.num_ctx, Some(16_384));
        assert_eq!(eff_default.default_compact_threshold, Some(4_096));

        // 2. Catalog preset num_ctx (32768 for devstral:24b) overrides generic 16384 default.
        let (args_preset, src_preset) = parse_args_from([
            "cricket",
            "--provider",
            "ollama",
            "--model",
            "devstral:24b",
        ])
        .unwrap();
        let eff_preset =
            resolve_effective_settings(&args_preset, &src_preset, &UserConfig::default()).unwrap();
        assert_eq!(eff_preset.num_ctx, Some(32_768));

        // 3. config.toml num_ctx beats catalog preset.
        let cfg_with_ctx = UserConfig {
            provider: Some("ollama".to_string()),
            model: Some("devstral:24b".to_string()),
            num_ctx: Some(24_576),
            ..Default::default()
        };
        let (args_bare, src_bare) = parse_args_from(["cricket"]).unwrap();
        let eff_cfg = resolve_effective_settings(&args_bare, &src_bare, &cfg_with_ctx).unwrap();
        assert_eq!(eff_cfg.num_ctx, Some(24_576));

        // 4. CLI --num-ctx beats config.toml.
        let (args_cli, src_cli) = parse_args_from(["cricket", "--num-ctx", "65536"]).unwrap();
        let eff_cli = resolve_effective_settings(&args_cli, &src_cli, &cfg_with_ctx).unwrap();
        assert_eq!(eff_cli.num_ctx, Some(65_536));

        // 5. config.toml provider = "llama-server" resolves directly to Provider::Llamacpp.
        let llama_cfg = UserConfig {
            provider: Some("llama-server".to_string()),
            model: Some("qwen3-8b".to_string()),
            ..Default::default()
        };
        let eff_llama = resolve_effective_settings(&args_bare, &src_bare, &llama_cfg).unwrap();
        assert_eq!(eff_llama.provider, Provider::Llamacpp);
        assert_eq!(eff_llama.api_url, None);
        assert_eq!(eff_llama.num_ctx, Some(16_384));
    }

    #[test]
    fn tui_eligibility_and_no_tui_flag_preserve_plain_contracts() {
        let _env = ScopedEnvVars::cleared();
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
        let (args_no_tui, src_no_tui) = parse_args_from(["cricket", "--no-tui"]).unwrap();
        let eff_cli =
            resolve_effective_settings(&args_no_tui, &src_no_tui, &UserConfig::default()).unwrap();
        assert!(eff_cli.no_tui);

        let (args_default, src_default) = parse_args_from(["cricket"]).unwrap();
        let cfg_no_tui = UserConfig {
            no_tui: Some(true),
            ..Default::default()
        };
        let eff_cfg = resolve_effective_settings(&args_default, &src_default, &cfg_no_tui).unwrap();
        assert!(eff_cfg.no_tui);
    }

    /// RAII helper that sets process env vars under a test mutex and restores
    /// their previous values on drop.
    struct ScopedEnvVars {
        saved: Vec<(String, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl ScopedEnvVars {
        /// Unset every variable the CLI reads settings from. Any test that parses
        /// arguments needs this (or `set`): the environment is shared by all test
        /// threads, so without the lock it sees another test's values.
        fn cleared() -> Self {
            Self::set(&[
                ("CRICKET_ENDPOINT", None),
                ("CRICKET_PROVIDER", None),
                ("CRICKET_MODEL", None),
                ("LLM_API_URL", None),
                ("CRICKET_NO_TUI", None),
                ("CRICKET_NUM_CTX", None),
            ])
        }

        fn set(vars: &[(&str, Option<&str>)]) -> Self {
            static ENV_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let lock = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = Vec::with_capacity(vars.len());
            for (k, v) in vars {
                saved.push(((*k).to_string(), std::env::var_os(k)));
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
            Self { saved, _lock: lock }
        }
    }

    impl Drop for ScopedEnvVars {
        fn drop(&mut self) {
            for (k, orig) in self.saved.drain(..).rev() {
                match orig {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    #[test]
    fn provider_and_endpoint_overrides_do_not_leak_config_toml_fields() {
        let _env = ScopedEnvVars::set(&[
            ("CRICKET_PROVIDER", None),
            ("CRICKET_MODEL", None),
            ("LLM_API_URL", None),
            ("CRICKET_NUM_CTX", None),
            ("CRICKET_ENDPOINT", None),
        ]);

        let mut user_cfg = UserConfig {
            provider: Some("openrouter".to_string()),
            api_url: Some("https://openrouter.ai/api/v1/chat/completions".to_string()),
            model: Some("qwen/qwen3-coder".to_string()),
            light_model: Some("qwen/qwen3-8b".to_string()),
            num_ctx: Some(65_536),
            compact_threshold: Some(24_000),
            ..Default::default()
        };
        user_cfg.endpoints.insert(
            "home-gpu".to_string(),
            config::EndpointProfile {
                url: Some("https://gpu.ts.net".to_string()),
                provider: "llamacpp".to_string(),
                model: None,
                light_model: None,
                num_ctx: None,
                compact_threshold: None,
                ssh: None,
                remote_port: None,
            },
        );

        // 1. Switching from config.toml's OpenRouter to `--provider openai` must
        //    NOT leak OpenRouter's api_url, model, light_model, num_ctx, or compact_threshold.
        let (args_openai, src_openai) =
            parse_args_from(["cricket", "--provider", "openai"]).unwrap();
        let eff_openai = resolve_effective_settings(&args_openai, &src_openai, &user_cfg).unwrap();
        assert_eq!(eff_openai.provider, Provider::Openai);
        assert_eq!(eff_openai.api_url, None);
        assert_eq!(eff_openai.model, "gpt-4o-mini");
        assert_eq!(eff_openai.light_model, None);
        assert_eq!(eff_openai.num_ctx, None);
        assert_eq!(eff_openai.pinned_compact_threshold, None);

        // 2. Switching to `--provider ollama` picks Ollama's default model and does
        //    not inherit OpenRouter's fields.
        let (args_ollama, src_ollama) =
            parse_args_from(["cricket", "--provider", "ollama"]).unwrap();
        let eff_ollama = resolve_effective_settings(&args_ollama, &src_ollama, &user_cfg).unwrap();
        assert_eq!(eff_ollama.provider, Provider::Ollama);
        assert_eq!(eff_ollama.api_url, None);
        assert_eq!(eff_ollama.model, "qwen2.5-coder:7b");
        assert_eq!(eff_ollama.light_model, None);
        assert_eq!(eff_ollama.num_ctx, Some(16_384));
        assert_eq!(eff_ollama.pinned_compact_threshold, None);

        // 3. Switching to `--provider mistral` picks Mistral's default model.
        let (args_mistral, src_mistral) =
            parse_args_from(["cricket", "--provider", "mistral"]).unwrap();
        let eff_mistral =
            resolve_effective_settings(&args_mistral, &src_mistral, &user_cfg).unwrap();
        assert_eq!(eff_mistral.provider, Provider::Mistral);
        assert_eq!(eff_mistral.api_url, None);
        assert_eq!(eff_mistral.model, "mistral-small-latest");
        assert_eq!(eff_mistral.light_model, None);
        assert_eq!(eff_mistral.num_ctx, None);
        assert_eq!(eff_mistral.pinned_compact_threshold, None);

        // 4. Selecting `-e home-gpu` (with model/num_ctx/light_model/compact_threshold unset)
        //    must NOT inherit OpenRouter's fields, and leaves num_ctx None for startup probing.
        let (args_ep, src_ep) = parse_args_from(["cricket", "-e", "home-gpu"]).unwrap();
        let eff_ep = resolve_effective_settings(&args_ep, &src_ep, &user_cfg).unwrap();
        assert_eq!(eff_ep.provider, Provider::Llamacpp);
        assert_eq!(
            eff_ep.api_url.as_deref(),
            Some("https://gpu.ts.net/v1/chat/completions")
        );
        assert_eq!(eff_ep.model, "qwen2.5-coder-7b-instruct");
        assert_eq!(eff_ep.light_model, None);
        assert_eq!(eff_ep.num_ctx, None);
        assert_eq!(eff_ep.pinned_compact_threshold, None);
    }

    #[test]
    fn endpoint_beats_env_vars_and_cli_beats_endpoint_and_ssh_tunnel_respects_cli_source() {
        let _env = ScopedEnvVars::set(&[
            ("CRICKET_PROVIDER", Some("mistral")),
            ("CRICKET_MODEL", Some("mistral-large-latest")),
            ("LLM_API_URL", Some("https://env-override.example/v1/chat/completions")),
            ("CRICKET_NUM_CTX", Some("8192")),
            ("CRICKET_ENDPOINT", None),
        ]);

        let mut user_cfg = UserConfig {
            provider: Some("openrouter".to_string()),
            model: Some("qwen/qwen3-coder".to_string()),
            ..Default::default()
        };
        let direct_prof = config::EndpointProfile {
            url: Some("https://gpu.ts.net".to_string()),
            provider: "llamacpp".to_string(),
            model: Some("qwen3-coder-30b".to_string()),
            light_model: None,
            num_ctx: Some(32_768),
            compact_threshold: Some(18_000),
            ssh: None,
            remote_port: None,
        };
        let ssh_prof = config::EndpointProfile {
            url: None,
            provider: "llamacpp".to_string(),
            model: Some("devstral-local".to_string()),
            light_model: None,
            num_ctx: Some(49_152),
            compact_threshold: None,
            ssh: Some("gpu-box".to_string()),
            remote_port: Some(8080),
        };
        user_cfg.endpoints.insert("gpu".to_string(), direct_prof);
        user_cfg
            .endpoints
            .insert("ssh-gpu".to_string(), ssh_prof.clone());

        // 1. `-e gpu` beats CRICKET_PROVIDER, CRICKET_MODEL, LLM_API_URL, CRICKET_NUM_CTX.
        let (args_ep, src_ep) = parse_args_from(["cricket", "-e", "gpu"]).unwrap();
        assert!(!src_ep.provider);
        assert!(!src_ep.model);
        assert!(!src_ep.api_url);
        assert!(!src_ep.num_ctx);
        let eff_ep = resolve_effective_settings(&args_ep, &src_ep, &user_cfg).unwrap();
        assert_eq!(eff_ep.provider, Provider::Llamacpp);
        assert_eq!(eff_ep.model, "qwen3-coder-30b");
        assert_eq!(
            eff_ep.api_url.as_deref(),
            Some("https://gpu.ts.net/v1/chat/completions")
        );
        assert_eq!(eff_ep.num_ctx, Some(32_768));

        // 2. Explicit CLI flags beat `-e gpu`.
        let (args_cli, src_cli) = parse_args_from([
            "cricket",
            "-e",
            "gpu",
            "--provider",
            "openai",
            "--model",
            "cli-model",
            "--api-url",
            "https://cli.example/v1/chat/completions",
            "--num-ctx",
            "65536",
        ])
        .unwrap();
        assert!(src_cli.provider && src_cli.model && src_cli.api_url && src_cli.num_ctx);
        let eff_cli = resolve_effective_settings(&args_cli, &src_cli, &user_cfg).unwrap();
        assert_eq!(eff_cli.provider, Provider::Openai);
        assert_eq!(eff_cli.model, "cli-model");
        assert_eq!(
            eff_cli.api_url.as_deref(),
            Some("https://cli.example/v1/chat/completions")
        );
        assert_eq!(eff_cli.num_ctx, Some(65_536));

        // 3. Env vars beat config.toml when no `-e` and no CLI flags.
        let (args_env_only, src_env_only) = parse_args_from(["cricket"]).unwrap();
        let eff_env = resolve_effective_settings(&args_env_only, &src_env_only, &user_cfg).unwrap();
        assert_eq!(eff_env.provider, Provider::Mistral);
        assert_eq!(eff_env.model, "mistral-large-latest");
        assert_eq!(
            eff_env.api_url.as_deref(),
            Some("https://env-override.example/v1/chat/completions")
        );
        assert_eq!(eff_env.num_ctx, Some(8_192));

        // 4. SSH-tunneled endpoint with LLM_API_URL in env does NOT skip the SSH tunnel
        //    and does NOT adopt LLM_API_URL.
        let (args_ssh, src_ssh) = parse_args_from(["cricket", "-e", "ssh-gpu"]).unwrap();
        assert!(should_open_ssh_tunnel(&ssh_prof, &src_ssh));
        let eff_ssh = resolve_effective_settings(&args_ssh, &src_ssh, &user_cfg).unwrap();
        assert_eq!(eff_ssh.api_url, None);

        // 5. Explicit CLI `--api-url` DOES skip the SSH tunnel and supplies the URL.
        let (args_ssh_cli_url, src_ssh_cli_url) = parse_args_from([
            "cricket",
            "-e",
            "ssh-gpu",
            "--api-url",
            "http://127.0.0.1:9090/v1/chat/completions",
        ])
        .unwrap();
        assert!(!should_open_ssh_tunnel(&ssh_prof, &src_ssh_cli_url));
        let eff_ssh_cli =
            resolve_effective_settings(&args_ssh_cli_url, &src_ssh_cli_url, &user_cfg).unwrap();
        assert_eq!(
            eff_ssh_cli.api_url.as_deref(),
            Some("http://127.0.0.1:9090/v1/chat/completions")
        );
    }

    #[test]
    fn save_agent_defaults_omits_ephemeral_ssh_url_and_refuses_corrupt_config() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Corrupt config.toml must NEVER be overwritten.
        let cfg_path = dir.path().join("config.toml");
        let corrupt_contents = "provider = [unterminated\n";
        std::fs::write(&cfg_path, corrupt_contents).unwrap();

        let cfg = Config {
            provider: Provider::Mistral,
            model: "mistral-small-latest".to_string(),
            ..Default::default()
        };
        let err = save_agent_defaults_to_config_in(&cfg, 16_000, false, None, dir.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("corrupt") || err.contains("config.toml"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&cfg_path).unwrap(),
            corrupt_contents,
            "corrupt config.toml must remain untouched"
        );

        // 2. Active SSH tunnel must NOT persist ephemeral 127.0.0.1:<port> api_url.
        std::fs::remove_file(&cfg_path).unwrap();
        let ssh_cfg = Config {
            provider: Provider::Llamacpp,
            model: "qwen3-coder-30b".to_string(),
            api_url: Some("http://127.0.0.1:54321/v1/chat/completions".to_string()),
            num_ctx: Some(32_768),
            ..Default::default()
        };
        let msg = save_agent_defaults_to_config_in(
            &ssh_cfg,
            16_000,
            true,
            Some("ssh-gpu"),
            dir.path(),
        )
        .unwrap();
        assert!(msg.contains("Omitted ephemeral SSH tunnel URL"), "{msg}");
        assert!(msg.contains("cricket -e ssh-gpu"), "{msg}");

        let reloaded = config::load_user_config_from(dir.path()).unwrap();
        assert_eq!(reloaded.provider.as_deref(), Some("llamacpp"));
        assert_eq!(reloaded.model.as_deref(), Some("qwen3-coder-30b"));
        assert_eq!(
            reloaded.api_url, None,
            "ephemeral loopback tunnel URL must not be saved to config.toml"
        );
    }

    #[test]
    fn worktree_guard_cleans_up_on_early_error_and_disarms_after_finish() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("demo");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .current_dir(&repo)
                .args(args)
                .status()
                .unwrap();
            assert!(st.success(), "git {:?} failed", args);
        };
        git(&["init", "--quiet"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::write(repo.join("README.md"), "hi\n").unwrap();
        git(&["add", "README.md"]);
        git(&["commit", "--quiet", "-m", "init"]);

        // 1. Early `?`-propagated error drops WorktreeGuard and cleans up worktree + branch.
        let mut wt_path = PathBuf::new();
        let mut wt_branch = String::new();
        let res: Result<()> = (|| {
            let wt = worktree::WorktreeSession::create(&repo, Some("early-err"))?;
            wt_path = wt.worktree_path.clone();
            wt_branch = wt.branch.clone();
            let _guard = WorktreeGuard::new(wt);
            anyhow::bail!("simulated startup failure");
        })();
        assert!(res.is_err());
        assert!(!wt_path.exists(), "worktree dir leaked: {}", wt_path.display());
        let branch_exists = std::process::Command::new("git")
            .current_dir(&repo)
            .args(["show-ref", "--verify", "--quiet", &format!("refs/heads/{wt_branch}")])
            .status()
            .unwrap()
            .success();
        assert!(!branch_exists, "branch {wt_branch} leaked after early error");

        // 2. Explicit finish_and_disarm() cleans up once and disarms drop.
        let wt2 = worktree::WorktreeSession::create(&repo, Some("disarm-ok")).unwrap();
        let wt2_path = wt2.worktree_path.clone();
        let mut guard2 = WorktreeGuard::new(wt2);
        let msg = guard2.finish_and_disarm().unwrap();
        assert!(msg.contains("Removed clean worktree"), "{msg}");
        assert!(guard2.finish_and_disarm().is_none());
        drop(guard2);
        assert!(!wt2_path.exists());
    }

    #[tokio::test]
    async fn await_frontend_shutdown_aborts_blocked_frontend_when_cancelled() {
        // Simulate a frontend task blocked on stdin().read_line() when Ctrl-C hits.
        let blocked = tokio::spawn(async {
            std::future::pending::<()>().await;
        });
        let start = std::time::Instant::now();
        await_frontend_shutdown(blocked, true).await;
        assert!(
            start.elapsed() < std::time::Duration::from_secs(2),
            "cancelled frontend shutdown hung for {:?}",
            start.elapsed()
        );

        // Non-cancelled shutdown waits for normal completion.
        let completed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = completed.clone();
        let normal = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        await_frontend_shutdown(normal, false).await;
        assert!(completed.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn wait_for_ctrl_c_from_error_never_cancels_or_reruns_command() {
        let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runs_clone = runs.clone();
        let outcome: Result<&'static str> = tokio::select! {
            res = async move {
                runs_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                Ok("done")
            } => res,
            () = wait_for_ctrl_c_from(async { Err(std::io::Error::other("signal unavailable")) }) => {
                Err(anyhow::anyhow!("interrupted"))
            }
        };
        assert_eq!(outcome.unwrap(), "done");
        assert_eq!(
            runs.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "command must run exactly once when ctrl_c() fails"
        );

        // When ctrl_c succeeds, select! cancels immediately.
        let cancelled: Result<&'static str> = tokio::select! {
            res = async {
                std::future::pending::<Result<&'static str>>().await
            } => res,
            () = wait_for_ctrl_c_from(async { Ok(()) }) => {
                Err(anyhow::anyhow!("Shell command interrupted (^C)"))
            }
        };
        assert!(cancelled.unwrap_err().to_string().contains("interrupted"));
    }

    #[tokio::test]
    async fn repl_local_add_does_not_leak_explicit_cloud_api_key() {
        use wiremock::matchers::{header_exists, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let cricket_home = tempfile::tempdir().unwrap();
        let project = tempfile::tempdir().unwrap();
        let _env = ScopedEnvVars::set(&[(
            "CRICKET_HOME",
            Some(cricket_home.path().to_str().unwrap()),
        )]);

        let server = MockServer::start().await;
        // Reject any request carrying an Authorization header (cloud key leak).
        Mock::given(header_exists("authorization"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "status": "ok"
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "default_generation_settings": { "n_ctx": 16384 }
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{ "id": "qwen3-8b" }]
            })))
            .mount(&server)
            .await;

        let cloud_key = "sk-mistral-cloud-secret-do-not-leak";
        let cfg = Config {
            codebase_path: project.path().to_path_buf(),
            provider: Provider::Mistral,
            model: "mistral-small-latest".to_string(),
            api_key: Some(cloud_key.to_string()),
            ..Default::default()
        };
        let llm = llm::providers::create_provider(&cfg).await.unwrap();
        let mut agent = Agent::new(cfg, llm).unwrap();

        let should_quit = handle_slash_command(
            SlashCommand::Local(LocalTarget::Add {
                host: server.uri(),
                name: Some("lan-gpu".to_string()),
            }),
            &mut agent,
            project.path(),
            Some(cloud_key),
            None,
            false,
        )
        .await
        .unwrap();
        assert!(!should_quit);

        // Endpoint saved cleanly without storing the cloud key in auth.json.
        let saved_cfg = config::load_user_config_from(cricket_home.path()).unwrap();
        assert!(saved_cfg.endpoints.contains_key("lan-gpu"));
        let (ep_tok, _) =
            config::resolve_endpoint_api_key_with_source("lan-gpu", None, cricket_home.path());
        assert_eq!(ep_tok, None, "cloud explicit_api_key must not be stored for endpoint");
        security::unregister_secret(cloud_key);
    }

    #[tokio::test]
    async fn local_add_and_switch_to_endpoint_clamp_remote_ollama_num_ctx() {
        use wiremock::matchers::{body_partial_json, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let cricket_home = tempfile::tempdir().unwrap();
        let project = tempfile::tempdir().unwrap();
        let _env = ScopedEnvVars::set(&[(
            "CRICKET_HOME",
            Some(cricket_home.path().to_str().unwrap()),
        )]);

        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    { "name": "alpha-huge:70b" },
                    { "name": "beta-tiny:1b" }
                ]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(body_partial_json(serde_json::json!({ "model": "alpha-huge:70b" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "capabilities": ["completion", "tools"],
                "model_info": { "llama.context_length": 131072 }
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(body_partial_json(serde_json::json!({ "model": "beta-tiny:1b" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "capabilities": ["completion", "tools"],
                "model_info": { "llama.context_length": 4096 }
            })))
            .mount(&ollama)
            .await;

        // 1. `local add` without --model chooses alpha-huge:70b and clamps 131072 -> DEFAULT_OLLAMA_NUM_CTX.
        let ollama_uri = ollama.uri();
        handle_cli_local_add(
            Some(ollama_uri.as_str()),
            Some("ol-huge"),
            None,
            None,
            None,
            None,
            false,
            None,
        )
        .await
        .unwrap();

        // 2. `local add --model beta-tiny:1b` consults beta-tiny:1b and persists 4096 (not 131072 or 16384).
        handle_cli_local_add(
            Some(ollama_uri.as_str()),
            Some("ol-tiny"),
            None,
            Some("beta-tiny:1b"),
            None,
            None,
            false,
            None,
        )
        .await
        .unwrap();

        let saved_cfg = config::load_user_config_from(cricket_home.path()).unwrap();
        assert_eq!(
            saved_cfg.endpoints["ol-huge"].num_ctx,
            Some(llm::providers::DEFAULT_OLLAMA_NUM_CTX)
        );
        assert_eq!(saved_cfg.endpoints["ol-tiny"].num_ctx, Some(4_096));

        // 3. `switch_to_endpoint` on an endpoint without saved num_ctx clamps 131072 -> DEFAULT_OLLAMA_NUM_CTX
        //    and respects beta-tiny:1b's 4096 cap (including compact_threshold).
        endpoints::save_endpoint_profile_in(
            cricket_home.path(),
            "ol-unpinned-huge",
            config::EndpointProfile {
                url: Some(ollama.uri()),
                provider: "ollama".to_string(),
                model: Some("alpha-huge:70b".to_string()),
                light_model: None,
                num_ctx: None,
                compact_threshold: None,
                ssh: None,
                remote_port: None,
            },
            None,
        )
        .unwrap();
        endpoints::save_endpoint_profile_in(
            cricket_home.path(),
            "ol-unpinned-tiny",
            config::EndpointProfile {
                url: Some(ollama.uri()),
                provider: "ollama".to_string(),
                model: Some("beta-tiny:1b".to_string()),
                light_model: None,
                num_ctx: None,
                compact_threshold: None,
                ssh: None,
                remote_port: None,
            },
            None,
        )
        .unwrap();

        let base_cfg = Config {
            codebase_path: project.path().to_path_buf(),
            provider: Provider::Ollama,
            model: "placeholder".to_string(),
            api_url: Some(format!("{}/api/chat", ollama.uri())),
            ..Default::default()
        };
        let llm = llm::providers::create_provider(&base_cfg).await.unwrap();
        let mut agent = Agent::new(base_cfg, llm).unwrap();

        agent
            .switch_to_endpoint("ol-unpinned-huge", project.path(), None)
            .await
            .unwrap();
        assert_eq!(
            agent.config().num_ctx,
            Some(llm::providers::DEFAULT_OLLAMA_NUM_CTX)
        );
        assert_eq!(
            agent.compact_threshold(),
            local::compact_threshold_for_n_ctx(llm::providers::DEFAULT_OLLAMA_NUM_CTX)
        );

        agent
            .switch_to_endpoint("ol-unpinned-tiny", project.path(), None)
            .await
            .unwrap();
        assert_eq!(agent.config().num_ctx, Some(4_096));
        assert_eq!(
            agent.compact_threshold(),
            local::compact_threshold_for_n_ctx(4_096)
        );
    }

    #[test]
    fn format_session_rename_message_distinguishes_persisted_and_no_save() {
        assert_eq!(
            format_session_rename_message("s-123", Some("My work"), true),
            "Renamed session 's-123' to 'My work'."
        );
        assert_eq!(
            format_session_rename_message("s-123", None, true),
            "Cleared title for session 's-123'."
        );
        let unsaved = format_session_rename_message("s-123", Some("My work"), false);
        assert!(unsaved.contains("in-memory"), "{unsaved}");
        assert!(unsaved.contains("--no-save"), "{unsaved}");
        assert!(unsaved.contains("/save"), "{unsaved}");
        let unsaved_clear = format_session_rename_message("s-123", None, false);
        assert!(unsaved_clear.contains("in-memory"), "{unsaved_clear}");
        assert!(unsaved_clear.contains("--no-save"), "{unsaved_clear}");
    }

    #[tokio::test]
    async fn prompt_yes_no_with_ctrl_c_returns_false_immediately_on_interrupt() {
        let answer = prompt_yes_no_with_ctrl_c("Continue?", async { Ok(()) }).await;
        assert!(!answer);
    }

    #[tokio::test]
    async fn rename_current_session_reports_unpersisted_under_no_save() {
        let cricket_home = tempfile::tempdir().unwrap();
        let project = tempfile::tempdir().unwrap();
        let _env = ScopedEnvVars::set(&[(
            "CRICKET_HOME",
            Some(cricket_home.path().to_str().unwrap()),
        )]);

        let cfg = Config {
            codebase_path: project.path().to_path_buf(),
            provider: Provider::Ollama,
            model: "qwen3:8b".to_string(),
            ..Default::default()
        };
        let llm = llm::providers::create_provider(&cfg).await.unwrap();
        let mut agent = Agent::new(cfg, llm).unwrap();
        agent.set_auto_save(false);

        let sid = agent.session_id().to_string();
        let (title, persisted) = agent.rename_current_session(Some("Draft title")).unwrap();
        assert_eq!(title.as_deref(), Some("Draft title"));
        assert!(!persisted, "auto_save=false must report persisted=false");
        assert!(
            !session::list_sessions()
                .unwrap()
                .iter()
                .any(|m| m.id == sid),
            "session must not be written to disk under --no-save"
        );

        // Switching auto_save on persists the rename to disk.
        agent.set_auto_save(true);
        let (title2, persisted2) = agent.rename_current_session(Some("Saved title")).unwrap();
        assert_eq!(title2.as_deref(), Some("Saved title"));
        assert!(persisted2);
        drop(agent);
        let loaded = session::Session::load(&sid).unwrap();
        assert_eq!(loaded.title.as_deref(), Some("Saved title"));
    }
}
