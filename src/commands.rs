//! Strict `/` interactive command router, nearest-command suggestions,
//! `! <cmd>` user shell parsing, and shared CLI/REPL setup/status handlers.

use anyhow::Result;
use std::fmt::Write as _;
use std::path::Path;

use crate::catalog::{self, CatalogProvider};
use crate::config::{self, UserConfig};
use crate::Provider;

/// Metadata for an interactive `/` command (also powers `/help`, typo
/// suggestions, and Phase 4's filterable `/` popup).
#[derive(Debug, Clone, Copy)]
pub struct CommandSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub usage: &'static str,
    pub summary: &'static str,
}

/// Complete registry of interactive `/` meta-commands.
pub const COMMAND_SPECS: &[CommandSpec] = &[
    CommandSpec {
        name: "/help",
        aliases: &[],
        usage: "/help",
        summary: "Show available commands and shortcuts",
    },
    CommandSpec {
        name: "/about",
        aliases: &[],
        usage: "/about",
        summary: "Show Cricket banner, version, and active environment",
    },
    CommandSpec {
        name: "/model",
        aliases: &[],
        usage: "/model [list|discover|<id>|<provider>:<id>]",
        summary: "Show, list, discover, or hot-swap the active model",
    },
    CommandSpec {
        name: "/auth",
        aliases: &[],
        usage: "/auth [status|login [<provider>]|logout <provider>]",
        summary: "Inspect or manage provider authentication",
    },
    CommandSpec {
        name: "/local",
        aliases: &[],
        usage: "/local [status|ollama|llamacpp]",
        summary: "Probe local Ollama and llama.cpp servers",
    },
    CommandSpec {
        name: "/setup",
        aliases: &[],
        usage: "/setup [save]",
        summary: "Show configuration summary or save current defaults to config.toml",
    },
    CommandSpec {
        name: "/plan",
        aliases: &[],
        usage: "/plan [on|off|status]",
        summary: "Enter, leave, or inspect read-only plan mode",
    },
    CommandSpec {
        name: "/tools",
        aliases: &[],
        usage: "/tools",
        summary: "List available tools",
    },
    CommandSpec {
        name: "/sessions",
        aliases: &[],
        usage: "/sessions",
        summary: "List saved sessions",
    },
    CommandSpec {
        name: "/resume",
        aliases: &[],
        usage: "/resume <id|latest>",
        summary: "Resume a saved session by id (or 'latest')",
    },
    CommandSpec {
        name: "/new",
        aliases: &[],
        usage: "/new",
        summary: "Start a fresh session",
    },
    CommandSpec {
        name: "/save",
        aliases: &[],
        usage: "/save",
        summary: "Save the current session to disk",
    },
    CommandSpec {
        name: "/compact",
        aliases: &[],
        usage: "/compact",
        summary: "Mask stale tool outputs and summarize older history now",
    },
    CommandSpec {
        name: "/undo",
        aliases: &[],
        usage: "/undo",
        summary: "Revert file edits made in the last turn",
    },
    CommandSpec {
        name: "/cache",
        aliases: &[],
        usage: "/cache",
        summary: "Show KV-cache prefix stability and hit rate",
    },
    CommandSpec {
        name: "/status",
        aliases: &[],
        usage: "/status",
        summary: "Show session, model, context, sandbox, and verification status",
    },
    CommandSpec {
        name: "/permissions",
        aliases: &[],
        usage: "/permissions",
        summary: "Show active allow/deny permission rules and isolation flags",
    },
    CommandSpec {
        name: "/clear",
        aliases: &[],
        usage: "/clear",
        summary: "Clear the terminal screen",
    },
    CommandSpec {
        name: "/quit",
        aliases: &["/exit"],
        usage: "/quit, /exit",
        summary: "Exit interactive mode (Ctrl-D also exits)",
    },
];

/// Sub-action for `/model`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelAction {
    Show,
    List,
    Discover,
    Select(String),
}

/// Sub-action for `/auth` and `cricket auth`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthAction {
    Status,
    Login {
        provider: Option<String>,
        no_browser: bool,
    },
    Logout {
        provider: String,
    },
}

/// Sub-action for `/local` and `cricket local`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalTarget {
    Status,
    Ollama,
    Llamacpp,
}

/// Sub-action for `/plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAction {
    On,
    Off,
    Status,
}

/// Sub-action for `/setup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupAction {
    Show,
    Save,
}

/// Parsed interactive `/` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    About,
    Model(ModelAction),
    Auth(AuthAction),
    Local(LocalTarget),
    Setup(SetupAction),
    Plan(PlanAction),
    Tools,
    Sessions,
    Resume(String),
    New,
    Save,
    Compact,
    Undo,
    Cache,
    Status,
    Permissions,
    Clear,
    Quit,
}

/// Result of classifying a single line entered in the interactive REPL.
///
/// Bare words (even `quit`, `exit`, `help`, `plan`) are NEVER intercepted:
/// they become [`ReplInput::Prompt`] and go to the LLM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplInput {
    Empty,
    Command(SlashCommand),
    UnknownCommand {
        name: String,
        suggestions: Vec<&'static str>,
    },
    InvalidUsage {
        command: &'static str,
        message: String,
    },
    /// Direct user shell execution (`! <cmd>`), anchored to `-p`.
    Shell(String),
    /// Normal prompt or explicit `tool(...)` text sent to the agent.
    Prompt(String),
}

/// Parse one line of REPL input according to the strict `/` + `!` grammar.
pub fn parse_repl_input(line: &str) -> ReplInput {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return ReplInput::Empty;
    }

    if let Some(rest) = trimmed.strip_prefix('!') {
        let cmd = rest.trim();
        if cmd.is_empty() {
            return ReplInput::InvalidUsage {
                command: "!",
                message: "Usage: ! <shell command>".to_string(),
            };
        }
        return ReplInput::Shell(cmd.to_string());
    }

    if !trimmed.starts_with('/') {
        return ReplInput::Prompt(line.to_string());
    }

    let (raw_cmd, raw_args) = match trimmed.split_once(char::is_whitespace) {
        Some((c, rest)) => (c, rest.trim()),
        None => (trimmed, ""),
    };
    let cmd = raw_cmd.to_ascii_lowercase();

    match cmd.as_str() {
        "/help" => no_args("/help", raw_args, SlashCommand::Help),
        "/about" => no_args("/about", raw_args, SlashCommand::About),
        "/tools" => no_args("/tools", raw_args, SlashCommand::Tools),
        "/sessions" => no_args("/sessions", raw_args, SlashCommand::Sessions),
        "/new" => no_args("/new", raw_args, SlashCommand::New),
        "/save" => no_args("/save", raw_args, SlashCommand::Save),
        "/compact" => no_args("/compact", raw_args, SlashCommand::Compact),
        "/undo" => no_args("/undo", raw_args, SlashCommand::Undo),
        "/cache" => no_args("/cache", raw_args, SlashCommand::Cache),
        "/status" => no_args("/status", raw_args, SlashCommand::Status),
        "/permissions" => no_args("/permissions", raw_args, SlashCommand::Permissions),
        "/clear" => no_args("/clear", raw_args, SlashCommand::Clear),
        "/quit" | "/exit" => no_args("/quit", raw_args, SlashCommand::Quit),
        "/plan" => parse_plan_args(raw_args),
        "/resume" => {
            if raw_args.is_empty() {
                ReplInput::InvalidUsage {
                    command: "/resume",
                    message: "Usage: /resume <session_id|latest> (see /sessions)".to_string(),
                }
            } else if raw_args.split_whitespace().count() > 1 {
                ReplInput::InvalidUsage {
                    command: "/resume",
                    message: "Usage: /resume <session_id|latest>".to_string(),
                }
            } else {
                ReplInput::Command(SlashCommand::Resume(raw_args.to_string()))
            }
        }
        "/model" => parse_model_args(raw_args),
        "/auth" => parse_auth_args(raw_args),
        "/local" => parse_local_args(raw_args),
        "/setup" => parse_setup_args(raw_args),
        _ => {
            let suggestions = suggest_commands(&cmd);
            ReplInput::UnknownCommand {
                name: raw_cmd.to_string(),
                suggestions,
            }
        }
    }
}

fn no_args(command: &'static str, raw_args: &str, parsed: SlashCommand) -> ReplInput {
    if raw_args.is_empty() {
        ReplInput::Command(parsed)
    } else {
        ReplInput::InvalidUsage {
            command,
            message: format!("'{command}' does not take arguments (got '{raw_args}')"),
        }
    }
}

fn parse_plan_args(raw_args: &str) -> ReplInput {
    match raw_args.to_ascii_lowercase().as_str() {
        "" | "on" => ReplInput::Command(SlashCommand::Plan(PlanAction::On)),
        "off" => ReplInput::Command(SlashCommand::Plan(PlanAction::Off)),
        "status" => ReplInput::Command(SlashCommand::Plan(PlanAction::Status)),
        _ => ReplInput::InvalidUsage {
            command: "/plan",
            message: "Usage: /plan [on|off|status]".to_string(),
        },
    }
}

fn parse_model_args(raw_args: &str) -> ReplInput {
    if raw_args.is_empty() {
        return ReplInput::Command(SlashCommand::Model(ModelAction::Show));
    }
    match raw_args.to_ascii_lowercase().as_str() {
        "list" | "presets" => ReplInput::Command(SlashCommand::Model(ModelAction::List)),
        "discover" | "refresh" => ReplInput::Command(SlashCommand::Model(ModelAction::Discover)),
        _ => {
            if raw_args.split_whitespace().count() > 1 {
                ReplInput::InvalidUsage {
                    command: "/model",
                    message: "Usage: /model [list|discover|<id>|<provider>:<id>]".to_string(),
                }
            } else {
                ReplInput::Command(SlashCommand::Model(ModelAction::Select(raw_args.to_string())))
            }
        }
    }
}

fn parse_auth_args(raw_args: &str) -> ReplInput {
    if raw_args.is_empty() {
        return ReplInput::Command(SlashCommand::Auth(AuthAction::Status));
    }
    let parts: Vec<&str> = raw_args.split_whitespace().collect();
    match parts[0].to_ascii_lowercase().as_str() {
        "status" if parts.len() == 1 => ReplInput::Command(SlashCommand::Auth(AuthAction::Status)),
        "login" => {
            let mut provider = None;
            let mut no_browser = false;
            for &arg in &parts[1..] {
                if arg == "--no-browser" {
                    no_browser = true;
                } else if arg.starts_with('-') {
                    return ReplInput::InvalidUsage {
                        command: "/auth",
                        message: format!(
                            "Unknown flag '{arg}'. Usage: /auth login [<provider>] [--no-browser]"
                        ),
                    };
                } else if provider.is_none() {
                    provider = Some(arg.to_string());
                } else {
                    return ReplInput::InvalidUsage {
                        command: "/auth",
                        message: "Usage: /auth login [<provider>] [--no-browser]".to_string(),
                    };
                }
            }
            ReplInput::Command(SlashCommand::Auth(AuthAction::Login {
                provider,
                no_browser,
            }))
        }
        "logout" => {
            if parts.len() != 2 {
                ReplInput::InvalidUsage {
                    command: "/auth",
                    message: "Usage: /auth logout <provider>".to_string(),
                }
            } else {
                ReplInput::Command(SlashCommand::Auth(AuthAction::Logout {
                    provider: parts[1].to_string(),
                }))
            }
        }
        _ => ReplInput::InvalidUsage {
            command: "/auth",
            message: "Usage: /auth [status|login [<provider>] [--no-browser]|logout <provider>]"
                .to_string(),
        },
    }
}

fn parse_local_args(raw_args: &str) -> ReplInput {
    match raw_args.to_ascii_lowercase().as_str() {
        "" | "status" => ReplInput::Command(SlashCommand::Local(LocalTarget::Status)),
        "ollama" => ReplInput::Command(SlashCommand::Local(LocalTarget::Ollama)),
        "llamacpp" | "llama.cpp" | "llama-cpp" | "llama-server" => {
            ReplInput::Command(SlashCommand::Local(LocalTarget::Llamacpp))
        }
        _ => ReplInput::InvalidUsage {
            command: "/local",
            message: "Usage: /local [status|ollama|llamacpp]".to_string(),
        },
    }
}

fn parse_setup_args(raw_args: &str) -> ReplInput {
    match raw_args.to_ascii_lowercase().as_str() {
        "" | "show" | "status" => ReplInput::Command(SlashCommand::Setup(SetupAction::Show)),
        "save" => ReplInput::Command(SlashCommand::Setup(SetupAction::Save)),
        _ => ReplInput::InvalidUsage {
            command: "/setup",
            message: "Usage: /setup [save]".to_string(),
        },
    }
}

/// Suggest up to 3 nearest `/` commands for an unknown command typo using
/// prefix matching and Levenshtein edit distance.
pub fn suggest_commands(unknown: &str) -> Vec<&'static str> {
    let query = unknown.trim().to_ascii_lowercase();
    let query_bare = query.strip_prefix('/').unwrap_or(&query);
    if query_bare.is_empty() {
        return Vec::new();
    }

    let mut candidates: Vec<(&'static str, usize, bool)> = Vec::new();
    for spec in COMMAND_SPECS {
        for &name in std::iter::once(&spec.name).chain(spec.aliases.iter()) {
            let bare = name.strip_prefix('/').unwrap_or(name);
            let is_prefix = bare.starts_with(query_bare) || query_bare.starts_with(bare);
            let dist = levenshtein(query_bare, bare);
            let max_dist = (bare.len().max(query_bare.len()) / 2).clamp(1, 3);
            if is_prefix || dist <= max_dist {
                candidates.push((name, dist, is_prefix));
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(b.0))
    });
    candidates.into_iter().take(3).map(|(n, _, _)| n).collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Format an unknown `/foo` error with nearest-command suggestions.
pub fn format_unknown_command(name: &str, suggestions: &[&str]) -> String {
    if suggestions.is_empty() {
        format!("Unknown command '{name}'. Type /help for available commands.")
    } else if suggestions.len() == 1 {
        format!(
            "Unknown command '{name}'. Did you mean {}? Type /help for available commands.",
            suggestions[0]
        )
    } else {
        format!(
            "Unknown command '{name}'. Did you mean {}? Type /help for available commands.",
            suggestions.join(", ")
        )
    }
}

/// Format the full `/help` listing.
pub fn format_help() -> String {
    let mut out = String::new();
    out.push_str("Cricket CLI Agent - Interactive Mode\n\n");
    out.push_str("Slash commands (all meta-commands require a leading '/'):\n");
    for spec in COMMAND_SPECS {
        let _ = writeln!(out, "  {:<46} {}", spec.usage, spec.summary);
    }
    out.push_str("\nDirect shell & prompts:\n");
    out.push_str("  ! <command>                                    Run a shell command in the project dir\n");
    out.push_str("  <prompt>                                       Send natural language or tool(...) to the agent\n");
    out.push_str("  Ctrl-C                                         Cancel the active turn without exiting\n");
    out.push_str("  Ctrl-D                                         Exit interactive mode\n");
    out
}

/// Execute `/auth` or `cricket auth ...`.
///
/// Designed cleanly for Phase 2 (`src/auth.rs`) to plug in `auth.json` and
/// OpenRouter OAuth 2.0 PKCE without changing the CLI or `/` command contract.
pub fn handle_auth_action(
    action: &AuthAction,
    active_provider: Provider,
    codebase_path: &Path,
    cricket_home: &Path,
    explicit_key: Option<&str>,
) -> Result<String> {
    match action {
        AuthAction::Status => Ok(format_auth_status(
            active_provider,
            codebase_path,
            cricket_home,
            explicit_key,
        )),
        AuthAction::Login {
            provider,
            no_browser,
        } => {
            let target = provider
                .as_deref()
                .map(|p| {
                    CatalogProvider::parse(p).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Unknown provider '{p}'. Expected one of: mistral, openai, openrouter, ollama, llamacpp"
                        )
                    })
                })
                .transpose()?
                .unwrap_or_else(|| CatalogProvider::from_config(active_provider, None));
            Ok(format_auth_login_guidance(target, *no_browser, cricket_home))
        }
        AuthAction::Logout { provider } => {
            let target = CatalogProvider::parse(provider).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unknown provider '{provider}'. Expected one of: mistral, openai, openrouter, ollama, llamacpp"
                )
            })?;
            handle_auth_logout(target, cricket_home)
        }
    }
}

fn format_auth_status(
    active_provider: Provider,
    codebase_path: &Path,
    cricket_home: &Path,
    explicit_key: Option<&str>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Authentication status (active provider: {active_provider}):");
    let _ = writeln!(
        out,
        "  LLM_API_KEY env:        {}",
        if std::env::var("LLM_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .is_some()
        {
            "set"
        } else {
            "not set"
        }
    );

    let auth_json = cricket_home.join("auth.json");
    let _ = writeln!(
        out,
        "  Credential store:       {} ({})",
        auth_json.display(),
        if auth_json.exists() {
            "present"
        } else {
            "not created yet"
        }
    );

    out.push_str("\nProviders:\n");
    for (label, runtime_p, env_var, key_file) in [
        ("mistral", Provider::Mistral, Some("MISTRAL_API_KEY"), Some("key.mistral")),
        ("openai", Provider::Openai, Some("OPENAI_API_KEY"), Some("key.openai")),
        ("openrouter", Provider::Openai, Some("OPENROUTER_API_KEY"), Some("key.openrouter")),
        ("ollama", Provider::Ollama, None, None),
        ("llamacpp", Provider::Openai, None, None),
    ] {
        if matches!(label, "ollama" | "llamacpp") {
            let _ = writeln!(out, "  {:<12} local server (no API key required)", label);
            continue;
        }
        let (_, resolved) = config::resolve_api_key_with_source_in(
            runtime_p,
            explicit_key.map(str::to_string),
            codebase_path,
            cricket_home,
        );
        let provider_env_set = env_var
            .and_then(|v| std::env::var(v).ok())
            .filter(|v| !v.trim().is_empty())
            .is_some();
        let home_specific = key_file
            .map(|f| cricket_home.join(f).is_file())
            .unwrap_or(false);
        let status = if label == "openrouter" {
            if home_specific {
                format!("home file ({})", cricket_home.join("key.openrouter").display())
            } else if provider_env_set {
                "OPENROUTER_API_KEY env set".to_string()
            } else if explicit_key.filter(|k| !k.trim().is_empty()).is_some() {
                "--api-key / LLM_API_KEY".to_string()
            } else {
                "not configured".to_string()
            }
        } else if resolved != config::ApiKeySource::None {
            resolved.to_string()
        } else if provider_env_set {
            format!("{} env set (export LLM_API_KEY or run auth login)", env_var.unwrap_or(""))
        } else {
            "not configured".to_string()
        };
        let _ = writeln!(out, "  {:<12} {}", label, status);
    }

    out.push_str("\nTip: set LLM_API_KEY or save a private 0o600 key file under ");
    let _ = write!(out, "{}/key.<provider>.", cricket_home.display());
    out
}

fn format_auth_login_guidance(
    provider: CatalogProvider,
    no_browser: bool,
    cricket_home: &Path,
) -> String {
    match provider {
        CatalogProvider::Ollama | CatalogProvider::Llamacpp => {
            format!(
                "{} runs locally and does not require API login.\n\
                 Check server status with: cricket local {}",
                provider.display_name(),
                provider.as_str()
            )
        }
        CatalogProvider::OpenRouter => {
            let mode_note = if no_browser {
                " (--no-browser manual code paste)"
            } else {
                " (loopback OAuth callback)"
            };
            format!(
                "OpenRouter OAuth 2.0 PKCE login{mode_note} is scheduled for Phase 2 (src/auth.rs).\n\
                 In the meantime, configure your OpenRouter key via:\n  \
                 export LLM_API_KEY=\"sk-or-...\"\n  \
                 cricket --provider openai --api-url {} --model qwen/qwen3-coder\n\
                 Or store it in a 0o600 file at {}/key.openai.",
                CatalogProvider::OpenRouter.default_api_url(),
                cricket_home.display()
            )
        }
        CatalogProvider::Mistral | CatalogProvider::Openai => {
            let key_path = cricket_home.join(format!("key.{}", provider.as_str()));
            format!(
                "Interactive masked login for {} (~/.cricket/auth.json) is scheduled for Phase 2 (src/auth.rs).\n\
                 Configure credentials now via either:\n  \
                 1. export LLM_API_KEY=\"<your-key>\"\n  \
                 2. install -m 600 /dev/null \"{}\" and write your key there.",
                provider.display_name(),
                key_path.display()
            )
        }
    }
}

fn handle_auth_logout(provider: CatalogProvider, cricket_home: &Path) -> Result<String> {
    if matches!(provider, CatalogProvider::Ollama | CatalogProvider::Llamacpp) {
        return Ok(format!(
            "{} is a local provider and has no stored credentials to remove.",
            provider.display_name()
        ));
    }
    let key_path = cricket_home.join(format!("key.{}", provider.as_str()));
    match std::fs::symlink_metadata(&key_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to remove symlinked key file: {}",
                    key_path.display()
                );
            }
            std::fs::remove_file(&key_path)?;
            Ok(format!(
                "Removed stored key file {}. (If LLM_API_KEY is exported in your shell, unset it separately.)",
                key_path.display()
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(format!(
            "No stored key file found at {} for {}.",
            key_path.display(),
            provider.as_str()
        )),
        Err(e) => Err(e.into()),
    }
}

/// Probe local Ollama and/or `llama-server` instances (for `cricket local` and `/local`).
pub async fn handle_local_action(
    target: LocalTarget,
    ollama_base: &str,
    llamacpp_base: &str,
) -> String {
    match target {
        LocalTarget::Ollama => format_ollama_probe(&catalog::probe_ollama(ollama_base).await),
        LocalTarget::Llamacpp => {
            format_llamacpp_probe(&catalog::probe_llamacpp(llamacpp_base).await)
        }
        LocalTarget::Status => {
            let (ollama, llama) = tokio::join!(
                catalog::probe_ollama(ollama_base),
                catalog::probe_llamacpp(llamacpp_base)
            );
            format!(
                "{}\n\n{}",
                format_ollama_probe(&ollama),
                format_llamacpp_probe(&llama)
            )
        }
    }
}

fn format_ollama_probe(probe: &catalog::OllamaProbe) -> String {
    let mut out = String::new();
    if probe.reachable {
        let _ = writeln!(out, "Ollama: reachable ({})", probe.endpoint);
        if probe.models.is_empty() {
            out.push_str("  Installed models: none (pull one with `ollama pull qwen2.5-coder:7b`)\n");
        } else {
            let _ = writeln!(out, "  Installed models ({}):", probe.models.len());
            for m in probe.models.iter().take(15) {
                if let Some(bytes) = m.size_bytes {
                    let _ = writeln!(
                        out,
                        "    - {} ({:.1} GB)",
                        m.id,
                        bytes as f64 / 1_000_000_000.0
                    );
                } else {
                    let _ = writeln!(out, "    - {}", m.id);
                }
            }
            if let Some(first) = probe.models.first() {
                let _ = write!(
                    out,
                    "  Use now: /model ollama:{}  or  cricket --provider ollama --model {}",
                    first.id, first.id
                );
            }
        }
    } else {
        let _ = writeln!(out, "Ollama: not reachable ({})", probe.endpoint);
        if let Some(ref err) = probe.error {
            log::debug!("Ollama probe error: {err}");
        }
        out.push_str("  Start with `ollama serve` and pull a coding model (e.g. `ollama pull qwen2.5-coder:7b`).");
    }
    out.trim_end().to_string()
}

fn format_llamacpp_probe(probe: &catalog::LlamacppProbe) -> String {
    let mut out = String::new();
    if probe.reachable {
        let health = probe.health.as_deref().unwrap_or("ok");
        let _ = writeln!(
            out,
            "llama.cpp (llama-server): reachable ({}, health: {})",
            probe.endpoint, health
        );
        if let Some(n_ctx) = probe.n_ctx {
            let _ = writeln!(
                out,
                "  Context window (n_ctx): {} tokens (recommended compact threshold: {})",
                n_ctx,
                catalog::auto_compact_threshold(n_ctx)
            );
        }
        if probe.models.is_empty() {
            out.push_str("  Active models: none reported via /v1/models\n");
        } else {
            let _ = writeln!(out, "  Active models ({}):", probe.models.len());
            for m in probe.models.iter().take(10) {
                let _ = writeln!(out, "    - {}", m.id);
            }
            if let Some(first) = probe.models.first() {
                let _ = write!(
                    out,
                    "  Use now: /model llamacpp:{}  or  cricket --provider openai --api-url {}/v1/chat/completions --model {}",
                    first.id, probe.endpoint, first.id
                );
            }
        }
    } else {
        let _ = writeln!(
            out,
            "llama.cpp (llama-server): not reachable ({})",
            probe.endpoint
        );
        if let Some(ref err) = probe.error {
            log::debug!("llama.cpp probe error: {err}");
        }
        out.push_str("  Start with `llama-server -m <model.gguf> --jinja --ctx-size 16384 --port 8080`.");
    }
    out.trim_end().to_string()
}

/// Render `/setup` summary showing active settings, `config.toml` path, and
/// how to save or customize defaults.
pub fn format_setup_summary(
    cfg: &config::Config,
    compact_threshold: usize,
    user_cfg: Option<&UserConfig>,
    config_path: &Path,
    key_search_root: &Path,
    explicit_api_key: Option<&str>,
) -> String {
    let cp = CatalogProvider::from_config(cfg.provider, cfg.api_url.as_deref());
    let mut out = String::new();
    out.push_str("Cricket Setup Summary\n");
    let _ = writeln!(out, "  Config file:       {} ({})", config_path.display(), if config_path.exists() { "exists" } else { "not created yet" });
    let _ = writeln!(out, "  Active provider:   {} ({})", cp.display_name(), cfg.provider);
    let _ = writeln!(out, "  Active model:      {}", cfg.model);
    if let Some(ref light) = cfg.light_model {
        let _ = writeln!(out, "  Light model:       {light}");
    }
    let _ = writeln!(
        out,
        "  API endpoint:      {}",
        config::redact_url_for_debug(&cfg.get_api_url())
    );
    let (_, key_source) = config::resolve_api_key_with_source(
        cfg.provider,
        explicit_api_key.map(str::to_string),
        key_search_root,
    );
    let _ = writeln!(
        out,
        "  API key:           {}",
        if cfg.provider == Provider::Ollama {
            "not required (local)".to_string()
        } else if cfg.api_key.is_some() {
            format!("configured ({key_source})")
        } else {
            "not set".to_string()
        }
    );
    let _ = writeln!(out, "  Compact threshold: {} tokens", compact_threshold);
    if let Some(nc) = cfg.num_ctx {
        let _ = writeln!(out, "  num_ctx:           {} tokens", nc);
    }
    if let Some(uc) = user_cfg {
        if uc != &UserConfig::default() {
            out.push_str("  Saved config.toml: overrides active (precedence: CLI > env > config.toml > defaults)\n");
        }
    }
    out.push_str("\nActions:\n");
    out.push_str("  /setup save        Persist current provider/model/options to config.toml (0o600)\n");
    out.push_str("  /model list        Browse curated presets & hot-swap models\n");
    out.push_str("  /auth status       Inspect API key resolution\n");
    out.push_str("  /local             Detect local Ollama and llama-server instances");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_words_are_never_intercepted_as_commands() {
        for bare in [
            "quit",
            "exit",
            "q",
            "help",
            "?",
            "clear",
            "cls",
            "tools",
            "list-tools",
            "sessions",
            "save",
            "new",
            "compact",
            "undo",
            "cache",
            "plan",
            "plan off",
            "execute",
            "status",
            "model",
        ] {
            assert_eq!(
                parse_repl_input(bare),
                ReplInput::Prompt(bare.to_string()),
                "bare word '{bare}' must be passed through to LLM"
            );
        }
    }

    #[test]
    fn all_slash_commands_parse_cleanly() {
        assert_eq!(parse_repl_input("/help"), ReplInput::Command(SlashCommand::Help));
        assert_eq!(parse_repl_input("/about"), ReplInput::Command(SlashCommand::About));
        assert_eq!(parse_repl_input("/quit"), ReplInput::Command(SlashCommand::Quit));
        assert_eq!(parse_repl_input("/exit"), ReplInput::Command(SlashCommand::Quit));
        assert_eq!(parse_repl_input("/clear"), ReplInput::Command(SlashCommand::Clear));
        assert_eq!(parse_repl_input("/tools"), ReplInput::Command(SlashCommand::Tools));
        assert_eq!(parse_repl_input("/sessions"), ReplInput::Command(SlashCommand::Sessions));
        assert_eq!(parse_repl_input("/new"), ReplInput::Command(SlashCommand::New));
        assert_eq!(parse_repl_input("/save"), ReplInput::Command(SlashCommand::Save));
        assert_eq!(parse_repl_input("/compact"), ReplInput::Command(SlashCommand::Compact));
        assert_eq!(parse_repl_input("/undo"), ReplInput::Command(SlashCommand::Undo));
        assert_eq!(parse_repl_input("/cache"), ReplInput::Command(SlashCommand::Cache));
        assert_eq!(parse_repl_input("/status"), ReplInput::Command(SlashCommand::Status));
        assert_eq!(
            parse_repl_input("/permissions"),
            ReplInput::Command(SlashCommand::Permissions)
        );
        assert_eq!(
            parse_repl_input("/plan"),
            ReplInput::Command(SlashCommand::Plan(PlanAction::On))
        );
        assert_eq!(
            parse_repl_input("/plan on"),
            ReplInput::Command(SlashCommand::Plan(PlanAction::On))
        );
        assert_eq!(
            parse_repl_input("/plan off"),
            ReplInput::Command(SlashCommand::Plan(PlanAction::Off))
        );
        assert_eq!(
            parse_repl_input("/resume abc123"),
            ReplInput::Command(SlashCommand::Resume("abc123".to_string()))
        );
        assert_eq!(
            parse_repl_input("/model"),
            ReplInput::Command(SlashCommand::Model(ModelAction::Show))
        );
        assert_eq!(
            parse_repl_input("/model list"),
            ReplInput::Command(SlashCommand::Model(ModelAction::List))
        );
        assert_eq!(
            parse_repl_input("/model discover"),
            ReplInput::Command(SlashCommand::Model(ModelAction::Discover))
        );
        assert_eq!(
            parse_repl_input("/model devstral-small-latest"),
            ReplInput::Command(SlashCommand::Model(ModelAction::Select(
                "devstral-small-latest".to_string()
            )))
        );
        assert_eq!(
            parse_repl_input("/auth"),
            ReplInput::Command(SlashCommand::Auth(AuthAction::Status))
        );
        assert_eq!(
            parse_repl_input("/auth login openrouter --no-browser"),
            ReplInput::Command(SlashCommand::Auth(AuthAction::Login {
                provider: Some("openrouter".to_string()),
                no_browser: true,
            }))
        );
        assert_eq!(
            parse_repl_input("/auth logout mistral"),
            ReplInput::Command(SlashCommand::Auth(AuthAction::Logout {
                provider: "mistral".to_string(),
            }))
        );
        assert_eq!(
            parse_repl_input("/local"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Status))
        );
        assert_eq!(
            parse_repl_input("/local ollama"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Ollama))
        );
        assert_eq!(
            parse_repl_input("/local llamacpp"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Llamacpp))
        );
        assert_eq!(
            parse_repl_input("/setup"),
            ReplInput::Command(SlashCommand::Setup(SetupAction::Show))
        );
        assert_eq!(
            parse_repl_input("/setup save"),
            ReplInput::Command(SlashCommand::Setup(SetupAction::Save))
        );
    }

    #[test]
    fn unknown_slash_commands_are_rejected_with_nearest_suggestions() {
        let parsed = parse_repl_input("/compct");
        match parsed {
            ReplInput::UnknownCommand { name, suggestions } => {
                assert_eq!(name, "/compct");
                assert!(
                    suggestions.contains(&"/compact"),
                    "expected /compact suggestion, got {:?}",
                    suggestions
                );
            }
            other => panic!("expected UnknownCommand, got {:?}", other),
        }

        let parsed2 = parse_repl_input("/models");
        match parsed2 {
            ReplInput::UnknownCommand { name, suggestions } => {
                assert_eq!(name, "/models");
                assert!(suggestions.contains(&"/model"));
            }
            other => panic!("expected UnknownCommand, got {:?}", other),
        }

        let parsed3 = parse_repl_input("/zzzzzzz");
        match parsed3 {
            ReplInput::UnknownCommand { name, suggestions } => {
                assert_eq!(name, "/zzzzzzz");
                assert!(suggestions.is_empty());
                assert!(format_unknown_command(&name, &suggestions).contains("/help"));
            }
            other => panic!("expected UnknownCommand, got {:?}", other),
        }
    }

    #[test]
    fn bang_prefix_parses_direct_shell_commands() {
        assert_eq!(
            parse_repl_input("! git status"),
            ReplInput::Shell("git status".to_string())
        );
        assert_eq!(
            parse_repl_input("!ls -la"),
            ReplInput::Shell("ls -la".to_string())
        );
        assert!(matches!(
            parse_repl_input("!   "),
            ReplInput::InvalidUsage { command: "!", .. }
        ));
    }

    #[test]
    fn auth_logout_removes_stored_key_and_rejects_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("key.mistral");
        std::fs::write(&key_file, "dummy-secret").unwrap();

        let msg = handle_auth_action(
            &AuthAction::Logout {
                provider: "mistral".to_string(),
            },
            Provider::Mistral,
            dir.path(),
            dir.path(),
            None,
        )
        .unwrap();
        assert!(msg.contains("Removed"));
        assert!(!key_file.exists());

        #[cfg(unix)]
        {
            let target = dir.path().join("other");
            std::fs::write(&target, "keep").unwrap();
            std::os::unix::fs::symlink(&target, &key_file).unwrap();
            let err = handle_auth_action(
                &AuthAction::Logout {
                    provider: "mistral".to_string(),
                },
                Provider::Mistral,
                dir.path(),
                dir.path(),
                None,
            )
            .unwrap_err()
            .to_string();
            assert!(err.contains("symlink"));
            assert!(target.exists());
        }
    }
}
