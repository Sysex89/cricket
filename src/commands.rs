//! Strict `/` interactive command router, nearest-command suggestions,
//! `! <cmd>` user shell parsing, and shared CLI/REPL setup/status handlers.

use anyhow::Result;
use std::fmt::Write as _;
use std::path::Path;

use crate::auth::{self, AuthStore};
use crate::catalog::CatalogProvider;
use crate::config::{self, UserConfig};
use crate::local;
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
        usage: "/auth [status|login [<provider>] [--no-browser]|logout <provider>]",
        summary: "Inspect or manage provider authentication",
    },
    CommandSpec {
        name: "/local",
        aliases: &[],
        usage: "/local [status|ollama|llamacpp|tailscale|add <url>|use <name>|remove <name>]",
        summary: "Probe local & saved GPU endpoints, add remote GPUs, or discover Tailscale peers",
    },
    CommandSpec {
        name: "/setup",
        aliases: &[],
        usage: "/setup [status|save]",
        summary: "Guided provider/auth setup, status, or save config.toml",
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
        usage: "/sessions [search <q>|rename <id|current> <title>|delete <id>]",
        summary: "List, search, rename, or delete saved sessions",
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
        name: "/diff",
        aliases: &[],
        usage: "/diff",
        summary: "View current workspace git diff",
    },
    CommandSpec {
        name: "/copy",
        aliases: &[],
        usage: "/copy [<n>|reply]",
        summary: "Copy latest/Nth code block (or last reply) via OSC 52 clipboard",
    },
    CommandSpec {
        name: "/undo",
        aliases: &[],
        usage: "/undo [preview]",
        summary: "Preview or revert edits made in the last turn",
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalTarget {
    /// Bare `/local` or `cricket local`: concurrent probe + interactive wizard on TTY.
    Wizard,
    /// Explicit `status`: concurrent probe status report only (never prompts).
    Status,
    Ollama,
    Llamacpp,
    /// List online Tailscale peers via `tailscale status --json`.
    Tailscale,
    /// Probe a remote GPU host/URL and save as `[endpoints.<name>]` in `config.toml`.
    Add {
        host: String,
        name: Option<String>,
    },
    /// Switch directly to a saved `[endpoints.<name>]` profile.
    Use(String),
    /// Remove a saved `[endpoints.<name>]` profile (and its stored bearer token).
    Remove(String),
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
    Wizard,
    Show,
    Save,
}

/// Sub-action for `/sessions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionsAction {
    List,
    Search(String),
    Rename {
        target: String,
        /// `None` clears the custom title.
        title: Option<String>,
    },
    Delete(String),
}

/// Target for `/copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyTarget {
    /// Latest code block (falls back to last assistant reply if none).
    LatestCodeOrReply,
    /// 1-indexed from the most recent code block (`1` = latest, `2` = previous).
    CodeBlockFromEnd(usize),
    /// Full last assistant response text.
    LastReply,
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
    Sessions(SessionsAction),
    Resume(String),
    New,
    Save,
    Compact,
    Diff,
    Copy(CopyTarget),
    Undo { preview_only: bool },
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
        "/sessions" => parse_sessions_args(raw_args),
        "/new" => no_args("/new", raw_args, SlashCommand::New),
        "/save" => no_args("/save", raw_args, SlashCommand::Save),
        "/compact" => no_args("/compact", raw_args, SlashCommand::Compact),
        "/diff" => no_args("/diff", raw_args, SlashCommand::Diff),
        "/copy" => parse_copy_args(raw_args),
        "/undo" => parse_undo_args(raw_args),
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
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return ReplInput::Command(SlashCommand::Local(LocalTarget::Wizard));
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    match parts[0].to_ascii_lowercase().as_str() {
        "status" if parts.len() == 1 => {
            ReplInput::Command(SlashCommand::Local(LocalTarget::Status))
        }
        "ollama" if parts.len() == 1 => {
            ReplInput::Command(SlashCommand::Local(LocalTarget::Ollama))
        }
        "llamacpp" | "llama.cpp" | "llama-cpp" | "llama-server" if parts.len() == 1 => {
            ReplInput::Command(SlashCommand::Local(LocalTarget::Llamacpp))
        }
        "tailscale" | "--tailscale" if parts.len() == 1 => {
            ReplInput::Command(SlashCommand::Local(LocalTarget::Tailscale))
        }
        "add" | "connect" => {
            if parts.len() == 2 {
                ReplInput::Command(SlashCommand::Local(LocalTarget::Add {
                    host: parts[1].to_string(),
                    name: None,
                }))
            } else if parts.len() == 3 {
                ReplInput::Command(SlashCommand::Local(LocalTarget::Add {
                    host: parts[1].to_string(),
                    name: Some(parts[2].to_string()),
                }))
            } else {
                ReplInput::InvalidUsage {
                    command: "/local",
                    message: "Usage: /local add <host-or-url> [<name>]".to_string(),
                }
            }
        }
        "use" => {
            if parts.len() == 2 {
                ReplInput::Command(SlashCommand::Local(LocalTarget::Use(parts[1].to_string())))
            } else {
                ReplInput::InvalidUsage {
                    command: "/local",
                    message: "Usage: /local use <endpoint-name>".to_string(),
                }
            }
        }
        "remove" | "rm" | "delete" => {
            if parts.len() == 2 {
                ReplInput::Command(SlashCommand::Local(LocalTarget::Remove(
                    parts[1].to_string(),
                )))
            } else {
                ReplInput::InvalidUsage {
                    command: "/local",
                    message: "Usage: /local remove <endpoint-name>".to_string(),
                }
            }
        }
        _ => ReplInput::InvalidUsage {
            command: "/local",
            message: "Usage: /local [status|ollama|llamacpp|tailscale|add <url> [<name>]|use <name>|remove <name>]"
                .to_string(),
        },
    }
}

fn parse_setup_args(raw_args: &str) -> ReplInput {
    match raw_args.to_ascii_lowercase().as_str() {
        "" | "wizard" => ReplInput::Command(SlashCommand::Setup(SetupAction::Wizard)),
        "show" | "status" => ReplInput::Command(SlashCommand::Setup(SetupAction::Show)),
        "save" => ReplInput::Command(SlashCommand::Setup(SetupAction::Save)),
        _ => ReplInput::InvalidUsage {
            command: "/setup",
            message: "Usage: /setup [status|save]".to_string(),
        },
    }
}

fn parse_sessions_args(raw_args: &str) -> ReplInput {
    if raw_args.is_empty() {
        return ReplInput::Command(SlashCommand::Sessions(SessionsAction::List));
    }
    let (sub, rest) = match raw_args.split_once(char::is_whitespace) {
        Some((s, r)) => (s, r.trim()),
        None => (raw_args, ""),
    };
    match sub.to_ascii_lowercase().as_str() {
        "list" if rest.is_empty() => ReplInput::Command(SlashCommand::Sessions(SessionsAction::List)),
        "search" | "find" => {
            if rest.is_empty() {
                ReplInput::InvalidUsage {
                    command: "/sessions",
                    message: "Usage: /sessions search <query>".to_string(),
                }
            } else {
                ReplInput::Command(SlashCommand::Sessions(SessionsAction::Search(
                    rest.to_string(),
                )))
            }
        }
        "rename" => {
            let Some((target, raw_title)) = rest.split_once(char::is_whitespace) else {
                return ReplInput::InvalidUsage {
                    command: "/sessions",
                    message: "Usage: /sessions rename <id|current> <new title> (use '-' to clear)"
                        .to_string(),
                };
            };
            let title_trimmed = raw_title.trim();
            if title_trimmed.is_empty() {
                return ReplInput::InvalidUsage {
                    command: "/sessions",
                    message: "Usage: /sessions rename <id|current> <new title> (use '-' to clear)"
                        .to_string(),
                };
            }
            let title = if title_trimmed == "-" {
                None
            } else {
                Some(title_trimmed.to_string())
            };
            ReplInput::Command(SlashCommand::Sessions(SessionsAction::Rename {
                target: target.to_string(),
                title,
            }))
        }
        "delete" | "rm" => {
            if rest.is_empty() || rest.split_whitespace().count() > 1 {
                ReplInput::InvalidUsage {
                    command: "/sessions",
                    message: "Usage: /sessions delete <id>".to_string(),
                }
            } else {
                ReplInput::Command(SlashCommand::Sessions(SessionsAction::Delete(
                    rest.to_string(),
                )))
            }
        }
        _ => ReplInput::InvalidUsage {
            command: "/sessions",
            message: "Usage: /sessions [search <query>|rename <id|current> <title>|delete <id>]"
                .to_string(),
        },
    }
}

fn parse_copy_args(raw_args: &str) -> ReplInput {
    if raw_args.is_empty() {
        return ReplInput::Command(SlashCommand::Copy(CopyTarget::LatestCodeOrReply));
    }
    let lower = raw_args.to_ascii_lowercase();
    if matches!(lower.as_str(), "reply" | "last" | "all" | "text") {
        return ReplInput::Command(SlashCommand::Copy(CopyTarget::LastReply));
    }
    if let Ok(n) = raw_args.parse::<usize>() {
        if n >= 1 {
            return ReplInput::Command(SlashCommand::Copy(CopyTarget::CodeBlockFromEnd(n)));
        }
    }
    ReplInput::InvalidUsage {
        command: "/copy",
        message: "Usage: /copy [<n>|reply] (1 = latest code block)".to_string(),
    }
}

fn parse_undo_args(raw_args: &str) -> ReplInput {
    match raw_args.to_ascii_lowercase().as_str() {
        "" => ReplInput::Command(SlashCommand::Undo {
            preview_only: false,
        }),
        "preview" | "--preview" | "diff" => ReplInput::Command(SlashCommand::Undo {
            preview_only: true,
        }),
        _ => ReplInput::InvalidUsage {
            command: "/undo",
            message: "Usage: /undo [preview]".to_string(),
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
pub async fn handle_auth_action(
    action: &AuthAction,
    active_provider: Provider,
    active_api_url: Option<&str>,
    codebase_path: &Path,
    cricket_home: &Path,
    explicit_key: Option<&str>,
    explicit_judge_key: Option<&str>,
) -> Result<String> {
    match action {
        AuthAction::Status => Ok(format_auth_status(
            active_provider,
            active_api_url,
            codebase_path,
            cricket_home,
            explicit_key,
            explicit_judge_key,
        )),
        AuthAction::Login {
            provider,
            no_browser,
        } => {
            let res =
                auth::run_interactive_login(cricket_home, provider.as_deref(), *no_browser).await?;
            log::debug!(
                "Auth login succeeded for provider={} method={} store={}",
                res.provider,
                res.auth_method,
                res.store_path.display()
            );
            Ok(res.summary)
        }
        AuthAction::Logout { provider } => {
            auth::logout_provider(cricket_home, provider, codebase_path)
        }
    }
}

pub(crate) fn format_auth_status(
    active_provider: Provider,
    active_api_url: Option<&str>,
    codebase_path: &Path,
    cricket_home: &Path,
    explicit_key: Option<&str>,
    explicit_judge_key: Option<&str>,
) -> String {
    format_auth_status_with_env(
        active_provider,
        active_api_url,
        codebase_path,
        cricket_home,
        explicit_key,
        explicit_judge_key,
        |var| std::env::var(var).ok(),
    )
}

pub(crate) fn format_auth_status_with_env<F>(
    active_provider: Provider,
    active_api_url: Option<&str>,
    codebase_path: &Path,
    cricket_home: &Path,
    explicit_key: Option<&str>,
    explicit_judge_key: Option<&str>,
    env_lookup: F,
) -> String
where
    F: Fn(&str) -> Option<String>,
{
    let active_cp = CatalogProvider::from_config(active_provider, active_api_url);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Authentication status (active provider: {} / {}):",
        active_cp.as_str(),
        active_cp.display_name()
    );

    let llm_env_status = match env_lookup("LLM_API_KEY")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
    {
        Some(v) => format!("set ({})", auth::mask_key_preview(&v)),
        None => "not set".to_string(),
    };
    let _ = writeln!(out, "  LLM_API_KEY env:        {llm_env_status}");

    let auth_json = auth::auth_store_path_in(cricket_home);
    let loaded_store = AuthStore::load_from(cricket_home);
    match &loaded_store {
        Ok(store) => {
            let state = if auth_json.exists() {
                format!("present ({} stored)", store.providers.len())
            } else {
                "not created yet".to_string()
            };
            let _ = writeln!(out, "  Credential store:       {} ({state})", auth_json.display());
        }
        Err(e) => {
            let _ = writeln!(
                out,
                "  Credential store:       {} (error: {e})",
                auth_json.display()
            );
        }
    }

    let store_ref = loaded_store.as_ref().ok();

    let mut provider_order: Vec<String> = vec![
        "mistral".to_string(),
        "openrouter".to_string(),
        "openai".to_string(),
        "jev".to_string(),
        "ollama".to_string(),
        "llamacpp".to_string(),
    ];
    if let Some(store) = store_ref {
        for key in store.providers.keys() {
            let normalized = auth::normalize_provider_key(key).unwrap_or_else(|_| key.clone());
            if !provider_order.iter().any(|p| p == &normalized) {
                provider_order.push(normalized);
            }
        }
    }

    out.push_str("\nProviders:\n");
    for label in &provider_order {
        if matches!(label.as_str(), "ollama" | "llamacpp") {
            let _ = writeln!(out, "  {:<12} local server (no API key required)", label);
            continue;
        }

        let explicit = if label == "jev" {
            explicit_judge_key.map(str::to_string)
        } else if label == active_cp.as_str() {
            explicit_key.map(str::to_string)
        } else {
            None
        };

        let (key_opt, source) = if let Some(ep_name) = label.strip_prefix("endpoint.") {
            // Named self-hosted endpoints never fall back to cloud LLM_API_KEY
            // or legacy `key` files; resolve strictly via endpoint precedence.
            config::resolve_endpoint_api_key_with_source(ep_name, explicit, cricket_home)
        } else {
            config::resolve_provider_api_key_with_source_env(
                label,
                explicit,
                codebase_path,
                cricket_home,
                &env_lookup,
            )
        };

        let stored_entry = store_ref.and_then(|s| s.get(label)).map(|(_, c)| c);

        let status = match (key_opt, source) {
            (Some(key), config::ApiKeySource::AuthStore { .. }) => {
                let preview = auth::mask_key_preview(&key);
                let method = stored_entry
                    .map(|c| c.auth_method.to_string())
                    .unwrap_or_else(|| "api_key".to_string());
                format!("auth.json ({method}, {preview})")
            }
            (Some(key), src) => {
                let preview = auth::mask_key_preview(&key);
                if stored_entry.is_some() {
                    format!("{src} ({preview}) [overrides auth.json]")
                } else {
                    format!("{src} ({preview})")
                }
            }
            (None, _) => "not configured".to_string(),
        };
        let _ = writeln!(out, "  {:<12} {}", label, status);
    }

    out.push_str(
        "\nPrecedence: --api-key > env (LLM_API_KEY / provider env) > auth.json > legacy key.<provider> / key\n\
         Commands:   cricket auth login [<provider>] [--no-browser]  |  cricket auth logout <provider>",
    );
    out
}

/// Result of probing local Ollama, `llama-server`, and saved `[endpoints.*]`
/// runtimes for `cricket local` or `/local`.
pub struct LocalProbeOutcome {
    pub report: String,
    pub ollama: Option<local::OllamaProbe>,
    pub llamacpp: Option<local::LlamacppProbe>,
    pub endpoints: Vec<crate::endpoints::SavedEndpointProbe>,
}

/// Probe local Ollama, `llama-server`, and saved `[endpoints.*]` instances
/// concurrently (for `cricket local` and `/local`).
pub async fn probe_local_target(
    target: &LocalTarget,
    ollama_base: &str,
    llamacpp_base: &str,
    requested_num_ctx: usize,
) -> LocalProbeOutcome {
    match target {
        LocalTarget::Ollama => {
            let ollama = local::probe_ollama(ollama_base, None).await;
            let report = local::format_ollama_probe(&ollama, requested_num_ctx);
            LocalProbeOutcome {
                report,
                ollama: Some(ollama),
                llamacpp: None,
                endpoints: Vec::new(),
            }
        }
        LocalTarget::Llamacpp => {
            let llamacpp = local::probe_llamacpp(llamacpp_base, None).await;
            let report = local::format_llamacpp_probe(&llamacpp);
            LocalProbeOutcome {
                report,
                ollama: None,
                llamacpp: Some(llamacpp),
                endpoints: Vec::new(),
            }
        }
        LocalTarget::Tailscale => match crate::endpoints::discover_tailscale_peers().await {
            Ok(peers) => LocalProbeOutcome {
                report: crate::endpoints::format_tailscale_peers(&peers),
                ollama: None,
                llamacpp: None,
                endpoints: Vec::new(),
            },
            Err(e) => LocalProbeOutcome {
                report: format!("Tailscale peer discovery unavailable: {e}"),
                ollama: None,
                llamacpp: None,
                endpoints: Vec::new(),
            },
        },
        LocalTarget::Wizard | LocalTarget::Status => {
            let saved_endpoints = config::load_user_config()
                .map(|c| c.endpoints)
                .unwrap_or_default();
            let home = crate::session::cricket_home();
            let (discovery, endpoint_probes) = tokio::join!(
                local::probe_all_local(ollama_base, llamacpp_base),
                crate::endpoints::probe_saved_endpoints(
                    &saved_endpoints,
                    &home,
                    crate::endpoints::DEFAULT_PROBE_TIMEOUT_SECS,
                )
            );
            let mut report = local::format_local_status(&discovery, requested_num_ctx);
            let ep_section = crate::endpoints::format_saved_endpoints_status(&endpoint_probes);
            if !ep_section.is_empty() {
                report.push_str("\n\n");
                report.push_str(&ep_section);
            }
            LocalProbeOutcome {
                report,
                ollama: Some(discovery.ollama),
                llamacpp: Some(discovery.llamacpp),
                endpoints: endpoint_probes,
            }
        }
        LocalTarget::Add { .. } | LocalTarget::Use(_) | LocalTarget::Remove(_) => {
            LocalProbeOutcome {
                report: String::new(),
                ollama: None,
                llamacpp: None,
                endpoints: Vec::new(),
            }
        }
    }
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
    active_endpoint: Option<&str>,
) -> String {
    format_setup_summary_in(
        cfg,
        compact_threshold,
        user_cfg,
        config_path,
        key_search_root,
        &crate::session::cricket_home(),
        explicit_api_key,
        active_endpoint,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_setup_summary_in(
    cfg: &config::Config,
    compact_threshold: usize,
    user_cfg: Option<&UserConfig>,
    config_path: &Path,
    key_search_root: &Path,
    cricket_home: &Path,
    explicit_api_key: Option<&str>,
    active_endpoint: Option<&str>,
) -> String {
    let cp = CatalogProvider::from_config(cfg.provider, cfg.api_url.as_deref());
    let mut out = String::new();
    out.push_str("Cricket Setup Summary\n");
    let _ = writeln!(
        out,
        "  Config file:       {} ({})",
        config_path.display(),
        if config_path.exists() {
            "exists"
        } else {
            "not created yet"
        }
    );
    if let Some(ep) = active_endpoint {
        let _ = writeln!(out, "  Active endpoint:   {ep}");
    }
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
    let (_, key_source) = if let Some(ep) = active_endpoint {
        config::resolve_endpoint_api_key_with_source(
            ep,
            explicit_api_key.map(str::to_string),
            cricket_home,
        )
    } else {
        config::resolve_provider_api_key_with_source(
            cp.as_str(),
            explicit_api_key.map(str::to_string),
            key_search_root,
            cricket_home,
        )
    };
    let _ = writeln!(
        out,
        "  API key:           {}",
        if cfg.api_key.is_some() {
            format!("configured ({key_source})")
        } else if matches!(cfg.provider, Provider::Ollama | Provider::Llamacpp) {
            "not required (local)".to_string()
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
            out.push_str("  Saved config.toml: overrides active (precedence: CLI > endpoint > env > config.toml > defaults)\n");
        }
    }
    out.push_str("\nActions:\n");
    out.push_str("  /setup             Guided provider/auth & config.toml setup wizard\n");
    out.push_str("  /setup save        Persist current provider/model/options to config.toml (0o600)\n");
    out.push_str("  /auth login        Log in with OpenRouter OAuth PKCE or masked API key paste\n");
    out.push_str("  /auth status       Inspect API key resolution\n");
    out.push_str("  /model list        Browse curated presets & hot-swap models\n");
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
        assert_eq!(
            parse_repl_input("/sessions"),
            ReplInput::Command(SlashCommand::Sessions(SessionsAction::List))
        );
        assert_eq!(
            parse_repl_input("/sessions search parser"),
            ReplInput::Command(SlashCommand::Sessions(SessionsAction::Search(
                "parser".to_string()
            )))
        );
        assert_eq!(
            parse_repl_input("/sessions rename current Fix parser bug"),
            ReplInput::Command(SlashCommand::Sessions(SessionsAction::Rename {
                target: "current".to_string(),
                title: Some("Fix parser bug".to_string()),
            }))
        );
        assert_eq!(
            parse_repl_input("/sessions rename abc123 -"),
            ReplInput::Command(SlashCommand::Sessions(SessionsAction::Rename {
                target: "abc123".to_string(),
                title: None,
            }))
        );
        assert_eq!(
            parse_repl_input("/sessions delete abc123"),
            ReplInput::Command(SlashCommand::Sessions(SessionsAction::Delete(
                "abc123".to_string()
            )))
        );
        assert_eq!(parse_repl_input("/new"), ReplInput::Command(SlashCommand::New));
        assert_eq!(parse_repl_input("/save"), ReplInput::Command(SlashCommand::Save));
        assert_eq!(parse_repl_input("/compact"), ReplInput::Command(SlashCommand::Compact));
        assert_eq!(parse_repl_input("/diff"), ReplInput::Command(SlashCommand::Diff));
        assert_eq!(
            parse_repl_input("/copy"),
            ReplInput::Command(SlashCommand::Copy(CopyTarget::LatestCodeOrReply))
        );
        assert_eq!(
            parse_repl_input("/copy 2"),
            ReplInput::Command(SlashCommand::Copy(CopyTarget::CodeBlockFromEnd(2)))
        );
        assert_eq!(
            parse_repl_input("/copy reply"),
            ReplInput::Command(SlashCommand::Copy(CopyTarget::LastReply))
        );
        assert_eq!(
            parse_repl_input("/undo"),
            ReplInput::Command(SlashCommand::Undo {
                preview_only: false
            })
        );
        assert_eq!(
            parse_repl_input("/undo preview"),
            ReplInput::Command(SlashCommand::Undo { preview_only: true })
        );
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
            ReplInput::Command(SlashCommand::Local(LocalTarget::Wizard))
        );
        assert_eq!(
            parse_repl_input("/local status"),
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
            parse_repl_input("/local tailscale"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Tailscale))
        );
        assert_eq!(
            parse_repl_input("/local add https://winpc-ts.tailnet.ts.net"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Add {
                host: "https://winpc-ts.tailnet.ts.net".to_string(),
                name: None,
            }))
        );
        assert_eq!(
            parse_repl_input("/local add winpc-ts home-gpu"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Add {
                host: "winpc-ts".to_string(),
                name: Some("home-gpu".to_string()),
            }))
        );
        assert_eq!(
            parse_repl_input("/local use home-gpu"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Use("home-gpu".to_string())))
        );
        assert_eq!(
            parse_repl_input("/local remove home-gpu"),
            ReplInput::Command(SlashCommand::Local(LocalTarget::Remove(
                "home-gpu".to_string()
            )))
        );
        assert_eq!(
            parse_repl_input("/setup"),
            ReplInput::Command(SlashCommand::Setup(SetupAction::Wizard))
        );
        assert_eq!(
            parse_repl_input("/setup status"),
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

    #[tokio::test]
    async fn auth_logout_removes_provider_from_auth_json_and_rejects_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let secret = "sk-mistral-logout-test-778899";
        let mut store = AuthStore::default();
        store
            .set_credential("mistral", secret.to_string(), auth::AuthMethod::ApiKey, None)
            .unwrap();
        store.save_in(dir.path()).unwrap();

        let msg = handle_auth_action(
            &AuthAction::Logout {
                provider: "mistral".to_string(),
            },
            Provider::Mistral,
            None,
            dir.path(),
            dir.path(),
            None,
            None,
        )
        .await
        .unwrap();
        assert!(msg.contains("Removed 'mistral'"), "{msg}");
        assert!(!msg.contains(secret), "logout output must never leak secret");
        assert!(AuthStore::load_from(dir.path()).unwrap().get("mistral").is_none());

        #[cfg(unix)]
        {
            std::fs::remove_file(dir.path().join("auth.json")).unwrap();
            let target = dir.path().join("other.json");
            std::fs::write(&target, r#"{"version":1,"providers":{}}"#).unwrap();
            std::os::unix::fs::symlink(&target, dir.path().join("auth.json")).unwrap();
            let err = handle_auth_action(
                &AuthAction::Logout {
                    provider: "mistral".to_string(),
                },
                Provider::Mistral,
                None,
                dir.path(),
                dir.path(),
                None,
                None,
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.contains("symlink"), "{err}");
            assert!(target.exists());
        }

        crate::security::unregister_secret(secret);
    }

    #[test]
    fn auth_status_shows_sources_masked_and_never_leaks_raw_keys() {
        let dir = tempfile::tempdir().unwrap();
        let or_secret = "sk-or-v1-secret-openrouter-token-123456";
        let env_secret = "sk-mistral-env-secret-token-987654";
        let legacy_secret = "sk-openai-legacy-secret-token-555555";

        let mut store = AuthStore::default();
        store
            .set_credential(
                "openrouter",
                or_secret.to_string(),
                auth::AuthMethod::OauthPkce,
                None,
            )
            .unwrap();
        store
            .set_credential(
                "deepseek",
                "sk-deepseek-custom-token-444444".to_string(),
                auth::AuthMethod::ApiKey,
                Some("https://api.deepseek.com/v1".to_string()),
            )
            .unwrap();
        store.save_in(dir.path()).unwrap();
        std::fs::write(dir.path().join("key.openai"), legacy_secret).unwrap();

        let status = format_auth_status_with_env(
            Provider::Mistral,
            None,
            dir.path(),
            dir.path(),
            None,
            None,
            |var| match var {
                "MISTRAL_API_KEY" => Some(env_secret.to_string()),
                _ => None,
            },
        );

        assert!(status.contains("oauth_pkce"), "{status}");
        assert!(status.contains("MISTRAL_API_KEY"), "{status}");
        assert!(status.contains("key.openai"), "{status}");
        assert!(status.contains("deepseek"), "{status}");
        assert!(status.contains("sk-o...3456"), "{status}");
        assert!(!status.contains(or_secret), "raw OpenRouter key leaked");
        assert!(!status.contains(env_secret), "raw Mistral env key leaked");
        assert!(!status.contains(legacy_secret), "raw OpenAI legacy key leaked");
        assert!(
            !status.contains("sk-deepseek-custom-token-444444"),
            "raw custom key leaked"
        );

        crate::security::unregister_secret(or_secret);
        crate::security::unregister_secret(env_secret);
        crate::security::unregister_secret(legacy_secret);
        crate::security::unregister_secret("sk-deepseek-custom-token-444444");
    }

    #[test]
    fn auth_status_and_setup_summary_never_misreport_cloud_keys_for_endpoints() {
        let dir = tempfile::tempdir().unwrap();
        let cloud_env_secret = "sk-cloud-llm-env-token-112233";
        let legacy_secret = "sk-legacy-generic-key-445566";
        let ep_secret = "ep-gpu-bearer-token-998877";

        let mut store = AuthStore::default();
        store
            .set_credential(
                "endpoint.home-gpu",
                ep_secret.to_string(),
                auth::AuthMethod::ApiKey,
                None,
            )
            .unwrap();
        store.save_in(dir.path()).unwrap();
        std::fs::write(dir.path().join("key"), legacy_secret).unwrap();

        // /auth status: endpoint.home-gpu must report auth.json, NOT LLM_API_KEY
        // and NOT legacy `key` file even when LLM_API_KEY is set.
        let status = format_auth_status_with_env(
            Provider::Openai,
            Some("https://gpu.ts.net/v1/chat/completions"),
            dir.path(),
            dir.path(),
            None,
            None,
            |var| match var {
                "LLM_API_KEY" => Some(cloud_env_secret.to_string()),
                _ => None,
            },
        );
        let ep_line = status
            .lines()
            .find(|l| l.contains("endpoint.home-gpu"))
            .unwrap_or_else(|| panic!("missing endpoint.home-gpu line in:\n{status}"));
        assert!(
            ep_line.contains("auth.json (api_key, ep-g...8877)"),
            "endpoint line misreported source: {ep_line}"
        );
        assert!(
            !ep_line.contains("LLM_API_KEY"),
            "endpoint line leaked LLM_API_KEY: {ep_line}"
        );
        assert!(
            !ep_line.contains("overrides auth.json"),
            "endpoint line claimed env override: {ep_line}"
        );
        assert!(!status.contains(ep_secret));
        assert!(!status.contains(cloud_env_secret));

        // /setup summary for an active `-e home-gpu` session resolves via
        // endpoint.home-gpu in auth.json, never cloud legacy `key` or LLM_API_KEY.
        let cfg = config::Config {
            codebase_path: dir.path().to_path_buf(),
            provider: Provider::Openai,
            model: "qwen3-coder-30b".to_string(),
            api_key: Some(ep_secret.to_string()),
            api_url: Some("https://gpu.ts.net/v1/chat/completions".to_string()),
            ..Default::default()
        };
        let summary = format_setup_summary_in(
            &cfg,
            16_000,
            None,
            &dir.path().join("config.toml"),
            dir.path(),
            dir.path(),
            None,
            Some("home-gpu"),
        );
        assert!(summary.contains("Active endpoint:   home-gpu"), "{summary}");
        assert!(
            summary.contains("auth.json [endpoint.home-gpu]"),
            "expected endpoint auth.json source, got:\n{summary}"
        );
        assert!(
            !summary.contains("LLM_API_KEY") && !summary.contains("project file"),
            "setup summary leaked cloud key source:\n{summary}"
        );

        // /setup summary for an unauthenticated `-e other-gpu` (provider=openai)
        // must report "not set", not the legacy `key` file in dir.
        let unauth_cfg = config::Config {
            codebase_path: dir.path().to_path_buf(),
            provider: Provider::Openai,
            model: "qwen3-coder-30b".to_string(),
            api_key: None,
            api_url: Some("https://other.ts.net/v1/chat/completions".to_string()),
            ..Default::default()
        };
        let unauth_summary = format_setup_summary_in(
            &unauth_cfg,
            16_000,
            None,
            &dir.path().join("config.toml"),
            dir.path(),
            dir.path(),
            None,
            Some("other-gpu"),
        );
        assert!(unauth_summary.contains("API key:           not set"), "{unauth_summary}");

        crate::security::unregister_secret(cloud_env_secret);
        crate::security::unregister_secret(legacy_secret);
        crate::security::unregister_secret(ep_secret);
    }
}
