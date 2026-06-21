use anyhow::{Context, Result};
use log::{debug, info};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

use crate::config::Config;
use crate::llm::providers::LLMProvider;
use crate::llm::{Conversation, Message, RequestBuilder, StdoutSink, ToolCall, ToolChoice, Usage};
use crate::router::{ModelRouter, TaskKind};
use crate::session::{self, Session};
use crate::tools::parse_tool_call;
use crate::tools::ToolRegistry;

/// Tools advertised to the model. Kept deliberately small so cheaper
/// open-weights models stay focused and we spend fewer prompt tokens. Other
/// registered tools remain callable if the model names them explicitly.
const ADVERTISED_TOOLS: &[&str] = &[
    "read_file",
    "edit_file",
    "write_file",
    "list_files",
    "delete_file",
    "search_docs",
    "grep",
    "bash",
    "smoke_run",
    "git",
];

/// System prompt for the optional reprompt step. Deliberately *scope-preserving*:
/// it sharpens a terse request without inflating it into a bigger project (which,
/// empirically, is what an unconstrained "expand into a detailed spec" does).
const REPROMPT_SYSTEM: &str = "You rewrite a user's coding request into one precise \
task statement for a coding agent. Rules: PRESERVE the original scope — do NOT add \
features, files, libraries, configuration, or complexity the user did not ask for, and \
prefer the smallest solution that satisfies the request. Resolve obvious ambiguity with \
minimal, conventional defaults and state them briefly. Give a few concrete, testable \
acceptance criteria. End with 'Verify it runs before finishing.' Output ONLY the \
rewritten task statement — no preamble, no code, no markdown headings. Keep it to a \
short paragraph.";

/// Appended to the system prompt when the shell is available, nudging the model
/// to verify that code actually runs rather than merely compiles.
const SMOKE_RUN_HINT: &str = "\n\nAfter writing or editing code that can run, \
smoke_run it (e.g. smoke_run with command \"python3 <file>\") to catch runtime and \
startup errors. Compiling or importing is not enough — a program can compile and \
still crash the moment it runs.";

/// Builds the personal-docs hint appended to the system prompt, pointing the
/// agent at the user's `~/.cricket/docs` notes so it greps them for conventions
/// and snippets. Returns `None` (so nothing is appended) when the directory is
/// missing or empty — mentioning a path the agent then fails to grep is worse
/// than staying silent. Callers also suppress it under `--confine`, where the
/// docs live outside the confined root and can't be reached anyway.
fn docs_hint() -> Option<String> {
    docs_hint_for(&crate::session::docs_dir())
}

/// Whether the docs dir exists and holds at least one non-hidden entry. Gates
/// both the docs hint and advertising the `search_docs` tool.
fn docs_available() -> bool {
    let dir = crate::session::docs_dir();
    std::fs::read_dir(&dir)
        .map(|rd| {
            rd.flatten()
                .any(|e| !e.file_name().to_string_lossy().starts_with('.'))
        })
        .unwrap_or(false)
}

/// Pure core of [`docs_hint`], parameterized on the directory so it can be
/// tested without touching `CRICKET_HOME`.
///
/// The hint lists the directory's top-level entries verbatim. Grounding it this
/// way matters for cheap models: an abstract "grep your docs" is easily ignored,
/// but seeing `sdl3/, godot4.7/` listed exactly when asked about SDL or Godot
/// gives the model a concrete target. We also explicitly forbid the failure mode
/// observed in practice (searching the system / regenerating docs instead).
fn docs_hint_for(dir: &std::path::Path) -> Option<String> {
    /// Cap on entries listed so a large docs dir can't dominate the prompt.
    const MAX_ENTRIES: usize = 30;

    let mut entries: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                return None;
            }
            let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            Some(if is_dir { format!("{}/", name) } else { name })
        })
        .collect();
    if entries.is_empty() {
        return None;
    }
    entries.sort();

    let shown = entries.len().min(MAX_ENTRIES);
    let mut listing = entries[..shown].join(", ");
    if entries.len() > shown {
        listing.push_str(&format!(", … (+{} more)", entries.len() - shown));
    }

    Some(format!(
        "\n\nThe user vendors reference docs locally in {dir} (currently: {listing}). \
         When a request mentions a library, framework, API, or \"documentation\" (e.g. \
         SDL, Godot), use the search_docs tool FIRST to answer it. Do NOT search the \
         system (no `find /usr`, no regenerating docs), do NOT fetch the web, and do \
         NOT fall back on training knowledge until search_docs comes up empty.",
        dir = dir.display(),
        listing = listing,
    ))
}

/// Appended to the system prompt while in plan mode.
const PLAN_MODE_SUFFIX: &str = "\n\nPLAN MODE (read-only): Investigate the \
codebase using only read-only tools (read_file, list_files, grep, git status/\
diff/log). Do NOT modify files or run shell commands. When you understand the \
task, respond with a concise, numbered implementation plan and stop. The user \
will review the plan before anything is executed.";

/// The main agent that orchestrates tool usage and LLM interaction
pub struct Agent {
    config: Config,
    tool_registry: ToolRegistry,
    llm_provider: Arc<dyn LLMProvider + Send + Sync>,
    conversation: Conversation,
    /// Max LLM<->tool round trips per user turn before giving up
    max_iterations: usize,
    /// Skip the approval prompt for destructive tools (non-interactive use)
    auto_approve: bool,
    /// Stream assistant text to stdout as it arrives
    stream: bool,
    /// Cumulative token usage across the session
    total_usage: Usage,
    /// The session this agent is recording into
    session: Session,
    /// Persist the session to disk after each turn
    auto_save: bool,
    /// Summarize older history once it grows past `compact_threshold` tokens
    compact_enabled: bool,
    /// Estimated-token threshold that triggers compaction
    compact_threshold: usize,
    /// Number of most-recent messages kept verbatim during compaction
    keep_recent: usize,
    /// Read-only planning mode: destructive tools are blocked
    plan_mode: bool,
    /// Force a tool call on the first model turn of each request. Stops cheap
    /// models from hedging ("which project do you mean?") instead of inspecting
    /// the codebase they already have access to.
    force_first_tool: bool,
    /// Confine all tool file access to `config.codebase_path`. Paths resolving
    /// outside it are rejected; bash/git default their cwd to it.
    confine: bool,
    /// Whether the `bash` and freeform `git` tools are usable this session.
    allow_shell: bool,
    /// Rewrite a terse first request into a tighter, scope-preserving task
    /// statement before the agent acts on it.
    reprompt: bool,
    /// Routes tasks to models (main vs. light)
    router: ModelRouter,
}

impl Agent {
    /// Create a new agent
    pub fn new(config: Config, llm_provider: Arc<dyn LLMProvider>) -> Result<Self> {
        let mut tool_registry = ToolRegistry::new();
        Self::register_default_tools(&mut tool_registry);

        let session = Session::new(&config.model);
        let router = ModelRouter::new(
            config.provider,
            config.model.clone(),
            config.light_model.clone(),
        );

        Ok(Agent {
            config: config.clone(),
            tool_registry,
            llm_provider,
            conversation: Conversation::new(200),
            max_iterations: 10,
            auto_approve: false,
            stream: false,
            total_usage: Usage::default(),
            session,
            auto_save: true,
            compact_enabled: true,
            compact_threshold: 6000,
            keep_recent: 8,
            plan_mode: false,
            force_first_tool: true,
            confine: false,
            allow_shell: true,
            reprompt: false,
            router,
        })
    }

    /// Get the agent's configuration
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Set the maximum number of tool iterations per user turn
    pub fn set_max_iterations(&mut self, max: usize) {
        self.max_iterations = max.max(1);
    }

    /// Auto-approve destructive tool calls without prompting
    pub fn set_auto_approve(&mut self, auto: bool) {
        self.auto_approve = auto;
    }

    /// Stream assistant text to stdout as it is generated
    pub fn set_stream(&mut self, stream: bool) {
        self.stream = stream;
    }

    /// Persist the session to disk after each turn
    pub fn set_auto_save(&mut self, auto_save: bool) {
        self.auto_save = auto_save;
    }

    /// Enable/disable automatic history compaction
    pub fn set_compaction(&mut self, enabled: bool) {
        self.compact_enabled = enabled;
    }

    /// Enter/leave read-only plan mode
    pub fn set_plan_mode(&mut self, enabled: bool) {
        self.plan_mode = enabled;
    }

    /// Force a tool call on the first model turn of each request.
    pub fn set_force_first_tool(&mut self, enabled: bool) {
        self.force_first_tool = enabled;
    }

    /// Confine all tool file access to the codebase directory.
    pub fn set_confine(&mut self, enabled: bool) {
        self.confine = enabled;
    }

    /// Allow or forbid the `bash` and freeform `git` tools.
    pub fn set_allow_shell(&mut self, allow: bool) {
        self.allow_shell = allow;
    }

    /// Rewrite a terse first request into a tighter task statement before acting.
    pub fn set_reprompt(&mut self, enabled: bool) {
        self.reprompt = enabled;
    }

    /// Tools advertised to the model this session, dropping the shell and
    /// freeform git when they are disabled so the model doesn't try to use them.
    fn advertised_tools(&self) -> Vec<&'static str> {
        ADVERTISED_TOOLS
            .iter()
            .copied()
            .filter(|t| self.allow_shell || (*t != "bash" && *t != "git" && *t != "smoke_run"))
            // Only offer search_docs when there's actually something to search and
            // we can reach it: under --confine the docs live outside the root.
            .filter(|t| *t != "search_docs" || (!self.confine && docs_available()))
            .collect()
    }

    /// Whether the agent is currently in plan mode
    pub fn plan_mode(&self) -> bool {
        self.plan_mode
    }

    /// The id of the current session
    pub fn session_id(&self) -> &str {
        &self.session.id
    }

    /// Resume a previously saved session, loading its messages.
    pub fn resume(&mut self, session: Session) {
        self.conversation.set_messages(session.messages.clone());
        self.session = session;
    }

    /// Start a fresh session, clearing history.
    pub fn new_session(&mut self) {
        self.conversation.clear();
        self.session = Session::new(&self.config.model);
    }

    /// Force-save the current session regardless of the auto-save setting.
    pub fn save_session(&mut self) -> Result<std::path::PathBuf> {
        self.sync_session();
        self.session.save()
    }

    /// Copy the live conversation into the session record.
    fn sync_session(&mut self) {
        self.session.messages = self.conversation.get_messages();
        self.session.updated_at = session::now_secs();
    }

    /// Persist after a turn if auto-save is on (failures are logged, not fatal).
    fn persist(&mut self) {
        if !self.auto_save {
            return;
        }
        self.sync_session();
        if let Err(e) = self.session.save() {
            log::warn!("Failed to save session: {}", e);
        }
    }

    /// List all available tools
    pub fn list_tools(&self) -> Vec<(String, String)> {
        let mut tools = self.tool_registry.list_tools();
        tools.sort_by(|a, b| a.0.cmp(&b.0));
        tools
    }

    /// Execute a command. An explicit `tool(args)` call is run directly as a
    /// convenience; anything else is handed to the agent loop.
    pub async fn execute_command(&mut self, input: &str) -> Result<String> {
        if let Some((tool_name, args)) = parse_tool_call(input) {
            if self.tool_registry.get(&tool_name).is_some() {
                debug!("Direct tool call: {} with args {:?}", tool_name, args);
                if self.plan_mode && self.tool_registry.is_destructive(&tool_name) {
                    return Ok(format!(
                        "Blocked: '{}' is not allowed in plan mode (read-only).",
                        tool_name
                    ));
                }
                if self.tool_registry.is_destructive(&tool_name) && !self.approve(&tool_name, &args) {
                    return Ok(format!("Skipped: user declined to run {}.", tool_name));
                }
                return self.invoke_tool(&tool_name, args).await;
            }
        }

        self.run_turn(input).await
    }

    /// Run one user turn and persist the session afterward.
    pub async fn run_turn(&mut self, input: &str) -> Result<String> {
        let result = self.run_turn_inner(input).await;
        self.persist();
        result
    }

    /// Run one user turn through the agent loop: call the model, execute any
    /// tools it requests, feed the results back, and repeat until it produces a
    /// final answer or we hit the iteration cap.
    async fn run_turn_inner(&mut self, input: &str) -> Result<String> {
        // Optionally sharpen a terse first request before acting on it. Only on
        // the first turn ("in the beginning") and never destructively — it's one
        // text-only model call that rewrites the request.
        let input_owned: String = if self.reprompt && self.conversation.get_messages().is_empty() {
            match self.reprompt_request(input).await {
                Ok(r) if !r.trim().is_empty() => {
                    let r = r.trim().to_string();
                    println!("\n── reprompt ──────────────────────────────");
                    println!("{}", r);
                    println!("──────────────────────────────────────────\n");
                    r
                }
                Ok(_) => input.to_string(),
                Err(e) => {
                    log::warn!("Reprompt skipped: {}", e);
                    input.to_string()
                }
            }
        } else {
            input.to_string()
        };
        let input = input_owned.as_str();

        self.conversation.add_message("user", input);

        let mut system_prompt = self.config.get_system_prompt();
        if self.plan_mode {
            system_prompt.push_str(PLAN_MODE_SUFFIX);
        } else if self.allow_shell {
            // smoke_run executes code, so only suggest it outside read-only mode.
            system_prompt.push_str(SMOKE_RUN_HINT);
        }
        // Point the agent at the user's personal docs (grep is read-only, so this
        // applies in plan mode too). Skipped under --confine: the docs live
        // outside the confined root and the grep tool would reject the path.
        if !self.confine {
            if let Some(hint) = docs_hint() {
                system_prompt.push_str(&hint);
            }
        }
        let tools = self.tool_registry.tool_specs(&self.advertised_tools());

        for iteration in 0..self.max_iterations {
            // Summarize older history if the conversation has grown too large.
            self.maybe_compact().await;

            // On the first turn, require a tool call so cheap models inspect the
            // codebase instead of asking the user which project they mean. Needs
            // a later turn to turn the tool results into an answer, so only do it
            // when there's iteration headroom and tools are actually advertised.
            let force_tool = self.force_first_tool
                && iteration == 0
                && self.max_iterations > 1
                && !tools.is_empty();
            let tool_choice = if force_tool {
                ToolChoice::Required
            } else {
                ToolChoice::Auto
            };
            // A forced turn's text is pre-tool chatter (often the very hedge we
            // are suppressing), not the answer — don't stream it. The real answer
            // streams on a later, unforced turn.
            let stream_now = self.stream && !force_tool;

            let request = RequestBuilder::new()
                .with_model(self.router.model_for(TaskKind::Reasoning))
                .with_max_tokens(self.config.max_tokens)
                .with_temperature(self.config.temperature)
                .with_stream(false)
                .with_tool_choice(tool_choice)
                .add_system_message(&system_prompt)
                .with_messages(self.conversation.get_messages())
                .with_tools(tools.clone())
                .build();

            let response = if stream_now {
                let mut sink = StdoutSink;
                self.llm_provider
                    .chat_stream(request, &mut sink)
                    .await
                    .context("Failed to get response from LLM")?
            } else {
                self.llm_provider
                    .chat(request)
                    .await
                    .context("Failed to get response from LLM")?
            };

            self.record_usage(&response.usage);

            // No tool calls => this is the final answer.
            if response.tool_calls.is_empty() {
                self.conversation.add_message("assistant", &response.content);
                if stream_now {
                    // Text was already streamed to stdout; just end the line.
                    println!();
                    return Ok(String::new());
                }
                return Ok(response.content);
            }

            // Record the assistant's tool-call turn, surfacing any interim text —
            // but drop a forced turn's hedge text so it neither prints nor biases
            // later turns back toward hedging.
            let interim = if force_tool { "" } else { response.content.as_str() };
            if stream_now {
                // Streamed live; terminate the line if anything was printed.
                if !response.content.trim().is_empty() {
                    println!();
                }
            } else if !interim.trim().is_empty() {
                println!("{}", interim);
            }
            self.conversation.push(Message::assistant_tool_calls(
                interim,
                response.tool_calls.clone(),
            ));

            // Execute each requested call and feed results back. Tool errors are
            // returned to the model so it can recover rather than aborting.
            for call in response.tool_calls.clone() {
                let result_text = match self.run_tool_call(&call).await {
                    Ok(text) => text,
                    Err(e) => format!("Error: {}", e),
                };
                self.conversation
                    .push(Message::tool_result(&call.id, &call.name, &result_text));
            }
        }

        Ok(format!(
            "Stopped after {} tool iterations without a final answer.",
            self.max_iterations
        ))
    }

    /// Validate, gate, and execute a single tool call from the model.
    async fn run_tool_call(&mut self, call: &ToolCall) -> Result<String> {
        if self.tool_registry.get(&call.name).is_none() {
            return Err(anyhow::anyhow!(
                "Unknown tool '{}'. Available tools: {}",
                call.name,
                ADVERTISED_TOOLS.join(", ")
            ));
        }

        let args: HashMap<String, Value> = call
            .arguments
            .as_object()
            .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();

        if self.plan_mode && self.tool_registry.is_destructive(&call.name) {
            return Ok(format!(
                "Blocked: '{}' modifies the system and is not allowed in plan mode. \
                 Investigate with read-only tools and present a plan instead.",
                call.name
            ));
        }

        if self.tool_registry.is_destructive(&call.name) && !self.approve(&call.name, &args) {
            return Ok(format!("User declined to run {}.", call.name));
        }

        info!("→ {}({})", call.name, compact_args(&args));
        self.invoke_tool(&call.name, args).await
    }

    /// Resolve the working directory for a shell/git tool call, anchoring it to
    /// the codebase root so commands never run in cricket's own launch
    /// directory. Returns `Ok(None)` for non-shell tools (they take a `path`,
    /// not a `cwd`). For shell tools: under confinement the cwd is forced inside
    /// the root (an escaping cwd is rejected); otherwise an absolute cwd is
    /// honored, a relative one is joined to the root, and a missing one defaults
    /// to the root.
    fn resolve_shell_cwd(&self, tool_name: &str, raw: Option<&str>) -> Result<Option<String>> {
        use std::path::{Path, PathBuf};

        let is_shell =
            tool_name == "bash" || tool_name == "smoke_run" || tool_name.starts_with("git");
        if !is_shell {
            return Ok(None);
        }

        let resolved: PathBuf = if self.confine {
            crate::sandbox::confine(&self.config.codebase_path, Path::new(raw.unwrap_or(".")))
                .with_context(|| format!("{} blocked", tool_name))?
        } else {
            let root = self.config.abs_codebase_path();
            match raw {
                Some(cwd) if Path::new(cwd).is_absolute() => PathBuf::from(cwd),
                Some(cwd) => root.join(cwd),
                None => root,
            }
        };

        Ok(resolved.to_str().map(|s| s.to_string()))
    }

    /// Normalize paths, enforce confinement, and execute a tool.
    async fn invoke_tool(
        &mut self,
        tool_name: &str,
        args: HashMap<String, Value>,
    ) -> Result<String> {
        // Block the shell / freeform git when they are disabled. Returned as an
        // error so the model sees it and can pick another approach.
        if !self.allow_shell && (tool_name == "bash" || tool_name == "git" || tool_name == "smoke_run")
        {
            return Err(anyhow::anyhow!(
                "'{}' is disabled in this session (--no-shell)",
                tool_name
            ));
        }

        let mut args = args;
        let root = self.config.codebase_path.clone();

        // Resolve the `path` argument against the codebase root. Under
        // confinement, a path that escapes the root is rejected outright;
        // otherwise a relative path is just joined for convenience.
        if let Some(path_str) = args.get("path").and_then(|v| v.as_str()) {
            let path = std::path::PathBuf::from(path_str);
            let resolved = if self.confine {
                crate::sandbox::confine(&root, &path)
                    .with_context(|| format!("{} blocked", tool_name))?
            } else if path.is_absolute() {
                path
            } else {
                root.join(path)
            };
            if let Some(s) = resolved.to_str() {
                args.insert("path".to_string(), Value::String(s.to_string()));
            }
        }

        // Anchor shell/git to the codebase root. Without an explicit cwd these
        // tools otherwise inherit cricket's own launch directory, so a run
        // against a `-p` elsewhere would operate on the wrong project entirely
        // (or none at all). See `resolve_shell_cwd`.
        let raw_cwd = args.get("cwd").and_then(|v| v.as_str()).map(|s| s.to_string());
        if let Some(cwd) = self.resolve_shell_cwd(tool_name, raw_cwd.as_deref())? {
            args.insert("cwd".to_string(), Value::String(cwd));
        }

        self.tool_registry
            .execute(tool_name, args)
            .await
            .context(format!("Failed to execute tool: {}", tool_name))
    }

    /// Prompt the user to approve a destructive tool call.
    fn approve(&self, name: &str, args: &HashMap<String, Value>) -> bool {
        if self.auto_approve {
            return true;
        }

        use std::io::{self, Write};
        println!("\n⚠  Cricket wants to run a potentially destructive operation:");
        println!("   {}({})", name, compact_args(args));
        print!("   Proceed? [y/N] ");
        let _ = io::stdout().flush();

        let mut line = String::new();
        if io::stdin().read_line(&mut line).is_err() {
            return false;
        }
        matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
    }

    fn record_usage(&mut self, usage: &Option<Usage>) {
        if let Some(u) = usage {
            self.total_usage.prompt_tokens += u.prompt_tokens;
            self.total_usage.completion_tokens += u.completion_tokens;
            self.total_usage.total_tokens += u.total_tokens;
            info!(
                "tokens: {} in + {} out = {} (session total {})",
                u.prompt_tokens, u.completion_tokens, u.total_tokens, self.total_usage.total_tokens
            );
        }
    }

    /// If the conversation has grown past the threshold, summarize the older
    /// messages with the model and replace them with a single summary, keeping
    /// the system prompt and the most recent messages intact. Failures are
    /// logged and left non-fatal so a turn can still proceed.
    async fn maybe_compact(&mut self) {
        if !self.compact_enabled || self.conversation.estimated_tokens() < self.compact_threshold {
            return;
        }

        let messages = self.conversation.get_messages();
        let system: Vec<Message> = messages.iter().filter(|m| m.role == "system").cloned().collect();
        let non_system: Vec<Message> =
            messages.iter().filter(|m| m.role != "system").cloned().collect();

        if non_system.len() <= self.keep_recent {
            return;
        }

        let split = non_system.len() - self.keep_recent;
        let older = &non_system[..split];

        // Keep the recent tail, but don't let it start with an orphaned tool
        // result (providers reject a tool message without its preceding call).
        let mut recent = non_system[split..].to_vec();
        while recent.first().map(|m| m.role == "tool").unwrap_or(false) {
            recent.remove(0);
        }

        if older.len() < 2 {
            return;
        }

        let summary = match self.summarize(older).await {
            Ok(s) if !s.trim().is_empty() => s,
            Ok(_) => return,
            Err(e) => {
                log::warn!("Compaction skipped: {}", e);
                return;
            }
        };

        let mut rebuilt = system;
        rebuilt.push(Message::new(
            "user",
            &format!("[Summary of earlier conversation]\n{}", summary),
        ));
        rebuilt.extend(recent);
        self.conversation.set_messages(rebuilt);
        info!(
            "Compacted conversation: summarized {} earlier messages with {}",
            older.len(),
            self.router.model_for(TaskKind::Light)
        );
    }

    /// Rewrite a terse user request into a tighter, scope-preserving task
    /// statement. One model call, no tools; used only when `--reprompt` is set.
    async fn reprompt_request(&mut self, input: &str) -> Result<String> {
        let request = RequestBuilder::new()
            .with_model(self.router.model_for(TaskKind::Reasoning))
            .with_max_tokens(600)
            .with_temperature(0.2)
            .with_stream(false)
            .add_system_message(REPROMPT_SYSTEM)
            .add_user_message(input)
            .build();

        let response = self
            .llm_provider
            .chat(request)
            .await
            .context("Failed to reprompt the request")?;
        self.record_usage(&response.usage);
        Ok(response.content)
    }

    /// Ask the model for a concise summary of a slice of older messages.
    async fn summarize(&mut self, messages: &[Message]) -> Result<String> {
        let mut transcript = String::new();
        for m in messages {
            if !m.content.trim().is_empty() {
                transcript.push_str(&format!("{}: {}\n", m.role, m.content));
            }
            for tc in &m.tool_calls {
                transcript.push_str(&format!("assistant called {}({})\n", tc.name, tc.arguments));
            }
        }

        let request = RequestBuilder::new()
            .with_model(self.router.model_for(TaskKind::Light))
            .with_max_tokens(512)
            .with_temperature(0.3)
            .with_stream(false)
            .add_system_message(
                "Summarize this coding-session transcript concisely. Preserve key decisions, \
                 file paths touched, important findings, and any unfinished tasks. \
                 Output only the summary.",
            )
            .add_user_message(&transcript)
            .build();

        let response = self
            .llm_provider
            .chat(request)
            .await
            .context("Failed to summarize conversation for compaction")?;
        self.record_usage(&response.usage);
        Ok(response.content)
    }

    /// Register all default tools
    fn register_default_tools(tool_registry: &mut ToolRegistry) {
        use std::sync::Arc;

        tool_registry.register(Arc::new(crate::tools::file_tools::ReadFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::EditFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::WriteFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::ListFilesTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::DeleteFileTool));

        tool_registry.register(Arc::new(crate::tools::shell_tools::ShellTool));
        tool_registry.register(Arc::new(crate::tools::shell_tools::SmokeRunTool));
        tool_registry.register(Arc::new(crate::tools::grep_tools::GrepTool));
        tool_registry.register(Arc::new(crate::tools::docs_tools::SearchDocsTool));

        tool_registry.register(Arc::new(crate::tools::git_tools::GitTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitStatusTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitDiffTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitLogTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitAddTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitCommitTool));
    }

    /// Clear conversation history
    pub fn clear_history(&mut self) {
        self.conversation.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::Agent;
    use crate::config::Config;
    use crate::llm::providers::LLMProvider;
    use crate::llm::{LLMRequest, LLMResponse, Message, ToolCall};
    use anyhow::Result;
    use async_trait::async_trait;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    /// A provider that replays a scripted queue of responses and records the
    /// messages it was asked about on each call.
    struct MockProvider {
        responses: Mutex<VecDeque<LLMResponse>>,
        seen: Mutex<Vec<Vec<Message>>>,
    }

    #[async_trait]
    impl LLMProvider for MockProvider {
        async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
            self.seen.lock().unwrap().push(request.messages.clone());
            let next = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("mock ran out of scripted responses");
            Ok(next)
        }
        fn name(&self) -> &str {
            "mock"
        }
        async fn is_available(&self) -> bool {
            true
        }
    }

    fn response(content: &str, tool_calls: Vec<ToolCall>) -> LLMResponse {
        LLMResponse {
            content: content.to_string(),
            model: "mock".to_string(),
            finish_reason: Some("stop".to_string()),
            usage: None,
            tool_calls,
        }
    }

    /// An agent whose codebase root is `root`, with no scripted responses (for
    /// exercising pure helpers like `resolve_shell_cwd` that never call the LLM).
    fn agent_rooted_at(root: std::path::PathBuf, confine: bool) -> Agent {
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut config = Config::default();
        config.codebase_path = root;
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_confine(confine);
        agent
    }

    /// A freshly-created, unique temp directory for cwd-anchoring tests.
    fn fresh_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cricket-cwd-{}-{}-{}",
            tag,
            std::process::id(),
            crate::session::now_secs()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn shell_cwd_defaults_to_codebase_root() {
        // The whole point of Finding #1: a shell call with no cwd must run in
        // the `-p` root, not cricket's launch directory.
        let dir = fresh_temp_dir("default");
        let agent = agent_rooted_at(dir.clone(), false);
        let expected = std::fs::canonicalize(&dir).unwrap();
        for tool in ["bash", "smoke_run", "git", "git_status"] {
            let got = agent.resolve_shell_cwd(tool, None).unwrap();
            assert_eq!(
                got.as_deref(),
                expected.to_str(),
                "{tool} with no cwd should default to the codebase root"
            );
        }
    }

    #[test]
    fn shell_cwd_resolves_relative_against_root() {
        let dir = fresh_temp_dir("relative");
        let agent = agent_rooted_at(dir.clone(), false);
        let expected = std::fs::canonicalize(&dir).unwrap().join("build");
        let got = agent.resolve_shell_cwd("bash", Some("build")).unwrap();
        assert_eq!(got.as_deref(), expected.to_str());
    }

    #[test]
    fn shell_cwd_honors_absolute() {
        let dir = fresh_temp_dir("absolute");
        let agent = agent_rooted_at(dir, false);
        // An explicit absolute cwd is passed through verbatim.
        let got = agent.resolve_shell_cwd("bash", Some("/tmp")).unwrap();
        assert_eq!(got.as_deref(), Some("/tmp"));
    }

    #[test]
    fn shell_cwd_is_none_for_file_tools() {
        let dir = fresh_temp_dir("filetools");
        let agent = agent_rooted_at(dir, false);
        // File tools take a `path`, not a `cwd`, so they must not be rewritten.
        assert!(agent.resolve_shell_cwd("write_file", None).unwrap().is_none());
        assert!(agent
            .resolve_shell_cwd("read_file", Some("x"))
            .unwrap()
            .is_none());
        assert!(agent.resolve_shell_cwd("grep", None).unwrap().is_none());
    }

    #[test]
    fn shell_cwd_under_confine_rejects_escape() {
        let dir = fresh_temp_dir("confine");
        let agent = agent_rooted_at(dir.clone(), true);
        // Inside the root: anchored and accepted.
        assert!(agent.resolve_shell_cwd("bash", None).unwrap().is_some());
        // Escaping the root: rejected outright.
        assert!(agent.resolve_shell_cwd("bash", Some("/etc")).is_err());
    }

    #[tokio::test]
    async fn loop_executes_tool_then_returns_final_answer() {
        let scripted = VecDeque::from(vec![
            // Turn 1: ask to list the src directory.
            response(
                "",
                vec![ToolCall {
                    id: "call00001".to_string(),
                    name: "list_files".to_string(),
                    arguments: json!({ "path": "src" }),
                }],
            ),
            // Turn 2: final answer, no further tools.
            response("Listed the source files.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });

        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);

        let result = agent.run_turn("list the source files").await.unwrap();
        assert_eq!(result, "Listed the source files.");

        // The provider should have been called twice, and the second call must
        // include the tool result fed back into the conversation.
        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        let second_turn = &seen[1];
        let tool_msg = second_turn
            .iter()
            .find(|m| m.role == "tool")
            .expect("tool result should be in the conversation on the second call");
        assert_eq!(tool_msg.name.as_deref(), Some("list_files"));
        assert!(tool_msg.content.contains("main.rs"));
    }

    #[tokio::test]
    async fn loop_stops_at_iteration_cap() {
        // Always asks for another tool call; the loop must terminate.
        let mut scripted = VecDeque::new();
        for _ in 0..10 {
            scripted.push_back(response(
                "",
                vec![ToolCall {
                    id: "call00001".to_string(),
                    name: "list_files".to_string(),
                    arguments: json!({ "path": "src" }),
                }],
            ));
        }

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });

        let mut agent = Agent::new(Config::default(), mock).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_max_iterations(3);

        let result = agent.run_turn("loop forever").await.unwrap();
        assert!(result.contains("Stopped after 3 tool iterations"));
    }

    #[tokio::test]
    async fn unknown_tool_is_reported_back_to_model() {
        let scripted = VecDeque::from(vec![
            response(
                "",
                vec![ToolCall {
                    id: "call00001".to_string(),
                    name: "make_coffee".to_string(),
                    arguments: json!({}),
                }],
            ),
            response("Sorry, I can't do that.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });

        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);

        let result = agent.run_turn("make coffee").await.unwrap();
        assert_eq!(result, "Sorry, I can't do that.");

        let seen = mock.seen.lock().unwrap();
        let tool_msg = seen[1]
            .iter()
            .find(|m| m.role == "tool")
            .expect("error should be fed back as a tool result");
        assert!(tool_msg.content.contains("Unknown tool"));
    }

    #[tokio::test]
    async fn plan_mode_blocks_destructive_tools() {
        let target =
            std::env::temp_dir().join(format!("cricket-plan-{}.txt", crate::session::now_secs()));
        let _ = std::fs::remove_file(&target);

        let scripted = VecDeque::from(vec![
            // Model tries to write a file while in plan mode.
            response(
                "",
                vec![ToolCall {
                    id: "call00001".to_string(),
                    name: "write_file".to_string(),
                    arguments: json!({ "path": target.to_str().unwrap(), "content": "x", "overwrite": true }),
                }],
            ),
            // Then it presents a plan.
            response("Plan: 1) edit the file 2) test.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });

        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_approve(true); // would approve, but plan mode must override
        agent.set_auto_save(false);
        agent.set_plan_mode(true);

        let result = agent.run_turn("change the file").await.unwrap();
        assert_eq!(result, "Plan: 1) edit the file 2) test.");

        // The write must have been blocked, not executed.
        assert!(!target.exists(), "plan mode should not have written the file");

        let seen = mock.seen.lock().unwrap();
        let tool_msg = seen[1]
            .iter()
            .find(|m| m.role == "tool")
            .expect("blocked result should be fed back");
        assert!(tool_msg.content.to_lowercase().contains("plan mode"));
    }

    #[tokio::test]
    async fn large_history_is_compacted_before_the_call() {
        // First response is the compaction summary; second is the final answer.
        let scripted = VecDeque::from(vec![
            response("SUMMARY: earlier work on the parser.", vec![]),
            response("All done.", vec![]),
        ]);
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });

        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);

        // Seed a long history that exceeds the compaction threshold.
        let big = "x".repeat(2000);
        let mut seeded = Vec::new();
        for i in 0..20 {
            seeded.push(Message::new("user", &format!("msg {} {}", i, big)));
            seeded.push(Message::new("assistant", &format!("reply {}", i)));
        }
        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() >= 6000);

        let result = agent.run_turn("what's next?").await.unwrap();
        assert_eq!(result, "All done.");

        let seen = mock.seen.lock().unwrap();
        // Two model calls: the summarization, then the actual turn.
        assert_eq!(seen.len(), 2);

        // The final turn must contain the injected summary and be far shorter
        // than the original seeded history.
        let final_turn = &seen[1];
        assert!(final_turn
            .iter()
            .any(|m| m.content.contains("[Summary of earlier conversation]")
                && m.content.contains("SUMMARY: earlier work")));
        assert!(final_turn.len() < 20);
    }

    #[test]
    fn docs_hint_is_none_when_dir_missing_or_empty() {
        // Missing directory: no hint.
        let missing = std::env::temp_dir().join("cricket-docs-missing-xyz");
        std::fs::remove_dir_all(&missing).ok();
        assert!(super::docs_hint_for(&missing).is_none());

        // Existing but empty (and a dir holding only hidden files): still no hint.
        let empty = std::env::temp_dir().join(format!("cricket-docs-empty-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        std::fs::write(empty.join(".hidden"), "x").unwrap();
        assert!(super::docs_hint_for(&empty).is_none());
        std::fs::remove_dir_all(&empty).ok();
    }

    #[test]
    fn docs_hint_points_at_dir_when_populated() {
        let dir = std::env::temp_dir().join(format!("cricket-docs-full-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("deploy.md"), "how I deploy").unwrap();

        let hint = super::docs_hint_for(&dir).expect("populated docs dir should yield a hint");
        assert!(hint.contains(&dir.display().to_string()));
        // The hint must steer the model to the dedicated tool, not generic prose.
        assert!(hint.contains("search_docs"), "hint should name the tool: {hint}");
        // ...and list actual contents so the model has a concrete target.
        assert!(hint.contains("deploy.md"), "hint should enumerate entries: {hint}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Render tool arguments compactly for display, truncating long values.
fn compact_args(args: &HashMap<String, Value>) -> String {
    let mut parts: Vec<String> = args
        .iter()
        .map(|(k, v)| {
            let rendered = match v {
                Value::String(s) => {
                    let s = s.replace('\n', " ");
                    if s.chars().count() > 60 {
                        let truncated: String = s.chars().take(60).collect();
                        format!("\"{}…\"", truncated)
                    } else {
                        format!("\"{}\"", s)
                    }
                }
                other => other.to_string(),
            };
            format!("{}={}", k, rendered)
        })
        .collect();
    parts.sort();
    parts.join(", ")
}
