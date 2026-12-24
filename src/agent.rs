use anyhow::{Context, Result};
use log::{debug, info};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use crate::config::Config;
use crate::llm::providers::LLMProvider;
use crate::llm::{Conversation, Message, RequestBuilder, StdoutSink, ToolCall, ToolChoice, Usage};
use crate::obs;
use crate::receipt::{self, ChangeKind, Check, CheckOrigin, FileChange, Receipt, Unverified};
use crate::router::{ModelRouter, TaskKind};
use crate::session::{self, Session, VerificationState, VerificationVersion, VerificationCheckpoint};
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
         Reach for the search_docs tool whenever you work with a library, framework, or \
         API (e.g. SDL, Godot): when a request mentions one or its \"documentation\", call \
         search_docs FIRST; when you write code against one, confirm the exact signature \
         and return value with search_docs instead of trusting memory; and when a compile \
         error, a warning, or unexpected runtime behavior names a library symbol (e.g. \
         SDL_Init), search_docs that symbol BEFORE guessing or assuming the environment is \
         broken. Do NOT search the system (no `find /usr`), do NOT regenerate docs, do NOT \
         fetch the web, and do NOT fall back on training knowledge until search_docs comes \
         up empty.",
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

/// File extensions the verify-gate tracks. A file written/edited this turn whose
/// extension is in this set is held as "unverified" until a deterministic run
/// passes. The set is broad — it covers every language we have *some* rung for
/// (per-file checker or project entrypoint). Whether a checker is actually
/// available is decided later by `choose_verifier`; if none applies, the finish
/// is accepted with an honest "unverified" note rather than blocked.
const VERIFIABLE_EXTS: &[&str] = &[
    "py", "sh", "js", // per-file checkers
    "rs", // cargo
    "c", "cc", "cpp", "cxx", "h", "hpp", // make
    "gd", // godot
    "ts", "tsx", "jsx", "mjs", "cjs", "go", "rb", "php", "lua", "java", "kt", "swift",
];

/// Interpreters whose first non-flag argument is the script to run, used by the
/// poka-yoke precheck to spot "run a file that doesn't exist yet". Matched on
/// the command's basename, so an absolute interpreter path also counts.
const SCRIPT_INTERPRETERS: &[&str] =
    &["python3", "python", "node", "deno", "ruby", "perl", "php", "bash", "sh", "zsh", "lua"];

/// Extensions that mark a token as a runnable script file (so a subcommand like
/// `pytest` or a `-m module` argument isn't mistaken for a missing file).
const SCRIPT_EXTS: &[&str] =
    &["py", "sh", "bash", "zsh", "js", "mjs", "cjs", "ts", "rb", "pl", "php", "lua"];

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
    /// Enforce that runnable code written this turn passes a deterministic
    /// check before the agent is allowed to declare the task done.
    verify_enabled: bool,
    /// How many times the verify-gate may re-run the model after a failed check
    /// before giving up and returning an honestly-annotated answer.
    max_verify_retries: usize,
    /// Optional verify-gate command override, run verbatim instead of the
    /// auto-detected checker (also resolvable from `CRICKET_VERIFY` or a
    /// `.cricket/verify` file in the codebase root).
    verify_cmd: Option<String>,
    /// Routes tasks to models (main vs. light)
    router: ModelRouter,
    last_turn_unverified: bool,
    /// A complete recovery snapshot exists; pending files still need checks.
    recovery_ready: bool,
    /// Harness receipt for the command in progress, and when it started.
    current_receipt: Option<Receipt>,
    receipt_started: Instant,
    /// Receipt of the last finished command, held until `take_receipt`.
    last_receipt: Option<Receipt>,
    /// The gate's "unverified" note this command finished with, if any.
    gate_note: Option<String>,
    /// First line of the gate's latest failed check this command.
    gate_failure: Option<String>,
    /// Whether the latest `invoke_tool` reached the tool itself rather than
    /// being rejected first (so a model `smoke_run` really ran).
    tool_executed: bool,
}

/// What a tool call's receipt entry needs from before the call ran.
enum ReceiptProbe {
    None,
    /// A file tool: the resolved path and its content beforehand.
    File { path: std::path::PathBuf, before: Option<String> },
    /// A shell/Git tool: the source snapshot beforehand and the start time.
    Shell { hashes: BTreeMap<std::path::PathBuf, String>, started: Instant },
}

impl Agent {
    /// Create a new agent
    pub fn new(mut config: Config, llm_provider: Arc<dyn LLMProvider>) -> Result<Self> {
        config.codebase_path = std::fs::canonicalize(&config.codebase_path)
            .context("Cannot resolve project root")?;
        let mut tool_registry = ToolRegistry::new();
        Self::register_default_tools(&mut tool_registry);

        let mut session = Session::new(&config.model)?;
        session.verification = Some(initial_verification(&config.codebase_path));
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
            verify_enabled: true,
            max_verify_retries: 2,
            verify_cmd: None,
            router,
            last_turn_unverified: false,
            recovery_ready: false,
            current_receipt: None,
            receipt_started: Instant::now(),
            last_receipt: None,
            gate_note: None,
            gate_failure: None,
            tool_executed: false,
        })
    }

    pub fn last_turn_unverified(&self) -> bool {
        self.last_turn_unverified
    }

    /// The last finished command's receipt, handed over once for rendering.
    pub fn take_receipt(&mut self) -> Option<Receipt> {
        self.last_receipt.take()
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

    /// Enable/disable the verify-before-done gate (deterministic check of
    /// runnable code before the agent may declare success).
    pub fn set_verify(&mut self, enabled: bool) {
        self.verify_enabled = enabled;
    }

    /// Set how many times the verify-gate may re-run the model after a failed
    /// check before giving up and annotating the answer as unverified.
    pub fn set_max_verify_retries(&mut self, retries: usize) {
        self.max_verify_retries = retries;
    }

    /// Override the verify-gate's check command (run verbatim). `None` falls
    /// back to `CRICKET_VERIFY`, a `.cricket/verify` file, then auto-detection.
    pub fn set_verify_cmd(&mut self, cmd: Option<String>) {
        self.verify_cmd = cmd.filter(|c| !c.trim().is_empty());
    }

    /// Tools advertised to the model this session, dropping the shell and
    /// freeform git when they are disabled so the model doesn't try to use them.
    fn advertised_tools(&self) -> Vec<&'static str> {
        ADVERTISED_TOOLS
            .iter()
            .copied()
            .filter(|t| self.allow_shell || (*t != "bash" && *t != "git" && *t != "smoke_run" && !t.starts_with("git_")))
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

    /// Restore only metadata belonging to this workspace. No saved commands are
    /// executed; the current configuration still selects the verifier.
    pub fn resume(&mut self, mut session: Session) -> Result<()> {
        let root = self.config.abs_codebase_path();
        if let Some(state) = &session.verification {
            anyhow::ensure!(state.project_root == root, "Session belongs to a different project root");
            for path in state.pending_files.iter().chain(state.source_hashes.keys()) {
                validate_verification_path(&root, path)?;
            }
            for hash in state.source_hashes.values() {
                anyhow::ensure!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                    "Invalid saved SHA-256 fingerprint");
            }
        } else {
            // Legacy sessions did not record a baseline: require fresh coverage
            // of the current runnable sources rather than inferring success.
            let mut state = initial_verification(&root);
            state.pending_files = state.source_hashes.keys().cloned().collect();
            session.verification = Some(state);
        }
        let interrupted = session.verification.as_mut().unwrap().checkpoint.take().is_some();
        // Checkpoints can end between a tool's execution and saving its result.
        // Supply observations for dangling calls rather than replaying them.
        let repaired = repair_interrupted_calls(&mut session.messages);
        let state = session.verification.as_mut().unwrap();
        state.version = VerificationVersion::V2;
        state.scan_incomplete |= interrupted || repaired;
        self.conversation.set_messages(session.messages.clone());
        self.session = session;
        self.recovery_ready = false;
        self.last_turn_unverified = false;
        self.refresh_verification();
        Ok(())
    }

    /// New conversation, same workspace obligations: do not erase pending work.
    pub fn new_session(&mut self) -> Result<()> {
        self.refresh_verification();
        let mut session = Session::new(&self.config.model)?;
        session.verification = self.session.verification.clone();
        self.conversation.clear();
        self.session = session;
        Ok(())
    }

    fn pending_verification(&self) -> Vec<std::path::PathBuf> {
        let state = self.session.verification.as_ref().expect("agent verification initialized");
        state.pending_files.iter().map(|p| state.project_root.join(p)).collect()
    }

    fn set_pending_verification(&mut self, pending: &[std::path::PathBuf]) {
        let state = self.session.verification.as_mut().expect("agent verification initialized");
        let mut relative = Vec::new();
        for path in pending {
            match path.strip_prefix(&state.project_root) {
                Ok(path) if !path.as_os_str().is_empty()
                    && path.components().all(|c| matches!(c, std::path::Component::Normal(_)))
                    && is_verifiable_path(path) => relative.push(path.to_path_buf()),
                // External writes are outside this persistent workspace record.
                _ => {
                    state.scan_incomplete = true;
                    state.untracked_changes = true;
                    self.recovery_ready = false;
                },
            }
        }
        relative.sort();
        relative.dedup();
        state.pending_files = relative;
    }

    /// Reconcile a fresh snapshot without dropping deletions or prior failures.
    /// The stored snapshot is a baseline, not a claim that all its files passed.
    fn refresh_verification(&mut self) {
        let root = self.config.abs_codebase_path();
        match source_snapshot(&root) {
            Ok(snapshot) => {
                let state = self.session.verification.as_mut().expect("agent verification initialized");
                let current = relative_snapshot(&root, snapshot);
                for path in current.keys().chain(state.source_hashes.keys()) {
                    let recovery = state.scan_incomplete && !self.recovery_ready;
                    if (recovery || current.get(path) != state.source_hashes.get(path)) && !state.pending_files.contains(path) {
                        state.pending_files.push(path.clone());
                    }
                }
                state.source_hashes = current;
                state.pending_files.sort();
                state.pending_files.dedup();
                if state.scan_incomplete { self.recovery_ready = true; }
            }
            Err(_) => {
                self.session.verification.as_mut().unwrap().scan_incomplete = true;
                self.recovery_ready = false;
            }
        }
    }

    /// Force-save the current session regardless of the auto-save setting.
    pub fn save_session(&mut self) -> Result<std::path::PathBuf> {
        self.refresh_verification();
        self.sync_session();
        self.session.save()
    }

    /// Copy the live conversation into the session record.
    fn sync_session(&mut self) {
        self.session.messages = self.conversation.get_messages();
        self.session.updated_at = session::now_secs();
    }

    /// Persist after a turn if auto-save is on; surface storage failures.
    fn persist(&mut self) -> Result<()> {
        if !self.auto_save {
            return Ok(());
        }
        self.sync_session();
        self.session.save().context("Failed to auto-save session")?;
        Ok(())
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
        let Some((tool_name, args)) = parse_tool_call(input) else {
            return self.run_turn(input).await;
        };
        if self.tool_registry.get(&tool_name).is_none() {
            return self.run_turn(input).await;
        }
        self.start_receipt();
        self.with_receipt(Receipt::bump_tool_calls);
        self.refresh_verification();
        let result = self.execute_direct_call(tool_name, args).await;
        self.finish_turn(result)
    }

    async fn execute_direct_call(&mut self, tool_name: String, args: HashMap<String, Value>) -> Result<String> {
        debug!("Direct tool call: {}", tool_name);
        if self.plan_mode && self.tool_registry.is_destructive(&tool_name) {
            return Err(anyhow::anyhow!(
                "Blocked: '{}' is not allowed in plan mode (read-only).",
                tool_name
            ));
        }
        self.check_tool_policy(&tool_name, &args)?;
        if self.tool_registry.is_destructive(&tool_name) && !self.approve(&tool_name, &args) {
            return Err(anyhow::anyhow!("Skipped: user declined to run {}.", tool_name));
        }
        self.last_turn_unverified = false;
        let call = ToolCall { id: "direct".into(), name: tool_name.clone(),
            arguments: serde_json::to_value(&args)? };
        let probe = self.receipt_probe(&tool_name, &call.arguments);
        let result = self.invoke_tool(&tool_name, args).await;
        self.refresh_verification();
        let receipt_text = match &result { Ok(text) => text.as_str(), Err(_) => "Error" };
        self.record_receipt_effects(&tool_name, &call.arguments, probe, receipt_text);
        let mut pending = self.pending_verification();
        if let Ok(text) = &result {
            if call.name != "delete_file" { self.update_verify_state(&call, text, &mut pending); }
        }
        self.set_pending_verification(&pending);
        let text = result?;
        let outcome = self.run_verify_gate(&mut pending, &mut 1, &mut None).await;
        self.set_pending_verification(&pending);
        return match outcome {
            GateOutcome::Accept(None) => Ok(text),
            GateOutcome::Accept(Some(note)) => {
                self.last_turn_unverified = true;
                self.gate_note = Some(note.clone());
                Ok(format!("{}\n\n{}", text, note))
            }
            GateOutcome::Retry(note) => Err(anyhow::anyhow!("{}", note)),
        };
    }


    /// Run one user turn and persist the session afterward.
    pub async fn run_turn(&mut self, input: &str) -> Result<String> {
        self.start_receipt();
        self.refresh_verification();
        let result = self.run_turn_inner(input).await;
        self.finish_turn(result)
    }

    fn finish_turn(&mut self, result: Result<String>) -> Result<String> {
        let result = match (result, self.persist()) {
            (Ok(answer), Ok(())) => Ok(answer),
            (Err(error), Ok(())) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(save_error)) => Err(error.context(format!("{:#}", save_error))),
        };
        self.finish_receipt(result.is_err());
        result
    }

    fn start_receipt(&mut self) {
        self.current_receipt = Some(Receipt::new(self.router.main_model()));
        self.receipt_started = Instant::now();
        self.gate_note = None;
        self.gate_failure = None;
    }

    fn with_receipt(&mut self, f: impl FnOnce(&mut Receipt)) {
        if let Some(receipt) = self.current_receipt.as_mut() {
            f(receipt);
        }
    }

    /// Close the command's receipt with every file still pending verification
    /// (including ones left over from earlier turns: the gate blocks on them).
    fn finish_receipt(&mut self, failed: bool) {
        let Some(mut receipt) = self.current_receipt.take() else { return };
        let reason = match (&self.gate_note, &self.gate_failure) {
            (Some(note), _) => self.receipt_text(unverified_reason(note)),
            (None, Some(failure)) => self.receipt_text(&format!("the last check failed ({})", failure)),
            (None, None) => "no check covered this file".to_string(),
        };
        let state = self.session.verification.as_ref().expect("agent verification initialized");
        let mut unverified: Vec<Unverified> = state.pending_files.iter()
            .map(|path| Unverified { path: path.clone(), reason: reason.clone() })
            .collect();
        // Source written outside the root is never covered by a check.
        for change in &receipt.changes {
            if change.path.is_absolute() && is_verifiable_path(&change.path) {
                let reason = match &self.gate_note {
                    Some(note) => self.receipt_text(unverified_reason(note)),
                    None => "outside the project root, so no check covers it".to_string(),
                };
                unverified.push(Unverified { path: change.path.clone(), reason });
            }
        }
        // Workspace-wide gate blocks (e.g. untracked external changes or an
        // incomplete scan with no individual pending files) still leave the
        // turn unverified; surface the gate reason so the receipt matches
        // `last_turn_unverified()`.
        if unverified.is_empty() && self.last_turn_unverified {
            unverified.push(Unverified { path: std::path::PathBuf::from("."), reason });
        }
        receipt.finish(unverified, failed, self.receipt_started.elapsed().as_millis() as u64);
        self.last_receipt = Some(receipt);
    }

    /// Capture what a tool call's receipt entry needs before the call runs.
    fn receipt_probe(&mut self, name: &str, args: &Value) -> ReceiptProbe {
        self.tool_executed = false;
        match name {
            "write_file" | "edit_file" | "delete_file" => match args.get("path").and_then(|v| v.as_str()) {
                Some(path) => {
                    let raw = self.resolve_raw_under_root(path);
                    let path = if self.confine {
                        match crate::sandbox::confine(&self.config.codebase_path, std::path::Path::new(path)) {
                            Ok(resolved) => resolved,
                            Err(_) => return ReceiptProbe::None,
                        }
                    } else {
                        self.resolve_under_root(path)
                    };
                    if crate::security::is_secret_path(&raw) || crate::security::is_secret_path(&path) {
                        return ReceiptProbe::None;
                    }
                    let before = read_lossy(&path);
                    ReceiptProbe::File { path, before }
                }
                None => ReceiptProbe::None,
            },
            _ if is_shell_tool(name) => ReceiptProbe::Shell {
                hashes: self.session.verification.as_ref().expect("agent verification initialized")
                    .source_hashes.clone(),
                started: Instant::now(),
            },
            _ => ReceiptProbe::None,
        }
    }

    /// Record what a finished tool call observably did. Call it after
    /// `refresh_verification`, so shell-made source changes are in the snapshot.
    fn record_receipt_effects(&mut self, name: &str, args: &Value, probe: ReceiptProbe, result: &str) {
        match probe {
            ReceiptProbe::None => {}
            ReceiptProbe::File { path, before } => {
                if !tool_succeeded(result) {
                    return;
                }
                let path = std::fs::canonicalize(&path).unwrap_or(path);
                let after = read_lossy(&path);
                if before == after {
                    return;
                }
                let kind = if name == "delete_file" {
                    ChangeKind::Deleted
                } else if before.is_none() {
                    ChangeKind::Created
                } else {
                    ChangeKind::Edited
                };
                let (added, removed) = receipt::diffstat(before.as_deref(), after.as_deref());
                let path = self.receipt_path(path);
                self.with_receipt(|r| r.record_change(FileChange { path, kind, added: Some(added), removed: Some(removed) }));
            }
            ReceiptProbe::Shell { hashes, started } => {
                let state = self.session.verification.as_ref().expect("agent verification initialized");
                let changes = shell_changes(&hashes, &state.source_hashes);
                self.with_receipt(|r| changes.into_iter().for_each(|c| r.record_change(c)));
                if name == "smoke_run" && self.tool_executed {
                    let command = self.receipt_text(args.get("command").and_then(|v| v.as_str()).unwrap_or(""));
                    let check = Check {
                        command,
                        origin: CheckOrigin::Model,
                        passed: verifier_passed(VerifyKind::Run, result),
                        duration_ms: started.elapsed().as_millis() as u64,
                    };
                    self.with_receipt(|r| r.record_check(check));
                }
            }
        }
    }

    /// A path for the receipt: relative to the root, or absolute outside it.
    fn receipt_path(&self, path: std::path::PathBuf) -> std::path::PathBuf {
        match path.strip_prefix(self.config.abs_codebase_path()) {
            Ok(relative) => relative.to_path_buf(),
            Err(_) => path,
        }
    }

    /// Command or reason text for the receipt: redacted, with the root prefix
    /// dropped (checks run with the root as their working directory).
    fn receipt_text(&self, text: &str) -> String {
        let text = crate::security::redact(text, self.config.api_key.as_deref());
        let root = format!("{}/", self.config.abs_codebase_path().display());
        text.replace(&root, "")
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

        // Verify-gate state for this turn: runnable files written that no
        // deterministic check has passed yet, the gate's remaining retry budget,
        // and the last check failure (kept so an exhausted gate can say why).
        self.last_turn_unverified = false;
        let mut pending_verify = self.pending_verification();
        let mut verify_budget = self.max_verify_retries;
        let mut last_verify_failure: Option<String> = None;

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
            let stream_now = self.stream && !force_tool && pending_verify.is_empty()
                && !self.session.verification.as_ref().unwrap().scan_incomplete;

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

            // No tool calls => the model wants to finish. Run the verify-gate
            // first: if it wrote runnable code this turn that nothing has
            // checked, run the check now and feed the result back instead of
            // taking "it works" on faith.
            if response.tool_calls.is_empty() {
                match self
                    .run_verify_gate(
                        &mut pending_verify,
                        &mut verify_budget,
                        &mut last_verify_failure,
                    )
                    .await
                {
                    // A deterministic check failed: record the premature answer,
                    // feed the raw failure back, and loop so the model fixes it.
                    GateOutcome::Retry(observation) => {
                        self.set_pending_verification(&pending_verify);
                        if stream_now && !response.content.trim().is_empty() {
                            println!();
                        }
                        self.conversation.add_message("assistant", &response.content);
                        self.conversation.add_message("user", &observation);
                        continue;
                    }
                    // Accept the finish, appending an honest "unverified" note
                    // when we couldn't actually run the check.
                    GateOutcome::Accept(note) => {
                        self.set_pending_verification(&pending_verify);
                        self.last_turn_unverified = note.is_some();
                        self.gate_note = note.clone();
                        let answer = match &note {
                            Some(n) => format!("{}\n\n{}", response.content.trim_end(), n),
                            None => response.content.clone(),
                        };
                        self.conversation.add_message("assistant", &answer);
                        if stream_now {
                            // The model text already streamed; print only the note.
                            match &note {
                                Some(n) => println!("\n{}", n),
                                None => println!(),
                            }
                            return Ok(String::new());
                        }
                        return Ok(answer);
                    }
                }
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
                self.with_receipt(Receipt::bump_tool_calls);
                let probe = self.receipt_probe(&call.name, &call.arguments);
                let result_text = match self.run_tool_call(&call).await {
                    Ok(text) => text,
                    Err(e) => format!("Error: {:#}", e),
                };
                self.refresh_verification();
                self.record_receipt_effects(&call.name, &call.arguments, probe, &result_text);
                pending_verify = self.pending_verification();
                if call.name != "delete_file" { self.update_verify_state(&call, &result_text, &mut pending_verify); }
                self.set_pending_verification(&pending_verify);
                self.conversation
                    .push(Message::tool_result(&call.id, &call.name, &result_text));
            }
        }

        Err(anyhow::anyhow!(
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
            return Err(anyhow::anyhow!(
                "Blocked: '{}' modifies the system and is not allowed in plan mode. \
                 Investigate with read-only tools and present a plan instead.",
                call.name
            ));
        }

        self.check_tool_policy(&call.name, &args)?;

        if self.tool_registry.is_destructive(&call.name) && !self.approve(&call.name, &args) {
            return Err(anyhow::anyhow!("User declined to run {}.", call.name));
        }

        info!("→ {}({})", call.name, crate::security::redact(&compact_args(&args), self.config.api_key.as_deref()));
        let timer = obs::Timer::start();
        let res = self.invoke_tool(&call.name, args).await;
        let dur = timer.elapsed_ms();
        match &res {
            Ok(_) => obs::log_tool_call(&call.name, dur, true, None),
            Err(_) => obs::log_tool_call(&call.name, dur, false, None),
        }
        res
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

    /// Whether the verify-gate can actually run a check this session: the shell
    /// must be enabled (verifiers run code) and we must not be in read-only plan
    /// mode (where nothing was modified to begin with).
    fn gate_active(&self) -> bool {
        self.allow_shell && !self.plan_mode
    }

    /// Anchor a tool's `path` argument to the codebase root without resolving
    /// symlinks, so secret-name checks inspect the caller's spelling too.
    fn resolve_raw_under_root(&self, path: &str) -> std::path::PathBuf {
        let p = std::path::PathBuf::from(path);
        if p.is_absolute() { p } else { self.config.abs_codebase_path().join(p) }
    }

    /// Resolve a tool's `path` argument to an absolute path under the codebase
    /// root, mirroring how `invoke_tool` anchors relative paths, so the
    /// verify-gate tracks and runs files by an unambiguous absolute path.
    fn resolve_under_root(&self, path: &str) -> std::path::PathBuf {
        let absolute = self.resolve_raw_under_root(path);
        std::fs::canonicalize(&absolute).unwrap_or(absolute)
    }

    /// Update the per-turn verify state from a just-executed tool call.
    ///
    /// Successful writes/edits add files; the snapshot also tracks deletions.
    /// Only the harness credits verification, with explicit file coverage.
    fn update_verify_state(
        &self,
        call: &ToolCall,
        result: &str,
        pending: &mut Vec<std::path::PathBuf>,
    ) {
        // Only the harness can credit verification coverage. Arbitrary tool
        // output (including SMOKE OK) cannot verify unrelated changes.
        if !tool_succeeded(result) {
            return;
        }

        let path_arg = call.arguments.get("path").and_then(|v| v.as_str());
        match call.name.as_str() {
            "write_file" | "edit_file" => {
                // Track only a *successful* write of a file we can actually check.
                if result.starts_with("Error") {
                    return;
                }
                if let Some(p) = path_arg {
                    let abs = self.resolve_under_root(p);
                    if is_verifiable_path(&abs) && !pending.contains(&abs) {
                        pending.push(abs);
                    }
                }
            }
            _ => {}
        }
    }

    /// Resolve an explicit verify command, in precedence order: the per-run
    /// `--verify-cmd`, then the `CRICKET_VERIFY` environment variable, then a
    /// `.cricket/verify` file in the codebase root. Returns the first non-empty
    /// one. An explicit override is the most robust rung — it sidesteps guessing
    /// a checker entirely for projects where the user knows the right command.
    fn verify_override(&self) -> Option<String> {
        if let Some(cmd) = &self.verify_cmd {
            let c = cmd.trim();
            if !c.is_empty() {
                return Some(c.to_string());
            }
        }
        if let Ok(cmd) = std::env::var("CRICKET_VERIFY") {
            let c = cmd.trim().to_string();
            if !c.is_empty() {
                return Some(c);
            }
        }
        let path = self.config.abs_codebase_path().join(".cricket/verify");
        if let Ok(content) = std::fs::read_to_string(&path) {
            let c = content.trim().to_string();
            if !c.is_empty() {
                return Some(c);
            }
        }
        None
    }

    /// Pick a deterministic verifier for the files written this turn, following
    /// the ladder: explicit override (verbatim) → project entrypoint (cargo /
    /// make / godot, when the matching manifest is present) → per-file checker.
    /// Returns `None` when nothing applies, so the caller accepts the finish
    /// annotated `unverified` rather than fabricating a command (conservatism:
    /// a false failure blocking a correct answer is worse than a missed check).
    fn choose_verifier(&self, pending: &[std::path::PathBuf]) -> Option<(String, u64, VerifyKind)> {
        // 1. Explicit override wins, run verbatim as a check.
        if let Some(cmd) = self.verify_override() {
            return Some((cmd, 180, VerifyKind::Check));
        }

        // 2. Project entrypoint, gated on the matching manifest being present.
        let root = self.config.abs_codebase_path();
        let has = |exts: &[&str]| pending.iter().any(|p|
            path_has_ext(p, exts) && crate::sandbox::confine(&root, p).is_ok());
        let changed = |name: &str| pending.contains(&root.join(name));
        if (has(&["rs"]) || changed("Cargo.toml") || changed("Cargo.lock")) && root.join("Cargo.toml").exists() {
            return Some(("cargo check".to_string(), 180, VerifyKind::Check));
        }
        if (has(&["gd"]) || changed("project.godot")) && root.join("project.godot").exists() {
            return Some(("godot --headless --check-only".to_string(), 60, VerifyKind::Check));
        }
        if (has(&["c", "cc", "cpp", "cxx", "h", "hpp"]) || changed("Makefile")) && root.join("Makefile").exists() {
            return Some(("make".to_string(), 180, VerifyKind::Check));
        }

        // 3. Per-file checker for the most recently written existing file that has one.
        // Deleted files cannot be passed to a per-file interpreter or syntax checker.
        pending
            .iter()
            .rev()
            .filter(|p| p.is_file())
            .find_map(|p| per_file_verifier(p))
    }

    /// The verify-before-done gate. Called when the model produces a final
    /// answer (no tool calls). If it wrote runnable code this turn that no
    /// deterministic check has passed, run the check now (the harness runs it,
    /// not the model) and feed the raw result back rather than trusting "it
    /// works". Bounded by `max_verify_retries` and the outer iteration cap.
    ///
    /// Conservatism is the safety property: when we can't confidently verify
    /// (gate off, no checker, missing toolchain, retries spent) we accept the
    /// finish but annotate it `unverified` — we never block a correct answer on
    /// a command we had to guess, and never claim success we didn't check.
    async fn run_verify_gate(
        &mut self,
        pending: &mut Vec<std::path::PathBuf>,
        budget: &mut usize,
        last_failure: &mut Option<String>,
    ) -> GateOutcome {
        self.set_pending_verification(pending);
        self.refresh_verification();
        *pending = self.pending_verification();
        // Nothing runnable was written, or the gate is off: accept cleanly.
        let root = self.config.abs_codebase_path();
        if self.verify_enabled && pending.iter().any(|path| {
            path.strip_prefix(&root).ok().is_none_or(|relative| validate_verification_path(&root, relative).is_err())
        }) {
            self.session.verification.as_mut().unwrap().scan_incomplete = true;
            self.recovery_ready = false;
            return GateOutcome::Accept(Some(unverified_note("pending source paths could not be safely inspected")));
        }
        let state = self.session.verification.as_ref().unwrap();
        if self.verify_enabled && state.untracked_changes {
            return GateOutcome::Accept(Some(unverified_note("changes outside snapshot coverage require separate review")));
        }
        if self.verify_enabled && state.scan_incomplete && !self.recovery_ready {
            return GateOutcome::Accept(Some(unverified_note("source changes could not be fully inspected")));
        }
        if !self.verify_enabled || (pending.is_empty() && !state.scan_incomplete) {
            return GateOutcome::Accept(None);
        }
        if !self.gate_active() {
            return GateOutcome::Accept(Some(unverified_note(
                "the code-running tools are disabled, so it was not run",
            )));
        }
        if *budget == 0 {
            let why = last_failure
                .as_deref()
                .map(failure_gist)
                .unwrap_or("the check did not pass");
            return GateOutcome::Accept(Some(unverified_note(&format!(
                "the last check still failed ({})",
                why
            ))));
        }

        loop {
            let Some((command, timeout, kind)) = self.choose_verifier(pending) else {
                return GateOutcome::Accept(Some(unverified_note(
                    "no automatic checker is wired up for the remaining files",
                )));
            };
            // A project check covers only its language; a per-file command covers
            // only that file. An explicit project-wide override covers all files.
            let covered: Vec<_> = pending.iter().filter(|path| {
                self.choose_verifier(&[(*path).clone()])
                    .is_some_and(|(cmd, _, k)| cmd == command && k == kind)
            }).cloned().collect();
            let tool = match kind { VerifyKind::Run => "smoke_run", VerifyKind::Check => "bash" };
            let args = [
                ("command".to_string(), Value::String(command.clone())),
                ("timeout".to_string(), Value::Number(timeout.into())),
            ].into_iter().collect();
            let timer = obs::Timer::start();
            let before = match source_snapshot(&self.config.abs_codebase_path()) {
                Ok(snapshot) => snapshot,
                Err(_) => {
                    self.session.verification.as_mut().unwrap().scan_incomplete = true;
                    self.recovery_ready = false;
                    return GateOutcome::Accept(Some(unverified_note("source files could not be inspected")));
                }
            };
            let (exec_ok, mut result) = match self.invoke_tool(tool, args).await {
                Ok(text) => (true, text),
                Err(e) => (false, format!("Error: {:#}", e)),
            };
            let mut snapshot_ok = true;
            match source_snapshot(&self.config.abs_codebase_path()) {
                Ok(after) if after != before => {
                    let changes = shell_changes(&relative_snapshot(&root, before.clone()), &relative_snapshot(&root, after));
                    self.with_receipt(|r| changes.into_iter().for_each(|c| r.record_change(c)));
                    self.refresh_verification();
                    *pending = self.pending_verification();
                    result = "Error: the verifier changed source files; rerun against the final contents".into();
                    snapshot_ok = false;
                }
                Err(_) => {
                    self.session.verification.as_mut().unwrap().scan_incomplete = true;
                    self.recovery_ready = false;
                    result = "Error: source files could not be inspected after verification".into();
                    snapshot_ok = false;
                }
                _ => {}
            }
            let dur = timer.elapsed_ms();
            let safe_command = crate::security::redact(&command, self.config.api_key.as_deref());
            info!("verify-gate ran `{}`", safe_command);
            let passed = exec_ok
                && snapshot_ok
                && match kind {
                    VerifyKind::Check => true,
                    VerifyKind::Run => verifier_passed(VerifyKind::Run, &result),
                };
            let check = Check {
                command: self.receipt_text(&command),
                origin: CheckOrigin::Gate,
                passed,
                duration_ms: dur,
            };
            self.with_receipt(|r| r.record_check(check));
            if passed {
                self.gate_failure = None;
                pending.retain(|path| !covered.contains(path));
                self.set_pending_verification(pending);
                obs::log_verification(&safe_command, dur, true, true);
                if pending.is_empty() {
                    if self.recovery_ready {
                        self.session.verification.as_mut().unwrap().scan_incomplete = false;
                        self.recovery_ready = false;
                    }
                    return GateOutcome::Accept(None);
                }
                continue;
            }
            obs::log_verification(&safe_command, dur, true, false);
            if verifier_unavailable(&result) {
                return GateOutcome::Accept(Some(unverified_note(
                    "the checker tool was not available to run",
                )));
            }
            self.gate_failure = Some(failure_gist(&result).to_string());
            *budget -= 1;
            *last_failure = Some(result.clone());
            return GateOutcome::Retry(format!(
                "[verify] Changes remain unverified. I ran `{}` and it failed:\n\n{}\n\nFix the problem above, then finish.",
                crate::security::redact(&command, self.config.api_key.as_deref()), result
            ));
        }
    }

    /// Enforce session policy (`--no-shell`, `--confine`, secret-path guard)
    /// and normalize `path`/`cwd` arguments against the codebase root.
    fn prepare_tool_args(
        &self,
        tool_name: &str,
        mut args: HashMap<String, Value>,
    ) -> Result<HashMap<String, Value>> {
        // Block the shell / freeform git when they are disabled. Returned as an
        // error so the model sees it and can pick another approach.
        if !self.allow_shell
            && (tool_name == "bash" || tool_name.starts_with("git") || tool_name == "smoke_run")
        {
            return Err(anyhow::anyhow!(
                "'{}' is disabled in this session (--no-shell)",
                tool_name
            ));
        }

        if self.confine && tool_name == "search_docs" {
            anyhow::bail!("search_docs is disabled under --confine");
        }
        let root = self.config.codebase_path.clone();

        // Resolve the `path` argument against the codebase root. Under
        // confinement, a path that escapes the root is rejected outright;
        // otherwise a relative path is just joined for convenience.
        if let Some(path_str) = args.get("path").and_then(|v| v.as_str()) {
            let path = std::path::PathBuf::from(path_str);
            let raw_abs = if path.is_absolute() {
                path.clone()
            } else {
                root.join(&path)
            };
            let resolved = if self.confine {
                crate::sandbox::confine(&root, &path)
                    .with_context(|| format!("{} blocked", tool_name))?
            } else {
                raw_abs.clone()
            };
            if is_file_path_tool(tool_name)
                && (crate::security::is_secret_path(&raw_abs)
                    || crate::security::is_secret_path(&resolved))
            {
                anyhow::bail!("Access to secrets/keys is blocked");
            }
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

        Ok(args)
    }

    /// Check policy before prompting for approval so blocked calls fail
    /// immediately without rendering a preview or reading blocked files.
    fn check_tool_policy(&self, tool_name: &str, args: &HashMap<String, Value>) -> Result<()> {
        self.prepare_tool_args(tool_name, args.clone()).map(|_| ())
    }

    /// Normalize paths, enforce confinement, and execute a tool.
    async fn invoke_tool(
        &mut self,
        tool_name: &str,
        args: HashMap<String, Value>,
    ) -> Result<String> {
        let args = self.prepare_tool_args(tool_name, args)?;

        // Poka-yoke: catch "run a file that doesn't exist yet" before executing,
        // and return an actionable error instead of opaque shell noise — the
        // model otherwise reads `No such file` as a broken environment and goes
        // chasing it rather than just writing the file.
        if tool_name == "bash" || tool_name == "smoke_run" {
            if let (Some(cmd), Some(cwd)) = (
                args.get("command").and_then(|v| v.as_str()),
                args.get("cwd").and_then(|v| v.as_str()),
            ) {
                if let Some(missing) = missing_script_target(cmd, std::path::Path::new(cwd)) {
                    return Err(anyhow::anyhow!(
                        "`{}` does not exist (resolved under {}). If you haven't created it \
                         yet, write it first with write_file; otherwise fix the path.",
                        missing,
                        cwd
                    ));
                }
            }
        }

        let mutating = self.tool_registry.is_destructive(tool_name);
        if mutating {
            self.refresh_verification();
            let root = self.config.abs_codebase_path();
            let external_source = args.get("path").and_then(|v| v.as_str())
                .is_some_and(|path| is_verifiable_path(std::path::Path::new(path))
                    && known_external_path(&root, std::path::Path::new(path)));
            let external_cwd = args.get("cwd").and_then(|v| v.as_str())
                .is_some_and(|cwd| known_external_path(&root, std::path::Path::new(cwd)));
            if external_source || external_cwd {
                let state = self.session.verification.as_mut().unwrap();
                state.scan_incomplete = true;
                state.untracked_changes = true;
                self.recovery_ready = false;
            }
            self.session.verification.as_mut().unwrap().checkpoint = Some(VerificationCheckpoint { tool: tool_name.to_owned() });
            self.persist().context("Cannot run tool: pre-operation checkpoint failed")?;
        }
        self.tool_executed = true;
        let result = self.tool_registry.execute(tool_name, args).await;
        if mutating {
            self.refresh_verification();
            self.session.verification.as_mut().unwrap().checkpoint = None;
            self.persist().context("Tool finished, but post-operation checkpoint failed")?;
        }
        match result {
            Ok(text) => {
                let text = crate::security::redact(&text, self.config.api_key.as_deref());
                if (tool_name == "bash" || tool_name == "smoke_run")
                    && (text.starts_with("Command exited with code")
                        || text.starts_with("Command timed out") || text.starts_with("SMOKE FAILED")) {
                    anyhow::bail!("{}", text);
                }
                Ok(text)
            }
            Err(e) => Err(anyhow::anyhow!("{}", crate::security::redact(
                &format!("{:#}", e), self.config.api_key.as_deref()))),
        }
    }

    /// Prompt the user to approve a destructive tool call.
    fn approve(&self, name: &str, args: &HashMap<String, Value>) -> bool {
        if self.auto_approve {
            return true;
        }

        use std::io::{self, IsTerminal, Write};
        println!("\n⚠  Cricket wants to run a potentially destructive operation:");
        println!("   {}({})", name, crate::security::redact(&compact_args(args), self.config.api_key.as_deref()));
        // Show the concrete change (a diff, the new file, the full command) so
        // the user approves what will happen, not a truncated argument list.
        if let Some(preview) = crate::preview::render(
            name,
            args,
            &self.config.abs_codebase_path(),
            self.confine,
            io::stdout().is_terminal(),
        ) {
            println!();
            for line in crate::security::redact(&preview, self.config.api_key.as_deref()).lines() {
                println!("   {}", line);
            }
            println!();
        }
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
            if let Some(receipt) = self.current_receipt.as_mut() {
                receipt.add_usage(u.prompt_tokens, u.completion_tokens);
            }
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
        let timer = obs::Timer::start();

        let messages = self.conversation.get_messages();
        let system: Vec<Message> = messages.iter().filter(|m| m.role == "system").cloned().collect();
        let non_system: Vec<Message> =
            messages.iter().filter(|m| m.role != "system").cloned().collect();

        if non_system.len() <= self.keep_recent {
            return;
        }

        // Pin the original task. The first non-system message is the user's
        // initial request; folding it into the summary lets a cheap light model
        // mangle or drop it, and the agent loses the plot (observed in practice:
        // after a burst of tool calls it summarized the task away and started
        // asking the user what to do). Keep it verbatim and exclude it from the
        // slice we summarize.
        let pinned_task: Option<Message> =
            non_system.first().filter(|m| m.role == "user").cloned();
        let body = &non_system[if pinned_task.is_some() { 1 } else { 0 }..];

        if body.len() <= self.keep_recent {
            return;
        }

        // Keep the recent tail, but don't let it start with an orphaned tool
        // result (providers reject a tool message without its preceding call).
        // Advance `split` past any leading tool results so they are included in
        // `older` and summarized rather than dropped between the two slices.
        let mut split = body.len() - self.keep_recent;
        while split < body.len() && body[split].role == "tool" {
            split += 1;
        }

        // If the tail was nothing but orphaned tool results — e.g. a burst of
        // parallel tool calls all landed past the split — advancing empties it.
        // Compacting now would summarize the turn mid-flight while those
        // just-arrived results are still waiting for a model response, so skip
        // this round; better to sit briefly over the threshold than to lose
        // the tail.
        if split == body.len() {
            return;
        }

        let older = &body[..split];
        let recent = body[split..].to_vec();

        if older.len() < 2 {
            obs::log_compaction(older.len(), timer.elapsed_ms(), false);
            return;
        }

        let summary = match self.summarize(older).await {
            Ok(s) if !s.trim().is_empty() => s,
            Ok(_) => {
                obs::log_compaction(older.len(), timer.elapsed_ms(), false);
                return;
            }
            Err(e) => {
                log::warn!("Compaction skipped: {}", e);
                obs::log_compaction(older.len(), timer.elapsed_ms(), false);
                return;
            }
        };

        let mut rebuilt = system;
        if let Some(task) = pinned_task {
            rebuilt.push(task);
        }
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
        obs::log_compaction(older.len(), timer.elapsed_ms(), true);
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

/// Snapshot runnable source contents around commands, including untracked files.
/// Skip symlinks, secrets, VCS metadata, and dependency/build directories.
fn source_snapshot(root: &std::path::Path) -> Result<HashMap<std::path::PathBuf, String>> {
    use sha2::{Digest, Sha256};
    fn visit(dir: &std::path::Path, out: &mut HashMap<std::path::PathBuf, String>) -> Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_symlink() || crate::security::is_secret_path(&path) { continue; }
            if kind.is_dir() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name == ".git" || crate::tools::is_ignored_dir(&name) { continue; }
                visit(&path, out)?;
            } else if kind.is_file() && is_verifiable_path(&path) {
                let digest = Sha256::digest(std::fs::read(&path)?);
                out.insert(path, format!("{:x}", digest));
            }
        }
        Ok(())
    }
    let mut out = HashMap::new();
    visit(root, &mut out)?;
    Ok(out)
}

fn relative_snapshot(root: &std::path::Path, snapshot: HashMap<std::path::PathBuf, String>) -> BTreeMap<std::path::PathBuf, String> {
    snapshot.into_iter().map(|(path, hash)| (path.strip_prefix(root).expect("snapshot under root").to_path_buf(), hash)).collect()
}

fn initial_verification(root: &std::path::Path) -> VerificationState {
    let snapshot = source_snapshot(root);
    let incomplete = snapshot.is_err();
    VerificationState {
        version: VerificationVersion::V2,
        project_root: root.to_path_buf(),
        pending_files: Vec::new(),
        source_hashes: relative_snapshot(root, snapshot.unwrap_or_default()),
        scan_incomplete: incomplete,
        checkpoint: None,
        untracked_changes: false,
    }
}

/// A checkpoint can contain an assistant tool batch whose results were not
/// saved. Keep call/result pairs valid for providers and explicitly mark the
/// missing results as unknown; never infer that the operation failed or retry it.
fn repair_interrupted_calls(messages: &mut Vec<Message>) -> bool {
    let mut outstanding: Vec<(String, String)> = Vec::new();
    for message in messages.iter() {
        for call in &message.tool_calls {
            outstanding.push((call.id.clone(), call.name.clone()));
        }
        if message.role == "tool" {
            if let Some(id) = &message.tool_call_id { outstanding.retain(|(call_id, _)| call_id != id); }
        }
    }
    let repaired = !outstanding.is_empty();
    for (id, name) in outstanding {
        messages.push(Message::tool_result(&id, &name,
            "The previous process stopped before this result was saved. The outcome is unknown; the operation was not replayed. Inspect current files before continuing."));
    }
    repaired
}

/// Permission/inspection errors are recoverable scan failures, not evidence
/// that an operation is known to target a different filesystem scope.
fn known_external_path(root: &std::path::Path, path: &std::path::Path) -> bool {
    if std::fs::canonicalize(root).is_err() { return false; }
    match crate::sandbox::confine(root, path) {
        Ok(_) => false,
        Err(error) => error.downcast_ref::<std::io::Error>().is_none(),
    }
}

/// Session files are input, not authority to read or execute arbitrary paths.
fn validate_verification_path(root: &std::path::Path, path: &std::path::Path) -> Result<()> {
    use std::path::Component;
    anyhow::ensure!(!path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_))),
        "Invalid saved verification path");
    anyhow::ensure!(is_verifiable_path(path), "Invalid saved source path");
    let resolved = crate::sandbox::confine(root, path).context("Saved verification path escapes project")?;
    anyhow::ensure!(resolved == root.join(path), "Saved verification path now resolves through a symlink");
    anyhow::ensure!(!crate::security::is_secret_path(&resolved), "Saved verification path names credentials");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Agent, GateOutcome};
    use crate::config::Config;
    use crate::llm::providers::LLMProvider;
    use crate::llm::{LLMRequest, LLMResponse, Message, ToolCall};
    use anyhow::Result;
    use async_trait::async_trait;
    use serde_json::json;
    use std::collections::{HashMap, VecDeque};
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

        let result = agent.run_turn("loop forever").await.unwrap_err().to_string();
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

    #[tokio::test]
    async fn compaction_skips_when_tail_is_all_tool_results() {
        // A burst of parallel tool calls (e.g. ten search_docs at once) leaves the
        // recent tail as nothing but tool results. Stripping orphaned tool results
        // would empty it and summarize the turn mid-flight, losing the just-arrived
        // observations. Guard: skip compaction and leave the conversation intact.
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response("UNEXPECTED summary", vec![])])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        let big = "doc text ".repeat(400);
        let calls: Vec<ToolCall> = (0..12)
            .map(|i| ToolCall {
                id: format!("c{i}"),
                name: "search_docs".to_string(),
                arguments: json!({ "query": format!("SDL_{i}") }),
            })
            .collect();
        let mut seeded = vec![
            Message::new("user", "TASK: build minesweeper in SDL3"),
            Message::assistant_tool_calls("", calls),
        ];
        for i in 0..12 {
            seeded.push(Message::tool_result(&format!("c{i}"), "search_docs", &big));
        }
        agent.conversation.set_messages(seeded.clone());
        assert!(agent.conversation.estimated_tokens() >= 6000);

        agent.maybe_compact().await;

        // Nothing was summarized: the model was never called and history is intact.
        assert!(
            mock.seen.lock().unwrap().is_empty(),
            "summarizer must not run when the tail is all tool results"
        );
        let after = agent.conversation.get_messages();
        assert_eq!(after.len(), seeded.len(), "conversation should be untouched");
        assert!(after.iter().any(|m| m.content == "TASK: build minesweeper in SDL3"));
        assert!(
            !after.iter().any(|m| m.content.contains("[Summary of earlier conversation]")),
            "no summary should have been injected"
        );
    }

    #[tokio::test]
    async fn compaction_preserves_the_original_task_verbatim() {
        // When compaction does run, the user's first request must survive verbatim
        // rather than being folded into (and possibly mangled by) the summary.
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response("SUMMARY of middle work", vec![])])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        let big = "x".repeat(2000);
        let mut seeded = vec![Message::new("user", "ORIGINAL TASK: build minesweeper in SDL3")];
        for i in 0..20 {
            seeded.push(Message::new("assistant", &format!("reply {} {}", i, big)));
            seeded.push(Message::new("user", &format!("follow up {}", i)));
        }
        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() >= 6000);

        agent.maybe_compact().await;

        let after = agent.conversation.get_messages();
        let task_idx = after
            .iter()
            .position(|m| m.role == "user" && m.content == "ORIGINAL TASK: build minesweeper in SDL3")
            .expect("pinned task must survive verbatim");
        let sum_idx = after
            .iter()
            .position(|m| m.content.contains("[Summary of earlier conversation]"))
            .expect("a summary should have been injected");
        assert!(task_idx < sum_idx, "the task must come before the summary");
    }

    #[tokio::test]
    async fn compaction_summarizes_orphaned_leading_tool_results() {
        // When the keep_recent split lands in the middle of a tool-result batch,
        // leading `role == "tool"` messages past the split must be folded into
        // `older` and passed to `summarize()` rather than silently dropped, and
        // `recent` must still start with a non-tool message.
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response(
                "SUMMARY: captured all tool outputs.",
                vec![],
            )])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        let pad = "padding ".repeat(600);
        let calls: Vec<ToolCall> = (0..6)
            .map(|i| ToolCall {
                id: format!("c{i}"),
                name: "read_file".to_string(),
                arguments: json!({ "path": format!("file_{i}.rs") }),
            })
            .collect();

        // Pinned user task + 13 body messages. With default keep_recent == 8,
        // the initial split is at body[5], which is tool result #4, followed by
        // tool result #5 (body[6]) and 6 non-tool messages (body[7..13]).
        let mut seeded = vec![
            Message::new("user", "ORIGINAL TASK: investigate bug"),
            Message::assistant_tool_calls("", calls),
        ];
        for i in 0..6 {
            seeded.push(Message::tool_result(
                &format!("c{i}"),
                "read_file",
                &format!("ORPHAN_TOOL_OUTPUT_{i} {pad}"),
            ));
        }
        seeded.push(Message::new("assistant", "Analysis after tools"));
        seeded.push(Message::new("user", "Now fix it"));
        seeded.push(Message::new("assistant", "Working on fix"));
        seeded.push(Message::new("user", "How is it going?"));
        seeded.push(Message::new("assistant", "Almost done"));
        seeded.push(Message::new("user", "Great"));

        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() >= 6000);

        agent.maybe_compact().await;

        // Summarizer ran once and received the orphaned leading tool results
        // (indices 4 and 5) in its transcript instead of dropping them.
        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "expected a single summarization call");
        let transcript = &seen[0]
            .iter()
            .find(|m| m.role == "user")
            .expect("summarization request should include user transcript")
            .content;
        for i in 0..6 {
            let marker = format!("ORPHAN_TOOL_OUTPUT_{i}");
            assert!(
                transcript.contains(&marker),
                "summarization transcript must include {marker}"
            );
        }
        drop(seen);

        // Compacted history keeps the pinned task, injects the summary, and
        // starts `recent` at the first non-tool message (no orphaned tool).
        let after = agent.conversation.get_messages();
        let sum_idx = after
            .iter()
            .position(|m| m.content.contains("[Summary of earlier conversation]"))
            .expect("summary message should be present");
        let recent = &after[sum_idx + 1..];
        assert_eq!(recent.len(), 6, "all 6 trailing non-tool messages should remain");
        assert_ne!(
            recent[0].role, "tool",
            "recent tail must not start with an orphaned tool message"
        );
        assert_eq!(recent[0].role, "assistant");
        assert_eq!(recent[0].content, "Analysis after tools");
        assert!(
            recent.iter().all(|m| m.role != "tool"),
            "no orphaned tool messages should remain in recent"
        );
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
        // The hint must also steer the model to the docs while debugging — not just
        // for "documentation" questions — since that's the trap observed in practice
        // (chasing a phantom environment bug instead of grepping the docs).
        assert!(
            hint.contains("SDL_Init") && hint.contains("environment"),
            "hint should cover the build/debug trigger: {hint}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---- Verify-gate (Phase 1) ----

    /// A scripted agent rooted at `root` that actually executes tools (writes
    /// real files, runs real commands) and auto-approves destructive calls.
    fn scripted_agent(root: std::path::PathBuf, responses: Vec<LLMResponse>) -> Agent {
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(responses)),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent
    }

    /// Whether `python3` is on PATH, so the gate's real-execution tests can be
    /// skipped (rather than spuriously failing) on a host without it.
    fn python3_available() -> bool {
        std::process::Command::new("python3")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn write_call(id: &str, path: &str, content: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: "write_file".to_string(),
            arguments: json!({ "path": path, "content": content, "overwrite": true }),
        }
    }

    use super::VerifyKind;

    fn pb(p: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(p)
    }

    #[test]
    fn is_verifiable_path_tracks_known_languages() {
        use super::is_verifiable_path;
        for ok in ["/x/foo.py", "/x/FOO.PY", "/x/a.rs", "/x/b.c", "/x/c.sh", "/x/scene.gd"] {
            assert!(is_verifiable_path(std::path::Path::new(ok)), "{ok} should track");
        }
        for no in ["/x/readme.md", "/x/data.txt", "/x/notes"] {
            assert!(!is_verifiable_path(std::path::Path::new(no)), "{no} should not track");
        }
    }

    #[test]
    fn choose_verifier_per_file_kinds() {
        // No project manifests in a bare temp root → per-file checkers.
        let dir = fresh_temp_dir("perfile");
        for name in ["b.py", "a.py", "x.sh", "x.js"] {
            std::fs::write(dir.join(name), "").unwrap();
        }
        let agent = agent_rooted_at(dir.clone(), false);
        let (cmd, _t, kind) = agent.choose_verifier(&[dir.join("b.py"), dir.join("a.py")]).unwrap();
        // Most recent first: a.py is last in the list.
        assert!(cmd.starts_with("python3 ") && cmd.contains("a.py"), "got: {cmd}");
        assert_eq!(kind, VerifyKind::Run);

        let (cmd, _t, kind) = agent.choose_verifier(&[dir.join("x.sh")]).unwrap();
        assert!(cmd.starts_with("sh -n "), "got: {cmd}");
        assert_eq!(kind, VerifyKind::Check);

        let (cmd, _t, kind) = agent.choose_verifier(&[dir.join("x.js")]).unwrap();
        assert!(cmd.starts_with("node --check "), "got: {cmd}");
        assert_eq!(kind, VerifyKind::Check);

        // Deleted / nonexistent standalone files have no per-file verifier.
        assert!(agent.choose_verifier(&[dir.join("deleted.py")]).is_none());
        assert!(agent.choose_verifier(&[dir.join("deleted.sh")]).is_none());
        assert!(agent.choose_verifier(&[dir.join("deleted.js")]).is_none());
    }

    #[test]
    fn choose_verifier_is_none_without_a_checkable_file() {
        let agent = agent_rooted_at(fresh_temp_dir("cvnone"), false);
        assert!(agent.choose_verifier(&[pb("/proj/notes.md")]).is_none());
    }

    #[test]
    fn choose_verifier_uses_override_verbatim() {
        let mut agent = agent_rooted_at(fresh_temp_dir("override"), false);
        agent.set_verify_cmd(Some("make test".to_string()));
        // Override beats everything, regardless of file type.
        let (cmd, _t, kind) = agent.choose_verifier(&[pb("/proj/whatever.py")]).unwrap();
        assert_eq!(cmd, "make test");
        assert_eq!(kind, VerifyKind::Check);
    }

    #[test]
    fn choose_verifier_reads_dotcricket_verify_file() {
        let dir = fresh_temp_dir("dotcricket");
        std::fs::create_dir_all(dir.join(".cricket")).unwrap();
        std::fs::write(dir.join(".cricket/verify"), "pytest -q\n").unwrap();
        let agent = agent_rooted_at(dir, false);
        // The project file override beats the per-file python checker.
        let (cmd, _t, _k) = agent.choose_verifier(&[pb("/proj/app.py")]).unwrap();
        assert_eq!(cmd, "pytest -q");
    }

    #[test]
    fn choose_verifier_detects_project_entrypoints() {
        // Cargo.
        let dir = fresh_temp_dir("cargo");
        std::fs::write(dir.join("Cargo.toml"), "[package]").unwrap();
        let agent = agent_rooted_at(dir, false);
        let (cmd, _t, kind) = agent.choose_verifier(&[agent.config.abs_codebase_path().join("src/lib.rs")]).unwrap();
        assert_eq!((cmd.as_str(), kind), ("cargo check", VerifyKind::Check));

        // Makefile + a C source.
        let dir = fresh_temp_dir("make");
        std::fs::write(dir.join("Makefile"), "all:\n\tcc main.c").unwrap();
        let agent = agent_rooted_at(dir, false);
        let (cmd, _t, _k) = agent.choose_verifier(&[agent.config.abs_codebase_path().join("main.c")]).unwrap();
        assert_eq!(cmd, "make");

        // Godot project + a script.
        let dir = fresh_temp_dir("godot");
        std::fs::write(dir.join("project.godot"), "[application]").unwrap();
        let agent = agent_rooted_at(dir, false);
        let (cmd, _t, _k) = agent.choose_verifier(&[agent.config.abs_codebase_path().join("player.gd")]).unwrap();
        assert!(cmd.starts_with("godot ") && cmd.contains("--check-only"), "got: {cmd}");
    }

    #[test]
    fn choose_verifier_precedence_override_then_project_then_file() {
        let dir = fresh_temp_dir("prec");
        std::fs::write(dir.join("Cargo.toml"), "[package]").unwrap();
        let mut agent = agent_rooted_at(dir, false);

        // Project beats per-file: a .rs (cargo) wins over a .py in the same turn.
        let (cmd, _t, _k) = agent.choose_verifier(&[pb("/p/a.py"), agent.config.abs_codebase_path().join("b.rs")]).unwrap();
        assert_eq!(cmd, "cargo check");

        // Override beats the project entrypoint.
        agent.set_verify_cmd(Some("just check".to_string()));
        let (cmd, _t, _k) = agent.choose_verifier(&[agent.config.abs_codebase_path().join("b.rs")]).unwrap();
        assert_eq!(cmd, "just check");
    }

    #[test]
    fn verifier_passed_judges_by_kind() {
        use super::verifier_passed;
        // Run: only an explicit SMOKE OK passes.
        assert!(verifier_passed(VerifyKind::Run, "SMOKE OK: `python3 a.py` exited 0."));
        assert!(verifier_passed(VerifyKind::Run, "SMOKE OK: still running after 5s"));
        assert!(!verifier_passed(VerifyKind::Run, "SMOKE FAILED: ... exit code 1"));
        // Check: success exit / plain output passes; non-zero or hang fails.
        assert!(verifier_passed(VerifyKind::Check, ""));
        assert!(verifier_passed(VerifyKind::Check, "Checking foo\nFinished"));
        assert!(!verifier_passed(VerifyKind::Check, "Command exited with code 101:\nerror"));
        assert!(!verifier_passed(VerifyKind::Check, "Command timed out after 180s and was killed"));
        // A harness error must not be mistaken for a passing check.
        assert!(!verifier_passed(VerifyKind::Check, "Error: `app.py` does not exist"));
    }

    #[test]
    fn looks_like_source_file_matches_scripts_only() {
        use super::looks_like_source_file;
        assert!(looks_like_source_file("app.py"));
        assert!(looks_like_source_file("./x/run.SH")); // case-insensitive
        assert!(!looks_like_source_file("pytest"));
        assert!(!looks_like_source_file("-m"));
        assert!(!looks_like_source_file("Makefile"));
    }

    #[test]
    fn missing_script_target_flags_only_real_missing_scripts() {
        use super::missing_script_target;
        let dir = fresh_temp_dir("poka");
        std::fs::write(dir.join("app.py"), "print(1)\n").unwrap();
        let at = |cmd: &str| missing_script_target(cmd, &dir);

        // Interpreter + a script that doesn't exist -> flagged.
        assert_eq!(at("python3 ghost.py").as_deref(), Some("ghost.py"));
        assert_eq!(at("node server.js").as_deref(), Some("server.js"));
        assert_eq!(at("./run.sh").as_deref(), Some("./run.sh"));
        // Interpreter given by absolute path still matches.
        assert_eq!(at("/usr/bin/python3 ghost.py").as_deref(), Some("ghost.py"));

        // The script exists -> not flagged (flags between interpreter and script ok).
        assert!(at("python3 app.py").is_none());
        assert!(at("python3 -u app.py").is_none());

        // No file argument, a -m module, a subcommand, or a non-script -> never flagged.
        for ok in [
            "python3 -c \"print(1)\"",
            "python3 -m pytest",
            "cargo check",
            "make",
            "godot --headless --check-only",
            "ls -la",
        ] {
            assert!(at(ok).is_none(), "{ok} should not be flagged");
        }
    }

    #[tokio::test]
    async fn smoke_run_on_missing_file_is_rejected_with_guidance() {
        let dir = fresh_temp_dir("ghostrun");
        let mut agent = scripted_agent(dir, vec![]);
        let mut args = std::collections::HashMap::new();
        args.insert("command".to_string(), json!("python3 ghost.py"));
        let err = agent.invoke_tool("smoke_run", args).await.unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("ghost.py") && msg.contains("does not exist") && msg.contains("write_file"),
            "got: {msg}"
        );
    }

    #[tokio::test]
    async fn bash_allows_an_existing_script() {
        let dir = fresh_temp_dir("realrun");
        std::fs::write(dir.join("ok.sh"), "echo hi\n").unwrap();
        let mut agent = scripted_agent(dir, vec![]);
        let mut args = std::collections::HashMap::new();
        args.insert("command".to_string(), json!("sh -n ok.sh"));
        // File exists -> precheck passes; `sh -n` runs and reports no problem.
        let out = agent.invoke_tool("bash", args).await.unwrap();
        assert!(!out.contains("does not exist"), "got: {out}");
    }

    #[test]
    fn shell_quote_wraps_and_escapes() {
        use super::shell_quote;
        assert_eq!(shell_quote("/a/b.py"), "'/a/b.py'");
        assert_eq!(shell_quote("o'brien.py"), r"'o'\''brien.py'");
    }

    #[test]
    fn verifier_unavailable_detects_only_a_missing_toolchain() {
        use super::verifier_unavailable;
        // Both phrasings: smoke_run ("exit code 127") and bash ("exited with code 127").
        assert!(verifier_unavailable("SMOKE FAILED ... exit code 127 ..."));
        assert!(verifier_unavailable("Command exited with code 127:\nsh: cargo: not found"));
        assert!(verifier_unavailable("sh: python3: command not found"));
        // A real crash (syntax error, exit 1) must NOT be treated as unavailable.
        assert!(!verifier_unavailable("SMOKE FAILED ... exit code 1 ... SyntaxError"));
    }

    #[test]
    fn update_verify_state_does_not_credit_arbitrary_smoke_output() {
        let dir = fresh_temp_dir("vstate");
        let agent = agent_rooted_at(dir.clone(), false);
        let root = std::fs::canonicalize(&dir).unwrap();
        let mut pending = Vec::new();

        // A successful write of a .py file is tracked (by absolute path).
        agent.update_verify_state(&write_call("1", "main.py", "x"), "Wrote 1 byte", &mut pending);
        assert_eq!(pending, vec![root.join("main.py")]);

        // A failed write is not tracked.
        agent.update_verify_state(
            &write_call("2", "other.py", "x"),
            "Error: permission denied",
            &mut pending,
        );
        assert_eq!(pending.len(), 1);

        // A non-runnable file is ignored.
        agent.update_verify_state(&write_call("3", "README.md", "x"), "Wrote", &mut pending);
        assert_eq!(pending.len(), 1);

        // A smoke run does not establish coverage; the harness verifies changes.
        let smoke = ToolCall {
            id: "4".into(),
            name: "smoke_run".into(),
            arguments: json!({ "command": "python3 main.py" }),
        };
        agent.update_verify_state(&smoke, "SMOKE OK: `python3 main.py` exited 0.", &mut pending);
        assert_eq!(pending, vec![root.join("main.py")]);
    }

    #[test]
    fn deletion_does_not_erase_outstanding_verification() {
        let dir = fresh_temp_dir("vdel");
        let agent = agent_rooted_at(dir.clone(), false);
        let root = std::fs::canonicalize(&dir).unwrap();
        let mut pending = vec![root.join("main.py")];
        let del = ToolCall {
            id: "1".into(),
            name: "delete_file".into(),
            arguments: json!({ "path": "main.py" }),
        };
        agent.update_verify_state(&del, "Deleted", &mut pending);
        assert_eq!(pending, vec![root.join("main.py")]);
    }

    #[tokio::test]
    async fn verify_gate_ignores_non_runnable_files() {
        let dir = fresh_temp_dir("md");
        let responses = vec![
            response("", vec![write_call("1", "NOTES.md", "# notes\n")]),
            response("Wrote the notes.", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);
        // No checkable file written: the gate must accept cleanly, no extra turn.
        let result = agent.run_turn("write notes").await.unwrap();
        assert_eq!(result, "Wrote the notes.");
    }

    #[tokio::test]
    async fn verify_gate_is_a_noop_when_disabled() {
        let dir = fresh_temp_dir("disabled");
        let responses = vec![
            response("", vec![write_call("1", "app.py", "print('hi')\n")]),
            response("Done.", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);
        agent.set_verify(false);
        // With the gate off, the .py is never checked: the answer passes through.
        let result = agent.run_turn("write app.py").await.unwrap();
        assert_eq!(result, "Done.");
    }

    #[tokio::test]
    async fn verify_gate_annotates_when_shell_disabled() {
        let dir = fresh_temp_dir("noshell");
        let responses = vec![
            response("", vec![write_call("1", "app.py", "print('hi')\n")]),
            response("All done!", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);
        agent.set_allow_shell(false);
        // Can't run a checker, so accept but mark it honestly unverified.
        let result = agent.run_turn("write app.py").await.unwrap();
        assert!(result.starts_with("All done!"), "got: {result}");
        assert!(result.contains("could not verify"), "got: {result}");
        assert!(result.to_lowercase().contains("disabled"), "got: {result}");
    }

    #[tokio::test]
    async fn verify_gate_blocks_then_accepts_after_fix() {
        if !python3_available() {
            eprintln!("skipping verify_gate_blocks_then_accepts_after_fix: python3 not on PATH");
            return;
        }
        let dir = fresh_temp_dir("blockfix");
        let responses = vec![
            // 1) write a syntactically broken Python file
            response("", vec![write_call("1", "app.py", "def broken(:\n    pass\n")]),
            // 2) prematurely declare success -> gate runs python3, it FAILS
            response("It works!", vec![]),
            // 3) fix the file
            response("", vec![write_call("2", "app.py", "print('verified')\n")]),
            // 4) declare success -> gate runs python3, it PASSES
            response("Fixed and verified.", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);

        let result = agent.run_turn("write app.py").await.unwrap();
        assert_eq!(result, "Fixed and verified.");

        // The raw failure (CRITIC feedback) must have reached the conversation.
        let msgs = agent.conversation.get_messages();
        assert!(
            msgs.iter()
                .any(|m| m.content.contains("[verify]") && m.content.contains("SMOKE FAILED")),
            "the raw verifier failure should have been fed back to the model"
        );
    }

    #[tokio::test]
    async fn verify_gate_respects_retry_budget() {
        if !python3_available() {
            eprintln!("skipping verify_gate_respects_retry_budget: python3 not on PATH");
            return;
        }
        let dir = fresh_temp_dir("budget");
        let responses = vec![
            response("", vec![write_call("1", "app.py", "def broken(:\n")]),
            // Insist it's done without fixing, twice.
            response("Done.", vec![]),
            response("Still done.", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);
        agent.set_max_verify_retries(1);

        let result = agent.run_turn("write app.py").await.unwrap();
        // Budget exhausted after one failed re-run: accept, but annotate honestly.
        assert!(result.starts_with("Still done."), "got: {result}");
        assert!(result.contains("could not verify"), "got: {result}");
        assert!(result.contains("still failed"), "got: {result}");
    }

    #[tokio::test]
    async fn verify_gate_check_kind_blocks_then_accepts_after_fix() {
        // Exercises a Check-kind verifier end to end with `sh -n` (universally
        // available, no python/cargo needed): a broken script blocks the finish,
        // a fix lets it through, and the raw failure is fed back.
        let dir = fresh_temp_dir("shcheck");
        let responses = vec![
            response("", vec![write_call("1", "run.sh", "if true\n")]), // missing then/fi
            response("done", vec![]),                                   // gate: `sh -n` fails
            response("", vec![write_call("2", "run.sh", "echo ok\n")]), // fix
            response("fixed", vec![]),                                  // gate: `sh -n` passes
        ];
        let mut agent = scripted_agent(dir, responses);

        let result = agent.run_turn("write a shell script").await.unwrap();
        assert_eq!(result, "fixed");
        let msgs = agent.conversation.get_messages();
        assert!(
            msgs.iter().any(|m| m.content.contains("[verify]")
                && m.content.contains("Command exited with code")),
            "the raw check failure should have been fed back"
        );
    }

    #[tokio::test]
    async fn verify_gate_override_is_used_instead_of_autodetect() {
        // With an override set, the gate runs it — not the (broken) python file —
        // so a passing override lets the finish through without running the code.
        let dir = fresh_temp_dir("ovrun");
        let responses = vec![
            response("", vec![write_call("1", "app.py", "def broken(:\n")]), // would fail if run
            response("shipped", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);
        agent.set_verify_cmd(Some("true".to_string())); // always passes
        let result = agent.run_turn("write app.py").await.unwrap();
        assert_eq!(result, "shipped");
    }

    #[tokio::test]
    async fn disabled_tools_are_blocked_at_dispatch() {
        let dir = fresh_temp_dir("dispatch-policy");
        let mut agent = scripted_agent(dir, vec![]);
        agent.set_allow_shell(false);
        agent.set_confine(true);
        for name in ["bash", "smoke_run", "git", "git_status", "git_diff", "git_log", "git_add", "git_commit", "search_docs"] {
            let err = agent.invoke_tool(name, HashMap::new()).await.unwrap_err();
            assert!(err.to_string().contains("disabled"), "{name}: {err}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn recursive_tools_do_not_follow_symlinks_or_read_credentials() {
        use std::os::unix::fs::symlink;
        let dir = fresh_temp_dir("recursive-policy");
        let outside = fresh_temp_dir("recursive-outside");
        std::fs::write(outside.join("outside.txt"), "OUTSIDE_MARKER").unwrap();
        std::fs::write(dir.join("key.openai"), "SECRET_MARKER").unwrap();
        std::fs::write(dir.join("safe.txt"), "SAFE_MARKER").unwrap();
        symlink(&outside, dir.join("escape")).unwrap();
        symlink(&dir, dir.join("cycle")).unwrap();
        symlink(dir.join("key.openai"), dir.join("alias.txt")).unwrap();
        let mut agent = scripted_agent(dir, vec![]);
        agent.set_confine(true);
        agent.set_allow_shell(false);
        let out = agent.execute_command("grep(path='.', pattern='MARKER')").await.unwrap();
        assert!(out.contains("SAFE_MARKER"));
        assert!(!out.contains("SECRET_MARKER"));
        assert!(!out.contains("OUTSIDE_MARKER"));
        let out = agent.execute_command("list_files(path='.', recursive=true)").await.unwrap();
        assert!(!out.contains("outside.txt"));
        assert!(agent.execute_command("read_file(path='escape/outside.txt')").await.is_err());
        assert!(agent.execute_command("read_file(path='alias.txt')").await.is_err());
        assert!(agent.execute_command("grep(path='key.openai', pattern='MARKER')").await.is_err());
    }

    #[tokio::test]
    async fn denied_writes_and_deletes_do_not_change_verification_state() {
        let dir = fresh_temp_dir("denied-accounting");
        let agent = agent_rooted_at(dir.clone(), false);
        let mut pending = vec![dir.join("existing.py")];
        agent.update_verify_state(&write_call("1", "new.py", "x"), "Error: declined", &mut pending);
        let delete = ToolCall { id: "2".into(), name: "delete_file".into(), arguments: json!({"path":"existing.py"}) };
        agent.update_verify_state(&delete, "Error: denied", &mut pending);
        assert_eq!(pending, vec![dir.join("existing.py")]);
    }

    #[tokio::test]
    async fn verification_checks_every_file_and_retains_failed_coverage() {
        let dir = fresh_temp_dir("verify-multiple");
        std::fs::write(dir.join("bad.sh"), "if true\n").unwrap();
        std::fs::write(dir.join("good.sh"), "echo ok\n").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);
        let mut pending = vec![dir.join("bad.sh"), dir.join("good.sh")];
        let mut budget = 2;
        let result = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
        assert!(matches!(result, GateOutcome::Retry(_)));
        assert_eq!(pending, vec![dir.join("bad.sh")]);
        std::fs::write(dir.join("bad.sh"), "echo fixed\n").unwrap();
        assert!(matches!(agent.run_verify_gate(&mut pending, &mut budget, &mut None).await, GateOutcome::Accept(None)));
        assert!(pending.is_empty());
    }

    #[tokio::test]
    async fn shell_writes_are_verified_even_when_the_command_fails() {
        let dir = fresh_temp_dir("shell-accounting");
        let mut agent = scripted_agent(dir.clone(), vec![
            response("", vec![ToolCall { id: "1".into(), name: "bash".into(), arguments: json!({"command":"printf 'if true\\n' > broken.sh; exit 1"}) }]),
            response("done", vec![]),
            response("fixed", vec![write_call("2", "broken.sh", "echo fixed\n")]),
            response("verified", vec![]),
        ]);
        assert_eq!(agent.run_turn("write a script").await.unwrap(), "verified");
        assert!(agent.conversation.get_messages().iter().any(|m| m.content.contains("[verify]")));
        assert!(agent.pending_verification().is_empty());
    }

    #[tokio::test]
    async fn explicit_commands_propagate_failures_and_verify_edits() {
        let dir = fresh_temp_dir("direct-failures");
        let mut agent = scripted_agent(dir, vec![]);
        assert!(agent.execute_command("read_file(path='missing.txt')").await.is_err());
        assert!(agent.execute_command("bash(command='exit 7')").await.is_err());
        assert!(agent.execute_command("bash(command=\"printf 'if true\\n' > broken.sh\")").await.is_err());
        assert_eq!(agent.pending_verification().len(), 1);
    }

    #[test]
    fn project_checks_do_not_cover_external_sources() {
        let dir = fresh_temp_dir("external-coverage");
        std::fs::write(dir.join("Cargo.toml"), "[package]").unwrap();
        let agent = agent_rooted_at(dir.clone(), false);
        assert!(agent.choose_verifier(&[pb("/outside/external.rs")]).is_none());
        assert_eq!(agent.choose_verifier(&[dir.join("Cargo.toml")]).unwrap().0, "cargo check");
    }

    #[tokio::test]
    async fn verifier_cannot_credit_source_it_changed() {
        let dir = fresh_temp_dir("mutating-verifier");
        std::fs::write(dir.join("run.sh"), "echo ok\n").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);
        agent.set_verify_cmd(Some("printf 'if true\\n' > run.sh".into()));
        let mut pending = vec![dir.join("run.sh")];
        assert!(matches!(agent.run_verify_gate(&mut pending, &mut 1, &mut None).await, GateOutcome::Retry(_)));
        assert_eq!(pending, vec![dir.join("run.sh")]);
    }

    #[tokio::test]
    async fn incomplete_source_scan_never_accepts_a_clean_finish() {
        let dir = fresh_temp_dir("incomplete-scan");
        let mut agent = scripted_agent(dir, vec![]);
        agent.session.verification.as_mut().unwrap().scan_incomplete = true;
        assert!(matches!(agent.run_verify_gate(&mut vec![], &mut 1, &mut None).await, GateOutcome::Accept(Some(_))));
    }

    #[tokio::test]
    async fn autosave_failure_is_reported_without_discarding_conversation() {
        let mut agent = scripted_agent(fresh_temp_dir("save-failure"), vec![response("answer", vec![])]);
        agent.set_auto_save(true);
        agent.session.id = "../invalid".into();
        let error = agent.run_turn("question").await.unwrap_err();
        assert!(format!("{error:#}").contains("Failed to auto-save session"));
        assert!(agent.conversation.get_messages().iter().any(|m| m.content == "answer"));
    }

    fn saved_session(agent: &Agent) -> crate::session::Session {
        serde_json::from_slice(&serde_json::to_vec(&agent.session).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn failed_verification_survives_restart_and_clears_after_fix() {
        let dir = fresh_temp_dir("persistent-failure");
        let mut first = scripted_agent(dir.clone(), vec![]);
        assert!(first.execute_command("write_file(path='run.sh', content='if true')").await.is_err());
        assert_eq!(first.session.verification.as_ref().unwrap().pending_files, vec![pb("run.sh")]);
        let session = saved_session(&first);
        let mut resumed = scripted_agent(dir, vec![]);
        resumed.resume(session).unwrap();
        assert!(resumed.execute_command("list_files(path='.')").await.is_err());
        resumed.execute_command("write_file(path='run.sh',content='echo ok',overwrite=true)").await.unwrap();
        assert!(resumed.pending_verification().is_empty());
        let hash = &resumed.session.verification.as_ref().unwrap().source_hashes[&pb("run.sh")];
        assert_eq!(hash.len(), 64);
    }

    #[tokio::test]
    async fn changes_while_stopped_invalidate_prior_coverage() {
        let dir = fresh_temp_dir("persistent-external");
        let mut first = scripted_agent(dir.clone(), vec![]);
        first.execute_command("write_file(path='run.sh',content='echo ok')").await.unwrap();
        let session = saved_session(&first);
        std::fs::write(dir.join("run.sh"), "if true\n").unwrap();
        std::fs::write(dir.join("added.sh"), "echo added\n").unwrap();
        let mut resumed = scripted_agent(dir.clone(), vec![]);
        resumed.resume(session).unwrap();
        assert!(resumed.pending_verification().contains(&dir.join("run.sh")));
        assert!(resumed.pending_verification().contains(&dir.join("added.sh")));
        assert!(resumed.execute_command("list_files(path='.')").await.is_err());
    }

    #[test]
    fn resume_detects_deleted_sources_and_new_conversation_keeps_pending_work() {
        let dir = fresh_temp_dir("persistent-delete");
        std::fs::write(dir.join("module.rs"), "fn main() {}\n").unwrap();
        let first = scripted_agent(dir.clone(), vec![]);
        let session = saved_session(&first);
        std::fs::remove_file(dir.join("module.rs")).unwrap();
        let mut resumed = scripted_agent(dir.clone(), vec![]);
        resumed.resume(session).unwrap();
        assert_eq!(resumed.pending_verification(), vec![dir.join("module.rs")]);
        let old_id = resumed.session_id().to_owned();
        resumed.new_session().unwrap();
        assert_ne!(resumed.session_id(), old_id);
        assert_eq!(resumed.pending_verification(), vec![dir.join("module.rs")]);
    }

    #[test]
    fn restored_verification_rejects_wrong_root_bad_paths_and_bad_hashes() {
        let dir = fresh_temp_dir("persistent-invalid");
        let first = scripted_agent(dir.clone(), vec![]);
        let mut resumed = scripted_agent(dir.clone(), vec![]);
        let mut wrong = saved_session(&first);
        wrong.verification.as_mut().unwrap().project_root = fresh_temp_dir("other-project");
        assert!(resumed.resume(wrong).unwrap_err().to_string().contains("different project"));
        for path in [pb("../outside.sh"), pb("/tmp/outside.sh"), pb(""), pb("key.mistral")] {
            let mut invalid = saved_session(&first);
            invalid.verification.as_mut().unwrap().pending_files = vec![path.clone()];
            assert!(resumed.resume(invalid).is_err(), "pending {path:?}");
            let mut invalid = saved_session(&first);
            invalid.verification.as_mut().unwrap().source_hashes.insert(path.clone(), "a".repeat(64));
            assert!(resumed.resume(invalid).is_err(), "snapshot {path:?}");
        }
        let mut invalid = saved_session(&first);
        invalid.verification.as_mut().unwrap().source_hashes.insert(pb("run.sh"), "not-sha256".into());
        assert!(resumed.resume(invalid).unwrap_err().to_string().contains("SHA-256"));
        assert!(resumed.pending_verification().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn restored_paths_cannot_follow_new_symlinks() {
        let dir = fresh_temp_dir("persistent-symlink");
        std::fs::write(dir.join("run.sh"), "echo ok\n").unwrap();
        let first = scripted_agent(dir.clone(), vec![]);
        let session = saved_session(&first);
        let outside = fresh_temp_dir("persistent-symlink-outside");
        std::fs::write(outside.join("run.sh"), "echo outside\n").unwrap();
        std::fs::remove_file(dir.join("run.sh")).unwrap();
        std::os::unix::fs::symlink(outside.join("run.sh"), dir.join("run.sh")).unwrap();
        let mut resumed = scripted_agent(dir, vec![]);
        assert!(resumed.resume(session).is_err());
    }

    #[tokio::test]
    async fn legacy_and_incomplete_records_never_restore_an_implicit_success() {
        let dir = fresh_temp_dir("persistent-legacy");
        std::fs::write(dir.join("run.sh"), "if true\n").unwrap();
        let first = scripted_agent(dir.clone(), vec![]);
        let mut legacy = saved_session(&first);
        legacy.verification = None;
        let mut resumed = scripted_agent(dir.clone(), vec![]);
        resumed.resume(legacy).unwrap();
        assert_eq!(resumed.pending_verification(), vec![dir.join("run.sh")]);
        assert!(resumed.execute_command("list_files(path='.')").await.is_err());
        let mut incomplete = saved_session(&first);
        incomplete.verification.as_mut().unwrap().scan_incomplete = true;
        resumed.resume(incomplete).unwrap();
        assert!(resumed.execute_command("list_files(path='.')").await.is_err());
        assert!(resumed.session.verification.as_ref().unwrap().scan_incomplete);
    }

    #[tokio::test]
    async fn disabling_checks_still_tracks_shell_changes_for_the_next_session() {
        let dir = fresh_temp_dir("persistent-disabled");
        let mut first = scripted_agent(dir.clone(), vec![]);
        first.set_verify(false);
        first.execute_command("bash(command=\"printf 'if true\\n' > run.sh\")").await.unwrap();
        assert_eq!(first.pending_verification(), vec![dir.join("run.sh")]);
        let mut resumed = scripted_agent(dir, vec![]);
        resumed.resume(saved_session(&first)).unwrap();
        assert!(resumed.execute_command("list_files(path='.')").await.is_err());
    }

    #[test]
    fn source_fingerprints_use_stable_sha256() {
        let dir = fresh_temp_dir("persistent-digest");
        std::fs::write(dir.join("test.sh"), "abc").unwrap();
        let agent = scripted_agent(dir, vec![]);
        assert_eq!(agent.session.verification.as_ref().unwrap().source_hashes[&pb("test.sh")],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[tokio::test]
    async fn complete_rescan_requires_fresh_checks_before_clearing_failure() {
        let dir = fresh_temp_dir("scan-recovery");
        std::fs::write(dir.join("first.sh"), "echo first\n").unwrap();
        std::fs::write(dir.join("second.sh"), "echo second\n").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);
        let moved = dir.with_extension("moved");
        std::fs::rename(&dir, &moved).unwrap();
        agent.refresh_verification();
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
        assert!(!agent.recovery_ready);
        std::fs::rename(&moved, &dir).unwrap();
        agent.refresh_verification();
        assert!(agent.recovery_ready);
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
        assert_eq!(agent.pending_verification().len(), 2);
        agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(agent.pending_verification().is_empty());
        assert!(!agent.session.verification.as_ref().unwrap().scan_incomplete);
    }

    #[tokio::test]
    async fn recovery_failure_stays_dirty_across_restart_then_recovers_after_fix() {
        let dir = fresh_temp_dir("recovery-failure");
        std::fs::write(dir.join("a_bad.sh"), "if true\n").unwrap();
        std::fs::write(dir.join("z_good.sh"), "echo ok\n").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);
        agent.session.verification.as_mut().unwrap().scan_incomplete = true;
        assert!(agent.execute_command("list_files(path='.')").await.is_err());
        assert_eq!(agent.pending_verification(), vec![dir.join("a_bad.sh")]);
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
        let mut resumed = scripted_agent(dir.clone(), vec![]);
        resumed.resume(saved_session(&agent)).unwrap();
        assert_eq!(resumed.pending_verification().len(), 2);
        resumed.execute_command("write_file(path='a_bad.sh',content='echo fixed',overwrite=true)").await.unwrap();
        assert!(resumed.pending_verification().is_empty());
        assert!(!resumed.session.verification.as_ref().unwrap().scan_incomplete);
    }

    #[tokio::test]
    async fn recovery_is_not_cleared_by_disabled_or_missing_checkers() {
        let dir = fresh_temp_dir("recovery-disabled");
        std::fs::write(dir.join("app.go"), "package main\n").unwrap();
        let mut agent = scripted_agent(dir, vec![]);
        agent.session.verification.as_mut().unwrap().scan_incomplete = true;
        agent.set_verify(false);
        agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
        agent.set_verify(true);
        agent.set_allow_shell(false);
        assert!(agent.execute_command("list_files(path='.')").await.unwrap().contains("could not verify"));
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
        agent.set_allow_shell(true);
        assert!(agent.execute_command("list_files(path='.')").await.unwrap().contains("could not verify"));
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
        agent.set_verify_cmd(Some("true".into()));
        agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(!agent.session.verification.as_ref().unwrap().scan_incomplete);
    }

    #[tokio::test]
    async fn project_recovery_cannot_clear_untracked_external_changes() {
        let dir = fresh_temp_dir("recovery-external");
        let mut agent = scripted_agent(dir, vec![]);
        let state = agent.session.verification.as_mut().unwrap();
        state.scan_incomplete = true;
        state.untracked_changes = true;
        agent.set_verify_cmd(Some("true".into()));
        let answer = agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(answer.contains("outside snapshot coverage"));
        assert!(agent.session.verification.as_ref().unwrap().scan_incomplete);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn transient_unsafe_source_path_can_recover_without_running_it() {
        let dir = fresh_temp_dir("recovery-path");
        let outside = fresh_temp_dir("recovery-path-outside");
        std::fs::write(dir.join("run.sh"), "echo safe\n").unwrap();
        std::fs::write(outside.join("run.sh"), "touch MUST_NOT_RUN\n").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);
        std::fs::remove_file(dir.join("run.sh")).unwrap();
        std::os::unix::fs::symlink(outside.join("run.sh"), dir.join("run.sh")).unwrap();
        let answer = agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(answer.contains("could not verify"));
        assert!(!agent.session.verification.as_ref().unwrap().untracked_changes);
        std::fs::remove_file(dir.join("run.sh")).unwrap();
        std::fs::write(dir.join("run.sh"), "echo restored\n").unwrap();
        agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(!agent.session.verification.as_ref().unwrap().scan_incomplete);
        assert!(!dir.join("MUST_NOT_RUN").exists());
    }

    #[tokio::test]
    async fn checkpoint_resume_repairs_missing_tool_results_without_replaying() {
        let dir = fresh_temp_dir("resume-checkpoint");
        std::fs::write(dir.join("run.sh"), "echo ok\n").unwrap();
        let first = scripted_agent(dir.clone(), vec![]);
        let mut session = saved_session(&first);
        session.messages.push(Message::assistant_tool_calls("", vec![
            ToolCall { id:"done".into(), name:"read_file".into(), arguments:json!({"path":"run.sh"}) },
            ToolCall { id:"unknown".into(), name:"bash".into(), arguments:json!({"command":"touch MUST_NOT_REPLAY"}) },
        ]));
        session.messages.push(Message::tool_result("done", "read_file", "known output"));
        session.verification.as_mut().unwrap().checkpoint = Some(crate::session::VerificationCheckpoint { tool:"bash".into() });
        let mut resumed = scripted_agent(dir.clone(), vec![]);
        resumed.resume(session).unwrap();
        let messages = resumed.conversation.get_messages();
        let repaired = messages.iter().filter(|m| m.tool_call_id.as_deref() == Some("unknown")).collect::<Vec<_>>();
        assert_eq!(repaired.len(), 1);
        assert!(repaired[0].content.contains("not replayed"));
        assert!(resumed.session.verification.as_ref().unwrap().scan_incomplete);
        resumed.execute_command("list_files(path='.')").await.unwrap();
        assert!(!resumed.session.verification.as_ref().unwrap().scan_incomplete);
        assert!(!dir.join("MUST_NOT_REPLAY").exists());
    }

    #[tokio::test]
    async fn checkpoint_failure_blocks_mutation_and_no_save_opts_out() {
        let dir = fresh_temp_dir("checkpoint-failure");
        let mut agent = scripted_agent(dir.clone(), vec![]);
        agent.set_auto_save(true);
        agent.session.id = "../invalid".into();
        let error = agent.execute_command("write_file(path='run.sh',content='echo ok')").await.unwrap_err();
        assert!(format!("{error:#}").contains("checkpoint failed"));
        assert!(!dir.join("run.sh").exists());
        agent.set_auto_save(false);
        agent.execute_command("write_file(path='run.sh',content='echo ok')").await.unwrap();
        assert!(dir.join("run.sh").exists());
        assert!(agent.session.verification.as_ref().unwrap().checkpoint.is_none());
    }

    /// Runs in a child harness so CRICKET_HOME never changes in the test process.
    #[tokio::test]
    async fn checkpoint_probe_subprocess() {
        if std::env::var("CRICKET_CHECKPOINT_TEST").as_deref() != Ok("yes") { return; }
        struct Probe { session_path: std::path::PathBuf }
        #[async_trait]
        impl crate::tools::Tool for Probe {
            fn name(&self) -> &str { "checkpoint_probe" }
            fn description(&self) -> &str { "inspect checkpoint" }
            fn parameters(&self) -> &str { "{}" }
            fn is_destructive(&self) -> bool { true }
            async fn execute(&self, _: HashMap<String, serde_json::Value>) -> Result<String> {
                let stored: crate::session::Session = serde_json::from_slice(&std::fs::read(&self.session_path)?)?;
                assert_eq!(stored.verification.unwrap().checkpoint.unwrap().tool, "checkpoint_probe");
                Ok("checkpoint existed before execution".into())
            }
        }
        let root = crate::session::cricket_home().join("project");
        std::fs::create_dir_all(&root).unwrap();
        let mut agent = scripted_agent(root, vec![]);
        agent.set_auto_save(true);
        let path = agent.session.path();
        assert!(!path.exists());
        agent.tool_registry.register(Arc::new(Probe { session_path: path.clone() }));
        agent.execute_command("checkpoint_probe()").await.unwrap();
        let stored: crate::session::Session = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert!(stored.verification.unwrap().checkpoint.is_none());
    }

    #[test]
    fn checkpoint_is_durable_before_the_first_mutating_operation() {
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "agent::tests::checkpoint_probe_subprocess", "--nocapture"])
            .env("CRICKET_HOME", dir.path())
            .env("CRICKET_CHECKPOINT_TEST", "yes")
            .output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    }

    // ---- Receipts ----

    use crate::receipt::{ChangeKind, CheckOrigin, ReceiptStatus};

    #[tokio::test]
    async fn receipt_for_read_only_turn_reports_no_changes() {
        let dir = fresh_temp_dir("rcpt-qa");
        std::fs::write(dir.join("notes.txt"), "hello\n").unwrap();
        let read = ToolCall {
            id: "1".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "notes.txt" }),
        };
        let mut answer = response("It says hello.", vec![]);
        answer.usage = Some(crate::llm::Usage { prompt_tokens: 120, completion_tokens: 7, total_tokens: 127 });
        let mut agent = scripted_agent(dir, vec![response("", vec![read]), answer]);

        agent.run_turn("what is in notes.txt?").await.unwrap();
        let receipt = agent.take_receipt().expect("a receipt for the turn");
        assert_eq!(receipt.status, ReceiptStatus::NoChanges);
        assert_eq!(receipt.tool_calls, 1);
        assert!(receipt.changes.is_empty() && receipt.checks.is_empty());
        assert_eq!((receipt.prompt_tokens, receipt.completion_tokens), (120, 7));
        assert!(agent.take_receipt().is_none(), "a receipt is handed over once");
    }

    #[tokio::test]
    async fn receipt_records_created_file_and_passing_gate_check() {
        if !python3_available() {
            eprintln!("skipping receipt_records_created_file_and_passing_gate_check: python3 not on PATH");
            return;
        }
        let dir = fresh_temp_dir("rcpt-ok");
        let responses = vec![
            response("", vec![write_call("1", "app.py", "x = 1\nprint(x)\n")]),
            response("Done.", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);

        agent.run_turn("write app.py").await.unwrap();
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.changes.len(), 1);
        let change = &receipt.changes[0];
        assert_eq!(change.path, pb("app.py"));
        assert_eq!(change.kind, ChangeKind::Created);
        assert_eq!((change.added, change.removed), (Some(2), Some(0)));
        assert_eq!(receipt.checks.len(), 1);
        assert_eq!(receipt.checks[0].origin, CheckOrigin::Gate);
        assert!(receipt.checks[0].passed);
        assert_eq!(receipt.checks[0].command, "python3 'app.py'");
        assert_eq!(receipt.status, ReceiptStatus::Verified);
        assert_eq!(receipt.verified_counts(), (1, 1));
    }

    #[tokio::test]
    async fn receipt_marks_exhausted_gate_failure_unverified() {
        if !python3_available() {
            eprintln!("skipping receipt_marks_exhausted_gate_failure_unverified: python3 not on PATH");
            return;
        }
        let dir = fresh_temp_dir("rcpt-fail");
        let responses = vec![
            response("", vec![write_call("1", "app.py", "def broken(:\n")]),
            response("Done.", vec![]),
            response("Still done.", vec![]),
        ];
        let mut agent = scripted_agent(dir, responses);
        agent.set_max_verify_retries(1);

        agent.run_turn("write app.py").await.unwrap();
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert_eq!(receipt.unverified.len(), 1);
        assert_eq!(receipt.unverified[0].path, pb("app.py"));
        let reason = &receipt.unverified[0].reason;
        assert!(reason.starts_with("the last check still failed (SyntaxError"), "diagnosis line, not the banner: {reason}");
        assert!(receipt.checks.iter().all(|c| c.origin == CheckOrigin::Gate && !c.passed));
        assert_eq!(receipt.verified_counts(), (0, 1));
    }

    #[tokio::test]
    async fn receipt_covers_direct_tool_calls() {
        let dir = fresh_temp_dir("rcpt-direct");
        let mut agent = scripted_agent(dir, vec![]);

        agent.execute_command("write_file(path='notes.md', content='a\nb\n')").await.unwrap();
        let receipt = agent.take_receipt().expect("direct calls produce a receipt");
        assert_eq!(receipt.tool_calls, 1);
        assert_eq!(receipt.changes.len(), 1);
        assert_eq!(receipt.changes[0].path, pb("notes.md"));
        assert_eq!(receipt.changes[0].kind, ChangeKind::Created);
        assert_eq!(receipt.status, ReceiptStatus::Verified, "non-source files need no check");
    }

    #[tokio::test]
    async fn receipt_counts_edit_lines_and_shell_changes() {
        let dir = fresh_temp_dir("rcpt-edit");
        std::fs::write(dir.join("notes.md"), "one\ntwo\nthree\n").unwrap();
        let edit = ToolCall {
            id: "1".into(),
            name: "edit_file".into(),
            arguments: json!({ "path": "notes.md", "old_string": "two\n", "new_string": "2\n2b\n" }),
        };
        let shell = ToolCall {
            id: "2".into(),
            name: "bash".into(),
            arguments: json!({ "command": "printf 'echo hi\\n' > run.sh" }),
        };
        let mut agent = scripted_agent(dir, vec![response("", vec![edit, shell]), response("Edited.", vec![])]);

        agent.run_turn("edit notes.md").await.unwrap();
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.tool_calls, 2);
        let edited = receipt.changes.iter().find(|c| c.path == pb("notes.md")).unwrap();
        assert_eq!(edited.kind, ChangeKind::Edited);
        assert_eq!((edited.added, edited.removed), (Some(2), Some(1)));
        let shell = receipt.changes.iter().find(|c| c.path == pb("run.sh")).unwrap();
        assert_eq!((shell.kind.clone(), shell.added), (ChangeKind::Shell, None));
        // The gate's `sh -n run.sh` covers the shell-made script.
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        assert_eq!(receipt.checks.len(), 1);
    }

    #[tokio::test]
    async fn receipt_reports_unverified_when_read_only_turn_has_pending_files() {
        let dir = fresh_temp_dir("rcpt-pending-readonly");
        std::fs::write(dir.join("notes.txt"), "hello\n").unwrap();

        // Turn 1 writes an uncheckable source file, leaving it pending in the saved session.
        let mut first = scripted_agent(
            dir.clone(),
            vec![
                response("", vec![write_call("1", "app.go", "package main\nfunc main() {}\n")]),
                response("Wrote app.go.", vec![]),
            ],
        );
        first.run_turn("write app.go").await.unwrap();
        assert!(first.last_turn_unverified());
        let saved = saved_session(&first);

        // Turn 2 resumes the session and only reads a file — no edits this turn,
        // yet app.go from the resumed session remains unverified.
        let read = ToolCall {
            id: "2".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "notes.txt" }),
        };
        let mut resumed = scripted_agent(
            dir,
            vec![response("", vec![read]), response("It says hello.", vec![])],
        );
        resumed.resume(saved).unwrap();
        resumed.run_turn("read notes.txt").await.unwrap();

        assert!(resumed.last_turn_unverified());
        let receipt = resumed.take_receipt().expect("a receipt for the resumed turn");
        assert!(receipt.changes.is_empty(), "turn made no edits: {receipt:?}");
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert_eq!(receipt.unverified.len(), 1);
        assert_eq!(receipt.unverified[0].path, pb("app.go"));
        assert_eq!(receipt.to_json()["status"], "unverified");
    }

    #[tokio::test]
    async fn receipt_reports_unverified_when_untracked_changes_block_read_only_turn() {
        let dir = fresh_temp_dir("rcpt-untracked-readonly");
        let mut agent = scripted_agent(dir, vec![]);
        let state = agent.session.verification.as_mut().unwrap();
        state.scan_incomplete = true;
        state.untracked_changes = true;
        agent.set_verify_cmd(Some("true".into()));

        agent.execute_command("list_files(path='.')").await.unwrap();
        assert!(agent.last_turn_unverified());
        let receipt = agent.take_receipt().expect("a receipt for the direct call");
        assert!(receipt.changes.is_empty());
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert_eq!(receipt.unverified.len(), 1);
        assert_eq!(receipt.unverified[0].path, pb("."));
        assert!(
            receipt.unverified[0].reason.contains("outside snapshot coverage"),
            "{:?}",
            receipt.unverified
        );
        assert_eq!(receipt.to_json()["status"], "unverified");
    }

    #[tokio::test]
    async fn run_turn_sends_system_prompt_first_with_identity_and_agents_md() {
        let dir = fresh_temp_dir("sysprompt-agents");
        let instructions = "AGENTS-MARKER: always run cargo test before finishing.";
        std::fs::write(dir.join("AGENTS.md"), instructions).unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response("First reply.", vec![]),
                response("Second reply.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: dir.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_save(false);

        // Seed a stale system message in conversation history to confirm
        // run_turn still sends only the single freshly-built system prompt.
        agent
            .conversation
            .set_messages(vec![Message::new("system", "STALE SYSTEM PROMPT")]);

        let reply = agent.run_turn("explain this repo").await.unwrap();
        assert_eq!(reply, "First reply.");

        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let msgs = &seen[0];
        assert_eq!(msgs.len(), 2, "expected [system, user], got: {msgs:?}");
        assert_eq!(msgs[0].role, "system");
        assert!(
            msgs[0].content.contains("You are Cricket"),
            "system prompt missing identity: {}",
            msgs[0].content
        );
        assert!(
            msgs[0].content.contains(instructions),
            "system prompt missing AGENTS.md instructions: {}",
            msgs[0].content
        );
        assert!(
            !msgs[0].content.contains(super::PLAN_MODE_SUFFIX),
            "non-plan turn should not include PLAN_MODE_SUFFIX"
        );
        assert!(
            !msgs[0].content.contains("STALE SYSTEM PROMPT"),
            "stale system prompt should not be used"
        );
        assert_eq!(
            msgs.iter().filter(|m| m.role == "system").count(),
            1,
            "must not send duplicate system messages"
        );
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content, "explain this repo");
        drop(seen);

        // Verify a follow-up turn still leads with the system prompt.
        let reply2 = agent.run_turn("and tests?").await.unwrap();
        assert_eq!(reply2, "Second reply.");
        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1][0].role, "system");
        assert_eq!(seen[1].iter().filter(|m| m.role == "system").count(), 1);
        assert_eq!(seen[1][1].role, "user");
        assert_eq!(seen[1][1].content, "explain this repo");
        assert_eq!(seen[1][2].role, "assistant");
        assert_eq!(seen[1][2].content, "First reply.");
        assert_eq!(seen[1][3].role, "user");
        assert_eq!(seen[1][3].content, "and tests?");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_turn_in_plan_mode_sends_plan_mode_suffix_and_cricket_md() {
        let dir = fresh_temp_dir("sysprompt-plan");
        let instructions = "CRICKET-MARKER: prefer small focused modules.";
        std::fs::write(dir.join("CRICKET.md"), instructions).unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response("1. Inspect\n2. Edit", vec![])])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: dir.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_plan_mode(true);

        let reply = agent.run_turn("plan the refactor").await.unwrap();
        assert_eq!(reply, "1. Inspect\n2. Edit");

        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let msgs = &seen[0];
        assert_eq!(msgs[0].role, "system");
        assert!(
            msgs[0].content.contains("You are Cricket"),
            "system prompt missing identity: {}",
            msgs[0].content
        );
        assert!(
            msgs[0].content.contains(instructions),
            "system prompt missing CRICKET.md instructions: {}",
            msgs[0].content
        );
        assert!(
            msgs[0].content.contains(super::PLAN_MODE_SUFFIX),
            "plan mode system prompt missing PLAN_MODE_SUFFIX: {}",
            msgs[0].content
        );
        assert_eq!(msgs.iter().filter(|m| m.role == "system").count(), 1);
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content, "plan the refactor");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn policy_blocks_before_approval_prompt_for_direct_calls() {
        let parent = fresh_temp_dir("preapproval-direct-parent");
        let dir = parent.join("repo");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = parent.join("outside.txt");
        std::fs::write(&outside, "OUTSIDE_DATA\n").unwrap();
        std::fs::write(dir.join(".env"), "SECRET=123\n").unwrap();
        std::fs::write(dir.join("key.mistral"), "MISTRAL_SECRET\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join(".env"), dir.join("alias.txt")).unwrap();
            std::os::unix::fs::symlink(&outside, dir.join("escape.txt")).unwrap();
        }

        let mut agent = scripted_agent(dir.clone(), vec![]);
        agent.set_auto_approve(false);
        agent.set_allow_shell(false);
        agent.set_confine(true);

        // --no-shell must fail with policy error before reaching approve().
        for cmd in [
            "bash(command='echo hi')",
            "smoke_run(command='echo hi')",
            "git(command='status')",
            "git_add(files='.')",
            "git_commit(message='test')",
        ] {
            let err = format!("{:#}", agent.execute_command(cmd).await.unwrap_err());
            assert!(err.contains("disabled"), "{cmd}: {err}");
            assert!(!err.contains("declined") && !err.contains("Skipped"), "{cmd}: {err}");
        }

        // --confine escape on file tools and shell cwd must fail before approve().
        let outside_str = outside.to_string_lossy();
        for cmd in [
            format!("write_file(path='{outside_str}', content='', overwrite=true)"),
            "edit_file(path='../outside.txt', old_string='OUTSIDE', new_string='X')".to_string(),
            "delete_file(path='../outside.txt')".to_string(),
        ] {
            let err = format!("{:#}", agent.execute_command(&cmd).await.unwrap_err());
            assert!(err.contains("outside the allowed directory"), "{cmd}: {err}");
            assert!(!err.contains("declined") && !err.contains("Skipped"), "{cmd}: {err}");
        }
        #[cfg(unix)]
        {
            let err = format!(
                "{:#}",
                agent
                    .execute_command("edit_file(path='escape.txt', old_string='OUTSIDE', new_string='X')")
                    .await
                    .unwrap_err()
            );
            assert!(err.contains("outside the allowed directory"), "{err}");
            assert!(!err.contains("declined") && !err.contains("Skipped"), "{err}");
        }

        agent.set_allow_shell(true);
        let err = format!(
            "{:#}",
            agent
                .execute_command("bash(command='ls', cwd='..')")
                .await
                .unwrap_err()
        );
        assert!(err.contains("outside the allowed directory"), "{err}");
        assert!(!err.contains("declined") && !err.contains("Skipped"), "{err}");

        // Secret targets must fail before approve() both with and without --confine.
        for confine in [true, false] {
            agent.set_confine(confine);
            let mut cmds = vec![
                "write_file(path='.env', content='', overwrite=true)",
                "edit_file(path='key.mistral', old_string='MISTRAL', new_string='X')",
                "delete_file(path='.env')",
            ];
            #[cfg(unix)]
            cmds.push("write_file(path='alias.txt', content='', overwrite=true)");

            for cmd in cmds {
                let err = format!("{:#}", agent.execute_command(cmd).await.unwrap_err());
                assert!(err.contains("secrets/keys is blocked"), "{cmd} (confine={confine}): {err}");
                assert!(
                    !err.contains("declined") && !err.contains("Skipped"),
                    "{cmd} (confine={confine}): {err}"
                );
            }
        }

        // None of the blocked calls above should ever reach approve() (which would
        // prompt on stdin and return "Skipped: user declined").
        let _ = std::fs::remove_dir_all(&parent);
    }

    #[tokio::test]
    async fn policy_blocks_before_approval_prompt_for_model_tool_calls() {
        let parent = fresh_temp_dir("preapproval-model-parent");
        let dir = parent.join("repo");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = parent.join("outside.txt");
        std::fs::write(&outside, "OUTSIDE_DATA\n").unwrap();
        std::fs::write(dir.join(".env"), "SECRET=123\n").unwrap();
        std::fs::write(dir.join("key.mistral"), "MISTRAL_SECRET\n").unwrap();

        let calls = vec![
            ToolCall {
                id: "c1".into(),
                name: "bash".into(),
                arguments: json!({ "command": "echo hi" }),
            },
            ToolCall {
                id: "c2".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "../outside.txt", "old_string": "OUTSIDE", "new_string": "X" }),
            },
            ToolCall {
                id: "c3".into(),
                name: "write_file".into(),
                arguments: json!({ "path": ".env", "content": "", "overwrite": true }),
            },
            ToolCall {
                id: "c4".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "key.mistral", "old_string": "MISTRAL", "new_string": "X" }),
            },
        ];

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response("", calls),
                response("Understood.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: dir.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_approve(false);
        agent.set_auto_save(false);
        agent.set_allow_shell(false);
        agent.set_confine(true);

        let reply = agent.run_turn("try blocked tools").await.unwrap();
        assert_eq!(reply, "Understood.");

        let seen = mock.seen.lock().unwrap();
        let results: HashMap<String, String> = seen[1]
            .iter()
            .filter(|m| m.role == "tool")
            .filter_map(|m| Some((m.tool_call_id.clone()?, m.content.clone())))
            .collect();

        assert!(results["c1"].contains("disabled") && !results["c1"].contains("User declined"), "c1: {}", results["c1"]);
        assert!(
            results["c2"].contains("outside the allowed directory") && !results["c2"].contains("User declined"),
            "c2: {}",
            results["c2"]
        );
        assert!(
            results["c3"].contains("secrets/keys is blocked") && !results["c3"].contains("User declined"),
            "c3: {}",
            results["c3"]
        );
        assert!(
            results["c4"].contains("secrets/keys is blocked") && !results["c4"].contains("User declined"),
            "c4: {}",
            results["c4"]
        );

        let _ = std::fs::remove_dir_all(&parent);
    }

    #[test]
    fn receipt_probe_skips_secret_and_out_of_root_files() {
        let parent = fresh_temp_dir("probe-policy-parent");
        let dir = parent.join("repo");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = parent.join("outside.txt");
        std::fs::write(&outside, "OUTSIDE_DATA\n").unwrap();
        std::fs::write(dir.join(".env"), "SECRET=123\n").unwrap();
        std::fs::write(dir.join("key.mistral"), "MISTRAL_SECRET\n").unwrap();
        std::fs::write(dir.join("ok.txt"), "hello\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join(".env"), dir.join("alias.txt")).unwrap();

        let mut agent = agent_rooted_at(dir.clone(), true);

        assert!(matches!(
            agent.receipt_probe("write_file", &json!({ "path": ".env" })),
            super::ReceiptProbe::None
        ));
        assert!(matches!(
            agent.receipt_probe("edit_file", &json!({ "path": "key.mistral" })),
            super::ReceiptProbe::None
        ));
        #[cfg(unix)]
        assert!(matches!(
            agent.receipt_probe("delete_file", &json!({ "path": "alias.txt" })),
            super::ReceiptProbe::None
        ));
        assert!(matches!(
            agent.receipt_probe("edit_file", &json!({ "path": "../outside.txt" })),
            super::ReceiptProbe::None
        ));
        assert!(matches!(
            agent.receipt_probe("write_file", &json!({ "path": "ok.txt" })),
            super::ReceiptProbe::File { before: Some(ref s), .. } if s == "hello\n"
        ));

        let _ = std::fs::remove_dir_all(&parent);
    }

    #[tokio::test]
    async fn verify_gate_accepts_deleted_standalone_scripts_without_retrying() {
        let dir = fresh_temp_dir("delete-standalone");
        std::fs::write(dir.join("old.sh"), "echo bye\n").unwrap();
        std::fs::write(dir.join("old.py"), "print('bye')\n").unwrap();
        let responses = vec![
            response(
                "",
                vec![
                    ToolCall {
                        id: "1".into(),
                        name: "delete_file".into(),
                        arguments: json!({ "path": "old.sh" }),
                    },
                    ToolCall {
                        id: "2".into(),
                        name: "delete_file".into(),
                        arguments: json!({ "path": "old.py" }),
                    },
                ],
            ),
            // Only one final response: any verify-gate retry would fail the scripted mock.
            response("Removed the unused scripts.", vec![]),
        ];
        let mut agent = scripted_agent(dir.clone(), responses);

        let reply = agent.run_turn("delete old scripts").await.unwrap();
        assert!(reply.starts_with("Removed the unused scripts."), "got: {reply}");
        assert!(reply.contains("could not verify"), "got: {reply}");
        assert!(
            !agent
                .conversation
                .get_messages()
                .iter()
                .any(|m| m.content.contains("[verify]") || m.content.contains("does not exist")),
            "deleted standalone scripts must not trigger a retry loop"
        );
        let receipt = agent.take_receipt().unwrap();
        assert!(
            receipt.checks.is_empty(),
            "must not run sh -n or python3 on deleted files: {:?}",
            receipt.checks
        );
    }

    #[tokio::test]
    async fn verify_gate_checks_existing_script_while_skipping_deleted_script() {
        let dir = fresh_temp_dir("delete-plus-edit");
        std::fs::write(dir.join("a_live.sh"), "echo initial\n").unwrap();
        // `z_deleted.sh` sorts after `a_live.sh`, so `iter().rev()` sees it first.
        std::fs::write(dir.join("z_deleted.sh"), "echo gone\n").unwrap();
        let responses = vec![
            response(
                "",
                vec![
                    ToolCall {
                        id: "1".into(),
                        name: "delete_file".into(),
                        arguments: json!({ "path": "z_deleted.sh" }),
                    },
                    write_call("2", "a_live.sh", "if true\n"),
                ],
            ),
            // Premature finish: gate must skip z_deleted.sh and fail on a_live.sh.
            response("Done.", vec![]),
            response("", vec![write_call("3", "a_live.sh", "echo ok\n")]),
            // Now a_live.sh passes and is cleared; z_deleted.sh is accepted unverified without retrying.
            response("Fixed a_live.sh and deleted z_deleted.sh.", vec![]),
        ];
        let mut agent = scripted_agent(dir.clone(), responses);

        let reply = agent.run_turn("update scripts").await.unwrap();
        assert!(
            reply.starts_with("Fixed a_live.sh and deleted z_deleted.sh."),
            "got: {reply}"
        );
        assert!(reply.contains("could not verify"), "got: {reply}");
        let msgs = agent.conversation.get_messages();
        let verify_msgs: Vec<_> = msgs
            .iter()
            .filter(|m| m.content.contains("[verify]"))
            .collect();
        assert_eq!(verify_msgs.len(), 1, "expected exactly one retry for a_live.sh");
        assert!(
            verify_msgs[0].content.contains("a_live.sh")
                && !verify_msgs[0].content.contains("z_deleted.sh"),
            "retry should target a_live.sh only, got: {}",
            verify_msgs[0].content
        );
        assert_eq!(agent.pending_verification(), vec![dir.join("z_deleted.sh")]);
    }

    #[tokio::test]
    async fn verify_gate_runs_project_verifier_for_deleted_files() {
        // 1. Cargo project: deleting a `.rs` file still runs `cargo check` and clears it on pass.
        let cargo_dir = fresh_temp_dir("delete-cargo");
        std::fs::create_dir_all(cargo_dir.join("src")).unwrap();
        std::fs::write(
            cargo_dir.join("Cargo.toml"),
            "[package]\nname = \"deltest\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(cargo_dir.join("src/lib.rs"), "pub mod old;\n").unwrap();
        std::fs::write(cargo_dir.join("src/old.rs"), "pub fn helper() {}\n").unwrap();

        let mut agent = scripted_agent(cargo_dir.clone(), vec![]);
        std::fs::remove_file(cargo_dir.join("src/old.rs")).unwrap();
        assert_eq!(
            agent
                .choose_verifier(&[cargo_dir.join("src/old.rs")])
                .map(|(cmd, _, kind)| (cmd, kind)),
            Some(("cargo check".to_string(), VerifyKind::Check))
        );

        // `src/lib.rs` still references `mod old;` -> `cargo check` must run and fail.
        let mut pending = vec![cargo_dir.join("src/old.rs")];
        let mut budget = 2;
        let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
        assert!(matches!(outcome, GateOutcome::Retry(_)), "expected cargo check to fail");
        assert!(pending.contains(&cargo_dir.join("src/old.rs")));

        // Remove the stale `pub mod old;` reference -> `cargo check` passes and clears the deleted file.
        std::fs::write(cargo_dir.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
        assert!(matches!(outcome, GateOutcome::Accept(None)), "expected clean cargo check pass");
        assert!(pending.is_empty());

        // 2. Explicit `--verify-cmd`: deleting a standalone `.py` file still runs the override.
        let ov_dir = fresh_temp_dir("delete-override");
        std::fs::write(ov_dir.join("old.py"), "print(1)\n").unwrap();
        let mut agent = scripted_agent(ov_dir.clone(), vec![]);
        std::fs::remove_file(ov_dir.join("old.py")).unwrap();
        agent.set_verify_cmd(Some("exit 1".into()));
        let mut pending = vec![ov_dir.join("old.py")];
        let mut budget = 2;
        assert!(matches!(
            agent.run_verify_gate(&mut pending, &mut budget, &mut None).await,
            GateOutcome::Retry(_)
        ));
        assert_eq!(pending, vec![ov_dir.join("old.py")]);

        agent.set_verify_cmd(Some("true".into()));
        assert!(matches!(
            agent.run_verify_gate(&mut pending, &mut budget, &mut None).await,
            GateOutcome::Accept(None)
        ));
        assert!(pending.is_empty());
    }

    #[tokio::test]
    async fn verify_gate_exit_zero_check_passes_despite_error_or_timeout_stdout() {
        let dir = fresh_temp_dir("exit0-stdout");
        std::fs::write(dir.join("run.sh"), "echo ok\n").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);

        // Passing exit-0 checks whose stdout starts with "Error" or contains "timed out after".
        for cmd in [
            "printf 'Error count: 0\\ntest timed out after handling ... ok\\n'",
            "printf 'Error: 0 failures\\n'",
            "printf 'test slow_timed_out_after ... ok\\n'",
        ] {
            agent.set_verify_cmd(Some(cmd.into()));
            agent.start_receipt();
            let mut pending = vec![dir.join("run.sh")];
            let mut budget = 1;
            let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
            assert!(
                matches!(outcome, GateOutcome::Accept(None)),
                "exit-0 check `{cmd}` should pass cleanly"
            );
            assert!(pending.is_empty(), "pending should be cleared for `{cmd}`");
            let receipt = agent.current_receipt.as_ref().unwrap();
            assert_eq!(receipt.checks.len(), 1);
            assert!(receipt.checks[0].passed, "receipt should record pass for `{cmd}`");
        }

        // A non-zero exit must still fail even if its output looks harmless.
        agent.set_verify_cmd(Some("printf 'all ok\\n'; exit 1".into()));
        agent.start_receipt();
        let mut pending = vec![dir.join("run.sh")];
        let mut budget = 1;
        let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
        assert!(matches!(outcome, GateOutcome::Retry(_)));
        assert_eq!(pending, vec![dir.join("run.sh")]);
        let receipt = agent.current_receipt.as_ref().unwrap();
        assert_eq!(receipt.checks.len(), 1);
        assert!(!receipt.checks[0].passed);
    }
}

/// Result of the verify-gate when the model tries to finish a turn.
enum GateOutcome {
    /// Accept the finish. `Some(note)` appends an honest "unverified" annotation
    /// to the answer (we couldn't run the check); `None` means it passed or
    /// there was nothing to check.
    Accept(Option<String>),
    /// A deterministic check failed: feed this observation back to the model and
    /// continue the loop so it can fix the problem.
    Retry(String),
}

/// How a verifier's result is judged.
#[derive(Clone, Copy, PartialEq, Debug)]
enum VerifyKind {
    /// The command *runs* the program: a clean exit OR still-running after the
    /// grace period (a GUI/server that started) is a pass. Uses `smoke_run`.
    Run,
    /// The command is a syntax/type/compile *check* that must terminate: success
    /// exit is a pass; a non-zero exit or a hang/timeout is a failure. Uses `bash`.
    Check,
}

/// Lowercased file extension, if any.
fn ext_of(p: &std::path::Path) -> Option<String> {
    p.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase())
}

/// Whether `p`'s extension is one of `exts` (compared lowercased).
fn path_has_ext(p: &std::path::Path, exts: &[&str]) -> bool {
    matches!(ext_of(p), Some(e) if exts.contains(&e.as_str()))
}

/// Whether a written/edited file is one the verify-gate tracks.
fn is_verifiable_path(path: &std::path::Path) -> bool {
    path_has_ext(path, VERIFIABLE_EXTS) || matches!(path.file_name().and_then(|n| n.to_str()),
        Some("Cargo.toml" | "Cargo.lock" | "Makefile" | "project.godot" | "package.json"))
}

/// A file-level checker for a single source file, or `None` if its language has
/// no per-file rung. `.py` is *run* (it executes the program); the others are
/// syntax checks that must terminate.
fn per_file_verifier(p: &std::path::Path) -> Option<(String, u64, VerifyKind)> {
    let q = shell_quote(&p.to_string_lossy());
    match ext_of(p).as_deref()? {
        "py" => Some((format!("python3 {}", q), 10, VerifyKind::Run)),
        "sh" => Some((format!("sh -n {}", q), 10, VerifyKind::Check)),
        "js" | "mjs" | "cjs" => Some((format!("node --check {}", q), 10, VerifyKind::Check)),
        _ => None,
    }
}

/// Judge a verifier's raw output against its kind. Reads only the tools' own
/// status strings (`SMOKE OK` from smoke_run; the `Command exited with code` /
/// `timed out` prefixes from bash), never the model's word.
fn verifier_passed(kind: VerifyKind, result: &str) -> bool {
    match kind {
        VerifyKind::Run => result.starts_with("SMOKE OK"),
        VerifyKind::Check => {
            !result.starts_with("Command exited with code")
                && !result.contains("timed out after")
                // A harness error (e.g. the poka-yoke precheck, a spawn failure)
                // is surfaced as "Error: …" and must never count as a pass.
                && !result.starts_with("Error")
        }
    }
}

/// Single-quote a string for safe interpolation into a `sh -c` command line.
fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

/// Whether `tok` looks like a runnable script file (has a known script
/// extension), used to avoid flagging subcommands/flags as missing files.
fn looks_like_source_file(tok: &str) -> bool {
    std::path::Path::new(tok)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| SCRIPT_EXTS.contains(&e.to_lowercase().as_str()))
        .unwrap_or(false)
}

/// Poka-yoke: if `command` runs a script file that doesn't exist (resolved
/// against `cwd`), return the token the model wrote so the caller can hand back
/// a clear "write it first" error instead of opaque shell output. Deliberately
/// narrow — only `interpreter script …` and a direct `./script` — to stay
/// high-precision; anything ambiguous (subcommands, `-m module`, `&&` chains,
/// commands that create their target) returns `None` and runs normally.
fn missing_script_target(command: &str, cwd: &std::path::Path) -> Option<String> {
    let tokens: Vec<&str> = command.split_whitespace().collect();
    let first = *tokens.first()?;
    let base = first.rsplit('/').next().unwrap_or(first);

    let candidate = if SCRIPT_INTERPRETERS.contains(&base) {
        // `interpreter [flags] script …` — the first non-flag argument.
        *tokens[1..].iter().find(|t| !t.starts_with('-'))?
    } else if looks_like_source_file(first) {
        // A script executed directly, e.g. `./run.sh` or `/abs/app.py`.
        first
    } else {
        return None;
    };

    // Only a token that actually looks like a script file is worth checking.
    if !looks_like_source_file(candidate) {
        return None;
    }

    let path = std::path::Path::new(candidate);
    let resolved = if path.is_absolute() { path.to_path_buf() } else { cwd.join(path) };
    if resolved.exists() {
        None
    } else {
        Some(candidate.to_string())
    }
}

const UNVERIFIED_PREFIX: &str = "⚠ Note: I could not verify this runs — ";

/// Standard suffix marking an answer the harness could not verify, so the user
/// is never misled into thinking the code was actually run and checked.
fn unverified_note(reason: &str) -> String {
    format!("{}{}.", UNVERIFIED_PREFIX, reason)
}

/// The bare reason inside an `unverified_note`, for the receipt.
fn unverified_reason(note: &str) -> &str {
    note.strip_prefix(UNVERIFIED_PREFIX)
        .map(|reason| reason.strip_suffix('.').unwrap_or(reason))
        .unwrap_or(note)
}

/// Whether a tool result reports success (same test the verify state uses).
fn tool_succeeded(result: &str) -> bool {
    !(result.starts_with("Error") || result.starts_with("Blocked:")
        || result.starts_with("User declined") || result.starts_with("Skipped:"))
}

/// File/directory tools whose `path` argument is subject to secret-path guards.
fn is_file_path_tool(name: &str) -> bool {
    matches!(
        name,
        "read_file" | "write_file" | "edit_file" | "delete_file" | "list_files" | "grep"
    )
}

/// Tools whose changes are found by snapshot diffing rather than by path.
fn is_shell_tool(name: &str) -> bool {
    name == "bash" || name == "smoke_run" || name == "git" || name.starts_with("git_")
}

/// A file's content for diffstats; `None` when it does not exist or is unreadable.
fn read_lossy(path: &std::path::Path) -> Option<String> {
    std::fs::read(path).ok().map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// Receipt entries for source files a command changed, from two root-relative
/// snapshots. Line counts are unknown, so new or changed files are `Shell`.
fn shell_changes(
    before: &BTreeMap<std::path::PathBuf, String>,
    after: &BTreeMap<std::path::PathBuf, String>,
) -> Vec<FileChange> {
    let change = |path: &std::path::PathBuf, kind| FileChange { path: path.clone(), kind, added: None, removed: None };
    let changed = after.iter()
        .filter(|(path, hash)| before.get(*path) != Some(*hash))
        .map(|(path, _)| change(path, ChangeKind::Shell));
    let deleted = before.keys()
        .filter(|path| !after.contains_key(*path))
        .map(|path| change(path, ChangeKind::Deleted));
    changed.chain(deleted).collect()
}

/// First line of a (possibly multi-line) string, for compact annotations.
/// The most informative single line of a failed check: the last non-empty
/// line. Checkers put the diagnosis there (`SyntaxError: ...`, `error: could
/// not compile ...`), while the first line is usually only the harness's own
/// "SMOKE FAILED: ... Output:" banner.
fn failure_gist(s: &str) -> &str {
    s.lines().map(str::trim).rev().find(|l| !l.is_empty()).unwrap_or("")
}

/// Did the verifier fail because the interpreter/toolchain itself is missing
/// (exit 127 / "command not found"), rather than because the code is broken?
/// Such a failure is an environment gap and must not block a finish.
fn verifier_unavailable(result: &str) -> bool {
    // Exit 127 = "command not found", phrased "exit code 127" by smoke_run and
    // "exited with code 127" by bash — both contain "code 127".
    result.contains("code 127") || result.to_lowercase().contains("command not found")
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
