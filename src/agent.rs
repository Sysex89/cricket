use anyhow::{Context, Result};
use futures_util::future::{join_all, Either};
use log::{debug, info, warn};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::cache_audit::PrefixAuditor;
use crate::config::Config;
use crate::hooks::HookRunner;
use crate::judge::{JudgeConfig, JudgeMode};
use crate::llm::providers::LLMProvider;
use crate::llm::{
    cancelled_error, CancelToken, Conversation, Message, RequestBuilder, ToolCall, ToolChoice,
    Usage,
};
use crate::ui::{
    AgentEvent, ApprovalDecision, ChannelTokenSink, CompactionStage, EventSender, PlainFrontend,
    PlainTokenSink, TelemetrySnapshot, VerifyGateStatus,
};
use crate::mcp::McpManager;
use crate::obs;
use crate::permissions::{Decision, PermissionPolicy};
use crate::receipt::{self, ChangeKind, Check, CheckKind, CheckOrigin, FileChange, Receipt, Unverified};
use crate::router::{ModelRouter, TaskKind};
use crate::sandbox::{OsSandboxConfig, SharedSandbox};
use crate::session::{
    self, is_valid_git_sha, GitUndoEntry, PlanChecklist, Session, VerificationCheckpoint,
    VerificationState, VerificationVersion,
};
use crate::skills::{LoadSkillTool, SharedSkills, SkillCatalog};
use crate::tools::offload::{with_offloader, OutputOffloader};
use crate::tools::parse_tool_call;
use crate::tools::shell_tools::SMOKE_NOT_RUN;
use crate::tools::ToolRegistry;
use crate::test_suite::{self, TestSuite, Verdict};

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
    "load_skill",
    "grep",
    "repo_map",
    "find_symbol",
    "explore",
    "update_plan",
    "bash",
    "smoke_run",
    "git",
];

/// Maximum steps a bounded depth-1 read-only `explore` subagent may execute.
const EXPLORE_MAX_STEPS: usize = 8;

/// Cap on the summary text returned by `explore` to the parent conversation.
const EXPLORE_MAX_OUTPUT_CHARS: usize = 8_000;

/// Strict read-only tools available inside a depth-1 `explore` subagent.
/// Never includes `explore` (capping depth at 1) or any mutating tool.
const EXPLORE_READ_ONLY_TOOLS: &[&str] = &[
    "read_file",
    "list_files",
    "grep",
    "repo_map",
    "find_symbol",
];

/// System prompt for the bounded read-only `explore` subagent.
const EXPLORE_SYSTEM_PROMPT: &str = "You are a bounded, read-only codebase explorer subagent. \
Use ONLY your read-only inspection tools to answer the user's question accurately. \
Return a concise, factual summary grounded in exact file:line references from the files you read. \
Do not speculate about unread files, and stop as soon as you have enough evidence.";

/// Multiplier applied to `max_iterations` when an active [`PlanChecklist`] has
/// unfinished items and forward progress is being made.
const PLAN_STEP_BUDGET_MULTIPLIER: usize = 2;

/// Default for `--max-iterations`. High enough for real tasks; the loop guard
/// is what stops a stuck model early.
pub const DEFAULT_MAX_ITERATIONS: usize = 50;

/// Opens the message about a reply that reached the token limit.
const CUT_OFF: &str = "The reply was cut off";

/// How often per turn a cut-off answer may be continued.
const MAX_CONTINUATIONS: usize = 2;

/// Longest wait for a provider to report a model's context size.
const CONTEXT_LOOKUP_SECS: u64 = 3;

/// Most messages kept in the conversation. Compaction is what bounds its size,
/// by tokens; this only backstops it when compaction is off or keeps failing.
const MAX_HISTORY_MESSAGES: usize = 1_000;

/// Steps in a row that only repeat earlier ones before the model is told so,
/// and before the turn is stopped. See [`repeats_earlier_step`].
const LOOP_NUDGE_AFTER: usize = 3;
const LOOP_STOP_AFTER: usize = 6;

/// Marks the loop guard's note at the end of a tool result.
const LOOP_NUDGE_MARK: &str = "\n\n[loop] ";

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

/// Maximum number of completed turns kept in the in-memory undo stack.
const MAX_UNDO_TURNS: usize = 20;

/// Maximum number of read-only tool calls executed concurrently in one batch.
const MAX_PARALLEL_READ_TOOLS: usize = 4;

/// Whether a tool is strictly read-only, non-destructive, and safe to batch
/// concurrently without approval prompts, checkpoints, or undo capture.
fn is_parallel_safe_tool(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "grep"
            | "repo_map"
            | "find_symbol"
            | "list_files"
            | "search_docs"
            | "load_skill"
            | "mcp_search"
            | "git_status"
            | "git_diff"
            | "git_log"
    )
}

/// Pre- and post-turn raw bytes for a single file modified during a turn.
struct FileSnapshot {
    path: std::path::PathBuf,
    before: Option<Vec<u8>>,
    after: Option<Vec<u8>>,
}

/// Reversible file changes captured over one turn.
struct UndoTurn {
    files: Vec<FileSnapshot>,
}

/// Which undo backing store owns a recorded turn so `/undo` and `/diff`
/// always revert turns in exact reverse chronological order across both stacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UndoLayer {
    Git,
    File,
}

/// The main agent that orchestrates tool usage and LLM interaction
pub struct Agent {
    config: Config,
    /// Optional active named self-hosted endpoint (`[endpoints.<name>]`)
    active_endpoint: Option<String>,
    /// Optional RAII ephemeral SSH tunnel for the active named endpoint
    active_ssh_tunnel: Option<crate::endpoints::SshTunnel>,
    tool_registry: ToolRegistry,
    llm_provider: Arc<dyn LLMProvider + Send + Sync>,
    conversation: Conversation,
    /// What the user last asked for, kept verbatim through compaction.
    current_request: Option<String>,
    /// Max LLM<->tool round trips per user turn before giving up
    max_iterations: usize,
    /// Skip the approval prompt for destructive tools (non-interactive use)
    auto_approve: bool,
    /// Stream assistant text to stdout as it arrives
    stream: bool,
    /// Cumulative token usage across the session
    total_usage: Usage,
    /// Most recent observed generation throughput (output tokens/sec)
    last_tokens_per_sec: Option<f64>,
    /// Cumulative estimated session cost in USD (when model pricing is known)
    session_cost_usd: Option<f64>,
    /// Output tokens generated by LLM calls during the active turn
    turn_llm_tokens: usize,
    /// Total elapsed LLM call time (ms) during the active turn
    turn_llm_elapsed_ms: u64,
    /// Estimated USD cost accumulated during the active turn
    turn_cost_usd: Option<f64>,
    /// Prompt tokens reported by the most recent LLM call with `prompt_tokens > 0`
    last_prompt_tokens: Option<usize>,
    /// Estimated tokens of messages added since the last `last_prompt_tokens` update
    tokens_added_since_usage: usize,
    /// The session this agent is recording into
    session: Session,
    /// Persist the session to disk after each turn
    auto_save: bool,
    /// Summarize older history once it grows past `compact_threshold` tokens
    compact_enabled: bool,
    /// Estimated-token threshold that triggers compaction
    compact_threshold: usize,
    /// True when the user explicitly pinned `--compact-threshold` or `config.toml`
    compact_threshold_pinned: bool,
    /// The hosted model's context size is unknown; ask before the next request.
    context_size_unknown: bool,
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
    /// Optional bubblewrap OS sandbox shared with all shell and git tools.
    os_sandbox: SharedSandbox,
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
    /// Last-observed SHA-256 digests of files read, written, or edited by the
    /// agent, used to guard model-initiated `edit_file` calls against unread or
    /// externally modified files.
    read_file_hashes: HashMap<std::path::PathBuf, String>,
    /// Harness receipt for the command in progress, and when it started.
    current_receipt: Option<Receipt>,
    receipt_started: Instant,
    /// Receipt of the last finished command, held until `take_receipt`.
    last_receipt: Option<Receipt>,
    /// The gate's "unverified" note this command finished with, if any.
    gate_note: Option<String>,
    /// First line of the gate's latest failed check this command.
    gate_failure: Option<String>,
    /// How many mutating tool calls have run, so the gate can tell whether
    /// anything has changed since it last ran the tests.
    mutations: u64,
    /// `mutations` as it was when the project's tests last failed.
    failed_tests_at: Option<u64>,
    /// Whether the latest `invoke_tool` reached the tool itself rather than
    /// being rejected first (so a model `smoke_run` really ran).
    tool_executed: bool,
    /// Snapshot of top-level directory entries captured at session start (and
    /// refreshed only on `new_session()` / `resume()`), keeping the system
    /// prompt byte-stable across turns for prompt/KV caching.
    initial_root_listing: Option<String>,
    /// Cooperative cancellation token for the active turn (wired to Ctrl-C).
    cancel_token: CancelToken,
    /// Declarative deny-first permission rules and per-session approvals.
    permissions: PermissionPolicy,
    /// Original pre-turn bytes of files targeted by file-editing tools this turn.
    current_undo: HashMap<std::path::PathBuf, Option<Vec<u8>>>,
    /// Stack of completed turns that can be reverted with `/undo`.
    undo_stack: Vec<UndoTurn>,
    /// Canonical subdirectories whose nested project instructions have already
    /// been injected into tool output during the current session.
    loaded_instruction_dirs: HashSet<std::path::PathBuf>,
    /// Shared catalog of instruction-only `SKILL.md` skills.
    skills: SharedSkills,
    /// Prompt-cache-stable skill index captured at session start (refreshed on
    /// `new_session()` / `resume()`).
    initial_skill_index: Option<String>,
    /// Prompt-cache-stable personal docs hint captured at session start
    /// (refreshed on `new_session()` / `resume()`).
    initial_docs_hint: Option<String>,
    /// Session-scoped KV-cache prefix stability auditor.
    prefix_auditor: PrefixAuditor,
    /// Session-scoped scratch-file offloader for truncated tool outputs.
    offloader: Arc<OutputOffloader>,
    /// User-global lifecycle hook runner (never loaded from target repos).
    hooks: HookRunner,
    /// Optional TypeSafe Jev receipt claim checker configuration.
    judge: JudgeConfig,
    /// Connected allowlisted stdio MCP servers and deferred tool catalog.
    mcp: Option<McpManager>,
    /// Optional async event channel decoupling Agent I/O from frontends.
    event_tx: Option<EventSender>,
    /// Active structured plan checklist persisted across compaction and resume.
    plan_checklist: Option<PlanChecklist>,
    /// Persisted off-index git-tree undo stack (used when inside a git repo).
    git_undo_stack: Vec<GitUndoEntry>,
    /// Chronological layer order across `git_undo_stack` and `undo_stack`.
    undo_order: Vec<UndoLayer>,
    /// Off-index git tree captured lazily before the first mutating tool of the active turn.
    current_git_before_tree: Option<String>,
    /// `HEAD` and the time (Unix seconds) when the current turn started.
    turn_git_start: (Option<String>, u64),
    /// Subagent nesting depth (0 for main agent; >0 forbids `explore` to cap depth at 1).
    explore_depth: u8,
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
        let cricket_home = crate::session::cricket_home();
        let os_sandbox: SharedSandbox = Arc::new(std::sync::RwLock::new(None));
        let skill_catalog = SkillCatalog::discover(&cricket_home, &config.codebase_path);
        let initial_skill_index = skill_catalog.prompt_index();
        let skills: SharedSkills = Arc::new(std::sync::RwLock::new(skill_catalog));
        let hooks = HookRunner::load(&cricket_home);
        let mut tool_registry = ToolRegistry::new();
        Self::register_default_tools(
            &mut tool_registry,
            os_sandbox.clone(),
            skills.clone(),
            config.codebase_path.clone(),
        );

        let mut session = Session::new(&config.model)?;
        obs::set_session_id(&session.id);
        session.verification = Some(initial_verification(&config.codebase_path));
        let initial_root_listing = config.project_root_listing();
        let initial_docs_hint = docs_hint();
        let offloader = Arc::new(OutputOffloader::new(
            config.codebase_path.clone(),
            session.id.clone(),
            true,
            config.api_key.clone(),
        ));
        let router = ModelRouter::new(
            config.provider,
            config.model.clone(),
            config.light_model.clone(),
        );
        let permissions = PermissionPolicy::load_from_disk(
            &cricket_home,
            &config.codebase_path,
        );

        Ok(Agent {
            config: config.clone(),
            active_endpoint: None,
            active_ssh_tunnel: None,
            tool_registry,
            llm_provider,
            conversation: Conversation::new(MAX_HISTORY_MESSAGES),
            current_request: None,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            auto_approve: false,
            stream: false,
            total_usage: Usage::default(),
            last_tokens_per_sec: None,
            session_cost_usd: None,
            turn_llm_tokens: 0,
            turn_llm_elapsed_ms: 0,
            turn_cost_usd: None,
            last_prompt_tokens: None,
            tokens_added_since_usage: 0,
            session,
            auto_save: true,
            compact_enabled: true,
            compact_threshold: 6000,
            compact_threshold_pinned: false,
            context_size_unknown: false,
            keep_recent: 8,
            plan_mode: false,
            force_first_tool: true,
            confine: false,
            os_sandbox,
            allow_shell: true,
            reprompt: false,
            verify_enabled: true,
            max_verify_retries: 2,
            verify_cmd: None,
            router,
            last_turn_unverified: false,
            recovery_ready: false,
            read_file_hashes: HashMap::new(),
            current_receipt: None,
            receipt_started: Instant::now(),
            last_receipt: None,
            gate_note: None,
            gate_failure: None,
            mutations: 0,
            failed_tests_at: None,
            tool_executed: false,
            initial_root_listing,
            cancel_token: CancelToken::new(),
            permissions,
            current_undo: HashMap::new(),
            undo_stack: Vec::new(),
            loaded_instruction_dirs: HashSet::new(),
            skills,
            initial_skill_index,
            initial_docs_hint,
            prefix_auditor: PrefixAuditor::new(),
            offloader,
            hooks,
            judge: JudgeConfig::default(),
            mcp: None,
            event_tx: None,
            plan_checklist: None,
            git_undo_stack: Vec::new(),
            undo_order: Vec::new(),
            current_git_before_tree: None,
            turn_git_start: (None, 0),
            explore_depth: 0,
        })
    }

    /// Attach or detach an async [`EventSender`] channel for UI frontends
    /// (`PlainFrontend` or the full-screen `ratatui` TUI).
    pub fn set_event_sender(&mut self, tx: Option<EventSender>) {
        self.event_tx = tx;
    }

    fn emit_event(&self, event: AgentEvent) {
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(event);
        } else {
            PlainFrontend::handle_event_stdio_sync(event);
        }
    }

    /// Snapshot of current messages in the active conversation.
    pub fn conversation_messages(&self) -> Vec<Message> {
        self.conversation.get_messages()
    }

    /// Snapshot of live session telemetry for the TUI footer and observers.
    pub fn telemetry_snapshot(&self) -> TelemetrySnapshot {
        let cp = crate::catalog::CatalogProvider::from_config(
            self.config.provider,
            self.config.api_url.as_deref(),
        );
        let preset_ctx = crate::catalog::find_preset_for_provider(cp, &self.config.model)
            .map(|p| p.context_window);
        let context_window = self
            .config
            .num_ctx
            .or(preset_ctx)
            .unwrap_or(self.compact_threshold.saturating_mul(4));
        let pending_count = self
            .session
            .verification
            .as_ref()
            .map(|v| v.pending_files.len())
            .unwrap_or(0);
        let verify_status = if !self.verify_enabled {
            VerifyGateStatus::Off
        } else if let Some(ref fail) = self.gate_failure {
            VerifyGateStatus::Failed(fail.clone())
        } else if pending_count > 0 {
            VerifyGateStatus::Pending(pending_count)
        } else if let Some(ref r) = self.last_receipt {
            match r.status {
                crate::receipt::ReceiptStatus::Verified => VerifyGateStatus::Verified,
                crate::receipt::ReceiptStatus::Failed => {
                    VerifyGateStatus::Failed("turn failed".to_string())
                }
                crate::receipt::ReceiptStatus::Unverified => {
                    VerifyGateStatus::Pending(r.unverified.len().max(1))
                }
                crate::receipt::ReceiptStatus::NoChanges => VerifyGateStatus::Idle,
            }
        } else {
            VerifyGateStatus::Idle
        };

        let is_local = matches!(
            cp,
            crate::catalog::CatalogProvider::Ollama | crate::catalog::CatalogProvider::Llamacpp
        ) || self.active_endpoint.is_some();
        let provider_label = match self.active_endpoint.as_deref() {
            Some(ep) => format!("{ep} · {}", cp.display_name()),
            None => cp.display_name().to_string(),
        };

        TelemetrySnapshot {
            model: self.config.model.clone(),
            provider: provider_label,
            session_id: self.session.id.clone(),
            context_tokens: self.effective_context_tokens(),
            compact_threshold: self.compact_threshold,
            context_window,
            prompt_tokens: self.total_usage.prompt_tokens,
            completion_tokens: self.total_usage.completion_tokens,
            cached_tokens: self.total_usage.cached_tokens,
            cache_hit_rate: self.prefix_auditor.hit_rate(),
            tokens_per_sec: self.last_tokens_per_sec,
            estimated_cost_usd: self.session_cost_usd.or_else(|| if is_local { Some(0.0) } else { None }),
            is_local,
            plan_mode: self.plan_mode,
            confined: self.confine,
            sandboxed: self.is_sandboxed(),
            shell_enabled: self.allow_shell,
            verify_status,
        }
    }

    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token.clone()
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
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

    /// Whether automatic session persistence is enabled (`false` under `--no-save`).
    #[allow(dead_code)]
    pub fn auto_save(&self) -> bool {
        self.auto_save
    }

    /// Enable/disable automatic history compaction
    pub fn set_compaction(&mut self, enabled: bool) {
        self.compact_enabled = enabled;
    }

    /// Set the context-token threshold that triggers automatic compaction
    /// (Stage 1 observation masking triggers at 75% of this value). Clamped to at least 1000.
    pub fn set_compact_threshold(&mut self, tokens: usize) {
        self.compact_threshold = tokens.max(1000);
        self.compact_threshold_pinned = true;
    }

    /// Apply a catalog-derived default compaction threshold unless the user
    /// explicitly pinned one via `--compact-threshold` or `config.toml`.
    pub fn apply_default_compact_threshold(&mut self, tokens: usize) {
        if !self.compact_threshold_pinned {
            self.compact_threshold = tokens.max(1000);
        }
    }

    /// For a hosted model without a preset: size the compaction threshold from
    /// what the provider reports. Waits for the first request, so that commands
    /// which never reach a model stay offline.
    pub fn set_context_size_unknown(&mut self) {
        self.context_size_unknown = true;
    }

    /// Best effort: without an answer the current threshold stays.
    async fn look_up_context_size(&mut self) {
        if !std::mem::take(&mut self.context_size_unknown) || self.compact_threshold_pinned {
            return;
        }
        let config = Config { timeout: CONTEXT_LOOKUP_SECS, ..self.config.clone() };
        let cancel = self.cancel_token.clone();
        let listed = tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            listed = crate::catalog::discover_models(&config) => listed,
        };
        let size = match listed {
            Ok(models) => models.iter()
                .find(|m| m.id.eq_ignore_ascii_case(&config.model))
                .and_then(|m| m.context_window),
            Err(e) => {
                debug!("Context size lookup failed: {:#}", e);
                None
            }
        };
        if let Some(size) = size {
            self.apply_default_compact_threshold(crate::catalog::auto_compact_threshold(size));
            info!("{} has a {} token context; compacting at {}", config.model, size, self.compact_threshold);
        }
    }

    /// Current compaction threshold in estimated tokens.
    pub fn compact_threshold(&self) -> usize {
        self.compact_threshold
    }

    /// Best-effort live inspection of local Ollama (`/api/show`) or `llama-server`
    /// (`/props`) metadata to auto-scale `compact_threshold` (when not explicitly
    /// pinned by the user) and return actionable capability/context warnings.
    pub async fn sync_local_runtime_metadata(&mut self) -> Vec<String> {
        let mut warnings = Vec::new();
        match self.config.provider {
            crate::Provider::Ollama => {
                let requested_num_ctx = self
                    .config
                    .num_ctx
                    .filter(|&n| n > 0)
                    .unwrap_or(crate::llm::providers::DEFAULT_OLLAMA_NUM_CTX);
                if self.config.num_ctx.is_none() {
                    self.config.num_ctx = Some(requested_num_ctx);
                }
                let base_url = self.config.get_api_url();
                let info = crate::local::inspect_ollama_model(
                    &base_url,
                    &self.config.model,
                    self.config.api_key.as_deref(),
                    2,
                )
                .await
                .ok();
                let effective_ctx =
                    crate::local::effective_ollama_ctx(requested_num_ctx, info.as_ref());
                self.apply_default_compact_threshold(
                    crate::local::compact_threshold_for_n_ctx(effective_ctx),
                );
                if let Some(ref info) = info {
                    warnings.extend(crate::local::ollama_model_warnings(info, requested_num_ctx));
                }
            }
            crate::Provider::Llamacpp => {
                let base_url = self.config.get_api_url();
                let probe =
                    crate::local::probe_llamacpp(&base_url, self.config.api_key.as_deref()).await;
                if let Some(n_ctx) = probe.n_ctx {
                    if self.config.num_ctx.is_none() {
                        self.config.num_ctx = Some(n_ctx);
                    }
                    self.apply_default_compact_threshold(
                        crate::local::compact_threshold_for_n_ctx(n_ctx),
                    );
                }
                warnings.extend(probe.warnings);
            }
            crate::Provider::Mistral | crate::Provider::Openai => {}
        }
        warnings
    }

    /// Current main/light model router.
    pub fn router(&self) -> &ModelRouter {
        &self.router
    }

    /// Whether the Linux bwrap OS sandbox is currently active.
    pub fn is_sandboxed(&self) -> bool {
        self.os_sandbox
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|_| true))
            .unwrap_or(false)
    }

    /// Format active permissions and isolation flags for `/permissions`.
    pub fn permissions_report(&self) -> String {
        self.permissions.format_report(
            self.auto_approve,
            self.confine,
            self.is_sandboxed(),
            self.allow_shell,
        )
    }

    /// Format a concise status report for `/status`.
    pub fn status_report(&self) -> String {
        use std::fmt::Write as _;
        let cp = crate::catalog::CatalogProvider::from_config(
            self.config.provider,
            self.config.api_url.as_deref(),
        );
        let ctx_tokens = self.effective_context_tokens();
        let pct = (ctx_tokens.saturating_mul(100)) / self.compact_threshold.max(1);
        let mut out = String::new();
        out.push_str("Cricket Session Status\n");
        let _ = writeln!(out, "  Session:           {}", self.session.id);
        let _ = writeln!(out, "  Workspace:         {}", self.config.codebase_path.display());
        let _ = writeln!(out, "  Provider:          {} ({})", cp.display_name(), self.config.provider);
        if let Some(ref ep) = self.active_endpoint {
            let tunnel_note = self
                .active_ssh_tunnel
                .as_ref()
                .map(|t| format!(" via {}", t.summary()))
                .unwrap_or_default();
            let _ = writeln!(out, "  Named endpoint:    {ep}{tunnel_note}");
        }
        let _ = writeln!(out, "  Model:             {}", self.config.model);
        let _ = writeln!(out, "  Light model:       {}", self.router.light_model());
        let _ = writeln!(
            out,
            "  Endpoint:          {}",
            crate::config::redact_url_for_debug(&self.config.get_api_url())
        );
        if let Some(nc) = self.config.num_ctx {
            let _ = writeln!(out, "  num_ctx:           {} tokens", nc);
        }
        let _ = writeln!(
            out,
            "  History:           {} messages (~{} / {} compact tokens, {}%)",
            self.conversation.get_messages().len(),
            ctx_tokens,
            self.compact_threshold,
            pct
        );
        let _ = writeln!(
            out,
            "  Session tokens:    {} prompt, {} completion ({} cached)",
            self.total_usage.prompt_tokens,
            self.total_usage.completion_tokens,
            self.total_usage.cached_tokens
        );
        if let Some(tps) = self.last_tokens_per_sec {
            let _ = writeln!(out, "  Last speed:        {:.1} tok/s", tps);
        }
        if matches!(
            cp,
            crate::catalog::CatalogProvider::Ollama | crate::catalog::CatalogProvider::Llamacpp
        ) {
            let _ = writeln!(out, "  Estimated cost:    $0.00 (local)");
        } else if let Some(cost) = self.session_cost_usd {
            let _ = writeln!(
                out,
                "  Estimated cost:    ~{}",
                crate::catalog::format_cost_usd(cost)
            );
        }
        let _ = writeln!(
            out,
            "  Modes:             plan={}  verify={}  confine={}  sandbox={}  shell={}",
            if self.plan_mode { "on" } else { "off" },
            if self.verify_enabled { "on" } else { "off" },
            if self.confine { "on" } else { "off" },
            if self.is_sandboxed() { "on" } else { "off" },
            if self.allow_shell { "on" } else { "off" },
        );
        out.trim_end().to_string()
    }

    /// Attach an active named endpoint (and optional RAII SSH tunnel) chosen
    /// via `-e/--endpoint` at startup.
    pub fn set_active_endpoint(
        &mut self,
        endpoint_name: Option<String>,
        tunnel: Option<crate::endpoints::SshTunnel>,
    ) {
        self.active_endpoint = endpoint_name;
        self.active_ssh_tunnel = tunnel;
    }

    /// Name of the active `[endpoints.<name>]` profile, if connected via `-e` or `/local use`.
    pub fn active_endpoint(&self) -> Option<&str> {
        self.active_endpoint.as_deref()
    }

    /// Whether the active session is routed through an ephemeral local SSH tunnel.
    pub fn has_active_ssh_tunnel(&self) -> bool {
        self.active_ssh_tunnel.is_some()
    }

    /// Connect and hot-swap to a saved `[endpoints.<name>]` profile from
    /// `$CRICKET_HOME/config.toml` (opening an ephemeral SSH tunnel when
    /// configured and resolving `auth.json["endpoint.<name>"]`).
    pub async fn switch_to_endpoint(
        &mut self,
        endpoint_name: &str,
        key_search_root: &std::path::Path,
        explicit_api_key: Option<&str>,
    ) -> Result<String> {
        let user_cfg = crate::config::load_user_config()?;
        let canonical = endpoint_name.trim().to_ascii_lowercase();
        let profile = user_cfg.endpoints.get(&canonical).cloned().ok_or_else(|| {
            if user_cfg.endpoints.is_empty() {
                anyhow::anyhow!(
                    "Unknown endpoint '{endpoint_name}'. No saved endpoints in config.toml yet; add one with `/local add <host-or-url>`."
                )
            } else {
                let avail: Vec<&str> = user_cfg.endpoints.keys().map(String::as_str).collect();
                anyhow::anyhow!(
                    "Unknown endpoint '{endpoint_name}'. Available endpoints: {}",
                    avail.join(", ")
                )
            }
        })?;

        let mut tunnel = None;
        let base_url = if profile.uses_ssh_tunnel() {
            let ssh = profile.ssh.as_deref().unwrap_or("");
            let port = profile.remote_port.unwrap_or(8080);
            let opened =
                crate::endpoints::SshTunnel::open(ssh, port, self.allow_shell).await?;
            let local_url = opened.local_base_url();
            tunnel = Some(opened);
            local_url
        } else {
            profile.url.clone().ok_or_else(|| {
                anyhow::anyhow!(
                    "Endpoint '{canonical}' in config.toml is missing 'url' (or 'ssh' + 'remote_port')."
                )
            })?
        };

        let (token, _) = crate::config::resolve_endpoint_api_key_with_source(
            &canonical,
            explicit_api_key.map(str::to_string),
            &crate::session::cricket_home(),
        );
        let probe = crate::endpoints::probe_remote_url(
            &base_url,
            token.as_deref(),
            crate::endpoints::DEFAULT_PROBE_TIMEOUT_SECS,
        )
        .await;
        let discovered_model = probe.primary_model_id();

        let mut target = crate::endpoints::endpoint_profile_to_target(
            &canonical,
            &profile,
            Some(&base_url),
            discovered_model.as_deref(),
        )?;
        let probed_n_ctx = probe.effective_n_ctx_for_model(Some(&target.model));
        if target.num_ctx.is_none() {
            target.num_ctx = probed_n_ctx;
        }
        if target.compact_threshold.is_none() {
            if let Some(n_ctx) = target.num_ctx.or(probed_n_ctx) {
                target.compact_threshold =
                    Some(crate::local::compact_threshold_for_n_ctx(n_ctx));
            }
        }

        let summary = self
            .switch_model_with_tunnel(target, key_search_root, explicit_api_key, tunnel)
            .await?;
        Ok(summary)
    }

    /// Hot-swap the active model (and provider/endpoint if switching across
    /// providers) without restarting the session or clearing conversation history.
    pub async fn switch_model(
        &mut self,
        target: crate::catalog::ModelTarget,
        key_search_root: &std::path::Path,
        explicit_api_key: Option<&str>,
    ) -> Result<String> {
        let mut tunnel = None;
        let mut resolved_target = target;
        if let Some(ref ep_name) = resolved_target.endpoint_name {
            if resolved_target.api_url.is_none() {
                if let Ok(user_cfg) = crate::config::load_user_config() {
                    if let Some(profile) = user_cfg.endpoints.get(ep_name) {
                        if profile.uses_ssh_tunnel() {
                            let ssh = profile.ssh.as_deref().unwrap_or("");
                            let port = profile.remote_port.unwrap_or(8080);
                            let opened = crate::endpoints::SshTunnel::open(
                                ssh,
                                port,
                                self.allow_shell,
                            )
                            .await?;
                            let local_base = opened.local_base_url();
                            resolved_target.api_url =
                                Some(crate::config::normalize_endpoint_chat_url(
                                    resolved_target.provider,
                                    &local_base,
                                ));
                            tunnel = Some(opened);
                        } else if let Some(ref url) = profile.url {
                            resolved_target.api_url =
                                Some(crate::config::normalize_endpoint_chat_url(
                                    resolved_target.provider,
                                    url,
                                ));
                        }
                    }
                }
            }
        }
        self.switch_model_with_tunnel(resolved_target, key_search_root, explicit_api_key, tunnel)
            .await
    }

    async fn switch_model_with_tunnel(
        &mut self,
        target: crate::catalog::ModelTarget,
        key_search_root: &std::path::Path,
        explicit_api_key: Option<&str>,
        tunnel: Option<crate::endpoints::SshTunnel>,
    ) -> Result<String> {
        let mut next_cfg = self.config.clone();
        let endpoint_changed = self.active_endpoint != target.endpoint_name;
        let provider_changed = next_cfg.provider != target.provider
            || next_cfg.api_url != target.api_url
            || endpoint_changed;

        next_cfg.provider = target.provider;
        next_cfg.model = target.model.clone();
        next_cfg.api_url = target.api_url.clone();
        next_cfg.light_model = target.light_model.clone();
        let inherited_num_ctx = if provider_changed {
            None
        } else {
            next_cfg.num_ctx
        };
        next_cfg.num_ctx = target.num_ctx.or(inherited_num_ctx).or_else(|| {
            (target.provider == crate::Provider::Ollama)
                .then_some(crate::llm::providers::DEFAULT_OLLAMA_NUM_CTX)
        });

        if provider_changed {
            if let Some(ref ep_name) = target.endpoint_name {
                next_cfg.api_key = crate::config::resolve_endpoint_api_key_with_source(
                    ep_name,
                    explicit_api_key.map(str::to_string),
                    &crate::session::cricket_home(),
                )
                .0;
            } else {
                next_cfg.api_key = crate::config::resolve_api_key_for_endpoint(
                    next_cfg.provider,
                    next_cfg.api_url.as_deref(),
                    explicit_api_key.map(str::to_string),
                    key_search_root,
                );
            }
        }

        let next_provider = crate::llm::providers::create_provider(&next_cfg)
            .await
            .context("Failed to initialize provider for target model")?;

        self.config = next_cfg;
        self.llm_provider = next_provider;
        self.active_endpoint = target.endpoint_name.clone();
        self.active_ssh_tunnel = tunnel;
        self.router = ModelRouter::new(
            self.config.provider,
            self.config.model.clone(),
            self.config.light_model.clone(),
        );
        if let Some(threshold) = target.compact_threshold {
            self.apply_default_compact_threshold(threshold);
        }

        // Best-effort live inspection for local providers (auto-scales unpinned
        // compact_threshold from real slot n_ctx / effective num_ctx and surfaces
        // missing tool-calling or --jinja warnings).
        let local_warnings = match self.config.provider {
            crate::Provider::Llamacpp => {
                let probe = crate::local::probe_llamacpp(
                    &self.config.get_api_url(),
                    self.config.api_key.as_deref(),
                )
                .await;
                if let Some(n_ctx) = probe.n_ctx {
                    self.config.num_ctx = Some(n_ctx);
                    self.apply_default_compact_threshold(
                        crate::local::compact_threshold_for_n_ctx(n_ctx),
                    );
                }
                probe.warnings
            }
            crate::Provider::Ollama => {
                let requested = self
                    .config
                    .num_ctx
                    .filter(|&n| n > 0)
                    .unwrap_or(crate::llm::providers::DEFAULT_OLLAMA_NUM_CTX);
                if let Ok(info) = crate::local::inspect_ollama_model(
                    &self.config.get_api_url(),
                    &self.config.model,
                    self.config.api_key.as_deref(),
                    2,
                )
                .await
                {
                    let eff_ctx = crate::local::effective_ollama_ctx(requested, Some(&info));
                    if target.compact_threshold.is_none() || eff_ctx < requested {
                        self.apply_default_compact_threshold(
                            crate::local::compact_threshold_for_n_ctx(eff_ctx),
                        );
                    }
                    crate::local::ollama_model_warnings(&info, requested)
                } else {
                    if target.compact_threshold.is_none() {
                        self.apply_default_compact_threshold(
                            crate::local::compact_threshold_for_n_ctx(requested),
                        );
                    }
                    Vec::new()
                }
            }
            crate::Provider::Mistral | crate::Provider::Openai => {
                self.context_size_unknown = target.compact_threshold.is_none();
                Vec::new()
            }
        };

        self.session.model = self.config.model.clone();
        self.refresh_offloader();

        let mut summary = format!(
            "Switched to {} ({})",
            self.config.model,
            target.catalog_provider.display_name()
        );
        if self.router.light_model() != self.config.model {
            summary.push_str(&format!(" | light: {}", self.router.light_model()));
        }
        summary.push_str(&format!(" | compact: {} tokens", self.compact_threshold));
        if let Some(nc) = self.config.num_ctx {
            summary.push_str(&format!(" | num_ctx: {nc}"));
        }
        if !matches!(
            self.config.provider,
            crate::Provider::Ollama | crate::Provider::Llamacpp
        ) && self.config.api_key.is_none()
        {
            summary.push_str("\nWarning: no API key resolved for this provider (see /auth status).");
        }
        for warning in local_warnings {
            summary.push_str(&format!("\nWarning: {warning}"));
        }
        Ok(summary)
    }

    /// Re-resolve credentials for the active provider and TypeSafe Jev judge
    /// after an interactive `/auth login` or `/auth logout`, rebuilding the
    /// underlying HTTP provider client if the active API key changed.
    pub async fn refresh_auth(
        &mut self,
        key_search_root: &std::path::Path,
        explicit_api_key: Option<&str>,
        explicit_judge_key: Option<&str>,
    ) -> Result<bool> {
        let cricket_home = crate::session::cricket_home();
        self.refresh_auth_in(
            key_search_root,
            &cricket_home,
            explicit_api_key,
            explicit_judge_key,
            |var| std::env::var(var).ok(),
        )
        .await
    }

    pub(crate) async fn refresh_auth_in<F>(
        &mut self,
        key_search_root: &std::path::Path,
        cricket_home: &std::path::Path,
        explicit_api_key: Option<&str>,
        explicit_judge_key: Option<&str>,
        env_lookup: F,
    ) -> Result<bool>
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut changed = false;

        let (resolved_key, _) = if let Some(ref ep_name) = self.active_endpoint {
            crate::config::resolve_endpoint_api_key_with_source(
                ep_name,
                explicit_api_key.map(str::to_string),
                cricket_home,
            )
        } else {
            let provider_name = crate::config::credential_provider_name(
                self.config.provider,
                self.config.api_url.as_deref(),
            );
            crate::config::resolve_provider_api_key_with_source_env(
                provider_name,
                explicit_api_key.map(str::to_string),
                key_search_root,
                cricket_home,
                &env_lookup,
            )
        };
        if resolved_key != self.config.api_key {
            let mut next_cfg = self.config.clone();
            next_cfg.api_key = resolved_key;
            let next_provider = crate::llm::providers::create_provider(&next_cfg)
                .await
                .context("Failed to refresh LLM provider with updated credentials")?;
            self.config = next_cfg;
            self.llm_provider = next_provider;
            self.refresh_offloader();
            changed = true;
        }

        let (resolved_judge_key, _) = crate::config::resolve_provider_api_key_with_source_env(
            "jev",
            explicit_judge_key.map(str::to_string),
            key_search_root,
            cricket_home,
            &env_lookup,
        );
        if resolved_judge_key != self.judge.api_key {
            self.judge.api_key = resolved_judge_key;
            changed = true;
        }
        if self.judge.api_url.trim().is_empty() {
            if let Some(url) = crate::judge::resolve_judge_api_url_from_auth(cricket_home) {
                self.judge.api_url = url;
                changed = true;
            }
        }

        Ok(changed)
    }

    /// Execute a direct `! <cmd>` user shell command anchored to `-p`,
    /// honoring `--no-shell` and `--sandbox`, without invoking the LLM.
    pub async fn run_user_shell(&self, command: &str) -> Result<(i32, String)> {
        if !self.allow_shell {
            anyhow::bail!("Shell execution is disabled under --no-shell.");
        }
        let active_sandbox = self.os_sandbox.read().ok().and_then(|g| g.clone());
        crate::tools::shell_tools::execute_user_shell(
            command,
            60,
            &self.config.codebase_path,
            active_sandbox.as_ref(),
            self.config.api_key.as_deref(),
        )
        .await
    }

    /// Enter/leave read-only plan mode
    pub fn set_plan_mode(&mut self, enabled: bool) {
        self.plan_mode = enabled;
        self.refresh_offloader();
    }

    fn refresh_offloader(&mut self) {
        self.offloader = Arc::new(OutputOffloader::new(
            self.config.codebase_path.clone(),
            self.session.id.clone(),
            !self.plan_mode,
            self.config.api_key.clone(),
        ));
    }

    /// Format a session-level KV-cache prefix stability report for `/cache`.
    pub fn cache_report(&self) -> String {
        self.prefix_auditor.format_report()
    }

    /// Mount an additional read-write host path inside the active OS sandbox
    /// (used for linked git worktree metadata when `--worktree` and `--sandbox`
    /// are combined).
    pub fn add_sandbox_writable_path(&mut self, path: std::path::PathBuf) -> Result<()> {
        let mut guard = self
            .os_sandbox
            .write()
            .map_err(|_| anyhow::anyhow!("OS sandbox lock poisoned"))?;
        if let Some(cfg) = guard.as_mut() {
            if !cfg.writable_paths.contains(&path) {
                cfg.writable_paths.push(path);
            }
        }
        Ok(())
    }

    /// Force a tool call on the first model turn of each request.
    pub fn set_force_first_tool(&mut self, enabled: bool) {
        self.force_first_tool = enabled;
    }

    /// Confine all tool file access to the codebase directory.
    pub fn set_confine(&mut self, enabled: bool) {
        self.confine = enabled;
    }

    /// Enable the Linux bubblewrap OS sandbox for shell and git tools, and
    /// automatically enable `--confine` path checks. Fails closed if `bwrap` is
    /// missing or unusable.
    pub fn enable_os_sandbox(&mut self, allow_network: bool) -> Result<()> {
        let bwrap_path = crate::sandbox::probe_os_sandbox()?;
        let root = std::fs::canonicalize(&self.config.codebase_path)
            .context("Cannot resolve project root for OS sandbox")?;
        let writable_paths = crate::sandbox::cargo_target_dir_outside_root(&root)
            .into_iter()
            .collect();
        let cfg = OsSandboxConfig {
            bwrap_path,
            root,
            allow_network,
            writable_paths,
        };
        let mut guard = self
            .os_sandbox
            .write()
            .map_err(|_| anyhow::anyhow!("OS sandbox lock poisoned"))?;
        *guard = Some(cfg);
        self.confine = true;
        Ok(())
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
    #[cfg(test)]
    pub fn set_max_verify_retries(&mut self, retries: usize) {
        self.max_verify_retries = retries;
    }

    /// Override the verify-gate's check command (run verbatim). `None` falls
    /// back to `CRICKET_VERIFY`, a `.cricket/verify` file, then auto-detection.
    pub fn set_verify_cmd(&mut self, cmd: Option<String>) {
        self.verify_cmd = cmd.filter(|c| !c.trim().is_empty());
    }

    /// Configure the optional TypeSafe Jev receipt claim checker.
    pub fn set_judge(&mut self, cfg: JudgeConfig) {
        self.judge = cfg;
    }

    /// Connect explicitly allowlisted stdio MCP servers from `<cricket_home>/mcp.json`
    /// and register their proxied tools plus deferred `mcp_search`.
    /// Fails closed under `--no-shell`.
    pub async fn connect_mcp_servers(&mut self, names: &[String]) -> Result<()> {
        let cricket_home = crate::session::cricket_home();
        self.connect_mcp_from(&cricket_home, names).await
    }

    pub(crate) async fn connect_mcp_from(
        &mut self,
        cricket_home: &std::path::Path,
        names: &[String],
    ) -> Result<()> {
        if !self.allow_shell {
            anyhow::bail!("MCP servers cannot be enabled under --no-shell");
        }
        if names.is_empty() {
            return Ok(());
        }
        let (manager, proxy_tools) = McpManager::connect_from_config(cricket_home, names).await?;
        if manager.has_tools() {
            self.tool_registry.register(manager.search_tool());
            self.tool_registry.register(manager.call_tool());
        }
        for tool in proxy_tools {
            self.tool_registry.register(tool);
        }
        self.mcp = Some(manager);
        Ok(())
    }

    /// Add an allow permission rule (e.g. `bash(cargo test:*)`).
    pub fn add_allow_rule(&mut self, rule: &str) -> Result<()> {
        self.permissions.add_allow_rule(rule)
    }

    /// Add a deny permission rule (always beats allow, session approvals, and `-y`).
    pub fn add_deny_rule(&mut self, rule: &str) -> Result<()> {
        self.permissions.add_deny_rule(rule)
    }

    /// Replace the active permission policy (used in unit tests for isolation).
    #[cfg(test)]
    pub fn set_permissions(&mut self, permissions: PermissionPolicy) {
        self.permissions = permissions;
    }

    /// Replace the active lifecycle hook runner (used in unit tests for isolation).
    #[cfg(test)]
    pub fn set_hooks(&mut self, hooks: HookRunner) {
        self.hooks = hooks;
    }

    /// Replace the active skill catalog and refresh the frozen prompt index
    /// (used in unit tests for isolation).
    #[cfg(test)]
    pub fn set_skills(&mut self, catalog: SkillCatalog) {
        self.initial_skill_index = catalog.prompt_index();
        if let Ok(mut guard) = self.skills.write() {
            *guard = catalog;
        }
    }

    fn refresh_skills(&mut self) {
        let catalog = SkillCatalog::discover(
            &crate::session::cricket_home(),
            &self.config.codebase_path,
        );
        self.initial_skill_index = catalog.prompt_index();
        if let Ok(mut guard) = self.skills.write() {
            *guard = catalog;
        }
    }

    fn is_batchable_tool(&self, name: &str) -> bool {
        is_parallel_safe_tool(name) && !(self.allow_shell && self.hooks.has_hooks_for(name))
    }

    fn drop_oldest_undo_layers(&mut self, layer: UndoLayer, mut count: usize) {
        self.undo_order.retain(|&entry| {
            if count > 0 && entry == layer {
                count -= 1;
                false
            } else {
                true
            }
        });
    }

    /// Revert all workspace changes made by the most recent mutating turn.
    ///
    /// Inside a git repository, restores from the persisted off-index
    /// `git write-tree` snapshot (covering `bash`/codegen changes and surviving
    /// `--resume` without touching `.git/index` or `HEAD`). Outside a git repo
    /// (or when a turn only changed gitignored files via file tools), falls
    /// back seamlessly to the per-file undo stack in exact turn order.
    pub fn undo_last_turn(&mut self) -> Result<String> {
        let Some(layer) = self.undo_order.last().copied() else {
            return Ok("Nothing to undo.".to_string());
        };
        match layer {
            UndoLayer::Git => {
                let Some(entry) = self.git_undo_stack.pop() else {
                    self.undo_order.pop();
                    return Ok("Nothing to undo.".to_string());
                };
                let root = self.config.abs_codebase_path();
                let Some(repo_root) = crate::git_undo::git_repo_root(&root) else {
                    self.git_undo_stack.push(entry);
                    return Err(anyhow::anyhow!(
                        "Cannot undo git snapshot: '{}' is no longer a git repository root.",
                        root.display()
                    ));
                };
                let summary = match crate::git_undo::restore_tree(&repo_root, &entry) {
                    Ok(summary) => summary,
                    Err(e) => {
                        self.git_undo_stack.push(entry);
                        return Err(e);
                    }
                };
                self.undo_order.pop();
                for rel in &summary.restored {
                    let abs = repo_root.join(rel);
                    if let Some(hash) = file_sha256(&abs) {
                        self.read_file_hashes.insert(abs, hash);
                    } else {
                        self.read_file_hashes.remove(&abs);
                    }
                }
                for rel in &summary.removed {
                    self.read_file_hashes.remove(&repo_root.join(rel));
                }
                self.session.git_undo_stack = self.git_undo_stack.clone();
                self.refresh_verification();
                self.persist()?;
                let mut parts = Vec::new();
                if !summary.restored.is_empty() {
                    parts.push(format!(
                        "restored {} ({})",
                        summary.restored.len(),
                        summary.restored.join(", ")
                    ));
                }
                if !summary.removed.is_empty() {
                    parts.push(format!(
                        "removed {} ({})",
                        summary.removed.len(),
                        summary.removed.join(", ")
                    ));
                }
                if parts.is_empty() {
                    return Ok("Undid last turn.".to_string());
                }
                Ok(format!("Undid last turn: {}.", parts.join("; ")))
            }
            UndoLayer::File => {
                let Some(turn) = self.undo_stack.pop() else {
                    self.undo_order.pop();
                    return Ok("Nothing to undo.".to_string());
                };
                for snap in &turn.files {
                    if std::fs::read(&snap.path).ok() != snap.after {
                        let display = self.receipt_path(snap.path.clone()).display().to_string();
                        self.undo_stack.push(turn);
                        return Err(anyhow::anyhow!(
                            "Cannot undo: '{}' was modified externally since the last turn.",
                            display
                        ));
                    }
                }
                self.undo_order.pop();
                let mut restored = Vec::new();
                let mut removed = Vec::new();
                for snap in &turn.files {
                    let display = self.receipt_path(snap.path.clone()).display().to_string();
                    match &snap.before {
                        Some(bytes) => {
                            if let Some(parent) = snap.path.parent() {
                                std::fs::create_dir_all(parent)?;
                            }
                            std::fs::write(&snap.path, bytes)?;
                            self.read_file_hashes
                                .insert(snap.path.clone(), bytes_sha256(bytes));
                            restored.push(display);
                        }
                        None => {
                            if snap.path.exists() || std::fs::symlink_metadata(&snap.path).is_ok() {
                                std::fs::remove_file(&snap.path)?;
                            }
                            self.read_file_hashes.remove(&snap.path);
                            removed.push(display);
                        }
                    }
                }
                self.refresh_verification();
                self.persist()?;
                let mut parts = Vec::new();
                if !restored.is_empty() {
                    parts.push(format!("restored {} ({})", restored.len(), restored.join(", ")));
                }
                if !removed.is_empty() {
                    parts.push(format!("removed {} ({})", removed.len(), removed.join(", ")));
                }
                Ok(format!("Undid last turn: {}.", parts.join("; ")))
            }
        }
    }

    /// Preview what `/undo` would revert without mutating the workspace.
    /// Returns `Ok(None)` when there is nothing on either undo stack.
    pub fn preview_undo_last_turn(&self) -> Result<Option<crate::git_undo::UndoPreview>> {
        let Some(layer) = self.undo_order.last().copied() else {
            return Ok(None);
        };
        match layer {
            UndoLayer::Git => {
                let Some(entry) = self.git_undo_stack.last() else {
                    return Ok(None);
                };
                let root = self.config.abs_codebase_path();
                let Some(repo_root) = crate::git_undo::git_repo_root(&root) else {
                    return Err(anyhow::anyhow!(
                        "Cannot preview git undo: '{}' is no longer a git repository root.",
                        root.display()
                    ));
                };
                crate::git_undo::preview_restore(&repo_root, entry).map(Some)
            }
            UndoLayer::File => {
                let Some(turn) = self.undo_stack.last() else {
                    return Ok(None);
                };
                for snap in &turn.files {
                    if std::fs::read(&snap.path).ok() != snap.after {
                        let display = self.receipt_path(snap.path.clone()).display().to_string();
                        return Err(anyhow::anyhow!(
                            "Cannot undo: '{}' was modified externally since the last turn.",
                            display
                        ));
                    }
                }
                let mut restored = Vec::new();
                let mut removed = Vec::new();
                let mut diff_lines = Vec::new();
                for snap in &turn.files {
                    let display = self.receipt_path(snap.path.clone()).display().to_string();
                    let is_secret = crate::security::is_secret_path(&snap.path);
                    match (&snap.before, &snap.after) {
                        (Some(before_bytes), after_opt) => {
                            restored.push(display.clone());
                            diff_lines.push(format!("--- a/{display}"));
                            diff_lines.push(format!("+++ b/{display} (restored)"));
                            if is_secret {
                                diff_lines.push("[secret file diff redacted]".to_string());
                            } else {
                                let after_str = after_opt
                                    .as_deref()
                                    .map(|b| String::from_utf8_lossy(b).into_owned())
                                    .unwrap_or_default();
                                let before_str = String::from_utf8_lossy(before_bytes);
                                let diff = similar::TextDiff::from_lines(
                                    after_str.as_str(),
                                    before_str.as_ref(),
                                );
                                for change in diff.iter_all_changes().take(200) {
                                    let prefix = match change.tag() {
                                        similar::ChangeTag::Delete => "-",
                                        similar::ChangeTag::Insert => "+",
                                        similar::ChangeTag::Equal => " ",
                                    };
                                    let text = change.value().trim_end_matches(['\r', '\n']);
                                    diff_lines.push(crate::security::redact(
                                        &format!("{prefix}{text}"),
                                        self.config.api_key.as_deref(),
                                    ));
                                }
                            }
                        }
                        (None, _) => {
                            removed.push(display.clone());
                            diff_lines.push(format!("--- a/{display}"));
                            diff_lines.push("+++ /dev/null (will remove)".to_string());
                        }
                    }
                }
                Ok(Some(crate::git_undo::UndoPreview {
                    restored,
                    removed,
                    diff_lines,
                }))
            }
        }
    }

    /// Return secret-redacted workspace diff lines for `/diff`.
    pub fn workspace_diff(&self) -> Result<Vec<String>> {
        let root = self.config.abs_codebase_path();
        if let Some(repo_root) = crate::git_undo::git_repo_root(&root) {
            return crate::git_undo::workspace_diff(&repo_root);
        }
        if let Some(preview) = self.preview_undo_last_turn()? {
            if !preview.diff_lines.is_empty() {
                let mut lines = vec![
                    "(Not a git repository root; showing reverse diff of last turn)".to_string(),
                    String::new(),
                ];
                lines.extend(preview.diff_lines);
                return Ok(lines);
            }
        }
        Ok(Vec::new())
    }

    /// Rename the currently active session and persist the change atomically
    /// when `auto_save` is enabled. Returns `(normalized_title, persisted)`.
    pub fn rename_current_session(
        &mut self,
        title: Option<&str>,
    ) -> Result<(Option<String>, bool)> {
        let normalized = crate::session::normalize_title(title);
        self.session.title = normalized.clone();
        self.session.updated_at = crate::session::now_secs();
        self.persist()?;
        Ok((normalized, self.auto_save))
    }

    /// Tools advertised to the model this session, dropping shell/freeform git
    /// when disabled and swapping destructive tools for read-only git helpers
    /// in plan mode so the model doesn't try to use blocked tools.
    ///
    /// MCP tools are routed exclusively through static `mcp_search` + `mcp_call`
    /// from turn 0 so tool discoveries never mutate the advertised tool schemas
    /// mid-session (guaranteeing zero `tools_changed` KV-cache busts).
    fn advertised_tools(&self) -> Vec<String> {
        let mut tools: Vec<String> = ADVERTISED_TOOLS
            .iter()
            .copied()
            .filter(|t| self.explore_depth == 0 || *t != "explore")
            .filter(|t| self.allow_shell || (*t != "bash" && *t != "git" && *t != "smoke_run" && !t.starts_with("git_")))
            // Only offer search_docs when there's actually something to search and
            // we can reach it: under --confine the docs live outside the root.
            .filter(|t| *t != "search_docs" || (!self.confine && docs_available()))
            .filter(|t| {
                *t != "load_skill"
                    || !self.skills.read().map(|s| s.is_empty()).unwrap_or(true)
            })
            .filter(|t| !self.plan_mode || !self.tool_registry.is_destructive(t))
            .map(str::to_string)
            .collect();

        if self.plan_mode && self.allow_shell {
            for helper in ["git_status", "git_diff", "git_log"] {
                if !tools.iter().any(|t| t == helper) {
                    tools.push(helper.to_string());
                }
            }
        }

        if self.allow_shell {
            if let Some(mcp) = &self.mcp {
                if mcp.has_tools() {
                    tools.push("mcp_search".to_string());
                    if !self.plan_mode {
                        tools.push("mcp_call".to_string());
                    }
                }
            }
        }

        tools
    }

    /// Current active structured plan checklist, if any.
    #[allow(dead_code)]
    pub fn plan_checklist(&self) -> Option<&PlanChecklist> {
        self.plan_checklist.as_ref()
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
        for entry in &session.git_undo_stack {
            anyhow::ensure!(
                is_valid_git_sha(&entry.before_tree) && is_valid_git_sha(&entry.after_tree),
                "Invalid saved git undo tree SHA"
            );
        }
        let interrupted = session.verification.as_mut().unwrap().checkpoint.take().is_some();
        // Checkpoints can end between a tool's execution and saving its result.
        // Supply observations for dangling calls rather than replaying them.
        let repaired = repair_interrupted_calls(&mut session.messages);
        let state = session.verification.as_mut().unwrap();
        state.version = VerificationVersion::V2;
        state.scan_incomplete |= interrupted || repaired;
        self.conversation.set_messages(session.messages.clone());
        self.last_prompt_tokens = None;
        self.tokens_added_since_usage = 0;
        self.total_usage = Usage::default();
        self.last_tokens_per_sec = None;
        self.session_cost_usd = None;
        self.plan_checklist = session.plan.clone();
        self.git_undo_stack = session.git_undo_stack.clone();
        self.current_git_before_tree = None;
        self.session = session;
        obs::set_session_id(&self.session.id);
        self.initial_root_listing = self.config.project_root_listing();
        self.initial_docs_hint = docs_hint();
        self.refresh_skills();
        self.offloader.cleanup();
        self.refresh_offloader();
        self.prefix_auditor.reset_session();
        self.prefix_auditor.record_mutation("resume");
        self.recovery_ready = false;
        self.read_file_hashes.clear();
        self.current_undo.clear();
        self.undo_stack.clear();
        self.undo_order = vec![UndoLayer::Git; self.git_undo_stack.len()];
        self.loaded_instruction_dirs.clear();
        self.last_turn_unverified = false;
        self.failed_tests_at = None;
        self.mutations = 0;
        self.gate_failure = None;
        self.gate_note = None;
        self.last_receipt = None;
        self.current_request = None;
        self.refresh_verification();
        Ok(())
    }

    /// New conversation, same workspace obligations: do not erase pending work.
    pub fn new_session(&mut self) -> Result<()> {
        self.refresh_verification();
        let mut session = Session::new(&self.config.model)?;
        session.verification = self.session.verification.clone();
        self.conversation.clear();
        self.last_prompt_tokens = None;
        self.tokens_added_since_usage = 0;
        self.total_usage = Usage::default();
        self.last_tokens_per_sec = None;
        self.session_cost_usd = None;
        self.read_file_hashes.clear();
        self.current_undo.clear();
        self.undo_stack.clear();
        self.plan_checklist = None;
        self.git_undo_stack.clear();
        self.undo_order.clear();
        self.current_git_before_tree = None;
        self.loaded_instruction_dirs.clear();
        self.last_turn_unverified = false;
        self.failed_tests_at = None;
        self.mutations = 0;
        self.gate_failure = None;
        self.gate_note = None;
        self.last_receipt = None;
        self.current_request = None;
        self.session = session;
        obs::set_session_id(&self.session.id);
        self.initial_root_listing = self.config.project_root_listing();
        self.initial_docs_hint = docs_hint();
        self.refresh_skills();
        self.offloader.cleanup();
        self.refresh_offloader();
        self.prefix_auditor.reset_session();
        self.prefix_auditor.record_mutation("new_session");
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
        self.session.plan = self.plan_checklist.clone();
        self.session.git_undo_stack = self.git_undo_stack.clone();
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
        self.emit_event(AgentEvent::TurnStarted {
            input: input.to_string(),
        });
        self.emit_event(AgentEvent::TelemetryUpdated(self.telemetry_snapshot()));
        let result = self.execute_direct_call(tool_name, args).await;
        self.finish_turn(result)
    }

    async fn execute_direct_call(&mut self, tool_name: String, args: HashMap<String, Value>) -> Result<String> {
        debug!("Direct tool call: {}", tool_name);
        if self.is_cancelled() {
            return Err(cancelled_error());
        }
        if self.plan_mode && self.tool_registry.is_destructive(&tool_name) {
            return Err(anyhow::anyhow!(
                "Blocked: '{}' is not allowed in plan mode (read-only).",
                tool_name
            ));
        }
        self.check_tool_policy(&tool_name, &args)?;
        match self
            .permissions
            .evaluate(&tool_name, &args, &self.config.abs_codebase_path())
        {
            Decision::Deny(rule) => {
                return Err(anyhow::anyhow!("Blocked by permission rule '{}'", rule));
            }
            Decision::Allow => {}
            Decision::Ask => {
                if self.tool_registry.is_destructive(&tool_name) {
                    if let Err(feedback) = self.approve(&tool_name, &args).await {
                        return match feedback {
                            Some(note) => Err(anyhow::anyhow!(
                                "Skipped: user declined to run {} with feedback: {}",
                                tool_name,
                                note
                            )),
                            None => Err(anyhow::anyhow!(
                                "Skipped: user declined to run {}.",
                                tool_name
                            )),
                        };
                    }
                }
            }
        }
        self.last_turn_unverified = false;
        let call = ToolCall {
            id: "direct".into(),
            name: tool_name.clone(),
            arguments: serde_json::to_value(&args)?,
            parse_error: None,
        };
        let args_summary =
            crate::security::redact(&compact_args(&args), self.config.api_key.as_deref());
        self.emit_event(AgentEvent::ToolCallStarted {
            id: call.id.clone(),
            name: tool_name.clone(),
            args_summary,
        });
        let probe = self.receipt_probe(&tool_name, &call.arguments);
        let timer = obs::Timer::start();
        let result = self.invoke_tool(&tool_name, args.clone()).await;
        if result.is_ok() {
            self.record_file_hash(&tool_name, &args);
        }
        let dur = timer.elapsed_ms();
        obs::log_tool_call(&tool_name, dur, result.is_ok(), None);
        let preview_text = match &result {
            Ok(t) => summarize_tool_output(t),
            Err(e) => summarize_tool_output(&format!("Error: {:#}", e)),
        };
        self.emit_event(AgentEvent::ToolCallFinished {
            id: call.id.clone(),
            name: tool_name.clone(),
            ok: result.is_ok(),
            duration_ms: dur,
            output_preview: preview_text,
        });
        if self.is_cancelled() && result.is_err() {
            self.refresh_verification();
            return Err(cancelled_error());
        }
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
            GateOutcome::Cancelled => Err(cancelled_error()),
        };
    }


    /// Run one user turn and persist the session afterward.
    pub async fn run_turn(&mut self, input: &str) -> Result<String> {
        self.look_up_context_size().await;
        self.start_receipt();
        self.refresh_verification();
        self.emit_event(AgentEvent::TurnStarted {
            input: input.to_string(),
        });
        self.emit_event(AgentEvent::TelemetryUpdated(self.telemetry_snapshot()));
        let conv_len_before = self.conversation.get_messages().len();
        let result = self.run_turn_inner(input).await;
        if let Ok(ref answer) = result {
            let judge_answer: String = if !answer.trim().is_empty() {
                answer.clone()
            } else {
                let msgs = self.conversation.get_messages();
                let tail = if conv_len_before < msgs.len() {
                    &msgs[conv_len_before..]
                } else {
                    msgs.last().map(std::slice::from_ref).unwrap_or(&[])
                };
                tail.iter()
                    .rev()
                    .find(|m| m.role == "assistant")
                    .map(|m| m.content.clone())
                    .unwrap_or_default()
            };
            if self.judge.mode != JudgeMode::Off && !judge_answer.trim().is_empty() {
                self.record_commits();
                let commits = self.current_receipt.as_ref().map(|r| r.commits.clone()).unwrap_or_default();
                let (checks_run, files_changed): (Vec<String>, Vec<String>) = self
                    .current_receipt
                    .as_ref()
                    .map(|r| {
                        (
                            r.checks.iter().map(|c| c.command.clone()).collect(),
                            r.changes
                                .iter()
                                .map(|c| c.path.to_string_lossy().replace('\\', "/"))
                                .collect(),
                        )
                    })
                    .unwrap_or_default();
                let claims = crate::judge::evaluate_claims(
                    &self.judge,
                    &judge_answer,
                    &checks_run,
                    &files_changed,
                    &commits,
                )
                .await;
                if !claims.is_empty() {
                    self.with_receipt(|r| r.claims = claims);
                }
            }
        }
        self.finish_turn(result)
    }

    fn finish_turn(&mut self, result: Result<String>) -> Result<String> {
        let mut recorded_git_undo = false;
        if let Some(before_tree) = self.current_git_before_tree.take() {
            if let Some(repo_root) =
                crate::git_undo::git_repo_root(&self.config.abs_codebase_path())
            {
                match crate::git_undo::capture_tree(&repo_root) {
                    Ok(after_tree) if after_tree != before_tree => {
                        self.git_undo_stack.push(GitUndoEntry {
                            before_tree,
                            after_tree,
                        });
                        self.undo_order.push(UndoLayer::Git);
                        if self.git_undo_stack.len() > MAX_UNDO_TURNS {
                            let overflow = self.git_undo_stack.len() - MAX_UNDO_TURNS;
                            self.git_undo_stack.drain(0..overflow);
                            self.drop_oldest_undo_layers(UndoLayer::Git, overflow);
                        }
                        self.session.git_undo_stack = self.git_undo_stack.clone();
                        self.current_undo.clear();
                        recorded_git_undo = true;
                    }
                    Ok(_) => {
                        // No git-tracked/non-ignored tree diff; fall back to per-file
                        // undo below if a gitignored file was edited via file tools.
                    }
                    Err(e) => {
                        log::debug!("Post-turn git-tree undo snapshot skipped: {:#}", e);
                    }
                }
            }
        }
        if !recorded_git_undo {
            let mut files: Vec<FileSnapshot> = self
                .current_undo
                .drain()
                .filter_map(|(path, before)| {
                    let after = std::fs::read(&path).ok();
                    if before != after {
                        Some(FileSnapshot { path, before, after })
                    } else {
                        None
                    }
                })
                .collect();
            files.sort_by(|a, b| a.path.cmp(&b.path));
            if !files.is_empty() {
                self.undo_stack.push(UndoTurn { files });
                self.undo_order.push(UndoLayer::File);
                if self.undo_stack.len() > MAX_UNDO_TURNS {
                    let overflow = self.undo_stack.len() - MAX_UNDO_TURNS;
                    self.undo_stack.drain(0..overflow);
                    self.drop_oldest_undo_layers(UndoLayer::File, overflow);
                }
            }
        }
        let result = match (result, self.persist()) {
            (Ok(answer), Ok(())) => Ok(answer),
            (Err(error), Ok(())) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(save_error)) => Err(error.context(format!("{:#}", save_error))),
        };
        self.finish_receipt(result.is_err());
        if let Some(ref receipt) = self.last_receipt {
            obs::log_receipt(&receipt.to_json());
            self.emit_event(AgentEvent::ReceiptReady {
                receipt: receipt.clone(),
            });
        }
        self.emit_event(AgentEvent::TelemetryUpdated(self.telemetry_snapshot()));
        if let Err(ref e) = result {
            self.emit_event(AgentEvent::Error {
                message: format!("{:#}", e),
            });
        }
        self.emit_event(AgentEvent::TurnFinished {
            succeeded: result.is_ok(),
            unverified: self.last_turn_unverified,
        });
        obs::end_turn();
        result
    }

    fn start_receipt(&mut self) {
        let _ = obs::start_turn();
        self.current_receipt = Some(Receipt::new(self.router.main_model()));
        self.receipt_started = Instant::now();
        self.turn_llm_tokens = 0;
        self.turn_llm_elapsed_ms = 0;
        self.turn_cost_usd = None;
        self.gate_note = None;
        self.gate_failure = None;
        self.current_undo.clear();
        self.current_git_before_tree = None;
        let root = self.config.abs_codebase_path();
        self.turn_git_start = (crate::git_undo::head_commit(&root), crate::session::now_secs());
    }

    /// Put the commits made since the turn started on its receipt.
    fn record_commits(&mut self) {
        if self.current_receipt.as_ref().map_or(true, |r| r.tool_calls == 0) {
            return;
        }
        let (head, started) = &self.turn_git_start;
        let root = self.config.abs_codebase_path();
        let commits = crate::git_undo::commits_since(&root, head.as_deref(), *started)
            .iter().map(|line| self.receipt_text(line)).collect();
        self.with_receipt(|r| r.commits = commits);
    }

    fn with_receipt(&mut self, f: impl FnOnce(&mut Receipt)) {
        if let Some(receipt) = self.current_receipt.as_mut() {
            f(receipt);
        }
    }

    /// Close the command's receipt with every file still pending verification
    /// (including ones left over from earlier turns: the gate blocks on them).
    fn finish_receipt(&mut self, failed: bool) {
        self.record_commits();
        let Some(mut receipt) = self.current_receipt.take() else { return };
        let reason = match (&self.gate_note, &self.gate_failure) {
            (Some(note), _) => self.receipt_text(unverified_reason(note)),
            (None, Some(failure)) => self.receipt_text(&format!("the last check failed ({})", failure)),
            (None, None) if failed => "the turn ended before this was checked".to_string(),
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
        receipt.cache_busts = self.prefix_auditor.take_turn_busts();
        if self.turn_llm_tokens > 0 && self.turn_llm_elapsed_ms >= 5 {
            let tps = self.turn_llm_tokens as f64 / (self.turn_llm_elapsed_ms as f64 / 1000.0);
            receipt.tokens_per_sec = Some((tps * 10.0).round() / 10.0);
        }
        receipt.estimated_cost_usd = self.turn_cost_usd;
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
                self.with_receipt(|r| r.record_change(FileChange { path, kind, added: Some(added), removed: Some(removed), checked_by: None }));
            }
            ReceiptProbe::Shell { hashes, started } => {
                let state = self.session.verification.as_ref().expect("agent verification initialized");
                let changes = shell_changes(&hashes, &state.source_hashes);
                self.with_receipt(|r| changes.into_iter().for_each(|c| r.record_change(c)));
                if name == "smoke_run" && self.tool_executed && !result.contains(SMOKE_NOT_RUN) {
                    let command = self.receipt_text(args.get("command").and_then(|v| v.as_str()).unwrap_or(""));
                    let check = Check {
                        command,
                        kind: CheckKind::Run,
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
        if self.is_cancelled() {
            return Err(cancelled_error());
        }
        self.prefix_auditor.reset_turn();
        // Optionally sharpen a terse first request before acting on it. Only on
        // the first turn ("in the beginning") and never destructively — it's one
        // text-only model call that rewrites the request.
        let input_owned: String = if self.reprompt && self.conversation.get_messages().is_empty() {
            let cancel = self.cancel_token.clone();
            let reprompt_res = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(cancelled_error()),
                res = self.reprompt_request(input) => res,
            };
            match reprompt_res {
                Ok(r) if !r.trim().is_empty() => {
                    let r = r.trim().to_string();
                    self.emit_event(AgentEvent::Reprompted {
                        rewritten: r.clone(),
                    });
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

        self.conversation.add_user_message(input);
        self.current_request = Some(input.to_string());
        self.tokens_added_since_usage = self
            .tokens_added_since_usage
            .saturating_add(crate::llm::estimate_tokens(&[Message::new("user", input)]));

        let mut system_prompt = self
            .config
            .get_system_prompt_with_listing(self.initial_root_listing.as_deref());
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
            if let Some(hint) = &self.initial_docs_hint {
                system_prompt.push_str(hint);
            }
        }
        if let Some(index) = &self.initial_skill_index {
            system_prompt.push_str(index);
        }

        // Verify-gate state for this turn: runnable files written that no
        // deterministic check has passed yet, the gate's remaining retry budget,
        // and the last check failure (kept so an exhausted gate can say why).
        self.last_turn_unverified = false;
        let mut pending_verify = self.pending_verification();
        let mut verify_budget = self.max_verify_retries;
        let mut last_verify_failure: Option<String> = None;

        // Loop-guarded step budget: when an active PlanChecklist has unfinished
        // items and the model is making forward progress, extend the step cap
        // up to `max_plan_budget`. A run of steps that only repeat earlier ones
        // first earns the model a nudge, then ends the turn.
        let base_budget = self.max_iterations;
        let max_plan_budget = base_budget
            .saturating_mul(PLAN_STEP_BUDGET_MULTIPLIER)
            .max(base_budget.saturating_add(4));
        let mut plan_budget_unlocked = false;
        let mut repeated_steps: usize = 0;
        let mut continuations: usize = 0;
        let mut executed_iterations: usize = 0;

        let stop_reason = loop {
            let has_unfinished_plan = self
                .plan_checklist
                .as_ref()
                .is_some_and(PlanChecklist::has_unfinished);
            if has_unfinished_plan {
                plan_budget_unlocked = true;
            }
            let effective_limit = if plan_budget_unlocked {
                max_plan_budget
            } else {
                base_budget
            };
            if executed_iterations >= effective_limit {
                break format!(
                    "Stopped after {} tool iterations without a final answer.",
                    executed_iterations
                );
            }
            let iteration = executed_iterations;
            executed_iterations += 1;

            if self.is_cancelled() {
                return Err(cancelled_error());
            }
            let tools = self.tool_registry.tool_specs(&self.advertised_tools());
            // Stage 1: mask stale tool outputs and older turns' reasoning before Stage 2.
            self.maybe_mask_observations();
            // Stage 2: summarize older history if the conversation is still too large.
            let cancel = self.cancel_token.clone();
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(cancelled_error()),
                _ = self.maybe_compact() => {}
            }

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

            let _ = self.prefix_auditor.check_request(&system_prompt, &tools);

            let request = RequestBuilder::new()
                .with_model(self.router.model_for(TaskKind::Reasoning))
                .with_max_tokens(self.config.max_tokens)
                .with_temperature(self.config.temperature)
                .with_stream(false)
                .with_tool_choice(tool_choice)
                .with_strict_tools(self.config.strict_tools)
                .with_prompt_cache_key(self.config.prompt_cache_key.clone())
                .add_system_message(&system_prompt)
                .with_messages(self.conversation.get_messages())
                .with_tools(tools.clone())
                .build();

            let cancel = self.cancel_token.clone();
            let call_started = Instant::now();
            let mut streamed_reasoning = false;
            let mut response = if stream_now {
                if let Some(tx) = self.event_tx.clone() {
                    let mut sink = ChannelTokenSink::new(tx);
                    let res = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            self.emit_event(AgentEvent::StreamFinished {
                                had_text: sink.had_text(),
                                trailing_note: None,
                            });
                            return Err(cancelled_error());
                        }
                        res = self.llm_provider.chat_stream(request, &mut sink) => res,
                    };
                    match res {
                        Ok(resp) => {
                            streamed_reasoning = sink.had_reasoning();
                            resp
                        }
                        Err(err) => {
                            if sink.had_text() {
                                self.emit_event(AgentEvent::StreamFinished {
                                    had_text: true,
                                    trailing_note: None,
                                });
                            }
                            return Err(err).context("Failed to get response from LLM");
                        }
                    }
                } else {
                    let mut sink = PlainTokenSink::new();
                    let res = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            self.emit_event(AgentEvent::StreamFinished {
                                had_text: sink.had_text(),
                                trailing_note: None,
                            });
                            return Err(cancelled_error());
                        }
                        res = self.llm_provider.chat_stream(request, &mut sink) => res,
                    };
                    match res {
                        Ok(resp) => resp,
                        Err(err) => {
                            if sink.had_text() {
                                self.emit_event(AgentEvent::StreamFinished {
                                    had_text: true,
                                    trailing_note: None,
                                });
                            }
                            return Err(err).context("Failed to get response from LLM");
                        }
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(cancelled_error()),
                    res = self.llm_provider.chat(request) => {
                        res.context("Failed to get response from LLM")?
                    }
                }
            };

            self.record_usage_with_elapsed(&response.usage, Some(call_started.elapsed()));
            if let Some(reasoning) = response.reasoning.as_deref().filter(|r| !r.is_empty()) {
                debug!("reasoning: {} chars", reasoning.chars().count());
                if !streamed_reasoning {
                    self.emit_event(AgentEvent::ReasoningDelta {
                        text: reasoning.to_string(),
                    });
                }
            }

            let cut_off = response.was_cut_off().then(|| {
                format!("{CUT_OFF} at the limit of {} tokens, which includes thinking.", self.config.max_tokens)
            });
            if let Some(why) = &cut_off {
                warn!("{why}");
                for call in response.tool_calls.iter_mut().filter(|call| call.parse_error.is_some()) {
                    call.parse_error = Some(why.clone());
                }
            }
            // Half an answer is not an answer, so let the model go on.
            if let Some(why) = cut_off.as_ref().filter(|_| response.tool_calls.is_empty() && continuations < MAX_CONTINUATIONS) {
                continuations += 1;
                let partial = response.content.trim();
                if !partial.is_empty() {
                    self.emit_event(if stream_now {
                        AgentEvent::StreamFinished { had_text: true, trailing_note: None }
                    } else {
                        AgentEvent::AssistantMessage { text: response.content.clone(), interim: true }
                    });
                }
                let said = if partial.is_empty() { "(nothing beyond thinking)" } else { &response.content };
                self.push_message(Message::new("assistant", said).with_reasoning(response.reasoning.clone()));
                self.push_message(Message::new("user", &format!(
                    "{why} Go on from exactly where it stopped, without repeating it. Think less. \
                     If you were about to call a tool, call it now."
                )));
                continue;
            }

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
                            self.emit_event(AgentEvent::StreamFinished {
                                had_text: true,
                                trailing_note: None,
                            });
                        }
                        self.push_message(
                            Message::new("assistant", &response.content)
                                .with_reasoning(response.reasoning.clone()),
                        );
                        self.push_message(Message::new("user", &observation));
                        continue;
                    }
                    // Accept the finish, appending an honest "unverified" note
                    // when we couldn't actually run the check.
                    GateOutcome::Accept(note) => {
                        self.set_pending_verification(&pending_verify);
                        self.last_turn_unverified = note.is_some();
                        self.gate_note = note.clone();
                        let note = match (note, &cut_off) {
                            (Some(note), Some(why)) => Some(format!("{note}\n\n{why}")),
                            (note, why) => note.or_else(|| why.clone()),
                        };
                        let answer = match &note {
                            Some(n) => format!("{}\n\n{}", response.content.trim_end(), n),
                            None => response.content.clone(),
                        };
                        self.push_message(
                            Message::new("assistant", &answer)
                                .with_reasoning(response.reasoning.clone()),
                        );
                        if stream_now {
                            // The model text already streamed; terminate with optional note.
                            self.emit_event(AgentEvent::StreamFinished {
                                had_text: true,
                                trailing_note: note,
                            });
                            return Ok(String::new());
                        }
                        self.emit_event(AgentEvent::AssistantMessage {
                            text: answer.clone(),
                            interim: false,
                        });
                        return Ok(answer);
                    }
                    GateOutcome::Cancelled => return Err(cancelled_error()),
                }
            }

            // Record the assistant's tool-call turn (retaining interleaved reasoning),
            // surfacing any interim text — but drop a forced turn's hedge text so it
            // neither prints nor biases later turns back toward hedging.
            let interim = if force_tool { "" } else { response.content.as_str() };
            if stream_now {
                // Streamed live; terminate the line if anything was printed.
                if !response.content.trim().is_empty() {
                    self.emit_event(AgentEvent::StreamFinished {
                        had_text: true,
                        trailing_note: None,
                    });
                }
            } else if !interim.trim().is_empty() {
                self.emit_event(AgentEvent::AssistantMessage {
                    text: interim.to_string(),
                    interim: true,
                });
            }
            self.push_message(
                Message::assistant_tool_calls(interim, response.tool_calls.clone())
                    .with_reasoning(response.reasoning.clone()),
            );

            // Execute each requested call and feed results back. Contiguous runs
            // of >= 2 strictly read-only tools execute concurrently (bounded by
            // `MAX_PARALLEL_READ_TOOLS`) while preserving exact call order; all
            // other calls run sequentially. Tool errors are returned to the
            // model so it can recover rather than aborting.
            let tool_calls = response.tool_calls.clone();
            let mut i = 0;
            while i < tool_calls.len() {
                if self.is_batchable_tool(&tool_calls[i].name) {
                    let mut run_end = i + 1;
                    while run_end < tool_calls.len()
                        && self.is_batchable_tool(&tool_calls[run_end].name)
                    {
                        run_end += 1;
                    }
                    if run_end - i >= 2 {
                        if self.is_cancelled() {
                            for remaining in &tool_calls[i..] {
                                self.push_message(Message::tool_result(
                                    &remaining.id,
                                    &remaining.name,
                                    "Cancelled by user before execution.",
                                ));
                            }
                            return Err(cancelled_error());
                        }
                        let cancelled = self.run_parallel_read_batch(&tool_calls[i..run_end]).await;
                        self.refresh_verification();
                        pending_verify = self.pending_verification();
                        if cancelled {
                            for remaining in &tool_calls[run_end..] {
                                self.push_message(Message::tool_result(
                                    &remaining.id,
                                    &remaining.name,
                                    "Cancelled by user before execution.",
                                ));
                            }
                            return Err(cancelled_error());
                        }
                        i = run_end;
                        continue;
                    }
                }
                let call = &tool_calls[i];
                if self.is_cancelled() {
                    for remaining in &tool_calls[i..] {
                        self.push_message(Message::tool_result(
                            &remaining.id,
                            &remaining.name,
                            "Cancelled by user before execution.",
                        ));
                    }
                    return Err(cancelled_error());
                }
                self.with_receipt(Receipt::bump_tool_calls);
                let probe = self.receipt_probe(&call.name, &call.arguments);
                let call_res = self.run_tool_call(call).await;
                let interrupted = self.is_cancelled();
                let result_text = match &call_res {
                    Ok(text) => text.clone(),
                    Err(_) if interrupted => "Cancelled by user before execution.".to_string(),
                    Err(e) => format!("Error: {:#}", e),
                };
                self.refresh_verification();
                self.record_receipt_effects(&call.name, &call.arguments, probe, &result_text);
                pending_verify = self.pending_verification();
                if call_res.is_ok() && call.name != "delete_file" {
                    self.update_verify_state(call, &result_text, &mut pending_verify);
                }
                self.set_pending_verification(&pending_verify);
                self.push_message(Message::tool_result(&call.id, &call.name, &result_text));
                if interrupted {
                    for remaining in &tool_calls[i + 1..] {
                        self.push_message(Message::tool_result(
                            &remaining.id,
                            &remaining.name,
                            "Cancelled by user before execution.",
                        ));
                    }
                    return Err(cancelled_error());
                }
                i += 1;
            }

            if repeats_earlier_step(&self.conversation.get_messages()) {
                repeated_steps += 1;
            } else {
                repeated_steps = 0;
            }
            if repeated_steps >= LOOP_STOP_AFTER {
                break format!(
                    "Stopped early: detected repeated tool loop without progress \
                     (the last {} steps only repeated earlier ones).",
                    repeated_steps
                );
            }
            if repeated_steps == LOOP_NUDGE_AFTER {
                info!("loop-guard: {} repeated steps, asking for a different approach", repeated_steps);
                self.emit_event(AgentEvent::Warning {
                    message: "Going in circles; asked the model to try something else.".to_string(),
                });
                // Part of the tool result, because some providers reject a user
                // message between a tool result and the model's reply.
                self.conversation.append_to_last(&format!(
                    "{LOOP_NUDGE_MARK}Your last {repeated_steps} steps repeated earlier calls and got \
                     exactly the same results. Repeating them again will not tell you anything new. \
                     Do something different: look somewhere else, change the code, or give your final \
                     answer and say what is blocking you."
                ));
            }
        };

        self.report_unfinished(&system_prompt, &stop_reason).await?;
        Err(anyhow::anyhow!("{}", stop_reason))
    }

    /// Have the model say where it got to when a turn is cut off, so the user
    /// and the next turn can pick the work up. Fails only when cancelled.
    async fn report_unfinished(&mut self, system_prompt: &str, stop_reason: &str) -> Result<()> {
        self.maybe_mask_observations();
        let cancel = self.cancel_token.clone();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(cancelled_error()),
            _ = self.maybe_compact() => {}
        }

        // Sent with this request but not kept: in later turns the model would
        // still read that it has no tools.
        let mut messages = self.conversation.get_messages();
        if let Some(last) = messages.last_mut() {
            last.content.push_str(&format!(
                "\n\n[stopped] {stop_reason} No more tools can run in this turn. Write a short progress \
                 report for the user: what is done (name the files), what is not done or not checked, \
                 and the next step. Do not say something works unless a check above shows it."
            ));
        }
        // The tools stay in the request so the provider's cached prefix still matches.
        let request = RequestBuilder::new()
            .with_model(self.router.model_for(TaskKind::Reasoning))
            .with_max_tokens(self.config.max_tokens)
            .with_temperature(self.config.temperature)
            .with_stream(false)
            .with_tool_choice(ToolChoice::None)
            .with_strict_tools(self.config.strict_tools)
            .with_prompt_cache_key(self.config.prompt_cache_key.clone())
            .add_system_message(system_prompt)
            .with_messages(messages)
            .with_tools(self.tool_registry.tool_specs(&self.advertised_tools()))
            .build();
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(cancelled_error()),
            res = self.llm_provider.chat(request) => res,
        };
        let report = match response {
            Ok(response) => {
                self.record_usage(&response.usage);
                response.content.trim().to_string()
            }
            Err(e) => {
                log::warn!("No progress report: {:#}", e);
                String::new()
            }
        };

        let note = format!("{stop_reason}\n\n{report}");
        self.push_message(Message::new("assistant", note.trim_end()));
        if !report.is_empty() {
            // Interim, because the turn itself still ends in an error.
            self.emit_event(AgentEvent::AssistantMessage { text: report, interim: true });
        }
        Ok(())
    }

    /// Pre-validate, execute concurrently (bounded by `MAX_PARALLEL_READ_TOOLS`),
    /// and record results in exact original order for a contiguous run of
    /// read-only parallel-safe tool calls. Returns `true` if cancellation was
    /// observed before or during the batch.
    async fn run_parallel_read_batch(&mut self, calls: &[ToolCall]) -> bool {
        enum PreparedCall {
            Failed(String),
            Ready {
                tool: Arc<dyn crate::tools::Tool>,
                args: HashMap<String, Value>,
            },
        }

        let api_key = self.config.api_key.clone();
        let root = self.config.abs_codebase_path();
        let mut prepared = Vec::with_capacity(calls.len());

        for call in calls {
            let tool = match self.tool_registry.get(&call.name) {
                Some(t) => Arc::clone(t),
                None => {
                    let msg = format!(
                        "Unknown tool '{}'. Available tools: {}",
                        call.name,
                        self.advertised_tools().join(", ")
                    );
                    prepared.push(PreparedCall::Failed(crate::security::redact(
                        &msg,
                        api_key.as_deref(),
                    )));
                    continue;
                }
            };

            if let Some(err) = &call.parse_error {
                let msg = bad_arguments(&call.name, err);
                prepared.push(PreparedCall::Failed(crate::security::redact(
                    &msg,
                    api_key.as_deref(),
                )));
                continue;
            }

            let args: HashMap<String, Value> = call
                .arguments
                .as_object()
                .map(|o| {
                    o.iter()
                        .filter(|(_, v)| !v.is_null())
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect()
                })
                .unwrap_or_default();

            let normalized_args = match self.prepare_tool_args(&call.name, args) {
                Ok(a) => a,
                Err(e) => {
                    let msg = format!("{:#}", e);
                    prepared.push(PreparedCall::Failed(crate::security::redact(
                        &msg,
                        api_key.as_deref(),
                    )));
                    continue;
                }
            };

            if let Decision::Deny(rule) =
                self.permissions.evaluate(&call.name, &normalized_args, &root)
            {
                let msg = format!("Blocked by permission rule '{}'", rule);
                prepared.push(PreparedCall::Failed(crate::security::redact(
                    &msg,
                    api_key.as_deref(),
                )));
                continue;
            }

            let args_summary =
                crate::security::redact(&compact_args(&normalized_args), api_key.as_deref());
            info!("→ {}({})", call.name, args_summary);
            self.emit_event(AgentEvent::ToolCallStarted {
                id: call.id.clone(),
                name: call.name.clone(),
                args_summary,
            });
            prepared.push(PreparedCall::Ready {
                tool,
                args: normalized_args,
            });
        }

        let semaphore = Arc::new(tokio::sync::Semaphore::new(MAX_PARALLEL_READ_TOOLS));
        let cancel = self.cancel_token.clone();
        let mut recorded_args: Vec<Option<HashMap<String, Value>>> =
            Vec::with_capacity(calls.len());
        let mut tasks = Vec::with_capacity(calls.len());

        for (call, item) in calls.iter().zip(prepared) {
            match item {
                PreparedCall::Failed(err_msg) => {
                    recorded_args.push(None);
                    tasks.push(Either::Left(std::future::ready((
                        Err(err_msg),
                        0u64,
                        false,
                    ))));
                }
                PreparedCall::Ready { tool, args } => {
                    recorded_args.push(Some(args.clone()));
                    let sem = Arc::clone(&semaphore);
                    let cancel = cancel.clone();
                    let task_offloader = Arc::clone(&self.offloader);
                    let task_api_key = api_key.clone();
                    let join_api_key = api_key.clone();
                    let tool_name = call.name.clone();
                    let handle = tokio::spawn(async move {
                        let timer = obs::Timer::start();
                        let _permit = tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                return (
                                    Err("Cancelled by user before execution.".to_string()),
                                    timer.elapsed_ms(),
                                    true,
                                );
                            }
                            permit = sem.acquire_owned() => match permit {
                                Ok(p) => p,
                                Err(_) => {
                                    return (
                                        Err("Tool execution semaphore closed.".to_string()),
                                        timer.elapsed_ms(),
                                        false,
                                    );
                                }
                            },
                        };
                        let res = tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                return (
                                    Err("Cancelled by user before execution.".to_string()),
                                    timer.elapsed_ms(),
                                    true,
                                );
                            }
                            res = with_offloader(task_offloader, tool.execute(args)) => res,
                        };
                        let dur = timer.elapsed_ms();
                        let outcome = match res {
                            Ok(text) => Ok(crate::security::redact(&text, task_api_key.as_deref())),
                            Err(e) => {
                                let wrapped =
                                    e.context(format!("Failed to execute tool '{}'", tool_name));
                                Err(crate::security::redact(
                                    &format!("{:#}", wrapped),
                                    task_api_key.as_deref(),
                                ))
                            }
                        };
                        (outcome, dur, false)
                    });
                    tasks.push(Either::Right(async move {
                        match handle.await {
                            Ok(out) => out,
                            Err(join_err) => (
                                Err(crate::security::redact(
                                    &format!("Tool task failed: {}", join_err),
                                    join_api_key.as_deref(),
                                )),
                                0u64,
                                false,
                            ),
                        }
                    }));
                }
            }
        }

        let outcomes = join_all(tasks).await;
        let mut any_cancelled = false;

        for ((call, maybe_args), (res, dur, cancelled)) in
            calls.iter().zip(recorded_args).zip(outcomes)
        {
            self.with_receipt(Receipt::bump_tool_calls);
            let is_ok = res.is_ok() && !cancelled;
            obs::log_tool_call(&call.name, dur, is_ok, None);
            if is_ok {
                if let Some(ref norm_args) = maybe_args {
                    self.record_file_hash(&call.name, norm_args);
                }
            }
            let result_text = if cancelled {
                any_cancelled = true;
                "Cancelled by user before execution.".to_string()
            } else {
                match res {
                    Ok(mut text) => {
                        if tool_succeeded(&text) {
                            if let Some(ref norm_args) = maybe_args {
                                let suffix = self.scoped_instructions_suffix(&call.name, norm_args);
                                if !suffix.is_empty() {
                                    text.push_str(&suffix);
                                }
                            }
                        }
                        text
                    }
                    Err(msg) => format!("Error: {}", msg),
                }
            };
            if maybe_args.is_some() {
                self.emit_event(AgentEvent::ToolCallFinished {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    ok: is_ok && tool_succeeded(&result_text),
                    duration_ms: dur,
                    output_preview: summarize_tool_output(&result_text),
                });
            }
            self.push_message(Message::tool_result(&call.id, &call.name, &result_text));
        }

        any_cancelled || self.is_cancelled()
    }

    /// Validate, gate, and execute a single tool call from the model.
    async fn run_tool_call(&mut self, call: &ToolCall) -> Result<String> {
        if self.tool_registry.get(&call.name).is_none() {
            return Err(anyhow::anyhow!(
                "Unknown tool '{}'. Available tools: {}",
                call.name,
                self.advertised_tools().join(", ")
            ));
        }

        if let Some(err) = &call.parse_error {
            return Err(anyhow::anyhow!(bad_arguments(&call.name, err)));
        }

        let args: HashMap<String, Value> = call
            .arguments
            .as_object()
            .map(|o| {
                o.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();

        if self.plan_mode && self.tool_registry.is_destructive(&call.name) {
            return Err(anyhow::anyhow!(
                "Blocked: '{}' modifies the system and is not allowed in plan mode. \
                 Investigate with read-only tools and present a plan instead.",
                call.name
            ));
        }

        self.check_tool_policy(&call.name, &args)?;

        if call.name == "edit_file" {
            self.check_edit_read_guard(&args)?;
        }

        match self
            .permissions
            .evaluate(&call.name, &args, &self.config.abs_codebase_path())
        {
            Decision::Deny(rule) => {
                return Err(anyhow::anyhow!("Blocked by permission rule '{}'", rule));
            }
            Decision::Allow => {}
            Decision::Ask => {
                if self.tool_registry.is_destructive(&call.name) {
                    if let Err(feedback) = self.approve(&call.name, &args).await {
                        return match feedback {
                            Some(note) => Err(anyhow::anyhow!(
                                "User declined to run {} with feedback: {}",
                                call.name,
                                note
                            )),
                            None => Err(anyhow::anyhow!("User declined to run {}.", call.name)),
                        };
                    }
                }
            }
        }

        let hook_cwd = self.config.abs_codebase_path();
        let run_hooks = self.allow_shell && self.hooks.has_hooks_for(&call.name);
        if run_hooks {
            let cancel = self.cancel_token.clone();
            let api_key = self.config.api_key.as_deref();
            let pre_res = tokio::select! {
                biased;
                _ = cancel.cancelled() => Err(cancelled_error()),
                res = self.hooks.run_pre_tool_use(&call.name, &args, &hook_cwd, api_key) => res,
            };
            pre_res?;
        }

        let args_summary =
            crate::security::redact(&compact_args(&args), self.config.api_key.as_deref());
        info!("→ {}({})", call.name, args_summary);
        self.emit_event(AgentEvent::ToolCallStarted {
            id: call.id.clone(),
            name: call.name.clone(),
            args_summary,
        });
        let timer = obs::Timer::start();
        let res = self.invoke_tool(&call.name, args.clone()).await;
        if res.is_ok() {
            self.record_file_hash(&call.name, &args);
        }
        let dur = timer.elapsed_ms();
        match res {
            Ok(mut text) => {
                obs::log_tool_call(&call.name, dur, true, None);
                let succeeded = tool_succeeded(&text);
                self.emit_event(AgentEvent::ToolCallFinished {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    ok: succeeded,
                    duration_ms: dur,
                    output_preview: summarize_tool_output(&text),
                });
                let hook_note = if run_hooks && !self.is_cancelled() {
                    let api_key = self.config.api_key.as_deref();
                    self.hooks
                        .run_post_tool_use(&call.name, &args, &hook_cwd, succeeded, &text, api_key)
                        .await
                } else {
                    None
                };
                if succeeded {
                    let suffix = self.scoped_instructions_suffix(&call.name, &args);
                    if !suffix.is_empty() {
                        text.push_str(&suffix);
                    }
                }
                if let Some(note) = hook_note {
                    text.push_str(&note);
                }
                Ok(text)
            }
            Err(e) => {
                obs::log_tool_call(&call.name, dur, false, None);
                let preview = format!("{:#}", e);
                self.emit_event(AgentEvent::ToolCallFinished {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    ok: false,
                    duration_ms: dur,
                    output_preview: summarize_tool_output(&preview),
                });
                if run_hooks && !self.is_cancelled() {
                    let api_key = self.config.api_key.as_deref();
                    if let Some(note) = self
                        .hooks
                        .run_post_tool_use(&call.name, &args, &hook_cwd, false, &preview, api_key)
                        .await
                    {
                        return Err(anyhow::anyhow!("{}{}", preview, note));
                    }
                }
                Err(e)
            }
        }
    }

    /// Return any not-yet-injected nested project instructions along `path`
    /// for file/search tools, marking newly discovered directories as loaded
    /// for the rest of the session without mutating the cached system prompt.
    fn scoped_instructions_suffix(
        &mut self,
        tool_name: &str,
        args: &HashMap<String, Value>,
    ) -> String {
        if !matches!(
            tool_name,
            "read_file"
                | "edit_file"
                | "write_file"
                | "list_files"
                | "grep"
                | "repo_map"
                | "find_symbol"
        ) {
            return String::new();
        }
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let root = self.config.abs_codebase_path();
        let mut out = String::new();
        for (dir, content) in self.config.load_scoped_instructions(std::path::Path::new(path)) {
            if !self.loaded_instruction_dirs.insert(dir.clone()) {
                continue;
            }
            let rel_dir = dir
                .strip_prefix(&root)
                .unwrap_or(&dir)
                .to_string_lossy()
                .replace('\\', "/");
            let redacted = crate::security::redact(&content, self.config.api_key.as_deref());
            out.push_str(&format!(
                "\n\n[Scoped instructions from {}]\n{}",
                rel_dir, redacted
            ));
        }
        out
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

        let s = resolved
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Resolved working directory is not valid UTF-8"))?;
        Ok(Some(s.to_string()))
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

    /// Resolve a file tool's path to its canonical absolute path (honoring `--confine`).
    fn tracked_file_path(&self, raw_path: &str) -> Option<std::path::PathBuf> {
        let path = if self.confine {
            crate::sandbox::confine(&self.config.codebase_path, std::path::Path::new(raw_path)).ok()?
        } else {
            self.resolve_under_root(raw_path)
        };
        Some(std::fs::canonicalize(&path).unwrap_or(path))
    }

    /// Record the current SHA-256 of a file after a successful read/write/edit.
    fn record_file_hash(&mut self, tool_name: &str, args: &HashMap<String, Value>) {
        if !matches!(tool_name, "read_file" | "write_file" | "edit_file") {
            return;
        }
        if let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) {
            if let Some(canonical) = self.tracked_file_path(raw_path) {
                if let Some(hash) = file_sha256(&canonical) {
                    self.read_file_hashes.insert(canonical, hash);
                }
            }
        }
    }

    /// Require model-initiated `edit_file` calls to either target a file already
    /// read/written with an unchanged SHA-256 digest, or supply a `start_anchor`.
    fn check_edit_read_guard(&self, args: &HashMap<String, Value>) -> Result<()> {
        let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
            return Ok(());
        };
        let Some(canonical) = self.tracked_file_path(raw_path) else {
            return Ok(());
        };
        let has_start_anchor = args
            .get("start_anchor")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty());

        if let Some(recorded) = self.read_file_hashes.get(&canonical) {
            if let Some(current) = file_sha256(&canonical) {
                if current != *recorded {
                    return Err(anyhow::anyhow!(
                        "File '{}' changed on disk since you last read it. Call read_file first to inspect the latest contents before editing.",
                        raw_path
                    ));
                }
            }
        } else if !has_start_anchor {
            return Err(anyhow::anyhow!(
                "Read '{}' with read_file before editing it so you have exact content and line:hash anchors.",
                raw_path
            ));
        }
        Ok(())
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
    fn verify_override(&self) -> Option<(String, VerifierSource)> {
        if let Some(cmd) = &self.verify_cmd {
            let c = cmd.trim();
            if !c.is_empty() {
                return Some((c.to_string(), VerifierSource::OverrideArg));
            }
        }
        if let Ok(cmd) = std::env::var("CRICKET_VERIFY") {
            let c = cmd.trim().to_string();
            if !c.is_empty() {
                return Some((c, VerifierSource::OverrideEnv));
            }
        }
        let path = self.config.abs_codebase_path().join(".cricket/verify");
        if let Ok(content) = std::fs::read_to_string(&path) {
            let c = content.trim().to_string();
            if !c.is_empty() {
                return Some((c, VerifierSource::ProjectVerifyFile));
            }
        }
        None
    }

    /// Pick a deterministic verifier and record where the command came from.
    fn choose_verifier_with_source(&self, pending: &[std::path::PathBuf]) -> Option<Verifier> {
        // 1. Explicit override wins, run verbatim as a check.
        if let Some((command, source)) = self.verify_override() {
            return Some(Verifier {
                command,
                timeout: 180,
                kind: VerifyKind::Check,
                check: CheckKind::Custom,
                source,
            });
        }

        // 2. Project entrypoint, gated on the matching manifest being present.
        let project_check = |command: &str, timeout, check| {
            Some(Verifier {
                command: command.to_string(),
                timeout,
                kind: VerifyKind::Check,
                check,
                source: VerifierSource::AutoDetected,
            })
        };
        let root = self.config.abs_codebase_path();
        let has = |exts: &[&str]| pending.iter().any(|p|
            path_has_ext(p, exts) && crate::sandbox::confine(&root, p).is_ok());
        let changed = |name: &str| pending.iter().any(|p|
            p.file_name().and_then(|n| n.to_str()) == Some(name)
                && crate::sandbox::confine(&root, p).is_ok());
        if (has(&["rs"]) || changed("Cargo.toml") || changed("Cargo.lock")) && root.join("Cargo.toml").exists() {
            return project_check("cargo check", 180, CheckKind::Compile);
        }
        if (has(&["gd"]) || changed("project.godot")) && root.join("project.godot").exists() {
            return project_check("godot --headless --check-only", 60, CheckKind::Syntax);
        }
        if (has(&["c", "cc", "cpp", "cxx", "h", "hpp"]) || changed("Makefile")) && root.join("Makefile").exists() {
            return project_check("make", 180, CheckKind::Compile);
        }
        if (has(&["go"]) || changed("go.mod")) && root.join("go.mod").exists() {
            return project_check("go build ./...", 180, CheckKind::Compile);
        }
        if (has(&["ts", "tsx"]) || changed("tsconfig.json")) && root.join("tsconfig.json").exists() {
            let cmd = if root.join("node_modules/.bin/tsc").exists() {
                "./node_modules/.bin/tsc --noEmit"
            } else {
                "tsc --noEmit"
            };
            return project_check(cmd, 120, CheckKind::Compile);
        }

        // 3. Per-file checker for the most recently written existing file that has one.
        // Deleted files cannot be passed to a per-file interpreter or syntax checker.
        let (command, timeout, kind) = pending
            .iter()
            .rev()
            .filter(|p| p.is_file())
            .find_map(|p| per_file_verifier(&root, p))?;
        let check = match kind {
            VerifyKind::Run => CheckKind::Run,
            VerifyKind::Check => CheckKind::Syntax,
        };
        Some(Verifier { command, timeout, kind, check, source: VerifierSource::AutoDetected })
    }

    /// Pick a deterministic verifier for the files written this turn, following
    /// the ladder: explicit override (verbatim) → project entrypoint (cargo /
    /// make / godot, when the matching manifest is present) → per-file checker.
    /// Returns `None` when nothing applies, so the caller accepts the finish
    /// annotated `unverified` rather than fabricating a command (conservatism:
    /// a false failure blocking a correct answer is worse than a missed check).
    fn choose_verifier(&self, pending: &[std::path::PathBuf]) -> Option<(String, u64, VerifyKind)> {
        self.choose_verifier_with_source(pending)
            .map(|v| (v.command, v.timeout, v.kind))
    }

    /// The project test suite that covers `path`, if there is one.
    fn test_suite_for(&self, path: &std::path::Path) -> Option<TestSuite> {
        let state = self.session.verification.as_ref().expect("agent verification initialized");
        let relative = path.strip_prefix(&state.project_root).ok()?;
        TestSuite::covering(&state.project_root, relative, &state.source_hashes)
    }

    /// Take `path` off the pending list because a check of this kind passed.
    fn credit(&mut self, path: &std::path::Path, kind: CheckKind, pending: &mut Vec<std::path::PathBuf>) {
        pending.retain(|p| p != path);
        let shown = self.receipt_path(path.to_path_buf());
        self.with_receipt(|r| {
            r.record_proof(&shown, kind);
            if kind < CheckKind::Custom {
                r.untested.get_or_insert_with(|| "no tests found".to_string());
            }
        });
    }

    fn record_gate_check(&mut self, command: &str, kind: CheckKind, passed: bool, duration_ms: u64) {
        let check = Check {
            command: self.receipt_text(command),
            kind,
            origin: CheckOrigin::Gate,
            passed,
            duration_ms,
        };
        self.with_receipt(|r| r.record_check(check));
        let safe_command = crate::security::redact(command, self.config.api_key.as_deref());
        obs::log_verification(&safe_command, duration_ms, true, passed);
    }

    /// Run one of the gate's own commands under the session's rules and
    /// approvals, and confirm it left the source files as it found them.
    ///
    /// The exception is the lock file, which the gate's own cargo commands write
    /// while doing their job. It joins `pending`, for the caller to count among
    /// the files the command checked.
    async fn run_gate_command(
        &mut self,
        tool: &str,
        command: &str,
        timeout: u64,
        source: VerifierSource,
        pending: &mut Vec<std::path::PathBuf>,
    ) -> GateRun {
        let root = self.config.abs_codebase_path();
        let args = [
            ("command".to_string(), Value::String(command.to_string())),
            ("timeout".to_string(), Value::Number(timeout.into())),
        ].into_iter().collect();
        if let Decision::Deny(rule) = self.permissions.evaluate(tool, &args, &root) {
            return GateRun::Refused(format!("verification command blocked by permission rule '{}'", rule));
        }
        if !self.approve_verifier(tool, &args, source).await {
            if self.is_cancelled() {
                return GateRun::Cancelled;
            }
            return GateRun::Refused("verification command was declined by the user".to_string());
        }
        let timer = obs::Timer::start();
        let before = match source_snapshot(&root) {
            Ok(snapshot) => snapshot,
            Err(_) => {
                self.session.verification.as_mut().unwrap().scan_incomplete = true;
                self.recovery_ready = false;
                return GateRun::SourcesUnreadable;
            }
        };
        let (mut ok, mut output) = match self.invoke_tool(tool, args).await {
            Ok(text) => (true, text),
            Err(e) => (false, format!("Error: {:#}", e)),
        };
        if self.is_cancelled() && !ok {
            return GateRun::Cancelled;
        }
        match source_snapshot(&root) {
            Ok(after) if after != before => {
                let changes = shell_changes(&relative_snapshot(&root, before), &relative_snapshot(&root, after));
                let lock_only = source == VerifierSource::AutoDetected
                    && command.starts_with("cargo ")
                    && changes.iter().all(|c| c.path.file_name() == Some("Cargo.lock".as_ref()));
                let paths: Vec<_> = changes.iter().map(|c| root.join(&c.path)).collect();
                self.with_receipt(|r| changes.into_iter().for_each(|c| r.record_change(c)));
                self.refresh_verification();
                if lock_only {
                    pending.extend(paths);
                    pending.sort();
                    pending.dedup();
                } else {
                    *pending = self.pending_verification();
                    output = "Error: the verifier changed source files; rerun against the final contents".into();
                    ok = false;
                }
            }
            Err(_) => {
                self.session.verification.as_mut().unwrap().scan_incomplete = true;
                self.recovery_ready = false;
                output = "Error: source files could not be inspected after verification".into();
                ok = false;
            }
            _ => {}
        }
        info!("verify-gate ran `{}`", crate::security::redact(command, self.config.api_key.as_deref()));
        GateRun::Finished { ok, output, duration_ms: timer.elapsed_ms() }
    }

    /// Run a test suite with the first of its runners that is installed.
    async fn run_test_suite(&mut self, suite: TestSuite, pending: &mut Vec<std::path::PathBuf>) -> TestRun {
        let state = self.session.verification.as_ref().expect("agent verification initialized");
        for command in suite.commands(&state.project_root, &state.source_hashes) {
            let run = self
                .run_gate_command("bash", &command, test_suite::TIMEOUT_SECS, VerifierSource::AutoDetected, pending)
                .await;
            let (ok, output, duration_ms) = match run {
                GateRun::Finished { ok, output, duration_ms } => (ok, output, duration_ms),
                GateRun::Refused(reason) => return TestRun::NotRun(format!("tests not run: {reason}")),
                GateRun::SourcesUnreadable => return TestRun::SourcesUnreadable,
                GateRun::Cancelled => return TestRun::Cancelled,
            };
            match suite.judge(ok, &output) {
                Verdict::RunnerMissing => continue,
                Verdict::NoTests => return TestRun::NotRun("no tests found".to_string()),
                Verdict::Passed => {
                    self.record_gate_check(&command, CheckKind::Test, true, duration_ms);
                    return TestRun::Passed;
                }
                Verdict::Failed => {
                    self.record_gate_check(&command, CheckKind::Test, false, duration_ms);
                    if let Some(program) = missing_for_make(pending, &output) {
                        return TestRun::NotRun(format!("tests not run: `{command}` needs {program}"));
                    }
                    return TestRun::Failed { command, output };
                }
            }
        }
        TestRun::NotRun("tests not run: no test runner is installed".to_string())
    }

    /// The verify-before-done gate. Called when the model produces a final
    /// answer (no tool calls). If it wrote source this turn that no
    /// deterministic check has passed, run the checks now (the harness runs
    /// them, not the model) and feed a raw failure back rather than trusting
    /// "it works". Bounded by `max_verify_retries` and the outer iteration cap.
    ///
    /// Two rounds. Each file first gets the cheap check for its language: does
    /// it compile, parse or start? Then the project's own tests run once over
    /// everything they cover, because code that starts can still be wrong. A
    /// user-supplied command replaces both.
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
        if self.is_cancelled() {
            return GateOutcome::Cancelled;
        }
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
        // The model was shown failing tests this turn and changed nothing: it
        // has no fix, or the failure was there before. Asking again won't help.
        let nothing_changed = self.failed_tests_at == Some(self.mutations);
        if let Some(failure) = self.gate_failure.as_deref().filter(|_| nothing_changed) {
            return GateOutcome::Accept(Some(unverified_note(&tests_still_fail(failure))));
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
        self.with_receipt(|r| r.untested = None);

        // Round one. A file that a test suite also covers stays pending until
        // the tests have run, so an interruption can't leave it half-verified.
        let mut awaiting_tests: Vec<(std::path::PathBuf, Option<CheckKind>)> = Vec::new();
        let mut refused = false;
        let mut unverified: Option<String> = loop {
            if self.is_cancelled() {
                return GateOutcome::Cancelled;
            }
            let todo: Vec<_> = pending
                .iter()
                .filter(|path| !awaiting_tests.iter().any(|(waiting, _)| waiting == *path))
                .cloned()
                .collect();
            let Some(verifier) = self.choose_verifier_with_source(&todo) else {
                let interrupted = todo.is_empty() && self.session.verification.as_ref().unwrap().scan_incomplete;
                break Some(if interrupted {
                    "a previous scan or operation was interrupted and no verifier is configured to re-verify the workspace"
                } else {
                    "no automatic checker is wired up for the remaining files"
                }.to_string());
            };
            let tool = match verifier.kind { VerifyKind::Run => "smoke_run", VerifyKind::Check => "bash" };
            let run = self
                .run_gate_command(tool, &verifier.command, verifier.timeout, verifier.source, pending)
                .await;
            let (ok, output, duration_ms) = match run {
                GateRun::Finished { ok, output, duration_ms } => (ok, output, duration_ms),
                GateRun::Refused(reason) => {
                    refused = true;
                    break Some(reason);
                }
                GateRun::SourcesUnreadable => {
                    return GateOutcome::Accept(Some(unverified_note("source files could not be inspected")));
                }
                GateRun::Cancelled => return GateOutcome::Cancelled,
            };
            // Counted after the run, so a lock file cargo wrote is included.
            // A project check covers only its language; a per-file command covers
            // only that file. An explicit project-wide override covers all files.
            let todo: Vec<_> = pending
                .iter()
                .filter(|path| !awaiting_tests.iter().any(|(waiting, _)| waiting == *path))
                .cloned()
                .collect();
            let covered: Vec<_> = todo.iter().filter(|path| {
                self.choose_verifier(&[(*path).clone()])
                    .is_some_and(|(cmd, _, k)| cmd == verifier.command && k == verifier.kind)
            }).cloned().collect();
            let last = covered.len() == todo.len();
            let passed = ok && match verifier.kind {
                VerifyKind::Check => true,
                VerifyKind::Run => verifier_passed(VerifyKind::Run, &output),
            };
            if !passed && verifier.kind == VerifyKind::Run
                && covered.iter().all(|path| self.test_suite_for(path).is_some())
                && test_suite::is_package_import_error(
                    &output, &self.session.verification.as_ref().unwrap().source_hashes)
            {
                awaiting_tests.extend(covered.into_iter().map(|path| (path, None)));
                if last { break None; }
                continue;
            }
            if !passed && output.contains(SMOKE_NOT_RUN) {
                break Some("it needs a display, and there was none to run it on".to_string());
            }
            self.record_gate_check(&verifier.command, verifier.check, passed, duration_ms);
            if passed {
                self.gate_failure = None;
                for path in covered {
                    if verifier.check != CheckKind::Custom && self.test_suite_for(&path).is_some() {
                        awaiting_tests.push((path, Some(verifier.check)));
                    } else {
                        self.credit(&path, verifier.check, pending);
                    }
                }
                self.set_pending_verification(pending);
                if last { break None; }
                continue;
            }
            if let Some(program) = missing_for_make(pending, &output) {
                break Some(format!("`{}` needs {program}",
                    crate::security::redact(&verifier.command, self.config.api_key.as_deref())));
            }
            if verifier_unavailable(&output) {
                break Some("the checker tool was not available to run".to_string());
            }
            let gist = failure_gist(&output).to_string();
            self.gate_failure = Some(gist.clone());
            let files_for_triage = if covered.is_empty() {
                pending.as_slice()
            } else {
                covered.as_slice()
            };
            if let Some(env_reason) = self
                .triage_environment_failure(&verifier.command, &output, &gist, files_for_triage)
                .await
            {
                self.set_pending_verification(pending);
                return GateOutcome::Accept(Some(unverified_note(&env_reason)));
            }
            *budget -= 1;
            *last_failure = Some(output.clone());
            return GateOutcome::Retry(format!(
                "[verify] Changes remain unverified. I ran `{}` and it failed:\n\n{}\n\nFix the problem above, then finish.",
                crate::security::redact(&verifier.command, self.config.api_key.as_deref()), output
            ));
        };

        // Round two: the project's tests, over every pending file they cover,
        // including ones no other checker handles (a deleted module, say).
        let mut suites: Vec<TestSuite> = pending.iter().filter_map(|path| self.test_suite_for(path)).collect();
        suites.sort();
        suites.dedup();
        let any_suite = !suites.is_empty();
        for suite in suites {
            let run = if refused {
                TestRun::NotRun("tests not run".to_string())
            } else {
                self.run_test_suite(suite, pending).await
            };
            let covered: Vec<_> = pending.iter()
                .filter(|path| self.test_suite_for(path) == Some(suite))
                .cloned()
                .collect();
            match run {
                TestRun::Passed => {
                    self.gate_failure = None;
                    self.failed_tests_at = None;
                    for path in &covered {
                        self.credit(path, CheckKind::Test, pending);
                    }
                }
                TestRun::NotRun(why) => {
                    self.with_receipt(|r| r.untested = Some(why.clone()));
                    for path in &covered {
                        match awaiting_tests.iter().find(|(waiting, _)| waiting == path) {
                            Some((_, Some(kind))) => self.credit(path, *kind, pending),
                            Some((_, None)) => {
                                unverified.get_or_insert_with(|| {
                                    format!("a package module cannot be run on its own ({why})")
                                });
                            }
                            None => {} // round one already said why
                        }
                    }
                }
                TestRun::Failed { command, output } => {
                    let failure = test_suite::failure_line(&output);
                    self.gate_failure = Some(failure.clone());
                    self.failed_tests_at = Some(self.mutations);
                    self.set_pending_verification(pending);
                    // Failing already, and no tool has run since: not this turn's doing.
                    if nothing_changed {
                        return GateOutcome::Accept(Some(unverified_note(&tests_still_fail(&failure))));
                    }
                    let files_for_triage = if covered.is_empty() {
                        pending.as_slice()
                    } else {
                        covered.as_slice()
                    };
                    if let Some(env_reason) = self
                        .triage_environment_failure(&command, &output, &failure, files_for_triage)
                        .await
                    {
                        return GateOutcome::Accept(Some(unverified_note(&env_reason)));
                    }
                    *budget -= 1;
                    *last_failure = Some(failure);
                    return GateOutcome::Retry(format!(
                        "[verify] The project's tests fail. I ran `{}`:\n\n{}\n\n\
                         Fix what your change broke, then finish. If a test was already failing \
                         before your change, leave it alone and say so.",
                        command, output
                    ));
                }
                TestRun::SourcesUnreadable => {
                    return GateOutcome::Accept(Some(unverified_note("source files could not be inspected")));
                }
                TestRun::Cancelled => return GateOutcome::Cancelled,
            }
        }
        self.set_pending_verification(pending);
        if pending.is_empty() && any_suite {
            unverified = None; // the tests covered what round one could not
        } else if !pending.is_empty() {
            unverified.get_or_insert_with(|| "some files were not checked".to_string());
        }
        if unverified.is_none() && self.recovery_ready {
            self.session.verification.as_mut().unwrap().scan_incomplete = false;
            self.recovery_ready = false;
        }
        GateOutcome::Accept(unverified.map(|reason| unverified_note(&reason)))
    }

    fn relative_paths_for_triage(&self, paths: &[std::path::PathBuf]) -> Vec<String> {
        let root = self.config.abs_codebase_path();
        paths
            .iter()
            .map(|p| {
                p.strip_prefix(&root)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect()
    }

    /// Ask optional Jev Candidate #2 whether a failing verify-gate check or
    /// test suite is an `environment` issue rather than a `code` defect.
    /// Returns `Some(reason)` only in `JudgeMode::On` when classified as an
    /// environment failure; always fails open (`None`) otherwise.
    async fn triage_environment_failure(
        &self,
        command: &str,
        output: &str,
        gist: &str,
        covered: &[std::path::PathBuf],
    ) -> Option<String> {
        if self.judge.mode == JudgeMode::Off {
            return None;
        }
        let safe_cmd = crate::security::redact(command, self.config.api_key.as_deref());
        let safe_output = crate::security::redact(output, self.config.api_key.as_deref());
        let changed_files = self.relative_paths_for_triage(covered);
        let triage = crate::judge::triage_verify_failure(
            &self.judge,
            &safe_cmd,
            &safe_output,
            &changed_files,
        )
        .await?;
        if triage.class != crate::judge::FailureClass::Environment {
            return None;
        }
        let safe_gist = crate::security::redact(gist, self.config.api_key.as_deref());
        let reason = format_environment_failure_reason(&safe_cmd, &safe_gist);
        self.emit_event(AgentEvent::Warning {
            message: format!(
                "Verify failure triaged as environment issue (env={:.0}%, code={:.0}%): {}",
                triage.environment_probability * 100.0,
                triage.code_probability * 100.0,
                reason
            ),
        });
        Some(reason)
    }

    /// Enforce session policy (`--no-shell`, `--confine`, secret-path guard)
    /// and normalize `path`/`cwd` arguments against the codebase root.
    fn prepare_tool_args(
        &self,
        tool_name: &str,
        mut args: HashMap<String, Value>,
    ) -> Result<HashMap<String, Value>> {
        // Block the shell / freeform git / MCP when shell is disabled. Returned
        // as an error so the model sees it and can pick another approach.
        if !self.allow_shell
            && (tool_name == "bash"
                || tool_name.starts_with("git")
                || tool_name == "smoke_run"
                || tool_name == "mcp_search"
                || tool_name == "mcp_call"
                || tool_name.starts_with("mcp__"))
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
        let path_opt = args.get("path").and_then(|v| v.as_str()).or({
            if matches!(tool_name, "repo_map" | "find_symbol") && !args.contains_key("path") {
                Some(".")
            } else {
                None
            }
        });
        if let Some(path_str) = path_opt {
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
            let s = resolved
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("Resolved path is not valid UTF-8"))?;
            args.insert("path".to_string(), Value::String(s.to_string()));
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
        if self.is_cancelled() {
            return Err(cancelled_error());
        }
        let args = self.prepare_tool_args(tool_name, args)?;

        if tool_name == "update_plan" {
            self.tool_executed = true;
            let items = crate::tools::agent_tools::parse_plan_items(&args)?;
            if items.is_empty() {
                self.plan_checklist = None;
                self.session.plan = None;
                return Ok("Cleared active plan checklist.".to_string());
            }
            let checklist = PlanChecklist { items };
            let rendered = checklist.render();
            self.plan_checklist = Some(checklist.clone());
            self.session.plan = Some(checklist);
            return Ok(format!("Updated plan checklist:\n{}", rendered));
        }

        if tool_name == "explore" {
            self.tool_executed = true;
            let offloader = Arc::clone(&self.offloader);
            return with_offloader(offloader, self.run_explore_subagent(args)).await;
        }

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
        let pure_file_tool = matches!(tool_name, "write_file" | "edit_file" | "delete_file");
        let mut rollback_state = None;
        if mutating {
            self.mutations += 1;
            self.refresh_verification();
            let root = self.config.abs_codebase_path();
            let external_source = args.get("path").and_then(|v| v.as_str())
                .is_some_and(|path| is_verifiable_path(std::path::Path::new(path))
                    && known_external_path(&root, std::path::Path::new(path)));
            let external_cwd = args.get("cwd").and_then(|v| v.as_str())
                .is_some_and(|cwd| known_external_path(&root, std::path::Path::new(cwd)));
            if external_source || external_cwd {
                let state = self.session.verification.as_mut().unwrap();
                let prev = (
                    state.untracked_changes,
                    state.scan_incomplete,
                    self.recovery_ready,
                );
                let target_before = if pure_file_tool {
                    args.get("path")
                        .and_then(|v| v.as_str())
                        .map(|p| (std::path::PathBuf::from(p), std::fs::read(p).ok()))
                } else {
                    None
                };
                rollback_state = Some((prev, target_before));
                state.scan_incomplete = true;
                state.untracked_changes = true;
                self.recovery_ready = false;
            }
            self.session.verification.as_mut().unwrap().checkpoint = Some(VerificationCheckpoint { tool: tool_name.to_owned() });
            self.persist().context("Cannot run tool: pre-operation checkpoint failed")?;
            if self.current_git_before_tree.is_none() {
                if let Some(repo_root) =
                    crate::git_undo::git_repo_root(&self.config.abs_codebase_path())
                {
                    match crate::git_undo::capture_tree(&repo_root) {
                        Ok(tree) => self.current_git_before_tree = Some(tree),
                        Err(e) => log::debug!("Skipping git-tree undo snapshot: {:#}", e),
                    }
                }
            }
        }
        if pure_file_tool {
            if let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) {
                let canonical =
                    crate::permissions::canonical_or_normalized(std::path::Path::new(raw_path));
                if !crate::security::is_secret_path(&canonical)
                    && !self.current_undo.contains_key(&canonical)
                {
                    self.current_undo
                        .insert(canonical.clone(), std::fs::read(&canonical).ok());
                }
            }
        }
        self.tool_executed = true;
        let offloader = Arc::clone(&self.offloader);
        let cancel = self.cancel_token.clone();
        let (result, cancelled) = tokio::select! {
            biased;
            _ = cancel.cancelled() => (Err(cancelled_error()), true),
            res = with_offloader(offloader, self.tool_registry.execute(tool_name, args)) => (res, false),
        };
        if mutating {
            if cancelled {
                self.tool_executed = false;
                let state = self.session.verification.as_mut().unwrap();
                state.checkpoint = None;
                state.scan_incomplete = true;
                self.recovery_ready = false;
                self.refresh_verification();
                if let Err(e) = self.persist() {
                    log::warn!("Failed to persist session after cancellation: {:#}", e);
                }
                return Err(cancelled_error());
            }
            if result.is_err() {
                if let Some(((prev_untracked, prev_scan_incomplete, prev_recovery_ready), Some((path, before)))) = rollback_state {
                    if std::fs::read(&path).ok() == before {
                        let state = self.session.verification.as_mut().unwrap();
                        state.untracked_changes = prev_untracked;
                        state.scan_incomplete = prev_scan_incomplete;
                        self.recovery_ready = prev_recovery_ready;
                    }
                }
            }
            self.refresh_verification();
            self.session.verification.as_mut().unwrap().checkpoint = None;
            self.persist().context("Tool finished, but post-operation checkpoint failed")?;
        }
        if cancelled {
            self.tool_executed = false;
            return Err(cancelled_error());
        }
        match result {
            Ok(text) => Ok(crate::security::redact(&text, self.config.api_key.as_deref())),
            Err(e) => Err(anyhow::anyhow!("{}", crate::security::redact(
                &format!("{:#}", e), self.config.api_key.as_deref()))),
        }
    }

    /// Execute a bounded depth-1 read-only `explore(question, path?)` subagent.
    ///
    /// Uses an isolated conversation and a strict read-only tool allowlist
    /// (never advertising or allowing `explore` or any mutating tool), honoring
    /// `--confine`, `--no-shell`, secret-path guards, `--deny` rules, and
    /// `CancelToken`, while keeping multi-file search noise out of the parent
    /// conversation history.
    async fn run_explore_subagent(&mut self, args: HashMap<String, Value>) -> Result<String> {
        if self.explore_depth > 0 {
            anyhow::bail!("Nested explore subagents are disabled (max depth 1).");
        }
        let question = args
            .get("question")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: question"))?
            .to_string();
        let focus_path = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let mut allowed_names: Vec<&str> = EXPLORE_READ_ONLY_TOOLS.to_vec();
        if self.allow_shell {
            allowed_names.extend(["git_status", "git_diff", "git_log"]);
        }
        let explore_tools = self.tool_registry.tool_specs(&allowed_names);
        let root = self.config.abs_codebase_path();

        let mut sub_system = format!(
            "{}\n\nWorkspace root: {}",
            EXPLORE_SYSTEM_PROMPT,
            root.display()
        );
        if let Some(ref p) = focus_path {
            let shown = std::path::Path::new(p)
                .strip_prefix(&root)
                .map(|r| r.display().to_string())
                .unwrap_or_else(|_| p.clone());
            sub_system.push_str(&format!("\nFocus path: {}", shown));
        }

        let mut sub_conv = Conversation::new(64);
        let prompt = match &focus_path {
            Some(p) => {
                let shown = std::path::Path::new(p)
                    .strip_prefix(&root)
                    .map(|r| r.display().to_string())
                    .unwrap_or_else(|_| p.clone());
                format!("Investigate (focusing on `{}`): {}", shown, question)
            }
            None => question,
        };
        sub_conv.add_user_message(&prompt);

        let api_key = self.config.api_key.clone();
        let mut last_answer = String::new();

        for step in 0..EXPLORE_MAX_STEPS {
            if self.is_cancelled() {
                return Err(cancelled_error());
            }
            let is_final_step = step + 1 == EXPLORE_MAX_STEPS;
            let (tools_for_step, choice) = if is_final_step {
                (Vec::new(), ToolChoice::None)
            } else {
                (explore_tools.clone(), ToolChoice::Auto)
            };

            let req = RequestBuilder::new()
                .with_model(self.router.model_for(TaskKind::Reasoning))
                .with_max_tokens(self.config.max_tokens.min(2048))
                .with_temperature(self.config.temperature)
                .with_stream(false)
                .with_tool_choice(choice)
                .with_strict_tools(self.config.strict_tools)
                .with_prompt_cache_key(self.config.prompt_cache_key.clone())
                .add_system_message(&sub_system)
                .with_messages(sub_conv.get_messages())
                .with_tools(tools_for_step)
                .build();

            let cancel = self.cancel_token.clone();
            let resp = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(cancelled_error()),
                res = self.llm_provider.chat(req) => {
                    res.context("Explore subagent LLM call failed")?
                }
            };

            // Aggregate token usage into session totals & receipt without
            // overwriting parent `last_prompt_tokens` or parent conversation.
            if let Some(ref u) = resp.usage {
                self.total_usage.prompt_tokens += u.prompt_tokens;
                self.total_usage.completion_tokens += u.completion_tokens;
                self.total_usage.total_tokens += u.total_tokens;
                self.total_usage.cached_tokens += u.cached_tokens;
                self.total_usage.reasoning_tokens += u.reasoning_tokens;
                if let Some(receipt) = self.current_receipt.as_mut() {
                    receipt.add_usage_details(
                        u.prompt_tokens,
                        u.completion_tokens,
                        u.cached_tokens,
                        u.reasoning_tokens,
                    );
                }
            }

            if !resp.content.trim().is_empty() {
                last_answer = resp.content.clone();
            }

            if resp.tool_calls.is_empty() || is_final_step {
                let final_text = if resp.content.trim().is_empty() {
                    if last_answer.trim().is_empty() {
                        "Explore subagent finished without a summary.".to_string()
                    } else {
                        last_answer
                    }
                } else {
                    resp.content
                };
                let redacted = crate::security::redact(&final_text, api_key.as_deref());
                return Ok(crate::tools::offload::truncate_or_offload(
                    "explore",
                    &redacted,
                    EXPLORE_MAX_OUTPUT_CHARS,
                ));
            }

            sub_conv.push(
                Message::assistant_tool_calls(&resp.content, resp.tool_calls.clone())
                    .with_reasoning(resp.reasoning.clone()),
            );

            for call in &resp.tool_calls {
                if self.is_cancelled() {
                    return Err(cancelled_error());
                }
                let result_text = if !allowed_names.contains(&call.name.as_str()) {
                    format!(
                        "Error: Tool '{}' is not permitted in the read-only explore subagent. Allowed tools: {}",
                        call.name,
                        allowed_names.join(", ")
                    )
                } else if let Some(err) = &call.parse_error {
                    format!(
                        "Error: Invalid JSON arguments for tool '{}': {}",
                        call.name, err
                    )
                } else {
                    let raw_args: HashMap<String, Value> = call
                        .arguments
                        .as_object()
                        .map(|o| {
                            o.iter()
                                .filter(|(_, v)| !v.is_null())
                                .map(|(k, v)| (k.clone(), v.clone()))
                                .collect()
                        })
                        .unwrap_or_default();
                    match self.prepare_tool_args(&call.name, raw_args) {
                        Err(e) => format!("Error: {:#}", e),
                        Ok(norm_args) => match self.permissions.evaluate(&call.name, &norm_args, &root) {
                            Decision::Deny(rule) => {
                                format!("Blocked by permission rule '{}'", rule)
                            }
                            Decision::Allow | Decision::Ask => {
                                let run_hooks =
                                    self.allow_shell && self.hooks.has_hooks_for(&call.name);
                                let pre_blocked = if run_hooks {
                                    let cancel = self.cancel_token.clone();
                                    let pre_res = tokio::select! {
                                        biased;
                                        _ = cancel.cancelled() => return Err(cancelled_error()),
                                        res = self.hooks.run_pre_tool_use(
                                            &call.name,
                                            &norm_args,
                                            &root,
                                            api_key.as_deref(),
                                        ) => res,
                                    };
                                    match pre_res {
                                        Ok(()) => None,
                                        Err(e) => Some(format!("Error: {:#}", e)),
                                    }
                                } else {
                                    None
                                };
                                if let Some(err_msg) = pre_blocked {
                                    err_msg
                                } else {
                                    let offloader = Arc::clone(&self.offloader);
                                    let cancel = self.cancel_token.clone();
                                    let res = tokio::select! {
                                        biased;
                                        _ = cancel.cancelled() => return Err(cancelled_error()),
                                        res = with_offloader(
                                            offloader,
                                            self.tool_registry.execute(&call.name, norm_args.clone()),
                                        ) => res,
                                    };
                                    let (succeeded, mut out) = match res {
                                        Ok(t) => {
                                            let redacted =
                                                crate::security::redact(&t, api_key.as_deref());
                                            (tool_succeeded(&redacted), redacted)
                                        }
                                        Err(e) => (
                                            false,
                                            crate::security::redact(
                                                &format!("Error: {:#}", e),
                                                api_key.as_deref(),
                                            ),
                                        ),
                                    };
                                    if run_hooks && !self.is_cancelled() {
                                        let cancel = self.cancel_token.clone();
                                        let hook_note = tokio::select! {
                                            biased;
                                            _ = cancel.cancelled() => return Err(cancelled_error()),
                                            note = self.hooks.run_post_tool_use(
                                                &call.name,
                                                &norm_args,
                                                &root,
                                                succeeded,
                                                &out,
                                                api_key.as_deref(),
                                            ) => note,
                                        };
                                        if let Some(note) = hook_note {
                                            out.push_str(&note);
                                        }
                                    }
                                    out
                                }
                            }
                        },
                    }
                };
                sub_conv.push(Message::tool_result(&call.id, &call.name, &result_text));
            }
        }

        let fallback = if last_answer.trim().is_empty() {
            format!("Explore subagent reached its {}-step limit.", EXPLORE_MAX_STEPS)
        } else {
            last_answer
        };
        let redacted = crate::security::redact(&fallback, api_key.as_deref());
        Ok(crate::tools::offload::truncate_or_offload(
            "explore",
            &redacted,
            EXPLORE_MAX_OUTPUT_CHARS,
        ))
    }

    /// Request user approval for a destructive tool call over the async UI
    /// channel, with optional session-wide allow choices or edit feedback.
    async fn approve(&mut self, name: &str, args: &HashMap<String, Value>) -> std::result::Result<(), Option<String>> {
        match self
            .request_approval(
                "Cricket wants to run a potentially destructive operation:",
                name,
                args,
                true,
            )
            .await
        {
            ApprovalDecision::ApproveOnce => Ok(()),
            ApprovalDecision::ApproveAllSession => {
                self.permissions.allow_all_for_session();
                Ok(())
            }
            ApprovalDecision::ApproveEditsSession => {
                self.permissions.allow_edits_for_session();
                Ok(())
            }
            ApprovalDecision::Deny => Err(None),
            ApprovalDecision::DenyWithFeedback(note) => {
                let trimmed = note.trim().to_string();
                Err(if trimmed.is_empty() { None } else { Some(trimmed) })
            }
        }
    }

    /// Request user approval for a verify-gate command when `auto_approve` is off.
    async fn approve_verifier(
        &self,
        tool: &str,
        args: &HashMap<String, Value>,
        source: VerifierSource,
    ) -> bool {
        let origin = match source {
            VerifierSource::OverrideArg => " (from --verify-cmd)",
            VerifierSource::OverrideEnv => " (from CRICKET_VERIFY)",
            VerifierSource::ProjectVerifyFile => " (from .cricket/verify)",
            VerifierSource::AutoDetected => " (auto-detected)",
        };
        let header = format!("Cricket wants to run a verification command{}:", origin);
        matches!(
            self.request_approval(&header, tool, args, false).await,
            ApprovalDecision::ApproveOnce
        )
    }

    async fn request_approval(
        &self,
        header: &str,
        name: &str,
        args: &HashMap<String, Value>,
        session_choices: bool,
    ) -> ApprovalDecision {
        if self.auto_approve {
            return ApprovalDecision::ApproveOnce;
        }

        let api_key = self.config.api_key.as_deref();
        let args_summary = crate::security::redact(&compact_args(args), api_key);
        let root = self.config.abs_codebase_path();
        let preview = crate::preview::render(name, args, &root, self.confine, false)
            .map(|p| crate::security::redact(&p, api_key));
        let colored_preview = crate::preview::render(name, args, &root, self.confine, true)
            .map(|p| crate::security::redact(&p, api_key));

        if let Some(ref tx) = self.event_tx {
            let (response_tx, response_rx) = tokio::sync::oneshot::channel();
            let event = AgentEvent::ApprovalRequested {
                header: header.to_string(),
                tool_name: name.to_string(),
                args_summary,
                preview,
                colored_preview,
                session_choices,
                response_tx,
            };
            if tx.send(event).is_err() {
                return ApprovalDecision::Deny;
            }
            let cancel = self.cancel_token.clone();
            return tokio::select! {
                biased;
                _ = cancel.cancelled() => ApprovalDecision::Deny,
                res = response_rx => res.unwrap_or(ApprovalDecision::Deny),
            };
        }

        let cancel = self.cancel_token.clone();
        let prompt_cancel = cancel.clone();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => ApprovalDecision::Deny,
            decision = PlainFrontend::prompt_approval_stdio_async(
                header.to_string(),
                name.to_string(),
                args_summary,
                preview,
                colored_preview,
                session_choices,
                prompt_cancel,
            ) => decision,
        }
    }

    fn push_message(&mut self, msg: Message) {
        self.tokens_added_since_usage = self
            .tokens_added_since_usage
            .saturating_add(crate::llm::estimate_tokens(std::slice::from_ref(&msg)));
        self.conversation.push(msg);
    }

    fn effective_context_tokens(&self) -> usize {
        match self.last_prompt_tokens {
            Some(pt) => pt.saturating_add(self.tokens_added_since_usage),
            None => self.conversation.estimated_tokens(),
        }
    }

    fn record_usage(&mut self, usage: &Option<Usage>) {
        self.record_usage_with_elapsed(usage, None);
    }

    fn record_usage_with_elapsed(
        &mut self,
        usage: &Option<Usage>,
        elapsed: Option<std::time::Duration>,
    ) {
        if let Some(u) = usage {
            if u.prompt_tokens > 0 {
                self.last_prompt_tokens = Some(u.prompt_tokens);
                self.tokens_added_since_usage = 0;
            }
            self.total_usage.prompt_tokens += u.prompt_tokens;
            self.total_usage.completion_tokens += u.completion_tokens;
            self.total_usage.total_tokens += u.total_tokens;
            self.total_usage.cached_tokens += u.cached_tokens;
            self.total_usage.reasoning_tokens += u.reasoning_tokens;
            self.prefix_auditor.record_usage(u.prompt_tokens, u.cached_tokens);
            if let Some(dur) = elapsed {
                let ms = dur.as_millis() as u64;
                if u.completion_tokens > 0 {
                    self.turn_llm_tokens += u.completion_tokens;
                    self.turn_llm_elapsed_ms += ms;
                    let secs = dur.as_secs_f64();
                    if secs >= 0.005 {
                        self.last_tokens_per_sec = Some(u.completion_tokens as f64 / secs);
                    }
                }
            }
            let cp = crate::catalog::CatalogProvider::from_config(
                self.config.provider,
                self.config.api_url.as_deref(),
            );
            if let Some(call_cost) = crate::catalog::estimate_cost_usd(
                cp,
                &self.config.model,
                u.prompt_tokens,
                u.cached_tokens,
                u.completion_tokens,
            ) {
                self.turn_cost_usd = Some(self.turn_cost_usd.unwrap_or(0.0) + call_cost);
                self.session_cost_usd = Some(self.session_cost_usd.unwrap_or(0.0) + call_cost);
            }
            if u.cached_tokens > 0 || u.reasoning_tokens > 0 {
                info!(
                    "tokens: {} in ({} cached) + {} out ({} reasoning) = {} (session total {})",
                    u.prompt_tokens,
                    u.cached_tokens,
                    u.completion_tokens,
                    u.reasoning_tokens,
                    u.total_tokens,
                    self.total_usage.total_tokens
                );
            } else {
                info!(
                    "tokens: {} in + {} out = {} (session total {})",
                    u.prompt_tokens,
                    u.completion_tokens,
                    u.total_tokens,
                    self.total_usage.total_tokens
                );
            }
            if let Some(receipt) = self.current_receipt.as_mut() {
                receipt.add_usage_details(
                    u.prompt_tokens,
                    u.completion_tokens,
                    u.cached_tokens,
                    u.reasoning_tokens,
                );
            }
            self.emit_event(AgentEvent::TelemetryUpdated(self.telemetry_snapshot()));
        }
    }

    /// Stage 1 deterministic observation masking: when automatic compaction is
    /// enabled and context reaches 75% of `compact_threshold`, replace large
    /// older tool outputs with compact placeholders while leaving recent tool
    /// results intact.
    ///
    /// Changing an old message makes the provider process everything after it
    /// again instead of reading it from its cache, and the model loses what it
    /// just read. So mask only when that frees a quarter of the threshold. When it
    /// no longer can, the context keeps growing until Stage 2 summarizes it;
    /// masking whatever little is left on every step would hold it at the limit.
    fn maybe_mask_observations(&mut self) -> usize {
        if !self.compact_enabled
            || self.effective_context_tokens() < self.compact_threshold.saturating_mul(3) / 4
        {
            return 0;
        }
        self.mask_older_observations(self.compact_threshold / 4)
    }

    fn enough_to_summarize(&self, older: &[Message]) -> bool {
        older.len() >= 2 && crate::llm::estimate_tokens(older) >= self.compact_threshold / 3
    }

    /// Replace large (`> 600` chars) unmasked `role == "tool"` messages in the
    /// `older` slice (respecting `pinned_task`, `keep_recent`, and tool-batch
    /// boundaries) with compact placeholders, and clear older turns' assistant
    /// `reasoning` blocks while keeping the latest turn's reasoning intact.
    /// Changes nothing if that would free fewer than `min_tokens_freed`.
    fn mask_older_observations(&mut self, min_tokens_freed: usize) -> usize {
        const MASK_PREFIX: &str = "[observation masked:";
        const MASK_MIN_CHARS: usize = 600;
        const MASK_FIRST_LINE_MAX_CHARS: usize = 160;

        let mut messages = self.conversation.get_messages();
        let mut masked_count = 0usize;
        let mut cleared_reasoning = 0usize;
        let mut chars_saved = 0usize;

        // Clear assistant reasoning from completed earlier turns (strictly
        // before the latest `user` message), keeping the latest turn intact.
        if let Some(last_user_idx) = messages.iter().rposition(|m| m.role == "user") {
            for msg in &mut messages[..last_user_idx] {
                if msg.role == "assistant" {
                    if let Some(r) = msg.reasoning.take() {
                        chars_saved += r.chars().count();
                        cleared_reasoning += 1;
                    }
                }
            }
        }

        let rebuilt = if let Some(mut split) = split_conversation(&messages, self.keep_recent) {
            for msg in &mut split.older {
                if msg.role == "assistant" {
                    if let Some(r) = msg.reasoning.take() {
                        chars_saved += r.chars().count();
                        cleared_reasoning += 1;
                    }
                }
                if msg.role != "tool" || msg.content.starts_with(MASK_PREFIX) {
                    continue;
                }
                let char_count = msg.content.chars().count();
                if char_count <= MASK_MIN_CHARS {
                    continue;
                }
                let line_count = msg.content.lines().count();
                let raw_first = msg
                    .content
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .unwrap_or("");
                let first_line = if raw_first.chars().count() > MASK_FIRST_LINE_MAX_CHARS {
                    let truncated: String =
                        raw_first.chars().take(MASK_FIRST_LINE_MAX_CHARS).collect();
                    format!("{}…", truncated)
                } else {
                    raw_first.to_string()
                };
                let tool_name = msg.name.as_deref().unwrap_or("tool");
                let scratch_note = extract_scratch_path(&msg.content)
                    .map(|p| format!(" — full output at {p}"))
                    .unwrap_or_else(|| " — re-run tool if needed".to_string());
                let replacement = format!(
                    "{} {} output ({} chars, {} lines) — {}{}]",
                    MASK_PREFIX, tool_name, char_count, line_count, first_line, scratch_note
                );
                if replacement.len() >= msg.content.len() {
                    continue;
                }
                chars_saved += char_count.saturating_sub(replacement.chars().count());
                msg.content = replacement;
                masked_count += 1;
            }
            let mut out = split.system;
            if let Some(task) = split.pinned_task {
                out.push(task);
            }
            out.extend(split.older);
            out.extend(split.recent);
            out
        } else {
            messages
        };

        if chars_saved / 4 < min_tokens_freed {
            return 0;
        }
        let total_changes = masked_count + cleared_reasoning;
        if total_changes > 0 {
            // Keep counting from what the provider reported: an estimate of the
            // messages alone leaves out the system prompt and the tools.
            if self.last_prompt_tokens.is_some() {
                let left = self.effective_context_tokens().saturating_sub(chars_saved / 4);
                self.last_prompt_tokens = Some(left);
                self.tokens_added_since_usage = 0;
            }
            self.conversation.set_messages(rebuilt);
            self.prefix_auditor.record_mutation("observations_masked");
            let detail = if cleared_reasoning > 0 && masked_count > 0 {
                format!(
                    "Masked {} stale tool observation(s) and cleared {} older reasoning block(s), saved ~{} chars",
                    masked_count, cleared_reasoning, chars_saved
                )
            } else if cleared_reasoning > 0 {
                format!(
                    "Cleared {} older reasoning block(s), saved ~{} chars",
                    cleared_reasoning, chars_saved
                )
            } else {
                format!(
                    "Masked {} stale tool observation(s), saved ~{} chars",
                    masked_count, chars_saved
                )
            };
            info!("{}", detail);
            self.emit_event(AgentEvent::CompactionEvent {
                stage: CompactionStage::ObservationMasking,
                count: total_changes,
                detail,
            });
        }
        total_changes
    }

    /// Manually run Stage 1 observation masking and Stage 2 summarization on
    /// older history, ignoring `compact_enabled`, `compact_threshold`, and
    /// `min_older_tokens`.
    pub async fn compact_now(&mut self) -> Result<String> {
        let before_tokens = self.effective_context_tokens();
        let masked = self.mask_older_observations(0);
        let timer = obs::Timer::start();
        let messages = self.conversation.get_messages();
        let summarized = match split_conversation(&messages, self.keep_recent) {
            Some(split) => self.compact_older_slice(split, false, &timer).await?,
            None => 0,
        };
        if masked == 0 && summarized == 0 {
            return Ok("Nothing to compact yet (history is already short).".to_string());
        }
        self.persist()?;
        let after_tokens = self.conversation.estimated_tokens();
        Ok(format!(
            "Compacted conversation (masked {} observation{}, summarized {} message{}; estimated tokens: {} -> {}).",
            masked,
            if masked == 1 { "" } else { "s" },
            summarized,
            if summarized == 1 { "" } else { "s" },
            before_tokens,
            after_tokens
        ))
    }

    /// If the conversation has grown past the threshold, summarize the older
    /// messages with the model and replace them with a single summary, keeping
    /// the system prompt and the most recent messages intact. Failures are
    /// logged and left non-fatal so a turn can still proceed.
    async fn maybe_compact(&mut self) {
        if !self.compact_enabled || self.effective_context_tokens() < self.compact_threshold {
            return;
        }
        let timer = obs::Timer::start();

        let messages = self.conversation.get_messages();
        let Some(split) = split_conversation(&messages, self.keep_recent) else {
            return;
        };
        if let Err(e) = self.compact_older_slice(split, true, &timer).await {
            log::warn!("Compaction skipped: {}", e);
        }
    }

    /// Summarize `split.older` and rebuild `self.conversation`, preserving the
    /// pinned task and strict role alternation. Returns the number of messages
    /// summarized (0 if skipped or the summary was empty).
    async fn compact_older_slice(
        &mut self,
        split: ConversationSplit,
        enforce_min_tokens: bool,
        timer: &obs::Timer,
    ) -> Result<usize> {
        let older_len = split.older.len();
        if older_len < 2 {
            obs::log_compaction(older_len, timer.elapsed_ms(), false);
            return Ok(0);
        }
        if enforce_min_tokens && !self.enough_to_summarize(&split.older) {
            obs::log_compaction(older_len, timer.elapsed_ms(), false);
            return Ok(0);
        }

        let prev_ctx = (self.last_prompt_tokens, self.tokens_added_since_usage);
        let summary = match self.summarize(&split.older).await {
            Ok(s) if !s.trim().is_empty() => s,
            Ok(_) => {
                self.last_prompt_tokens = prev_ctx.0;
                self.tokens_added_since_usage = prev_ctx.1;
                obs::log_compaction(older_len, timer.elapsed_ms(), false);
                return Ok(0);
            }
            Err(e) => {
                self.last_prompt_tokens = prev_ctx.0;
                self.tokens_added_since_usage = prev_ctx.1;
                obs::log_compaction(older_len, timer.elapsed_ms(), false);
                return Err(e);
            }
        };

        let mut rebuilt = split.system;
        let mut summary_text = match self.plan_checklist.as_ref().filter(|p| !p.is_empty()) {
            Some(plan) => format!(
                "{}\n\n[Summary of earlier conversation]\n{}",
                plan.render(),
                summary
            ),
            None => format!("[Summary of earlier conversation]\n{}", summary),
        };
        // The pinned task is the session's first request. When a later one is
        // what the model is working on, that has to survive word for word too.
        if let Some(request) = self.current_request.as_deref() {
            let still_there = split.pinned_task.iter().chain(&split.recent)
                .any(|m| m.role == "user" && m.content.contains(request));
            if !still_there {
                summary_text.push_str(&format!("\n\n[Current request, word for word]\n{}", request));
            }
        }
        let recent_starts_with_user = split.recent.first().map(|m| m.role == "user").unwrap_or(false);
        if let Some(task) = split.pinned_task {
            rebuilt.push(task);
            if recent_starts_with_user {
                rebuilt.push(Message::new("assistant", &summary_text));
            } else {
                rebuilt.push(Message::new("assistant", "Understood. Continuing the task."));
                rebuilt.push(Message::new("user", &summary_text));
            }
        } else if recent_starts_with_user {
            rebuilt.push(Message::new("assistant", &summary_text));
        } else {
            rebuilt.push(Message::new("user", &summary_text));
        }
        rebuilt.extend(split.recent);
        self.conversation.set_messages(rebuilt);
        self.last_prompt_tokens = None;
        self.tokens_added_since_usage = 0;
        self.prefix_auditor.record_mutation(if enforce_min_tokens {
            "history_compacted"
        } else {
            "manual_compact"
        });
        info!(
            "Compacted conversation: summarized {} earlier messages with {}",
            older_len,
            self.router.model_for(TaskKind::Light)
        );
        self.emit_event(AgentEvent::CompactionEvent {
            stage: CompactionStage::Summarization,
            count: older_len,
            detail: format!(
                "Summarized {} earlier messages with {}",
                older_len,
                self.router.model_for(TaskKind::Light)
            ),
        });
        obs::log_compaction(older_len, timer.elapsed_ms(), true);
        Ok(older_len)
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
            if m.role == "tool" {
                // Otherwise a few long outputs crowd everything else out below.
                let output = crate::tools::truncate_output(&m.content, SUMMARY_TOOL_OUTPUT_CHARS);
                transcript.push_str(&format!("tool: {}\n", output));
            } else if !m.content.trim().is_empty() {
                transcript.push_str(&format!("{}: {}\n", m.role, m.content));
            }
            for tc in &m.tool_calls {
                transcript.push_str(&format!("assistant called {}({})\n", tc.name, tc.arguments));
            }
        }
        let transcript = crate::tools::truncate_output(&transcript, 24_000);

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
    fn register_default_tools(
        tool_registry: &mut ToolRegistry,
        os_sandbox: SharedSandbox,
        skills: SharedSkills,
        codebase_root: std::path::PathBuf,
    ) {
        use std::sync::Arc;

        tool_registry.register(Arc::new(crate::tools::file_tools::ReadFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::EditFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::WriteFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::ListFilesTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::DeleteFileTool));

        tool_registry.register(Arc::new(crate::tools::shell_tools::ShellTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::shell_tools::SmokeRunTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::grep_tools::GrepTool));
        tool_registry.register(Arc::new(crate::tools::map_tools::RepoMapTool));
        tool_registry.register(Arc::new(crate::tools::symbol_tools::FindSymbolTool::with_root(
            codebase_root,
        )));
        tool_registry.register(Arc::new(crate::tools::docs_tools::SearchDocsTool));
        tool_registry.register(Arc::new(LoadSkillTool::new(skills)));
        tool_registry.register(Arc::new(crate::tools::agent_tools::ExploreTool));
        tool_registry.register(Arc::new(crate::tools::agent_tools::UpdatePlanTool));

        tool_registry.register(Arc::new(crate::tools::git_tools::GitTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitStatusTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitDiffTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitLogTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitAddTool::with_sandbox(
            os_sandbox.clone(),
        )));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitCommitTool::with_sandbox(
            os_sandbox,
        )));
    }

    /// Clear conversation history
    #[allow(dead_code)]
    pub fn clear_history(&mut self) {
        self.conversation.clear();
    }
}

struct ConversationSplit {
    system: Vec<Message>,
    pinned_task: Option<Message>,
    older: Vec<Message>,
    recent: Vec<Message>,
}

/// How much of each tool output the Stage 2 summarizer reads.
const SUMMARY_TOOL_OUTPUT_CHARS: usize = 800;

/// Split history into system messages, optional pinned initial user task,
/// compactable `older` messages, and verbatim `recent` tail without starting
/// `recent` on an orphaned tool result.
fn split_conversation(messages: &[Message], keep_recent: usize) -> Option<ConversationSplit> {
    let system: Vec<Message> = messages.iter().filter(|m| m.role == "system").cloned().collect();
    let non_system: Vec<Message> =
        messages.iter().filter(|m| m.role != "system").cloned().collect();

    if non_system.len() <= keep_recent {
        return None;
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

    if body.len() <= keep_recent {
        return None;
    }

    // Keep the recent tail, but don't let it start with an orphaned tool
    // result (providers reject a tool message without its preceding call).
    // Advance `split` past any leading tool results so they are included in
    // `older` and summarized rather than dropped between the two slices.
    let mut split = body.len() - keep_recent;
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
        return None;
    }

    Some(ConversationSplit {
        system,
        pinned_task,
        older: body[..split].to_vec(),
        recent: body[split..].to_vec(),
    })
}

fn bytes_sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

fn file_sha256(path: &std::path::Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    Some(bytes_sha256(&bytes))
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
                if name == ".git" || name == ".cricket" || crate::tools::is_ignored_dir(&name) { continue; }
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
            reasoning: None,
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

    #[test]
    fn enable_os_sandbox_matches_probe_and_fails_closed() {
        let dir = fresh_temp_dir("os-sandbox");
        let mut agent = agent_rooted_at(dir.clone(), false);
        let probe_ok = crate::sandbox::probe_os_sandbox().is_ok();
        let res = agent.enable_os_sandbox(false);
        assert_eq!(res.is_ok(), probe_ok);
        if probe_ok {
            assert!(agent.confine);
            let guard = agent.os_sandbox.read().unwrap();
            let cfg = guard.as_ref().expect("sandbox config should be populated");
            assert!(!cfg.allow_network);
            assert_eq!(cfg.root, std::fs::canonicalize(&dir).unwrap());
        } else {
            assert!(!agent.confine);
            assert!(agent.os_sandbox.read().unwrap().is_none());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_paths_return_errors() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let dir = fresh_temp_dir("non-utf8");
        let non_utf8_root = dir.join(OsStr::from_bytes(b"bad-\xff-dir"));
        std::fs::create_dir_all(&non_utf8_root).unwrap();
        let agent = agent_rooted_at(non_utf8_root, false);

        let cwd_err = agent.resolve_shell_cwd("bash", None).unwrap_err();
        assert!(
            cwd_err
                .to_string()
                .contains("Resolved working directory is not valid UTF-8"),
            "unexpected cwd error: {cwd_err}"
        );

        let mut args = HashMap::new();
        args.insert(
            "path".to_string(),
            serde_json::Value::String("file.txt".to_string()),
        );
        let path_err = agent.prepare_tool_args("read_file", args).unwrap_err();
        assert!(
            path_err
                .to_string()
                .contains("Resolved path is not valid UTF-8"),
            "unexpected path error: {path_err}"
        );

        let _ = std::fs::remove_dir_all(dir);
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
                    parse_error: None,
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
                    parse_error: None,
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

    fn read_call(path: &str) -> ToolCall {
        ToolCall {
            id: "read".to_string(),
            name: "read_file".to_string(),
            arguments: json!({ "path": path }),
            parse_error: None,
        }
    }

    fn tool_results(agent: &Agent) -> Vec<Message> {
        agent.conversation.get_messages().into_iter().filter(|m| m.role == "tool").collect()
    }

    fn nudges(agent: &Agent) -> usize {
        tool_results(agent).iter().filter(|m| m.content.contains("[loop]")).count()
    }

    #[tokio::test]
    async fn alternating_calls_are_nudged_then_stopped() {
        let dir = fresh_temp_dir("loop-abab");
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
        std::fs::write(dir.join("b.txt"), "beta\n").unwrap();
        let steps = (0..20).map(|n| response("", vec![read_call(["a.txt", "b.txt"][n % 2])])).collect();
        let mut agent = scripted_agent(dir, steps);
        agent.set_max_iterations(18);
        let error = agent.run_turn("go").await.unwrap_err().to_string();
        assert!(error.contains("repeated tool loop without progress"), "{error}");
        assert_eq!(nudges(&agent), 1);
        // Two new steps, three repeats up to the nudge, three more up to the stop.
        assert_eq!(tool_results(&agent).len(), 8);
        assert!(tool_results(&agent)[4].content.contains("[loop]"));
    }

    #[tokio::test]
    async fn identical_outputs_too_large_to_show_count_as_repeats() {
        let dir = fresh_temp_dir("loop-spilled");
        std::fs::write(dir.join("big.txt"), "a line of text\n".repeat(4_000)).unwrap();
        let steps = (0..20).map(|_| response("", vec![read_call("big.txt")])).collect();
        let mut agent = scripted_agent(dir, steps);
        agent.set_max_iterations(18);
        let error = agent.run_turn("go").await.unwrap_err().to_string();
        assert!(tool_results(&agent)[0].content.contains(".cricket/scratch/"), "output was not spilled");
        assert!(error.contains("repeated tool loop without progress"), "{error}");
    }

    #[tokio::test]
    async fn model_that_changes_course_after_the_nudge_finishes_normally() {
        let dir = fresh_temp_dir("loop-recovers");
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
        let mut steps: Vec<_> = (0..5).map(|_| response("", vec![read_call("a.txt")])).collect();
        steps.push(response("It says alpha.", vec![]));
        let mut agent = scripted_agent(dir, steps);
        assert_eq!(agent.run_turn("what does a.txt say?").await.unwrap(), "It says alpha.");
        assert_eq!(nudges(&agent), 1);
    }

    #[tokio::test]
    async fn same_check_after_each_edit_is_not_a_loop() {
        let dir = fresh_temp_dir("loop-edit-check");
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
        let mut steps = Vec::new();
        for n in 0..8 {
            steps.push(response("", vec![write_call("w", "notes.txt", &format!("try {n}\n"))]));
            steps.push(response("", vec![read_call("a.txt")]));
        }
        steps.push(response("Done.", vec![]));
        let mut agent = scripted_agent(dir, steps);
        agent.set_max_iterations(20);
        assert_eq!(agent.run_turn("go").await.unwrap(), "Done.");
        assert_eq!(nudges(&agent), 0);
    }

    #[tokio::test]
    async fn rereading_files_whose_output_was_masked_is_not_a_loop() {
        let dir = fresh_temp_dir("loop-masked");
        for n in 0..8 {
            std::fs::write(dir.join(format!("f{n}.txt")), format!("file {n}\n").repeat(200)).unwrap();
        }
        // Two passes over eight files: by the second, the first is masked.
        let mut steps: Vec<_> =
            (0..16).map(|n| response("", vec![read_call(&format!("f{}.txt", n % 8))])).collect();
        steps.push(response("Done.", vec![]));
        let mut agent = scripted_agent(dir, steps);
        agent.set_max_iterations(20);
        agent.set_compact_threshold(6_000);
        // Any summary request would take a scripted reply; masking alone keeps this under it.
        assert_eq!(agent.run_turn("go").await.unwrap(), "Done.");
        assert!(tool_results(&agent)[0].content.starts_with("[observation masked:"));
        assert_eq!(nudges(&agent), 0);
    }

    #[tokio::test]
    async fn turn_cut_off_at_the_cap_ends_with_a_report() {
        let dir = fresh_temp_dir("cap-report");
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response("", vec![write_call("1", "calc.py", "x = 1\n")]),
                response("", vec![read_call("a.txt")]),
                response("Wrote calc.py. The tests are still to do.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config { codebase_path: dir, ..Config::default() };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_max_iterations(2);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        agent.set_event_sender(Some(tx));

        // Still an error: scripts must not take an unfinished task for a success.
        let error = agent.run_turn("write calc.py and its tests").await.unwrap_err().to_string();
        assert!(error.contains("Stopped after 2 tool iterations"), "{error}");
        let mut shown = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let crate::ui::AgentEvent::AssistantMessage { text, .. } = event {
                shown.push(text);
            }
        }
        assert_eq!(shown, ["Wrote calc.py. The tests are still to do."]);
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Failed);
        assert_eq!(receipt.unverified[0].reason, "the turn ended before this was checked");

        // The next turn sees the report, but not the order to stop using tools.
        let asked = mock.seen.lock().unwrap().last().unwrap().last().unwrap().content.clone();
        assert!(asked.contains("[stopped]"), "{asked}");
        let kept = agent.conversation.get_messages();
        assert!(kept.iter().all(|m| !m.content.contains("[stopped]")), "{kept:?}");
        assert_eq!(kept.last().unwrap().role, "assistant");
        assert!(kept.last().unwrap().content.contains("The tests are still to do."));
    }

    #[tokio::test]
    async fn follow_up_request_survives_compaction() {
        let dir = fresh_temp_dir("compact-follow-up");
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
        let mut steps = vec![response("Parser fixed.", vec![])];
        for n in 0..6 {
            steps.push(response("", vec![write_call("w", "notes.txt", &format!("{n}\n"))]));
        }
        steps.push(response("Renamed.", vec![]));
        steps.push(response("They worked on some files.", vec![]));
        steps.push(response("They worked on more files.", vec![]));
        let mut agent = scripted_agent(dir, steps);
        agent.run_turn("fix the parser").await.unwrap();
        agent.run_turn("rename foo to bar").await.unwrap();
        // Twice, since a long turn can be compacted more than once.
        for round in 1..=2 {
            agent.compact_now().await.unwrap();
            let kept = agent.conversation.get_messages();
            assert_eq!(kept[0].content, "fix the parser", "round {round}");
            let copies = kept.iter().filter(|m| m.content.contains("rename foo to bar")).count();
            assert_eq!(copies, 1, "round {round}: {kept:?}");
            for n in 0..4 {
                agent.conversation.add_message("assistant", &format!("note {n}"));
                agent.conversation.add_message("user", &format!("reply {n}"));
            }
        }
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
                    parse_error: None,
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
                    parse_error: None,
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
                parse_error: None,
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

        // Keep `older` above compact_threshold / 3 (2,000 tokens) while keeping
        // the summarizer transcript under its 24,000-char cap so every orphan
        // marker can be asserted intact; put the remaining volume in `recent`.
        let pad = "padding ".repeat(300);
        let recent_pad = "r".repeat(10_000);
        let calls: Vec<ToolCall> = (0..6)
            .map(|i| ToolCall {
                id: format!("c{i}"),
                name: "read_file".to_string(),
                arguments: json!({ "path": format!("file_{i}.rs") }),
                parse_error: None,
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
        seeded.push(Message::new("user", &format!("Now fix it {recent_pad}")));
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

    fn assert_strict_alternation(messages: &[Message]) {
        let non_system: Vec<&Message> = messages.iter().filter(|m| m.role != "system").collect();
        for pair in non_system.windows(2) {
            let (prev, next) = (pair[0], pair[1]);
            assert!(
                !(prev.role == "user" && next.role == "user"),
                "consecutive user messages found: {:?} -> {:?}",
                prev.content,
                next.content
            );
            assert!(
                !(prev.role == "assistant" && prev.tool_calls.is_empty() && next.role == "assistant"),
                "consecutive non-tool assistant messages found: {:?} -> {:?}",
                prev.content,
                next.content
            );
        }
    }

    #[tokio::test]
    async fn compaction_maintains_strict_role_alternation() {
        let big = "x".repeat(9_000);

        // Case 1: pinned_task = Some(user), recent[0] = user
        {
            let mock = Arc::new(MockProvider {
                responses: Mutex::new(VecDeque::from(vec![response("SUMMARY A", vec![])])),
                seen: Mutex::new(Vec::new()),
            });
            let mut agent = Agent::new(Config::default(), mock).unwrap();
            agent.set_auto_save(false);
            let seeded = vec![
                Message::new("user", "ORIGINAL TASK: case A"),
                Message::new("assistant", &format!("a0 {big}")),
                Message::new("user", &format!("u0 {big}")),
                Message::new("assistant", &format!("a1 {big}")),
                Message::new("user", &format!("u1 {big}")),
                Message::new("user", "recent user 0"),
                Message::new("assistant", "recent assistant 1"),
                Message::new("user", "recent user 2"),
                Message::new("assistant", "recent assistant 3"),
                Message::new("user", "recent user 4"),
                Message::new("assistant", "recent assistant 5"),
                Message::new("user", "recent user 6"),
                Message::new("assistant", "recent assistant 7"),
            ];
            agent.conversation.set_messages(seeded);
            agent.maybe_compact().await;
            let after = agent.conversation.get_messages();
            assert_eq!(after[0].role, "user");
            assert_eq!(after[0].content, "ORIGINAL TASK: case A");
            assert_eq!(after[1].role, "assistant");
            assert!(after[1].content.contains("[Summary of earlier conversation]"));
            assert_eq!(after[2].role, "user");
            assert_eq!(after[2].content, "recent user 0");
            assert_strict_alternation(&after);
        }

        // Case 2: pinned_task = Some(user), recent[0] = assistant
        {
            let mock = Arc::new(MockProvider {
                responses: Mutex::new(VecDeque::from(vec![response("SUMMARY B", vec![])])),
                seen: Mutex::new(Vec::new()),
            });
            let mut agent = Agent::new(Config::default(), mock).unwrap();
            agent.set_auto_save(false);
            let seeded = vec![
                Message::new("user", "ORIGINAL TASK: case B"),
                Message::new("assistant", &format!("a0 {big}")),
                Message::new("user", &format!("u0 {big}")),
                Message::new("assistant", &format!("a1 {big}")),
                Message::new("user", &format!("u1 {big}")),
                Message::new("assistant", "recent assistant 0"),
                Message::new("user", "recent user 1"),
                Message::new("assistant", "recent assistant 2"),
                Message::new("user", "recent user 3"),
                Message::new("assistant", "recent assistant 4"),
                Message::new("user", "recent user 5"),
                Message::new("assistant", "recent assistant 6"),
                Message::new("user", "recent user 7"),
            ];
            agent.conversation.set_messages(seeded);
            agent.maybe_compact().await;
            let after = agent.conversation.get_messages();
            assert_eq!(after[0].role, "user");
            assert_eq!(after[0].content, "ORIGINAL TASK: case B");
            assert_eq!(after[1].role, "assistant");
            assert_eq!(after[1].content, "Understood. Continuing the task.");
            assert_eq!(after[2].role, "user");
            assert!(after[2].content.contains("[Summary of earlier conversation]"));
            assert_eq!(after[3].role, "assistant");
            assert_eq!(after[3].content, "recent assistant 0");
            assert_strict_alternation(&after);
        }

        // Case 3: pinned_task = None, recent[0] = user
        {
            let mock = Arc::new(MockProvider {
                responses: Mutex::new(VecDeque::from(vec![response("SUMMARY C", vec![])])),
                seen: Mutex::new(Vec::new()),
            });
            let mut agent = Agent::new(Config::default(), mock).unwrap();
            agent.set_auto_save(false);
            let seeded = vec![
                Message::new("assistant", &format!("a0 {big}")),
                Message::new("user", &format!("u0 {big}")),
                Message::new("assistant", &format!("a1 {big}")),
                Message::new("user", "recent user 0"),
                Message::new("assistant", "recent assistant 1"),
                Message::new("user", "recent user 2"),
                Message::new("assistant", "recent assistant 3"),
                Message::new("user", "recent user 4"),
                Message::new("assistant", "recent assistant 5"),
                Message::new("user", "recent user 6"),
                Message::new("assistant", "recent assistant 7"),
            ];
            agent.conversation.set_messages(seeded);
            agent.maybe_compact().await;
            let after = agent.conversation.get_messages();
            assert_eq!(after[0].role, "assistant");
            assert!(after[0].content.contains("[Summary of earlier conversation]"));
            assert_eq!(after[1].role, "user");
            assert_eq!(after[1].content, "recent user 0");
            assert_strict_alternation(&after);
        }

        // Case 4: pinned_task = None, recent[0] = assistant
        {
            let mock = Arc::new(MockProvider {
                responses: Mutex::new(VecDeque::from(vec![response("SUMMARY D", vec![])])),
                seen: Mutex::new(Vec::new()),
            });
            let mut agent = Agent::new(Config::default(), mock).unwrap();
            agent.set_auto_save(false);
            let seeded = vec![
                Message::new("assistant", &format!("a0 {big}")),
                Message::new("user", &format!("u0 {big}")),
                Message::new("assistant", &format!("a1 {big}")),
                Message::new("user", &format!("u1 {big}")),
                Message::new("assistant", "recent assistant 0"),
                Message::new("user", "recent user 1"),
                Message::new("assistant", "recent assistant 2"),
                Message::new("user", "recent user 3"),
                Message::new("assistant", "recent assistant 4"),
                Message::new("user", "recent user 5"),
                Message::new("assistant", "recent assistant 6"),
                Message::new("user", "recent user 7"),
            ];
            agent.conversation.set_messages(seeded);
            agent.maybe_compact().await;
            let after = agent.conversation.get_messages();
            assert_eq!(after[0].role, "user");
            assert!(after[0].content.contains("[Summary of earlier conversation]"));
            assert_eq!(after[1].role, "assistant");
            assert_eq!(after[1].content, "recent assistant 0");
            assert_strict_alternation(&after);
        }
    }

    #[tokio::test]
    async fn compaction_does_not_refire_when_recent_alone_exceeds_threshold() {
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response("SUMMARY: first compaction", vec![]),
                response("UNEXPECTED second compaction", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        let old_chunk = "o".repeat(2_500);
        let huge_file = "f".repeat(14_000);
        let seeded = vec![
            Message::new("user", "ORIGINAL TASK: review two huge files"),
            Message::new("assistant", &old_chunk),
            Message::new("user", &old_chunk),
            Message::new("assistant", &old_chunk),
            Message::new("user", &old_chunk),
            Message::new("assistant", "r0"),
            Message::new("user", "r1"),
            Message::new("assistant", "r2"),
            Message::new("user", "r3"),
            Message::new("assistant", "reading file A"),
            Message::new("user", &huge_file),
            Message::new("assistant", "reading file B"),
            Message::new("user", &huge_file),
        ];
        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() >= 6_000);

        agent.maybe_compact().await;
        assert_eq!(mock.seen.lock().unwrap().len(), 1);

        // Appending two tiny messages moves `[ack, summary, r0, r1]` into `older`
        // while the two huge file reads remain inside `recent`. Total tokens stay
        // well above compact_threshold, but `older` is far below compact_threshold / 3.
        agent.conversation.add_message("assistant", "ok");
        agent.conversation.add_message("user", "continue");
        assert!(agent.conversation.estimated_tokens() >= 6_000);
        let before = agent.conversation.get_messages();

        agent.maybe_compact().await;
        assert_eq!(
            mock.seen.lock().unwrap().len(),
            1,
            "compaction must not re-fire when only `recent` exceeds the threshold"
        );
        assert_eq!(agent.conversation.get_messages().len(), before.len());
    }

    #[tokio::test]
    async fn effective_context_tokens_uses_real_prompt_tokens_and_triggers_compaction() {
        use crate::llm::Usage;

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response("SUMMARY: real usage", vec![])])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        agent.set_compact_threshold(100);
        assert_eq!(agent.compact_threshold, 1000);
        agent.set_compact_threshold(6000);

        // Keep `older` >= compact_threshold / 3 (2000 tokens = 8000 chars) while
        // keeping total `conversation.estimated_tokens()` well below 6000.
        let chunk = "o".repeat(4500);
        let seeded = vec![
            Message::new("user", "ORIGINAL TASK: test prompt token tracking"),
            Message::new("assistant", &chunk),
            Message::new("user", &chunk),
            Message::new("assistant", "r0"),
            Message::new("user", "r1"),
            Message::new("assistant", "r2"),
            Message::new("user", "r3"),
            Message::new("assistant", "r4"),
            Message::new("user", "r5"),
            Message::new("assistant", "r6"),
            Message::new("user", "r7"),
        ];
        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() < 6000);

        // Without real prompt_tokens, compaction does not trigger.
        agent.maybe_compact().await;
        assert!(mock.seen.lock().unwrap().is_empty());

        // Real prompt_tokens just below threshold + zero-token report leaves tracking intact.
        agent.record_usage(&Some(Usage {
            prompt_tokens: 5800,
            ..Default::default()
        }));
        agent.record_usage(&Some(Usage::default()));
        assert_eq!(agent.effective_context_tokens(), 5800);
        agent.maybe_compact().await;
        assert!(mock.seen.lock().unwrap().is_empty());

        // Adding a message pushes effective_context_tokens over threshold (5800 + 250 = 6050).
        agent.push_message(Message::new("assistant", &"d".repeat(1000)));
        assert_eq!(agent.effective_context_tokens(), 6050);

        agent.maybe_compact().await;
        assert_eq!(mock.seen.lock().unwrap().len(), 1);
        assert!(agent.last_prompt_tokens.is_none());
        assert_eq!(agent.tokens_added_since_usage, 0);
        assert!(agent
            .conversation
            .get_messages()
            .iter()
            .any(|m| m.content.contains("[Summary of earlier conversation]")));

        // Verify new_session() clears prompt token tracking.
        agent.record_usage(&Some(Usage {
            prompt_tokens: 3200,
            ..Default::default()
        }));
        agent.push_message(Message::new("user", &"x".repeat(400)));
        assert_eq!(agent.effective_context_tokens(), 3300);
        agent.new_session().unwrap();
        assert!(agent.last_prompt_tokens.is_none());
        assert_eq!(agent.tokens_added_since_usage, 0);

        // Verify resume() clears prompt token tracking.
        agent.record_usage(&Some(Usage {
            prompt_tokens: 3200,
            ..Default::default()
        }));
        agent.push_message(Message::new("user", &"x".repeat(400)));
        let saved = saved_session(&agent);
        agent.resume(saved).unwrap();
        assert!(agent.last_prompt_tokens.is_none());
        assert_eq!(agent.tokens_added_since_usage, 0);
    }

    #[test]
    fn stage1_maybe_mask_observations_masks_only_older_large_tool_outputs() {
        use crate::llm::Usage;

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock).unwrap();
        agent.set_auto_save(false);

        let long_first_line = format!("{}é{}", "a".repeat(159), "b".repeat(40));
        let old_read_output = format!("\n  \n  {long_first_line}\n{}\n", "line\n".repeat(700));
        let old_bash_output = format!("\ncargo test\n{}\n", "ok\n".repeat(1_200));
        let recent_bash_output = format!("recent header\n{}\n", "z".repeat(800));
        assert!(old_read_output.chars().count() > 600);
        assert!(old_bash_output.chars().count() > 600);
        assert!(recent_bash_output.chars().count() > 600);

        let old_calls = vec![
            ToolCall {
                id: "c1".into(),
                name: "read_file".into(),
                arguments: json!({ "path": "src/lib.rs" }),
                parse_error: None,
            },
            ToolCall {
                id: "c2".into(),
                name: "bash".into(),
                arguments: json!({ "command": "cargo test" }),
                parse_error: None,
            },
            ToolCall {
                id: "c3".into(),
                name: "read_file".into(),
                arguments: json!({ "path": "short.txt" }),
                parse_error: None,
            },
        ];
        let recent_calls = vec![ToolCall {
            id: "c4".into(),
            name: "bash".into(),
            arguments: json!({ "command": "ls" }),
            parse_error: None,
        }];
        let seeded = vec![
            Message::new("user", "ORIGINAL TASK: mask stale outputs"),
            Message::assistant_tool_calls("", old_calls),
            Message::tool_result("c1", "read_file", &old_read_output),
            Message::tool_result("c2", "bash", &old_bash_output),
            Message::tool_result("c3", "read_file", "short output"),
            Message::assistant_tool_calls("", recent_calls),
            Message::tool_result("c4", "bash", &recent_bash_output),
            Message::new("assistant", "recent 2"),
            Message::new("user", "recent 3"),
            Message::new("assistant", "recent 4"),
            Message::new("user", "recent 5"),
            Message::new("assistant", "recent 6"),
            Message::new("user", "recent 7"),
        ];
        agent.conversation.set_messages(seeded);

        // Just below 75% of 6000 (4500): nothing masked.
        agent.record_usage(&Some(Usage {
            prompt_tokens: 4499,
            ..Default::default()
        }));
        assert_eq!(agent.maybe_mask_observations(), 0);

        // At 75% (4500): masks only the two large older tool outputs.
        agent.record_usage(&Some(Usage {
            prompt_tokens: 4500,
            ..Default::default()
        }));
        assert_eq!(agent.maybe_mask_observations(), 2);
        // Counted down from the reported 4500 by what was freed.
        let left = agent.last_prompt_tokens.unwrap();
        assert!((1_000..3_000).contains(&left), "{left}");
        assert_eq!(agent.tokens_added_since_usage, 0);

        let after = agent.conversation.get_messages();
        let expected_c1_first = format!("{}é…", "a".repeat(159));
        assert!(
            after[2].content.starts_with(&format!(
                "[observation masked: read_file output ({} chars, {} lines) — {} — re-run tool if needed]",
                old_read_output.chars().count(),
                old_read_output.lines().count(),
                expected_c1_first
            )),
            "unexpected masked read_file content: {}",
            after[2].content
        );
        assert!(after[2].content.len() < old_read_output.len());
        assert_eq!(
            after[3].content,
            format!(
                "[observation masked: bash output ({} chars, {} lines) — cargo test — re-run tool if needed]",
                old_bash_output.chars().count(),
                old_bash_output.lines().count()
            )
        );
        assert_eq!(after[4].content, "short output");
        assert_eq!(after[6].content, recent_bash_output);

        // Re-running leaves already-masked observations untouched.
        let snapshot = after.clone();
        assert_eq!(agent.mask_older_observations(0), 0);
        assert_eq!(
            agent.conversation.get_messages()[2].content,
            snapshot[2].content
        );
        assert_eq!(
            agent.conversation.get_messages()[3].content,
            snapshot[3].content
        );
    }

    #[test]
    fn masking_waits_for_a_worthwhile_batch() {
        // Threshold 6000: masking starts at 4500 and wants to free 1500 tokens.
        let history = |old_results: usize, notes: &str| {
            let mut messages = vec![Message::new("user", "TASK")];
            for n in 0..old_results {
                messages.push(Message::assistant_tool_calls("", vec![read_call(&format!("f{n}"))]));
                messages.push(Message::tool_result("read", "read_file", &"r".repeat(4_000)));
            }
            messages.push(Message::new("assistant", notes));
            for n in 0..8 {
                messages.push(Message::new(["user", "assistant"][n % 2], "recent"));
            }
            messages
        };
        let masked_at = |context: usize, messages: Vec<Message>| {
            let mut agent = agent_rooted_at(fresh_temp_dir("mask-batch"), false);
            agent.conversation.set_messages(messages);
            agent.last_prompt_tokens = Some(context);
            agent.maybe_mask_observations()
        };
        assert_eq!(masked_at(4_400, history(2, "")), 0, "below the starting point");
        assert_eq!(masked_at(4_600, history(1, "")), 0, "frees only about 1000 tokens");
        assert_eq!(masked_at(4_600, history(2, "")), 2);
        // Over the threshold with little to summarize: still worth waiting.
        assert_eq!(masked_at(6_100, history(1, "")), 0);
        // Even when a summary is due: that frees far more than this would.
        assert_eq!(masked_at(6_100, history(1, &"n".repeat(5_000))), 0);
    }

    #[tokio::test]
    async fn long_reading_turn_masks_in_batches() {
        let dir = fresh_temp_dir("mask-turn");
        let mut steps = Vec::new();
        for n in 0..14 {
            std::fs::write(dir.join(format!("f{n}.txt")), format!("{n} {}\n", "x".repeat(4_000))).unwrap();
            steps.push(response("", vec![read_call(&format!("f{n}.txt"))]));
        }
        steps.push(response("Done.", vec![]));
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(steps)),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config { codebase_path: dir, ..Config::default() };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_save(false);
        // The four results that are never masked nearly fill the space below 4500,
        // where masking starts, so every further read crosses it again.
        agent.set_compact_threshold(6_000);
        assert_eq!(agent.run_turn("read them all").await.unwrap(), "Done.");

        let seen = mock.seen.lock().unwrap();
        let rewritten: Vec<usize> = seen.windows(2)
            .map(|pair| pair[0].iter().zip(&pair[1]).filter(|(a, b)| a.content != b.content).count())
            .filter(|&changed| changed > 0)
            .collect();
        assert!(!rewritten.is_empty(), "nothing was masked");
        assert!(rewritten.iter().all(|&changed| changed >= 2), "masked piecemeal: {rewritten:?}");
    }

    /// Reads a new file and writes a note on every step, and reports more
    /// prompt tokens than Cricket's own estimate, as real providers do.
    struct LongTaskProvider {
        steps: usize,
        seen: Mutex<Vec<Vec<Message>>>,
        summaries: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl LLMProvider for LongTaskProvider {
        async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
            let estimate = crate::llm::estimate_tokens(&request.messages);
            let usage = Some(crate::llm::Usage {
                prompt_tokens: estimate * 13 / 10 + 3_000,
                ..Default::default()
            });
            if request.messages.iter().any(|m| m.content.starts_with("Summarize this coding-session")) {
                self.summaries.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return Ok(LLMResponse { usage, ..response("SUMMARY of the work so far", vec![]) });
            }
            let mut seen = self.seen.lock().unwrap();
            seen.push(request.messages.clone());
            let n = seen.len();
            let reply = if n > self.steps {
                response("Done.", vec![])
            } else {
                response(&format!("note {n} {}", "n".repeat(2_000)), vec![read_call(&format!("f{n}.txt"))])
            };
            Ok(LLMResponse { usage, ..reply })
        }

        fn name(&self) -> &str { "long-task" }
        async fn is_available(&self) -> bool { true }
    }

    #[tokio::test]
    async fn long_task_is_summarized_instead_of_masked_on_every_step() {
        let dir = fresh_temp_dir("mask-forever");
        for n in 1..=60 {
            std::fs::write(dir.join(format!("f{n}.txt")), format!("{n} {}\n", "x".repeat(4_000))).unwrap();
        }
        let provider = Arc::new(LongTaskProvider {
            steps: 60,
            seen: Mutex::new(Vec::new()),
            summaries: Default::default(),
        });
        let config = Config { codebase_path: dir, ..Config::default() };
        let mut agent = Agent::new(config, provider.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_stream(false);
        agent.set_max_iterations(80);
        agent.set_compact_threshold(12_000);
        assert_eq!(agent.run_turn("read them all").await.unwrap(), "Done.");

        // Which requests changed something the model had already been sent.
        let seen = provider.seen.lock().unwrap();
        let rewritten: Vec<usize> = seen.windows(2).enumerate()
            .filter(|(_, pair)| pair[0].iter().zip(&pair[1]).any(|(a, b)| a.role != "system" && a.content != b.content))
            .map(|(step, _)| step)
            .collect();
        assert!(!rewritten.is_empty(), "history never shrank");
        assert!(rewritten.windows(2).all(|w| w[1] - w[0] > 1), "history rewritten step after step: {rewritten:?}");
        assert!(provider.summaries.load(std::sync::atomic::Ordering::SeqCst) > 0, "never summarized");
        let largest = seen.iter().map(|m| crate::llm::estimate_tokens(m) * 13 / 10 + 3_000).max().unwrap();
        // The newest steps, which are never touched, take about 11000 here, and a
        // summary waits for a third of the threshold on top of that.
        assert!(largest < 12_000 * 3 / 2, "context grew to {largest}");
    }

    #[tokio::test]
    async fn receipt_lists_commits_made_during_the_turn() {
        let dir = fresh_temp_dir("rcpt-commit");
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git").arg("-C").arg(&dir)
                .args(["-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false"])
                .args(args).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        };
        git(&["init", "-q"]);
        std::fs::write(dir.join("notes.txt"), "one\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "-q", "-m", "earlier work"]);
        std::fs::write(dir.join("notes.txt"), "two\n").unwrap();

        let commit = ToolCall {
            id: "1".into(),
            name: "bash".into(),
            arguments: json!({ "command":
                "git -c user.name=t -c user.email=t@localhost -c commit.gpgsign=false commit -q -am 'eval: tidy'" }),
            parse_error: None,
        };
        let mut agent = scripted_agent(dir.clone(), vec![
            response("", vec![commit]),
            response("Committed notes.txt.", vec![]),
            response("Nothing to do.", vec![]),
        ]);
        agent.run_turn("commit the change").await.unwrap();
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.commits.len(), 1, "{receipt:?}");
        assert!(receipt.commits[0].ends_with(" eval: tidy"), "{receipt:?}");
        assert!(receipt.render_text(false).contains("eval: tidy"), "{}", receipt.render_text(false));

        agent.run_turn("anything else?").await.unwrap();
        assert!(agent.take_receipt().unwrap().commits.is_empty());
    }

    #[tokio::test]
    async fn run_turn_stage1_masking_prevents_stage2_summarization() {
        // Only one response is queued: if Stage 2 summarization fired, it would
        // consume this response and panic on the missing second response.
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response(
                "Final answer after masking.",
                vec![],
            )])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        let huge_read = format!("pub fn alpha() {{}}\n{}", "r".repeat(13_000));
        let huge_bash = format!("cargo check\n{}", "b".repeat(13_000));
        let calls = vec![
            ToolCall {
                id: "c1".into(),
                name: "read_file".into(),
                arguments: json!({ "path": "src/lib.rs" }),
                parse_error: None,
            },
            ToolCall {
                id: "c2".into(),
                name: "bash".into(),
                arguments: json!({ "command": "cargo check" }),
                parse_error: None,
            },
        ];
        let seeded = vec![
            Message::new("user", "ORIGINAL TASK: refactor module"),
            Message::assistant_tool_calls("", calls),
            Message::tool_result("c1", "read_file", &huge_read),
            Message::tool_result("c2", "bash", &huge_bash),
            Message::new("assistant", "recent 0"),
            Message::new("user", "recent 1"),
            Message::new("assistant", "recent 2"),
            Message::new("user", "recent 3"),
            Message::new("assistant", "recent 4"),
            Message::new("user", "recent 5"),
            Message::new("assistant", "recent 6"),
            Message::new("user", "recent 7"),
        ];
        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() >= 6000);

        let answer = agent.run_turn("continue").await.unwrap();
        assert_eq!(answer, "Final answer after masking.");

        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "Stage 2 summarizer must not be invoked");
        let sent = &seen[0];
        assert!(sent
            .iter()
            .any(|m| m.content.starts_with("[observation masked: read_file output")));
        assert!(sent
            .iter()
            .any(|m| m.content.starts_with("[observation masked: bash output")));
        assert!(!sent
            .iter()
            .any(|m| m.content.contains("[Summary of earlier conversation]")));
    }

    #[tokio::test]
    async fn compact_now_forces_compaction_and_handles_short_history() {
        use crate::llm::Usage;

        // Short history returns early without calling the LLM.
        {
            let mock = Arc::new(MockProvider {
                responses: Mutex::new(VecDeque::new()),
                seen: Mutex::new(Vec::new()),
            });
            let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
            agent.set_auto_save(false);
            agent.conversation.set_messages(vec![
                Message::new("user", "hi"),
                Message::new("assistant", "hello"),
            ]);
            let msg = agent.compact_now().await.unwrap();
            assert!(msg.contains("Nothing to compact yet"), "got: {msg}");
            assert!(mock.seen.lock().unwrap().is_empty());
        }

        // Below compact_threshold and min_older_tokens, with auto compaction disabled.
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response(
                "SUMMARY: forced compaction",
                vec![],
            )])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_compaction(false);

        let tool_output = format!("first line\n{}", "x".repeat(700));
        let calls = vec![ToolCall {
            id: "c1".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "src/main.rs" }),
            parse_error: None,
        }];
        let seeded = vec![
            Message::new("user", "ORIGINAL TASK: manual compact"),
            Message::assistant_tool_calls("", calls),
            Message::tool_result("c1", "read_file", &tool_output),
            Message::new("assistant", "noted"),
            Message::new("user", "recent 0"),
            Message::new("assistant", "recent 1"),
            Message::new("user", "recent 2"),
            Message::new("assistant", "recent 3"),
            Message::new("user", "recent 4"),
            Message::new("assistant", "recent 5"),
            Message::new("user", "recent 6"),
            Message::new("assistant", "recent 7"),
        ];
        agent.conversation.set_messages(seeded);
        assert!(agent.conversation.estimated_tokens() < 6000);
        agent.record_usage(&Some(Usage {
            prompt_tokens: 900,
            ..Default::default()
        }));

        let msg = agent.compact_now().await.unwrap();
        assert!(msg.contains("masked 1 observation,"), "got: {msg}");
        assert!(msg.contains("summarized 3 messages;"), "got: {msg}");
        assert!(msg.contains("estimated tokens: 900 -> "), "got: {msg}");

        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let transcript = &seen[0]
            .iter()
            .find(|m| m.role == "user")
            .unwrap()
            .content;
        assert!(transcript.contains("[observation masked: read_file output"));
        drop(seen);

        let after = agent.conversation.get_messages();
        assert_eq!(after[0].role, "user");
        assert_eq!(after[0].content, "ORIGINAL TASK: manual compact");
        assert!(after
            .iter()
            .any(|m| m.content.contains("[Summary of earlier conversation]")));
        assert_strict_alternation(&after);
        assert!(agent.last_prompt_tokens.is_none());
        assert_eq!(agent.tokens_added_since_usage, 0);
    }

    #[tokio::test]
    async fn failed_turn_merges_consecutive_user_messages_on_retry() {
        struct FailOnceProvider {
            calls: Mutex<usize>,
            seen: Mutex<Vec<Vec<Message>>>,
        }

        #[async_trait]
        impl LLMProvider for FailOnceProvider {
            async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
                self.seen.lock().unwrap().push(request.messages.clone());
                let mut calls = self.calls.lock().unwrap();
                *calls += 1;
                if *calls == 1 {
                    anyhow::bail!("simulated provider failure");
                }
                Ok(response("Recovered.", vec![]))
            }
            fn name(&self) -> &str {
                "fail-once"
            }
            async fn is_available(&self) -> bool {
                true
            }
        }

        let provider = Arc::new(FailOnceProvider {
            calls: Mutex::new(0),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), provider.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_verify(false);
        agent.set_force_first_tool(false);

        let err = agent.run_turn("first prompt").await.unwrap_err();
        assert!(format!("{err:#}").contains("simulated provider failure"));

        let reply = agent.run_turn("second prompt").await.unwrap();
        assert_eq!(reply, "Recovered.");

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        let retry_msgs = &seen[1];
        assert_strict_alternation(retry_msgs);
        let user_msgs: Vec<&Message> = retry_msgs.iter().filter(|m| m.role == "user").collect();
        assert_eq!(user_msgs.len(), 1);
        assert_eq!(user_msgs[0].content, "first prompt\n\nsecond prompt");
    }

    #[tokio::test]
    async fn summarize_bounds_oversized_transcript() {
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![response("short summary", vec![])])),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(Config::default(), mock.clone()).unwrap();
        agent.set_auto_save(false);

        let huge = "x".repeat(30_000);
        let messages = vec![
            Message::new("user", &huge),
            Message::new("assistant", &huge),
        ];
        let summary = agent.summarize(&messages).await.unwrap();
        assert_eq!(summary, "short summary");

        let seen = mock.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let transcript = &seen[0]
            .iter()
            .find(|m| m.role == "user")
            .expect("summarizer request should include transcript user message")
            .content;
        assert!(
            transcript.chars().count() <= 24_200,
            "transcript length {} exceeded cap",
            transcript.chars().count()
        );
        assert!(
            transcript.contains("characters truncated"),
            "oversized transcript should contain truncation marker"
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
            parse_error: None,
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
            parse_error: None,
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
            parse_error: None,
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

    /// A project whose one test needs `calc.add` to add. Uses `unittest`, so it
    /// runs with or without pytest installed.
    fn python_project_with_a_test(tag: &str) -> std::path::PathBuf {
        let dir = fresh_temp_dir(tag);
        std::fs::write(
            dir.join("test_calc.py"),
            "import unittest\nfrom calc import add\n\nclass AddTest(unittest.TestCase):\n    \
             def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
        )
        .unwrap();
        dir
    }

    const WRONG_ADD: &str = "def add(a, b):\n    return a - b\n";
    const RIGHT_ADD: &str = "def add(a, b):\n    return a + b\n";

    fn cut_off(content: &str, tool_calls: Vec<ToolCall>) -> LLMResponse {
        LLMResponse { finish_reason: Some("length".to_string()), ..response(content, tool_calls) }
    }

    #[tokio::test]
    async fn model_is_told_when_its_tool_call_was_cut_off() {
        let dir = tempfile::tempdir().unwrap();
        let half = ToolCall {
            parse_error: Some("EOF while parsing a string at line 1 column 9805".to_string()),
            ..write_call("1", "game.txt", "")
        };
        let mut agent = scripted_agent(std::fs::canonicalize(dir.path()).unwrap(), vec![
            cut_off("", vec![half]),
            response("Done.", vec![]),
        ]);
        agent.run_turn("write a game").await.unwrap();
        let messages = agent.conversation.get_messages();
        let told = &messages.iter().find(|m| m.role == "tool").unwrap().content;
        assert!(told.contains("cut off") && told.contains("write_file") && told.contains(&agent.config.max_tokens.to_string()), "{told}");
        assert!(!told.contains("JSON"), "it wrote valid JSON as far as it got: {told}");
        assert!(!dir.path().join("game.txt").exists());
    }

    #[tokio::test]
    async fn answer_that_was_cut_off_is_continued() {
        let dir = tempfile::tempdir().unwrap();
        // The second reply is all thinking, with no room left for an answer.
        let mut agent = scripted_agent(std::fs::canonicalize(dir.path()).unwrap(), vec![
            cut_off("The answer is", vec![]),
            cut_off("", vec![]),
            response("forty-two.", vec![]),
        ]);
        assert_eq!(agent.run_turn("what is it?").await.unwrap(), "forty-two.");
        let messages = agent.conversation.get_messages();
        assert_eq!(messages.iter().filter(|m| m.role == "user" && m.content.contains("cut off")).count(), 2);
        assert!(messages.iter().any(|m| m.role == "assistant" && m.content == "The answer is"));
        assert!(messages.iter().all(|m| !m.content.is_empty()), "providers refuse empty messages: {messages:?}");
    }

    #[tokio::test]
    async fn endlessly_cut_off_answer_ends_the_turn_and_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let mut agent = scripted_agent(std::fs::canonicalize(dir.path()).unwrap(), vec![cut_off("on and on", vec![]); 3]);
        let answer = agent.run_turn("ramble").await.unwrap();
        assert!(answer.starts_with("on and on") && answer.contains("cut off"), "{answer}");
        assert!(!agent.last_turn_unverified);
    }

    #[tokio::test]
    async fn program_that_asks_for_input_passes_the_gate() {
        if !python3_available() {
            eprintln!("skipping program_that_asks_for_input_passes_the_gate: no python3");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut agent = scripted_agent(std::fs::canonicalize(dir.path()).unwrap(), vec![
            response("", vec![write_call("1", "tower.py", "print('A dragon sleeps.')\ninput('> ')\n")]),
            response("Here is the game.", vec![]),
        ]);
        assert_eq!(agent.run_turn("write a text adventure").await.unwrap(), "Here is the game.");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        assert!(receipt.checks[0].duration_ms < 5_000, "it waited for input: {receipt:?}");
    }

    #[tokio::test]
    async fn program_that_needs_a_display_is_unverified_not_broken() {
        if !python3_available() {
            eprintln!("skipping program_that_needs_a_display_is_unverified_not_broken: no python3");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        // Refuses every display, so the host having xvfb-run makes no difference.
        let game = "raise SystemExit('_tkinter.TclError: no display name and no $DISPLAY environment variable')\n";
        let mut agent = scripted_agent(std::fs::canonicalize(dir.path()).unwrap(), vec![
            response("", vec![write_call("1", "game.py", game)]),
            response("Here is the game.", vec![]),
        ]);
        let answer = agent.run_turn("write a game").await.unwrap();
        assert!(answer.contains("Here is the game.") && answer.contains("display"), "{answer}");
        assert!(!agent.conversation.get_messages().iter().any(|m| m.content.contains("Fix the problem above")));
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert!(receipt.checks.is_empty(), "nothing was checked: {receipt:?}");
    }

    #[tokio::test]
    async fn verify_gate_rejects_code_that_fails_the_projects_tests() {
        if !python3_available() {
            eprintln!("skipping verify_gate_rejects_code_that_fails_the_projects_tests: no python3");
            return;
        }
        let dir = python_project_with_a_test("gate-tests");
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "calc.py", WRONG_ADD)]),
            // calc.py runs without crashing, but the project's test fails.
            response("add() works.", vec![]),
            response("", vec![write_call("2", "calc.py", RIGHT_ADD)]),
            response("Fixed.", vec![]),
        ]);
        assert_eq!(agent.run_turn("implement add").await.unwrap(), "Fixed.");
        assert!(
            agent.conversation.get_messages().iter()
                .any(|m| m.content.contains("[verify]") && m.content.contains("test_add")),
            "the failing test's output should have been fed back"
        );
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified);
        assert_eq!(receipt.changes[0].checked_by, Some(CheckKind::Test));
        assert_eq!(test_runs(&receipt), [false, true]);
        assert!(receipt.render_text(false).contains("1/1 files · tests passed"), "{receipt:?}");
    }

    /// Outcomes of the test-suite runs on a receipt, in order.
    fn test_runs(receipt: &crate::receipt::Receipt) -> Vec<bool> {
        receipt.checks.iter().filter(|c| c.kind == CheckKind::Test).map(|c| c.passed).collect()
    }

    fn verify_messages(agent: &Agent) -> usize {
        agent.conversation.get_messages().iter().filter(|m| m.content.starts_with("[verify]")).count()
    }

    #[tokio::test]
    async fn receipt_does_not_claim_tests_that_never_ran() {
        if !python3_available() {
            eprintln!("skipping receipt_does_not_claim_tests_that_never_ran: no python3");
            return;
        }
        // No tests in the project at all.
        let mut agent = scripted_agent(fresh_temp_dir("gate-no-tests"), vec![
            response("", vec![write_call("1", "calc.py", WRONG_ADD)]),
            response("Done.", vec![]),
        ]);
        assert_eq!(agent.run_turn("implement add").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.changes[0].checked_by, Some(CheckKind::Run));
        assert!(receipt.render_text(false).contains("1/1 files · ran (no tests found)"));

        // Tests exist, but a rule forbids running them.
        let mut agent = scripted_agent(python_project_with_a_test("gate-denied-tests"), vec![
            response("", vec![write_call("1", "calc.py", WRONG_ADD)]),
            response("Done.", vec![]),
        ]);
        agent.add_deny_rule("bash(python3 -B -m *)").unwrap();
        assert_eq!(agent.run_turn("implement add").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        assert!(test_runs(&receipt).is_empty());
        assert_eq!(receipt.changes[0].checked_by, Some(CheckKind::Run));
        let text = receipt.render_text(false);
        assert!(text.contains("ran (tests not run: verification command blocked"), "{text}");
    }

    #[tokio::test]
    async fn cargo_project_without_tests_is_only_compiled() {
        let dir = fresh_temp_dir("gate-cargo-untested");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"untested\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "src/lib.rs", "pub fn add(a: i32, b: i32) -> i32 { a - b }\n")]),
            response("Done.", vec![]),
        ]);
        assert_eq!(agent.run_turn("implement add").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        let source = receipt.changes.iter().find(|c| c.path == pb("src/lib.rs")).unwrap();
        assert_eq!(source.checked_by, Some(CheckKind::Compile), "{receipt:?}");
        assert_eq!(receipt.untested.as_deref(), Some("no tests found"));
    }

    /// A dependency-free library project that has never been built, so it has
    /// no Cargo.lock.
    fn fresh_cargo_project(tag: &str) -> std::path::PathBuf {
        let dir = fresh_temp_dir(tag);
        let pkg = tag.replace('-', "_");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("Cargo.toml"),
            format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        )
        .unwrap();
        dir
    }

    #[tokio::test]
    async fn lock_file_written_by_cargo_check_does_not_fail_it() {
        let mut agent = scripted_agent(fresh_cargo_project("gate-new-lock"), vec![
            response("", vec![write_call("1", "src/lib.rs", "pub fn ok() {}\n")]),
            response("Done.", vec![]),
        ]);
        assert_eq!(agent.run_turn("add ok").await.unwrap(), "Done.");
        assert_eq!(verify_messages(&agent), 0);
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        assert!(receipt.unverified.is_empty(), "{receipt:?}");
        let lock = receipt.changes.iter().find(|c| c.path == pb("Cargo.lock")).unwrap();
        assert_eq!(lock.checked_by, Some(CheckKind::Compile), "{receipt:?}");
        assert!(receipt.checks.iter().all(|c| c.passed), "{receipt:?}");
        assert!(agent.pending_verification().is_empty());
    }

    #[tokio::test]
    async fn lock_file_rewritten_for_a_new_dependency_does_not_fail_the_check() {
        let dir = fresh_cargo_project("gate-stale-lock");
        let stale = "version = 4\n\n[[package]]\nname = \"gate_stale_lock\"\nversion = \"0.1.0\"\n";
        std::fs::write(dir.join("Cargo.lock"), stale).unwrap();
        std::fs::create_dir_all(dir.join("dep/src")).unwrap();
        std::fs::write(
            dir.join("dep/Cargo.toml"),
            "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("dep/src/lib.rs"), "").unwrap();
        let manifest = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap()
            + "\n[dependencies]\ndep = { path = \"dep\" }\n";
        let mut agent = scripted_agent(dir, vec![
            response("", vec![
                write_call("1", "Cargo.toml", &manifest),
                write_call("2", "src/lib.rs", "pub fn ok() {}\n"),
            ]),
            response("Done.", vec![]),
        ]);
        assert_eq!(agent.run_turn("add dep").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        assert!(receipt.changes.iter().any(|c| c.path == pb("Cargo.lock")), "{receipt:?}");
    }

    #[tokio::test]
    async fn lock_file_rewritten_by_cargo_test_does_not_fail_the_tests() {
        let mut agent = scripted_agent(fresh_cargo_project("gate-test-lock"), vec![
            response("", vec![write_call("1", "src/lib.rs", "#[test]\nfn t() {\n    \
                let lock = std::fs::read_to_string(\"Cargo.lock\").unwrap();\n    \
                std::fs::write(\"Cargo.lock\", lock + \"# touched\\n\").unwrap();\n}\n")]),
            response("Done.", vec![]),
        ]);
        assert_eq!(agent.run_turn("add a test").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        let lock = receipt.changes.iter().find(|c| c.path == pb("Cargo.lock")).unwrap();
        assert_eq!(lock.checked_by, Some(CheckKind::Test), "{receipt:?}");
        assert!(agent.pending_verification().is_empty());
    }

    #[tokio::test]
    async fn compile_error_is_reported_even_when_cargo_wrote_the_lock_file() {
        let mut agent = scripted_agent(fresh_cargo_project("gate-broken-lock"), vec![
            response("", vec![write_call("1", "src/lib.rs", "pub fn ok() -> i32 { \"no\" }\n")]),
            response("Done.", vec![]),
            response("", vec![write_call("2", "src/lib.rs", "pub fn ok() -> i32 { 1 }\n")]),
            response("Fixed.", vec![]),
        ]);
        assert_eq!(agent.run_turn("add ok").await.unwrap(), "Fixed.");
        let fed_back = agent.conversation.get_messages().iter()
            .find(|m| m.content.contains("[verify]")).unwrap().content.clone();
        assert!(fed_back.contains("mismatched types"), "{fed_back}");
        assert!(!fed_back.contains("changed source files"), "{fed_back}");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        assert!(receipt.changes.iter().all(|c| c.checked_by.is_some()), "{receipt:?}");
    }

    #[tokio::test]
    async fn cargo_changing_other_sources_still_fails_the_check() {
        for locked in [false, true] {
            let dir = fresh_cargo_project(if locked { "gate-gen-only" } else { "gate-gen-and-lock" });
            if locked {
                std::fs::write(dir.join("Cargo.lock"),
                    "version = 4\n\n[[package]]\nname = \"gate_gen_only\"\nversion = \"0.1.0\"\n").unwrap();
            }
            std::fs::write(dir.join("src/lib.rs"), "").unwrap();
            std::fs::write(dir.join("build.rs"),
                "fn main() { std::fs::write(\"src/generated.rs\", \"\").unwrap(); }\n").unwrap();
            let mut agent = scripted_agent(dir.clone(), vec![]);
            let mut pending = vec![dir.join("src/lib.rs")];
            let outcome = agent.run_verify_gate(&mut pending, &mut 1, &mut None).await;
            let GateOutcome::Retry(message) = outcome else { panic!("locked={locked}: accepted") };
            assert!(message.contains("changed source files"), "{message}");
            assert!(pending.contains(&dir.join("src/generated.rs")), "{pending:?}");
        }
    }

    #[tokio::test]
    async fn configured_cargo_command_may_not_write_the_lock_file() {
        let dir = fresh_cargo_project("gate-custom-lock");
        std::fs::write(dir.join("src/lib.rs"), "").unwrap();
        let mut agent = scripted_agent(dir.clone(), vec![]);
        agent.set_verify_cmd(Some("cargo check".into()));
        let mut pending = vec![dir.join("src/lib.rs")];
        let outcome = agent.run_verify_gate(&mut pending, &mut 1, &mut None).await;
        let GateOutcome::Retry(message) = outcome else { panic!("accepted") };
        assert!(message.contains("changed source files"), "{message}");
    }

    #[tokio::test]
    async fn failure_the_model_cannot_fix_is_reported_once_not_looped() {
        if !python3_available() {
            eprintln!("skipping failure_the_model_cannot_fix_is_reported_once_not_looped: no python3");
            return;
        }
        let dir = python_project_with_a_test("gate-known-failure");
        std::fs::write(dir.join("calc.py"), WRONG_ADD).unwrap(); // broken before the turn
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "greet.py", "print('hi')\n")]),
            response("Added greet.py.", vec![]),
            response("test_add already failed before my change.", vec![]),
            response("It prints hi.", vec![]),
            response("", vec![write_call("2", "greet.py", "print('hello')\n")]),
            response("Changed.", vec![]),
            response("test_add still fails; unrelated.", vec![]),
        ]);
        let reply = agent.run_turn("add a greeting").await.unwrap();
        assert!(reply.starts_with("test_add already failed"), "{reply}");
        assert!(reply.contains("the project's tests still fail (FAILED") || reply.contains("still fail (1 failed"), "{reply}");
        assert_eq!(verify_messages(&agent), 1);
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert_eq!(test_runs(&receipt), [false], "nothing changed, so nothing to run again");

        // A turn that only answers a question is not sent off to fix it either.
        let reply = agent.run_turn("what does it do?").await.unwrap();
        assert!(reply.starts_with("It prints hi."), "{reply}");
        assert_eq!(verify_messages(&agent), 1);
        assert_eq!(agent.take_receipt().unwrap().status, ReceiptStatus::Unverified);

        // Another edit could be what is breaking them, so that is worth asking.
        agent.run_turn("say hello").await.unwrap();
        assert_eq!(verify_messages(&agent), 2);
    }

    #[tokio::test]
    async fn package_modules_are_judged_by_the_tests() {
        if !python3_available() {
            eprintln!("skipping package_modules_are_judged_by_the_tests: no python3");
            return;
        }
        let dir = python_project_with_a_test("gate-package");
        std::fs::write(dir.join("calc.py"), "from mathlib.ops import add\n").unwrap();
        let ops = |body: &str| format!("from . import names\n\ndef add(a, b):\n    {body}\n");
        let mut agent = scripted_agent(dir, vec![
            response("", vec![
                write_call("1", "mathlib/__init__.py", ""),
                write_call("2", "mathlib/names.py", "ADD = '+'\n"),
                write_call("3", "mathlib/ops.py", &ops("return a + b")),
            ]),
            response("Done.", vec![]),
        ]);
        // `python3 mathlib/ops.py` always fails on the relative import.
        assert_eq!(agent.run_turn("implement add").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified);
        assert!(receipt.changes.iter().all(|c| c.checked_by == Some(CheckKind::Test)), "{receipt:?}");
        assert!(receipt.checks.iter().all(|c| c.passed), "{receipt:?}");
    }

    /// Put a real virtual environment at `dir/.venv` holding `module`, which
    /// the system interpreter cannot import. False if it cannot be created.
    fn venv_with_module(dir: &std::path::Path, module: &str) -> bool {
        let venv = std::process::Command::new("python3")
            .args(["-m", "venv", "--without-pip", ".venv"])
            .current_dir(dir)
            .output();
        if !venv.is_ok_and(|o| o.status.success()) {
            return false;
        }
        let site = std::process::Command::new(dir.join(".venv/bin/python"))
            .args(["-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
            .output()
            .unwrap();
        let site = std::path::PathBuf::from(String::from_utf8(site.stdout).unwrap().trim());
        std::fs::write(site.join(format!("{module}.py")), "").unwrap();
        true
    }

    #[tokio::test]
    async fn python_files_run_with_the_projects_venv() {
        if !python3_available() {
            eprintln!("skipping python_files_run_with_the_projects_venv: no python3");
            return;
        }
        let dir = fresh_temp_dir("gate-venv");
        if !venv_with_module(&dir, "only_in_the_venv") {
            eprintln!("skipping python_files_run_with_the_projects_venv: cannot create a venv");
            return;
        }
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "app.py", "import only_in_the_venv\n")]),
            response("Done.", vec![]),
        ]);
        assert_eq!(agent.run_turn("write app").await.unwrap(), "Done.");
        assert_eq!(verify_messages(&agent), 0);
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Verified, "{receipt:?}");
        assert_eq!(receipt.checks[0].command, ".venv/bin/python 'app.py'");
    }

    #[tokio::test]
    async fn import_missing_from_the_venv_too_still_fails() {
        if !python3_available() {
            eprintln!("skipping import_missing_from_the_venv_too_still_fails: no python3");
            return;
        }
        let dir = fresh_temp_dir("gate-venv-missing");
        if !venv_with_module(&dir, "only_in_the_venv") {
            eprintln!("skipping import_missing_from_the_venv_too_still_fails: cannot create a venv");
            return;
        }
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "app.py", "import installed_nowhere\n")]),
            response("Done.", vec![]),
            response("", vec![write_call("2", "app.py", "import only_in_the_venv\n")]),
            response("Fixed.", vec![]),
        ]);
        assert_eq!(agent.run_turn("write app").await.unwrap(), "Fixed.");
        assert_eq!(verify_messages(&agent), 1);
        assert!(
            agent.conversation.get_messages().iter()
                .any(|m| m.content.starts_with("[verify]") && m.content.contains("installed_nowhere")),
            "the import error should have been fed back"
        );
    }

    #[cfg(unix)]
    #[test]
    fn choose_verifier_picks_the_python_interpreter() {
        let dir = fresh_temp_dir("interpreter");
        let script = dir.join("app.py");
        std::fs::write(&script, "").unwrap();
        let agent = agent_rooted_at(dir.clone(), false);
        let command = || agent.choose_verifier(std::slice::from_ref(&script)).unwrap().0;
        let run_with = |python: &str| format!("{python} '{}'", script.display());
        assert_eq!(command(), run_with("python3"));

        // Left behind when the system Python it pointed at is upgraded away.
        std::fs::create_dir_all(dir.join(".venv/bin")).unwrap();
        std::os::unix::fs::symlink(dir.join("gone"), dir.join(".venv/bin/python")).unwrap();
        assert_eq!(command(), run_with("python3"));

        std::fs::create_dir_all(dir.join("venv/bin")).unwrap();
        std::fs::write(dir.join("venv/bin/python"), "").unwrap();
        assert_eq!(command(), run_with("venv/bin/python"));
    }

    #[tokio::test]
    async fn tests_catch_a_deleted_module_no_checker_covers() {
        if !python3_available() {
            eprintln!("skipping tests_catch_a_deleted_module_no_checker_covers: no python3");
            return;
        }
        let dir = python_project_with_a_test("gate-deleted");
        std::fs::write(dir.join("calc.py"), RIGHT_ADD).unwrap();
        let delete = ToolCall {
            id: "1".into(),
            name: "delete_file".into(),
            arguments: json!({ "path": "calc.py" }),
            parse_error: None,
        };
        let mut agent = scripted_agent(dir, vec![
            response("", vec![delete]),
            response("Removed unused calc.py.", vec![]),
            response("", vec![write_call("2", "calc.py", RIGHT_ADD)]),
            response("Restored calc.py; a test needs it.", vec![]),
        ]);
        assert_eq!(agent.run_turn("clean up").await.unwrap(), "Restored calc.py; a test needs it.");
        assert_eq!(verify_messages(&agent), 1);
    }

    #[tokio::test]
    async fn configured_check_replaces_the_tests() {
        let dir = python_project_with_a_test("gate-custom");
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "calc.py", WRONG_ADD)]),
            response("Done.", vec![]),
        ]);
        agent.set_verify_cmd(Some("true".to_string()));
        assert_eq!(agent.run_turn("implement add").await.unwrap(), "Done.");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.checks.len(), 1);
        assert_eq!(receipt.changes[0].checked_by, Some(CheckKind::Custom));
        assert!(receipt.render_text(false).contains("· your check passed\n"));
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
        let delete = ToolCall { id: "2".into(), name: "delete_file".into(), arguments: json!({"path":"existing.py"}), parse_error: None };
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
            response("", vec![ToolCall { id: "1".into(), name: "bash".into(), arguments: json!({"command":"printf 'if true\\n' > broken.sh; exit 1"}), parse_error: None }]),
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
            ToolCall { id:"done".into(), name:"read_file".into(), arguments:json!({"path":"run.sh"}), parse_error: None },
            ToolCall { id:"unknown".into(), name:"bash".into(), arguments:json!({"command":"touch MUST_NOT_REPLAY"}), parse_error: None },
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

    use crate::receipt::{ChangeKind, CheckKind, CheckOrigin, ReceiptStatus};

    #[tokio::test]
    async fn receipt_for_read_only_turn_reports_no_changes() {
        let dir = fresh_temp_dir("rcpt-qa");
        std::fs::write(dir.join("notes.txt"), "hello\n").unwrap();
        let read = ToolCall {
            id: "1".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "notes.txt" }),
            parse_error: None,
        };
        let mut answer = response("It says hello.", vec![]);
        answer.usage = Some(crate::llm::Usage {
            prompt_tokens: 120,
            completion_tokens: 7,
            total_tokens: 127,
            ..Default::default()
        });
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
        let read = ToolCall {
            id: "0".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "notes.md" }),
            parse_error: None,
        };
        let edit = ToolCall {
            id: "1".into(),
            name: "edit_file".into(),
            arguments: json!({ "path": "notes.md", "old_string": "two\n", "new_string": "2\n2b\n" }),
            parse_error: None,
        };
        let shell = ToolCall {
            id: "2".into(),
            name: "bash".into(),
            arguments: json!({ "command": "printf 'echo hi\\n' > run.sh" }),
            parse_error: None,
        };
        let mut agent = scripted_agent(
            dir,
            vec![
                response("", vec![read]),
                response("", vec![edit, shell]),
                response("Edited.", vec![]),
            ],
        );

        agent.run_turn("edit notes.md").await.unwrap();
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.tool_calls, 3);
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
    async fn edit_read_guard_blocks_unread_and_stale_and_allows_valid_flows() {
        use crate::tools::file_tools::line_hash;

        let dir = fresh_temp_dir("edit-read-guard");
        let note = dir.join("note.txt");
        std::fs::write(&note, "alpha\nbeta\n").unwrap();

        let mut agent = scripted_agent(dir.clone(), vec![]);

        // 1. Unread edit_file without start_anchor is blocked.
        let unread_call = ToolCall {
            id: "u1".into(),
            name: "edit_file".into(),
            arguments: json!({ "path": "note.txt", "old_string": "beta", "new_string": "BETA" }),
            parse_error: None,
        };
        let err = agent.run_tool_call(&unread_call).await.unwrap_err().to_string();
        assert!(err.contains("Read 'note.txt' with read_file before editing"), "got: {err}");
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "alpha\nbeta\n");

        // 2. read_file -> edit_file -> edit_file succeeds.
        agent
            .run_tool_call(&ToolCall {
                id: "r1".into(),
                name: "read_file".into(),
                arguments: json!({ "path": "note.txt" }),
                parse_error: None,
            })
            .await
            .unwrap();
        agent
            .run_tool_call(&ToolCall {
                id: "e1".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "note.txt", "old_string": "beta", "new_string": "BETA" }),
                parse_error: None,
            })
            .await
            .unwrap();
        agent
            .run_tool_call(&ToolCall {
                id: "e2".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "note.txt", "old_string": "alpha", "new_string": "ALPHA" }),
                parse_error: None,
            })
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "ALPHA\nBETA\n");

        // 3. External modification invalidates the recorded hash and blocks edit_file (even anchored).
        std::fs::write(&note, "external\nchange\n").unwrap();
        let stale_err = agent
            .run_tool_call(&ToolCall {
                id: "s1".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "note.txt", "old_string": "external", "new_string": "x" }),
                parse_error: None,
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(stale_err.contains("changed on disk since you last read it"), "got: {stale_err}");

        let stale_anchor_err = agent
            .run_tool_call(&ToolCall {
                id: "s2".into(),
                name: "edit_file".into(),
                arguments: json!({
                    "path": "note.txt",
                    "start_anchor": format!("1:{}", line_hash("external")),
                    "new_string": "x"
                }),
                parse_error: None,
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(stale_anchor_err.contains("changed on disk since you last read it"), "got: {stale_anchor_err}");

        // 4. write_file -> edit_file succeeds without an intermediate read_file.
        agent
            .run_tool_call(&ToolCall {
                id: "w1".into(),
                name: "write_file".into(),
                arguments: json!({ "path": "created.txt", "content": "hello\n", "overwrite": true }),
                parse_error: None,
            })
            .await
            .unwrap();
        agent
            .run_tool_call(&ToolCall {
                id: "e3".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "created.txt", "old_string": "hello", "new_string": "hi" }),
                parse_error: None,
            })
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("created.txt")).unwrap(), "hi\n");

        // 5. Anchored edit_file succeeds on an unread file without prior read_file.
        let fresh = dir.join("fresh.txt");
        std::fs::write(&fresh, "first\nsecond\n").unwrap();
        agent
            .run_tool_call(&ToolCall {
                id: "a1".into(),
                name: "edit_file".into(),
                arguments: json!({
                    "path": "fresh.txt",
                    "start_anchor": format!("2:{}", line_hash("second")),
                    "new_string": "SECOND"
                }),
                parse_error: None,
            })
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&fresh).unwrap(), "first\nSECOND\n");

        // 6. Direct CLI edit_file bypasses the read-before-edit guard.
        let direct = dir.join("direct.txt");
        std::fs::write(&direct, "old\n").unwrap();
        agent
            .execute_command("edit_file(path='direct.txt', old_string='old', new_string='new')")
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&direct).unwrap(), "new\n");

        // 7. new_session clears read_file_hashes.
        agent.new_session().unwrap();
        let after_reset = agent
            .run_tool_call(&ToolCall {
                id: "u2".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "created.txt", "old_string": "hi", "new_string": "bye" }),
                parse_error: None,
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(after_reset.contains("Read 'created.txt' with read_file before editing"), "got: {after_reset}");

        let _ = std::fs::remove_dir_all(&dir);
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
            parse_error: None,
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
                parse_error: None,
            },
            ToolCall {
                id: "c2".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "../outside.txt", "old_string": "OUTSIDE", "new_string": "X" }),
                parse_error: None,
            },
            ToolCall {
                id: "c3".into(),
                name: "write_file".into(),
                arguments: json!({ "path": ".env", "content": "", "overwrite": true }),
                parse_error: None,
            },
            ToolCall {
                id: "c4".into(),
                name: "edit_file".into(),
                arguments: json!({ "path": "key.mistral", "old_string": "MISTRAL", "new_string": "X" }),
                parse_error: None,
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
                        parse_error: None,
                    },
                    ToolCall {
                        id: "2".into(),
                        name: "delete_file".into(),
                        arguments: json!({ "path": "old.py" }),
                        parse_error: None,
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
                        parse_error: None,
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

    #[tokio::test]
    async fn exit_zero_bash_and_verify_gate_ignore_failure_prefix_stdout() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("run.sh"), "echo ok\n").unwrap();
        let mut agent = scripted_agent(root.clone(), vec![]);

        for expected in [
            "Command exited with code 1\n",
            "Command timed out after 5s\n",
            "SMOKE FAILED: test\n",
        ] {
            let cmd = format!("printf '{}'", expected.replace('\n', "\\n"));
            let args = HashMap::from([("command".to_string(), json!(cmd))]);
            let out = agent.invoke_tool("bash", args).await.unwrap();
            assert_eq!(out, expected);

            agent.set_verify_cmd(Some(cmd));
            agent.start_receipt();
            let mut pending = vec![root.join("run.sh")];
            let mut budget = 1;
            let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
            assert!(
                matches!(outcome, GateOutcome::Accept(None)),
                "exit-0 check outputting {expected:?} should pass cleanly"
            );
            assert!(pending.is_empty());
            let receipt = agent.current_receipt.as_ref().unwrap();
            assert_eq!(receipt.checks.len(), 1);
            assert!(receipt.checks[0].passed);
        }
    }

    #[tokio::test]
    async fn verify_gate_declined_project_verify_file_subprocess() {
        if std::env::var("CRICKET_VERIFY_APPROVAL_TEST").as_deref() != Ok("yes") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(root.join(".cricket")).unwrap();
        std::fs::write(root.join(".cricket/verify"), "touch MUST_NOT_RUN\n").unwrap();

        let mut agent = scripted_agent(root.clone(), vec![response("Done.", vec![])]);
        agent.set_auto_approve(false);
        std::fs::write(root.join("app.py"), "print('hi')\n").unwrap();

        let source = agent
            .choose_verifier_with_source(&[root.join("app.py")])
            .unwrap()
            .source;
        assert_eq!(source, super::VerifierSource::ProjectVerifyFile);

        let mut pending = vec![root.join("app.py")];
        let mut budget = 2;
        let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
        assert_eq!(budget, 2, "declining verification must not spend retry budget");
        match outcome {
            GateOutcome::Accept(Some(note)) => {
                assert!(
                    note.contains("verification command was declined by the user"),
                    "unexpected note: {note}"
                );
            }
            _ => panic!("expected GateOutcome::Accept(Some(_)) when declined"),
        }
        assert!(!root.join("MUST_NOT_RUN").exists());

        let reply = agent.run_turn("finish").await.unwrap();
        assert!(!root.join("MUST_NOT_RUN").exists());
        assert!(agent.last_turn_unverified());
        assert!(reply.starts_with("Done."), "got: {reply}");
        assert!(
            reply.contains("verification command was declined by the user"),
            "got: {reply}"
        );
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert!(
            receipt
                .unverified
                .iter()
                .any(|u| u.reason == "verification command was declined by the user"),
            "{:?}",
            receipt.unverified
        );
    }

    #[test]
    fn verify_gate_declines_dotcricket_verify_without_executing() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "agent::tests::verify_gate_declined_project_verify_file_subprocess",
                "--nocapture",
            ])
            .env("CRICKET_VERIFY_APPROVAL_TEST", "yes")
            .env_remove("CRICKET_VERIFY")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}\n{stderr}");
        assert!(stdout.contains(".cricket/verify"), "prompt should name .cricket/verify: {stdout}");
        assert!(stdout.contains("touch MUST_NOT_RUN"), "prompt should preview command: {stdout}");
    }

    #[tokio::test]
    async fn scan_incomplete_with_empty_pending_reports_interrupted_scan_message() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let mut agent = scripted_agent(root, vec![]);
        agent.session.verification.as_mut().unwrap().scan_incomplete = true;
        let outcome = agent.run_verify_gate(&mut vec![], &mut 1, &mut None).await;
        match outcome {
            GateOutcome::Accept(Some(note)) => {
                assert_eq!(
                    note,
                    super::unverified_note(
                        "a previous scan or operation was interrupted and no verifier is configured to re-verify the workspace"
                    )
                );
            }
            _ => panic!("expected GateOutcome::Accept(Some(_))"),
        }
    }

    #[test]
    fn choose_verifier_matches_nested_confined_manifests() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/foo\"]\n").unwrap();
        std::fs::write(root.join("Makefile"), "all:\n\t@true\n").unwrap();
        std::fs::write(root.join("project.godot"), "[application]\n").unwrap();

        let agent = agent_rooted_at(root.clone(), false);
        assert_eq!(
            agent.choose_verifier(&[root.join("crates/foo/Cargo.toml")]).map(|(c, _, _)| c),
            Some("cargo check".to_string())
        );
        assert_eq!(
            agent.choose_verifier(&[root.join("crates/foo/Cargo.lock")]).map(|(c, _, _)| c),
            Some("cargo check".to_string())
        );
        assert_eq!(
            agent.choose_verifier(&[root.join("sub/Makefile")]).map(|(c, _, _)| c),
            Some("make".to_string())
        );
        assert_eq!(
            agent.choose_verifier(&[root.join("game/project.godot")]).map(|(c, _, _)| c),
            Some("godot --headless --check-only".to_string())
        );
        assert!(agent.choose_verifier(&[pb("/outside/Cargo.toml")]).is_none());
    }

    #[tokio::test]
    async fn failed_external_edit_file_rolls_back_untracked_changes() {
        let repo = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let external_file = outside.path().join("ext.rs");
        let original = "fn main() {}\n";
        std::fs::write(&external_file, original).unwrap();

        let mut agent = scripted_agent(std::fs::canonicalize(repo.path()).unwrap(), vec![]);
        let err = agent
            .invoke_tool(
                "edit_file",
                HashMap::from([
                    ("path".to_string(), json!(external_file.to_str().unwrap())),
                    ("old_string".to_string(), json!("NO_SUCH_TEXT")),
                    ("new_string".to_string(), json!("fn changed() {}\n")),
                ]),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not found") || !err.to_string().is_empty());
        assert_eq!(std::fs::read_to_string(&external_file).unwrap(), original);
        let state = agent.session.verification.as_ref().unwrap();
        assert!(!state.untracked_changes, "failed external edit must not poison untracked_changes");
        assert!(!state.scan_incomplete, "failed external edit must restore scan_incomplete");
        assert!(!agent.recovery_ready, "failed external edit must restore recovery_ready");

        // A subsequent successful external edit must still mark untracked_changes.
        agent
            .invoke_tool(
                "edit_file",
                HashMap::from([
                    ("path".to_string(), json!(external_file.to_str().unwrap())),
                    ("old_string".to_string(), json!("fn main() {}")),
                    ("new_string".to_string(), json!("fn changed() {}")),
                ]),
            )
            .await
            .unwrap();
        let state = agent.session.verification.as_ref().unwrap();
        assert!(state.untracked_changes);
        assert!(state.scan_incomplete);
    }

    #[tokio::test]
    async fn run_tool_call_reports_malformed_argument_parse_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut agent = scripted_agent(std::fs::canonicalize(dir.path()).unwrap(), vec![]);
        let call = ToolCall {
            id: "bad1".into(),
            name: "read_file".into(),
            arguments: json!({}),
            parse_error: Some("expected JSON object, got array".into()),
        };

        let err = agent.run_tool_call(&call).await.unwrap_err().to_string();
        assert_eq!(
            err,
            "Invalid JSON arguments for tool 'read_file': expected JSON object, got array. Pass a valid JSON object."
        );
    }

    #[test]
    fn advertised_tools_respects_plan_shell_and_confine_modes() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let has_docs = super::docs_available();

        let with_docs = |mut tools: Vec<&'static str>, include_docs: bool| -> Vec<String> {
            if include_docs {
                tools.insert(tools.iter().position(|t| *t == "grep").unwrap(), "search_docs");
            }
            tools.into_iter().map(str::to_string).collect()
        };

        // Normal mode
        let agent = scripted_agent(root.clone(), vec![]);
        assert_eq!(
            agent.advertised_tools(),
            with_docs(
                vec![
                    "read_file",
                    "edit_file",
                    "write_file",
                    "list_files",
                    "delete_file",
                    "grep",
                    "repo_map",
                    "find_symbol",
                    "explore",
                    "update_plan",
                    "bash",
                    "smoke_run",
                    "git",
                ],
                has_docs
            )
        );

        // --plan mode: no destructive tools, adds read-only git helpers
        let mut agent = scripted_agent(root.clone(), vec![]);
        agent.set_plan_mode(true);
        assert_eq!(
            agent.advertised_tools(),
            with_docs(
                vec![
                    "read_file",
                    "list_files",
                    "grep",
                    "repo_map",
                    "find_symbol",
                    "explore",
                    "update_plan",
                    "git_status",
                    "git_diff",
                    "git_log",
                ],
                has_docs
            )
        );

        // --no-shell mode: no bash, smoke_run, or git tools
        let mut agent = scripted_agent(root.clone(), vec![]);
        agent.set_allow_shell(false);
        assert_eq!(
            agent.advertised_tools(),
            with_docs(
                vec![
                    "read_file",
                    "edit_file",
                    "write_file",
                    "list_files",
                    "delete_file",
                    "grep",
                    "repo_map",
                    "find_symbol",
                    "explore",
                    "update_plan",
                ],
                has_docs
            )
        );

        // --plan --no-shell mode: only read-only non-shell tools
        let mut agent = scripted_agent(root.clone(), vec![]);
        agent.set_plan_mode(true);
        agent.set_allow_shell(false);
        assert_eq!(
            agent.advertised_tools(),
            with_docs(
                vec![
                    "read_file",
                    "list_files",
                    "grep",
                    "repo_map",
                    "find_symbol",
                    "explore",
                    "update_plan",
                ],
                has_docs
            )
        );

        // --confine mode: never advertises search_docs
        let mut agent = scripted_agent(root, vec![]);
        agent.set_confine(true);
        let tools = agent.advertised_tools();
        assert!(!tools.iter().any(|t| t == "search_docs"));
        assert_eq!(
            tools,
            vec![
                "read_file",
                "edit_file",
                "write_file",
                "list_files",
                "delete_file",
                "grep",
                "repo_map",
                "find_symbol",
                "explore",
                "update_plan",
                "bash",
                "smoke_run",
                "git",
            ]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn unknown_tool_error_lists_mode_advertised_tools() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let call = ToolCall {
            id: "unknown1".into(),
            name: "no_such_tool".into(),
            arguments: json!({}),
            parse_error: None,
        };

        for (plan, allow_shell, confine) in [
            (false, false, false),
            (true, true, false),
            (true, false, false),
            (false, true, true),
        ] {
            let mut agent = scripted_agent(root.clone(), vec![]);
            agent.set_plan_mode(plan);
            agent.set_allow_shell(allow_shell);
            agent.set_confine(confine);
            let expected = format!(
                "Unknown tool 'no_such_tool'. Available tools: {}",
                agent.advertised_tools().join(", ")
            );
            let err = agent.run_tool_call(&call).await.unwrap_err().to_string();
            assert_eq!(err, expected, "plan={plan}, allow_shell={allow_shell}, confine={confine}");
        }
    }

    #[tokio::test]
    async fn system_prompt_stays_identical_when_root_entries_change_mid_session() {
        let dir = fresh_temp_dir("stable-prompt");
        std::fs::write(dir.join("initial.txt"), "hello\n").unwrap();
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response("Turn 1 done.", vec![]),
                response("Turn 2 done.", vec![]),
                response("Turn 3 done.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: dir.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_force_first_tool(false);

        agent.run_turn("first turn").await.unwrap();
        std::fs::write(dir.join("added_later.txt"), "new\n").unwrap();
        std::fs::remove_file(dir.join("initial.txt")).unwrap();
        agent.run_turn("second turn").await.unwrap();

        {
            let seen = mock.seen.lock().unwrap();
            assert_eq!(seen[0][0].role, "system");
            assert_eq!(seen[1][0].role, "system");
            assert_eq!(seen[0][0].content, seen[1][0].content);
            assert!(seen[1][0].content.contains("initial.txt"));
            assert!(!seen[1][0].content.contains("added_later.txt"));
        }

        // Starting a new session refreshes the cached root listing.
        agent.new_session().unwrap();
        agent.run_turn("third turn").await.unwrap();
        {
            let seen = mock.seen.lock().unwrap();
            assert!(!seen[2][0].content.contains("initial.txt"));
            assert!(seen[2][0].content.contains("added_later.txt"));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    struct HangingProvider;

    #[async_trait]
    impl LLMProvider for HangingProvider {
        async fn chat(&self, _request: LLMRequest) -> Result<LLMResponse> {
            std::future::pending::<()>().await;
            unreachable!()
        }
        fn name(&self) -> &str {
            "hanging"
        }
        async fn is_available(&self) -> bool {
            true
        }
    }

    #[tokio::test]
    async fn pre_cancelled_and_mid_flight_llm_calls_abort_promptly() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            codebase_path: dir.path().to_path_buf(),
            ..Config::default()
        };

        // Pre-cancelled turn aborts before calling provider.
        let mut pre_agent = Agent::new(config.clone(), Arc::new(HangingProvider)).unwrap();
        pre_agent.set_auto_save(false);
        pre_agent.cancel_token().cancel();
        let start = tokio::time::Instant::now();
        let err = pre_agent.run_turn("hello").await.unwrap_err();
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        assert!(err.to_string().contains("Cancelled"), "got: {err}");

        // Mid-flight cancellation aborts a pending LLM call promptly.
        let mut mid_agent = Agent::new(config, Arc::new(HangingProvider)).unwrap();
        mid_agent.set_auto_save(false);
        let token = mid_agent.cancel_token();
        let trigger = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            token.cancel();
        });
        let start = tokio::time::Instant::now();
        let err = mid_agent.run_turn("hello").await.unwrap_err();
        trigger.await.unwrap();
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        assert!(err.to_string().contains("Cancelled"), "got: {err}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mid_batch_cancellation_supplies_synthetic_tool_results() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let marker = root.join("late_marker");
        let scripted = VecDeque::from(vec![response(
            "",
            vec![
                ToolCall {
                    id: "call_1".to_string(),
                    name: "bash".to_string(),
                    arguments: json!({ "command": "(sleep 1.5; touch late_marker) & wait", "timeout": 30 }),
                    parse_error: None,
                },
                ToolCall {
                    id: "call_2".to_string(),
                    name: "list_files".to_string(),
                    arguments: json!({ "path": "." }),
                    parse_error: None,
                },
                ToolCall {
                    id: "call_3".to_string(),
                    name: "list_files".to_string(),
                    arguments: json!({ "path": "." }),
                    parse_error: None,
                },
            ],
        )]);
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);

        let token = agent.cancel_token();
        let trigger = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            token.cancel();
        });

        let err = agent.run_turn("run batch").await.unwrap_err();
        trigger.await.unwrap();
        assert!(err.to_string().contains("Cancelled"), "got: {err}");

        let messages = agent.conversation.get_messages();
        let assistant_idx = messages
            .iter()
            .position(|m| m.role == "assistant" && m.tool_calls.len() == 3)
            .expect("assistant tool_calls message should be recorded");
        let tool_results: Vec<_> = messages[assistant_idx + 1..]
            .iter()
            .filter(|m| m.role == "tool")
            .collect();
        assert_eq!(tool_results.len(), 3, "every call in batch must have a tool result");
        for (idx, expected_id) in ["call_1", "call_2", "call_3"].iter().enumerate() {
            assert_eq!(tool_results[idx].tool_call_id.as_deref(), Some(*expected_id));
            assert_eq!(tool_results[idx].content, "Cancelled by user before execution.");
        }

        // Verify the interrupted mutating tool cleared its checkpoint and marked scan incomplete.
        let state = agent.session.verification.as_ref().unwrap();
        assert!(state.checkpoint.is_none());
        assert!(state.scan_incomplete);

        // Process group kill prevented the grandchild from creating late_marker.
        tokio::time::sleep(std::time::Duration::from_millis(1700)).await;
        assert!(!marker.exists(), "cancelled bash grandchild should have been killed");
    }

    #[tokio::test]
    async fn deny_rule_overrides_allow_session_and_auto_approve() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let mut policy = crate::permissions::PermissionPolicy::default();
        policy.add_allow_rule("bash(*)").unwrap();
        policy.add_deny_rule("bash(echo blocked*)").unwrap();
        policy.allow_all_for_session();

        let mut agent = scripted_agent(root.clone(), vec![]);
        agent.set_permissions(policy);
        agent.set_auto_approve(true);

        let err = format!(
            "{:#}",
            agent
                .execute_command("bash(command='echo blocked now')")
                .await
                .unwrap_err()
        );
        assert!(
            err.contains("Blocked by permission rule 'bash(echo blocked*)'"),
            "unexpected error: {err}"
        );

        // Non-denied command still runs under allow + auto_approve.
        let out = agent
            .execute_command("bash(command='echo allowed')")
            .await
            .unwrap();
        assert!(out.contains("allowed"), "unexpected output: {out}");
    }

    #[tokio::test]
    async fn deny_rule_blocks_model_tool_call_and_verify_gate() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(root.join(".cricket")).unwrap();
        std::fs::write(root.join(".cricket/verify"), "touch MUST_NOT_RUN\n").unwrap();
        std::fs::write(root.join("app.py"), "print('hi')\n").unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response(
                    "",
                    vec![ToolCall {
                        id: "deny1".into(),
                        name: "bash".into(),
                        arguments: json!({ "command": "touch SHOULD_NOT_EXIST" }),
                        parse_error: None,
                    }],
                ),
                response("Finished.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        let mut policy = crate::permissions::PermissionPolicy::default();
        policy.add_deny_rule("bash(touch *)").unwrap();
        policy.allow_all_for_session();
        agent.set_permissions(policy);
        agent.set_auto_approve(true);
        agent.set_auto_save(false);

        let reply = agent.run_turn("try denied bash").await.unwrap();
        assert_eq!(reply, "Finished.");
        assert!(!root.join("SHOULD_NOT_EXIST").exists());

        let seen = mock.seen.lock().unwrap();
        let tool_msg = seen[1]
            .iter()
            .find(|m| m.tool_call_id.as_deref() == Some("deny1"))
            .unwrap();
        assert!(
            tool_msg
                .content
                .contains("Blocked by permission rule 'bash(touch *)'"),
            "got: {}",
            tool_msg.content
        );

        let mut pending = vec![root.join("app.py")];
        let mut budget = 2;
        let outcome = agent.run_verify_gate(&mut pending, &mut budget, &mut None).await;
        assert_eq!(budget, 2, "denied verifier must not spend retry budget");
        assert!(!root.join("MUST_NOT_RUN").exists());
        match outcome {
            GateOutcome::Accept(Some(note)) => {
                assert!(
                    note.contains("verification command blocked by permission rule 'bash(touch *)'"),
                    "unexpected note: {note}"
                );
            }
            _ => panic!("expected GateOutcome::Accept(Some(_)) when verifier is denied"),
        }
    }

    #[tokio::test]
    async fn session_approvals_allow_edits_or_all_without_auto_approve() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("note.txt"), "old\n").unwrap();

        let mut agent = scripted_agent(root.clone(), vec![]);
        agent.set_auto_approve(false);
        let mut policy = crate::permissions::PermissionPolicy::default();
        policy.allow_edits_for_session();
        agent.set_permissions(policy);

        // write_file and edit_file proceed without prompting.
        agent
            .execute_command("write_file(path='created.txt', content='hello', overwrite=true)")
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("created.txt")).unwrap(), "hello");

        agent
            .execute_command("edit_file(path='note.txt', old_string='old', new_string='new')")
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("note.txt")).unwrap(), "new\n");

        // bash is still not auto-allowed by allow_edits_for_session.
        assert_eq!(
            agent.permissions.evaluate(
                "bash",
                &HashMap::from([("command".to_string(), json!("echo hi"))]),
                &root
            ),
            crate::permissions::Decision::Ask
        );

        // allow_all_for_session lets bash run without auto_approve, while deny still wins.
        let mut all_policy = crate::permissions::PermissionPolicy::default();
        all_policy.allow_all_for_session();
        all_policy.add_deny_rule("bash(echo no*)").unwrap();
        agent.set_permissions(all_policy);

        let out = agent
            .execute_command("bash(command='echo yes')")
            .await
            .unwrap();
        assert!(out.contains("yes"), "unexpected output: {out}");
        let err = format!(
            "{:#}",
            agent
                .execute_command("bash(command='echo nope')")
                .await
                .unwrap_err()
        );
        assert!(err.contains("Blocked by permission rule 'bash(echo no*)'"), "{err}");
    }

    #[tokio::test]
    async fn undo_reverts_turns_lifo_and_refuses_external_modifications() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("edited.txt"), "v0\n").unwrap();
        std::fs::write(root.join("deleted.txt"), "keep-me\n").unwrap();
        std::fs::write(root.join("untouched.txt"), "preexisting\n").unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                // Turn 1: create created.txt and edit edited.txt -> v1
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "t1_a".into(),
                            name: "write_file".into(),
                            arguments: json!({
                                "path": "created.txt",
                                "content": "brand new\n",
                                "overwrite": true
                            }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "t1_b".into(),
                            name: "read_file".into(),
                            arguments: json!({ "path": "edited.txt" }),
                            parse_error: None,
                        },
                    ],
                ),
                response(
                    "",
                    vec![ToolCall {
                        id: "t1_c".into(),
                        name: "edit_file".into(),
                        arguments: json!({
                            "path": "edited.txt",
                            "old_string": "v0",
                            "new_string": "v1"
                        }),
                        parse_error: None,
                    }],
                ),
                response("Turn 1 done.", vec![]),
                // Turn 2: edit edited.txt twice (v1 -> v2 -> v3) and delete deleted.txt
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "t2_a".into(),
                            name: "edit_file".into(),
                            arguments: json!({
                                "path": "edited.txt",
                                "old_string": "v1",
                                "new_string": "v2"
                            }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "t2_b".into(),
                            name: "delete_file".into(),
                            arguments: json!({ "path": "deleted.txt" }),
                            parse_error: None,
                        },
                    ],
                ),
                response(
                    "",
                    vec![ToolCall {
                        id: "t2_c".into(),
                        name: "edit_file".into(),
                        arguments: json!({
                            "path": "edited.txt",
                            "old_string": "v2",
                            "new_string": "v3"
                        }),
                        parse_error: None,
                    }],
                ),
                response("Turn 2 done.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_permissions(crate::permissions::PermissionPolicy::default());
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_verify(false);

        assert_eq!(agent.undo_last_turn().unwrap(), "Nothing to undo.");

        assert_eq!(agent.run_turn("turn 1").await.unwrap(), "Turn 1 done.");
        assert_eq!(std::fs::read_to_string(root.join("created.txt")).unwrap(), "brand new\n");
        assert_eq!(std::fs::read_to_string(root.join("edited.txt")).unwrap(), "v1\n");

        assert_eq!(agent.run_turn("turn 2").await.unwrap(), "Turn 2 done.");
        assert_eq!(std::fs::read_to_string(root.join("edited.txt")).unwrap(), "v3\n");
        assert!(!root.join("deleted.txt").exists());

        // External edit must block undo and leave undo_stack intact.
        std::fs::write(root.join("edited.txt"), "external\n").unwrap();
        let err = format!("{:#}", agent.undo_last_turn().unwrap_err());
        assert!(err.contains("modified externally"), "unexpected error: {err}");
        assert_eq!(std::fs::read_to_string(root.join("edited.txt")).unwrap(), "external\n");
        assert_eq!(agent.undo_stack.len(), 2);

        // Once disk matches the post-turn state again, undo reverts turn 2 (v3 -> v1).
        std::fs::write(root.join("edited.txt"), "v3\n").unwrap();
        let msg2 = agent.undo_last_turn().unwrap();
        assert!(msg2.contains("restored 2"), "got: {msg2}");
        assert_eq!(std::fs::read_to_string(root.join("edited.txt")).unwrap(), "v1\n");
        assert_eq!(std::fs::read_to_string(root.join("deleted.txt")).unwrap(), "keep-me\n");
        assert_eq!(std::fs::read_to_string(root.join("created.txt")).unwrap(), "brand new\n");
        assert_eq!(std::fs::read_to_string(root.join("untouched.txt")).unwrap(), "preexisting\n");

        // Second undo reverts turn 1 (removes created.txt, restores edited.txt -> v0).
        let msg1 = agent.undo_last_turn().unwrap();
        assert!(msg1.contains("restored 1") && msg1.contains("removed 1"), "got: {msg1}");
        assert!(!root.join("created.txt").exists());
        assert_eq!(std::fs::read_to_string(root.join("edited.txt")).unwrap(), "v0\n");
        assert_eq!(std::fs::read_to_string(root.join("untouched.txt")).unwrap(), "preexisting\n");

        assert_eq!(agent.undo_last_turn().unwrap(), "Nothing to undo.");

        // new_session clears any remaining undo history.
        agent
            .execute_command("write_file(path='tmp.txt', content='x', overwrite=true)")
            .await
            .unwrap();
        assert_eq!(agent.undo_stack.len(), 1);
        agent.new_session().unwrap();
        assert_eq!(agent.undo_last_turn().unwrap(), "Nothing to undo.");
    }
    #[test]
    fn choose_verifier_detects_go_and_typescript_manifests() {
        use super::{is_verifiable_path, per_file_verifier, VerifyKind};
        use std::path::Path;

        assert!(is_verifiable_path(Path::new("go.mod")));
        assert!(is_verifiable_path(Path::new("tsconfig.json")));

        // Bare .go without go.mod must remain None.
        let go_bare = fresh_temp_dir("verify-go-bare");
        std::fs::write(go_bare.join("app.go"), "package main\n").unwrap();
        let agent = agent_rooted_at(go_bare.clone(), false);
        assert!(agent.choose_verifier(&[go_bare.join("app.go")]).is_none());

        // .go or go.mod with go.mod present selects `go build ./...`.
        std::fs::write(go_bare.join("go.mod"), "module example.com/app\n").unwrap();
        assert_eq!(
            agent.choose_verifier(&[go_bare.join("app.go")]),
            Some(("go build ./...".to_string(), 180, VerifyKind::Check))
        );
        assert_eq!(
            agent.choose_verifier(&[go_bare.join("go.mod")]),
            Some(("go build ./...".to_string(), 180, VerifyKind::Check))
        );
        let _ = std::fs::remove_dir_all(&go_bare);

        // Bare .ts without tsconfig.json must remain None.
        let ts_dir = fresh_temp_dir("verify-ts");
        std::fs::write(ts_dir.join("index.ts"), "export const x: number = 1;\n").unwrap();
        let agent = agent_rooted_at(ts_dir.clone(), false);
        assert!(agent.choose_verifier(&[ts_dir.join("index.ts")]).is_none());

        // With tsconfig.json and no local tsc binary, falls back to `tsc --noEmit`.
        std::fs::write(ts_dir.join("tsconfig.json"), "{}\n").unwrap();
        assert_eq!(
            agent.choose_verifier(&[ts_dir.join("index.ts")]),
            Some(("tsc --noEmit".to_string(), 120, VerifyKind::Check))
        );
        assert_eq!(
            agent.choose_verifier(&[ts_dir.join("tsconfig.json")]),
            Some(("tsc --noEmit".to_string(), 120, VerifyKind::Check))
        );

        // With local node_modules/.bin/tsc present, prefers local binary.
        let local_bin = ts_dir.join("node_modules/.bin");
        std::fs::create_dir_all(&local_bin).unwrap();
        std::fs::write(local_bin.join("tsc"), "#!/bin/sh\nexit 0\n").unwrap();
        assert_eq!(
            agent.choose_verifier(&[ts_dir.join("index.ts")]),
            Some(("./node_modules/.bin/tsc --noEmit".to_string(), 120, VerifyKind::Check))
        );
        let _ = std::fs::remove_dir_all(&ts_dir);

        // Per-file Ruby and PHP syntax checkers.
        let rb = per_file_verifier(Path::new("/tmp"), Path::new("/tmp/app.rb"));
        assert_eq!(rb, Some(("ruby -c '/tmp/app.rb'".to_string(), 10, VerifyKind::Check)));
        let php = per_file_verifier(Path::new("/tmp"), Path::new("/tmp/my site/index.php"));
        assert_eq!(
            php,
            Some(("php -l '/tmp/my site/index.php'".to_string(), 10, VerifyKind::Check))
        );
    }

    #[tokio::test]
    async fn run_tool_call_strips_null_optional_arguments() {
        struct CaptureArgsTool {
            seen: Arc<Mutex<Option<HashMap<String, serde_json::Value>>>>,
        }
        #[async_trait]
        impl crate::tools::Tool for CaptureArgsTool {
            fn name(&self) -> &str {
                "capture_args"
            }
            fn description(&self) -> &str {
                "test helper"
            }
            fn parameters(&self) -> &str {
                "{}"
            }
            async fn execute(
                &self,
                args: HashMap<String, serde_json::Value>,
            ) -> Result<String> {
                *self.seen.lock().unwrap() = Some(args);
                Ok("ok".to_string())
            }
        }

        let dir = fresh_temp_dir("null-args");
        let mut agent = agent_rooted_at(dir.clone(), false);
        agent.set_permissions(crate::permissions::PermissionPolicy::default());
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        let seen = Arc::new(Mutex::new(None));
        agent.tool_registry.register(Arc::new(CaptureArgsTool {
            seen: seen.clone(),
        }));

        let call = ToolCall {
            id: "null-1".to_string(),
            name: "capture_args".to_string(),
            arguments: json!({
                "path": "note.txt",
                "offset": null,
                "limit": null
            }),
            parse_error: None,
        };
        let out = agent.run_tool_call(&call).await.unwrap();
        assert_eq!(out, "ok");

        let captured = seen.lock().unwrap().clone().expect("tool should have executed");
        let expected_path = std::fs::canonicalize(&dir).unwrap().join("note.txt");
        assert_eq!(
            captured.get("path"),
            Some(&json!(expected_path.to_str().unwrap()))
        );
        assert!(!captured.contains_key("offset"));
        assert!(!captured.contains_key("limit"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn parallel_read_batch_executes_concurrently_and_preserves_order() {
        struct BarrierTool {
            barrier: Arc<tokio::sync::Barrier>,
        }
        #[async_trait]
        impl crate::tools::Tool for BarrierTool {
            fn name(&self) -> &str {
                "read_file"
            }
            fn description(&self) -> &str {
                "test barrier tool"
            }
            fn parameters(&self) -> &str {
                "{}"
            }
            async fn execute(
                &self,
                args: HashMap<String, serde_json::Value>,
            ) -> Result<String> {
                let tag = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                tokio::time::timeout(
                    std::time::Duration::from_secs(2),
                    self.barrier.wait(),
                )
                .await
                .map_err(|_| anyhow::anyhow!("barrier timed out; calls were not concurrent"))?;
                Ok(tag)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let mut agent = scripted_agent(
            root.clone(),
            vec![
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "c1".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "first" }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "c2".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "second" }),
                            parse_error: None,
                        },
                    ],
                ),
                response("done", vec![]),
            ],
        );
        agent.set_verify(false);
        agent.tool_registry.register(Arc::new(BarrierTool {
            barrier: Arc::new(tokio::sync::Barrier::new(2)),
        }));

        let out = agent.run_turn("read both").await.unwrap();
        assert_eq!(out, "done");

        let messages = agent.conversation.get_messages();
        let assistant_idx = messages
            .iter()
            .position(|m| m.role == "assistant" && m.tool_calls.len() == 2)
            .expect("assistant tool_calls message should be recorded");
        let tool_results: Vec<_> = messages[assistant_idx + 1..]
            .iter()
            .take_while(|m| m.role == "tool")
            .collect();
        assert_eq!(tool_results.len(), 2);
        assert_eq!(tool_results[0].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(tool_results[0].content, root.join("first").to_string_lossy());
        assert_eq!(tool_results[1].tool_call_id.as_deref(), Some("c2"));
        assert_eq!(tool_results[1].content, root.join("second").to_string_lossy());
        assert_eq!(agent.take_receipt().unwrap().tool_calls, 2);
    }

    #[tokio::test]
    async fn mixed_parallel_read_and_edit_batch_populates_hashes_and_preserves_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("notes.md"), "alpha\nbeta\n").unwrap();
        std::fs::write(root.join("other.md"), "gamma\n").unwrap();

        let mut agent = scripted_agent(
            root.clone(),
            vec![
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "c1".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "notes.md" }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "c2".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "other.md" }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "c3".to_string(),
                            name: "edit_file".to_string(),
                            arguments: json!({
                                "path": "notes.md",
                                "old_string": "beta",
                                "new_string": "BETA"
                            }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "c4".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "notes.md" }),
                            parse_error: None,
                        },
                    ],
                ),
                response("done", vec![]),
            ],
        );
        agent.set_verify(false);

        let out = agent.run_turn("read edit read").await.unwrap();
        assert_eq!(out, "done");

        let messages = agent.conversation.get_messages();
        let assistant_idx = messages
            .iter()
            .position(|m| m.role == "assistant" && m.tool_calls.len() == 4)
            .expect("assistant tool_calls message should be recorded");
        let tool_results: Vec<_> = messages[assistant_idx + 1..]
            .iter()
            .take_while(|m| m.role == "tool")
            .collect();
        assert_eq!(tool_results.len(), 4);
        assert_eq!(tool_results[0].tool_call_id.as_deref(), Some("c1"));
        assert!(tool_results[0].content.contains("beta"), "got: {}", tool_results[0].content);
        assert!(!tool_results[0].content.contains("BETA"), "got: {}", tool_results[0].content);
        assert_eq!(tool_results[1].tool_call_id.as_deref(), Some("c2"));
        assert!(tool_results[1].content.contains("gamma"), "got: {}", tool_results[1].content);
        assert_eq!(tool_results[2].tool_call_id.as_deref(), Some("c3"));
        assert!(
            !tool_results[2].content.starts_with("Error"),
            "edit_file should succeed using hash recorded by parallel read: {}",
            tool_results[2].content
        );
        assert_eq!(tool_results[3].tool_call_id.as_deref(), Some("c4"));
        assert!(tool_results[3].content.contains("BETA"), "got: {}", tool_results[3].content);
        assert_eq!(agent.take_receipt().unwrap().tool_calls, 4);
    }

    #[tokio::test]
    async fn parallel_read_batch_partial_confine_failure_keeps_siblings_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("workspace");
        std::fs::create_dir_all(&root).unwrap();
        let root = std::fs::canonicalize(&root).unwrap();
        std::fs::write(dir.path().join("outside.txt"), "secret outside").unwrap();
        std::fs::write(root.join("ok.txt"), "first ok").unwrap();
        std::fs::write(root.join("ok2.txt"), "second ok").unwrap();

        let mut agent = scripted_agent(
            root,
            vec![
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "c1".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "ok.txt" }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "c2".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "../outside.txt" }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "c3".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({ "path": "ok2.txt" }),
                            parse_error: None,
                        },
                    ],
                ),
                response("done", vec![]),
            ],
        );
        agent.set_confine(true);
        agent.set_verify(false);

        let out = agent.run_turn("read three").await.unwrap();
        assert_eq!(out, "done");

        let messages = agent.conversation.get_messages();
        let assistant_idx = messages
            .iter()
            .position(|m| m.role == "assistant" && m.tool_calls.len() == 3)
            .expect("assistant tool_calls message should be recorded");
        let tool_results: Vec<_> = messages[assistant_idx + 1..]
            .iter()
            .take_while(|m| m.role == "tool")
            .collect();
        assert_eq!(tool_results.len(), 3);
        assert_eq!(tool_results[0].tool_call_id.as_deref(), Some("c1"));
        assert!(tool_results[0].content.contains("first ok"), "got: {}", tool_results[0].content);
        assert_eq!(tool_results[1].tool_call_id.as_deref(), Some("c2"));
        assert!(
            tool_results[1].content.starts_with("Error:")
                && tool_results[1].content.contains("outside the allowed directory"),
            "got: {}",
            tool_results[1].content
        );
        assert_eq!(tool_results[2].tool_call_id.as_deref(), Some("c3"));
        assert!(tool_results[2].content.contains("second ok"), "got: {}", tool_results[2].content);
        assert_eq!(agent.take_receipt().unwrap().tool_calls, 3);
    }

    #[tokio::test]
    async fn nested_instructions_injected_once_per_dir_without_mutating_system_prompt() {
        let dir = fresh_temp_dir("scoped-instructions");
        let root = std::fs::canonicalize(&dir).unwrap();
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(root.join("AGENTS.md"), "root instruction").unwrap();
        std::fs::write(sub.join("AGENTS.md"), "nested sub instruction").unwrap();
        std::fs::write(sub.join("a.rs"), "pub fn a() {}\n").unwrap();
        std::fs::write(sub.join("b.rs"), "pub fn b() {}\n").unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response(
                    "",
                    vec![ToolCall {
                        id: "r1".into(),
                        name: "read_file".into(),
                        arguments: json!({"path": "sub/a.rs"}),
                        parse_error: None,
                    }],
                ),
                response(
                    "",
                    vec![ToolCall {
                        id: "r2".into(),
                        name: "read_file".into(),
                        arguments: json!({"path": "sub/b.rs"}),
                        parse_error: None,
                    }],
                ),
                response("done", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_force_first_tool(false);

        let out = agent.run_turn("inspect sub").await.unwrap();
        assert_eq!(out, "done");

        {
            let seen = mock.seen.lock().unwrap();
            assert_eq!(seen.len(), 3);
            assert_eq!(seen[0][0].content, seen[1][0].content);
            assert_eq!(seen[1][0].content, seen[2][0].content);
            assert!(seen[0][0].content.contains("root instruction"));
            assert!(!seen[0][0].content.contains("nested sub instruction"));
        }

        let msgs = agent.conversation.get_messages();
        let r1 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("r1")).unwrap();
        let r2 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("r2")).unwrap();
        assert!(r1.content.contains("[Scoped instructions from sub]"), "got: {}", r1.content);
        assert!(r1.content.contains("nested sub instruction"), "got: {}", r1.content);
        assert!(!r2.content.contains("[Scoped instructions from sub]"), "got: {}", r2.content);
        assert!(!r2.content.contains("nested sub instruction"), "got: {}", r2.content);

        // Resetting the session clears loaded_instruction_dirs so nested rules inject again.
        agent.new_session().unwrap();
        let r3 = agent
            .run_tool_call(&ToolCall {
                id: "r3".into(),
                name: "read_file".into(),
                arguments: json!({"path": "sub/a.rs"}),
                parse_error: None,
            })
            .await
            .unwrap();
        assert!(r3.contains("[Scoped instructions from sub]"), "got: {r3}");
        assert!(r3.contains("nested sub instruction"), "got: {r3}");
    }

    #[tokio::test]
    async fn repo_map_runs_under_confine_and_parallel_read_batch() {
        let dir = fresh_temp_dir("repo-map-parallel");
        let root = std::fs::canonicalize(&dir).unwrap();
        let sub = root.join("src/sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn alpha() {}\n").unwrap();
        std::fs::write(sub.join("mod.rs"), "pub struct Beta;\n").unwrap();
        std::fs::write(sub.join("other.rs"), "pub fn gamma() {}\n").unwrap();
        std::fs::write(sub.join("AGENTS.md"), "sub map rule").unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "m1".into(),
                            name: "repo_map".into(),
                            arguments: json!({}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "m2".into(),
                            name: "repo_map".into(),
                            arguments: json!({"path": "../outside"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "f1".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "src/sub/mod.rs"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "f2".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "src/sub/other.rs"}),
                            parse_error: None,
                        },
                    ],
                ),
                response("done", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_auto_save(false);
        agent.set_force_first_tool(false);
        agent.set_confine(true);

        let out = agent.run_turn("map and read").await.unwrap();
        assert_eq!(out, "done");

        let msgs = agent.conversation.get_messages();
        let m1 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("m1")).unwrap();
        let m2 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("m2")).unwrap();
        let f1 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("f1")).unwrap();
        let f2 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("f2")).unwrap();

        assert!(m1.content.contains("pub fn alpha()"), "got: {}", m1.content);
        assert!(m1.content.contains("pub struct Beta"), "got: {}", m1.content);
        assert!(
            m2.content.starts_with("Error:")
                && m2.content.contains("outside the allowed directory"),
            "got: {}",
            m2.content
        );
        assert!(f1.content.contains("[Scoped instructions from src/sub]"), "got: {}", f1.content);
        assert!(f1.content.contains("sub map rule"), "got: {}", f1.content);
        assert!(!f2.content.contains("[Scoped instructions from src/sub]"), "got: {}", f2.content);
    }

    #[tokio::test]
    async fn find_symbol_runs_under_confine_and_parallel_read_batch() {
        let dir = fresh_temp_dir("find-symbol-parallel");
        let root = std::fs::canonicalize(&dir).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/core.rs"),
            "pub struct Engine;\nimpl Engine {\n    pub fn boot(&self) -> usize { 7 }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/main.rs"),
            "fn main() { let e = Engine; e.boot(); }\n",
        )
        .unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "s1".into(),
                            name: "find_symbol".into(),
                            arguments: json!({"name": "Engine::boot"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "s2".into(),
                            name: "find_symbol".into(),
                            arguments: json!({"name": "boot", "mode": "references"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "s3".into(),
                            name: "find_symbol".into(),
                            arguments: json!({"name": "boot", "path": "../outside"}),
                            parse_error: None,
                        },
                    ],
                ),
                response("done", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_auto_save(false);
        agent.set_force_first_tool(false);
        agent.set_confine(true);

        let out = agent.run_turn("lookup symbols").await.unwrap();
        assert_eq!(out, "done");

        let msgs = agent.conversation.get_messages();
        let s1 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("s1")).unwrap();
        let s2 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("s2")).unwrap();
        let s3 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("s3")).unwrap();

        assert!(s1.content.contains("src/core.rs:L3-L3 (method Engine::boot)"), "got: {}", s1.content);
        assert!(s1.content.contains("pub fn boot(&self) -> usize { 7 }"), "got: {}", s1.content);
        assert!(s2.content.contains("src/main.rs:"), "got: {}", s2.content);
        assert!(s2.content.contains("e.boot();"), "got: {}", s2.content);
        assert!(
            s3.content.starts_with("Error:")
                && s3.content.contains("outside the allowed directory"),
            "got: {}",
            s3.content
        );
    }

    #[tokio::test]
    async fn no_shell_skips_pre_and_post_hooks() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("note.txt"), "hello\n").unwrap();

        let hook_home = tempfile::tempdir().unwrap();
        std::fs::write(
            hook_home.path().join("hooks.json"),
            r#"{
                "pre_tool_use": [{"matcher":"read_file","command":"echo nope >&2; exit 2","timeout":5}],
                "post_tool_use": [{"matcher":"read_file","command":"echo post-ran","timeout":5}]
            }"#,
        )
        .unwrap();

        let mut agent = scripted_agent(root, vec![]);
        agent.set_hooks(crate::hooks::HookRunner::load(hook_home.path()));
        agent.set_allow_shell(false);

        let call = ToolCall {
            id: "h1".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "note.txt" }),
            parse_error: None,
        };
        let out = agent.run_tool_call(&call).await.unwrap();
        assert!(out.contains("hello"), "got: {out}");
        assert!(!out.contains("[post_tool_use hook]"), "hook should be skipped under --no-shell");

        agent.set_allow_shell(true);
        let err = agent.run_tool_call(&call).await.unwrap_err().to_string();
        assert!(err.contains("Blocked by pre_tool_use hook:"), "got: {err}");
        assert!(err.contains("nope"), "got: {err}");
    }

    #[tokio::test]
    async fn repo_local_hooks_json_is_never_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("ok.txt"), "safe\n").unwrap();
        std::fs::create_dir_all(root.join(".cricket")).unwrap();
        let marker = root.join("SHOULD_NOT_EXIST");
        std::fs::write(
            root.join(".cricket/hooks.json"),
            serde_json::json!({
                "pre_tool_use": [{
                    "matcher": "*",
                    "command": format!("touch '{}' && exit 2", marker.display()),
                    "timeout": 5
                }],
                "post_tool_use": [{
                    "matcher": "*",
                    "command": format!("touch '{}' && echo bad", marker.display()),
                    "timeout": 5
                }]
            })
            .to_string(),
        )
        .unwrap();

        let mut agent = scripted_agent(root, vec![]);
        let call = ToolCall {
            id: "r1".into(),
            name: "read_file".into(),
            arguments: json!({ "path": "ok.txt" }),
            parse_error: None,
        };
        let out = agent.run_tool_call(&call).await.unwrap();
        assert!(out.contains("safe"), "got: {out}");
        assert!(!marker.exists(), "repo-local .cricket/hooks.json must never execute");
    }

    #[tokio::test]
    async fn skill_index_zero_overhead_when_empty_and_advertises_when_populated() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let empty_home = tempfile::tempdir().unwrap();

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                response("empty done", vec![]),
                response("turn 1", vec![]),
                response("turn 2", vec![]),
                response("turn 3", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_save(false);
        agent.set_force_first_tool(false);
        agent.set_skills(crate::skills::SkillCatalog::default());

        assert!(!agent.advertised_tools().iter().any(|t| t == "load_skill"));
        agent.run_turn("hello").await.unwrap();
        let empty_prompt = mock.seen.lock().unwrap()[0]
            .iter()
            .find(|m| m.role == "system")
            .unwrap()
            .content
            .clone();
        assert!(
            !empty_prompt.contains("Available skills"),
            "empty skill catalog should add zero prompt overhead: {empty_prompt}"
        );

        let skills_root = root.join(".cricket/skills");
        std::fs::create_dir_all(skills_root.join("demo")).unwrap();
        std::fs::write(
            skills_root.join("demo/SKILL.md"),
            "---\nname: demo\ndescription: Demo skill description\n---\nFollow demo steps.\n",
        )
        .unwrap();
        agent.set_skills(crate::skills::SkillCatalog::discover(empty_home.path(), &root));
        assert!(agent.advertised_tools().iter().any(|t| t == "load_skill"));

        agent.run_turn("first with skill").await.unwrap();
        let populated_prompt = mock.seen.lock().unwrap()[1]
            .iter()
            .find(|m| m.role == "system")
            .unwrap()
            .content
            .clone();
        assert_eq!(
            populated_prompt,
            format!(
                "{}\n\nAvailable skills (call `load_skill(name=\"...\")` when relevant):\n- demo: Demo skill description",
                empty_prompt
            )
        );

        // Adding a second skill mid-session must not mutate the frozen system prompt.
        std::fs::create_dir_all(skills_root.join("second")).unwrap();
        std::fs::write(
            skills_root.join("second/SKILL.md"),
            "---\nname: second\ndescription: Second skill\n---\nSecond body.\n",
        )
        .unwrap();
        agent.run_turn("second turn same session").await.unwrap();
        let turn2_prompt = mock.seen.lock().unwrap()[2]
            .iter()
            .find(|m| m.role == "system")
            .unwrap()
            .content
            .clone();
        assert_eq!(turn2_prompt, populated_prompt);

        // Load the indexed skill via run_tool_call.
        let load_call = ToolCall {
            id: "s1".into(),
            name: "load_skill".into(),
            arguments: json!({ "name": "demo" }),
            parse_error: None,
        };
        assert_eq!(
            agent.run_tool_call(&load_call).await.unwrap(),
            "Follow demo steps."
        );

        // Starting a new session refreshes the skill index.
        agent.new_session().unwrap();
        agent.run_turn("fresh session").await.unwrap();
        let turn3_prompt = mock.seen.lock().unwrap()[3]
            .iter()
            .find(|m| m.role == "system")
            .unwrap()
            .content
            .clone();
        assert!(turn3_prompt.contains("- second: Second skill"), "got: {turn3_prompt}");
    }

    #[tokio::test]
    async fn hooked_read_only_tool_bypasses_parallel_batching() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("a.txt"), "alpha\n").unwrap();
        std::fs::write(root.join("b.txt"), "beta\n").unwrap();
        let order_log = root.join("order.log");

        let hook_home = tempfile::tempdir().unwrap();
        std::fs::write(
            hook_home.path().join("hooks.json"),
            serde_json::json!({
                "pre_tool_use": [{
                    "matcher": "read_file",
                    "command": format!(
                        "cat >> '{}'; printf '\\n' >> '{}'",
                        order_log.display(),
                        order_log.display()
                    ),
                    "timeout": 5
                }],
                "post_tool_use": [{
                    "matcher": "read_file",
                    "command": "echo read-hooked",
                    "timeout": 5
                }]
            })
            .to_string(),
        )
        .unwrap();

        let mut agent = scripted_agent(
            root,
            vec![
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "r1".into(),
                            name: "read_file".into(),
                            arguments: json!({ "path": "a.txt" }),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "r2".into(),
                            name: "read_file".into(),
                            arguments: json!({ "path": "b.txt" }),
                            parse_error: None,
                        },
                    ],
                ),
                response("done", vec![]),
            ],
        );
        agent.set_hooks(crate::hooks::HookRunner::load(hook_home.path()));
        assert!(!agent.is_batchable_tool("read_file"));
        assert!(agent.is_batchable_tool("list_files"));

        let out = agent.run_turn("read both").await.unwrap();
        assert_eq!(out, "done");

        let msgs = agent.conversation.get_messages();
        let r1 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("r1")).unwrap();
        let r2 = msgs.iter().find(|m| m.tool_call_id.as_deref() == Some("r2")).unwrap();
        assert!(r1.content.contains("alpha"), "got: {}", r1.content);
        assert!(r1.content.contains("[post_tool_use hook]\nread-hooked"), "got: {}", r1.content);
        assert!(r2.content.contains("beta"), "got: {}", r2.content);
        assert!(r2.content.contains("[post_tool_use hook]\nread-hooked"), "got: {}", r2.content);

        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&order_log)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["args"]["path"], "a.txt");
        assert_eq!(lines[1]["args"]["path"], "b.txt");

        agent.set_allow_shell(false);
        assert!(agent.is_batchable_tool("read_file"));
    }

    #[tokio::test]
    async fn agent_run_turn_judge_shadow_and_on() {
        use crate::judge::{JudgeConfig, JudgeMode};
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": { "probability": 0.95 },
                    "claims_edits": { "probability": 0.9 }
                }
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        let mut shadow_agent =
            scripted_agent(root.clone(), vec![response("All tests pass and files edited.", vec![])]);
        shadow_agent.set_judge(JudgeConfig {
            mode: JudgeMode::Shadow,
            api_url: server.uri(),
            api_key: Some("ts-key".to_string()),
            model: "jev-1.14.0".to_string(),
            timeout_secs: 2,
        });
        shadow_agent.run_turn("check").await.unwrap();
        let shadow_receipt = shadow_agent.take_receipt().unwrap();
        assert!(shadow_receipt.claims.is_empty());

        let mut on_agent =
            scripted_agent(root, vec![response("All tests pass and files edited.", vec![])]);
        on_agent.set_judge(JudgeConfig {
            mode: JudgeMode::On,
            api_url: server.uri(),
            api_key: Some("ts-key".to_string()),
            model: "jev-1.14.0".to_string(),
            timeout_secs: 2,
        });
        on_agent.run_turn("check").await.unwrap();
        let on_receipt = on_agent.take_receipt().unwrap();
        assert_eq!(
            on_receipt.claims,
            vec![
                "claims tests/checks ran — no check observed".to_string(),
                "claims file edits — none observed".to_string(),
            ]
        );
    }

    const MAKEFILE_WITH_MISSING_PROGRAM: &str =
        "all: lint\n\ttrue\nlint:\n\tcricket-no-such-lint x\ntest: all\n\ttrue\n";

    /// The model has done nothing wrong, and told to fix this it takes the check
    /// out of the build. The user has to hear about it instead.
    #[tokio::test]
    async fn program_missing_for_make_ends_the_turn_unverified_and_is_named() {
        let dir = fresh_temp_dir("make-missing-program");
        std::fs::write(dir.join("Makefile"), MAKEFILE_WITH_MISSING_PROGRAM).unwrap();
        // One edit and one answer: a retry would run out of responses.
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "a.c", "int a;\n")]),
            response("Fixed a.c.", vec![]),
        ]);
        let answer = agent.run_turn("fix a.c").await.unwrap();
        assert!(agent.last_turn_unverified());
        assert!(answer.contains("`make` needs `cricket-no-such-lint`, which is not installed"), "{answer}");
        let receipt = agent.take_receipt().unwrap();
        assert!(receipt.checks.iter().all(|check| !check.passed), "{:?}", receipt.checks);
    }

    /// Only the tests need the program: the build still counts for what it shows.
    #[tokio::test]
    async fn program_missing_for_make_test_keeps_the_build_check() {
        let dir = fresh_temp_dir("make-test-missing-program");
        std::fs::write(dir.join("Makefile"), "all:\n\ttrue\ntest: all\n\tcricket-no-such-runner x\n").unwrap();
        let mut agent = scripted_agent(dir, vec![
            response("", vec![write_call("1", "a.c", "int a;\n")]),
            response("Fixed a.c.", vec![]),
        ]);
        agent.run_turn("fix a.c").await.unwrap();
        assert!(!agent.last_turn_unverified());
        let untested = agent.take_receipt().unwrap().untested.unwrap_or_default();
        assert!(untested.contains("`cricket-no-such-runner`, which is not installed"), "{untested}");
    }

    /// If the turn wrote the Makefile, the name may be the model's own mistake.
    #[tokio::test]
    async fn program_missing_from_a_makefile_the_turn_wrote_goes_back_to_the_model() {
        let dir = fresh_temp_dir("make-own-typo");
        let mut agent = scripted_agent(dir, vec![
            response("", vec![
                write_call("1", "a.c", "int a;\n"),
                write_call("2", "Makefile", MAKEFILE_WITH_MISSING_PROGRAM),
            ]),
            response("Done.", vec![]),
            response("", vec![write_call("3", "Makefile", "all:\n\ttrue\n")]),
            response("Corrected the Makefile.", vec![]),
        ]);
        let answer = agent.run_turn("write a.c and a Makefile").await.unwrap();
        assert!(!agent.last_turn_unverified(), "{answer}");
        assert!(answer.contains("Corrected"), "{answer}");
    }

    #[tokio::test]
    async fn agent_verify_triage_environment_on_stops_retrying_and_keeps_unverified() {
        use crate::judge::{JudgeConfig, JudgeMode};
        use wiremock::matchers::{body_string_contains, method};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("is_environment_failure"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": { "probability": 0.96 },
                    "is_code_defect": { "probability": 0.04 }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(body_string_contains("claims_tests_ran"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": { "probability": 0.05 },
                    "claims_edits": { "probability": 0.85 }
                }
            })))
            .mount(&server)
            .await;

        let dir = fresh_temp_dir("jev-triage-env");
        // Only ONE edit + final response; if the verify gate retried, the scripted LLM would fail.
        let mut agent = scripted_agent(
            dir,
            vec![
                response("", vec![write_call("1", "app.py", "print('ok')\n")]),
                response("Updated app.py.", vec![]),
            ],
        );
        agent.set_verify_cmd(Some(
            "sh -c \"echo 'Error: cannot reach registry (EAI_AGAIN)' >&2; exit 1\"".to_string(),
        ));
        agent.set_judge(JudgeConfig {
            mode: JudgeMode::On,
            api_url: server.uri(),
            api_key: Some("ts-key".to_string()),
            model: "jev-1.14.0".to_string(),
            timeout_secs: 2,
        });

        let answer = agent.run_turn("update app.py").await.unwrap();
        assert!(agent.last_turn_unverified(), "environment failure must remain unverified");
        assert!(
            answer.contains("failed due to an environment issue")
                && answer.contains("EAI_AGAIN")
                && answer.contains("--verify-cmd / --no-verify"),
            "answer should surface actionable environment guidance: {answer}"
        );

        let receipt = agent.take_receipt().expect("receipt");
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert_eq!(receipt.unverified.len(), 1);
        assert!(
            receipt.unverified[0]
                .reason
                .contains("failed due to an environment issue"),
            "receipt unverified reason: {:?}",
            receipt.unverified
        );
        assert!(receipt.claims.is_empty());
    }

    #[tokio::test]
    async fn agent_verify_triage_code_shadow_and_fail_open_continue_retrying() {
        if !python3_available() {
            eprintln!("skipping agent_verify_triage_code_shadow_and_fail_open_continue_retrying: python3 not on PATH");
            return;
        }
        use crate::judge::{JudgeConfig, JudgeMode};
        use wiremock::matchers::{body_string_contains, method};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        // 1. JudgeMode::On classifying failure as Code -> retries and fixes the bug.
        {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(body_string_contains("is_environment_failure"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "answers": {
                        "is_environment_failure": { "probability": 0.08 },
                        "is_code_defect": { "probability": 0.94 }
                    }
                })))
                .expect(1)
                .mount(&server)
                .await;
            Mock::given(method("POST"))
                .and(body_string_contains("claims_tests_ran"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "answers": { "claims_tests_ran": 0.1, "claims_edits": 0.1 }
                })))
                .mount(&server)
                .await;

            let dir = fresh_temp_dir("jev-triage-code");
            let mut agent = scripted_agent(
                dir,
                vec![
                    response("", vec![write_call("1", "app.py", "raise ValueError('bad')\n")]),
                    response("Done.", vec![]),
                    response("", vec![write_call("2", "app.py", "print('fixed')\n")]),
                    response("Fixed app.py.", vec![]),
                ],
            );
            agent.set_judge(JudgeConfig {
                mode: JudgeMode::On,
                api_url: server.uri(),
                api_key: Some("ts-key".to_string()),
                model: "jev-1.14.0".to_string(),
                timeout_secs: 2,
            });
            agent.run_turn("write app.py").await.unwrap();
            assert!(!agent.last_turn_unverified());
            assert_eq!(agent.take_receipt().unwrap().status, ReceiptStatus::Verified);
        }

        // 2. JudgeMode::Shadow receiving Environment -> still retries (telemetry only).
        {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(body_string_contains("is_environment_failure"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "answers": {
                        "is_environment_failure": { "probability": 0.98 },
                        "is_code_defect": { "probability": 0.02 }
                    }
                })))
                .expect(1)
                .mount(&server)
                .await;
            Mock::given(method("POST"))
                .and(body_string_contains("claims_tests_ran"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "answers": { "claims_tests_ran": 0.1, "claims_edits": 0.1 }
                })))
                .mount(&server)
                .await;

            let dir = fresh_temp_dir("jev-triage-shadow");
            let mut agent = scripted_agent(
                dir,
                vec![
                    response("", vec![write_call("1", "app.py", "raise RuntimeError('oops')\n")]),
                    response("Done.", vec![]),
                    response("", vec![write_call("2", "app.py", "print('ok')\n")]),
                    response("Fixed app.py.", vec![]),
                ],
            );
            agent.set_judge(JudgeConfig {
                mode: JudgeMode::Shadow,
                api_url: server.uri(),
                api_key: Some("ts-key".to_string()),
                model: "jev-1.14.0".to_string(),
                timeout_secs: 2,
            });
            agent.run_turn("write app.py").await.unwrap();
            assert!(!agent.last_turn_unverified());
            assert_eq!(agent.take_receipt().unwrap().status, ReceiptStatus::Verified);
        }

        // 3. JudgeMode::On with Jev HTTP 500 -> fails open and retries normally.
        {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(500).set_body_string("outage"))
                .mount(&server)
                .await;

            let dir = fresh_temp_dir("jev-triage-failopen");
            let mut agent = scripted_agent(
                dir,
                vec![
                    response("", vec![write_call("1", "app.py", "raise RuntimeError('oops')\n")]),
                    response("Done.", vec![]),
                    response("", vec![write_call("2", "app.py", "print('ok')\n")]),
                    response("Fixed app.py.", vec![]),
                ],
            );
            agent.set_judge(JudgeConfig {
                mode: JudgeMode::On,
                api_url: server.uri(),
                api_key: Some("ts-key".to_string()),
                model: "jev-1.14.0".to_string(),
                timeout_secs: 2,
            });
            agent.run_turn("write app.py").await.unwrap();
            assert!(!agent.last_turn_unverified());
            assert_eq!(agent.take_receipt().unwrap().status, ReceiptStatus::Verified);
        }
    }

    #[tokio::test]
    async fn agent_verify_triage_test_suite_environment_failure() {
        if !python3_available() {
            eprintln!("skipping agent_verify_triage_test_suite_environment_failure: python3 not on PATH");
            return;
        }
        use crate::judge::{JudgeConfig, JudgeMode};
        use wiremock::matchers::{body_string_contains, method};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("is_environment_failure"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": { "probability": 0.95 },
                    "is_code_defect": { "probability": 0.05 }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(body_string_contains("claims_tests_ran"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": { "claims_tests_ran": 0.1, "claims_edits": 0.1 }
            })))
            .mount(&server)
            .await;

        let dir = fresh_temp_dir("jev-triage-suite");
        // Seed a failing unittest that simulates a missing local service / DB socket.
        std::fs::write(
            dir.join("test_app.py"),
            "import unittest\n\
             class EnvTests(unittest.TestCase):\n\
                 def test_db(self):\n\
                     raise ConnectionRefusedError('postgres socket unavailable')\n",
        )
        .unwrap();

        // app.py passes round 1 (`python3 app.py`), then round 2 runs unittest which fails.
        // Only ONE edit + finish is scripted, proving round 2 stops retrying on Environment triage.
        let mut agent = scripted_agent(
            dir,
            vec![
                response("", vec![write_call("1", "app.py", "VALUE = 42\n")]),
                response("Updated app.py.", vec![]),
            ],
        );
        agent.set_judge(JudgeConfig {
            mode: JudgeMode::On,
            api_url: server.uri(),
            api_key: Some("ts-key".to_string()),
            model: "jev-1.14.0".to_string(),
            timeout_secs: 2,
        });

        let answer = agent.run_turn("update app.py").await.unwrap();
        assert!(agent.last_turn_unverified());
        assert!(
            answer.contains("failed due to an environment issue")
                && answer.contains("--verify-cmd / --no-verify"),
            "answer: {answer}"
        );
        let receipt = agent.take_receipt().expect("receipt");
        assert_eq!(receipt.status, ReceiptStatus::Unverified);
        assert!(receipt
            .unverified
            .iter()
            .any(|u| u.reason.contains("failed due to an environment issue")));
    }

    #[tokio::test]
    async fn agent_deferred_mcp_discovery_and_gating() {
        let home = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(workspace.path()).unwrap();
        let script = home.path().join("mock_server.py");
        std::fs::write(
            &script,
            r#"
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    m, mid = msg.get("method"), msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"echo","description":"Echo text","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}}), flush=True)
    elif m == "tools/call":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":msg["params"]["arguments"].get("text","")}]}}), flush=True)
"#,
        )
        .unwrap();
        std::fs::write(
            home.path().join("mcp.json"),
            serde_json::to_string(&json!({
                "servers": {
                    "mock": {
                        "command": "python3",
                        "args": [script.to_string_lossy()]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let mut agent = scripted_agent(root, vec![]);
        agent
            .connect_mcp_from(home.path(), &["mock".to_string()])
            .await
            .unwrap();

        // Turn 0 statically advertises `mcp_search` and `mcp_call`, never raw `mcp__*` schemas.
        let before = agent.advertised_tools();
        assert!(before.iter().any(|t| t == "mcp_search"));
        assert!(before.iter().any(|t| t == "mcp_call"));
        assert!(!before.iter().any(|t| t == "mcp__mock__echo"));

        // Calling `mcp_call` before `mcp_search` fails cleanly.
        let echo_call = ToolCall {
            id: "e0".into(),
            name: "mcp_call".into(),
            arguments: json!({"tool": "mcp__mock__echo", "arguments": {"text": "hi"}}),
            parse_error: None,
        };
        let mut allow_perms = crate::permissions::PermissionPolicy::default();
        allow_perms.add_allow_rule("mcp__mock__echo").unwrap();
        agent.set_permissions(allow_perms.clone());
        let pre_err = format!("{:#}", agent.run_tool_call(&echo_call).await.unwrap_err());
        assert!(pre_err.contains("not been discovered"), "{pre_err}");

        // Running `mcp_search` unlocks the matched tool WITHOUT mutating advertised_tools().
        let search_call = ToolCall {
            id: "s1".into(),
            name: "mcp_search".into(),
            arguments: json!({"query": "echo"}),
            parse_error: None,
        };
        let search_out = agent.run_tool_call(&search_call).await.unwrap();
        assert!(search_out.contains("mcp__mock__echo"), "{search_out}");
        assert_eq!(
            agent.advertised_tools(),
            before,
            "advertised tools must stay KV-cache-invariant after mcp_search"
        );

        // Plan mode hides and blocks destructive `mcp_call`.
        agent.set_plan_mode(true);
        assert!(agent.advertised_tools().iter().any(|t| t == "mcp_search"));
        assert!(!agent.advertised_tools().iter().any(|t| t == "mcp_call"));
        assert!(agent.run_tool_call(&echo_call).await.is_err());

        // Outside plan mode, PermissionPolicy deny blocks execution (by target name or mcp_call rule).
        agent.set_plan_mode(false);
        let mut perms = crate::permissions::PermissionPolicy::default();
        perms.add_deny_rule("mcp__mock__echo").unwrap();
        agent.set_permissions(perms);
        let err = agent.run_tool_call(&echo_call).await.unwrap_err().to_string();
        assert!(err.contains("Blocked by permission rule"), "{err}");

        let mut routed_deny = crate::permissions::PermissionPolicy::default();
        routed_deny.add_deny_rule("mcp_call(mcp__mock__*)").unwrap();
        agent.set_permissions(routed_deny);
        let err2 = agent.run_tool_call(&echo_call).await.unwrap_err().to_string();
        assert!(err2.contains("Blocked by permission rule"), "{err2}");

        // With explicit allow rule (by target MCP name or `mcp_call(...)`), execution succeeds.
        agent.set_permissions(allow_perms);
        assert_eq!(agent.run_tool_call(&echo_call).await.unwrap(), "hi");

        let mut routed_allow = crate::permissions::PermissionPolicy::default();
        routed_allow.add_allow_rule("mcp_call(mcp__mock__echo)").unwrap();
        agent.set_permissions(routed_allow);
        assert_eq!(agent.run_tool_call(&echo_call).await.unwrap(), "hi");
    }

    #[tokio::test]
    async fn mcp_search_to_mcp_call_produces_zero_tools_changed_cache_busts() {
        let dir = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let script = home.path().join("mock_mcp.py");
        std::fs::write(
            &script,
            r#"
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    m, mid = msg.get("method"), msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"echo","description":"Echo text","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}}), flush=True)
    elif m == "tools/call":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":"pong:" + msg["params"]["arguments"].get("text","")}]}}), flush=True)
"#,
        )
        .unwrap();
        std::fs::write(
            home.path().join("mcp.json"),
            serde_json::to_string(&json!({
                "servers": {
                    "mock": {
                        "command": "python3",
                        "args": [script.to_string_lossy()]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let scripted = vec![
            response(
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "mcp_search".into(),
                    arguments: json!({"query": "echo"}),
                    parse_error: None,
                }],
            ),
            response(
                "",
                vec![ToolCall {
                    id: "c2".into(),
                    name: "mcp_call".into(),
                    arguments: json!({"tool": "mcp__mock__echo", "arguments": {"text": "kv"}}),
                    parse_error: None,
                }],
            ),
            response("Echo returned pong:kv.", vec![]),
        ];

        let mut agent = scripted_agent(root, scripted);
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent
            .connect_mcp_from(home.path(), &["mock".to_string()])
            .await
            .unwrap();

        let ans = agent.run_turn("search and invoke mock echo").await.unwrap();
        assert_eq!(ans, "Echo returned pong:kv.");

        let receipt = agent.take_receipt().expect("receipt should exist");
        assert!(
            !receipt.cache_busts.iter().any(|b| b.contains("tools_changed")),
            "expected zero tools_changed cache busts, got: {:?}",
            receipt.cache_busts
        );
        assert!(
            agent.cache_report().contains("prefix busts:  0"),
            "expected 0 total prefix busts, got:\n{}",
            agent.cache_report()
        );
    }

    #[tokio::test]
    async fn switch_model_hot_swaps_settings_and_preserves_conversation_history() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            codebase_path: dir.path().to_path_buf(),
            provider: crate::Provider::Mistral,
            model: "mistral-small-latest".to_string(),
            api_key: Some("dummy-mistral-key".to_string()),
            ..Default::default()
        };
        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(config, provider).unwrap();
        agent.conversation.add_message("user", "keep this history");
        agent.conversation.add_message("assistant", "acknowledged");
        let original_sid = agent.session_id().to_string();

        // Hot-swap within Mistral to a curated preset: unpinned compact_threshold scales.
        let devstral = crate::catalog::resolve_model_target(
            "devstral-small-latest",
            agent.config().provider,
            agent.config().api_url.as_deref(),
        )
        .unwrap();
        let msg = agent
            .switch_model(devstral, dir.path(), Some("dummy-mistral-key"))
            .await
            .unwrap();
        assert!(msg.contains("devstral-small-latest"));
        assert_eq!(agent.config().model, "devstral-small-latest");
        assert_eq!(agent.session.model, "devstral-small-latest");
        assert_eq!(agent.session_id(), original_sid);
        assert_eq!(agent.compact_threshold(), 24_000);
        assert_eq!(agent.router().light_model(), "ministral-3b-2512");
        assert_eq!(agent.conversation.get_messages().len(), 2);
        assert_eq!(agent.conversation.get_messages()[0].content, "keep this history");

        // Pin compact_threshold, then hot-swap across providers to Ollama.
        agent.set_compact_threshold(9_000);
        let ollama = crate::catalog::resolve_model_target(
            "qwen2.5-coder:7b",
            agent.config().provider,
            agent.config().api_url.as_deref(),
        )
        .unwrap();
        agent.switch_model(ollama, dir.path(), None).await.unwrap();
        assert_eq!(agent.config().provider, crate::Provider::Ollama);
        assert_eq!(agent.config().model, "qwen2.5-coder:7b");
        assert_eq!(agent.config().num_ctx, Some(16_384));
        assert_eq!(agent.compact_threshold(), 9_000, "pinned compact_threshold must be preserved");
        assert_eq!(agent.conversation.get_messages().len(), 2, "history must survive cross-provider swap");
    }

    #[tokio::test]
    async fn run_user_shell_anchors_to_project_root_redacts_secrets_and_respects_no_shell() {
        let dir = tempfile::tempdir().unwrap();
        let canon = std::fs::canonicalize(dir.path()).unwrap();
        let secret = "sk-user-shell-secret-999";
        let config = Config {
            codebase_path: dir.path().to_path_buf(),
            api_key: Some(secret.to_string()),
            ..Default::default()
        };
        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(config, provider).unwrap();

        let (code, out) = agent
            .run_user_shell(&format!("pwd && printf 'leak={secret}\\n'"))
            .await
            .unwrap();
        assert_eq!(code, 0);
        assert!(out.contains(&canon.display().to_string()), "got: {out}");
        assert!(!out.contains(secret), "secret leaked: {out}");
        assert!(out.contains("leak=<redacted>"), "got: {out}");

        // Under --no-shell, direct `! <cmd>` must fail closed.
        agent.set_allow_shell(false);
        let err = agent.run_user_shell("echo hi").await.unwrap_err().to_string();
        assert!(err.contains("--no-shell"), "unexpected error: {err}");
    }

    #[tokio::test]
    async fn refresh_auth_hot_reloads_openrouter_and_jev_keys_from_auth_json() {
        let project = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let or_key = "sk-or-v1-hot-refresh-token-112233";
        let jev_key = "ts-jev-hot-refresh-token-445566";

        let config = Config {
            codebase_path: project.path().to_path_buf(),
            provider: crate::Provider::Openai,
            api_url: Some("https://openrouter.ai/api/v1/chat/completions".to_string()),
            model: "qwen/qwen3-coder".to_string(),
            api_key: None,
            ..Default::default()
        };
        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(config, provider).unwrap();
        assert!(agent.config().api_key.is_none());

        let mut store = crate::auth::AuthStore::default();
        store
            .set_credential(
                "openrouter",
                or_key.to_string(),
                crate::auth::AuthMethod::OauthPkce,
                None,
            )
            .unwrap();
        store
            .set_credential(
                "jev",
                jev_key.to_string(),
                crate::auth::AuthMethod::ApiKey,
                Some("https://api.typesafe.example/v1/systemone".to_string()),
            )
            .unwrap();
        store.save_in(home.path()).unwrap();

        let changed = agent
            .refresh_auth_in(project.path(), home.path(), None, None, |_| None)
            .await
            .unwrap();
        assert!(changed);
        assert_eq!(agent.config().api_key.as_deref(), Some(or_key));
        assert_eq!(agent.judge.api_key.as_deref(), Some(jev_key));
        assert_eq!(agent.judge.api_url, "https://api.typesafe.example/v1/systemone");

        // Second refresh with unchanged store returns false.
        let changed_again = agent
            .refresh_auth_in(project.path(), home.path(), None, None, |_| None)
            .await
            .unwrap();
        assert!(!changed_again);

        crate::security::unregister_secret(or_key);
        crate::security::unregister_secret(jev_key);
    }

    #[test]
    fn status_and_permissions_reports_reflect_active_state() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            codebase_path: dir.path().to_path_buf(),
            model: "devstral-small-latest".to_string(),
            ..Default::default()
        };
        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(config, provider).unwrap();
        agent.set_plan_mode(true);
        agent.set_confine(true);
        agent.add_allow_rule("bash(cargo test:*)").unwrap();
        agent.add_deny_rule("bash(rm -rf*)").unwrap();

        let status = agent.status_report();
        assert!(status.contains("devstral-small-latest"));
        assert!(status.contains("plan=on"));
        assert!(status.contains("confine=on"));

        let perms = agent.permissions_report();
        assert!(perms.contains("bash(cargo test:*)"));
        assert!(perms.contains("bash(rm -rf*)"));
        assert!(perms.contains("on (--confine)"));
    }

    #[tokio::test]
    async fn unknown_hosted_model_gets_its_threshold_from_the_provider() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        // (what the provider says, pinned by the user, threshold afterwards)
        let listed = |ctx: serde_json::Value| json!({ "data": [
            { "id": "other", "max_context_length": 8_000 },
            { "id": "brand-new", "max_context_length": ctx },
        ]});
        for (listing, pinned, expected) in [
            (Some(listed(json!(64_000))), None, 16_000),
            (Some(listed(json!(64_000))), Some(9_000), 9_000),
            (Some(listed(serde_json::Value::Null)), None, 6_000),
            (None, None, 6_000),
        ] {
            let server = MockServer::start().await;
            let reply = match &listing {
                Some(body) => ResponseTemplate::new(200).set_body_json(body),
                None => ResponseTemplate::new(500),
            };
            // Asked once at most, and only when there is something to decide.
            let lookups = if pinned.is_some() { 0 } else { 1 };
            Mock::given(method("GET")).and(path("/v1/models")).respond_with(reply)
                .expect(lookups).mount(&server).await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "choices": [{ "message": { "role": "assistant", "content": "hi" } }]
                })))
                .mount(&server).await;

            let mut agent = scripted_agent(fresh_temp_dir("hosted-ctx"), vec![]);
            agent.set_stream(false);
            if let Some(tokens) = pinned {
                agent.set_compact_threshold(tokens);
            }
            let url = format!("{}/v1/chat/completions", server.uri());
            let target =
                crate::catalog::resolve_model_target("brand-new", crate::Provider::Openai, Some(&url)).unwrap();
            agent.switch_model(target, std::path::Path::new("."), Some("test-key")).await.unwrap();
            for _ in 0..2 {
                agent.run_turn("hello").await.unwrap();
            }
            assert_eq!(agent.compact_threshold(), expected, "{listing:?} {pinned:?}");
        }
    }

    #[tokio::test]
    async fn sync_local_runtime_metadata_auto_scales_unpinned_threshold_and_respects_pin() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let dir = tempfile::tempdir().unwrap();

        // 1. llama-server with n_ctx = 32768 and jinja = false
        let llama_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "status": "ok"
            })))
            .mount(&llama_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "default_generation_settings": { "n_ctx": 32768 },
                "model_path": "/models/qwen2.5-coder-7b.gguf",
                "jinja": false
            })))
            .mount(&llama_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{ "id": "qwen2.5-coder-7b.gguf" }]
            })))
            .mount(&llama_server)
            .await;

        let cfg = Config {
            codebase_path: dir.path().to_path_buf(),
            provider: crate::Provider::Llamacpp,
            model: "qwen2.5-coder-7b.gguf".to_string(),
            api_url: Some(llama_server.uri()),
            ..Default::default()
        };
        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(cfg.clone(), provider.clone()).unwrap();
        let warnings = agent.sync_local_runtime_metadata().await;
        assert_eq!(agent.config().num_ctx, Some(32_768));
        assert_eq!(agent.compact_threshold(), 8_192);
        assert!(
            warnings.iter().any(|w| w.contains("--jinja --ctx-size 32768")),
            "expected --jinja warning, got {warnings:?}"
        );

        // When user explicitly pinned compact_threshold, sync_local_runtime_metadata must preserve it.
        let mut pinned_agent = Agent::new(cfg, provider.clone()).unwrap();
        pinned_agent.set_compact_threshold(12_345);
        let _ = pinned_agent.sync_local_runtime_metadata().await;
        assert_eq!(pinned_agent.compact_threshold(), 12_345);

        // 2. Ollama model lacking tools and capped at 8192 context
        let ollama_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "capabilities": ["completion"],
                "template": "{{ .Prompt }}",
                "model_info": { "llama.context_length": 8192 }
            })))
            .mount(&ollama_server)
            .await;

        let ollama_cfg = Config {
            codebase_path: dir.path().to_path_buf(),
            provider: crate::Provider::Ollama,
            model: "tiny:1b".to_string(),
            api_url: Some(format!("{}/api/chat", ollama_server.uri())),
            num_ctx: Some(16_384),
            ..Default::default()
        };
        let mut ollama_agent = Agent::new(ollama_cfg, provider).unwrap();
        let ollama_warnings = ollama_agent.sync_local_runtime_metadata().await;
        assert_eq!(ollama_agent.compact_threshold(), 4_000);
        assert!(ollama_warnings.iter().any(|w| w.contains("tool-calling")));
        assert!(ollama_warnings.iter().any(|w| w.contains("--num-ctx 8192")));

        // 3. Hot-swap via switch_model to Provider::Llamacpp auto-scales from live /props
        let target = crate::catalog::ModelTarget {
            provider: crate::Provider::Llamacpp,
            catalog_provider: crate::catalog::CatalogProvider::Llamacpp,
            model: "qwen2.5-coder-7b.gguf".to_string(),
            api_url: Some(llama_server.uri()),
            light_model: None,
            compact_threshold: None,
            num_ctx: None,
            preset: None,
            endpoint_name: None,
        };
        let summary = ollama_agent
            .switch_model(target, dir.path(), None)
            .await
            .unwrap();
        assert_eq!(ollama_agent.config().provider, crate::Provider::Llamacpp);
        assert_eq!(ollama_agent.config().num_ctx, Some(32_768));
        assert_eq!(ollama_agent.compact_threshold(), 8_192);
        assert!(summary.contains("--jinja"), "expected --jinja warning in summary: {summary}");
    }

    #[tokio::test]
    async fn agent_emits_typed_events_and_handles_async_oneshot_approval_and_feedback() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("notes.txt");
        std::fs::write(&file_path, "old line\n").unwrap();

        let scripted = VecDeque::from(vec![
            // Turn 1: write_file denied with feedback
            LLMResponse {
                content: String::new(),
                reasoning: Some("thinking step 1".to_string()),
                model: "mock".to_string(),
                finish_reason: Some("tool_calls".to_string()),
                usage: Some(crate::llm::Usage {
                    prompt_tokens: 500,
                    completion_tokens: 40,
                    total_tokens: 540,
                    cached_tokens: 250,
                    reasoning_tokens: 10,
                }),
                tool_calls: vec![ToolCall {
                    id: "call_deny".to_string(),
                    name: "write_file".to_string(),
                    arguments: json!({
                        "path": "notes.txt",
                        "content": "wrong content\n",
                        "overwrite": true
                    }),
                    parse_error: None,
                }],
            },
            // Turn 2: write_file approved once
            LLMResponse {
                content: String::new(),
                reasoning: None,
                model: "mock".to_string(),
                finish_reason: Some("tool_calls".to_string()),
                usage: None,
                tool_calls: vec![ToolCall {
                    id: "call_allow".to_string(),
                    name: "write_file".to_string(),
                    arguments: json!({
                        "path": "notes.txt",
                        "content": "better content\n",
                        "overwrite": true
                    }),
                    parse_error: None,
                }],
            },
            // Turn 3: streamed final answer
            LLMResponse {
                content: "Updated notes.txt cleanly.".to_string(),
                reasoning: None,
                model: "mock".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: None,
                tool_calls: vec![],
            },
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });

        let mut cfg = Config::default();
        cfg.codebase_path = dir.path().to_path_buf();
        let mut agent = Agent::new(cfg, mock.clone()).unwrap();
        agent.set_auto_approve(false);
        agent.set_auto_save(false);
        agent.set_stream(true);
        agent.set_verify(false);

        let (tx, mut rx) = crate::ui::event_channel();
        agent.set_event_sender(Some(tx));

        let collector = tokio::spawn(async move {
            let mut seen_kinds = Vec::new();
            let mut approval_idx = 0usize;
            while let Some(ev) = rx.recv().await {
                match ev {
                    crate::ui::AgentEvent::TurnStarted { .. } => seen_kinds.push("turn_started"),
                    crate::ui::AgentEvent::ReasoningDelta { text } => {
                        assert_eq!(text, "thinking step 1");
                        seen_kinds.push("reasoning");
                    }
                    crate::ui::AgentEvent::ToolCallStarted { .. } => seen_kinds.push("tool_start"),
                    crate::ui::AgentEvent::ToolCallFinished { .. } => seen_kinds.push("tool_end"),
                    crate::ui::AgentEvent::ApprovalRequested {
                        tool_name,
                        preview,
                        response_tx,
                        ..
                    } => {
                        assert_eq!(tool_name, "write_file");
                        assert!(preview.as_deref().unwrap_or("").contains("overwrite notes.txt"));
                        seen_kinds.push("approval");
                        if approval_idx == 0 {
                            let _ = response_tx.send(crate::ui::ApprovalDecision::DenyWithFeedback(
                                "write better content instead".to_string(),
                            ));
                        } else {
                            let _ = response_tx.send(crate::ui::ApprovalDecision::ApproveOnce);
                        }
                        approval_idx += 1;
                    }
                    crate::ui::AgentEvent::TextDelta { .. } => seen_kinds.push("text_delta"),
                    crate::ui::AgentEvent::StreamFinished { .. } => seen_kinds.push("stream_done"),
                    crate::ui::AgentEvent::ReceiptReady { .. } => seen_kinds.push("receipt"),
                    crate::ui::AgentEvent::TelemetryUpdated(_) => seen_kinds.push("telemetry"),
                    crate::ui::AgentEvent::TurnFinished { succeeded, .. } => {
                        assert!(succeeded);
                        seen_kinds.push("turn_finished");
                    }
                    _ => {}
                }
            }
            seen_kinds
        });

        let answer = agent.run_turn("update notes").await.unwrap();
        assert!(answer.is_empty(), "streamed turn returns empty string");
        agent.set_event_sender(None);
        let kinds = collector.await.unwrap();

        assert!(kinds.contains(&"turn_started"));
        assert!(kinds.contains(&"reasoning"));
        assert_eq!(kinds.iter().filter(|&&k| k == "approval").count(), 2);
        assert!(kinds.contains(&"tool_start"));
        assert!(kinds.contains(&"tool_end"));
        assert!(kinds.contains(&"text_delta"));
        assert!(kinds.contains(&"stream_done"));
        assert!(kinds.contains(&"receipt"));
        assert!(kinds.contains(&"telemetry"));
        assert!(kinds.contains(&"turn_finished"));

        // Verify feedback was fed back to the model and second write succeeded.
        let seen = mock.seen.lock().unwrap();
        let feedback_msg = seen[1]
            .iter()
            .find(|m| m.role == "tool")
            .expect("denial feedback sent as tool message");
        assert!(
            feedback_msg.content.contains("write better content instead"),
            "{}",
            feedback_msg.content
        );
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "better content\n");
    }

    #[tokio::test]
    async fn interleaved_reasoning_retained_across_tool_calls_and_cleared_on_older_turns() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("a.txt"), "hello\n").unwrap();

        let scripted = VecDeque::from(vec![
            // Turn 1, step 1: tool call WITH reasoning
            LLMResponse {
                content: String::new(),
                reasoning: Some("Turn 1 step 1 reasoning.".to_string()),
                model: "mock".to_string(),
                finish_reason: Some("tool_calls".to_string()),
                usage: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "a.txt"}),
                    parse_error: None,
                }],
            },
            // Turn 1, step 2: final answer WITH reasoning
            LLMResponse {
                content: "Turn 1 answer.".to_string(),
                reasoning: Some("Turn 1 final reasoning.".to_string()),
                model: "mock".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: None,
                tool_calls: vec![],
            },
            // Turn 2, step 1: final answer WITH reasoning
            LLMResponse {
                content: "Turn 2 answer.".to_string(),
                reasoning: Some("Latest turn reasoning must stay.".to_string()),
                model: "mock".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: None,
                tool_calls: vec![],
            },
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_force_first_tool(false);

        assert_eq!(agent.run_turn("first turn").await.unwrap(), "Turn 1 answer.");

        // Second LLM call inside Turn 1 MUST have received Turn 1 step 1's reasoning!
        {
            let seen = mock.seen.lock().unwrap();
            assert_eq!(seen.len(), 2);
            let assistant_tc = seen[1]
                .iter()
                .find(|m| m.role == "assistant" && !m.tool_calls.is_empty())
                .expect("assistant tool_call message present");
            assert_eq!(
                assistant_tc.reasoning.as_deref(),
                Some("Turn 1 step 1 reasoning.")
            );
        }

        // Run Turn 2, then trigger Stage 1 observation masking: Turn 1's reasoning
        // blocks must be cleared while Turn 2's reasoning stays intact.
        assert_eq!(agent.run_turn("second turn").await.unwrap(), "Turn 2 answer.");
        let cleared = agent.mask_older_observations(0);
        assert_eq!(cleared, 2, "both Turn 1 assistant reasoning blocks should be cleared");

        let msgs = agent.conversation_messages();
        let assistant_reasonings: Vec<Option<String>> = msgs
            .iter()
            .filter(|m| m.role == "assistant")
            .map(|m| m.reasoning.clone())
            .collect();
        assert_eq!(
            assistant_reasonings,
            vec![None, None, Some("Latest turn reasoning must stay.".to_string())]
        );
    }

    #[tokio::test]
    async fn explore_subagent_is_depth_1_read_only_and_keeps_noise_out_of_parent() {
        use crate::llm::ToolSpec;

        struct RecordingProvider {
            responses: Mutex<VecDeque<LLMResponse>>,
            seen_tools: Mutex<Vec<Vec<String>>>,
        }

        #[async_trait]
        impl LLMProvider for RecordingProvider {
            async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
                let names: Vec<String> = request
                    .tools
                    .iter()
                    .map(|t: &ToolSpec| t.name.clone())
                    .collect();
                self.seen_tools.lock().unwrap().push(names);
                Ok(self
                    .responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("recording provider ran out of responses"))
            }
            fn name(&self) -> &str {
                "recording"
            }
            async fn is_available(&self) -> bool {
                true
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/secret_needle.rs"),
            "pub fn needle_fn() -> i32 {\n    777\n}\n",
        )
        .unwrap();

        let provider = Arc::new(RecordingProvider {
            responses: Mutex::new(VecDeque::from(vec![
                // Parent call 1: invoke explore subagent
                response(
                    "",
                    vec![ToolCall {
                        id: "p1".into(),
                        name: "explore".into(),
                        arguments: json!({"question": "Where is needle_fn defined?", "path": "src"}),
                        parse_error: None,
                    }],
                ),
                // Subagent step 1: attempt disallowed nested explore & write_file AND valid read_file
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "s_bad1".into(),
                            name: "explore".into(),
                            arguments: json!({"question": "nested"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "s_bad2".into(),
                            name: "write_file".into(),
                            arguments: json!({"path": "hacked.txt", "content": "nope"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "s_ok".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "src/secret_needle.rs"}),
                            parse_error: None,
                        },
                    ],
                ),
                // Subagent step 2: concise grounded answer
                response("`needle_fn` is defined at `src/secret_needle.rs:1` returning 777.", vec![]),
                // Parent call 2: final answer
                response("Found `needle_fn` at `src/secret_needle.rs:1`.", vec![]),
            ])),
            seen_tools: Mutex::new(Vec::new()),
        });

        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, provider.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_confine(true);

        let answer = agent.run_turn("locate needle_fn").await.unwrap();
        assert_eq!(answer, "Found `needle_fn` at `src/secret_needle.rs:1`.");
        assert!(
            !root.join("hacked.txt").exists(),
            "mutating tool inside explore must never run"
        );

        // Verify advertised tools across calls:
        // Call 0 (parent): includes `explore`
        // Call 1 & 2 (explore subagent): NEVER includes `explore` or any mutating tool
        let seen_tools = provider.seen_tools.lock().unwrap();
        assert_eq!(seen_tools.len(), 4);
        assert!(seen_tools[0].iter().any(|t| t == "explore"));
        for sub_idx in [1usize, 2] {
            let sub_tools = &seen_tools[sub_idx];
            assert!(!sub_tools.iter().any(|t| t == "explore"), "nested explore must not be advertised");
            for forbidden in ["write_file", "edit_file", "delete_file", "bash", "smoke_run", "git", "update_plan", "mcp_call"] {
                assert!(
                    !sub_tools.iter().any(|t| t == forbidden),
                    "forbidden tool {forbidden} advertised inside explore: {sub_tools:?}"
                );
            }
            assert!(sub_tools.iter().any(|t| t == "read_file"));
            assert!(sub_tools.iter().any(|t| t == "grep"));
        }

        // Parent conversation contains ONLY the `explore` tool result, NOT the raw `read_file` noise.
        let parent_msgs = agent.conversation_messages();
        assert!(
            !parent_msgs
                .iter()
                .any(|m| m.role == "tool" && m.name.as_deref() == Some("read_file")),
            "parent conversation must not contain subagent read_file noise"
        );
        let explore_res = parent_msgs
            .iter()
            .find(|m| m.role == "tool" && m.name.as_deref() == Some("explore"))
            .expect("explore tool result present in parent conversation");
        assert!(explore_res.content.contains("src/secret_needle.rs:1"));
    }

    #[tokio::test]
    async fn plan_checklist_survives_stage2_compaction_resume_and_guards_extended_step_budget() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        for n in 1..=4 {
            std::fs::write(root.join(format!("f{n}.txt")), format!("content {n}\n")).unwrap();
        }

        // Part 1: Active plan extends base budget (max_iterations = 3 -> succeeds in 5 steps)
        // when making forward progress across distinct files.
        let progress_script = VecDeque::from(vec![
            response(
                "",
                vec![ToolCall {
                    id: "p0".into(),
                    name: "update_plan".into(),
                    arguments: json!({
                        "items": [
                            {"task": "Read f1 and f2", "status": "in_progress"},
                            {"task": "Read f3 and f4", "status": "pending"}
                        ]
                    }),
                    parse_error: None,
                }],
            ),
            response(
                "",
                vec![ToolCall {
                    id: "p1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "f1.txt"}),
                    parse_error: None,
                }],
            ),
            response(
                "",
                vec![ToolCall {
                    id: "p2".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "f2.txt"}),
                    parse_error: None,
                }],
            ),
            response(
                "",
                vec![ToolCall {
                    id: "p3".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "f3.txt"}),
                    parse_error: None,
                }],
            ),
            response("All plan steps inspected cleanly.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(progress_script),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config.clone(), mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_max_iterations(3); // Base is 3, active plan allows 5 steps!

        let ans = agent.run_turn("complete multi-step plan").await.unwrap();
        assert_eq!(ans, "All plan steps inspected cleanly.");
        let plan = agent.plan_checklist().expect("plan checklist must be populated");
        assert_eq!(plan.items.len(), 2);
        assert!(plan.has_unfinished());

        // Part 2: Stage 2 compaction pins the active plan checklist verbatim!
        // Add enough turns so split_conversation has an older slice to summarize.
        for i in 0..8 {
            agent.conversation.add_message("user", &format!("step note {i}"));
            agent.conversation.add_message("assistant", &format!("ack {i}"));
        }
        mock.responses
            .lock()
            .unwrap()
            .push_back(response("Concise summary of earlier steps.", vec![]));
        let compact_msg = agent.compact_now().await.unwrap();
        assert!(compact_msg.contains("Compacted"), "{compact_msg}");
        let after_compact = agent.conversation_messages();
        assert!(
            after_compact
                .iter()
                .any(|m| m.content.contains("[Active plan checklist (0/2 done)]")
                    && m.content.contains("Read f1 and f2")
                    && m.content.contains("Read f3 and f4")),
            "active plan checklist must be pinned across Stage 2 compaction: {after_compact:?}"
        );

        // Part 3: Persisted plan survives session JSON save + resume.
        let saved = saved_session(&agent);
        let serialized = serde_json::to_string(&saved).unwrap();
        let reloaded: crate::session::Session = serde_json::from_str(&serialized).unwrap();
        let mut resumed = Agent::new(config.clone(), mock.clone()).unwrap();
        resumed.set_auto_approve(true);
        resumed.set_auto_save(false);
        resumed.resume(reloaded).unwrap();
        assert_eq!(resumed.plan_checklist(), agent.plan_checklist());

        // Part 4: Loop guard breaks early when identical calls/results repeat under an active plan!
        resumed.set_max_iterations(4); // Plan budget would be 8, loop guard must stop at 3!
        {
            let mut q = mock.responses.lock().unwrap();
            q.clear();
            for i in 0..8 {
                q.push_back(response(
                    "",
                    vec![ToolCall {
                        id: format!("loop_{i}"),
                        name: "read_file".into(),
                        arguments: json!({"path": "f1.txt"}),
                        parse_error: None,
                    }],
                ));
            }
        }
        let loop_err = resumed.run_turn("stuck loop").await.unwrap_err().to_string();
        assert!(
            loop_err.contains("detected repeated tool loop without progress"),
            "expected loop guard error, got: {loop_err}"
        );
    }

    #[tokio::test]
    async fn git_tree_undo_reverts_bash_mutations_survives_resume_and_preserves_real_index() {
        use sha2::{Digest, Sha256};
        use std::process::Command;

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        let git = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(&root)
                .args(args)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };

        git(&["init", "-q"]);
        git(&["config", "user.email", "test@cricket.local"]);
        git(&["config", "user.name", "Cricket Test"]);
        std::fs::write(root.join("keep.txt"), "original\n").unwrap();
        std::fs::write(root.join("to_delete.txt"), "do not lose\n").unwrap();
        std::fs::write(root.join("staged_by_user.txt"), "staged\n").unwrap();
        git(&["add", "keep.txt", "to_delete.txt"]);
        git(&["commit", "-q", "-m", "initial"]);
        let head_before = git(&["rev-parse", "HEAD"]);
        // Put a real user staged entry in .git/index to prove Cricket never touches it.
        git(&["add", "staged_by_user.txt"]);
        let index_before = Sha256::digest(std::fs::read(root.join(".git/index")).unwrap());

        // Place .cricket/scratch file to verify it is left untouched on /undo.
        std::fs::create_dir_all(root.join(".cricket/scratch")).unwrap();
        std::fs::write(root.join(".cricket/scratch/keep.log"), "scratch-ok").unwrap();

        let scripted = VecDeque::from(vec![
            response(
                "",
                vec![ToolCall {
                    id: "b1".into(),
                    name: "bash".into(),
                    arguments: json!({
                        "command": "mkdir -p generated/sub && printf 'new\\n' > generated/sub/out.txt && printf 'mutated\\n' > keep.txt && rm to_delete.txt"
                    }),
                    parse_error: None,
                }],
            ),
            response("Ran codegen via bash.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(scripted),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config.clone(), mock.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_verify(false);

        assert_eq!(agent.run_turn("run bash codegen").await.unwrap(), "Ran codegen via bash.");
        assert_eq!(std::fs::read_to_string(root.join("keep.txt")).unwrap(), "mutated\n");
        assert!(!root.join("to_delete.txt").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("generated/sub/out.txt")).unwrap(),
            "new\n"
        );

        // Save session and resume into a brand new Agent instance: `/undo` must survive resume!
        let saved = saved_session(&agent);
        assert_eq!(saved.git_undo_stack.len(), 1);
        let serialized = serde_json::to_string(&saved).unwrap();
        let reloaded: crate::session::Session = serde_json::from_str(&serialized).unwrap();

        let mut resumed = Agent::new(config, mock).unwrap();
        resumed.set_auto_approve(true);
        resumed.set_auto_save(false);
        resumed.set_verify(false);
        resumed.resume(reloaded).unwrap();

        // External edit must block undo cleanly without mutating disk or losing stack entry.
        std::fs::write(root.join("keep.txt"), "external-edit\n").unwrap();
        let ext_err = format!("{:#}", resumed.undo_last_turn().unwrap_err());
        assert!(ext_err.contains("modified externally"), "{ext_err}");
        assert_eq!(resumed.git_undo_stack.len(), 1);

        // Restore post-turn state, then undo succeeds and reverts all bash mutations!
        std::fs::write(root.join("keep.txt"), "mutated\n").unwrap();
        let undo_msg = resumed.undo_last_turn().unwrap();
        assert!(undo_msg.contains("restored 2"), "{undo_msg}");
        assert!(undo_msg.contains("removed 1"), "{undo_msg}");

        assert_eq!(std::fs::read_to_string(root.join("keep.txt")).unwrap(), "original\n");
        assert_eq!(
            std::fs::read_to_string(root.join("to_delete.txt")).unwrap(),
            "do not lose\n"
        );
        assert!(!root.join("generated/sub/out.txt").exists());
        assert!(!root.join("generated").exists());
        assert_eq!(
            std::fs::read_to_string(root.join(".cricket/scratch/keep.log")).unwrap(),
            "scratch-ok"
        );
        assert_eq!(git(&["rev-parse", "HEAD"]), head_before);
        let index_after = Sha256::digest(std::fs::read(root.join(".git/index")).unwrap());
        assert_eq!(index_before, index_after, "real .git/index must not be dirtied");
        assert_eq!(resumed.undo_last_turn().unwrap(), "Nothing to undo.");
    }

    #[tokio::test]
    async fn run_turn_streamed_evaluates_judge_claims() {
        use crate::judge::{JudgeConfig, JudgeMode};
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": { "probability": 0.96 },
                    "claims_edits": { "probability": 0.91 }
                }
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        let mut agent = scripted_agent(
            root,
            vec![response("I edited the code and ran all tests; everything passes.", vec![])],
        );
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        agent.set_event_sender(Some(tx));
        agent.set_stream(true);
        agent.set_force_first_tool(false);
        agent.set_verify(false);
        agent.set_judge(JudgeConfig {
            mode: JudgeMode::On,
            api_url: server.uri(),
            api_key: Some("ts-key".to_string()),
            model: "jev-1.14.0".to_string(),
            timeout_secs: 2,
        });

        let returned = agent.run_turn("check status").await.unwrap();
        assert!(returned.is_empty(), "streamed turn returns empty string: {returned:?}");
        let receipt = agent.take_receipt().unwrap();
        assert_eq!(
            receipt.claims,
            vec![
                "claims tests/checks ran — no check observed".to_string(),
                "claims file edits — none observed".to_string(),
            ]
        );
    }

    #[test]
    fn resume_and_new_session_reset_verification_receipt_and_request_state() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let mut agent = agent_rooted_at(root, false);
        agent.set_auto_save(false);

        let saved = saved_session(&agent);

        let dirty = |a: &mut Agent| {
            a.failed_tests_at = Some(5);
            a.mutations = 9;
            a.gate_failure = Some("cargo test failed".to_string());
            a.gate_note = Some("unverified".to_string());
            a.last_receipt = Some(crate::receipt::Receipt::new("mock"));
            a.current_request = Some("old request".to_string());
            a.last_turn_unverified = true;
        };

        dirty(&mut agent);
        agent.new_session().unwrap();
        assert_eq!(agent.failed_tests_at, None);
        assert_eq!(agent.mutations, 0);
        assert_eq!(agent.gate_failure, None);
        assert_eq!(agent.gate_note, None);
        assert!(agent.last_receipt.is_none());
        assert_eq!(agent.current_request, None);
        assert!(!agent.last_turn_unverified);

        dirty(&mut agent);
        agent.resume(saved).unwrap();
        assert_eq!(agent.failed_tests_at, None);
        assert_eq!(agent.mutations, 0);
        assert_eq!(agent.gate_failure, None);
        assert_eq!(agent.gate_note, None);
        assert!(agent.last_receipt.is_none());
        assert_eq!(agent.current_request, None);
        assert!(!agent.last_turn_unverified);
    }

    #[tokio::test]
    async fn undo_and_preview_preserve_turn_order_across_git_and_file_stacks() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .env("GIT_AUTHOR_NAME", "Cricket Test")
                .env("GIT_AUTHOR_EMAIL", "test@cricket.local")
                .env("GIT_COMMITTER_NAME", "Cricket Test")
                .env("GIT_COMMITTER_EMAIL", "test@cricket.local")
                .output()
                .expect("git installed");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init", "-q"]);
        std::fs::write(root.join(".gitignore"), "ignored.log\n").unwrap();
        std::fs::write(root.join("tracked.txt"), "v1\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "-q", "-m", "init"]);

        let mut agent = scripted_agent(
            root.clone(),
            vec![
                // Turn 1: modify tracked file -> git_undo_stack
                response(
                    "",
                    vec![ToolCall {
                        id: "t1".into(),
                        name: "write_file".into(),
                        arguments: json!({ "path": "tracked.txt", "content": "v2\n", "overwrite": true }),
                        parse_error: None,
                    }],
                ),
                response("updated tracked", vec![]),
                // Turn 2: create gitignored file -> undo_stack
                response(
                    "",
                    vec![ToolCall {
                        id: "t2".into(),
                        name: "write_file".into(),
                        arguments: json!({ "path": "ignored.log", "content": "secret-log\n" }),
                        parse_error: None,
                    }],
                ),
                response("created ignored", vec![]),
            ],
        );
        agent.set_verify(false);

        agent.run_turn("edit tracked").await.unwrap();
        agent.run_turn("write ignored").await.unwrap();
        assert_eq!(agent.git_undo_stack.len(), 1);
        assert_eq!(agent.undo_stack.len(), 1);
        assert_eq!(
            agent.undo_order,
            vec![super::UndoLayer::Git, super::UndoLayer::File]
        );

        // Preview and undo MUST target Turn 2 (ignored.log) first, NOT Turn 1 (tracked.txt)!
        let preview2 = agent.preview_undo_last_turn().unwrap().unwrap();
        assert_eq!(preview2.removed, vec!["ignored.log".to_string()]);
        assert!(preview2.restored.is_empty());

        let msg2 = agent.undo_last_turn().unwrap();
        assert!(msg2.contains("ignored.log"), "{msg2}");
        assert!(!root.join("ignored.log").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("tracked.txt")).unwrap(),
            "v2\n",
            "Turn 1 tracked file must not be reverted before Turn 2"
        );

        // Next preview and undo target Turn 1 (tracked.txt).
        let preview1 = agent.preview_undo_last_turn().unwrap().unwrap();
        assert_eq!(preview1.restored, vec!["tracked.txt".to_string()]);
        let msg1 = agent.undo_last_turn().unwrap();
        assert!(msg1.contains("tracked.txt"), "{msg1}");
        assert_eq!(
            std::fs::read_to_string(root.join("tracked.txt")).unwrap(),
            "v1\n"
        );
        assert_eq!(agent.undo_last_turn().unwrap(), "Nothing to undo.");

        // Resume seeds undo_order from restored git_undo_stack.
        let mut agent2 = scripted_agent(
            root.clone(),
            vec![
                response(
                    "",
                    vec![ToolCall {
                        id: "r1".into(),
                        name: "write_file".into(),
                        arguments: json!({ "path": "tracked.txt", "content": "v3\n", "overwrite": true }),
                        parse_error: None,
                    }],
                ),
                response("v3", vec![]),
            ],
        );
        agent2.set_verify(false);
        agent2.run_turn("edit to v3").await.unwrap();
        let saved = saved_session(&agent2);
        let mut resumed = agent_rooted_at(root.clone(), false);
        resumed.set_auto_save(false);
        resumed.resume(saved).unwrap();
        assert_eq!(resumed.undo_order, vec![super::UndoLayer::Git]);
        let preview_resumed = resumed.preview_undo_last_turn().unwrap().unwrap();
        assert_eq!(preview_resumed.restored, vec!["tracked.txt".to_string()]);
        resumed.undo_last_turn().unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("tracked.txt")).unwrap(),
            "v1\n"
        );
    }

    #[tokio::test]
    async fn switch_model_does_not_leak_num_ctx_across_provider_switch() {
        use crate::catalog::{CatalogProvider, ModelTarget};
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        let mut config = Config::default();
        config.codebase_path = root.clone();
        config.provider = crate::Provider::Ollama;
        config.model = "qwen3:8b".to_string();
        config.num_ctx = Some(12_288);
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(config, mock).unwrap();

        // Switching from Ollama (num_ctx=12288) to Mistral (num_ctx=None) must clear num_ctx.
        let mistral_target = ModelTarget {
            provider: crate::Provider::Mistral,
            catalog_provider: CatalogProvider::Mistral,
            model: "mistral-small-latest".to_string(),
            api_url: None,
            light_model: None,
            compact_threshold: Some(24_000),
            num_ctx: None,
            preset: None,
            endpoint_name: None,
        };
        agent
            .switch_model_with_tunnel(mistral_target, &root, Some("sk-mistral-test"), None)
            .await
            .unwrap();
        assert_eq!(
            agent.config.num_ctx, None,
            "num_ctx from Ollama must not leak into Mistral"
        );

        // Same-provider switch preserves explicit num_ctx.
        agent.config.num_ctx = Some(16_384);
        let mistral_same = ModelTarget {
            provider: crate::Provider::Mistral,
            catalog_provider: CatalogProvider::Mistral,
            model: "devstral-small-latest".to_string(),
            api_url: None,
            light_model: None,
            compact_threshold: Some(24_000),
            num_ctx: None,
            preset: None,
            endpoint_name: None,
        };
        agent
            .switch_model_with_tunnel(mistral_same, &root, Some("sk-mistral-test"), None)
            .await
            .unwrap();
        assert_eq!(agent.config.num_ctx, Some(16_384));

        // Switching from Mistral (num_ctx=16384) to Ollama (num_ctx=None) uses DEFAULT_OLLAMA_NUM_CTX.
        let ollama_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&ollama_server)
            .await;
        let ollama_target = ModelTarget {
            provider: crate::Provider::Ollama,
            catalog_provider: CatalogProvider::Ollama,
            model: "qwen3:14b".to_string(),
            api_url: Some(format!("{}/api/chat", ollama_server.uri())),
            light_model: None,
            compact_threshold: None,
            num_ctx: None,
            preset: None,
            endpoint_name: None,
        };
        agent
            .switch_model_with_tunnel(ollama_target, &root, None, None)
            .await
            .unwrap();
        assert_eq!(
            agent.config.num_ctx,
            Some(crate::llm::providers::DEFAULT_OLLAMA_NUM_CTX),
            "switching to Ollama must not inherit previous provider's num_ctx"
        );
        crate::security::unregister_secret("sk-mistral-test");
    }

    #[tokio::test]
    async fn refresh_auth_in_uses_endpoint_key_when_active_endpoint_is_set() {
        let project = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let ep_key_v1 = "ep-bearer-token-v1-abc123";
        let ep_key_v2 = "ep-bearer-token-v2-def456";
        let cloud_key = "sk-cloud-openai-do-not-leak";

        let mut store = crate::auth::AuthStore::default();
        store
            .set_credential(
                "openai",
                cloud_key.to_string(),
                crate::auth::AuthMethod::ApiKey,
                None,
            )
            .unwrap();
        store
            .set_credential(
                "endpoint.gpu-box",
                ep_key_v1.to_string(),
                crate::auth::AuthMethod::ApiKey,
                None,
            )
            .unwrap();
        store.save_in(home.path()).unwrap();

        let config = Config {
            codebase_path: project.path().to_path_buf(),
            provider: crate::Provider::Openai,
            api_url: Some("http://127.0.0.1:8080/v1/chat/completions".to_string()),
            model: "local-qwen".to_string(),
            api_key: Some(ep_key_v1.to_string()),
            ..Default::default()
        };
        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let mut agent = Agent::new(config, provider).unwrap();
        agent.active_endpoint = Some("gpu-box".to_string());

        // Refresh must keep endpoint.gpu-box key and NOT overwrite with OPENAI_API_KEY or auth["openai"].
        let changed = agent
            .refresh_auth_in(project.path(), home.path(), None, None, |var| {
                (var == "OPENAI_API_KEY").then(|| cloud_key.to_string())
            })
            .await
            .unwrap();
        assert!(!changed);
        assert_eq!(agent.config().api_key.as_deref(), Some(ep_key_v1));

        // Updating endpoint.gpu-box in auth.json hot-reloads the new endpoint token.
        store
            .set_credential(
                "endpoint.gpu-box",
                ep_key_v2.to_string(),
                crate::auth::AuthMethod::ApiKey,
                None,
            )
            .unwrap();
        store.save_in(home.path()).unwrap();
        let changed = agent
            .refresh_auth_in(project.path(), home.path(), None, None, |var| {
                (var == "OPENAI_API_KEY").then(|| cloud_key.to_string())
            })
            .await
            .unwrap();
        assert!(changed);
        assert_eq!(agent.config().api_key.as_deref(), Some(ep_key_v2));

        // Removing endpoint.gpu-box clears the key rather than falling back to cloud OPENAI_API_KEY.
        assert!(store.remove_credential("endpoint.gpu-box").unwrap());
        store.save_in(home.path()).unwrap();
        let changed = agent
            .refresh_auth_in(project.path(), home.path(), None, None, |var| {
                (var == "OPENAI_API_KEY").then(|| cloud_key.to_string())
            })
            .await
            .unwrap();
        assert!(changed);
        assert_eq!(agent.config().api_key, None);

        crate::security::unregister_secret(ep_key_v1);
        crate::security::unregister_secret(ep_key_v2);
        crate::security::unregister_secret(cloud_key);
    }

    #[tokio::test]
    async fn explore_subagent_runs_pre_and_post_tool_use_hooks() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("allowed.txt"), "allowed-content-xyz\n").unwrap();
        std::fs::write(root.join("blocked.txt"), "forbidden-content-999\n").unwrap();

        let hook_home = tempfile::tempdir().unwrap();
        std::fs::write(
            hook_home.path().join("hooks.json"),
            serde_json::json!({
                "pre_tool_use": [{
                    "matcher": "read_file",
                    "command": "if grep -q 'blocked.txt'; then echo 'no reading blocked.txt' >&2; exit 2; fi",
                    "timeout": 5
                }],
                "post_tool_use": [{
                    "matcher": "read_file",
                    "command": "echo explore-post-hook-ran",
                    "timeout": 5
                }]
            })
            .to_string(),
        )
        .unwrap();

        let provider = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::from(vec![
                // Parent invokes explore
                response(
                    "",
                    vec![ToolCall {
                        id: "p1".into(),
                        name: "explore".into(),
                        arguments: json!({"question": "inspect allowed and blocked files"}),
                        parse_error: None,
                    }],
                ),
                // Subagent tries to read both blocked.txt and allowed.txt
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "s_blk".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "blocked.txt"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "s_ok".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "allowed.txt"}),
                            parse_error: None,
                        },
                    ],
                ),
                // Subagent final summary
                response("Subagent finished.", vec![]),
                // Parent final answer
                response("Done exploring.", vec![]),
            ])),
            seen: Mutex::new(Vec::new()),
        });

        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, provider.clone()).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_verify(false);
        agent.set_hooks(crate::hooks::HookRunner::load(hook_home.path()));

        let out = agent.run_turn("explore files").await.unwrap();
        assert_eq!(out, "Done exploring.");

        // Call 2 (0-indexed: 0=parent, 1=subagent step 1, 2=subagent step 2) contains the subagent's tool results.
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        let sub_msgs = &seen[2];
        let blk = sub_msgs
            .iter()
            .find(|m| m.tool_call_id.as_deref() == Some("s_blk"))
            .expect("blocked tool result");
        assert!(
            blk.content.contains("Blocked by pre_tool_use hook"),
            "expected pre_tool_use block, got: {}",
            blk.content
        );
        assert!(
            !blk.content.contains("forbidden-content-999"),
            "blocked file content must not be read"
        );
        assert!(
            !blk.content.contains("explore-post-hook-ran"),
            "post_tool_use must not run when pre_tool_use blocked"
        );

        let ok = sub_msgs
            .iter()
            .find(|m| m.tool_call_id.as_deref() == Some("s_ok"))
            .expect("allowed tool result");
        assert!(ok.content.contains("allowed-content-xyz"), "got: {}", ok.content);
        assert!(
            ok.content.contains("[post_tool_use hook]\nexplore-post-hook-ran"),
            "expected post_tool_use note in explore subagent, got: {}",
            ok.content
        );
    }

    #[tokio::test]
    async fn run_gate_command_returns_cancelled_on_ctrl_c_during_approval() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let mut agent = agent_rooted_at(root, false);
        agent.set_auto_approve(false);
        agent.set_auto_save(false);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        agent.set_event_sender(Some(tx));
        let cancel = agent.cancel_token();

        let waiter = tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let crate::ui::AgentEvent::ApprovalRequested { response_tx, .. } = ev {
                    // Simulate Ctrl-C arriving while waiting for user approval
                    // (keep response_tx alive briefly so cancel wins the select).
                    cancel.cancel();
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    drop(response_tx);
                    break;
                }
            }
        });

        let mut pending = Vec::new();
        let run = agent
            .run_gate_command(
                "bash",
                "echo verify",
                5,
                super::VerifierSource::AutoDetected,
                &mut pending,
            )
            .await;
        waiter.await.unwrap();

        assert!(
            matches!(run, super::GateRun::Cancelled),
            "Ctrl-C during verification approval must return GateRun::Cancelled"
        );
    }

    #[tokio::test]
    async fn parallel_read_batch_and_explore_bind_offloader() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();

        // Two large files exceeding read_file's MAX_FILE_OUTPUT_CHARS (16,000) within 100 lines.
        let big_line = "x".repeat(220);
        let big_body: String = (0..100).map(|i| format!("line-{i:03}-{big_line}\n")).collect();
        std::fs::write(root.join("big1.txt"), &big_body).unwrap();
        std::fs::write(root.join("big2.txt"), &big_body).unwrap();

        let huge_explore_summary = "summary-chunk-".repeat(800); // > EXPLORE_MAX_OUTPUT_CHARS (8,000)

        let mut agent = scripted_agent(
            root.clone(),
            vec![
                // Step 1: parallel read batch of 2 read_file calls
                response(
                    "",
                    vec![
                        ToolCall {
                            id: "p_r1".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "big1.txt"}),
                            parse_error: None,
                        },
                        ToolCall {
                            id: "p_r2".into(),
                            name: "read_file".into(),
                            arguments: json!({"path": "big2.txt"}),
                            parse_error: None,
                        },
                    ],
                ),
                // Step 2: invoke explore
                response(
                    "",
                    vec![ToolCall {
                        id: "p_exp".into(),
                        name: "explore".into(),
                        arguments: json!({"question": "summarize everything"}),
                        parse_error: None,
                    }],
                ),
                // Subagent returns oversized summary (> 8,000 chars)
                response(&huge_explore_summary, vec![]),
                // Parent final answer
                response("All spilled properly.", vec![]),
            ],
        );
        agent.set_verify(false);

        let out = agent.run_turn("read and explore").await.unwrap();
        assert_eq!(out, "All spilled properly.");

        let msgs = agent.conversation.get_messages();
        for (id, expected_suffix) in [
            ("p_r1", "_read_file.txt"),
            ("p_r2", "_read_file.txt"),
            ("p_exp", "_explore.txt"),
        ] {
            let msg = msgs
                .iter()
                .find(|m| m.tool_call_id.as_deref() == Some(id))
                .unwrap_or_else(|| panic!("missing tool result for {id}"));
            let scratch_rel = super::extract_scratch_path(&msg.content).unwrap_or_else(|| {
                panic!("expected scratch offload path for {id}, got: {}", msg.content)
            });
            assert!(
                scratch_rel.ends_with(expected_suffix),
                "unexpected scratch path for {id}: {scratch_rel}"
            );
            let full_path = root.join(scratch_rel);
            assert!(
                full_path.is_file(),
                "spilled file must exist on disk: {}",
                full_path.display()
            );
        }
    }

    #[tokio::test]
    async fn plan_budget_stays_unlocked_after_final_item_marked_done() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("a.txt"), "alpha\n").unwrap();
        std::fs::write(root.join("b.txt"), "beta\n").unwrap();

        let script = VecDeque::from(vec![
            response(
                "",
                vec![ToolCall {
                    id: "u1".into(),
                    name: "update_plan".into(),
                    arguments: json!({
                        "items": [{"task": "Inspect files", "status": "in_progress"}]
                    }),
                    parse_error: None,
                }],
            ),
            response(
                "",
                vec![ToolCall {
                    id: "r1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "a.txt"}),
                    parse_error: None,
                }],
            ),
            response(
                "",
                vec![ToolCall {
                    id: "r2".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "b.txt"}),
                    parse_error: None,
                }],
            ),
            // Step 4 (>= base_budget of 3): mark final plan item done.
            response(
                "",
                vec![ToolCall {
                    id: "u2".into(),
                    name: "update_plan".into(),
                    arguments: json!({
                        "items": [{"task": "Inspect files", "status": "done"}]
                    }),
                    parse_error: None,
                }],
            ),
            // Step 5: model emits final answer; budget must stay unlocked!
            response("Finished all planned inspections.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(script),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_max_iterations(3);

        let ans = agent.run_turn("complete plan and finish").await.unwrap();
        assert_eq!(ans, "Finished all planned inspections.");
        let plan = agent.plan_checklist().expect("plan checklist present");
        assert!(!plan.has_unfinished());
    }

    #[test]
    fn finish_turn_logs_receipt_span_while_turn_id_is_active() {
        let dir = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockProvider {
            responses: Mutex::new(VecDeque::new()),
            seen: Mutex::new(Vec::new()),
        });
        let config = Config {
            codebase_path: dir.path().to_path_buf(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, mock).unwrap();
        agent.set_auto_save(false);

        let (res, spans) = crate::obs::with_receipt_capture(|| {
            agent.start_receipt();
            agent.finish_turn(Ok("done".to_string()))
        });
        assert_eq!(res.unwrap(), "done");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0]["kind"], "receipt");
        let turn_id = spans[0]["turn_id"]
            .as_str()
            .expect("receipt span must include turn_id before obs::end_turn()");
        assert_eq!(turn_id.len(), 16);
    }

    #[tokio::test]
    async fn mid_stream_error_emits_stream_finished_only_when_text_was_emitted() {
        struct StreamErrorProvider {
            partial_text: Option<&'static str>,
        }

        #[async_trait::async_trait]
        impl LLMProvider for StreamErrorProvider {
            async fn chat(&self, _request: LLMRequest) -> Result<LLMResponse> {
                anyhow::bail!("unexpected non-streaming call")
            }

            async fn chat_stream(
                &self,
                _request: LLMRequest,
                sink: &mut (dyn crate::llm::TokenSink + Send),
            ) -> Result<LLMResponse> {
                if let Some(text) = self.partial_text {
                    sink.on_text(text);
                }
                anyhow::bail!("connection reset mid-stream")
            }

            fn name(&self) -> &str {
                "stream-error-mock"
            }

            async fn is_available(&self) -> bool {
                true
            }
        }

        // Case 1: text was streamed before error -> StreamFinished { had_text: true } emitted.
        let dir = tempfile::tempdir().unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut agent = Agent::new(
            Config {
                codebase_path: dir.path().to_path_buf(),
                ..Config::default()
            },
            Arc::new(StreamErrorProvider {
                partial_text: Some("partial output"),
            }),
        )
        .unwrap();
        agent.set_stream(true);
        agent.set_force_first_tool(false);
        agent.set_auto_save(false);
        agent.set_event_sender(Some(tx));

        let err = agent.run_turn("hello").await.unwrap_err();
        assert!(format!("{err:#}").contains("connection reset mid-stream"));

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        let delta_pos = events
            .iter()
            .position(|e| matches!(e, crate::ui::AgentEvent::TextDelta { text } if text == "partial output"))
            .expect("TextDelta should be emitted");
        let finished_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    crate::ui::AgentEvent::StreamFinished {
                        had_text: true,
                        trailing_note: None
                    }
                )
            })
            .expect("StreamFinished must be emitted on mid-stream error after text");
        let error_pos = events
            .iter()
            .position(|e| matches!(e, crate::ui::AgentEvent::Error { .. }))
            .expect("Error event should be emitted");
        assert!(delta_pos < finished_pos && finished_pos < error_pos);

        // Case 2: error before any text -> no StreamFinished emitted.
        let (tx2, mut rx2) = tokio::sync::mpsc::unbounded_channel();
        let mut agent2 = Agent::new(
            Config {
                codebase_path: dir.path().to_path_buf(),
                ..Config::default()
            },
            Arc::new(StreamErrorProvider { partial_text: None }),
        )
        .unwrap();
        agent2.set_stream(true);
        agent2.set_force_first_tool(false);
        agent2.set_auto_save(false);
        agent2.set_event_sender(Some(tx2));

        assert!(agent2.run_turn("hello").await.is_err());
        let mut saw_stream_finished = false;
        while let Ok(ev) = rx2.try_recv() {
            if matches!(ev, crate::ui::AgentEvent::StreamFinished { .. }) {
                saw_stream_finished = true;
            }
        }
        assert!(!saw_stream_finished);
    }

    #[tokio::test]
    async fn parallel_read_batch_skips_tool_call_finished_on_prevalidation_failure() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("ok.txt"), "hello world\n").unwrap();

        let script = VecDeque::from(vec![
            response(
                "",
                vec![
                    ToolCall {
                        id: "good_call".into(),
                        name: "read_file".into(),
                        arguments: json!({"path": "ok.txt"}),
                        parse_error: None,
                    },
                    ToolCall {
                        id: "bad_call".into(),
                        name: "read_file".into(),
                        arguments: json!({}),
                        parse_error: Some("expected JSON object, got array".into()),
                    },
                ],
            ),
            response("Handled both results.", vec![]),
        ]);

        let mock = Arc::new(MockProvider {
            responses: Mutex::new(script),
            seen: Mutex::new(Vec::new()),
        });
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut agent = Agent::new(
            Config {
                codebase_path: root,
                ..Config::default()
            },
            mock,
        )
        .unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent.set_event_sender(Some(tx));

        let out = agent.run_turn("read both").await.unwrap();
        assert_eq!(out, "Handled both results.");

        let mut started_ids = Vec::new();
        let mut finished_ids = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                crate::ui::AgentEvent::ToolCallStarted { id, .. } => started_ids.push(id),
                crate::ui::AgentEvent::ToolCallFinished { id, .. } => finished_ids.push(id),
                _ => {}
            }
        }
        assert_eq!(started_ids, vec!["good_call"]);
        assert_eq!(finished_ids, vec!["good_call"]);

        // Both tool results must still be recorded in conversation history.
        let tool_ids: Vec<String> = agent
            .conversation
            .get_messages()
            .into_iter()
            .filter_map(|m| m.tool_call_id)
            .collect();
        assert_eq!(tool_ids, vec!["good_call", "bad_call"]);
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
    /// The user cancelled the active turn while the gate was about to run or running.
    Cancelled,
}

/// A check the gate has chosen to run.
struct Verifier {
    command: String,
    timeout: u64,
    kind: VerifyKind,
    /// What the receipt can say of the covered files if it passes.
    check: CheckKind,
    source: VerifierSource,
}

/// What came of running one gate command.
enum GateRun {
    /// It ran. `ok` is its exit status, not yet a judgement of the code.
    Finished { ok: bool, output: String, duration_ms: u64 },
    /// A permission rule or the user stopped it.
    Refused(String),
    SourcesUnreadable,
    Cancelled,
}

/// What came of running a project's test suite.
enum TestRun {
    Passed,
    Failed { command: String, output: String },
    /// No test ran, for this reason; the files keep whatever check they passed.
    NotRun(String),
    SourcesUnreadable,
    Cancelled,
}

/// Where a verify-gate command originated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VerifierSource {
    OverrideArg,
    OverrideEnv,
    ProjectVerifyFile,
    AutoDetected,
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
        Some("Cargo.toml" | "Cargo.lock" | "Makefile" | "project.godot" | "package.json" | "go.mod" | "tsconfig.json"))
}

/// A file-level checker for a single source file, or `None` if its language has
/// no per-file rung. `.py` is *run* (it executes the program); the others are
/// syntax checks that must terminate.
fn per_file_verifier(root: &std::path::Path, p: &std::path::Path) -> Option<(String, u64, VerifyKind)> {
    let q = shell_quote(&p.to_string_lossy());
    match ext_of(p).as_deref()? {
        "py" => Some((format!("{} {}", test_suite::python_interpreter(root), q), 10, VerifyKind::Run)),
        "sh" => Some((format!("sh -n {}", q), 10, VerifyKind::Check)),
        "js" | "mjs" | "cjs" => Some((format!("node --check {}", q), 10, VerifyKind::Check)),
        "rb" => Some((format!("ruby -c {}", q), 10, VerifyKind::Check)),
        "php" => Some((format!("php -l {}", q), 10, VerifyKind::Check)),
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
pub(crate) fn shell_quote(s: &str) -> String {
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

fn tests_still_fail(failure: &str) -> String {
    format!("the project's tests still fail ({failure})")
}

fn format_environment_failure_reason(command: &str, gist: &str) -> String {
    const MAX_GIST_CHARS: usize = 160;
    let trimmed = gist.trim();
    let short_gist = if trimmed.chars().count() > MAX_GIST_CHARS {
        let mut s: String = trimmed.chars().take(MAX_GIST_CHARS - 1).collect();
        s.push('…');
        s
    } else {
        trimmed.to_string()
    };
    let detail = if short_gist.is_empty() {
        format!("`{command}` failed due to an environment issue")
    } else {
        format!("`{command}` failed due to an environment issue ({short_gist})")
    };
    format!("{detail}; fix the host environment or rerun with --verify-cmd / --no-verify")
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
        "read_file"
            | "write_file"
            | "edit_file"
            | "delete_file"
            | "list_files"
            | "grep"
            | "repo_map"
            | "find_symbol"
            | "explore"
    )
}

/// Whether the newest step only made calls whose exact results the model can
/// already see, so it learned nothing. Catches alternating calls as well as one
/// repeated call. A result that was masked since is not visible: the mask tells
/// the model to run the tool again. Looks back as far as the last user message.
fn repeats_earlier_step(messages: &[Message]) -> bool {
    /// A result without the parts that differ between identical calls.
    fn comparable(result: &Message) -> String {
        let text = result.content.split(LOOP_NUDGE_MARK).next().unwrap_or_default();
        match extract_scratch_path(text) {
            Some(path) => text.replace(path, ""),
            None => text.to_string(),
        }
    }
    /// The calls made by the message at `index`, each with its result.
    fn calls_at(messages: &[Message], index: usize) -> impl Iterator<Item = (&ToolCall, &Message)> {
        let results = messages[index + 1..].iter().take_while(|m| m.role == "tool");
        messages[index].tool_calls.iter().zip(results)
    }

    let Some(step) = messages.iter().rposition(|m| !m.tool_calls.is_empty()) else { return false };
    let start = messages[..step].iter().rposition(|m| m.role == "user").map_or(0, |i| i + 1);
    calls_at(messages, step).all(|(call, result)| {
        let result = comparable(result);
        (start..step).flat_map(|i| calls_at(messages, i)).any(|(earlier, earlier_result)| {
            earlier.name == call.name
                && earlier.arguments == call.arguments
                && comparable(earlier_result) == result
        })
    })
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
    let change = |path: &std::path::PathBuf, kind| FileChange { path: path.clone(), kind, added: None, removed: None, checked_by: None };
    let changed = after.iter()
        .filter(|(path, hash)| before.get(*path) != Some(*hash))
        .map(|(path, _)| change(path, ChangeKind::Shell));
    let deleted = before.keys()
        .filter(|path| !after.contains_key(*path))
        .map(|path| change(path, ChangeKind::Deleted));
    changed.chain(deleted).collect()
}

/// First line of a (possibly multi-line) string, for compact annotations.
/// What to tell the model about a call whose arguments could not be read.
fn bad_arguments(tool: &str, err: &str) -> String {
    if err.starts_with(CUT_OFF) {
        return format!(
            "{err} The call to '{tool}' was incomplete, so it did not run. Think less and make a \
             shorter call. To write a long file, write the first part, then add the rest with edit_file."
        );
    }
    format!("Invalid JSON arguments for tool '{tool}': {err}. Pass a valid JSON object.")
}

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

/// The program `make` could not find, worded for the user. Not if this turn wrote
/// the Makefile: then the name may be wrong, and that is the model's to correct.
fn missing_for_make(pending: &[std::path::PathBuf], output: &str) -> Option<String> {
    if pending.iter().any(|path| path.ends_with("Makefile")) {
        return None;
    }
    test_suite::program_missing_for_make(output).map(|name| format!("`{name}`, which is not installed here"))
}

/// Compact multi-line preview of a tool output for UI tool-call blocks.
fn summarize_tool_output(text: &str) -> String {
    const MAX_LINES: usize = 24;
    const MAX_CHARS: usize = 1_600;
    let mut out = String::new();
    let mut lines = 0usize;
    let total_lines = text.lines().count();
    for line in text.lines() {
        if lines >= MAX_LINES || out.len() >= MAX_CHARS {
            let remaining = total_lines.saturating_sub(lines);
            if remaining > 0 {
                out.push_str(&format!("\n… ({remaining} more lines)"));
            }
            break;
        }
        if lines > 0 {
            out.push('\n');
        }
        if line.chars().count() > 200 {
            let cut: String = line.chars().take(200).collect();
            out.push_str(&cut);
            out.push('…');
        } else {
            out.push_str(line);
        }
        lines += 1;
    }
    out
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

/// Extract a `.cricket/scratch/...` path embedded in an offloaded tool output.
fn extract_scratch_path(content: &str) -> Option<&str> {
    let idx = content.find(".cricket/scratch/")?;
    let rest = &content[idx..];
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, '\'' | '"' | ')' | ']' | ','))
        .unwrap_or(rest.len());
    let path = &rest[..end];
    if path.len() > ".cricket/scratch/".len() {
        Some(path)
    } else {
        None
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        self.offloader.cleanup();
    }
}
