//! Event-driven Agent I/O (`AgentEvent`), approval channel types, and the
//! classic plain-text CLI frontend (`PlainFrontend`).
//!
//! `Agent` emits typed [`AgentEvent`] values over an async channel and requests
//! destructive/verifier approvals over a `tokio::sync::oneshot` channel instead
//! of writing directly to `stdout` or blocking on `stdin().read_line()`.
//!
//! - [`PlainFrontend`] handles `-c`, non-TTY pipes, `--no-tui`, `--receipt json`,
//!   and `evals/runner.py` with identical plain-text streaming, `[y/N/a/e]`
//!   approval prompts, and receipts.
//! - The full-screen `ratatui` TUI (`crate::tui`) consumes the exact same
//!   [`AgentEvent`] stream asynchronously.

use std::io::{self, BufRead, IsTerminal, Write};
use tokio::sync::{mpsc, oneshot};

use crate::llm::TokenSink;
use crate::receipt::Receipt;

/// Async channel sender attached to an [`crate::agent::Agent`].
pub type EventSender = mpsc::UnboundedSender<AgentEvent>;

/// Async channel receiver consumed by a frontend ([`PlainFrontend`] or TUI).
pub type EventReceiver = mpsc::UnboundedReceiver<AgentEvent>;

/// Create a new unbounded `(EventSender, EventReceiver)` pair.
pub fn event_channel() -> (EventSender, EventReceiver) {
    mpsc::unbounded_channel()
}

/// User decision answering an [`AgentEvent::ApprovalRequested`] prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalDecision {
    /// Allow this single tool call.
    ApproveOnce,
    /// Allow all destructive tool calls for the remainder of the session.
    ApproveAllSession,
    /// Allow file-editing tool calls for the remainder of the session.
    ApproveEditsSession,
    /// Deny the tool call without feedback.
    Deny,
    /// Deny the tool call and return user edit/feedback instructions to the model.
    DenyWithFeedback(String),
}

/// Which compaction stage fired during a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionStage {
    ObservationMasking,
    Summarization,
}

/// Live verification-gate status for telemetry and status displays.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum VerifyGateStatus {
    Off,
    #[default]
    Idle,
    Verified,
    Pending(usize),
    Failed(String),
}

impl VerifyGateStatus {
    pub fn short_label(&self) -> String {
        match self {
            VerifyGateStatus::Off => "off".to_string(),
            VerifyGateStatus::Idle => "idle".to_string(),
            VerifyGateStatus::Verified => "verified".to_string(),
            VerifyGateStatus::Pending(n) => format!("{n} pending"),
            VerifyGateStatus::Failed(_) => "failed".to_string(),
        }
    }
}

/// Point-in-time session telemetry emitted by [`crate::agent::Agent`] for the
/// live TUI footer and observers.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetrySnapshot {
    pub model: String,
    pub provider: String,
    pub session_id: String,
    pub context_tokens: usize,
    pub compact_threshold: usize,
    pub context_window: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit_rate: Option<f64>,
    /// Most recent observed generation throughput in output tokens/second.
    pub tokens_per_sec: Option<f64>,
    /// Cumulative estimated session cost in USD (`Some(0.0)` for local models,
    /// `None` for unknown hosted model pricing).
    pub estimated_cost_usd: Option<f64>,
    pub is_local: bool,
    pub plan_mode: bool,
    pub confined: bool,
    pub sandboxed: bool,
    pub shell_enabled: bool,
    pub verify_status: VerifyGateStatus,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            model: "mistral-small-latest".to_string(),
            provider: "Mistral".to_string(),
            session_id: String::new(),
            context_tokens: 0,
            compact_threshold: 6_000,
            context_window: 128_000,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            cache_hit_rate: None,
            tokens_per_sec: None,
            estimated_cost_usd: None,
            is_local: false,
            plan_mode: false,
            confined: false,
            sandboxed: false,
            shell_enabled: true,
            verify_status: VerifyGateStatus::Idle,
        }
    }
}

impl TelemetrySnapshot {
    /// Context usage percentage against the active context window (or
    /// `compact_threshold` when context window is unknown).
    pub fn context_usage_percent(&self) -> usize {
        let denom = if self.context_window > 0 {
            self.context_window
        } else {
            self.compact_threshold.max(1)
        };
        ((self.context_tokens.saturating_mul(100)) / denom).min(100)
    }
}

/// Typed asynchronous events emitted by [`crate::agent::Agent`].
#[derive(Debug)]
pub enum AgentEvent {
    TurnStarted {
        input: String,
    },
    Reprompted {
        rewritten: String,
    },
    ReasoningDelta {
        text: String,
    },
    TextDelta {
        text: String,
    },
    /// Non-streamed assistant response (either interim pre-tool text or a final
    /// non-streamed answer).
    AssistantMessage {
        text: String,
        interim: bool,
    },
    /// Marks the end of a live streaming LLM response.
    StreamFinished {
        had_text: bool,
        trailing_note: Option<String>,
    },
    ToolCallStarted {
        id: String,
        name: String,
        args_summary: String,
    },
    ToolCallFinished {
        id: String,
        name: String,
        ok: bool,
        duration_ms: u64,
        output_preview: String,
    },
    ApprovalRequested {
        header: String,
        tool_name: String,
        args_summary: String,
        /// Plain uncolored diff/command preview (for TUI and non-TTY output).
        preview: Option<String>,
        /// Optional ANSI-colored preview (for TTY plain-text output).
        colored_preview: Option<String>,
        session_choices: bool,
        response_tx: oneshot::Sender<ApprovalDecision>,
    },
    #[allow(dead_code)]
    StatusNotice {
        message: String,
    },
    #[allow(dead_code)]
    Warning {
        message: String,
    },
    CompactionEvent {
        stage: CompactionStage,
        count: usize,
        detail: String,
    },
    ReceiptReady {
        receipt: Receipt,
    },
    TelemetryUpdated(TelemetrySnapshot),
    TurnFinished {
        succeeded: bool,
        unverified: bool,
    },
    Error {
        message: String,
    },
}

/// [`TokenSink`] that forwards streamed text and reasoning chunks into an
/// [`EventSender`] channel without touching stdout directly.
pub struct ChannelTokenSink {
    tx: EventSender,
    had_text: bool,
    had_reasoning: bool,
}

impl ChannelTokenSink {
    pub fn new(tx: EventSender) -> Self {
        Self {
            tx,
            had_text: false,
            had_reasoning: false,
        }
    }

    pub fn had_text(&self) -> bool {
        self.had_text
    }

    pub fn had_reasoning(&self) -> bool {
        self.had_reasoning
    }
}

impl TokenSink for ChannelTokenSink {
    fn on_text(&mut self, delta: &str) {
        if !delta.is_empty() {
            self.had_text = true;
            let _ = self.tx.send(AgentEvent::TextDelta {
                text: delta.to_string(),
            });
        }
    }

    fn on_reasoning(&mut self, delta: &str) {
        if !delta.is_empty() {
            self.had_reasoning = true;
            let _ = self.tx.send(AgentEvent::ReasoningDelta {
                text: delta.to_string(),
            });
        }
    }
}

/// Fallback [`TokenSink`] used when an [`crate::agent::Agent`] is invoked
/// directly without an attached async event receiver (e.g., standalone unit
/// tests). Delegates strictly through `ui.rs` so `agent.rs` has no stdio I/O.
pub struct PlainTokenSink {
    had_text: bool,
}

impl PlainTokenSink {
    pub fn new() -> Self {
        Self { had_text: false }
    }

    pub fn had_text(&self) -> bool {
        self.had_text
    }
}

impl TokenSink for PlainTokenSink {
    fn on_text(&mut self, delta: &str) {
        if !delta.is_empty() {
            self.had_text = true;
            print!("{delta}");
            let _ = io::stdout().flush();
        }
    }
}

/// Parse a line typed at the plain-text approval prompt (`[y/N/a/e]`).
pub fn parse_plain_approval_line(line: &str, session_choices: bool) -> ApprovalDecision {
    match line.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => ApprovalDecision::ApproveOnce,
        "a" | "all" if session_choices => ApprovalDecision::ApproveAllSession,
        "e" | "edits" if session_choices => ApprovalDecision::ApproveEditsSession,
        _ => ApprovalDecision::Deny,
    }
}

/// Classic plain-text frontend consuming [`AgentEvent`]s for `-c`, non-TTY
/// pipes, `--no-tui`, `--receipt json`, and `evals/runner.py`.
pub struct PlainFrontend<W: Write, R: BufRead> {
    out: W,
    input: R,
    use_color: bool,
}

impl<W: Write, R: BufRead> PlainFrontend<W, R> {
    pub fn new(out: W, input: R, use_color: bool) -> Self {
        Self {
            out,
            input,
            use_color,
        }
    }

    /// Process a single [`AgentEvent`] synchronously against `out` and `input`.
    pub fn handle_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::Reprompted { rewritten } => {
                let _ = writeln!(self.out, "\n── reprompt ──────────────────────────────");
                let _ = writeln!(self.out, "{rewritten}");
                let _ = writeln!(self.out, "──────────────────────────────────────────\n");
                let _ = self.out.flush();
            }
            AgentEvent::TextDelta { text } => {
                let _ = write!(self.out, "{text}");
                let _ = self.out.flush();
            }
            AgentEvent::StreamFinished {
                had_text,
                trailing_note,
            } => {
                match trailing_note {
                    Some(note) => {
                        let _ = writeln!(self.out, "\n{note}");
                    }
                    None if had_text => {
                        let _ = writeln!(self.out);
                    }
                    None => {}
                }
                let _ = self.out.flush();
            }
            AgentEvent::AssistantMessage { text, interim } => {
                // Non-streamed final answers are returned by `Agent::execute_command`
                // and printed by the caller; print only interim pre-tool text here
                // to preserve exact existing plain-text CLI behavior.
                if interim && !text.trim().is_empty() {
                    let _ = writeln!(self.out, "{text}");
                    let _ = self.out.flush();
                }
            }
            AgentEvent::ApprovalRequested {
                header,
                tool_name,
                args_summary,
                preview,
                colored_preview,
                session_choices,
                response_tx,
            } => {
                let shown_preview = if self.use_color {
                    colored_preview.or(preview)
                } else {
                    preview
                };
                let decision = Self::prompt_approval_io(
                    &mut self.out,
                    &mut self.input,
                    &header,
                    &tool_name,
                    &args_summary,
                    shown_preview.as_deref(),
                    session_choices,
                );
                let _ = response_tx.send(decision);
            }
            // Informational / TUI-only events produce no extra stdout noise in
            // plain mode, preserving `-c`, pipe, and eval-runner contracts.
            AgentEvent::TurnStarted { .. }
            | AgentEvent::ReasoningDelta { .. }
            | AgentEvent::ToolCallStarted { .. }
            | AgentEvent::ToolCallFinished { .. }
            | AgentEvent::StatusNotice { .. }
            | AgentEvent::Warning { .. }
            | AgentEvent::CompactionEvent { .. }
            | AgentEvent::ReceiptReady { .. }
            | AgentEvent::TelemetryUpdated(_)
            | AgentEvent::TurnFinished { .. }
            | AgentEvent::Error { .. } => {}
        }
    }

    fn prompt_approval_io(
        out: &mut W,
        input: &mut R,
        header: &str,
        tool_name: &str,
        args_summary: &str,
        preview: Option<&str>,
        session_choices: bool,
    ) -> ApprovalDecision {
        write_approval_prompt(out, header, tool_name, args_summary, preview, session_choices);

        let mut line = String::new();
        if input.read_line(&mut line).is_err() {
            return ApprovalDecision::Deny;
        }
        parse_plain_approval_line(&line, session_choices)
    }

    /// Consume all events until the channel closes.
    #[cfg(test)]
    pub async fn run_until_closed(&mut self, mut rx: EventReceiver) {
        while let Some(event) = rx.recv().await {
            self.handle_event(event);
        }
    }
}

/// Outcome of polling a file descriptor for readability until cancelled.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StdinWait {
    Ready,
    Cancelled,
}

/// Outcome of reading a line from stdin with cancellation support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ReadLineOutcome {
    Line(String),
    Eof,
    Cancelled,
}

/// Poll `fd` in short (50 ms) intervals until readable/EOF or `is_cancelled()`
/// returns `true`.
#[cfg(unix)]
pub(crate) fn wait_fd_readable_until_cancelled(
    fd: std::os::fd::RawFd,
    mut is_cancelled: impl FnMut() -> bool,
) -> io::Result<StdinWait> {
    #[repr(C)]
    struct PollFd {
        fd: std::ffi::c_int,
        events: std::ffi::c_short,
        revents: std::ffi::c_short,
    }

    #[cfg(target_os = "linux")]
    type Nfds = std::ffi::c_ulong;
    #[cfg(not(target_os = "linux"))]
    type Nfds = std::ffi::c_uint;

    extern "C" {
        fn poll(fds: *mut PollFd, nfds: Nfds, timeout: std::ffi::c_int) -> std::ffi::c_int;
    }

    const POLLIN: std::ffi::c_short = 0x0001;
    const POLLERR: std::ffi::c_short = 0x0008;
    const POLLHUP: std::ffi::c_short = 0x0010;
    const POLLNVAL: std::ffi::c_short = 0x0020;
    const POLL_TIMEOUT_MS: std::ffi::c_int = 50;

    loop {
        if is_cancelled() {
            return Ok(StdinWait::Cancelled);
        }
        let mut pfd = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        // Safety: valid single-element PollFd pointer with nfds = 1.
        let rc = unsafe { poll(&mut pfd, 1, POLL_TIMEOUT_MS) };
        if rc > 0 {
            if (pfd.revents & POLLNVAL) != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "input file descriptor is invalid",
                ));
            }
            if (pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0 {
                return Ok(StdinWait::Ready);
            }
        } else if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
}

/// Read one line from `reader` backed by Unix `fd`, polling `fd` first so the
/// call exits promptly when `is_cancelled()` becomes `true`.
#[cfg(unix)]
pub(crate) fn read_fd_line_cancellable<R: BufRead>(
    fd: std::os::fd::RawFd,
    reader: &mut R,
    mut is_cancelled: impl FnMut() -> bool,
) -> io::Result<ReadLineOutcome> {
    match wait_fd_readable_until_cancelled(fd, &mut is_cancelled)? {
        StdinWait::Cancelled => Ok(ReadLineOutcome::Cancelled),
        StdinWait::Ready => {
            if is_cancelled() {
                return Ok(ReadLineOutcome::Cancelled);
            }
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                Ok(ReadLineOutcome::Eof)
            } else {
                Ok(ReadLineOutcome::Line(line))
            }
        }
    }
}

/// Blocking stdin line read that checks `is_cancelled()` via `poll(2)` on Unix
/// before calling `read_line()`, avoiding orphaned blocking stdin threads.
pub(crate) fn read_stdin_line_blocking_cancellable(
    is_cancelled: impl FnMut() -> bool,
) -> io::Result<ReadLineOutcome> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let stdin = io::stdin();
        let fd = stdin.as_raw_fd();
        let mut locked = stdin.lock();
        read_fd_line_cancellable(fd, &mut locked, is_cancelled)
    }
    #[cfg(not(unix))]
    {
        let mut is_cancelled = is_cancelled;
        if is_cancelled() {
            return Ok(ReadLineOutcome::Cancelled);
        }
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            Ok(ReadLineOutcome::Eof)
        } else {
            Ok(ReadLineOutcome::Line(line))
        }
    }
}

async fn run_cancellable_blocking_read<F, B>(
    ctrl_c: F,
    blocking_read: B,
) -> io::Result<ReadLineOutcome>
where
    F: std::future::Future<Output = io::Result<()>>,
    B: FnOnce(std::sync::Arc<std::sync::atomic::AtomicBool>) -> io::Result<ReadLineOutcome>
        + Send
        + 'static,
{
    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag_reader = cancel_flag.clone();
    let mut read_handle = tokio::task::spawn_blocking(move || blocking_read(flag_reader));

    let ctrl_c_wait = async {
        if ctrl_c.await.is_err() {
            std::future::pending::<()>().await;
        }
    };

    tokio::select! {
        biased;
        () = ctrl_c_wait => {
            cancel_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(250),
                &mut read_handle,
            )
            .await;
            Ok(ReadLineOutcome::Cancelled)
        }
        res = &mut read_handle => match res {
            Ok(io_res) => io_res,
            Err(e) => Err(io::Error::other(format!("stdin reader panicked: {e}"))),
        },
    }
}

/// Read a line from stdin asynchronously, cancelling cleanly when `ctrl_c`
/// resolves so Tokio's installed `SIGINT` handler never leaves synchronous
/// prompts uninterruptible or racing with `rustyline`.
pub(crate) async fn read_stdin_line_cancellable<F>(ctrl_c: F) -> io::Result<ReadLineOutcome>
where
    F: std::future::Future<Output = io::Result<()>>,
{
    run_cancellable_blocking_read(ctrl_c, |flag| {
        read_stdin_line_blocking_cancellable(|| flag.load(std::sync::atomic::Ordering::SeqCst))
    })
    .await
}

impl PlainFrontend<io::Stdout, io::BufReader<io::Stdin>> {
    /// Spawn an async task consuming `rx` onto real `stdout`/`stdin`, running
    /// blocking approval reads on Tokio's blocking thread pool so the runtime
    /// remains responsive to cancellation.
    pub fn spawn_stdio(mut rx: EventReceiver) -> tokio::task::JoinHandle<()> {
        let use_color = io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
        tokio::spawn(async move {
            while let Some(event) = rx.recv().await {
                match event {
                    AgentEvent::ApprovalRequested {
                        header,
                        tool_name,
                        args_summary,
                        preview,
                        colored_preview,
                        session_choices,
                        response_tx,
                    } => {
                        if response_tx.is_closed() {
                            continue;
                        }
                        let shown = if use_color {
                            colored_preview.or(preview)
                        } else {
                            preview
                        };
                        let _ = tokio::task::spawn_blocking(move || {
                            if let Some(decision) = prompt_approval_stdio_cancellable(
                                &header,
                                &tool_name,
                                &args_summary,
                                shown.as_deref(),
                                session_choices,
                                || response_tx.is_closed(),
                            ) {
                                let _ = response_tx.send(decision);
                            }
                        })
                        .await;
                    }
                    other => {
                        handle_non_approval_event_stdout(other);
                    }
                }
            }
        })
    }

    /// Synchronous fallback for standalone `Agent` callers that did not attach
    /// an async event channel.
    pub fn handle_event_stdio_sync(event: AgentEvent) {
        match event {
            AgentEvent::ApprovalRequested {
                header,
                tool_name,
                args_summary,
                preview,
                colored_preview,
                session_choices,
                response_tx,
            } => {
                if response_tx.is_closed() {
                    return;
                }
                let use_color =
                    io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
                let shown = if use_color {
                    colored_preview.or(preview)
                } else {
                    preview
                };
                if let Some(decision) = prompt_approval_stdio_cancellable(
                    &header,
                    &tool_name,
                    &args_summary,
                    shown.as_deref(),
                    session_choices,
                    || response_tx.is_closed(),
                ) {
                    let _ = response_tx.send(decision);
                }
            }
            other => handle_non_approval_event_stdout(other),
        }
    }

    /// Async stdio approval fallback when `Agent` has no attached event channel.
    pub async fn prompt_approval_stdio_async(
        header: String,
        tool_name: String,
        args_summary: String,
        preview: Option<String>,
        colored_preview: Option<String>,
        session_choices: bool,
        cancel: crate::llm::CancelToken,
    ) -> ApprovalDecision {
        let use_color = io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
        let shown = if use_color {
            colored_preview.or(preview)
        } else {
            preview
        };
        tokio::task::spawn_blocking(move || {
            prompt_approval_stdio_cancellable(
                &header,
                &tool_name,
                &args_summary,
                shown.as_deref(),
                session_choices,
                || cancel.is_cancelled(),
            )
            .unwrap_or(ApprovalDecision::Deny)
        })
        .await
        .unwrap_or(ApprovalDecision::Deny)
    }
}

fn handle_non_approval_event_stdout(event: AgentEvent) {
    let mut out = io::stdout();
    let empty = io::Cursor::new(Vec::<u8>::new());
    let mut frontend = PlainFrontend::new(&mut out, empty, false);
    frontend.handle_event(event);
}

fn write_approval_prompt(
    out: &mut impl Write,
    header: &str,
    tool_name: &str,
    args_summary: &str,
    preview: Option<&str>,
    session_choices: bool,
) {
    let _ = writeln!(out, "\n⚠  {header}");
    let _ = writeln!(out, "   {tool_name}({args_summary})");
    if let Some(body) = preview {
        let _ = writeln!(out);
        for line in body.lines() {
            let _ = writeln!(out, "   {line}");
        }
        let _ = writeln!(out);
    }
    if session_choices {
        let _ = write!(out, "   Proceed? [y/N/a(ll session)/e(dits session)] ");
    } else {
        let _ = write!(out, "   Proceed? [y/N] ");
    }
    let _ = out.flush();
}

fn prompt_approval_stdio_cancellable(
    header: &str,
    tool_name: &str,
    args_summary: &str,
    preview: Option<&str>,
    session_choices: bool,
    mut is_cancelled: impl FnMut() -> bool,
) -> Option<ApprovalDecision> {
    if is_cancelled() {
        return None;
    }
    let mut out = io::stdout();
    write_approval_prompt(
        &mut out,
        header,
        tool_name,
        args_summary,
        preview,
        session_choices,
    );
    match read_stdin_line_blocking_cancellable(&mut is_cancelled) {
        Ok(ReadLineOutcome::Cancelled) => {
            let _ = writeln!(out);
            let _ = out.flush();
            None
        }
        Ok(ReadLineOutcome::Eof) | Err(_) => Some(ApprovalDecision::Deny),
        Ok(ReadLineOutcome::Line(line)) => Some(parse_plain_approval_line(&line, session_choices)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn plain_approval_line_parsing_matches_legacy_cli_contract() {
        assert_eq!(parse_plain_approval_line("y\n", true), ApprovalDecision::ApproveOnce);
        assert_eq!(parse_plain_approval_line("YES", true), ApprovalDecision::ApproveOnce);
        assert_eq!(parse_plain_approval_line("a", true), ApprovalDecision::ApproveAllSession);
        assert_eq!(parse_plain_approval_line("all", true), ApprovalDecision::ApproveAllSession);
        assert_eq!(parse_plain_approval_line("e", true), ApprovalDecision::ApproveEditsSession);
        assert_eq!(parse_plain_approval_line("edits", true), ApprovalDecision::ApproveEditsSession);
        assert_eq!(parse_plain_approval_line("", true), ApprovalDecision::Deny);
        assert_eq!(parse_plain_approval_line("n", true), ApprovalDecision::Deny);

        // Verifier prompts disallow session-wide approvals.
        assert_eq!(parse_plain_approval_line("a", false), ApprovalDecision::Deny);
        assert_eq!(parse_plain_approval_line("e", false), ApprovalDecision::Deny);
        assert_eq!(parse_plain_approval_line("y", false), ApprovalDecision::ApproveOnce);
    }

    #[tokio::test]
    async fn plain_frontend_streams_text_reprompt_and_approvals_without_tui_bleed() {
        let (tx, rx) = event_channel();
        let (resp_tx, resp_rx) = oneshot::channel();

        tx.send(AgentEvent::TurnStarted {
            input: "edit main.rs".into(),
        })
        .unwrap();
        tx.send(AgentEvent::Reprompted {
            rewritten: "Update main.rs and verify.".into(),
        })
        .unwrap();
        tx.send(AgentEvent::ReasoningDelta {
            text: "internal chain of thought".into(),
        })
        .unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "c1".into(),
            name: "edit_file".into(),
            args_summary: "path=\"src/main.rs\"".into(),
        })
        .unwrap();
        tx.send(AgentEvent::ApprovalRequested {
            header: "Cricket wants to run a potentially destructive operation:".into(),
            tool_name: "edit_file".into(),
            args_summary: "path=\"src/main.rs\"".into(),
            preview: Some("edit src/main.rs\n-old\n+new".into()),
            colored_preview: Some("\x1b[31m-old\x1b[0m\n\x1b[32m+new\x1b[0m".into()),
            session_choices: true,
            response_tx: resp_tx,
        })
        .unwrap();
        tx.send(AgentEvent::TextDelta {
            text: "Done ".into(),
        })
        .unwrap();
        tx.send(AgentEvent::TextDelta {
            text: "editing.".into(),
        })
        .unwrap();
        tx.send(AgentEvent::StreamFinished {
            had_text: true,
            trailing_note: None,
        })
        .unwrap();
        drop(tx);

        let mut out = Vec::new();
        let input = Cursor::new(b"a\n".to_vec());
        let mut frontend = PlainFrontend::new(&mut out, input, false);
        frontend.run_until_closed(rx).await;

        assert_eq!(resp_rx.await.unwrap(), ApprovalDecision::ApproveAllSession);
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("── reprompt ──"), "{rendered}");
        assert!(rendered.contains("Update main.rs and verify."), "{rendered}");
        assert!(rendered.contains("edit_file(path=\"src/main.rs\")"), "{rendered}");
        assert!(rendered.contains("   -old\n   +new"), "{rendered}");
        assert!(rendered.contains("Proceed? [y/N/a(ll session)/e(dits session)] "));
        assert!(rendered.contains("Done editing.\n"), "{rendered}");
        // Reasoning and ANSI sequences must not bleed into plain non-color output.
        assert!(!rendered.contains("internal chain of thought"), "{rendered}");
        assert!(!rendered.contains('\x1b'), "no ANSI bleed: {rendered:?}");
    }

    #[test]
    fn channel_token_sink_routes_text_and_reasoning_separately() {
        let (tx, mut rx) = event_channel();
        let mut sink = ChannelTokenSink::new(tx);
        sink.on_reasoning("step 1");
        sink.on_text("hello");
        assert!(sink.had_reasoning());
        assert!(sink.had_text());

        match rx.try_recv().unwrap() {
            AgentEvent::ReasoningDelta { text } => assert_eq!(text, "step 1"),
            other => panic!("expected ReasoningDelta, got {other:?}"),
        }
        match rx.try_recv().unwrap() {
            AgentEvent::TextDelta { text } => assert_eq!(text, "hello"),
            other => panic!("expected TextDelta, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_poll_fd_line_reader_cancels_cleanly_and_reads_data_or_eof() {
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        // 1. Cancellation when response_rx drops (simulated via oneshot::Sender::is_closed)
        //    must exit the blocking poll loop promptly without reading from the open socket.
        let (read_sock, _write_sock) = UnixStream::pair().unwrap();
        let (resp_tx, resp_rx) = oneshot::channel::<ApprovalDecision>();
        let started = std::time::Instant::now();
        let reader_exited = Arc::new(AtomicBool::new(false));
        let exited_clone = reader_exited.clone();

        let task = tokio::task::spawn_blocking(move || {
            let fd = read_sock.as_raw_fd();
            let mut br = io::BufReader::new(read_sock);
            let res = read_fd_line_cancellable(fd, &mut br, || resp_tx.is_closed()).unwrap();
            exited_clone.store(true, Ordering::SeqCst);
            res
        });

        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        drop(resp_rx);
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(1), task)
            .await
            .expect("poll loop did not exit after response_rx drop")
            .unwrap();
        assert_eq!(outcome, ReadLineOutcome::Cancelled);
        assert!(reader_exited.load(Ordering::SeqCst));
        assert!(started.elapsed() < std::time::Duration::from_secs(1));

        // 2. Data arriving on the fd is read immediately.
        let (read_sock, mut write_sock) = UnixStream::pair().unwrap();
        write_sock.write_all(b"yes\n").unwrap();
        let fd = read_sock.as_raw_fd();
        let mut br = io::BufReader::new(read_sock);
        let outcome = read_fd_line_cancellable(fd, &mut br, || false).unwrap();
        assert_eq!(outcome, ReadLineOutcome::Line("yes\n".to_string()));

        // 3. Peer closed -> immediate Eof.
        let (read_sock, write_sock) = UnixStream::pair().unwrap();
        drop(write_sock);
        let fd = read_sock.as_raw_fd();
        let mut br = io::BufReader::new(read_sock);
        let outcome = read_fd_line_cancellable(fd, &mut br, || false).unwrap();
        assert_eq!(outcome, ReadLineOutcome::Eof);

        // 4. Async run_cancellable_blocking_read exits the blocking thread cleanly on Ctrl-C.
        let (read_sock, _write_sock) = UnixStream::pair().unwrap();
        let (sig_tx, sig_rx) = oneshot::channel::<()>();
        let thread_finished = Arc::new(AtomicBool::new(false));
        let tf_clone = thread_finished.clone();

        let read_fut = run_cancellable_blocking_read(
            async move {
                let _ = sig_rx.await;
                Ok(())
            },
            move |flag| {
                let fd = read_sock.as_raw_fd();
                let mut br = io::BufReader::new(read_sock);
                let out = read_fd_line_cancellable(fd, &mut br, || flag.load(Ordering::SeqCst));
                tf_clone.store(true, Ordering::SeqCst);
                out
            },
        );

        let canceller = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            let _ = sig_tx.send(());
        });

        let res = read_fut.await.unwrap();
        canceller.await.unwrap();
        assert_eq!(res, ReadLineOutcome::Cancelled);
        assert!(
            thread_finished.load(Ordering::SeqCst),
            "blocking stdin reader thread must finish before returning"
        );
    }

    #[tokio::test]
    async fn spawn_stdio_skips_already_cancelled_approval_prompt() {
        let (tx, rx) = event_channel();
        let (resp_tx, resp_rx) = oneshot::channel();
        drop(resp_rx);

        tx.send(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "command=\"ls\"".into(),
            preview: None,
            colored_preview: None,
            session_choices: true,
            response_tx: resp_tx,
        })
        .unwrap();
        drop(tx);

        let handle = PlainFrontend::spawn_stdio(rx);
        tokio::time::timeout(std::time::Duration::from_secs(1), handle)
            .await
            .expect("spawn_stdio should finish immediately for closed response_tx")
            .unwrap();
    }
}
