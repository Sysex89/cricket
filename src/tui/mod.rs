//! Full-screen alternate-buffer `ratatui` TUI frontend for interactive TTY
//! sessions.
//!
//! Includes:
//! - Panic-safe [`TerminalGuard`] (raw mode, alternate screen, bracketed paste,
//!   mouse capture) with clean suspend/resume for TTY auth/setup wizards.
//! - Dirty-gated async event loop driving [`crate::agent::Agent`] on a
//!   background Tokio task so scrolling, collapsible blocks, approval modals,
//!   and `Ctrl-C` cancellation remain responsive mid-turn.
//! - Comprehensive headless [`ratatui::backend::TestBackend`] tests.

pub mod app;
pub mod clipboard;
pub mod markdown;
pub mod render;

use anyhow::{Context, Result};
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::io::{self, Stdout, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;
use tokio::sync::mpsc;

use crate::agent::Agent;
use crate::catalog::{self, CatalogProvider};
use crate::commands::{
    self, AuthAction, LocalTarget, ModelAction, PlanAction, SessionsAction, SetupAction,
    SlashCommand,
};
use crate::config;
use crate::local;
use crate::receipt::ReceiptFormat;
use crate::session;
use crate::tui::app::{NoticeKind, TuiAction, TuiApp};
use crate::ui;

static PANIC_HOOK_INSTALLED: Once = Once::new();

/// Whether the TUI has the terminal, so that nothing else may print to it.
static ON_SCREEN: AtomicBool = AtomicBool::new(false);

/// Whether a Kitty Graphics Protocol logo image is currently placed on screen
/// and must be deleted before leaving alternate screen or panicking.
static KITTY_IMAGE_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn on_screen() -> bool {
    ON_SCREEN.load(Ordering::Relaxed)
}

fn clear_kitty_logo_overlay() {
    if KITTY_IMAGE_ACTIVE.swap(false, Ordering::Relaxed) {
        let seq = crate::banner::kitty_delete_image(crate::banner::KITTY_LOGO_IMAGE_ID);
        let mut out = io::stdout();
        let _ = out.write_all(seq.as_bytes());
        let _ = out.flush();
    }
}

/// Unconditionally restore terminal state (idempotent; safe in `Drop` and panic
/// hooks).
pub fn restore_terminal_state() {
    clear_kitty_logo_overlay();
    let mut out = io::stdout();
    let _ = execute!(
        out,
        DisableMouseCapture,
        DisableBracketedPaste,
        LeaveAlternateScreen
    );
    let _ = disable_raw_mode();
    let _ = execute!(out, crossterm::cursor::Show);
    let _ = out.flush();
    ON_SCREEN.store(false, Ordering::Relaxed);
}

/// Panic-safe RAII guard managing raw mode, alternate screen, bracketed paste,
/// and mouse capture for the full-screen TUI.
pub struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
    active: bool,
}

impl TerminalGuard {
    /// Enter alternate-screen raw mode and install a panic hook that restores
    /// the terminal before printing any panic payload.
    pub fn enter() -> Result<Self> {
        PANIC_HOOK_INSTALLED.call_once(|| {
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                restore_terminal_state();
                prev(info);
            }));
        });

        enable_raw_mode().context("Failed to enable terminal raw mode")?;
        let mut stdout = io::stdout();
        if let Err(e) = execute!(
            stdout,
            EnterAlternateScreen,
            EnableBracketedPaste,
            EnableMouseCapture
        ) {
            restore_terminal_state();
            return Err(e).context("Failed to enter alternate screen");
        }

        ON_SCREEN.store(true, Ordering::Relaxed);
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = match Terminal::new(backend) {
            Ok(t) => t,
            Err(e) => {
                restore_terminal_state();
                return Err(e).context("Failed to initialize ratatui terminal");
            }
        };
        let _ = terminal.clear();

        Ok(Self {
            terminal,
            active: true,
        })
    }

    pub fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        &mut self.terminal
    }

    /// Temporarily leave alternate screen and raw mode so external TTY flows
    /// (such as `/auth login` masked paste or `/setup`) can use the normal
    /// terminal cleanly.
    pub fn suspend(&mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        restore_terminal_state();
        self.active = false;
        Ok(())
    }

    /// Re-enter alternate screen, raw mode, bracketed paste, and force a full
    /// terminal redraw.
    pub fn resume(&mut self) -> Result<()> {
        if self.active {
            return Ok(());
        }
        resume_terminal_steps(
            enable_raw_mode,
            || {
                execute!(
                    io::stdout(),
                    EnterAlternateScreen,
                    EnableBracketedPaste,
                    EnableMouseCapture
                )?;
                ON_SCREEN.store(true, Ordering::Relaxed);
                Ok(())
            },
            || self.terminal.clear(),
            restore_terminal_state,
        )?;
        self.active = true;
        Ok(())
    }
}

/// Ordered resume steps with guaranteed rollback if any step after enabling raw
/// mode fails.
fn resume_terminal_steps<FEnable, FEnter, FClear, FRestore>(
    enable_raw: FEnable,
    enter_alt: FEnter,
    clear_term: FClear,
    restore: FRestore,
) -> Result<()>
where
    FEnable: FnOnce() -> io::Result<()>,
    FEnter: FnOnce() -> io::Result<()>,
    FClear: FnOnce() -> io::Result<()>,
    FRestore: FnOnce(),
{
    enable_raw().context("Failed to re-enable raw mode")?;
    if let Err(e) = enter_alt() {
        restore();
        return Err(e).context("Failed to re-enter alternate screen");
    }
    if let Err(e) = clear_term() {
        restore();
        return Err(e).context("Failed to clear terminal on resume");
    }
    Ok(())
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.active {
            restore_terminal_state();
            self.active = false;
        }
    }
}

/// Stoppable blocking thread that reads `crossterm` events and forwards them to
/// the async TUI loop without blocking Tokio worker threads.
struct InputReader {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl InputReader {
    fn spawn(tx: mpsc::UnboundedSender<Event>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match event::poll(Duration::from_millis(50)) {
                    Ok(true) => match event::read() {
                        Ok(ev) => {
                            if tx.send(ev).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    },
                    Ok(false) => {}
                    Err(_) => break,
                }
            }
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for InputReader {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// Outcome returned by an async background agent task.
enum BgTaskOutcome {
    TurnFinished {
        agent: Agent,
        result: Result<String>,
        was_plan: bool,
    },
    ShellFinished {
        agent: Agent,
        result: Result<(i32, String)>,
    },
    CompactFinished {
        agent: Agent,
        result: Result<String>,
    },
    ModelSwitchFinished {
        agent: Agent,
        result: Result<String>,
    },
    ModelDiscoverFinished {
        agent: Agent,
        result: Result<Vec<catalog::DiscoveredModel>>,
    },
    LocalProbeFinished {
        agent: Agent,
        target: LocalTarget,
        outcome: commands::LocalProbeOutcome,
        requested_num_ctx: usize,
    },
    EndpointAddFinished {
        agent: Agent,
        host: String,
        name: Option<String>,
        probe: Result<crate::endpoints::RemoteProbe>,
    },
}

/// Run the full-screen `ratatui` TUI interactive session.
pub async fn run_tui(
    mut agent: Agent,
    receipt_format: ReceiptFormat,
    original_root: &Path,
    explicit_api_key: Option<&str>,
    explicit_judge_key: Option<&str>,
    worktree_branch: Option<String>,
    startup_warnings: Vec<String>,
) -> Result<Agent> {
    let (event_tx, mut event_rx) = ui::event_channel();
    agent.set_event_sender(Some(event_tx));

    let mut app = TuiApp::new(
        agent.config().codebase_path.clone(),
        agent.telemetry_snapshot(),
        worktree_branch,
    );
    app.kitty_graphics_enabled = crate::banner::supports_kitty_graphics();
    let existing = agent.conversation_messages();
    if !existing.is_empty() {
        app.load_messages(&existing);
    }
    for w in startup_warnings {
        app.push_notice(NoticeKind::Warning, w);
    }

    let mut guard = TerminalGuard::enter()?;
    let (mut input_tx, mut input_rx) = mpsc::unbounded_channel::<Event>();
    let mut reader = InputReader::spawn(input_tx.clone());

    let mut agent_slot: Option<Agent> = Some(agent);
    let mut active_cancel = agent_slot.as_ref().unwrap().cancel_token();
    let mut bg_task: Option<tokio::task::JoinHandle<BgTaskOutcome>> = None;
    let mut spinner_interval = tokio::time::interval(Duration::from_millis(120));
    spinner_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Tracks the currently placed Kitty logo overlay `(slot, term_w, term_h, epoch)`
    // so we delete/replace it on scroll, resize, `/clear`, popups, modals, or suspend.
    let mut last_kitty_state: Option<(crate::tui::app::KittyLogoSlot, u16, u16, u64)> = None;

    let run_result: Result<()> = loop {
        // Dirty-gated redraw: only paint when state has changed.
        if app.is_dirty() {
            if let Err(e) = guard.terminal_mut().draw(|frame| render::draw(frame, &mut app)) {
                break Err(e).context("Failed to draw TUI frame");
            }
            app.clear_dirty();

            // Synchronize optional Kitty Graphics Protocol logo overlay after ratatui paints.
            let term_size = guard
                .terminal_mut()
                .size()
                .map(|s| (s.width, s.height))
                .unwrap_or((0, 0));
            let desired_kitty = app
                .active_kitty_slot
                .map(|slot| (slot, term_size.0, term_size.1, app.kitty_redraw_epoch));
            if desired_kitty != last_kitty_state {
                clear_kitty_logo_overlay();
                if let Some((slot, _, _, _)) = desired_kitty {
                    let cell_px = crate::banner::terminal_cell_size_px();
                    if let Some((payload, _, _)) = crate::banner::render_kitty_rgba_for_cells(
                        crate::banner::KITTY_LOGO_IMAGE_ID,
                        slot.max_cols,
                        slot.rows,
                        cell_px,
                    ) {
                        let seq = crate::banner::kitty_draw_at(slot.col, slot.row, &payload);
                        let mut out = io::stdout();
                        if out.write_all(seq.as_bytes()).is_ok() && out.flush().is_ok() {
                            KITTY_IMAGE_ACTIVE.store(true, Ordering::Relaxed);
                        }
                    }
                }
                last_kitty_state = desired_kitty;
            }
        }

        // Wait reactively for input events, agent events, task completion, or
        // spinner ticks (spinner ticks only wake when `app.is_busy()`).
        tokio::select! {
            Some(ev) = input_rx.recv() => {
                let action = match ev {
                    Event::Key(key) => {
                        // Ignore key release/repeat if terminal reports them
                        if key.kind == crossterm::event::KeyEventKind::Release {
                            TuiAction::None
                        } else {
                            app.handle_key(key)
                        }
                    }
                    Event::Paste(text) => {
                        app.handle_paste(&text);
                        TuiAction::None
                    }
                    Event::Mouse(mouse) => {
                        app.handle_mouse(mouse);
                        TuiAction::None
                    }
                    Event::Resize(_, _) => {
                        app.kitty_redraw_epoch = app.kitty_redraw_epoch.wrapping_add(1);
                        app.mark_dirty();
                        TuiAction::None
                    }
                    _ => TuiAction::None,
                };

                match action {
                    TuiAction::None => {}
                    TuiAction::Quit => break Ok(()),
                    TuiAction::CancelTurn => {
                        active_cancel.cancel();
                        app.push_notice(NoticeKind::Warning, "Cancelling active turn (^C)…");
                    }
                    TuiAction::SubmitPrompt(prompt) => {
                        if let Some(mut owned) = agent_slot.take() {
                            active_cancel = owned.cancel_token();
                            active_cancel.reset();
                            let was_plan = owned.plan_mode();
                            app.busy = true;
                            bg_task = Some(tokio::spawn(async move {
                                let result = owned.execute_command(&prompt).await;
                                BgTaskOutcome::TurnFinished {
                                    agent: owned,
                                    result,
                                    was_plan,
                                }
                            }));
                        }
                    }
                    TuiAction::RunShell(cmd) => {
                        if let Some(owned) = agent_slot.take() {
                            active_cancel = owned.cancel_token();
                            active_cancel.reset();
                            let cancel = active_cancel.clone();
                            app.busy = true;
                            bg_task = Some(tokio::spawn(async move {
                                let result = tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => Err(anyhow::anyhow!("Shell command interrupted (^C)")),
                                    res = owned.run_user_shell(&cmd) => res,
                                };
                                BgTaskOutcome::ShellFinished {
                                    agent: owned,
                                    result,
                                }
                            }));
                        }
                    }
                    TuiAction::SelectModel(spec) => {
                        if let Some(mut owned) = agent_slot.take() {
                            let root_buf = original_root.to_path_buf();
                            let key_owned = explicit_api_key.map(str::to_string);
                            app.busy = true;
                            bg_task = Some(tokio::spawn(async move {
                                let res = match catalog::resolve_model_target(
                                    &spec,
                                    owned.config().provider,
                                    owned.config().api_url.as_deref(),
                                ) {
                                    Ok(target) => {
                                        owned
                                            .switch_model(target, &root_buf, key_owned.as_deref())
                                            .await
                                    }
                                    Err(e) => Err(e),
                                };
                                BgTaskOutcome::ModelSwitchFinished {
                                    agent: owned,
                                    result: res,
                                }
                            }));
                        }
                    }
                    TuiAction::SelectLocalTarget(target) => {
                        if let Some(mut owned) = agent_slot.take() {
                            let root_buf = original_root.to_path_buf();
                            let key_owned = explicit_api_key.map(str::to_string);
                            app.busy = true;
                            bg_task = Some(tokio::spawn(async move {
                                let res = owned
                                    .switch_model(target, &root_buf, key_owned.as_deref())
                                    .await;
                                BgTaskOutcome::ModelSwitchFinished {
                                    agent: owned,
                                    result: res,
                                }
                            }));
                        }
                    }
                    TuiAction::SelectEndpoint(name) => {
                        if let Some(mut owned) = agent_slot.take() {
                            let root_buf = original_root.to_path_buf();
                            let key_owned = explicit_api_key.map(str::to_string);
                            app.busy = true;
                            bg_task = Some(tokio::spawn(async move {
                                let res = owned
                                    .switch_to_endpoint(&name, &root_buf, key_owned.as_deref())
                                    .await;
                                BgTaskOutcome::ModelSwitchFinished {
                                    agent: owned,
                                    result: res,
                                }
                            }));
                        }
                    }
                    TuiAction::ResumeSession(id) => {
                        if let Some(agent_ref) = agent_slot.as_mut() {
                            match session::Session::load(&id) {
                                Ok(loaded) => {
                                    let count = loaded.messages.len();
                                    match agent_ref.resume(loaded) {
                                        Ok(()) => {
                                            app.load_messages(&agent_ref.conversation_messages());
                                            app.telemetry = agent_ref.telemetry_snapshot();
                                            app.push_notice(
                                                NoticeKind::Info,
                                                format!("Resumed session {id} ({count} messages)."),
                                            );
                                        }
                                        Err(e) => app.push_notice(
                                            NoticeKind::Error,
                                            format!("Could not resume session {id}: {e:#}"),
                                        ),
                                    }
                                }
                                Err(e) => app.push_notice(
                                    NoticeKind::Error,
                                    format!("Could not load session {id}: {e:#}"),
                                ),
                            }
                        }
                    }
                    TuiAction::RenameSession {
                        id,
                        title,
                        from_picker,
                    } => {
                        if let Some(agent_ref) = agent_slot.as_mut() {
                            let res = if id == agent_ref.session_id() {
                                agent_ref.rename_current_session(title.as_deref())
                            } else {
                                session::rename_session(&id, title.as_deref()).map(|t| (t, true))
                            };
                            match res {
                                Ok((saved_title, persisted)) => {
                                    let msg = crate::format_session_rename_message(
                                        &id,
                                        saved_title.as_deref(),
                                        persisted,
                                    );
                                    if from_picker {
                                        let prev_filter = app
                                            .picker_modal
                                            .as_ref()
                                            .map(|p| p.filter.clone())
                                            .unwrap_or_default();
                                        if let Ok(sessions) = session::list_sessions() {
                                            app.open_sessions_picker_with_filter(
                                                &sessions,
                                                agent_ref.session_id(),
                                                &prev_filter,
                                            );
                                            if let Some(picker) = app.picker_modal.as_mut() {
                                                picker.status_hint = Some(msg);
                                            }
                                        }
                                    } else {
                                        app.push_notice(
                                            if persisted {
                                                NoticeKind::Info
                                            } else {
                                                NoticeKind::Warning
                                            },
                                            msg,
                                        );
                                    }
                                }
                                Err(e) => {
                                    let msg = format!("Could not rename session {id}: {e:#}");
                                    if from_picker {
                                        if let Some(picker) = app.picker_modal.as_mut() {
                                            picker.status_hint = Some(msg);
                                            app.mark_dirty();
                                        }
                                    } else {
                                        app.push_notice(NoticeKind::Error, msg);
                                    }
                                }
                            }
                        }
                    }
                    TuiAction::DeleteSession { id, from_picker } => {
                        if let Some(agent_ref) = agent_slot.as_mut() {
                            if id == agent_ref.session_id() {
                                let msg = "Cannot delete the active session (run /new or resume another first).".to_string();
                                if from_picker {
                                    if let Some(picker) = app.picker_modal.as_mut() {
                                        picker.status_hint = Some(msg);
                                        app.mark_dirty();
                                    }
                                } else {
                                    app.push_notice(NoticeKind::Warning, msg);
                                }
                            } else {
                                match session::delete_session(&id) {
                                    Ok(()) => {
                                        let msg = format!("Deleted session {id}.");
                                        if from_picker {
                                            let prev_filter = app
                                                .picker_modal
                                                .as_ref()
                                                .map(|p| p.filter.clone())
                                                .unwrap_or_default();
                                            if let Ok(sessions) = session::list_sessions() {
                                                app.open_sessions_picker_with_filter(
                                                    &sessions,
                                                    agent_ref.session_id(),
                                                    &prev_filter,
                                                );
                                                if let Some(picker) = app.picker_modal.as_mut() {
                                                    picker.status_hint = Some(msg);
                                                }
                                            }
                                        } else {
                                            app.push_notice(NoticeKind::Info, msg);
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("Could not delete session {id}: {e:#}");
                                        if from_picker {
                                            if let Some(picker) = app.picker_modal.as_mut() {
                                                picker.status_hint = Some(msg);
                                                app.mark_dirty();
                                            }
                                        } else {
                                            app.push_notice(NoticeKind::Error, msg);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    TuiAction::ConfirmUndo => {
                        if let Some(agent_ref) = agent_slot.as_mut() {
                            match agent_ref.undo_last_turn() {
                                Ok(msg) => {
                                    app.telemetry = agent_ref.telemetry_snapshot();
                                    app.refresh_git_branch();
                                    app.invalidate_file_index();
                                    app.push_notice(NoticeKind::Info, msg);
                                }
                                Err(e) => app.push_notice(
                                    NoticeKind::Error,
                                    format!("Could not undo: {e:#}"),
                                ),
                            }
                        }
                    }
                    TuiAction::CopyToClipboard { text, label } => {
                        match clipboard::copy_via_osc52(&text) {
                            Ok(()) => app.push_notice(
                                NoticeKind::Info,
                                format!("Copied {label} to clipboard (OSC 52)."),
                            ),
                            Err(e) => app.push_notice(
                                NoticeKind::Warning,
                                format!("Clipboard copy failed: {e}"),
                            ),
                        }
                    }
                    TuiAction::RunSlashCommand(cmd) => {
                        if app.busy {
                            app.push_notice(
                                NoticeKind::Warning,
                                "Wait for the active turn to finish or press Ctrl-C first.",
                            );
                        } else if let Some(owned) = agent_slot.take() {
                            let dispatch = handle_tui_slash_command(
                                cmd,
                                owned,
                                &mut app,
                                &mut guard,
                                &mut reader,
                                &mut input_tx,
                                &mut input_rx,
                                original_root,
                                explicit_api_key,
                                explicit_judge_key,
                            )
                            .await;
                            match dispatch {
                                Ok(SlashDispatch::Done(returned_agent)) => {
                                    app.telemetry = returned_agent.telemetry_snapshot();
                                    agent_slot = Some(returned_agent);
                                }
                                Ok(SlashDispatch::Spawned(handle)) => {
                                    app.busy = true;
                                    bg_task = Some(handle);
                                }
                                Ok(SlashDispatch::Quit(returned_agent)) => {
                                    agent_slot = Some(returned_agent);
                                    break Ok(());
                                }
                                Ok(SlashDispatch::Fatal(returned_agent, e)) => {
                                    agent_slot = Some(returned_agent);
                                    break Err(e);
                                }
                                Err((returned_agent, e)) => {
                                    app.push_notice(NoticeKind::Error, format!("{e:#}"));
                                    agent_slot = Some(returned_agent);
                                }
                            }
                        }
                    }
                }
            }
            Some(agent_event) = event_rx.recv() => {
                // In TUI mode, respect `--receipt off` by omitting ReceiptReady entries
                // while still logging obs when the turn finishes.
                match agent_event {
                    ui::AgentEvent::ReceiptReady { .. } if receipt_format == ReceiptFormat::Off => {}
                    other => app.apply_agent_event(other),
                }
            }
            outcome = async {
                match bg_task.as_mut() {
                    Some(handle) => Some(handle.await),
                    None => std::future::pending().await,
                }
            } => {
                bg_task = None;
                // Drain any buffered AgentEvents emitted before task completion.
                while let Ok(ev) = event_rx.try_recv() {
                    match ev {
                        ui::AgentEvent::ReceiptReady { .. } if receipt_format == ReceiptFormat::Off => {}
                        other => app.apply_agent_event(other),
                    }
                }
                // No background turn is active anymore; clear any stale approval modal.
                app.approval_modal = None;
                match outcome {
                    Some(Ok(BgTaskOutcome::TurnFinished { agent, result, was_plan })) => {
                        let turn_succeeded = result.is_ok();
                        if let Ok(ref text) = result {
                            // Direct tool calls return output text without an AssistantMessage event.
                            if !text.trim().is_empty()
                                && !matches!(
                                    app.entries.last(),
                                    Some(crate::tui::app::TranscriptEntry::Assistant { .. })
                                        | Some(crate::tui::app::TranscriptEntry::Receipt(_))
                                )
                            {
                                app.push_notice(NoticeKind::Info, text.clone());
                            }
                        }
                        app.busy = false;
                        app.telemetry = agent.telemetry_snapshot();
                        app.refresh_git_branch();
                        if turn_succeeded && was_plan && agent.plan_mode() {
                            app.push_notice(
                                NoticeKind::Info,
                                "Plan complete. Run /plan off and send a message to execute the plan.",
                            );
                        }
                        agent_slot = Some(agent);
                        app.mark_dirty();
                    }
                    Some(Ok(BgTaskOutcome::ShellFinished { agent, result })) => {
                        app.busy = false;
                        match result {
                            Ok((code, output)) => {
                                let mut msg = output;
                                if code != 0 {
                                    if !msg.is_empty() && !msg.ends_with('\n') {
                                        msg.push('\n');
                                    }
                                    msg.push_str(&format!("[exit status {code}]"));
                                }
                                if msg.is_empty() {
                                    msg = "(no output)".to_string();
                                }
                                app.push_notice(
                                    if code == 0 { NoticeKind::Info } else { NoticeKind::Warning },
                                    msg,
                                );
                            }
                            Err(e) => app.push_notice(NoticeKind::Error, format!("Shell error: {e:#}")),
                        }
                        app.telemetry = agent.telemetry_snapshot();
                        app.refresh_git_branch();
                        agent_slot = Some(agent);
                    }
                    Some(Ok(BgTaskOutcome::CompactFinished { agent, result })) => {
                        app.busy = false;
                        match result {
                            Ok(msg) => app.push_notice(NoticeKind::Info, msg),
                            Err(e) => app.push_notice(NoticeKind::Error, format!("Compaction failed: {e:#}")),
                        }
                        app.telemetry = agent.telemetry_snapshot();
                        agent_slot = Some(agent);
                    }
                    Some(Ok(BgTaskOutcome::ModelSwitchFinished { agent, result })) => {
                        app.busy = false;
                        match result {
                            Ok(msg) => app.push_notice(NoticeKind::Info, msg),
                            Err(e) => app.push_notice(NoticeKind::Error, format!("Model switch failed: {e:#}")),
                        }
                        app.telemetry = agent.telemetry_snapshot();
                        agent_slot = Some(agent);
                    }
                    Some(Ok(BgTaskOutcome::ModelDiscoverFinished { agent, result })) => {
                        app.busy = false;
                        match result {
                            Ok(models) => {
                                let cp = CatalogProvider::from_config(
                                    agent.config().provider,
                                    agent.config().api_url.as_deref(),
                                );
                                app.open_model_picker(cp, &agent.config().model, &models);
                            }
                            Err(e) => app.push_notice(
                                NoticeKind::Error,
                                format!("Model discovery failed: {e:#}"),
                            ),
                        }
                        agent_slot = Some(agent);
                    }
                    Some(Ok(BgTaskOutcome::LocalProbeFinished {
                        agent,
                        target,
                        outcome,
                        requested_num_ctx,
                    })) => {
                        app.busy = false;
                        app.push_notice(NoticeKind::Info, outcome.report);
                        if !matches!(target, LocalTarget::Status | LocalTarget::Tailscale) {
                            let mut choices = local::build_local_choices(
                                outcome.ollama.as_ref(),
                                outcome.llamacpp.as_ref(),
                                requested_num_ctx,
                            );
                            choices.extend(crate::endpoints::build_endpoint_choices(
                                &outcome.endpoints,
                                requested_num_ctx,
                            ));
                            if !choices.is_empty() {
                                app.open_local_picker(choices);
                            }
                        }
                        agent_slot = Some(agent);
                    }
                    Some(Ok(BgTaskOutcome::EndpointAddFinished {
                        agent,
                        host,
                        name,
                        probe,
                    })) => {
                        app.busy = false;
                        match probe {
                            Ok(mut p) => {
                                let mut bearer_token: Option<String> = None;
                                if p.auth_required {
                                    reader.stop_and_join();
                                    let _ = guard.suspend();
                                    println!(
                                        "Endpoint {} returned HTTP 401/403 (bearer token required).",
                                        config::redact_url_for_debug(&p.base_url)
                                    );
                                    if let Ok(tok) =
                                        crate::auth::read_masked_secret("Enter bearer token (never echoed): ")
                                    {
                                        if !tok.trim().is_empty() {
                                            crate::security::register_secret(tok.trim());
                                            p = crate::endpoints::probe_remote_url(
                                                &p.base_url,
                                                Some(tok.trim()),
                                                crate::endpoints::DEFAULT_PROBE_TIMEOUT_SECS,
                                            )
                                            .await;
                                            bearer_token = Some(tok.trim().to_string());
                                        }
                                    }
                                    if let Err(e) = guard.resume() {
                                        agent_slot = Some(agent);
                                        break Err(e);
                                    }
                                    let (new_tx, new_rx) = mpsc::unbounded_channel();
                                    input_tx = new_tx;
                                    input_rx = new_rx;
                                    reader = InputReader::spawn(input_tx.clone());
                                    last_kitty_state = None;
                                    app.kitty_redraw_epoch = app.kitty_redraw_epoch.wrapping_add(1);
                                    app.mark_dirty();
                                }
                                if let Some(backend) = p.backend.clone() {
                                    let ep_name = name
                                        .unwrap_or_else(|| crate::endpoints::suggest_endpoint_name(&host));
                                    let chosen_model = p.primary_model_id();
                                    let profile = config::EndpointProfile {
                                        url: Some(p.base_url.clone()),
                                        provider: backend.config_provider_str().to_string(),
                                        model: chosen_model.clone(),
                                        light_model: None,
                                        num_ctx: p.effective_n_ctx_for_model(chosen_model.as_deref()),
                                        compact_threshold: None,
                                        ssh: None,
                                        remote_port: None,
                                    };
                                    match crate::endpoints::save_endpoint_profile_in(
                                        &session::cricket_home(),
                                        &ep_name,
                                        profile,
                                        bearer_token.as_deref(),
                                    ) {
                                        Ok(path) => {
                                            let model_note = p
                                                .primary_model_id()
                                                .map(|m| format!(", model: {m}"))
                                                .unwrap_or_default();
                                            app.push_notice(
                                                NoticeKind::Info,
                                                format!(
                                                    "Saved endpoint '{ep_name}' ({}{model_note}) to {}. Connect now with `/local use {ep_name}` or `cricket -e {ep_name}`.",
                                                    backend.display_label(),
                                                    path.display()
                                                ),
                                            );
                                        }
                                        Err(e) => app.push_notice(
                                            NoticeKind::Error,
                                            format!("Could not save endpoint '{ep_name}': {e:#}"),
                                        ),
                                    }
                                } else {
                                    app.push_notice(
                                        NoticeKind::Warning,
                                        format!(
                                            "Could not detect an LLM server at '{}': {}",
                                            config::redact_url_for_debug(&p.base_url),
                                            p.error.unwrap_or_else(|| "unreachable".to_string())
                                        ),
                                    );
                                }
                            }
                            Err(e) => app.push_notice(
                                NoticeKind::Error,
                                format!("Failed to probe '{host}': {e:#}"),
                            ),
                        }
                        agent_slot = Some(agent);
                    }
                    Some(Err(join_err)) => {
                        break Err(anyhow::anyhow!("Background agent task panicked: {join_err}"));
                    }
                    None => {}
                }
            }
            _ = spinner_interval.tick(), if app.is_busy() => {
                app.tick();
            }
        }
    };

    // Ensure reader thread stops and terminal restores before returning.
    reader.stop_and_join();
    drop(guard);

    // Retrieve the owned Agent cleanly (cancelling any still-running background task).
    let mut final_agent = if let Some(a) = agent_slot {
        a
    } else if let Some(handle) = bg_task {
        active_cancel.cancel();
        match handle.await {
            Ok(BgTaskOutcome::TurnFinished { agent, .. })
            | Ok(BgTaskOutcome::ShellFinished { agent, .. })
            | Ok(BgTaskOutcome::CompactFinished { agent, .. })
            | Ok(BgTaskOutcome::ModelSwitchFinished { agent, .. })
            | Ok(BgTaskOutcome::ModelDiscoverFinished { agent, .. })
            | Ok(BgTaskOutcome::LocalProbeFinished { agent, .. })
            | Ok(BgTaskOutcome::EndpointAddFinished { agent, .. }) => agent,
            Err(e) => return Err(anyhow::anyhow!("Background task failed on exit: {e}")),
        }
    } else {
        anyhow::bail!("Agent ownership lost during TUI shutdown");
    };
    final_agent.set_event_sender(None);
    run_result?;
    Ok(final_agent)
}

enum SlashDispatch {
    Done(Agent),
    Spawned(tokio::task::JoinHandle<BgTaskOutcome>),
    Quit(Agent),
    Fatal(Agent, anyhow::Error),
}

#[allow(clippy::too_many_arguments)]
async fn handle_tui_slash_command(
    cmd: SlashCommand,
    mut agent: Agent,
    app: &mut TuiApp,
    guard: &mut TerminalGuard,
    reader: &mut InputReader,
    input_tx: &mut mpsc::UnboundedSender<Event>,
    input_rx: &mut mpsc::UnboundedReceiver<Event>,
    original_root: &Path,
    explicit_api_key: Option<&str>,
    explicit_judge_key: Option<&str>,
) -> std::result::Result<SlashDispatch, (Agent, anyhow::Error)> {
    match cmd {
        SlashCommand::Quit => return Ok(SlashDispatch::Quit(agent)),
        SlashCommand::Help => {
            let mut text = commands::format_help();
            text.push_str("\nTUI shortcuts:\n");
            text.push_str("  Ctrl-O                                         Toggle tool-call outputs\n");
            text.push_str("  Ctrl-T                                         Toggle reasoning/thinking blocks\n");
            text.push_str("  Ctrl-Y                                         Copy latest code block (OSC 52)\n");
            text.push_str("  Shift+Enter / Alt+Enter / Ctrl-J               Insert newline in composer\n");
            text.push_str("  PageUp / PageDown / Mouse Wheel                Scroll transcript\n");
            text.push_str("  / and @                                        Open command / file fuzzy popups\n");
            app.push_notice(NoticeKind::Info, text);
        }
        SlashCommand::About => {
            let text = format!(
                "Cricket v{} — CLI coding agent tuned for small & open-weights LLMs\n\
                 Active: {} ({})  |  Workspace: {}\n\
                 Wordmark typeface: Orbitron ExtraBold (SIL Open Font License 1.1)",
                env!("CARGO_PKG_VERSION"),
                agent.config().model,
                agent.config().provider,
                agent.config().codebase_path.display()
            );
            app.push_notice(NoticeKind::About, text);
        }
        SlashCommand::Clear => {
            app.clear_transcript();
        }
        SlashCommand::Tools => {
            let mut out = String::from("Available tools:\n");
            for (name, desc) in agent.list_tools() {
                out.push_str(&format!("  {name}: {desc}\n"));
            }
            app.push_notice(NoticeKind::Info, out.trim_end());
        }
        SlashCommand::Sessions(action) => match action {
            SessionsAction::List => match session::list_sessions() {
                Ok(sessions) => app.open_sessions_picker(&sessions, agent.session_id()),
                Err(e) => {
                    app.push_notice(NoticeKind::Error, format!("Could not list sessions: {e}"))
                }
            },
            SessionsAction::Search(query) => match session::list_sessions() {
                Ok(sessions) => {
                    app.open_sessions_picker_with_filter(&sessions, agent.session_id(), &query)
                }
                Err(e) => {
                    app.push_notice(NoticeKind::Error, format!("Could not list sessions: {e}"))
                }
            },
            SessionsAction::Rename { target, title } => {
                let res = if target.eq_ignore_ascii_case("current") || target == agent.session_id()
                {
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
                        app.push_notice(
                            if persisted {
                                NoticeKind::Info
                            } else {
                                NoticeKind::Warning
                            },
                            crate::format_session_rename_message(
                                label,
                                saved_title.as_deref(),
                                persisted,
                            ),
                        );
                    }
                    Err(e) => app.push_notice(
                        NoticeKind::Error,
                        format!("Could not rename session '{}': {e:#}", target),
                    ),
                }
            }
            SessionsAction::Delete(id) => {
                if id == agent.session_id() {
                    app.push_notice(
                        NoticeKind::Warning,
                        "Cannot delete the active session (run /new or resume another first).",
                    );
                } else {
                    match session::delete_session(&id) {
                        Ok(()) => {
                            app.push_notice(NoticeKind::Info, format!("Deleted session {id}."))
                        }
                        Err(e) => app.push_notice(
                            NoticeKind::Error,
                            format!("Could not delete session {id}: {e:#}"),
                        ),
                    }
                }
            }
        },
        SlashCommand::Resume(target) => {
            let id = if target.eq_ignore_ascii_case("latest") {
                match session::latest_session_id() {
                    Some(id) => id,
                    None => {
                        app.push_notice(NoticeKind::Info, "No saved sessions to resume.");
                        return Ok(SlashDispatch::Done(agent));
                    }
                }
            } else {
                target
            };
            match session::Session::load(&id) {
                Ok(loaded) => {
                    let count = loaded.messages.len();
                    match agent.resume(loaded) {
                        Ok(()) => {
                            app.load_messages(&agent.conversation_messages());
                            app.push_notice(
                                NoticeKind::Info,
                                format!("Resumed session {id} ({count} messages)."),
                            );
                        }
                        Err(e) => app.push_notice(
                            NoticeKind::Error,
                            format!("Could not resume session {id}: {e:#}"),
                        ),
                    }
                }
                Err(e) => app.push_notice(
                    NoticeKind::Error,
                    format!("Could not load session {id}: {e:#}"),
                ),
            }
        }
        SlashCommand::Save => match agent.save_session() {
            Ok(path) => app.push_notice(
                NoticeKind::Info,
                format!("Saved session to {}", path.display()),
            ),
            Err(e) => app.push_notice(NoticeKind::Error, format!("Could not save session: {e:#}")),
        },
        SlashCommand::New => match agent.new_session() {
            Ok(()) => {
                app.clear_transcript();
                app.push_notice(
                    NoticeKind::Info,
                    format!("Started new session {}", agent.session_id()),
                );
            }
            Err(e) => return Err((agent, e)),
        },
        SlashCommand::Compact => {
            let handle = tokio::spawn(async move {
                let result = agent.compact_now().await;
                BgTaskOutcome::CompactFinished { agent, result }
            });
            return Ok(SlashDispatch::Spawned(handle));
        }
        SlashCommand::Diff => match agent.workspace_diff() {
            Ok(lines) => app.open_diff_modal(lines),
            Err(e) => app.push_notice(NoticeKind::Error, format!("Could not compute diff: {e:#}")),
        },
        SlashCommand::Copy(target) => match clipboard::resolve_transcript_copy(&app.entries, target)
        {
            Ok((text, label)) => match clipboard::copy_via_osc52(&text) {
                Ok(()) => app.push_notice(
                    NoticeKind::Info,
                    format!("Copied {label} to clipboard (OSC 52)."),
                ),
                Err(e) => app.push_notice(
                    NoticeKind::Warning,
                    format!("Clipboard copy failed: {e}"),
                ),
            },
            Err(e) => app.push_notice(NoticeKind::Warning, format!("{e}")),
        },
        SlashCommand::Undo { .. } => match agent.preview_undo_last_turn() {
            Ok(Some(preview)) => app.open_undo_preview_modal(preview),
            Ok(None) => app.push_notice(NoticeKind::Info, "Nothing to undo."),
            Err(e) => app.push_notice(NoticeKind::Error, format!("Could not undo: {e:#}")),
        },
        SlashCommand::Cache => app.push_notice(NoticeKind::Info, agent.cache_report()),
        SlashCommand::Status => app.push_notice(NoticeKind::Info, agent.status_report()),
        SlashCommand::Permissions => {
            app.push_notice(NoticeKind::Info, agent.permissions_report())
        }
        SlashCommand::Plan(action) => match action {
            PlanAction::On => {
                agent.set_plan_mode(true);
                app.push_notice(
                    NoticeKind::Info,
                    "Plan mode ON — read-only. Describe the task; I'll propose a plan.",
                );
            }
            PlanAction::Off => {
                agent.set_plan_mode(false);
                app.push_notice(NoticeKind::Info, "Plan mode OFF — changes are now allowed.");
            }
            PlanAction::Status => {
                app.push_notice(
                    NoticeKind::Info,
                    format!(
                        "Plan mode is currently {}.",
                        if agent.plan_mode() { "ON" } else { "OFF" }
                    ),
                );
            }
        },
        SlashCommand::Model(action) => match action {
            ModelAction::Show | ModelAction::List => {
                let cp = CatalogProvider::from_config(
                    agent.config().provider,
                    agent.config().api_url.as_deref(),
                );
                app.open_model_picker(cp, &agent.config().model, &[]);
            }
            ModelAction::Discover => {
                let handle = tokio::spawn(async move {
                    let result = catalog::discover_models(agent.config()).await;
                    BgTaskOutcome::ModelDiscoverFinished { agent, result }
                });
                return Ok(SlashDispatch::Spawned(handle));
            }
            ModelAction::Select(spec) => {
                let root_buf = original_root.to_path_buf();
                let key_owned = explicit_api_key.map(str::to_string);
                let handle = tokio::spawn(async move {
                    let result = match catalog::resolve_model_target(
                        &spec,
                        agent.config().provider,
                        agent.config().api_url.as_deref(),
                    ) {
                        Ok(target) => {
                            agent
                                .switch_model(target, &root_buf, key_owned.as_deref())
                                .await
                        }
                        Err(e) => Err(e),
                    };
                    BgTaskOutcome::ModelSwitchFinished { agent, result }
                });
                return Ok(SlashDispatch::Spawned(handle));
            }
        },
        SlashCommand::Local(target) => match target {
            LocalTarget::Add { host, name } => {
                let handle = tokio::spawn(async move {
                    let probe = crate::endpoints::probe_host_or_url(
                        &host,
                        None,
                        crate::endpoints::DEFAULT_PROBE_TIMEOUT_SECS,
                    )
                    .await;
                    BgTaskOutcome::EndpointAddFinished {
                        agent,
                        host,
                        name,
                        probe,
                    }
                });
                return Ok(SlashDispatch::Spawned(handle));
            }
            LocalTarget::Use(ep_name) => {
                let root_buf = original_root.to_path_buf();
                let key_owned = explicit_api_key.map(str::to_string);
                let handle = tokio::spawn(async move {
                    let result = agent
                        .switch_to_endpoint(&ep_name, &root_buf, key_owned.as_deref())
                        .await;
                    BgTaskOutcome::ModelSwitchFinished { agent, result }
                });
                return Ok(SlashDispatch::Spawned(handle));
            }
            LocalTarget::Remove(ep_name) => {
                match crate::endpoints::remove_endpoint_profile_in(
                    &session::cricket_home(),
                    &ep_name,
                ) {
                    Ok(true) => app.push_notice(
                        NoticeKind::Info,
                        format!("Removed endpoint '{ep_name}' from config.toml."),
                    ),
                    Ok(false) => app.push_notice(
                        NoticeKind::Warning,
                        format!("Endpoint '{ep_name}' not found in config.toml."),
                    ),
                    Err(e) => app.push_notice(
                        NoticeKind::Error,
                        format!("Could not remove endpoint '{ep_name}': {e:#}"),
                    ),
                }
            }
            other => {
                let ollama_base = if agent.config().provider == crate::Provider::Ollama {
                    agent
                        .config()
                        .api_url
                        .as_deref()
                        .unwrap_or(local::DEFAULT_OLLAMA_BASE_URL)
                        .to_string()
                } else {
                    local::DEFAULT_OLLAMA_BASE_URL.to_string()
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
                        .to_string()
                } else {
                    local::DEFAULT_LLAMACPP_BASE_URL.to_string()
                };
                let requested_num_ctx = agent
                    .config()
                    .num_ctx
                    .unwrap_or(crate::llm::providers::DEFAULT_OLLAMA_NUM_CTX);
                let handle = tokio::spawn(async move {
                    let outcome = commands::probe_local_target(
                        &other,
                        &ollama_base,
                        &llamacpp_base,
                        requested_num_ctx,
                    )
                    .await;
                    BgTaskOutcome::LocalProbeFinished {
                        agent,
                        target: other,
                        outcome,
                        requested_num_ctx,
                    }
                });
                return Ok(SlashDispatch::Spawned(handle));
            }
        },
        SlashCommand::Auth(action) => {
            let needs_tty = matches!(action, AuthAction::Login { .. });
            let mutates = matches!(
                action,
                AuthAction::Login { .. } | AuthAction::Logout { .. }
            );
            if needs_tty {
                reader.stop_and_join();
                let _ = guard.suspend();
            }
            let res = commands::handle_auth_action(
                &action,
                agent.config().provider,
                agent.config().api_url.as_deref(),
                original_root,
                &session::cricket_home(),
                explicit_api_key,
                explicit_judge_key,
            )
            .await;
            if needs_tty {
                if let Err(e) = guard.resume() {
                    return Ok(SlashDispatch::Fatal(agent, e));
                }
                let (new_tx, new_rx) = mpsc::unbounded_channel();
                *input_tx = new_tx;
                *input_rx = new_rx;
                *reader = InputReader::spawn(input_tx.clone());
                app.kitty_redraw_epoch = app.kitty_redraw_epoch.wrapping_add(1);
                app.mark_dirty();
            }
            match res {
                Ok(msg) => {
                    app.push_notice(NoticeKind::Info, msg);
                    if mutates {
                        match agent
                            .refresh_auth(original_root, explicit_api_key, explicit_judge_key)
                            .await
                        {
                            Ok(true) => app.push_notice(
                                NoticeKind::Info,
                                "Refreshed active session credentials.",
                            ),
                            Ok(false) => {}
                            Err(e) => app.push_notice(
                                NoticeKind::Warning,
                                format!("Could not refresh session credentials: {e:#}"),
                            ),
                        }
                    }
                }
                Err(e) => app.push_notice(NoticeKind::Error, format!("Auth error: {e:#}")),
            }
        }
        SlashCommand::Setup(action) => match action {
            SetupAction::Show => {
                let loaded = config::load_user_config().ok();
                let path = config::user_config_path();
                app.push_notice(
                    NoticeKind::Info,
                    commands::format_setup_summary(
                        agent.config(),
                        agent.compact_threshold(),
                        loaded.as_ref(),
                        &path,
                        original_root,
                        explicit_api_key,
                        agent.active_endpoint(),
                    ),
                );
            }
            SetupAction::Save => {
                match crate::save_agent_defaults_to_config_in(
                    agent.config(),
                    agent.compact_threshold(),
                    agent.has_active_ssh_tunnel(),
                    agent.active_endpoint(),
                    &session::cricket_home(),
                ) {
                    Ok(msg) => app.push_notice(NoticeKind::Info, msg),
                    Err(e) => app.push_notice(
                        NoticeKind::Error,
                        format!("Could not save config.toml: {e:#}"),
                    ),
                }
            }
            SetupAction::Wizard => {
                reader.stop_and_join();
                let _ = guard.suspend();
                let res = crate::run_interactive_setup_wizard(
                    &mut agent,
                    original_root,
                    explicit_api_key,
                    explicit_judge_key,
                )
                .await;
                if let Err(e) = guard.resume() {
                    return Ok(SlashDispatch::Fatal(agent, e));
                }
                let (new_tx, new_rx) = mpsc::unbounded_channel();
                *input_tx = new_tx;
                *input_rx = new_rx;
                *reader = InputReader::spawn(input_tx.clone());
                app.kitty_redraw_epoch = app.kitty_redraw_epoch.wrapping_add(1);
                app.mark_dirty();
                match res {
                    Ok(()) => app.push_notice(NoticeKind::Info, "Setup updated."),
                    Err(e) => app.push_notice(NoticeKind::Warning, format!("Setup cancelled: {e:#}")),
                }
            }
        },
    }
    Ok(SlashDispatch::Done(agent))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::backend::TestBackend;
    use tokio::sync::oneshot;

    use crate::tui::app::{detect_git_branch, TuiApp};
    use crate::ui::{AgentEvent, ApprovalDecision, TelemetrySnapshot, VerifyGateStatus};

    fn render_to_string(app: &mut TuiApp, width: u16, height: u16) -> String {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|frame| render::draw(frame, app))
            .unwrap();
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..height {
            for x in 0..width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn sample_app() -> TuiApp {
        let mut telemetry = TelemetrySnapshot::default();
        telemetry.model = "mistral-small-latest".to_string();
        telemetry.provider = "Mistral".to_string();
        telemetry.context_tokens = 25_600;
        telemetry.context_window = 128_000;
        telemetry.cache_hit_rate = Some(0.82);
        telemetry.sandboxed = true;
        telemetry.verify_status = VerifyGateStatus::Verified;
        TuiApp::new(
            std::path::PathBuf::from("/tmp/cricket-demo"),
            telemetry,
            Some("cricket/phase4".to_string()),
        )
    }

    /// The transcript rows, without the frame around them.
    fn transcript_rows(app: &mut TuiApp, width: u16, height: u16) -> Vec<String> {
        render_to_string(app, width, height).lines()
            .skip(1)
            .take_while(|row| !row.starts_with('╰'))
            .map(|row| row.trim_matches(|c| "│║█".contains(c)).trim_end().to_string())
            .collect()
    }

    #[test]
    fn wrapped_lines_stay_inside_their_block() {
        let mut app = sample_app();
        app.apply_agent_event(AgentEvent::TextDelta {
            text: "Now the script prints a message:\n\n```text\nThis game needs a display to run\n```\n\n- a bullet that is too long\n12. a step that is too long".to_string(),
        });
        let rows = transcript_rows(&mut app, 30, 30);
        let end = rows.iter().rposition(|row| !row.is_empty()).unwrap();
        assert_eq!(rows[1..=end], [
            "   Now the script prints a",
            "   message:",
            "",
            "   ┌─ text",
            "   │ This game needs a",
            "   │ display to run",
            "   └─",
            "",
            "   • a bullet that is too",
            "     long",
            "   12. a step that is too",
            "       long",
        ]);
    }

    #[test]
    fn following_the_transcript_shows_its_last_line() {
        // Word wrapping needs more rows than the text's width divided by the screen's.
        let mut app = sample_app();
        let long = "extraordinarily longwinded paragraphs ".repeat(12);
        app.apply_agent_event(AgentEvent::TextDelta { text: format!("{long}\n\n{long}\n\nThe end.") });
        let rows = transcript_rows(&mut app, 40, 20);
        assert!(rows.iter().any(|row| row.trim() == "The end."), "{rows:#?}");
    }

    #[test]
    fn control_characters_never_reach_the_terminal() {
        let mut app = sample_app();
        app.apply_agent_event(AgentEvent::TextDelta { text: "```make\nall:\n\tcc \u{1b}[31mred\u{1b}[0m\r\n```".to_string() });
        let screen = render_to_string(&mut app, 60, 20);
        assert!(!screen.contains(|c: char| c.is_control() && c != '\n'), "{screen:?}");
        assert!(screen.contains("│     cc red"), "{screen}");
    }

    #[test]
    fn welcome_card_renders_orbitron_banner_wide_and_narrow() {
        // Wide terminal (>= 68 cols) renders multi-row Unicode quadrant Orbitron wordmark
        let mut wide_app = sample_app();
        let wide_screen = render_to_string(&mut wide_app, 100, 30);
        assert!(
            wide_screen.contains('█') || wide_screen.contains('▀') || wide_screen.contains('▄'),
            "expected multi-row Orbitron quadrant banner on wide terminal:\n{wide_screen}"
        );
        assert!(wide_screen.contains("Quickstart:"), "{wide_screen}");

        // Narrow terminal (< 68 cols) degrades cleanly to single-line "Cricket L I"
        let mut narrow_app = sample_app();
        let narrow_screen = render_to_string(&mut narrow_app, 60, 24);
        assert!(narrow_screen.contains("Cricket L I"), "{narrow_screen}");
    }

    #[test]
    fn dirty_gating_and_streaming_markdown_transcript_and_scrolling() {
        let mut app = sample_app();
        assert!(app.is_dirty());
        let _ = render_to_string(&mut app, 90, 20);
        app.clear_dirty();
        assert!(!app.is_dirty());

        // Idle tick must NOT dirty the app (prevents busy redraw loops)
        app.tick();
        assert!(!app.is_dirty());

        app.apply_agent_event(AgentEvent::TurnStarted {
            input: "Explain src/main.rs".into(),
        });
        assert!(app.is_dirty());
        assert!(app.is_busy());
        app.clear_dirty();

        // Busy tick DOES mark dirty for spinner animation
        app.tick();
        assert!(app.is_dirty());
        app.clear_dirty();

        app.apply_agent_event(AgentEvent::TextDelta {
            text: "# Summary\n\n".into(),
        });
        app.apply_agent_event(AgentEvent::TextDelta {
            text: "Uses `ratatui` and **crossterm**.\n".into(),
        });
        // Add enough lines to overflow the viewport for scrolling test
        for i in 1..=30 {
            app.apply_agent_event(AgentEvent::TextDelta {
                text: format!("- bullet line {i}\n"),
            });
        }
        app.apply_agent_event(AgentEvent::StreamFinished {
            had_text: true,
            trailing_note: None,
        });
        app.apply_agent_event(AgentEvent::TurnFinished {
            succeeded: true,
            unverified: false,
        });
        assert!(!app.is_busy());

        let bottom_screen = render_to_string(&mut app, 90, 20);
        assert!(bottom_screen.contains("bullet line 30"), "{bottom_screen}");
        assert!(app.follow_bottom);

        // PageUp detaches from bottom and scrolls up
        app.handle_key(key(KeyCode::PageUp));
        app.handle_key(key(KeyCode::PageUp));
        app.handle_key(key(KeyCode::PageUp));
        assert!(!app.follow_bottom);
        let top_screen = render_to_string(&mut app, 90, 20);
        assert!(top_screen.contains("Summary"), "{top_screen}");
        assert!(top_screen.contains("SCROLLED"), "{top_screen}");
    }

    #[test]
    fn collapsible_tool_call_and_reasoning_blocks_toggle_via_ctrl_o_and_ctrl_t() {
        let mut app = sample_app();
        app.apply_agent_event(AgentEvent::TurnStarted {
            input: "check code".into(),
        });
        app.apply_agent_event(AgentEvent::ReasoningDelta {
            text: "secret thought line 1\nsecret thought line 2".into(),
        });
        app.apply_agent_event(AgentEvent::ToolCallStarted {
            id: "tc1".into(),
            name: "read_file".into(),
            args_summary: "path=\"src/main.rs\"".into(),
        });
        app.apply_agent_event(AgentEvent::ToolCallFinished {
            id: "tc1".into(),
            name: "read_file".into(),
            ok: true,
            duration_ms: 42,
            output_preview: "1:abcd|fn main() {}".into(),
        });

        // Collapsed by default: headers visible, bodies hidden
        let collapsed = render_to_string(&mut app, 100, 24);
        assert!(collapsed.contains("Thinking"), "{collapsed}");
        assert!(collapsed.contains("read_file"), "{collapsed}");
        assert!(!collapsed.contains("secret thought line 1"), "{collapsed}");
        assert!(!collapsed.contains("fn main() {}"), "{collapsed}");

        // Ctrl-T expands reasoning block
        app.handle_key(ctrl('t'));
        let reasoning_open = render_to_string(&mut app, 100, 24);
        assert!(reasoning_open.contains("secret thought line 1"), "{reasoning_open}");
        assert!(!reasoning_open.contains("fn main() {}"), "{reasoning_open}");

        // Ctrl-O expands tool-call output preview
        app.handle_key(ctrl('o'));
        let both_open = render_to_string(&mut app, 100, 24);
        assert!(both_open.contains("secret thought line 1"), "{both_open}");
        assert!(both_open.contains("fn main() {}"), "{both_open}");

        // Toggle back closed
        app.handle_key(ctrl('t'));
        app.handle_key(ctrl('o'));
        let closed_again = render_to_string(&mut app, 100, 24);
        assert!(!closed_again.contains("secret thought line 1"), "{closed_again}");
        assert!(!closed_again.contains("fn main() {}"), "{closed_again}");

        // Resuming saved messages restores assistant reasoning blocks too
        let mut resumed_app = sample_app();
        resumed_app.load_messages(&[
            crate::llm::Message::new("user", "explain"),
            crate::llm::Message::new("assistant", "done")
                .with_reasoning(Some("restored thinking trace".to_string())),
        ]);
        let resumed_collapsed = render_to_string(&mut resumed_app, 100, 24);
        assert!(resumed_collapsed.contains("Thinking"), "{resumed_collapsed}");
        assert!(!resumed_collapsed.contains("restored thinking trace"), "{resumed_collapsed}");
        resumed_app.handle_key(ctrl('t'));
        let resumed_open = render_to_string(&mut resumed_app, 100, 24);
        assert!(resumed_open.contains("restored thinking trace"), "{resumed_open}");
    }

    #[test]
    fn approval_modal_scrolls_and_answers_y_n_a_e_over_oneshot() {
        let long_diff: String = (1..=60)
            .map(|i| format!("+added diff line {i}\n"))
            .collect();

        // [y] approve once + scrolling
        let mut app = sample_app();
        app.busy = true;
        let (tx, mut rx) = oneshot::channel();
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve edit?".into(),
            tool_name: "edit_file".into(),
            args_summary: "path=\"src/lib.rs\"".into(),
            preview: Some(long_diff.clone()),
            colored_preview: None,
            session_choices: true,
            response_tx: tx,
        });
        let modal_view = render_to_string(&mut app, 100, 28);
        assert!(modal_view.contains("Approval Required"), "{modal_view}");
        assert!(modal_view.contains("added diff line 1"), "{modal_view}");
        assert!(modal_view.contains("[y]"), "{modal_view}");

        // Scroll down inside modal
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::PageDown));
        let scrolled_view = render_to_string(&mut app, 100, 28);
        assert!(scrolled_view.contains("added diff line 25"), "{scrolled_view}");

        app.handle_key(key(KeyCode::Char('y')));
        assert_eq!(rx.try_recv().unwrap(), ApprovalDecision::ApproveOnce);
        assert!(app.approval_modal.is_none());

        // [n] deny
        let (tx, mut rx) = oneshot::channel();
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "command=\"rm -rf foo\"".into(),
            preview: Some("$ rm -rf foo".into()),
            colored_preview: None,
            session_choices: true,
            response_tx: tx,
        });
        app.handle_key(key(KeyCode::Char('n')));
        assert_eq!(rx.try_recv().unwrap(), ApprovalDecision::Deny);

        // [a] approve session
        let (tx, mut rx) = oneshot::channel();
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "write_file".into(),
            args_summary: "path=\"a.rs\"".into(),
            preview: Some("+fn a() {}".into()),
            colored_preview: None,
            session_choices: true,
            response_tx: tx,
        });
        app.handle_key(key(KeyCode::Char('a')));
        assert_eq!(rx.try_recv().unwrap(), ApprovalDecision::ApproveAllSession);

        // [e] deny with edit/feedback note
        let (tx, mut rx) = oneshot::channel();
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "edit_file".into(),
            args_summary: "path=\"a.rs\"".into(),
            preview: Some("-x\n+y".into()),
            colored_preview: None,
            session_choices: true,
            response_tx: tx,
        });
        app.handle_key(key(KeyCode::Char('e')));
        let fb_view = render_to_string(&mut app, 100, 28);
        assert!(fb_view.contains("Feedback"), "{fb_view}");
        for c in "use z instead".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        app.handle_key(key(KeyCode::Enter));
        assert_eq!(
            rx.try_recv().unwrap(),
            ApprovalDecision::DenyWithFeedback("use z instead".to_string())
        );
    }

    #[test]
    fn slash_command_popup_and_at_file_fuzzy_popup_filter_and_select() {
        let mut app = sample_app();
        app.set_workspace_files_for_test(vec![
            "Cargo.toml".into(),
            "src/agent.rs".into(),
            "src/main.rs".into(),
            "src/tui/render.rs".into(),
        ]);

        // Typing "/mod" opens filtered `/` command popup matching `/model`
        for c in "/mod".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        assert!(app.slash_popup.is_some());
        let slash_view = render_to_string(&mut app, 100, 28);
        assert!(slash_view.contains("/model"), "{slash_view}");
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(
            action,
            TuiAction::RunSlashCommand(SlashCommand::Model(ModelAction::Show))
        );

        // Typing "inspect @trn" opens `@` fuzzy file popup matching `src/tui/render.rs`
        for c in "inspect @trn".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        let popup = app.file_popup.as_ref().expect("file popup should be open");
        assert!(
            popup.matches.iter().any(|p| p == "src/tui/render.rs"),
            "matches: {:?}",
            popup.matches
        );
        let file_view = render_to_string(&mut app, 100, 28);
        assert!(file_view.contains("src/tui/render.rs"), "{file_view}");

        // Tab inserts selected relative path
        app.handle_key(key(KeyCode::Tab));
        assert!(app.file_popup.is_none());
        assert_eq!(app.composer.text(), "inspect src/tui/render.rs ");
    }

    #[test]
    fn interactive_model_and_sessions_pickers_filter_navigate_and_select() {
        let mut app = sample_app();

        // /model picker
        app.open_model_picker(CatalogProvider::Mistral, "mistral-small-latest", &[]);
        let view = render_to_string(&mut app, 100, 28);
        assert!(view.contains("Select Model"), "{view}");
        assert!(view.contains("mistral-small-latest"), "{view}");

        for c in "qwen3-coder".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        let filtered_view = render_to_string(&mut app, 100, 28);
        assert!(filtered_view.contains("qwen/qwen3-coder"), "{filtered_view}");
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(
            action,
            TuiAction::SelectModel("openrouter:qwen/qwen3-coder".to_string())
        );
        assert!(app.picker_modal.is_none());

        // /sessions picker
        let sessions = vec![
            session::SessionMeta {
                id: "sess-aaa".into(),
                title: Some("Parser Work".into()),
                model: "mistral-small-latest".into(),
                updated_at: 200,
                message_count: 8,
                preview: "Fix parser bug".into(),
            },
            session::SessionMeta {
                id: "sess-bbb".into(),
                title: None,
                model: "devstral-small-latest".into(),
                updated_at: 100,
                message_count: 3,
                preview: "Add TUI modal".into(),
            },
        ];
        app.open_sessions_picker(&sessions, "sess-aaa");
        let sview = render_to_string(&mut app, 110, 28);
        assert!(sview.contains("Sessions"), "{sview}");
        assert!(sview.contains("Parser Work"), "{sview}");
        assert!(sview.contains("Fix parser bug"), "{sview}");
        app.handle_key(key(KeyCode::Down));
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(action, TuiAction::ResumeSession("sess-bbb".to_string()));
    }

    #[test]
    fn multiline_composer_editing_and_bracketed_paste_preserve_newlines() {
        let mut app = sample_app();

        // Type first line, insert newline with Shift+Enter, type second line
        for c in "line one".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        for c in "line two".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        assert_eq!(app.composer.text(), "line one\nline two");
        assert_eq!(app.composer.line_count(), 2);

        // Bracketed paste with CRLF inserts newlines without submitting
        app.handle_paste("\r\npasted A\npasted B");
        assert_eq!(app.composer.text(), "line one\nline two\npasted A\npasted B");
        assert_eq!(app.composer.line_count(), 4);

        // Plain Enter submits the full multi-line prompt
        let action = app.handle_key(key(KeyCode::Enter));
        assert_eq!(
            action,
            TuiAction::SubmitPrompt("line one\nline two\npasted A\npasted B".to_string())
        );
        assert!(app.composer.is_empty());
    }

    #[test]
    fn live_telemetry_footer_displays_model_worktree_sandbox_ctx_cache_and_verify() {
        let mut app = sample_app();
        let screen = render_to_string(&mut app, 120, 24);
        assert!(screen.contains("mistral-small-latest"), "{screen}");
        assert!(screen.contains("wt:cricket/phase4"), "{screen}");
        assert!(screen.contains("SANDBOX"), "{screen}");
        assert!(screen.contains("ctx 20%"), "{screen}");
        assert!(screen.contains("cache 82%"), "{screen}");
        assert!(screen.contains("verify:verified"), "{screen}");

        // Update telemetry dynamically and verify redraw reflects changes
        app.telemetry.plan_mode = true;
        app.telemetry.verify_status = VerifyGateStatus::Pending(3);
        app.telemetry.cache_hit_rate = None;
        let updated = render_to_string(&mut app, 120, 24);
        assert!(updated.contains("PLAN"), "{updated}");
        assert!(updated.contains("verify:3 pending"), "{updated}");
        assert!(updated.contains("cache n/a"), "{updated}");
    }

    #[test]
    fn git_branch_detection_reads_head_without_subprocess() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".git/HEAD"), "ref: refs/heads/feature/tui\n").unwrap();
        assert_eq!(
            detect_git_branch(dir.path()).as_deref(),
            Some("feature/tui")
        );
    }

    #[test]
    fn workspace_file_index_skips_ignored_dirs_and_secrets() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::create_dir_all(dir.path().join("target")).unwrap();
        std::fs::create_dir_all(dir.path().join("node_modules/pkg")).unwrap();
        std::fs::write(dir.path().join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir.path().join(".env"), "SECRET=1\n").unwrap();
        std::fs::write(dir.path().join("key.mistral"), "secret-key\n").unwrap();
        std::fs::write(dir.path().join(".git/config"), "[core]\n").unwrap();
        std::fs::write(dir.path().join("target/out.bin"), "bin").unwrap();
        std::fs::write(dir.path().join("node_modules/pkg/index.js"), "js").unwrap();

        let files = crate::tui::app::collect_workspace_files(dir.path());
        assert_eq!(files, vec!["src/main.rs".to_string()]);
    }

    #[test]
    fn ctrl_c_cancels_when_busy_clears_composer_when_nonempty_and_quits_when_empty() {
        let mut app = sample_app();

        // Busy -> cancels active turn without quitting
        app.busy = true;
        assert_eq!(app.handle_key(ctrl('c')), TuiAction::CancelTurn);

        // Idle with text -> clears composer
        app.busy = false;
        app.composer.set_text("draft text");
        assert_eq!(app.handle_key(ctrl('c')), TuiAction::None);
        assert!(app.composer.is_empty());

        // Idle with empty composer -> quits
        assert_eq!(app.handle_key(ctrl('c')), TuiAction::Quit);
    }

    #[test]
    fn about_notice_and_local_picker_render_cleanly() {
        let mut app = sample_app();
        app.push_notice(NoticeKind::About, "Cricket v0.1.0\nActive: mistral");
        let about_view = render_to_string(&mut app, 90, 26);
        assert!(
            about_view.contains('█') || about_view.contains('▀') || about_view.contains('▄'),
            "expected Orbitron banner inside /about notice:\n{about_view}"
        );
        assert!(about_view.contains("Cricket v0.1.0"), "{about_view}");

        let choice = crate::local::LocalChoice {
            provider: crate::Provider::Ollama,
            catalog_provider: CatalogProvider::Ollama,
            model: "qwen2.5-coder:7b".to_string(),
            api_url: Some("http://127.0.0.1:11434/api/chat".to_string()),
            num_ctx: 16_384,
            compact_threshold: 8_000,
            supports_tools: Some(true),
            warnings: Vec::new(),
            summary_line: "ollama qwen2.5-coder:7b (16k ctx, tools)".to_string(),
            endpoint_name: None,
        };
        app.open_local_picker(vec![choice]);
        let local_view = render_to_string(&mut app, 100, 26);
        assert!(local_view.contains("Local Models"), "{local_view}");
        assert!(local_view.contains("ollama:qwen2.5-coder:7b"), "{local_view}");
        match app.handle_key(key(KeyCode::Enter)) {
            TuiAction::SelectLocalTarget(target) => {
                assert_eq!(target.provider, crate::Provider::Ollama);
                assert_eq!(target.model, "qwen2.5-coder:7b");
            }
            other => panic!("expected SelectLocalTarget, got {other:?}"),
        }
    }

    #[test]
    fn diff_modal_and_undo_preview_modal_render_scroll_and_confirm() {
        let mut app = sample_app();

        // /diff viewer modal renders styled diff, copies on 'y', closes on Esc
        let mut diff_lines = vec![
            "--- a/src/main.rs".to_string(),
            "+++ b/src/main.rs".to_string(),
            "@@ -1,2 +1,2 @@".to_string(),
            "-old line".to_string(),
            "+new line".to_string(),
        ];
        for i in 0..25 {
            diff_lines.push(format!("+extra line {i}"));
        }
        app.open_diff_modal(diff_lines);
        let diff_view = render_to_string(&mut app, 100, 24);
        assert!(diff_view.contains("Workspace Diff"), "{diff_view}");
        assert!(diff_view.contains("+new line"), "{diff_view}");
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.viewer_modal.as_ref().unwrap().scroll, 1);
        match app.handle_key(key(KeyCode::Char('y'))) {
            TuiAction::CopyToClipboard { text, label } => {
                assert!(text.contains("+new line"));
                assert!(label.contains("workspace diff"));
            }
            other => panic!("expected CopyToClipboard, got {other:?}"),
        }
        app.handle_key(key(KeyCode::Esc));
        assert!(app.viewer_modal.is_none());

        // /undo preview modal shows restored/removed files, confirms on 'y', cancels on 'n'
        let preview = crate::git_undo::UndoPreview {
            restored: vec!["src/main.rs".into()],
            removed: vec!["tmp_gen.rs".into()],
            diff_lines: vec!["-bad".into(), "+good".into()],
        };
        app.open_undo_preview_modal(preview.clone());
        let undo_view = render_to_string(&mut app, 100, 24);
        assert!(undo_view.contains("Undo Preview"), "{undo_view}");
        assert!(undo_view.contains("src/main.rs"), "{undo_view}");
        assert!(undo_view.contains("tmp_gen.rs"), "{undo_view}");
        assert_eq!(app.handle_key(key(KeyCode::Char('n'))), TuiAction::None);
        assert!(app.viewer_modal.is_none());

        app.open_undo_preview_modal(preview);
        assert_eq!(app.handle_key(key(KeyCode::Char('y'))), TuiAction::ConfirmUndo);
        assert!(app.viewer_modal.is_none());
    }

    #[test]
    fn sessions_picker_supports_inline_rename_and_delete_confirmation() {
        let mut app = sample_app();
        let sessions = vec![
            session::SessionMeta {
                id: "sess-active".into(),
                title: Some("Active Task".into()),
                model: "mistral-small-latest".into(),
                updated_at: 200,
                message_count: 4,
                preview: "Current".into(),
            },
            session::SessionMeta {
                id: "sess-old".into(),
                title: None,
                model: "devstral-small-latest".into(),
                updated_at: 100,
                message_count: 2,
                preview: "Earlier".into(),
            },
        ];
        app.open_sessions_picker(&sessions, "sess-active");

        // Trying to delete the active session is blocked with a clear hint
        assert_eq!(app.handle_key(ctrl('d')), TuiAction::None);
        let blocked_view = render_to_string(&mut app, 110, 26);
        assert!(blocked_view.contains("Cannot delete the active session"), "{blocked_view}");

        // Move to inactive session, trigger inline rename with Ctrl-R
        app.handle_key(key(KeyCode::Down));
        app.handle_key(ctrl('r'));
        let ren_view = render_to_string(&mut app, 110, 26);
        assert!(ren_view.contains("Rename sess-old"), "{ren_view}");
        for c in "Refactor TUI".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            TuiAction::RenameSession {
                id: "sess-old".to_string(),
                title: Some("Refactor TUI".to_string()),
                from_picker: true,
            }
        );

        // Trigger delete confirmation with Ctrl-D, confirm with 'y'
        app.handle_key(ctrl('d'));
        let del_view = render_to_string(&mut app, 110, 26);
        assert!(del_view.contains("Delete session"), "{del_view}");
        assert_eq!(
            app.handle_key(key(KeyCode::Char('y'))),
            TuiAction::DeleteSession {
                id: "sess-old".to_string(),
                from_picker: true,
            }
        );
    }

    #[test]
    fn ctrl_y_copies_latest_code_block_and_footer_shows_tps_and_cost() {
        let mut app = sample_app();
        app.telemetry.tokens_per_sec = Some(54.2);
        app.telemetry.estimated_cost_usd = Some(0.0038);
        app.telemetry.is_local = false;

        let screen = render_to_string(&mut app, 130, 24);
        assert!(screen.contains("54.2 tok/s"), "{screen}");
        assert!(screen.contains("~$0.0038"), "{screen}");

        // Switch to local model telemetry -> displays `local` instead of cost
        app.telemetry.is_local = true;
        app.telemetry.estimated_cost_usd = Some(0.0);
        let local_screen = render_to_string(&mut app, 130, 24);
        assert!(local_screen.contains("local"), "{local_screen}");
        assert!(!local_screen.contains("~$0.0038"), "{local_screen}");

        // Ctrl-Y copies latest fenced code block from transcript
        app.apply_agent_event(AgentEvent::AssistantMessage {
            text: "Try:\n```rust\nprintln!(\"hi\");\n```\n".into(),
            interim: false,
        });
        match app.handle_key(ctrl('y')) {
            TuiAction::CopyToClipboard { text, label } => {
                assert_eq!(text, "println!(\"hi\");");
                assert!(label.contains("latest rust code block"), "{label}");
            }
            other => panic!("expected CopyToClipboard, got {other:?}"),
        }
    }

    #[test]
    fn kitty_logo_reserves_blank_rows_when_uncovered_and_falls_back_to_blocks_otherwise() {
        let mut app = sample_app();
        app.kitty_graphics_enabled = true;

        // 1. Wide uncovered welcome card -> reserves blank rows and reports KittyLogoSlot
        let wide_kitty = render_to_string(&mut app, 100, 26);
        let slot = app
            .active_kitty_slot
            .expect("expected active KittyLogoSlot on wide uncovered welcome card");
        assert_eq!(slot.col, 2);
        assert_eq!(slot.row, 2);
        assert_eq!(slot.rows as usize, crate::banner::quadrant_dimensions().1);
        assert!(
            !wide_kitty.contains('▙') && !wide_kitty.contains('▛'),
            "reserved Kitty rows should be blank, not quadrant blocks:\n{wide_kitty}"
        );

        // 2. Opening a `/` popup covers the viewport -> disables Kitty slot and restores blocks
        app.handle_key(key(KeyCode::Char('/')));
        assert!(app.slash_popup.is_some());
        let covered = render_to_string(&mut app, 100, 26);
        assert!(app.active_kitty_slot.is_none());
        assert!(
            covered.contains('█') || covered.contains('▀') || covered.contains('▄'),
            "expected block fallback when popup is open:\n{covered}"
        );

        // 3. Narrow terminal (< 68 cols) -> disables Kitty slot and shows compact wordmark
        app.handle_key(key(KeyCode::Esc));
        app.composer.clear();
        let narrow = render_to_string(&mut app, 60, 26);
        assert!(app.active_kitty_slot.is_none());
        assert!(narrow.contains("Cricket L I"), "{narrow}");

        // 4. `/about` notice reserves Kitty slot when fully visible, falls back when scrolled off
        app.push_notice(NoticeKind::About, "Cricket v0.1.0\nActive: mistral");
        let _about_full = render_to_string(&mut app, 100, 26);
        assert!(
            app.active_kitty_slot.is_some(),
            "expected active KittyLogoSlot for fully visible /about notice"
        );

        // Push enough lines below `/about` that scrolling to the bottom clips the logo
        for i in 0..30 {
            app.push_notice(NoticeKind::Info, format!("line {i}"));
        }
        let _scrolled = render_to_string(&mut app, 100, 26);
        assert!(
            app.active_kitty_slot.is_none(),
            "KittyLogoSlot must clear when /about logo scrolls out of view"
        );
    }

    #[test]
    fn cross_terminal_matrix_verifies_kitty_fallback_and_osc52_passthrough() {
        struct TerminalProfile {
            name: &'static str,
            kitty_window_id: Option<&'static str>,
            term: Option<&'static str>,
            term_program: Option<&'static str>,
            konsole_version: Option<&'static str>,
            tmux: Option<&'static str>,
            sty: Option<&'static str>,
            expect_kitty: bool,
            expect_osc52_prefix: &'static str,
        }

        let profiles = [
            TerminalProfile {
                name: "Kitty",
                kitty_window_id: Some("1"),
                term: Some("xterm-kitty"),
                term_program: None,
                konsole_version: None,
                tmux: None,
                sty: None,
                expect_kitty: true,
                expect_osc52_prefix: "\x1b]52;c;",
            },
            TerminalProfile {
                name: "Ghostty",
                kitty_window_id: None,
                term: Some("xterm-ghostty"),
                term_program: Some("ghostty"),
                konsole_version: None,
                tmux: None,
                sty: None,
                expect_kitty: true,
                expect_osc52_prefix: "\x1b]52;c;",
            },
            TerminalProfile {
                name: "WezTerm",
                kitty_window_id: None,
                term: Some("xterm-256color"),
                term_program: Some("WezTerm"),
                konsole_version: None,
                tmux: None,
                sty: None,
                expect_kitty: true,
                expect_osc52_prefix: "\x1b]52;c;",
            },
            TerminalProfile {
                name: "Konsole",
                kitty_window_id: None,
                term: Some("xterm-256color"),
                term_program: None,
                konsole_version: Some("241201"),
                tmux: None,
                sty: None,
                expect_kitty: true,
                expect_osc52_prefix: "\x1b]52;c;",
            },
            TerminalProfile {
                name: "Alacritty",
                kitty_window_id: None,
                term: Some("alacritty"),
                term_program: Some("Alacritty"),
                konsole_version: None,
                tmux: None,
                sty: None,
                expect_kitty: false,
                expect_osc52_prefix: "\x1b]52;c;",
            },
            TerminalProfile {
                name: "tmux",
                kitty_window_id: Some("1"),
                term: Some("tmux-256color"),
                term_program: Some("ghostty"),
                konsole_version: Some("241201"),
                tmux: Some("/tmp/tmux-1000/default,123,0"),
                sty: None,
                expect_kitty: false,
                expect_osc52_prefix: "\x1bPtmux;\x1b\x1b]52;c;",
            },
            TerminalProfile {
                name: "screen",
                kitty_window_id: None,
                term: Some("screen-256color"),
                term_program: None,
                konsole_version: None,
                tmux: None,
                sty: Some("1234.pts-0"),
                expect_kitty: false,
                expect_osc52_prefix: "\x1bP\x1b]52;c;",
            },
        ];

        for prof in profiles {
            let detected = crate::banner::supports_kitty_graphics_env(
                prof.kitty_window_id,
                prof.term,
                prof.term_program,
                prof.konsole_version,
                prof.tmux,
                prof.sty,
                None,
                None,
            );
            assert_eq!(detected, prof.expect_kitty, "profile {}", prof.name);

            let mut app = sample_app();
            app.kitty_graphics_enabled = detected;
            let frame = render_to_string(&mut app, 100, 26);
            assert_eq!(
                app.active_kitty_slot.is_some(),
                prof.expect_kitty,
                "KittyLogoSlot mismatch for {}",
                prof.name
            );
            if !prof.expect_kitty {
                assert!(
                    frame.contains('█') || frame.contains('▀') || frame.contains('▄'),
                    "expected block fallback for {}:\n{frame}",
                    prof.name
                );
            }

            let osc52 = clipboard::encode_osc52_sequence(
                "fn main() {}",
                prof.tmux.is_some(),
                prof.tmux.is_none() && prof.sty.is_some(),
            )
            .unwrap();
            assert!(
                osc52.starts_with(prof.expect_osc52_prefix),
                "OSC 52 prefix mismatch for {}: {osc52:?}",
                prof.name
            );
        }
    }

    #[test]
    fn resize_sweep_and_long_transcript_scroll_stay_fast_and_panic_free() {
        let mut app = sample_app();
        app.kitty_graphics_enabled = true;

        // Sweep tiny -> huge dimensions across Welcome Card and every modal type.
        let sizes = [(8, 4), (20, 8), (60, 20), (80, 24), (120, 40), (200, 50)];
        for (w, h) in sizes {
            let _ = render_to_string(&mut app, w, h);
        }
        app.open_diff_modal(vec!["--- a/x.rs".into(), "+++ b/x.rs".into(), "+ok".into()]);
        for (w, h) in sizes {
            let _ = render_to_string(&mut app, w, h);
            assert!(app.active_kitty_slot.is_none());
        }
        app.handle_key(key(KeyCode::Esc));

        app.open_model_picker(CatalogProvider::Mistral, "mistral-small-latest", &[]);
        for (w, h) in sizes {
            let _ = render_to_string(&mut app, w, h);
            assert!(app.active_kitty_slot.is_none());
        }
        app.handle_key(key(KeyCode::Esc));

        // Populate a 1,500-line transcript with markdown, code blocks, reasoning, and tool calls.
        app.clear_transcript();
        for i in 0..100 {
            app.apply_agent_event(AgentEvent::TurnStarted {
                input: format!("Step {i}: inspect module_{i}.rs"),
            });
            app.apply_agent_event(AgentEvent::ReasoningDelta {
                text: format!("Analyzing dependencies for module_{i}\nChecking signatures."),
            });
            app.apply_agent_event(AgentEvent::ToolCallStarted {
                id: format!("tc-{i}"),
                name: "read_file".into(),
                args_summary: format!("path=\"src/module_{i}.rs\""),
            });
            app.apply_agent_event(AgentEvent::ToolCallFinished {
                id: format!("tc-{i}"),
                name: "read_file".into(),
                ok: true,
                duration_ms: 12,
                output_preview: format!("1:ab|pub fn work_{i}() -> usize {{ {i} }}\n2:cd|// ok"),
            });
            app.apply_agent_event(AgentEvent::AssistantMessage {
                text: format!(
                    "### Module {i}\n\nUpdated `module_{i}.rs`:\n```rust\npub fn work_{i}() -> usize {{\n    {i}\n}}\n```\n- Verified\n- Ready\n"
                ),
                interim: false,
            });
        }

        // First render at bottom, verify total lines > 1000 and scrolling works cleanly.
        let started = std::time::Instant::now();
        let bottom = render_to_string(&mut app, 110, 32);
        assert!(app.last_total_lines >= 1000, "got {} lines", app.last_total_lines);
        assert!(bottom.contains("Module 99"), "{bottom}");

        // Scroll up multiple pages, toggle tools/reasoning, then jump back to bottom.
        for _ in 0..10 {
            app.handle_key(key(KeyCode::PageUp));
            let _ = render_to_string(&mut app, 110, 32);
        }
        assert!(!app.follow_bottom);
        app.handle_key(ctrl('o'));
        let _ = render_to_string(&mut app, 110, 32);
        app.handle_key(ctrl('t'));
        let _ = render_to_string(&mut app, 110, 32);
        app.handle_key(key(KeyCode::Esc));
        let back_bottom = render_to_string(&mut app, 110, 32);
        assert!(app.follow_bottom);
        assert!(back_bottom.contains("Module 99"));
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "15 renders of 1000+ line transcript took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn render_cursor_positions_saturate_above_u16_max_without_wrapping() {
        // Length 65,536 would truncate to 0 under a bare `as u16`, placing the cursor at column 0
        // instead of clamping to the right edge of the input area.
        let overflow_str = "a".repeat(65_536);

        // 1. Composer horizontal cursor with 65,536-char line
        let mut app = sample_app();
        app.composer.set_text(overflow_str.clone());
        let backend = TestBackend::new(80, 20);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        assert_eq!(
            pos.x, 78,
            "composer cursor_x should clamp to inner right edge (78), not wrap to 1: {pos:?}"
        );

        // 2. Composer vertical scroll & cursor with > 65,536 lines
        app.composer.set_text("\n".repeat(65_540));
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        assert!(
            pos.y < 20,
            "composer cursor_y must remain inside frame bounds: {pos:?}"
        );

        // 3. ApprovalModal feedback_input with 65,536 chars
        let (tx, _rx) = oneshot::channel();
        app.composer.clear();
        app.approval_modal = Some(crate::tui::app::ApprovalModal {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "cmd".into(),
            preview_lines: vec!["$ echo hi".into()],
            scroll: 0,
            session_choices: false,
            feedback_mode: true,
            feedback_input: overflow_str.clone(),
            response_tx: Some(tx),
        });
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        // Centered modal width is 84% of 80 (~67 cols), so inner left edge is ~8 and right edge is > 60.
        assert!(
            pos.x > 50,
            "approval feedback cursor_x should clamp to right edge, not wrap to left edge: {pos:?}"
        );
        app.approval_modal = None;

        // 4. PickerModal filter with 65,536 chars
        app.open_model_picker(CatalogProvider::Mistral, "mistral-small-latest", &[]);
        app.picker_modal.as_mut().unwrap().filter = overflow_str.clone();
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        assert!(
            pos.x > 50,
            "picker filter cursor_x should clamp to right edge, not wrap to left edge: {pos:?}"
        );

        // 5. PickerModal rename_mode input with 65,536 chars
        app.picker_modal.as_mut().unwrap().rename_mode =
            Some(crate::tui::app::SessionRenameState {
                session_id: "sess-1234567890".into(),
                input: overflow_str,
            });
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        assert!(
            pos.x > 50,
            "picker rename cursor_x should clamp to right edge, not wrap to left edge: {pos:?}"
        );
        app.picker_modal = None;

        // 6. ViewerModal with 65,537 lines scrolled to u16::MAX renders without panic
        app.open_diff_modal(vec!["+line".to_string(); 65_537]);
        app.handle_key(key(KeyCode::End));
        assert_eq!(app.viewer_modal.as_ref().unwrap().scroll, u16::MAX);
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
    }

    #[test]
    fn resume_terminal_steps_restores_terminal_on_partial_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Failure on enable_raw -> no restore needed, returns Err.
        let restored = AtomicUsize::new(0);
        let err = resume_terminal_steps(
            || Err(io::Error::other("raw mode failed")),
            || unreachable!("enter_alt must not run if enable_raw fails"),
            || unreachable!("clear_term must not run if enable_raw fails"),
            || {
                restored.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap_err();
        assert_eq!(restored.load(Ordering::SeqCst), 0);
        assert!(format!("{err:#}").contains("raw mode"), "{err:#}");

        // Failure on enter_alt after enable_raw succeeded -> restore MUST run.
        let restored = AtomicUsize::new(0);
        let err = resume_terminal_steps(
            || Ok(()),
            || Err(io::Error::other("alt screen failed")),
            || unreachable!("clear_term must not run if enter_alt fails"),
            || {
                restored.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap_err();
        assert_eq!(restored.load(Ordering::SeqCst), 1);
        assert!(format!("{err:#}").contains("alternate screen"), "{err:#}");

        // Failure on clear_term after enable_raw & enter_alt succeeded -> restore MUST run.
        let restored = AtomicUsize::new(0);
        let err = resume_terminal_steps(
            || Ok(()),
            || Ok(()),
            || Err(io::Error::other("clear failed")),
            || {
                restored.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap_err();
        assert_eq!(restored.load(Ordering::SeqCst), 1);
        assert!(format!("{err:#}").contains("clear terminal"), "{err:#}");

        // All steps succeed -> restore MUST NOT run, returns Ok(()).
        let restored = AtomicUsize::new(0);
        resume_terminal_steps(
            || Ok(()),
            || Ok(()),
            || Ok(()),
            || {
                restored.fetch_add(1, Ordering::SeqCst);
            },
        )
        .unwrap();
        assert_eq!(restored.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn wide_unicode_cursor_and_horizontal_scroll_work_in_composer_and_modals() {
        let mut app = sample_app();
        let backend = TestBackend::new(40, 20);
        let mut terminal = Terminal::new(backend).unwrap();

        // 1. Composer with CJK + emoji wide characters: "你好🚀" = 3 chars, 6 display cols.
        //    Inner x starts at 1, so cursor_x must be 1 + 6 = 7 (not 1 + 3 = 4).
        app.composer.set_text("你好🚀");
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        assert_eq!(pos.x, 7, "wide unicode cursor_x should be 7, got {pos:?}");

        // 2. Composer with long line exceeding inner width (38 cols) scrolls horizontally
        //    so the tail is visible and cursor stays on the right edge (38).
        let long = format!("{}TAIL_VISIBLE", "x".repeat(60));
        app.composer.set_text(long);
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let pos = terminal.get_cursor_position().unwrap();
        assert_eq!(pos.x, 38, "long composer line cursor should sit at right edge");
        let rendered = render_to_string(&mut app, 40, 20);
        assert!(
            rendered.contains("TAIL_VISIBLE"),
            "composer should scroll horizontally to show tail:\n{rendered}"
        );

        // 3. ApprovalModal feedback_input: wide unicode cursor + long-line scroll.
        app.composer.clear();
        let (tx, _rx) = oneshot::channel();
        app.approval_modal = Some(crate::tui::app::ApprovalModal {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "cmd".into(),
            preview_lines: vec!["$ echo hi".into()],
            scroll: 0,
            session_choices: false,
            feedback_mode: true,
            feedback_input: "ab".into(),
            response_tx: Some(tx),
        });
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let ascii_pos = terminal.get_cursor_position().unwrap();
        // Replace "ab" (2 cols) with "你好" (2 chars, 4 cols): cursor must shift +2 cols.
        app.approval_modal.as_mut().unwrap().feedback_input = "你好".into();
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let cjk_pos = terminal.get_cursor_position().unwrap();
        assert_eq!(
            cjk_pos.x,
            ascii_pos.x + 2,
            "approval feedback CJK cursor should advance by 2 cols over 2 ASCII chars"
        );
        app.approval_modal.as_mut().unwrap().feedback_input =
            format!("{}FB_TAIL", "f".repeat(60));
        let fb_rendered = render_to_string(&mut app, 40, 20);
        assert!(
            fb_rendered.contains("FB_TAIL"),
            "approval feedback input should scroll horizontally:\n{fb_rendered}"
        );
        app.approval_modal = None;

        // 4. PickerModal filter: wide unicode cursor + long-line scroll.
        app.open_model_picker(CatalogProvider::Mistral, "mistral-small-latest", &[]);
        app.picker_modal.as_mut().unwrap().filter = "ab".into();
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let filt_ascii = terminal.get_cursor_position().unwrap();
        app.picker_modal.as_mut().unwrap().filter = "你好".into();
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let filt_cjk = terminal.get_cursor_position().unwrap();
        assert_eq!(
            filt_cjk.x,
            filt_ascii.x + 2,
            "picker filter CJK cursor should advance by 2 cols over 2 ASCII chars"
        );
        app.picker_modal.as_mut().unwrap().filter = format!("{}FILT_END", "z".repeat(60));
        let filt_rendered = render_to_string(&mut app, 40, 20);
        assert!(
            filt_rendered.contains("FILT_END"),
            "picker filter should scroll horizontally:\n{filt_rendered}"
        );

        // 5. PickerModal rename_mode: wide unicode cursor + long-line scroll.
        app.picker_modal.as_mut().unwrap().rename_mode =
            Some(crate::tui::app::SessionRenameState {
                session_id: "sess-1234567890".into(),
                input: "ab".into(),
            });
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let ren_ascii = terminal.get_cursor_position().unwrap();
        app.picker_modal
            .as_mut()
            .unwrap()
            .rename_mode
            .as_mut()
            .unwrap()
            .input = "你好".into();
        terminal.draw(|frame| render::draw(frame, &mut app)).unwrap();
        let ren_cjk = terminal.get_cursor_position().unwrap();
        assert_eq!(
            ren_cjk.x,
            ren_ascii.x + 2,
            "picker rename CJK cursor should advance by 2 cols over 2 ASCII chars"
        );
        app.picker_modal
            .as_mut()
            .unwrap()
            .rename_mode
            .as_mut()
            .unwrap()
            .input = format!("{}REN_END", "r".repeat(60));
        let ren_rendered = render_to_string(&mut app, 40, 20);
        assert!(
            ren_rendered.contains("REN_END"),
            "picker rename input should scroll horizontally:\n{ren_rendered}"
        );
    }

    #[test]
    fn slash_and_file_popups_keep_selected_item_visible_on_short_terminals() {
        // Terminal height 10: footer (2) + composer (3) => composer_area.y = 5,
        // so popup height clamps to 5 (only 3 visible rows, less than max_visible=8).
        let mut app = sample_app();
        app.handle_key(key(KeyCode::Char('/')));
        let popup = app.slash_popup.as_ref().expect("slash popup should open");
        assert!(popup.matches.len() > 6, "need > 6 slash commands for test");
        let target_cmd = popup.matches[5].name;
        for _ in 0..5 {
            app.handle_key(key(KeyCode::Down));
        }
        assert_eq!(app.slash_popup.as_ref().unwrap().selected, 5);
        let slash_frame = render_to_string(&mut app, 80, 10);
        assert!(
            slash_frame.contains(target_cmd),
            "selected slash command '{target_cmd}' was clipped on 80x10 terminal:\n{slash_frame}"
        );

        // Same check for `@` file popup on a short terminal.
        let mut app = sample_app();
        let files: Vec<String> = (0..10).map(|i| format!("src/file_{i:02}.rs")).collect();
        app.set_workspace_files_for_test(files);
        app.handle_key(key(KeyCode::Char('@')));
        assert!(app.file_popup.is_some());
        for _ in 0..6 {
            app.handle_key(key(KeyCode::Down));
        }
        let target_file = app.file_popup.as_ref().unwrap().matches[6].clone();
        let file_frame = render_to_string(&mut app, 80, 10);
        assert!(
            file_frame.contains(&target_file),
            "selected file '{target_file}' was clipped on 80x10 terminal:\n{file_frame}"
        );
    }
}
