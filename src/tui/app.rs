//! Backend-agnostic state machine for the full-screen `ratatui` TUI.
//!
//! Keeping all input handling, popups, modals, scrolling, composer editing,
//! and dirty-gating inside [`TuiApp`] makes every interaction deterministically
//! testable with `ratatui::backend::TestBackend`.

use std::path::{Path, PathBuf};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
use tokio::sync::oneshot;

use crate::catalog::{self, CatalogProvider, ModelTarget};
use crate::commands::{self, CommandSpec, CopyTarget, ReplInput, SlashCommand, COMMAND_SPECS};
use crate::git_undo::UndoPreview;
use crate::llm::Message;
use crate::receipt::Receipt;
use crate::session::SessionMeta;
use crate::tui::clipboard;
use crate::ui::{AgentEvent, ApprovalDecision, TelemetrySnapshot};

/// Saturating `usize` to `u16` conversion so large line/column counts clamp
/// instead of wrapping modulo 65,536.
#[inline]
fn sat_u16(n: usize) -> u16 {
    n.min(u16::MAX as usize) as u16
}

/// Maximum number of workspace files indexed for `@`-file fuzzy completion.
const MAX_INDEXED_FILES: usize = 5_000;

/// Spinner frames shown while a turn or tool call is running.
pub const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Actions emitted by [`TuiApp`] for the async TUI runner to execute against
/// [`crate::agent::Agent`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiAction {
    None,
    SubmitPrompt(String),
    RunSlashCommand(SlashCommand),
    RunShell(String),
    SelectModel(String),
    SelectLocalTarget(ModelTarget),
    SelectEndpoint(String),
    ResumeSession(String),
    RenameSession {
        id: String,
        title: Option<String>,
        from_picker: bool,
    },
    DeleteSession {
        id: String,
        from_picker: bool,
    },
    ConfirmUndo,
    CopyToClipboard {
        text: String,
        label: String,
    },
    CancelTurn,
    Quit,
}

/// Visual kind for a system notice entry in the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    Info,
    Warning,
    Error,
    Reprompt,
    About,
}

/// Execution status of a tool-call block in the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRunStatus {
    Running,
    Success,
    Failed,
}

/// One structured entry in the scrollable transcript.
#[derive(Debug, Clone)]
pub enum TranscriptEntry {
    User {
        text: String,
    },
    Assistant {
        text: String,
        streaming: bool,
    },
    Reasoning {
        text: String,
        collapsed: bool,
    },
    ToolCall {
        id: String,
        name: String,
        args_summary: String,
        status: ToolRunStatus,
        duration_ms: Option<u64>,
        output_preview: String,
        collapsed: bool,
    },
    Receipt(Receipt),
    Notice {
        kind: NoticeKind,
        text: String,
    },
}

/// Multi-line composer with cursor navigation, prompt history, and
/// bracketed-paste support.
#[derive(Debug, Clone, Default)]
pub struct Composer {
    text: String,
    /// Cursor position as a character index in `0..=self.text.chars().count()`.
    cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft: String,
}

impl Composer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn cursor_char(&self) -> usize {
        self.cursor
    }

    fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    fn byte_index_at(&self, char_idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.text.len())
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.cursor = self.char_len();
        self.history_idx = None;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
    }

    pub fn insert_char(&mut self, ch: char) {
        let idx = self.byte_index_at(self.cursor);
        self.text.insert(idx, ch);
        self.cursor += 1;
        self.history_idx = None;
    }

    /// Insert pasted text verbatim (normalizing CRLF/CR to LF) without
    /// submitting the composer.
    pub fn insert_paste(&mut self, raw: &str) {
        let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
        let idx = self.byte_index_at(self.cursor);
        self.text.insert_str(idx, &normalized);
        self.cursor += normalized.chars().count();
        self.history_idx = None;
    }

    pub fn insert_newline(&mut self) {
        self.insert_char('\n');
    }

    pub fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let end = self.byte_index_at(self.cursor);
        let start = self.byte_index_at(self.cursor - 1);
        self.text.replace_range(start..end, "");
        self.cursor -= 1;
        self.history_idx = None;
        true
    }

    pub fn delete(&mut self) -> bool {
        if self.cursor >= self.char_len() {
            return false;
        }
        let start = self.byte_index_at(self.cursor);
        let end = self.byte_index_at(self.cursor + 1);
        self.text.replace_range(start..end, "");
        self.history_idx = None;
        true
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.char_len() {
            self.cursor += 1;
        }
    }

    /// Move to start of current line.
    pub fn move_line_start(&mut self) {
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = self.cursor;
        while i > 0 && chars[i - 1] != '\n' {
            i -= 1;
        }
        self.cursor = i;
    }

    /// Move to end of current line.
    pub fn move_line_end(&mut self) {
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = self.cursor;
        while i < chars.len() && chars[i] != '\n' {
            i += 1;
        }
        self.cursor = i;
    }

    /// Delete from cursor to end of current line (`Ctrl-K`).
    pub fn kill_to_line_end(&mut self) -> bool {
        let start_char = self.cursor;
        self.move_line_end();
        let end_char = self.cursor;
        self.cursor = start_char;
        if end_char == start_char {
            return false;
        }
        let start_b = self.byte_index_at(start_char);
        let end_b = self.byte_index_at(end_char);
        self.text.replace_range(start_b..end_b, "");
        self.history_idx = None;
        true
    }

    /// Delete from start of current line to cursor (`Ctrl-U`).
    pub fn kill_to_line_start(&mut self) -> bool {
        let end_char = self.cursor;
        self.move_line_start();
        let start_char = self.cursor;
        if end_char == start_char {
            return false;
        }
        let start_b = self.byte_index_at(start_char);
        let end_b = self.byte_index_at(end_char);
        self.text.replace_range(start_b..end_b, "");
        self.cursor = start_char;
        self.history_idx = None;
        true
    }

    /// Delete previous word (`Ctrl-W`).
    pub fn delete_word_backward(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = self.cursor;
        while i > 0 && chars[i - 1].is_whitespace() && chars[i - 1] != '\n' {
            i -= 1;
        }
        while i > 0 && !chars[i - 1].is_whitespace() {
            i -= 1;
        }
        if i == self.cursor && self.cursor > 0 {
            i = self.cursor - 1;
        }
        let start_b = self.byte_index_at(i);
        let end_b = self.byte_index_at(self.cursor);
        self.text.replace_range(start_b..end_b, "");
        self.cursor = i;
        self.history_idx = None;
        true
    }

    /// Cursor `(row, col)` in line/character coordinates for rendering.
    pub fn cursor_row_col(&self) -> (usize, usize) {
        let mut row = 0usize;
        let mut col = 0usize;
        for (idx, ch) in self.text.chars().enumerate() {
            if idx == self.cursor {
                break;
            }
            if ch == '\n' {
                row += 1;
                col = 0;
            } else {
                col += 1;
            }
        }
        (row, col)
    }

    /// Slice of the active logical line before the cursor (used for visual
    /// display-width cursor placement and horizontal scrolling).
    pub fn current_line_before_cursor(&self) -> &str {
        let cursor_byte = self.byte_index_at(self.cursor);
        let prefix = &self.text[..cursor_byte];
        match prefix.rfind('\n') {
            Some(nl) => &prefix[nl + 1..],
            None => prefix,
        }
    }

    /// Number of logical lines in the composer (at least 1).
    pub fn line_count(&self) -> usize {
        self.text.chars().filter(|&c| c == '\n').count() + 1
    }

    /// Move cursor up one line within multi-line text, or navigate to previous
    /// history entry when already on the first line.
    pub fn move_up_or_history(&mut self) -> bool {
        let (row, col) = self.cursor_row_col();
        if row > 0 {
            self.set_row_col(row - 1, col);
            return true;
        }
        self.history_prev()
    }

    /// Move cursor down one line within multi-line text, or navigate to next
    /// history entry when already on the last line.
    pub fn move_down_or_history(&mut self) -> bool {
        let (row, col) = self.cursor_row_col();
        if row + 1 < self.line_count() {
            self.set_row_col(row + 1, col);
            return true;
        }
        self.history_next()
    }

    fn set_row_col(&mut self, target_row: usize, target_col: usize) {
        let mut row = 0usize;
        let mut col = 0usize;
        for (idx, ch) in self.text.chars().enumerate() {
            if row == target_row && col == target_col {
                self.cursor = idx;
                return;
            }
            if ch == '\n' {
                if row == target_row {
                    self.cursor = idx;
                    return;
                }
                row += 1;
                col = 0;
            } else {
                col += 1;
            }
        }
        self.cursor = self.char_len();
    }

    pub fn push_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().map(String::as_str) != Some(trimmed) {
            self.history.push(trimmed.to_string());
        }
        self.history_idx = None;
        self.draft.clear();
    }

    fn history_prev(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => return false,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.char_len();
        true
    }

    fn history_next(&mut self) -> bool {
        let Some(curr) = self.history_idx else {
            return false;
        };
        if curr + 1 < self.history.len() {
            let next = curr + 1;
            self.history_idx = Some(next);
            self.text = self.history[next].clone();
        } else {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft);
        }
        self.cursor = self.char_len();
        true
    }

    /// Replace a char-index range `[start_char..end_char]` with `replacement`
    /// and place the cursor immediately after it.
    pub fn replace_char_range(&mut self, start_char: usize, end_char: usize, replacement: &str) {
        let len = self.char_len();
        let start = start_char.min(len);
        let end = end_char.min(len).max(start);
        let start_b = self.byte_index_at(start);
        let end_b = self.byte_index_at(end);
        self.text.replace_range(start_b..end_b, replacement);
        self.cursor = start + replacement.chars().count();
        self.history_idx = None;
    }

    /// Take the current text, record it in history, and clear the composer.
    pub fn take_submission(&mut self) -> String {
        let out = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.push_history(&out);
        out
    }
}

/// Filterable `/` command popup state.
#[derive(Debug, Clone)]
pub struct SlashPopup {
    pub query: String,
    pub matches: Vec<&'static CommandSpec>,
    pub selected: usize,
}

/// Filterable `@` workspace file fuzzy popup state.
#[derive(Debug, Clone)]
pub struct FilePopup {
    /// Char index of the `@` trigger in the composer.
    pub trigger_char: usize,
    pub query: String,
    pub matches: Vec<String>,
    pub selected: usize,
}

/// Scrollable diff/command approval modal backed by a `oneshot::Sender`.
#[derive(Debug)]
pub struct ApprovalModal {
    pub header: String,
    pub tool_name: String,
    pub args_summary: String,
    pub preview_lines: Vec<String>,
    pub scroll: u16,
    pub session_choices: bool,
    pub feedback_mode: bool,
    pub feedback_input: String,
    pub response_tx: Option<oneshot::Sender<ApprovalDecision>>,
}

impl ApprovalModal {
    pub fn respond(&mut self, decision: ApprovalDecision) {
        if let Some(tx) = self.response_tx.take() {
            let _ = tx.send(decision);
        }
    }
}

/// Kind of scrollable diff/undo viewer modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewerKind {
    /// Read-only `/diff` workspace diff viewer.
    Diff,
    /// Interactive `/undo` preview confirmation modal.
    UndoConfirm {
        restored: Vec<String>,
        removed: Vec<String>,
    },
}

/// Scrollable diff viewer or `/undo` preview confirmation modal.
#[derive(Debug, Clone)]
pub struct ViewerModal {
    pub kind: ViewerKind,
    pub title: String,
    pub lines: Vec<String>,
    pub scroll: u16,
}

/// Inline rename state inside the `/sessions` picker modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRenameState {
    pub session_id: String,
    pub input: String,
}

/// Kind of interactive modal picker (`/model`, `/sessions`, `/local`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerKind {
    Model,
    Sessions,
    Local,
}

/// Selection payload returned when the user confirms a [`PickerItem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerPayload {
    ModelSpec(String),
    SessionId(String),
    LocalTarget(ModelTarget),
    EndpointName(String),
}

/// Single row inside an interactive picker modal.
#[derive(Debug, Clone)]
pub struct PickerItem {
    pub title: String,
    pub subtitle: String,
    pub active: bool,
    /// Raw user-assigned session title (for pre-filling inline rename).
    pub raw_title: Option<String>,
    pub payload: PickerPayload,
}

/// Interactive filterable modal list for `/model`, `/sessions`, and `/local`.
#[derive(Debug, Clone)]
pub struct PickerModal {
    pub kind: PickerKind,
    pub title: String,
    pub filter: String,
    pub items: Vec<PickerItem>,
    pub selected: usize,
    /// Active inline rename prompt (for [`PickerKind::Sessions`]).
    pub rename_mode: Option<SessionRenameState>,
    /// Active inline delete confirmation `(session_id, display_label)`.
    pub confirm_delete: Option<(String, String)>,
    /// Transient inline hint/warning inside the picker modal.
    pub status_hint: Option<String>,
}

impl PickerModal {
    pub fn filtered_indices(&self) -> Vec<usize> {
        let q = self.filter.trim().to_ascii_lowercase();
        if q.is_empty() {
            return (0..self.items.len()).collect();
        }
        let mut scored: Vec<(i32, usize)> = self
            .items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                let hay = format!("{} {}", item.title, item.subtitle);
                fuzzy_score(&hay, &q).map(|score| (score, idx))
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.into_iter().map(|(_, idx)| idx).collect()
    }

    pub fn clamp_selection(&mut self) {
        let count = self.filtered_indices().len();
        if count == 0 {
            self.selected = 0;
        } else if self.selected >= count {
            self.selected = count - 1;
        }
    }

    pub fn selected_item(&self) -> Option<&PickerItem> {
        let indices = self.filtered_indices();
        indices.get(self.selected).and_then(|&idx| self.items.get(idx))
    }
}

/// Screen-coordinate rectangle reserved inside the TUI transcript for an
/// antialiased Kitty Graphics Protocol `"Cricket L I"` logo overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KittyLogoSlot {
    pub col: u16,
    pub row: u16,
    pub max_cols: u16,
    pub rows: u16,
}

/// Complete state of the full-screen Cricket TUI.
pub struct TuiApp {
    pub workspace_root: PathBuf,
    pub git_branch: Option<String>,
    pub worktree_branch: Option<String>,
    pub telemetry: TelemetrySnapshot,
    pub entries: Vec<TranscriptEntry>,
    pub composer: Composer,
    pub busy: bool,
    pub spinner_tick: usize,
    /// Scroll offset in rendered lines from the top of the transcript.
    pub scroll_offset: u16,
    /// Automatically stick to the bottom as new streaming output arrives.
    pub follow_bottom: bool,
    /// Cached total rendered line count from the last draw pass.
    pub last_total_lines: u16,
    /// Cached viewport height from the last draw pass.
    pub last_viewport_height: u16,
    /// Whether the active terminal supports Kitty Graphics Protocol overlays.
    pub kitty_graphics_enabled: bool,
    /// Fully visible, uncovered logo slot reserved during the last draw pass.
    pub active_kitty_slot: Option<KittyLogoSlot>,
    /// Generation counter bumped on resize / `/clear` to force a clean Kitty redraw.
    pub kitty_redraw_epoch: u64,
    /// Default collapse preference for new tool-call blocks.
    pub tools_collapsed_default: bool,
    /// Default collapse preference for new reasoning blocks.
    pub reasoning_collapsed_default: bool,
    pub slash_popup: Option<SlashPopup>,
    pub file_popup: Option<FilePopup>,
    pub approval_modal: Option<ApprovalModal>,
    pub viewer_modal: Option<ViewerModal>,
    pub picker_modal: Option<PickerModal>,
    /// Lazily populated workspace file list for `@`-file completion.
    workspace_files: Option<Vec<String>>,
    /// Suppress popup re-opening after explicit `Esc` until composer edits.
    popup_dismissed: bool,
    /// Dirty flag gating `terminal.draw(...)` to prevent busy-loop redraws.
    dirty: bool,
}

impl TuiApp {
    pub fn new(
        workspace_root: PathBuf,
        telemetry: TelemetrySnapshot,
        worktree_branch: Option<String>,
    ) -> Self {
        let git_branch = worktree_branch
            .clone()
            .or_else(|| detect_git_branch(&workspace_root));
        Self {
            workspace_root,
            git_branch,
            worktree_branch,
            telemetry,
            entries: Vec::new(),
            composer: Composer::new(),
            busy: false,
            spinner_tick: 0,
            scroll_offset: 0,
            follow_bottom: true,
            last_total_lines: 0,
            last_viewport_height: 10,
            kitty_graphics_enabled: false,
            active_kitty_slot: None,
            kitty_redraw_epoch: 0,
            tools_collapsed_default: true,
            reasoning_collapsed_default: true,
            slash_popup: None,
            file_popup: None,
            approval_modal: None,
            viewer_modal: None,
            picker_modal: None,
            workspace_files: None,
            popup_dismissed: false,
            dirty: true,
        }
    }

    /// Seed the transcript from a resumed session's saved messages.
    pub fn load_messages(&mut self, messages: &[Message]) {
        self.entries.clear();
        for msg in messages {
            match msg.role.as_str() {
                "user" if !msg.content.trim().is_empty() => {
                    self.entries.push(TranscriptEntry::User {
                        text: msg.content.clone(),
                    });
                }
                "assistant" => {
                    if let Some(reasoning) = msg.reasoning.as_deref().filter(|r| !r.trim().is_empty())
                    {
                        self.entries.push(TranscriptEntry::Reasoning {
                            text: reasoning.to_string(),
                            collapsed: self.reasoning_collapsed_default,
                        });
                    }
                    if !msg.content.trim().is_empty() {
                        self.entries.push(TranscriptEntry::Assistant {
                            text: msg.content.clone(),
                            streaming: false,
                        });
                    }
                    for tc in &msg.tool_calls {
                        self.entries.push(TranscriptEntry::ToolCall {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            args_summary: tc.arguments.to_string(),
                            status: ToolRunStatus::Success,
                            duration_ms: None,
                            output_preview: String::new(),
                            collapsed: self.tools_collapsed_default,
                        });
                    }
                }
                "tool" => {
                    if let Some(id) = msg.tool_call_id.as_deref() {
                        if let Some(TranscriptEntry::ToolCall {
                            output_preview,
                            status,
                            ..
                        }) = self
                            .entries
                            .iter_mut()
                            .rev()
                            .find(|e| matches!(e, TranscriptEntry::ToolCall { id: tid, .. } if tid == id))
                        {
                            *output_preview = msg.content.chars().take(600).collect();
                            if msg.content.starts_with("Error") || msg.content.starts_with("Blocked:") {
                                *status = ToolRunStatus::Failed;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.follow_bottom = true;
        self.mark_dirty();
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    pub fn is_busy(&self) -> bool {
        self.busy
    }

    pub fn spinner_glyph(&self) -> &'static str {
        SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()]
    }

    /// Advance spinner animation ONLY when a turn is actively running.
    pub fn tick(&mut self) {
        if self.busy {
            self.spinner_tick = self.spinner_tick.wrapping_add(1);
            self.mark_dirty();
        }
    }

    pub fn push_notice(&mut self, kind: NoticeKind, text: impl Into<String>) {
        self.entries.push(TranscriptEntry::Notice {
            kind,
            text: text.into(),
        });
        self.mark_dirty();
    }

    pub fn clear_transcript(&mut self) {
        self.entries.clear();
        self.scroll_offset = 0;
        self.follow_bottom = true;
        self.kitty_redraw_epoch = self.kitty_redraw_epoch.wrapping_add(1);
        self.mark_dirty();
    }

    pub fn refresh_git_branch(&mut self) {
        self.git_branch = self
            .worktree_branch
            .clone()
            .or_else(|| detect_git_branch(&self.workspace_root));
        self.mark_dirty();
    }

    /// Invalidate cached workspace files (e.g. after file-modifying turns).
    pub fn invalidate_file_index(&mut self) {
        self.workspace_files = None;
    }

    /// Pre-seed workspace files directly (handy for deterministic unit tests).
    #[cfg(test)]
    pub fn set_workspace_files_for_test(&mut self, files: Vec<String>) {
        self.workspace_files = Some(files);
    }

    /// Toggle all tool-call blocks between collapsed and expanded (`Ctrl-O`).
    pub fn toggle_tool_blocks(&mut self) {
        self.tools_collapsed_default = !self.tools_collapsed_default;
        let collapsed_target = self.tools_collapsed_default;
        for entry in &mut self.entries {
            if let TranscriptEntry::ToolCall { collapsed, .. } = entry {
                *collapsed = collapsed_target;
            }
        }
        self.mark_dirty();
    }

    /// Toggle all reasoning/thinking blocks between collapsed and expanded (`Ctrl-T`).
    pub fn toggle_reasoning_blocks(&mut self) {
        self.reasoning_collapsed_default = !self.reasoning_collapsed_default;
        let collapsed_target = self.reasoning_collapsed_default;
        for entry in &mut self.entries {
            if let TranscriptEntry::Reasoning { collapsed, .. } = entry {
                *collapsed = collapsed_target;
            }
        }
        self.mark_dirty();
    }

    /// Scroll transcript up by `lines` rows, detaching from bottom auto-follow.
    pub fn scroll_up(&mut self, lines: u16) {
        if self.follow_bottom {
            let max_scroll = self.last_total_lines.saturating_sub(self.last_viewport_height);
            self.scroll_offset = max_scroll;
            self.follow_bottom = false;
        }
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
        self.mark_dirty();
    }

    /// Scroll transcript down by `lines` rows, re-attaching auto-follow at bottom.
    pub fn scroll_down(&mut self, lines: u16) {
        let max_scroll = self.last_total_lines.saturating_sub(self.last_viewport_height);
        let next = self.scroll_offset.saturating_add(lines);
        if next >= max_scroll {
            self.scroll_offset = max_scroll;
            self.follow_bottom = true;
        } else {
            self.scroll_offset = next;
        }
        self.mark_dirty();
    }

    pub fn scroll_to_bottom(&mut self) {
        self.follow_bottom = true;
        self.scroll_offset = self.last_total_lines.saturating_sub(self.last_viewport_height);
        self.mark_dirty();
    }

    /// Open the interactive `/model` picker populated with curated presets
    /// (current provider first) plus any optional live-discovered models.
    pub fn open_model_picker(
        &mut self,
        active_provider: CatalogProvider,
        active_model: &str,
        discovered: &[catalog::DiscoveredModel],
    ) {
        let mut items = Vec::new();
        let mut seen = std::collections::HashSet::new();

        // Saved self-hosted / remote GPU endpoints from `~/.cricket/config.toml`.
        if let Ok(user_cfg) = crate::config::load_user_config() {
            for (ep_name, profile) in &user_cfg.endpoints {
                let target_desc = if profile.uses_ssh_tunnel() {
                    format!(
                        "ssh://{}:{}",
                        profile.ssh.as_deref().unwrap_or("?"),
                        profile.remote_port.unwrap_or(8080)
                    )
                } else {
                    profile
                        .url
                        .as_deref()
                        .map(crate::config::redact_url_for_debug)
                        .unwrap_or_else(|| "(no url)".to_string())
                };
                let model_part = profile
                    .model
                    .as_deref()
                    .map(|m| format!(" · {m}"))
                    .unwrap_or_default();
                items.push(PickerItem {
                    title: format!("endpoint:{ep_name}"),
                    subtitle: format!("{} · {target_desc}{model_part}", profile.provider),
                    active: self.telemetry.provider.starts_with(&format!("{ep_name} ·")),
                    raw_title: None,
                    payload: PickerPayload::EndpointName(ep_name.clone()),
                });
            }
        }

        // Active provider's curated presets first.
        for p in catalog::presets_for_provider(active_provider) {
            seen.insert(format!("{}:{}", p.provider.as_str(), p.id));
            items.push(PickerItem {
                title: p.id.to_string(),
                subtitle: format!(
                    "{} · ctx {}k · {}",
                    p.provider.display_name(),
                    p.context_window / 1000,
                    p.notes
                ),
                active: p.id == active_model,
                raw_title: None,
                payload: PickerPayload::ModelSpec(format!("{}:{}", p.provider.as_str(), p.id)),
            });
        }

        // Any live-discovered models for the active provider not already listed.
        for m in discovered {
            let key = format!("{}:{}", active_provider.as_str(), m.id);
            if seen.insert(key.clone()) {
                let ctx = m
                    .context_window
                    .map(|c| format!(" · ctx {}k", c / 1000))
                    .unwrap_or_default();
                items.push(PickerItem {
                    title: m.id.clone(),
                    subtitle: format!("{} (discovered){ctx}", active_provider.display_name()),
                    active: m.id == active_model,
                    raw_title: None,
                    payload: PickerPayload::ModelSpec(key),
                });
            }
        }

        // Other curated providers.
        for prov in [
            CatalogProvider::Mistral,
            CatalogProvider::OpenRouter,
            CatalogProvider::Ollama,
            CatalogProvider::Llamacpp,
        ] {
            if prov == active_provider {
                continue;
            }
            for p in catalog::presets_for_provider(prov) {
                let key = format!("{}:{}", p.provider.as_str(), p.id);
                if seen.insert(key.clone()) {
                    items.push(PickerItem {
                        title: format!("{}:{}", p.provider.as_str(), p.id),
                        subtitle: format!(
                            "{} · ctx {}k · {}",
                            p.provider.display_name(),
                            p.context_window / 1000,
                            p.notes
                        ),
                        active: false,
                        raw_title: None,
                        payload: PickerPayload::ModelSpec(key),
                    });
                }
            }
        }

        let initial_sel = items.iter().position(|i| i.active).unwrap_or(0);
        self.picker_modal = Some(PickerModal {
            kind: PickerKind::Model,
            title: "Select Model (type to filter, Enter to switch, Esc to close)".to_string(),
            filter: String::new(),
            items,
            selected: initial_sel,
            rename_mode: None,
            confirm_delete: None,
            status_hint: None,
        });
        self.slash_popup = None;
        self.file_popup = None;
        self.mark_dirty();
    }

    /// Open the interactive `/sessions` picker modal.
    pub fn open_sessions_picker(&mut self, sessions: &[SessionMeta], active_session_id: &str) {
        self.open_sessions_picker_with_filter(sessions, active_session_id, "");
    }

    /// Open the interactive `/sessions` picker modal with an optional initial
    /// search filter (used by `/sessions search <query>` and live refresh).
    pub fn open_sessions_picker_with_filter(
        &mut self,
        sessions: &[SessionMeta],
        active_session_id: &str,
        initial_filter: &str,
    ) {
        let items: Vec<PickerItem> = sessions
            .iter()
            .map(|meta| {
                let preview = if meta.preview.trim().is_empty() {
                    "(empty session)".to_string()
                } else {
                    meta.preview.clone()
                };
                let model_part = if meta.model.trim().is_empty() {
                    String::new()
                } else {
                    format!(" · {}", meta.model)
                };
                PickerItem {
                    title: meta.display_label(),
                    subtitle: format!("{} msgs{model_part} · {preview}", meta.message_count),
                    active: meta.id == active_session_id,
                    raw_title: meta.title.clone(),
                    payload: PickerPayload::SessionId(meta.id.clone()),
                }
            })
            .collect();

        if items.is_empty() {
            self.picker_modal = None;
            self.push_notice(NoticeKind::Info, "No saved sessions.");
            return;
        }
        let initial_sel = items.iter().position(|i| i.active).unwrap_or(0);
        let mut picker = PickerModal {
            kind: PickerKind::Sessions,
            title: "Sessions (type to search · Enter resume · Ctrl-R rename · Ctrl-D delete)"
                .to_string(),
            filter: initial_filter.to_string(),
            items,
            selected: initial_sel,
            rename_mode: None,
            confirm_delete: None,
            status_hint: None,
        };
        picker.clamp_selection();
        self.picker_modal = Some(picker);
        self.slash_popup = None;
        self.file_popup = None;
        self.mark_dirty();
    }

    /// Open the scrollable `/diff` workspace diff viewer modal.
    pub fn open_diff_modal(&mut self, diff_lines: Vec<String>) {
        if diff_lines.is_empty() {
            self.push_notice(NoticeKind::Info, "Working tree is clean — no changes to diff.");
            return;
        }
        self.viewer_modal = Some(ViewerModal {
            kind: ViewerKind::Diff,
            title: format!("Workspace Diff ({} lines)", diff_lines.len()),
            lines: diff_lines,
            scroll: 0,
        });
        self.slash_popup = None;
        self.file_popup = None;
        self.mark_dirty();
    }

    /// Open the interactive `/undo` preview confirmation modal.
    pub fn open_undo_preview_modal(&mut self, preview: UndoPreview) {
        let mut lines = Vec::new();
        if !preview.restored.is_empty() {
            lines.push(format!(
                "Will restore ({}): {}",
                preview.restored.len(),
                preview.restored.join(", ")
            ));
        }
        if !preview.removed.is_empty() {
            lines.push(format!(
                "Will remove ({}): {}",
                preview.removed.len(),
                preview.removed.join(", ")
            ));
        }
        if !preview.diff_lines.is_empty() {
            if !lines.is_empty() {
                lines.push(String::new());
            }
            lines.extend(preview.diff_lines);
        }
        if lines.is_empty() {
            lines.push("(No file differences in snapshot)".to_string());
        }
        self.viewer_modal = Some(ViewerModal {
            kind: ViewerKind::UndoConfirm {
                restored: preview.restored,
                removed: preview.removed,
            },
            title: "Undo Preview — confirm reverting last turn".to_string(),
            lines,
            scroll: 0,
        });
        self.slash_popup = None;
        self.file_popup = None;
        self.mark_dirty();
    }

    /// Open the interactive `/local` picker modal from probed Ollama / llama.cpp choices.
    pub fn open_local_picker(&mut self, choices: Vec<crate::local::LocalChoice>) {
        if choices.is_empty() {
            self.push_notice(
                NoticeKind::Warning,
                "No running local Ollama or llama-server models detected.",
            );
            return;
        }
        let items: Vec<PickerItem> = choices
            .into_iter()
            .map(|c| {
                let target = crate::local::choice_to_model_target(&c);
                let warn_note = if c.warnings.is_empty() {
                    String::new()
                } else {
                    format!(" ⚠ {}", c.warnings[0])
                };
                let active = c.model == self.telemetry.model
                    && c.endpoint_name
                        .as_deref()
                        .map(|ep| self.telemetry.provider.starts_with(&format!("{ep} ·")))
                        .unwrap_or(true);
                let title = match c.endpoint_name.as_deref() {
                    Some(ep) => format!("endpoint:{ep}:{}", c.model),
                    None => format!("{}:{}", c.catalog_provider.as_str(), c.model),
                };
                PickerItem {
                    title,
                    subtitle: format!("{}{warn_note}", c.summary_line),
                    active,
                    raw_title: None,
                    payload: PickerPayload::LocalTarget(target),
                }
            })
            .collect();
        self.picker_modal = Some(PickerModal {
            kind: PickerKind::Local,
            title: "Local Models — Ollama & llama.cpp (Enter to switch, Esc to close)".to_string(),
            filter: String::new(),
            items,
            selected: 0,
            rename_mode: None,
            confirm_delete: None,
            status_hint: None,
        });
        self.slash_popup = None;
        self.file_popup = None;
        self.mark_dirty();
    }

    /// Apply an asynchronous [`AgentEvent`] received from [`crate::agent::Agent`].
    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TurnStarted { input } => {
                self.busy = true;
                // Avoid duplicating the user message if the TUI already added it
                // on submission.
                let already_pushed = matches!(
                    self.entries.last(),
                    Some(TranscriptEntry::User { text }) if text == &input
                );
                if !already_pushed {
                    self.entries.push(TranscriptEntry::User { text: input });
                }
                self.mark_dirty();
            }
            AgentEvent::Reprompted { rewritten } => {
                self.push_notice(NoticeKind::Reprompt, rewritten);
            }
            AgentEvent::ReasoningDelta { text } => {
                if text.is_empty() {
                    return;
                }
                if let Some(TranscriptEntry::Reasoning {
                    text: existing, ..
                }) = self.entries.last_mut()
                {
                    existing.push_str(&text);
                } else {
                    self.entries.push(TranscriptEntry::Reasoning {
                        text,
                        collapsed: self.reasoning_collapsed_default,
                    });
                }
                self.mark_dirty();
            }
            AgentEvent::TextDelta { text } => {
                if text.is_empty() {
                    return;
                }
                if let Some(TranscriptEntry::Assistant {
                    text: existing,
                    streaming: true,
                }) = self.entries.last_mut()
                {
                    existing.push_str(&text);
                } else {
                    self.entries.push(TranscriptEntry::Assistant {
                        text,
                        streaming: true,
                    });
                }
                self.mark_dirty();
            }
            AgentEvent::StreamFinished { trailing_note, .. } => {
                if let Some(TranscriptEntry::Assistant { streaming, .. }) = self.entries.last_mut()
                {
                    *streaming = false;
                }
                if let Some(note) = trailing_note {
                    self.push_notice(NoticeKind::Warning, note);
                }
                self.mark_dirty();
            }
            AgentEvent::AssistantMessage { text, .. } => {
                if !text.trim().is_empty() {
                    self.entries.push(TranscriptEntry::Assistant {
                        text,
                        streaming: false,
                    });
                    self.mark_dirty();
                }
            }
            AgentEvent::ToolCallStarted {
                id,
                name,
                args_summary,
            } => {
                self.entries.push(TranscriptEntry::ToolCall {
                    id,
                    name,
                    args_summary,
                    status: ToolRunStatus::Running,
                    duration_ms: None,
                    output_preview: String::new(),
                    collapsed: self.tools_collapsed_default,
                });
                self.mark_dirty();
            }
            AgentEvent::ToolCallFinished {
                id,
                name,
                ok,
                duration_ms,
                output_preview,
            } => {
                if let Some(TranscriptEntry::ToolCall {
                    status,
                    duration_ms: dur,
                    output_preview: out,
                    ..
                }) = self
                    .entries
                    .iter_mut()
                    .rev()
                    .find(|e| matches!(e, TranscriptEntry::ToolCall { id: tid, status: ToolRunStatus::Running, .. } if tid == &id))
                {
                    *status = if ok {
                        ToolRunStatus::Success
                    } else {
                        ToolRunStatus::Failed
                    };
                    *dur = Some(duration_ms);
                    *out = output_preview;
                } else {
                    self.entries.push(TranscriptEntry::ToolCall {
                        id,
                        name,
                        args_summary: String::new(),
                        status: if ok {
                            ToolRunStatus::Success
                        } else {
                            ToolRunStatus::Failed
                        },
                        duration_ms: Some(duration_ms),
                        output_preview,
                        collapsed: self.tools_collapsed_default,
                    });
                }
                self.invalidate_file_index();
                self.mark_dirty();
            }
            AgentEvent::ApprovalRequested {
                header,
                tool_name,
                args_summary,
                preview,
                session_choices,
                response_tx,
                ..
            } => {
                if !self.busy || response_tx.is_closed() {
                    return;
                }
                let preview_lines = preview
                    .map(|p| p.lines().map(str::to_string).collect())
                    .unwrap_or_else(|| vec![format!("{tool_name}({args_summary})")]);
                self.approval_modal = Some(ApprovalModal {
                    header,
                    tool_name,
                    args_summary,
                    preview_lines,
                    scroll: 0,
                    session_choices,
                    feedback_mode: false,
                    feedback_input: String::new(),
                    response_tx: Some(response_tx),
                });
                self.mark_dirty();
            }
            AgentEvent::StatusNotice { message } => {
                self.push_notice(NoticeKind::Info, message);
            }
            AgentEvent::Warning { message } => {
                self.push_notice(NoticeKind::Warning, message);
            }
            AgentEvent::CompactionEvent {
                stage,
                count,
                detail,
            } => {
                let stage_label = match stage {
                    crate::ui::CompactionStage::ObservationMasking => "mask",
                    crate::ui::CompactionStage::Summarization => "compact",
                };
                self.push_notice(
                    NoticeKind::Info,
                    format!("[{stage_label}:{count}] {detail}"),
                );
            }
            AgentEvent::ReceiptReady { receipt } => {
                self.entries.push(TranscriptEntry::Receipt(receipt));
                self.mark_dirty();
            }
            AgentEvent::TelemetryUpdated(snapshot) => {
                self.telemetry = snapshot;
                self.mark_dirty();
            }
            AgentEvent::TurnFinished {
                succeeded,
                unverified,
            } => {
                self.busy = false;
                self.approval_modal = None;
                // Close any lingering streaming marker.
                if let Some(TranscriptEntry::Assistant { streaming, .. }) = self.entries.last_mut()
                {
                    *streaming = false;
                }
                if !succeeded && matches!(self.telemetry.verify_status, crate::ui::VerifyGateStatus::Idle) {
                    self.telemetry.verify_status =
                        crate::ui::VerifyGateStatus::Failed("turn failed".to_string());
                } else if unverified
                    && matches!(
                        self.telemetry.verify_status,
                        crate::ui::VerifyGateStatus::Idle | crate::ui::VerifyGateStatus::Verified
                    )
                {
                    self.telemetry.verify_status = crate::ui::VerifyGateStatus::Pending(1);
                }
                self.refresh_git_branch();
                self.mark_dirty();
            }
            AgentEvent::Error { message } => {
                self.push_notice(NoticeKind::Error, message);
            }
        }
    }

    /// Handle bracketed paste (`crossterm::event::Event::Paste`).
    pub fn handle_paste(&mut self, text: &str) {
        if let Some(modal) = self.approval_modal.as_mut() {
            if modal.feedback_mode {
                let clean = text.replace(['\r', '\n'], " ");
                modal.feedback_input.push_str(&clean);
                self.mark_dirty();
            }
            return;
        }
        if self.viewer_modal.is_some() {
            return;
        }
        if let Some(picker) = self.picker_modal.as_mut() {
            let clean = text.replace(['\r', '\n'], " ");
            if let Some(ref mut ren) = picker.rename_mode {
                ren.input.push_str(&clean);
            } else if picker.confirm_delete.is_none() {
                picker.filter.push_str(&clean);
                picker.clamp_selection();
            }
            self.mark_dirty();
            return;
        }
        self.composer.insert_paste(text);
        self.popup_dismissed = false;
        self.refresh_popups();
        self.mark_dirty();
    }

    /// Handle mouse wheel scrolling inside modals or the transcript.
    pub fn handle_mouse(&mut self, mouse: MouseEvent) {
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if let Some(modal) = self.approval_modal.as_mut() {
                    modal.scroll = modal.scroll.saturating_sub(3);
                    self.mark_dirty();
                } else if let Some(viewer) = self.viewer_modal.as_mut() {
                    viewer.scroll = viewer.scroll.saturating_sub(3);
                    self.mark_dirty();
                } else {
                    self.scroll_up(3);
                }
            }
            MouseEventKind::ScrollDown => {
                if let Some(modal) = self.approval_modal.as_mut() {
                    let max_s = sat_u16(modal.preview_lines.len().saturating_sub(1));
                    modal.scroll = modal.scroll.saturating_add(3).min(max_s);
                    self.mark_dirty();
                } else if let Some(viewer) = self.viewer_modal.as_mut() {
                    let max_s = sat_u16(viewer.lines.len().saturating_sub(1));
                    viewer.scroll = viewer.scroll.saturating_add(3).min(max_s);
                    self.mark_dirty();
                } else {
                    self.scroll_down(3);
                }
            }
            _ => {}
        }
    }

    /// Handle a keyboard event, mutating UI state and returning any
    /// high-level [`TuiAction`] for the async runner.
    pub fn handle_key(&mut self, key: KeyEvent) -> TuiAction {
        // 1. Approval modal has highest priority (answers oneshot immediately).
        if self.approval_modal.is_some() {
            return self.handle_approval_key(key);
        }

        // 2. Scrollable `/diff` viewer or `/undo` preview confirmation modal.
        if self.viewer_modal.is_some() {
            return self.handle_viewer_key(key);
        }

        // 3. Interactive picker modal (`/model`, `/sessions`, `/local`).
        if self.picker_modal.is_some() {
            return self.handle_picker_key(key);
        }

        // 4. Global shortcuts available even while a turn is running.
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') => {
                    if self.busy {
                        self.mark_dirty();
                        return TuiAction::CancelTurn;
                    }
                    if !self.composer.is_empty() {
                        self.composer.clear();
                        self.slash_popup = None;
                        self.file_popup = None;
                        self.mark_dirty();
                        return TuiAction::None;
                    }
                    return TuiAction::Quit;
                }
                KeyCode::Char('d') => {
                    if !self.busy && self.composer.is_empty() {
                        return TuiAction::Quit;
                    }
                    if !self.composer.is_empty() && self.composer.delete() {
                        self.refresh_popups();
                        self.mark_dirty();
                    }
                    return TuiAction::None;
                }
                KeyCode::Char('o') => {
                    self.toggle_tool_blocks();
                    return TuiAction::None;
                }
                KeyCode::Char('t') => {
                    self.toggle_reasoning_blocks();
                    return TuiAction::None;
                }
                KeyCode::Char('y') => {
                    match clipboard::resolve_transcript_copy(
                        &self.entries,
                        CopyTarget::LatestCodeOrReply,
                    ) {
                        Ok((text, label)) => {
                            return TuiAction::CopyToClipboard { text, label };
                        }
                        Err(e) => {
                            self.push_notice(NoticeKind::Warning, format!("{e}"));
                            return TuiAction::None;
                        }
                    }
                }
                KeyCode::Char('b') => {
                    // Page up transcript
                    let step = self.last_viewport_height.saturating_sub(2).max(4);
                    self.scroll_up(step);
                    return TuiAction::None;
                }
                KeyCode::Char('f') => {
                    let step = self.last_viewport_height.saturating_sub(2).max(4);
                    self.scroll_down(step);
                    return TuiAction::None;
                }
                KeyCode::Char('l') => {
                    self.clear_transcript();
                    return TuiAction::None;
                }
                _ => {}
            }
        }

        // Transcript scrolling keys
        match key.code {
            KeyCode::PageUp => {
                let step = self.last_viewport_height.saturating_sub(2).max(5);
                self.scroll_up(step);
                return TuiAction::None;
            }
            KeyCode::PageDown => {
                let step = self.last_viewport_height.saturating_sub(2).max(5);
                self.scroll_down(step);
                return TuiAction::None;
            }
            _ => {}
        }

        // 4. Filterable `/` or `@` popups intercept navigation & acceptance.
        if self.slash_popup.is_some() {
            if let Some(action) = self.handle_slash_popup_key(key) {
                return action;
            }
        }
        if self.file_popup.is_some() {
            if self.handle_file_popup_key(key) {
                return TuiAction::None;
            }
        }

        // 5. Multi-line composer editing & submission.
        self.handle_composer_key(key)
    }

    fn handle_approval_key(&mut self, key: KeyEvent) -> TuiAction {
        let Some(modal) = self.approval_modal.as_mut() else {
            return TuiAction::None;
        };

        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            modal.respond(ApprovalDecision::Deny);
            self.approval_modal = None;
            self.mark_dirty();
            return TuiAction::CancelTurn;
        }

        if modal.feedback_mode {
            match key.code {
                KeyCode::Esc => {
                    modal.feedback_mode = false;
                    self.mark_dirty();
                }
                KeyCode::Enter => {
                    let note = modal.feedback_input.trim().to_string();
                    modal.respond(ApprovalDecision::DenyWithFeedback(note));
                    self.approval_modal = None;
                    self.mark_dirty();
                }
                KeyCode::Backspace => {
                    modal.feedback_input.pop();
                    self.mark_dirty();
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    modal.feedback_input.push(c);
                    self.mark_dirty();
                }
                _ => {}
            }
            return TuiAction::None;
        }

        let max_scroll = sat_u16(modal.preview_lines.len().saturating_sub(1));
        match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') => {
                modal.respond(ApprovalDecision::ApproveOnce);
                self.approval_modal = None;
                self.mark_dirty();
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                modal.respond(ApprovalDecision::Deny);
                self.approval_modal = None;
                self.mark_dirty();
            }
            KeyCode::Char('a') | KeyCode::Char('A') if modal.session_choices => {
                modal.respond(ApprovalDecision::ApproveAllSession);
                self.approval_modal = None;
                self.mark_dirty();
            }
            KeyCode::Char('e') | KeyCode::Char('E') => {
                modal.feedback_mode = true;
                self.mark_dirty();
            }
            KeyCode::Up | KeyCode::Char('k') => {
                modal.scroll = modal.scroll.saturating_sub(1);
                self.mark_dirty();
            }
            KeyCode::Down | KeyCode::Char('j') => {
                modal.scroll = modal.scroll.saturating_add(1).min(max_scroll);
                self.mark_dirty();
            }
            KeyCode::PageUp => {
                modal.scroll = modal.scroll.saturating_sub(10);
                self.mark_dirty();
            }
            KeyCode::PageDown => {
                modal.scroll = modal.scroll.saturating_add(10).min(max_scroll);
                self.mark_dirty();
            }
            KeyCode::Home => {
                modal.scroll = 0;
                self.mark_dirty();
            }
            KeyCode::End => {
                modal.scroll = max_scroll;
                self.mark_dirty();
            }
            _ => {}
        }
        TuiAction::None
    }

    fn handle_viewer_key(&mut self, key: KeyEvent) -> TuiAction {
        let Some(viewer) = self.viewer_modal.as_mut() else {
            return TuiAction::None;
        };
        let max_scroll = sat_u16(viewer.lines.len().saturating_sub(1));
        let is_undo = matches!(viewer.kind, ViewerKind::UndoConfirm { .. });

        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.viewer_modal = None;
            if is_undo {
                self.push_notice(NoticeKind::Info, "Undo cancelled.");
            }
            self.mark_dirty();
            return TuiAction::None;
        }

        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                viewer.scroll = viewer.scroll.saturating_sub(1);
                self.mark_dirty();
            }
            KeyCode::Down | KeyCode::Char('j') => {
                viewer.scroll = viewer.scroll.saturating_add(1).min(max_scroll);
                self.mark_dirty();
            }
            KeyCode::PageUp => {
                viewer.scroll = viewer.scroll.saturating_sub(12);
                self.mark_dirty();
            }
            KeyCode::PageDown => {
                viewer.scroll = viewer.scroll.saturating_add(12).min(max_scroll);
                self.mark_dirty();
            }
            KeyCode::Home => {
                viewer.scroll = 0;
                self.mark_dirty();
            }
            KeyCode::End => {
                viewer.scroll = max_scroll;
                self.mark_dirty();
            }
            KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if is_undo => {
                self.viewer_modal = None;
                self.mark_dirty();
                return TuiAction::ConfirmUndo;
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc | KeyCode::Char('q') if is_undo => {
                self.viewer_modal = None;
                self.push_notice(NoticeKind::Info, "Undo cancelled.");
                self.mark_dirty();
            }
            KeyCode::Char('y') | KeyCode::Char('c') if !is_undo => {
                let text = viewer.lines.join("\n");
                let count = viewer.lines.len();
                return TuiAction::CopyToClipboard {
                    text,
                    label: format!("workspace diff ({count} lines)"),
                };
            }
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Enter if !is_undo => {
                self.viewer_modal = None;
                self.mark_dirty();
            }
            _ => {}
        }
        TuiAction::None
    }

    fn handle_picker_key(&mut self, key: KeyEvent) -> TuiAction {
        let Some(picker) = self.picker_modal.as_mut() else {
            return TuiAction::None;
        };

        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.picker_modal = None;
            self.mark_dirty();
            return TuiAction::None;
        }

        // Inline session rename mode (`Ctrl-R` in `/sessions`).
        if let Some(ref mut ren) = picker.rename_mode {
            match key.code {
                KeyCode::Esc => {
                    picker.rename_mode = None;
                    picker.status_hint = None;
                    self.mark_dirty();
                }
                KeyCode::Backspace => {
                    ren.input.pop();
                    self.mark_dirty();
                }
                KeyCode::Enter => {
                    let id = ren.session_id.clone();
                    let raw = ren.input.trim().to_string();
                    let title = if raw.is_empty() || raw == "-" {
                        None
                    } else {
                        Some(raw)
                    };
                    picker.rename_mode = None;
                    self.mark_dirty();
                    return TuiAction::RenameSession {
                        id,
                        title,
                        from_picker: true,
                    };
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    ren.input.push(c);
                    self.mark_dirty();
                }
                _ => {}
            }
            return TuiAction::None;
        }

        // Inline session delete confirmation (`Ctrl-D` in `/sessions`).
        if let Some((del_id, _)) = picker.confirm_delete.clone() {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    picker.confirm_delete = None;
                    self.mark_dirty();
                    return TuiAction::DeleteSession {
                        id: del_id,
                        from_picker: true,
                    };
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    picker.confirm_delete = None;
                    picker.status_hint = None;
                    self.mark_dirty();
                }
                _ => {}
            }
            return TuiAction::None;
        }

        // Session-picker management shortcuts (`Ctrl-R` rename, `Ctrl-D` / `Delete` delete).
        if picker.kind == PickerKind::Sessions {
            if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('r') {
                if let Some(item) = picker.selected_item() {
                    if let PickerPayload::SessionId(ref id) = item.payload {
                        picker.rename_mode = Some(SessionRenameState {
                            session_id: id.clone(),
                            input: item.raw_title.clone().unwrap_or_default(),
                        });
                        picker.status_hint = None;
                        self.mark_dirty();
                    }
                }
                return TuiAction::None;
            }
            let trigger_delete = (key.modifiers.contains(KeyModifiers::CONTROL)
                && key.code == KeyCode::Char('d'))
                || (key.code == KeyCode::Delete && picker.filter.is_empty());
            if trigger_delete {
                if let Some(item) = picker.selected_item() {
                    if item.active {
                        picker.status_hint = Some(
                            "Cannot delete the active session (run /new or resume another first)."
                                .to_string(),
                        );
                        self.mark_dirty();
                    } else if let PickerPayload::SessionId(ref id) = item.payload {
                        picker.confirm_delete = Some((id.clone(), item.title.clone()));
                        picker.status_hint = None;
                        self.mark_dirty();
                    }
                }
                return TuiAction::None;
            }
        }

        let count = picker.filtered_indices().len();
        match key.code {
            KeyCode::Esc => {
                self.picker_modal = None;
                self.mark_dirty();
                TuiAction::None
            }
            KeyCode::Up => {
                if count > 0 {
                    picker.selected = picker.selected.saturating_sub(1);
                    picker.status_hint = None;
                    self.mark_dirty();
                }
                TuiAction::None
            }
            KeyCode::Down => {
                if count > 0 {
                    picker.selected = (picker.selected + 1).min(count - 1);
                    picker.status_hint = None;
                    self.mark_dirty();
                }
                TuiAction::None
            }
            KeyCode::PageUp => {
                if count > 0 {
                    picker.selected = picker.selected.saturating_sub(8);
                    self.mark_dirty();
                }
                TuiAction::None
            }
            KeyCode::PageDown => {
                if count > 0 {
                    picker.selected = (picker.selected + 8).min(count - 1);
                    self.mark_dirty();
                }
                TuiAction::None
            }
            KeyCode::Backspace => {
                if picker.filter.pop().is_some() {
                    picker.selected = 0;
                    picker.clamp_selection();
                    self.mark_dirty();
                }
                TuiAction::None
            }
            KeyCode::Enter => {
                let payload = picker.selected_item().map(|i| i.payload.clone());
                self.picker_modal = None;
                self.mark_dirty();
                match payload {
                    Some(PickerPayload::ModelSpec(spec)) => TuiAction::SelectModel(spec),
                    Some(PickerPayload::SessionId(id)) => TuiAction::ResumeSession(id),
                    Some(PickerPayload::LocalTarget(target)) => TuiAction::SelectLocalTarget(target),
                    Some(PickerPayload::EndpointName(name)) => TuiAction::SelectEndpoint(name),
                    None => TuiAction::None,
                }
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                picker.filter.push(c);
                picker.selected = 0;
                picker.status_hint = None;
                picker.clamp_selection();
                self.mark_dirty();
                TuiAction::None
            }
            _ => TuiAction::None,
        }
    }

    fn handle_slash_popup_key(&mut self, key: KeyEvent) -> Option<TuiAction> {
        let popup = self.slash_popup.as_mut()?;
        let len = popup.matches.len();
        match key.code {
            KeyCode::Esc => {
                self.slash_popup = None;
                self.popup_dismissed = true;
                self.mark_dirty();
                Some(TuiAction::None)
            }
            KeyCode::Up => {
                if len > 0 {
                    popup.selected = if popup.selected == 0 {
                        len - 1
                    } else {
                        popup.selected - 1
                    };
                    self.mark_dirty();
                }
                Some(TuiAction::None)
            }
            KeyCode::Down => {
                if len > 0 {
                    popup.selected = (popup.selected + 1) % len;
                    self.mark_dirty();
                }
                Some(TuiAction::None)
            }
            KeyCode::Tab => {
                if let Some(spec) = popup.matches.get(popup.selected).copied() {
                    let suffix = if spec.name == "/resume" { " " } else { "" };
                    self.composer.set_text(format!("{}{suffix}", spec.name));
                    self.slash_popup = None;
                    self.popup_dismissed = true;
                    self.mark_dirty();
                }
                Some(TuiAction::None)
            }
            KeyCode::Enter if key.modifiers.is_empty() => {
                let spec = popup.matches.get(popup.selected).copied()?;
                self.slash_popup = None;
                if spec.name == "/resume" {
                    // Needs a session ID argument; complete into composer.
                    self.composer.set_text("/resume ");
                    self.popup_dismissed = true;
                    self.mark_dirty();
                    return Some(TuiAction::None);
                }
                if self.busy && !matches!(spec.name, "/quit" | "/exit") {
                    self.composer.set_text(spec.name);
                    self.popup_dismissed = true;
                    self.push_notice(
                        NoticeKind::Warning,
                        "A turn is already running. Press Ctrl-C to cancel it first.",
                    );
                    return Some(TuiAction::None);
                }
                self.composer.set_text(spec.name);
                Some(self.submit_composer())
            }
            _ => None,
        }
    }

    fn handle_file_popup_key(&mut self, key: KeyEvent) -> bool {
        let Some(popup) = self.file_popup.as_mut() else {
            return false;
        };
        let len = popup.matches.len();
        match key.code {
            KeyCode::Esc => {
                self.file_popup = None;
                self.popup_dismissed = true;
                self.mark_dirty();
                true
            }
            KeyCode::Up => {
                if len > 0 {
                    popup.selected = if popup.selected == 0 {
                        len - 1
                    } else {
                        popup.selected - 1
                    };
                    self.mark_dirty();
                }
                true
            }
            KeyCode::Down => {
                if len > 0 {
                    popup.selected = (popup.selected + 1) % len;
                    self.mark_dirty();
                }
                true
            }
            KeyCode::Tab | KeyCode::Enter if key.modifiers.is_empty() => {
                if let Some(selected_path) = popup.matches.get(popup.selected).cloned() {
                    let trigger = popup.trigger_char;
                    let end = self.composer.cursor_char();
                    if end < trigger || trigger > self.composer.char_len() {
                        self.file_popup = None;
                        self.mark_dirty();
                        return false;
                    }
                    self.composer
                        .replace_char_range(trigger, end, &format!("{selected_path} "));
                    self.file_popup = None;
                    self.popup_dismissed = false;
                    self.mark_dirty();
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    fn handle_composer_key(&mut self, key: KeyEvent) -> TuiAction {
        // Multi-line newline shortcuts: Shift+Enter, Alt+Enter, Ctrl+J
        if (key.code == KeyCode::Enter
            && (key.modifiers.contains(KeyModifiers::SHIFT)
                || key.modifiers.contains(KeyModifiers::ALT)))
            || (key.code == KeyCode::Char('j') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            self.composer.insert_newline();
            self.popup_dismissed = false;
            self.refresh_popups();
            self.mark_dirty();
            return TuiAction::None;
        }

        // Plain Enter submits (when not busy)
        if key.code == KeyCode::Enter {
            if self.busy {
                self.push_notice(
                    NoticeKind::Warning,
                    "A turn is already running. Press Ctrl-C to cancel it first.",
                );
                return TuiAction::None;
            }
            return self.submit_composer();
        }

        // Control editing shortcuts
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('a') => {
                    self.composer.move_line_start();
                    self.refresh_popups();
                    self.mark_dirty();
                }
                KeyCode::Char('e') => {
                    self.composer.move_line_end();
                    self.refresh_popups();
                    self.mark_dirty();
                }
                KeyCode::Char('k') => {
                    if self.composer.kill_to_line_end() {
                        self.popup_dismissed = false;
                        self.refresh_popups();
                        self.mark_dirty();
                    }
                }
                KeyCode::Char('u') => {
                    if self.composer.kill_to_line_start() {
                        self.popup_dismissed = false;
                        self.refresh_popups();
                        self.mark_dirty();
                    }
                }
                KeyCode::Char('w') => {
                    if self.composer.delete_word_backward() {
                        self.popup_dismissed = false;
                        self.refresh_popups();
                        self.mark_dirty();
                    }
                }
                _ => {}
            }
            return TuiAction::None;
        }

        match key.code {
            KeyCode::Left => {
                self.composer.move_left();
                self.refresh_popups();
                self.mark_dirty();
            }
            KeyCode::Right => {
                self.composer.move_right();
                self.refresh_popups();
                self.mark_dirty();
            }
            KeyCode::Home => {
                self.composer.move_line_start();
                self.refresh_popups();
                self.mark_dirty();
            }
            KeyCode::End => {
                self.composer.move_line_end();
                self.refresh_popups();
                self.mark_dirty();
            }
            KeyCode::Up => {
                if !self.follow_bottom && self.composer.is_empty() {
                    self.scroll_up(1);
                } else if self.composer.move_up_or_history() {
                    self.refresh_popups();
                    self.mark_dirty();
                }
            }
            KeyCode::Down => {
                if !self.follow_bottom && self.composer.is_empty() {
                    self.scroll_down(1);
                } else if self.composer.move_down_or_history() {
                    self.refresh_popups();
                    self.mark_dirty();
                }
            }
            KeyCode::Backspace => {
                if self.composer.backspace() {
                    self.popup_dismissed = false;
                    self.refresh_popups();
                    self.mark_dirty();
                }
            }
            KeyCode::Delete => {
                if self.composer.delete() {
                    self.popup_dismissed = false;
                    self.refresh_popups();
                    self.mark_dirty();
                }
            }
            KeyCode::Esc => {
                self.slash_popup = None;
                self.file_popup = None;
                self.popup_dismissed = true;
                self.scroll_to_bottom();
                self.mark_dirty();
            }
            KeyCode::Char(c) => {
                self.composer.insert_char(c);
                self.popup_dismissed = false;
                self.refresh_popups();
                self.mark_dirty();
            }
            _ => {}
        }

        TuiAction::None
    }

    fn submit_composer(&mut self) -> TuiAction {
        let raw = self.composer.take_submission();
        self.slash_popup = None;
        self.file_popup = None;
        self.popup_dismissed = false;
        self.scroll_to_bottom();
        self.mark_dirty();

        match commands::parse_repl_input(&raw) {
            ReplInput::Empty => TuiAction::None,
            ReplInput::UnknownCommand { name, suggestions } => {
                self.push_notice(
                    NoticeKind::Warning,
                    commands::format_unknown_command(&name, &suggestions),
                );
                TuiAction::None
            }
            ReplInput::InvalidUsage { message, .. } => {
                self.push_notice(NoticeKind::Warning, message);
                TuiAction::None
            }
            ReplInput::Shell(cmd) => {
                self.entries.push(TranscriptEntry::User {
                    text: format!("! {cmd}"),
                });
                TuiAction::RunShell(cmd)
            }
            ReplInput::Command(cmd) => {
                if cmd == SlashCommand::Quit {
                    return TuiAction::Quit;
                }
                TuiAction::RunSlashCommand(cmd)
            }
            ReplInput::Prompt(prompt) => {
                self.entries.push(TranscriptEntry::User {
                    text: prompt.clone(),
                });
                self.busy = true;
                TuiAction::SubmitPrompt(prompt)
            }
        }
    }

    /// Recompute active `/` command popup or `@` file fuzzy popup from the
    /// current composer buffer and cursor position.
    pub fn refresh_popups(&mut self) {
        if self.popup_dismissed {
            self.slash_popup = None;
            self.file_popup = None;
            return;
        }

        let text = self.composer.text();
        let cursor = self.composer.cursor_char();

        // 1. `/` command popup when single-line input starts with `/` and has no whitespace yet.
        if !text.contains('\n') && text.starts_with('/') && !text.contains(char::is_whitespace) {
            let query = text.to_ascii_lowercase();
            let query_bare = query.strip_prefix('/').unwrap_or(&query);
            let mut scored: Vec<(i32, &'static CommandSpec)> = COMMAND_SPECS
                .iter()
                .filter_map(|spec| {
                    let bare = spec.name.strip_prefix('/').unwrap_or(spec.name);
                    if query_bare.is_empty() {
                        return Some((100, spec));
                    }
                    if bare.starts_with(query_bare) {
                        return Some((200 - bare.len() as i32, spec));
                    }
                    if spec
                        .aliases
                        .iter()
                        .any(|a| a.strip_prefix('/').unwrap_or(a).starts_with(query_bare))
                    {
                        return Some((150, spec));
                    }
                    fuzzy_score(bare, query_bare)
                        .map(|s| (s + 50, spec))
                        .or_else(|| fuzzy_score(spec.summary, query_bare).map(|s| (s, spec)))
                })
                .collect();
            scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(b.1.name)));
            let matches: Vec<&'static CommandSpec> = scored.into_iter().map(|(_, s)| s).collect();
            if matches.is_empty() {
                self.slash_popup = None;
            } else {
                let prev_sel = self
                    .slash_popup
                    .as_ref()
                    .filter(|p| p.query == query)
                    .map(|p| p.selected)
                    .unwrap_or(0)
                    .min(matches.len() - 1);
                self.slash_popup = Some(SlashPopup {
                    query,
                    matches,
                    selected: prev_sel,
                });
            }
            self.file_popup = None;
            return;
        }
        self.slash_popup = None;

        // 2. `@` file fuzzy popup when the token ending at `cursor` starts with `@`.
        let chars: Vec<char> = text.chars().collect();
        let mut start = cursor;
        while start > 0 && !chars[start - 1].is_whitespace() {
            start -= 1;
        }
        if start < cursor && chars[start] == '@' {
            let query: String = chars[start + 1..cursor].iter().collect();
            let files = self.workspace_files();
            let matches = filter_workspace_files(&files, &query, 12);
            if matches.is_empty() {
                self.file_popup = None;
            } else {
                let prev_sel = self
                    .file_popup
                    .as_ref()
                    .filter(|p| p.query == query)
                    .map(|p| p.selected)
                    .unwrap_or(0)
                    .min(matches.len() - 1);
                self.file_popup = Some(FilePopup {
                    trigger_char: start,
                    query,
                    matches,
                    selected: prev_sel,
                });
            }
        } else {
            self.file_popup = None;
        }
    }

    fn workspace_files(&mut self) -> Vec<String> {
        if self.workspace_files.is_none() {
            self.workspace_files = Some(collect_workspace_files(&self.workspace_root));
        }
        self.workspace_files.clone().unwrap_or_default()
    }
}

/// Collect workspace-relative paths anchored to `root`, skipping ignored
/// build/VCS directories and secret/credential files.
pub fn collect_workspace_files(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        if out.len() >= MAX_INDEXED_FILES {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if out.len() >= MAX_INDEXED_FILES {
                break;
            }
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || crate::security::is_secret_path(&path) {
                continue;
            }
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if ft.is_dir() {
                if name_str == ".cricket"
                    || name_str.starts_with('.')
                    || crate::tools::is_ignored_dir(&name_str)
                {
                    continue;
                }
                walk(root, &path, out);
            } else if ft.is_file() {
                if let Ok(rel) = path.strip_prefix(root) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }

    let mut files = Vec::new();
    walk(root, root, &mut files);
    files
}

/// Fuzzy-filter workspace file paths for `@`-completion.
pub fn filter_workspace_files(files: &[String], query: &str, limit: usize) -> Vec<String> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return files.iter().take(limit).cloned().collect();
    }
    let mut scored: Vec<(i32, &String)> = files
        .iter()
        .filter_map(|path| {
            let basename = path.rsplit('/').next().unwrap_or(path);
            let base_score = fuzzy_score(basename, &q).map(|s| s + 40);
            let path_score = fuzzy_score(path, &q);
            base_score.max(path_score).map(|s| (s, path))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    scored.into_iter().take(limit).map(|(_, p)| p.clone()).collect()
}

/// Subsequence fuzzy scorer preferring prefix, word/path-boundary, and
/// contiguous matches. Returns `None` if `query` is not a subsequence of
/// `candidate`.
pub fn fuzzy_score(candidate: &str, query: &str) -> Option<i32> {
    if query.is_empty() {
        return Some(0);
    }
    let cand_chars: Vec<char> = candidate.to_ascii_lowercase().chars().collect();
    let query_chars: Vec<char> = query.to_ascii_lowercase().chars().collect();

    let mut qi = 0usize;
    let mut score = 0i32;
    let mut consecutive = 0i32;

    for (ci, &ch) in cand_chars.iter().enumerate() {
        if qi < query_chars.len() && ch == query_chars[qi] {
            score += 10;
            if ci == 0 {
                score += 25;
            } else if matches!(cand_chars[ci - 1], '/' | '_' | '-' | '.' | ' ' | ':') {
                score += 15;
            }
            if consecutive > 0 {
                score += 8 * consecutive.min(4);
            }
            consecutive += 1;
            qi += 1;
        } else {
            consecutive = 0;
        }
    }

    if qi == query_chars.len() {
        // Mildly prefer shorter candidates on ties.
        Some(score - (cand_chars.len() as i32 / 8))
    } else {
        None
    }
}

/// Detect the current git branch (or short detached commit hash) by reading
/// `.git/HEAD` directly without spawning a subprocess.
pub fn detect_git_branch(start_dir: &Path) -> Option<String> {
    let mut cur = start_dir;
    loop {
        let dot_git = cur.join(".git");
        let head_path = if dot_git.is_dir() {
            Some(dot_git.join("HEAD"))
        } else if dot_git.is_file() {
            // Linked git worktree: `.git` contains `gitdir: <path>`
            std::fs::read_to_string(&dot_git).ok().and_then(|raw| {
                let target = raw.trim().strip_prefix("gitdir:")?.trim();
                let p = PathBuf::from(target);
                let resolved = if p.is_absolute() { p } else { cur.join(p) };
                Some(resolved.join("HEAD"))
            })
        } else {
            None
        };

        if let Some(head) = head_path {
            if let Ok(content) = std::fs::read_to_string(&head) {
                let trimmed = content.trim();
                if let Some(branch) = trimmed.strip_prefix("ref: refs/heads/") {
                    return Some(branch.to_string());
                }
                if trimmed.len() >= 7 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Some(trimmed[..7].to_string());
                }
            }
            return None;
        }

        cur = cur.parent()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
    use tokio::sync::oneshot;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn mouse_scroll_down() -> MouseEvent {
        MouseEvent {
            kind: MouseEventKind::ScrollDown,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        }
    }

    fn test_app() -> TuiApp {
        let mut app = TuiApp::new(
            PathBuf::from("/tmp/cricket-app-test"),
            TelemetrySnapshot::default(),
            None,
        );
        app.set_workspace_files_for_test(vec![
            "Cargo.toml".into(),
            "src/tui/app.rs".into(),
            "src/tui/render.rs".into(),
        ]);
        app
    }

    #[test]
    fn composer_replace_char_range_clamps_inverted_and_oob_bounds() {
        let mut c = Composer::new();
        c.set_text("hello world");
        // Inverted range: start > end should clamp end up to start without panicking.
        c.replace_char_range(5, 2, "!");
        assert_eq!(c.text(), "hello! world");
        assert_eq!(c.cursor_char(), 6);

        // Out-of-bounds range should clamp to char_len().
        c.replace_char_range(100, 200, "?");
        assert_eq!(c.text(), "hello! world?");
        assert_eq!(c.cursor_char(), 13);

        // Multibyte UTF-8 text with inverted bounds must not panic on byte boundaries.
        c.set_text("αβγδε");
        c.replace_char_range(4, 1, "Ω");
        assert_eq!(c.text(), "αβγδΩε");
        assert_eq!(c.cursor_char(), 5);
    }

    #[test]
    fn at_file_popup_refreshes_on_home_end_ctrl_a_ctrl_e_without_panicking() {
        let mut app = test_app();
        for ch in "inspect @trn".chars() {
            app.handle_key(key(KeyCode::Char(ch)));
        }
        assert!(app.file_popup.is_some());

        // Home moves cursor before `@` and must dismiss the popup so Tab cannot panic.
        app.handle_key(key(KeyCode::Home));
        assert!(app.file_popup.is_none());
        assert_eq!(app.composer.cursor_char(), 0);
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.composer.text(), "inspect @trn");

        // End moves cursor back to the end of `@trn`, refreshing the popup.
        app.handle_key(key(KeyCode::End));
        assert!(app.file_popup.is_some());
        assert_eq!(app.composer.cursor_char(), "inspect @trn".len());

        // Ctrl-A moves cursor to line start and closes the popup.
        app.handle_key(ctrl('a'));
        assert!(app.file_popup.is_none());
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.composer.text(), "inspect @trn");

        // When text follows `@trn`, Ctrl-E moves past `@trn` onto a non-`@` token and closes popup.
        app.composer.set_text("inspect @trn suffix");
        // Move cursor right after `@trn` (index 12).
        for _ in 0.." suffix".len() {
            app.handle_key(key(KeyCode::Left));
        }
        assert!(app.file_popup.is_some());
        app.handle_key(ctrl('e'));
        assert!(app.file_popup.is_none());
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.composer.text(), "inspect @trn suffix");
    }

    #[test]
    fn stale_file_popup_with_inverted_or_oob_trigger_closes_cleanly() {
        let mut app = test_app();
        app.composer.set_text("hello @trn");
        app.composer.move_line_start();
        // Force a stale popup with trigger_char (6) > cursor_char (0).
        app.file_popup = Some(FilePopup {
            trigger_char: 6,
            query: "trn".into(),
            matches: vec!["src/tui/render.rs".into()],
            selected: 0,
        });
        assert_eq!(app.handle_key(key(KeyCode::Tab)), TuiAction::None);
        assert!(app.file_popup.is_none());
        assert_eq!(app.composer.text(), "hello @trn");

        // Out-of-bounds trigger_char (> char_len) also closes cleanly.
        app.file_popup = Some(FilePopup {
            trigger_char: 99,
            query: "trn".into(),
            matches: vec!["src/tui/render.rs".into()],
            selected: 0,
        });
        assert_eq!(app.handle_key(key(KeyCode::Tab)), TuiAction::None);
        assert!(app.file_popup.is_none());
        assert_eq!(app.composer.text(), "hello @trn");
    }

    #[test]
    fn bracketed_paste_is_ignored_while_viewer_modal_is_open() {
        let mut app = test_app();
        app.composer.set_text("existing draft");

        // Diff viewer modal open -> paste must not mutate hidden composer.
        app.open_diff_modal(vec!["--- a/x.rs".into(), "+line".into()]);
        assert!(app.viewer_modal.is_some());
        app.handle_paste("pasted while viewing diff");
        assert_eq!(app.composer.text(), "existing draft");

        // Undo preview modal open -> paste must not mutate hidden composer.
        app.viewer_modal = None;
        app.open_undo_preview_modal(UndoPreview {
            restored: vec!["x.rs".into()],
            removed: vec![],
            diff_lines: vec!["-a".into(), "+b".into()],
        });
        app.handle_paste("pasted while viewing undo");
        assert_eq!(app.composer.text(), "existing draft");

        // Closing viewer modal restores normal paste into composer.
        app.viewer_modal = None;
        app.handle_paste(" + pasted");
        assert_eq!(app.composer.text(), "existing draft + pasted");
    }

    #[test]
    fn modal_scroll_limits_saturate_above_u16_max() {
        let mut app = test_app();
        // 65,537 lines => len.saturating_sub(1) == 65,536, which wrapped to 0 with bare `as u16`.
        let huge_lines = vec!["+line".to_string(); 65_537];

        // ApprovalModal keyboard + mouse scrolling
        let (tx, _rx) = oneshot::channel();
        app.approval_modal = Some(ApprovalModal {
            header: "Approve?".into(),
            tool_name: "edit_file".into(),
            args_summary: "path=\"huge.rs\"".into(),
            preview_lines: huge_lines.clone(),
            scroll: 0,
            session_choices: false,
            feedback_mode: false,
            feedback_input: String::new(),
            response_tx: Some(tx),
        });
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.approval_modal.as_ref().unwrap().scroll, 1);
        app.handle_mouse(mouse_scroll_down());
        assert_eq!(app.approval_modal.as_ref().unwrap().scroll, 4);
        app.handle_key(key(KeyCode::End));
        assert_eq!(app.approval_modal.as_ref().unwrap().scroll, u16::MAX);
        app.approval_modal = None;

        // ViewerModal keyboard + mouse scrolling
        app.open_diff_modal(huge_lines);
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.viewer_modal.as_ref().unwrap().scroll, 1);
        app.handle_mouse(mouse_scroll_down());
        assert_eq!(app.viewer_modal.as_ref().unwrap().scroll, 4);
        app.handle_key(key(KeyCode::End));
        assert_eq!(app.viewer_modal.as_ref().unwrap().scroll, u16::MAX);
    }

    #[test]
    fn approval_modal_ignores_stale_requests_and_clears_on_turn_finished() {
        let mut app = test_app();

        // 1. Not busy -> ApprovalRequested must be ignored.
        let (tx, _rx) = oneshot::channel();
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "cmd".into(),
            preview: None,
            colored_preview: None,
            session_choices: false,
            response_tx: tx,
        });
        assert!(app.approval_modal.is_none());

        // 2. Busy, but receiver already dropped (cancelled) -> must be ignored.
        app.busy = true;
        let (tx_closed, rx_dropped) = oneshot::channel();
        drop(rx_dropped);
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "cmd".into(),
            preview: None,
            colored_preview: None,
            session_choices: false,
            response_tx: tx_closed,
        });
        assert!(app.approval_modal.is_none());

        // 3. Busy + open receiver -> opens modal; TurnFinished clears it.
        let (tx_live, _rx_live) = oneshot::channel();
        app.apply_agent_event(AgentEvent::ApprovalRequested {
            header: "Approve?".into(),
            tool_name: "bash".into(),
            args_summary: "cmd".into(),
            preview: None,
            colored_preview: None,
            session_choices: false,
            response_tx: tx_live,
        });
        assert!(app.approval_modal.is_some());

        app.apply_agent_event(AgentEvent::TurnFinished {
            succeeded: false,
            unverified: false,
        });
        assert!(!app.busy);
        assert!(app.approval_modal.is_none());
    }

    #[test]
    fn enter_on_slash_popup_while_busy_preserves_composer_and_allows_quit() {
        let mut app = test_app();
        app.busy = true;

        // Typing "/dif" opens slash popup with /diff selected.
        for c in "/dif".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        assert!(app.slash_popup.is_some());

        // Enter while busy must NOT discard composer or return RunSlashCommand.
        let act = app.handle_key(key(KeyCode::Enter));
        assert_eq!(act, TuiAction::None);
        assert_eq!(app.composer.text(), "/diff");
        assert!(app.slash_popup.is_none());
        assert!(app.entries.iter().any(|e| matches!(
            e,
            TranscriptEntry::Notice {
                kind: NoticeKind::Warning,
                text
            } if text.contains("already running")
        )));

        // Typing "/qui" and pressing Enter while busy still permits /quit.
        app.composer.clear();
        app.popup_dismissed = false;
        for c in "/qui".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        assert!(app.slash_popup.is_some());
        let quit_act = app.handle_key(key(KeyCode::Enter));
        assert_eq!(quit_act, TuiAction::Quit);
    }

    #[test]
    fn composer_current_line_before_cursor_handles_wide_unicode_and_multiline() {
        let mut c = Composer::default();
        c.set_text("line1\n你好🚀abc");
        // Move cursor left by 2 chars (before "bc").
        c.move_left();
        c.move_left();
        assert_eq!(c.current_line_before_cursor(), "你好🚀a");

        c.move_line_start();
        assert_eq!(c.current_line_before_cursor(), "");
    }
}
