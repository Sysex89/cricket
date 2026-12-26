//! `ratatui` rendering for [`TuiApp`]: welcome card, streaming markdown
//! transcript, collapsible tool/reasoning blocks, multi-line composer,
//! live telemetry footer, `/` & `@` popups, approval modal, and pickers.

use ratatui::layout::{Alignment, Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, Padding, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState,
};
use ratatui::Frame;

use crate::banner;
use crate::receipt::ReceiptStatus;
use crate::tui::app::{
    ApprovalModal, FilePopup, KittyLogoSlot, NoticeKind, PickerKind, PickerModal, SlashPopup,
    ToolRunStatus, TranscriptEntry, TuiApp, ViewerKind, ViewerModal,
};
use crate::tui::markdown::{render_markdown, style_diff_line};
use crate::ui::VerifyGateStatus;

const ACCENT: Color = Color::Rgb(34, 197, 94);
const MUTED: Color = Color::DarkGray;

#[inline]
fn sat_u16(n: usize) -> u16 {
    n.min(u16::MAX as usize) as u16
}

/// Render the full TUI frame into `frame`. Works identically on real
/// `CrosstermBackend` and headless `TestBackend`.
pub fn draw(frame: &mut Frame, app: &mut TuiApp) {
    let area = frame.area();
    if area.width < 10 || area.height < 6 {
        app.active_kitty_slot = None;
        let tiny = Paragraph::new("Terminal too small");
        frame.render_widget(tiny, area);
        return;
    }

    let composer_lines = app.composer.line_count().clamp(1, 6) as u16;
    let composer_height = (composer_lines + 2).min(area.height.saturating_sub(4)).max(3);
    let footer_height = if area.height >= 12 { 2 } else { 1 };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(3),
            Constraint::Length(composer_height),
            Constraint::Length(footer_height),
        ])
        .split(area);

    render_transcript(frame, chunks[0], app);
    render_composer(frame, chunks[1], app);
    render_footer(frame, chunks[2], app);

    // Popups anchored directly above the composer
    if let Some(ref popup) = app.slash_popup {
        render_slash_popup(frame, chunks[1], popup);
    } else if let Some(ref popup) = app.file_popup {
        render_file_popup(frame, chunks[1], popup);
    }

    // Centered modals (approval > diff/undo viewer > picker)
    if let Some(ref picker) = app.picker_modal {
        render_picker_modal(frame, area, picker);
    }
    if let Some(ref viewer) = app.viewer_modal {
        render_viewer_modal(frame, area, viewer);
    }
    if let Some(ref modal) = app.approval_modal {
        render_approval_modal(frame, area, modal);
    }
}

fn render_transcript(frame: &mut Frame, area: Rect, app: &mut TuiApp) {
    // Inside the borders and the padding.
    let inner_width = area.width.saturating_sub(4).max(1) as usize;
    let mut wrapped_lines: Vec<Line<'static>> = Vec::new();
    // Wrapped line index ranges `(start, row_count)` containing full-width
    // `"Cricket L I"` banners eligible for Kitty RGBA overlay replacement.
    let mut logo_ranges: Vec<(usize, usize)> = Vec::new();

    if app.entries.is_empty() {
        let mut raw = Vec::new();
        let banner_range = build_welcome_card_with_banner_range(app, inner_width, &mut raw);
        let base_idx = wrapped_lines.len();
        let mut mapped_start = None;
        let mut mapped_count = 0usize;
        for (idx, line) in raw.into_iter().enumerate() {
            let start_now = wrapped_lines.len();
            let pieces = wrap_line(line, inner_width);
            if let Some((b_start, b_len)) = banner_range {
                if idx == b_start {
                    mapped_start = Some(start_now);
                }
                if idx >= b_start && idx < b_start + b_len {
                    mapped_count += pieces.len();
                }
            }
            wrapped_lines.extend(pieces);
        }
        let _ = base_idx;
        if let Some(start) = mapped_start {
            if mapped_count > 0 {
                logo_ranges.push((start, mapped_count));
            }
        }
    } else {
        for entry in &app.entries {
            let mut raw = Vec::new();
            let banner_range = append_entry_lines(&mut raw, entry, app, inner_width);
            raw.push(Line::from(""));
            let mut mapped_start = None;
            let mut mapped_count = 0usize;
            for (idx, line) in raw.into_iter().enumerate() {
                let start_now = wrapped_lines.len();
                let pieces = wrap_line(line, inner_width);
                if let Some((b_start, b_len)) = banner_range {
                    if idx == b_start {
                        mapped_start = Some(start_now);
                    }
                    if idx >= b_start && idx < b_start + b_len {
                        mapped_count += pieces.len();
                    }
                }
                wrapped_lines.extend(pieces);
            }
            if let Some(start) = mapped_start {
                if mapped_count > 0 {
                    logo_ranges.push((start, mapped_count));
                }
            }
        }
    }

    let viewport_height = area.height.saturating_sub(2);
    let total_lines = sat_u16(wrapped_lines.len());
    app.last_viewport_height = viewport_height;
    app.last_total_lines = total_lines;

    let max_scroll = total_lines.saturating_sub(viewport_height);
    if app.follow_bottom {
        app.scroll_offset = max_scroll;
    } else if app.scroll_offset > max_scroll {
        app.scroll_offset = max_scroll;
    }

    // Show the Kitty RGBA logo ONLY when enabled, wide enough, fully visible
    // inside the viewport, and completely uncovered by any popup or modal.
    // Otherwise keep the 2x2 Unicode block lines intact as the seamless fallback.
    let uncovered = app.slash_popup.is_none()
        && app.file_popup.is_none()
        && app.approval_modal.is_none()
        && app.viewer_modal.is_none()
        && app.picker_modal.is_none();
    let vis_start = app.scroll_offset as usize;
    let vis_end = vis_start.saturating_add(viewport_height as usize);

    app.active_kitty_slot = None;
    if app.kitty_graphics_enabled && uncovered && inner_width >= banner::BANNER_MIN_WIDTH {
        if let Some(&(start, row_count)) = logo_ranges
            .iter()
            .rev()
            .find(|&&(s, len)| s >= vis_start && s.saturating_add(len) <= vis_end)
        {
            for slot_line in &mut wrapped_lines[start..start + row_count] {
                *slot_line = Line::from("");
            }
            let rel_row = sat_u16(start - vis_start);
            app.active_kitty_slot = Some(KittyLogoSlot {
                col: area.x.saturating_add(2),
                row: area.y.saturating_add(1).saturating_add(rel_row),
                max_cols: sat_u16(inner_width),
                rows: sat_u16(row_count),
            });
        }
    }

    let mut title_spans = vec![
        Span::styled(" Cricket ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled(
            format!("v{} ", env!("CARGO_PKG_VERSION")),
            Style::default().fg(MUTED),
        ),
    ];
    if !app.follow_bottom {
        title_spans.push(Span::styled(
            " [SCROLLED · Esc/End to follow] ",
            Style::default().fg(Color::Yellow),
        ));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(Line::from(title_spans))
        .padding(Padding::horizontal(1));

    let visible_lines: Vec<Line<'static>> = wrapped_lines
        .into_iter()
        .skip(vis_start)
        .take(viewport_height as usize)
        .collect();
    let paragraph = Paragraph::new(visible_lines).block(block);

    frame.render_widget(paragraph, area);

    if total_lines > viewport_height {
        let mut sb_state = ScrollbarState::new(max_scroll as usize + 1)
            .position(app.scroll_offset as usize);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None);
        let sb_area = Rect {
            x: area.x + area.width.saturating_sub(1),
            y: area.y + 1,
            width: 1,
            height: area.height.saturating_sub(2),
        };
        frame.render_stateful_widget(scrollbar, sb_area, &mut sb_state);
    }
}

/// Build the Orbitron `"Cricket L I"` welcome card shown on startup, returning
/// the `(start_row, row_count)` of the embedded full-width wordmark when wide
/// enough for a Kitty graphics overlay.
fn build_welcome_card_with_banner_range(
    app: &TuiApp,
    inner_width: usize,
    lines: &mut Vec<Line<'static>>,
) -> Option<(usize, usize)> {
    lines.push(Line::from(""));
    let banner_start = lines.len();
    let wordmark = banner::render_ratatui_banner(inner_width);
    let banner_rows = wordmark.lines.len();
    lines.extend(wordmark.lines);
    lines.push(Line::from(""));

    lines.push(Line::from(vec![
        Span::styled(
            format!("Cricket v{}", env!("CARGO_PKG_VERSION")),
            Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ·  ", Style::default().fg(MUTED)),
        Span::styled(app.telemetry.model.clone(), Style::default().fg(ACCENT)),
        Span::styled(
            format!(" ({})", app.telemetry.provider),
            Style::default().fg(MUTED),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("Workspace: ", Style::default().fg(MUTED)),
        Span::raw(app.workspace_root.display().to_string()),
    ]));
    lines.push(Line::from(""));

    lines.push(Line::from(Span::styled(
        "Quickstart:",
        Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
    )));
    let hints = [
        ("/help, /model, /diff, /undo", "commands, diff viewer & undo preview"),
        ("/sessions, /local, /copy", "manage sessions, local stack & copy"),
        ("@<file>  ·  ! <cmd>", "fuzzy files & direct workspace shell"),
        ("Ctrl-O / Ctrl-T / Ctrl-Y", "toggle tools / thinking / copy code"),
        ("Shift+Enter / Ctrl-J", "insert newline (bracketed paste)"),
        ("PgUp / PgDn / Wheel", "scroll transcript"),
    ];
    for (key, desc) in hints {
        lines.push(Line::from(vec![
            Span::styled("  • ", Style::default().fg(ACCENT)),
            Span::styled(
                format!("{key:<32} "),
                Style::default().fg(Color::Yellow),
            ),
            Span::styled(desc, Style::default().fg(Color::Gray)),
        ]));
    }
    (inner_width >= banner::BANNER_MIN_WIDTH && banner_rows > 0)
        .then_some((banner_start, banner_rows))
}

fn append_entry_lines(
    out: &mut Vec<Line<'static>>,
    entry: &TranscriptEntry,
    app: &TuiApp,
    inner_width: usize,
) -> Option<(usize, usize)> {
    let mut banner_range = None;
    match entry {
        TranscriptEntry::User { text } => {
            out.push(Line::from(vec![
                Span::styled("❯ ", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
                Span::styled(
                    "You",
                    Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
                ),
            ]));
            for line in text.lines() {
                out.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(line.to_string(), Style::default().fg(Color::White)),
                ]));
            }
        }
        TranscriptEntry::Assistant { text, streaming } => {
            let mut hdr = vec![
                Span::styled("◆ ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                Span::styled(
                    "Cricket",
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                ),
            ];
            if *streaming {
                hdr.push(Span::styled(
                    format!(" {} streaming", app.spinner_glyph()),
                    Style::default().fg(MUTED),
                ));
            }
            out.push(Line::from(hdr));
            for mut line in render_markdown(text) {
                let mut prefixed = vec![Span::raw("  ")];
                prefixed.append(&mut line.spans);
                out.push(Line::from(prefixed));
            }
        }
        TranscriptEntry::Reasoning { text, collapsed } => {
            let line_count = text.lines().count().max(1);
            let toggle = if *collapsed { "▸" } else { "▾" };
            out.push(Line::from(vec![
                Span::styled(
                    format!("  {toggle} Thinking "),
                    Style::default()
                        .fg(Color::Magenta)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("({line_count} line{} · Ctrl-T)", if line_count == 1 { "" } else { "s" }),
                    Style::default().fg(MUTED),
                ),
            ]));
            if !*collapsed {
                for line in text.lines() {
                    out.push(Line::from(vec![
                        Span::styled("    │ ", Style::default().fg(MUTED)),
                        Span::styled(
                            line.to_string(),
                            Style::default()
                                .fg(Color::Gray)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                }
            }
        }
        TranscriptEntry::ToolCall {
            name,
            args_summary,
            status,
            duration_ms,
            output_preview,
            collapsed,
            ..
        } => {
            let (icon, icon_color) = match status {
                ToolRunStatus::Running => (app.spinner_glyph(), Color::Yellow),
                ToolRunStatus::Success => ("✓", ACCENT),
                ToolRunStatus::Failed => ("✗", Color::Red),
            };
            let toggle = if *collapsed { "▸" } else { "▾" };
            let dur_str = duration_ms
                .map(|ms| format!(" ({:.1}s)", ms as f64 / 1000.0))
                .unwrap_or_default();
            let mut header = vec![
                Span::styled(format!("  {toggle} "), Style::default().fg(MUTED)),
                Span::styled(format!("{icon} "), Style::default().fg(icon_color).add_modifier(Modifier::BOLD)),
                Span::styled(
                    name.clone(),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
            ];
            if !args_summary.is_empty() {
                header.push(Span::styled(
                    format!("({args_summary})"),
                    Style::default().fg(Color::Gray),
                ));
            }
            if !dur_str.is_empty() {
                header.push(Span::styled(dur_str, Style::default().fg(MUTED)));
            }
            if !output_preview.is_empty() {
                header.push(Span::styled(" [Ctrl-O]", Style::default().fg(MUTED)));
            }
            out.push(Line::from(header));

            if !*collapsed && !output_preview.is_empty() {
                for line in output_preview.lines() {
                    out.push(Line::from(vec![
                        Span::styled("    │ ", Style::default().fg(MUTED)),
                        Span::styled(line.to_string(), Style::default().fg(Color::Gray)),
                    ]));
                }
            }
        }
        TranscriptEntry::Receipt(receipt) => {
            let status_color = match receipt.status {
                ReceiptStatus::Verified => ACCENT,
                ReceiptStatus::NoChanges => MUTED,
                ReceiptStatus::Unverified => Color::Yellow,
                ReceiptStatus::Failed => Color::Red,
            };
            let rendered = receipt.render_text(false);
            for (idx, line) in rendered.lines().enumerate() {
                let style = if idx == 0 {
                    Style::default().fg(status_color)
                } else {
                    Style::default().fg(Color::DarkGray)
                };
                out.push(Line::from(Span::styled(format!("  {line}"), style)));
            }
        }
        TranscriptEntry::Notice { kind, text } => {
            if *kind == NoticeKind::About {
                let b_start = out.len();
                let wordmark = banner::render_ratatui_banner(inner_width);
                let b_len = wordmark.lines.len();
                out.extend(wordmark.lines);
                out.push(Line::from(""));
                if inner_width >= banner::BANNER_MIN_WIDTH && b_len > 0 {
                    banner_range = Some((b_start, b_len));
                }
            }
            let (label, color) = match kind {
                NoticeKind::Info | NoticeKind::About => ("ℹ", Color::Cyan),
                NoticeKind::Warning => ("⚠", Color::Yellow),
                NoticeKind::Error => ("✗", Color::Red),
                NoticeKind::Reprompt => ("↻ reprompt", Color::Magenta),
            };
            for (idx, line) in text.lines().enumerate() {
                if idx == 0 {
                    out.push(Line::from(vec![
                        Span::styled(
                            format!("  {label} "),
                            Style::default().fg(color).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(line.to_string(), Style::default().fg(color)),
                    ]));
                } else {
                    out.push(Line::from(Span::styled(
                        format!("    {line}"),
                        Style::default().fg(Color::Gray),
                    )));
                }
            }
        }
    }
    banner_range
}

fn render_composer(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let mut title_spans = Vec::new();
    if app.busy {
        title_spans.push(Span::styled(
            format!(" {} Working… (Ctrl-C to cancel) ", app.spinner_glyph()),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    } else if app.telemetry.plan_mode {
        title_spans.push(Span::styled(
            " PLAN MODE (read-only) ",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        ));
    } else {
        title_spans.push(Span::styled(
            " Prompt ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
        title_spans.push(Span::styled(
            "(Enter send · Shift+Enter newline · / commands · @ files) ",
            Style::default().fg(MUTED),
        ));
    }

    let border_color = if app.busy {
        Color::Yellow
    } else if app.telemetry.plan_mode {
        Color::Magenta
    } else {
        ACCENT
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_color))
        .title(Line::from(title_spans));

    let inner = block.inner(area);
    let visible_rows = inner.height.max(1) as usize;
    let (cur_row, _cur_col) = app.composer.cursor_row_col();
    let v_scroll = if cur_row >= visible_rows {
        cur_row - visible_rows + 1
    } else {
        0
    };

    let showing_placeholder = app.composer.is_empty() && !app.busy;
    let (h_scroll, cursor_offset) = if showing_placeholder {
        (0, 0)
    } else {
        horizontal_scroll_and_cursor(app.composer.current_line_before_cursor(), inner.width)
    };

    let content: Vec<Line<'static>> = if showing_placeholder {
        vec![Line::from(Span::styled(
            "Ask Cricket anything, type /help, or @file…",
            Style::default().fg(MUTED),
        ))]
    } else {
        app.composer
            .text()
            .split('\n')
            .skip(v_scroll)
            .take(visible_rows)
            .map(|l| Line::from(Span::raw(l.to_string())))
            .collect()
    };

    let para = Paragraph::new(content).block(block).scroll((0, h_scroll));
    frame.render_widget(para, area);

    // Position terminal cursor inside the composer when no modal captures input.
    if app.approval_modal.is_none()
        && app.viewer_modal.is_none()
        && app.picker_modal.is_none()
        && inner.width > 0
        && inner.height > 0
    {
        let rel_row = cur_row.saturating_sub(v_scroll);
        let cursor_x = inner.x + cursor_offset;
        let cursor_y = inner.y + sat_u16(rel_row).min(inner.height.saturating_sub(1));
        frame.set_cursor_position(Position::new(cursor_x, cursor_y));
    }
}

/// Compute horizontal scroll offset and cursor x-offset within a single-line
/// input box of `inner_width` display columns for `before_cursor`.
fn horizontal_scroll_and_cursor(before_cursor: &str, inner_width: u16) -> (u16, u16) {
    if inner_width == 0 {
        return (0, 0);
    }
    let vis_col = Span::raw(before_cursor).width();
    let max_offset = usize::from(inner_width.saturating_sub(1));
    let h_scroll = vis_col.saturating_sub(max_offset);
    let cursor_offset = sat_u16(vis_col.saturating_sub(h_scroll)).min(inner_width.saturating_sub(1));
    (sat_u16(h_scroll), cursor_offset)
}

fn render_footer(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let t = &app.telemetry;

    let mut telemetry_spans: Vec<Span<'static>> = Vec::new();
    telemetry_spans.push(Span::styled(
        format!(" {}", t.model),
        Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
    ));
    telemetry_spans.push(Span::styled(
        format!(" ({})", t.provider),
        Style::default().fg(MUTED),
    ));

    if let Some(ref wt) = app.worktree_branch {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            format!("wt:{wt}"),
            Style::default().fg(Color::Cyan),
        ));
    } else if let Some(ref branch) = app.git_branch {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            format!("git:{branch}"),
            Style::default().fg(Color::Cyan),
        ));
    }

    // Isolation / mode badges
    if t.sandboxed {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            "SANDBOX",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ));
    } else if t.confined {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            "CONFINE",
            Style::default().fg(Color::Yellow),
        ));
    }
    if t.plan_mode {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            "PLAN",
            Style::default()
                .fg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if !t.shell_enabled {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled("NO-SHELL", Style::default().fg(Color::Yellow)));
    }

    // Context usage %
    let ctx_pct = t.context_usage_percent();
    let ctx_color = if ctx_pct >= 85 {
        Color::Red
    } else if ctx_pct >= 65 {
        Color::Yellow
    } else {
        ACCENT
    };
    telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
    telemetry_spans.push(Span::styled(
        format!("ctx {ctx_pct}%"),
        Style::default().fg(ctx_color),
    ));

    // KV-cache hit %
    telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
    let cache_text = match t.cache_hit_rate {
        Some(rate) => format!("cache {:.0}%", rate * 100.0),
        None => "cache n/a".to_string(),
    };
    telemetry_spans.push(Span::styled(cache_text, Style::default().fg(Color::Cyan)));

    // Live generation throughput (tok/s)
    if let Some(tps) = t.tokens_per_sec.filter(|v| v.is_finite() && *v > 0.0) {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            format!("{tps:.1} tok/s"),
            Style::default().fg(Color::White),
        ));
    }

    // Estimated session cost (or local indicator)
    if t.is_local {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled("local", Style::default().fg(ACCENT)));
    } else if let Some(cost) = t.estimated_cost_usd.filter(|v| v.is_finite() && *v > 0.0) {
        telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
        telemetry_spans.push(Span::styled(
            format!("~{}", crate::catalog::format_cost_usd(cost)),
            Style::default().fg(Color::Yellow),
        ));
    }

    // Verification gate status
    let v_color = match &t.verify_status {
        VerifyGateStatus::Off | VerifyGateStatus::Idle => MUTED,
        VerifyGateStatus::Verified => ACCENT,
        VerifyGateStatus::Pending(_) => Color::Yellow,
        VerifyGateStatus::Failed(_) => Color::Red,
    };
    let v_label = format!("verify:{}", t.verify_status.short_label());
    telemetry_spans.push(Span::styled(" │ ", Style::default().fg(MUTED)));
    telemetry_spans.push(Span::styled(v_label, Style::default().fg(v_color)));

    let mut lines = vec![Line::from(telemetry_spans)];
    if area.height >= 2 {
        lines.push(Line::from(Span::styled(
            " Ctrl-O tools · Ctrl-T thinking · Ctrl-Y copy code · /diff · /undo · /sessions · Ctrl-C cancel",
            Style::default().fg(MUTED),
        )));
    }

    let footer = Paragraph::new(lines);
    frame.render_widget(footer, area);
}

fn render_slash_popup(frame: &mut Frame, composer_area: Rect, popup: &SlashPopup) {
    let max_visible = popup.matches.len().min(8);
    if max_visible == 0 || composer_area.y < 3 {
        return;
    }
    let height = (max_visible as u16 + 2).min(composer_area.y);
    let width = composer_area.width.min(76);
    let rect = Rect {
        x: composer_area.x,
        y: composer_area.y.saturating_sub(height),
        width,
        height,
    };

    let visible_rows = (height.saturating_sub(2) as usize).max(1);
    let start = popup
        .selected
        .saturating_sub(visible_rows.saturating_sub(1));
    let mut lines = Vec::new();
    for (idx, spec) in popup
        .matches
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_rows)
    {
        let is_sel = idx == popup.selected;
        let row_style = if is_sel {
            Style::default()
                .bg(Color::Rgb(30, 58, 42))
                .fg(Color::White)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:<14} ", spec.name),
                if is_sel {
                    row_style.fg(ACCENT)
                } else {
                    Style::default().fg(ACCENT)
                },
            ),
            Span::styled(spec.summary.to_string(), row_style),
        ]));
    }

    frame.render_widget(Clear, rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACCENT))
        .title(" Commands (Tab complete · Enter run · Esc close) ");
    frame.render_widget(Paragraph::new(lines).block(block), rect);
}

fn render_file_popup(frame: &mut Frame, composer_area: Rect, popup: &FilePopup) {
    let max_visible = popup.matches.len().min(8);
    if max_visible == 0 || composer_area.y < 3 {
        return;
    }
    let height = (max_visible as u16 + 2).min(composer_area.y);
    let width = composer_area.width.min(72);
    let rect = Rect {
        x: composer_area.x,
        y: composer_area.y.saturating_sub(height),
        width,
        height,
    };

    let visible_rows = (height.saturating_sub(2) as usize).max(1);
    let start = popup
        .selected
        .saturating_sub(visible_rows.saturating_sub(1));
    let mut lines = Vec::new();
    for (idx, path) in popup
        .matches
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_rows)
    {
        let is_sel = idx == popup.selected;
        let style = if is_sel {
            Style::default()
                .bg(Color::Rgb(30, 58, 42))
                .fg(Color::White)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        };
        let marker = if is_sel { "▸ " } else { "  " };
        lines.push(Line::from(Span::styled(format!("{marker}{path}"), style)));
    }

    frame.render_widget(Clear, rect);
    let title = if popup.query.is_empty() {
        " Files (@fuzzy · Tab/Enter insert · Esc close) ".to_string()
    } else {
        format!(" Files: @{} (Tab/Enter insert) ", popup.query)
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::Cyan))
        .title(title);
    frame.render_widget(Paragraph::new(lines).block(block), rect);
}

fn render_approval_modal(frame: &mut Frame, area: Rect, modal: &ApprovalModal) {
    let modal_area = centered_rect(84, 78, area);
    frame.render_widget(Clear, modal_area);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::Yellow))
        .title(Span::styled(
            " ⚠ Approval Required ",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(modal_area);
    frame.render_widget(block, modal_area);

    if inner.height < 4 || inner.width < 10 {
        return;
    }

    let action_height = if modal.feedback_mode { 3 } else { 2 };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(1),
            Constraint::Length(action_height),
        ])
        .split(inner);

    // Header
    let hdr = Paragraph::new(vec![
        Line::from(Span::styled(
            modal.header.clone(),
            Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![
            Span::styled(
                modal.tool_name.clone(),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({})", modal.args_summary),
                Style::default().fg(Color::Gray),
            ),
        ]),
    ]);
    frame.render_widget(hdr, rows[0]);

    // Scrollable diff/command preview
    let total = modal.preview_lines.len();
    let visible = rows[1].height.saturating_sub(2).max(1) as usize;
    let first_shown = (modal.scroll as usize).min(total.saturating_sub(1)) + 1;
    let last_shown = (modal.scroll as usize + visible).min(total);
    let preview_title = if total > visible {
        format!(" Preview (lines {first_shown}-{last_shown}/{total} · ↑/↓/PgUp/PgDn scroll) ")
    } else {
        " Preview ".to_string()
    };
    let preview_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(MUTED))
        .title(preview_title);
    let diff_lines: Vec<Line<'static>> = modal
        .preview_lines
        .iter()
        .skip(modal.scroll as usize)
        .take(visible)
        .map(|l| style_diff_line(l))
        .collect();
    let preview = Paragraph::new(diff_lines).block(preview_block);
    frame.render_widget(preview, rows[1]);

    // Bottom action bar or inline feedback editor
    if modal.feedback_mode {
        let fb_block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan))
            .title(" Edit / Feedback note (Enter to send denial · Esc back) ");
        let fb_inner = fb_block.inner(rows[2]);
        let (h_scroll, cursor_offset) =
            horizontal_scroll_and_cursor(&modal.feedback_input, fb_inner.width);
        let fb_para = Paragraph::new(modal.feedback_input.clone())
            .block(fb_block)
            .scroll((0, h_scroll));
        frame.render_widget(fb_para, rows[2]);
        if fb_inner.width > 0 && fb_inner.height > 0 {
            frame.set_cursor_position(Position::new(fb_inner.x + cursor_offset, fb_inner.y));
        }
    } else {
        let mut actions = vec![
            Span::styled("[y]", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::raw(" approve once   "),
            Span::styled("[n]", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
            Span::raw(" deny   "),
        ];
        if modal.session_choices {
            actions.push(Span::styled(
                "[a]",
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ));
            actions.push(Span::raw(" approve session   "));
        }
        actions.push(Span::styled(
            "[e]",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
        actions.push(Span::raw(" deny with feedback"));

        let bar = Paragraph::new(vec![Line::from(""), Line::from(actions)])
            .alignment(Alignment::Center);
        frame.render_widget(bar, rows[2]);
    }
}

fn render_viewer_modal(frame: &mut Frame, area: Rect, viewer: &ViewerModal) {
    let modal_area = centered_rect(86, 80, area);
    frame.render_widget(Clear, modal_area);

    let (border_color, title_prefix) = match &viewer.kind {
        ViewerKind::Diff => (Color::Cyan, " ⇄ "),
        ViewerKind::UndoConfirm { .. } => (Color::Yellow, " ↶ "),
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_color))
        .title(Span::styled(
            format!("{title_prefix}{} ", viewer.title),
            Style::default()
                .fg(border_color)
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(modal_area);
    frame.render_widget(block, modal_area);

    if inner.height < 4 || inner.width < 10 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(2)])
        .split(inner);

    let total = viewer.lines.len();
    let visible = rows[0].height.saturating_sub(2).max(1) as usize;
    let first_shown = (viewer.scroll as usize).min(total.saturating_sub(1)) + 1;
    let last_shown = (viewer.scroll as usize + visible).min(total);
    let body_title = if total > visible {
        format!(" Lines {first_shown}-{last_shown}/{total} · ↑/↓/PgUp/PgDn scroll ")
    } else {
        format!(" {total} line{} ", if total == 1 { "" } else { "s" })
    };
    let body_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(MUTED))
        .title(body_title);
    let styled: Vec<Line<'static>> = viewer
        .lines
        .iter()
        .skip(viewer.scroll as usize)
        .take(visible)
        .map(|l| style_diff_line(l))
        .collect();
    let body = Paragraph::new(styled).block(body_block);
    frame.render_widget(body, rows[0]);

    let actions = match &viewer.kind {
        ViewerKind::Diff => vec![
            Span::styled("[y/c]", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::raw(" copy diff (OSC 52)   "),
            Span::styled("[↑/↓/PgUp/PgDn]", Style::default().fg(Color::Cyan)),
            Span::raw(" scroll   "),
            Span::styled("[Esc/q]", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" close"),
        ],
        ViewerKind::UndoConfirm { .. } => vec![
            Span::styled("[y/Enter]", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::raw(" confirm undo   "),
            Span::styled("[n/Esc]", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
            Span::raw(" cancel   "),
            Span::styled("[↑/↓/PgUp/PgDn]", Style::default().fg(Color::Cyan)),
            Span::raw(" scroll"),
        ],
    };
    let bar = Paragraph::new(vec![Line::from(""), Line::from(actions)])
        .alignment(Alignment::Center);
    frame.render_widget(bar, rows[1]);
}

fn render_picker_modal(frame: &mut Frame, area: Rect, picker: &PickerModal) {
    let modal_area = centered_rect(82, 74, area);
    frame.render_widget(Clear, modal_area);

    let accent = match picker.kind {
        PickerKind::Model => Color::Cyan,
        PickerKind::Sessions => ACCENT,
        PickerKind::Local => Color::Yellow,
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(accent))
        .title(Span::styled(
            format!(" {} ", picker.title),
            Style::default()
                .fg(accent)
                .add_modifier(Modifier::BOLD),
        ));
    let inner = block.inner(modal_area);
    frame.render_widget(block, modal_area);

    if inner.height < 4 || inner.width < 10 {
        return;
    }

    let footer_height = if picker.rename_mode.is_some() {
        3
    } else if picker.kind == PickerKind::Sessions
        || picker.confirm_delete.is_some()
        || picker.status_hint.is_some()
    {
        2
    } else {
        0
    };

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(1),
            Constraint::Length(footer_height),
        ])
        .split(inner);

    // Filter bar
    let filter_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(MUTED))
        .title(" Filter ");
    let filter_inner = filter_block.inner(rows[0]);
    let (h_scroll, cursor_offset) = if picker.filter.is_empty() {
        (0, 0)
    } else {
        horizontal_scroll_and_cursor(&picker.filter, filter_inner.width)
    };
    let filter_text = if picker.filter.is_empty() {
        Line::from(Span::styled("Type to filter…", Style::default().fg(MUTED)))
    } else {
        Line::from(Span::raw(picker.filter.clone()))
    };
    frame.render_widget(
        Paragraph::new(filter_text)
            .block(filter_block)
            .scroll((0, h_scroll)),
        rows[0],
    );

    if picker.rename_mode.is_none()
        && picker.confirm_delete.is_none()
        && filter_inner.width > 0
        && filter_inner.height > 0
    {
        frame.set_cursor_position(Position::new(
            filter_inner.x + cursor_offset,
            filter_inner.y,
        ));
    }

    // Filtered list
    let indices = picker.filtered_indices();
    let max_visible = rows[1].height as usize;
    let mut lines = Vec::new();

    if indices.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No matching items.",
            Style::default().fg(MUTED),
        )));
    } else {
        let start = picker
            .selected
            .saturating_sub(max_visible.saturating_sub(1));
        for (pos, &item_idx) in indices.iter().enumerate().skip(start).take(max_visible) {
            let item = &picker.items[item_idx];
            let is_sel = pos == picker.selected;
            let row_bg = if is_sel {
                Style::default()
                    .bg(Color::Rgb(30, 58, 42))
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            let marker = if item.active { "* " } else { "  " };
            lines.push(Line::from(vec![
                Span::styled(marker, row_bg.fg(ACCENT)),
                Span::styled(
                    format!("{:<32} ", item.title),
                    if is_sel { row_bg.fg(ACCENT) } else { Style::default().fg(Color::White) },
                ),
                Span::styled(
                    item.subtitle.clone(),
                    if is_sel { row_bg } else { Style::default().fg(Color::Gray) },
                ),
            ]));
        }
    }

    frame.render_widget(Paragraph::new(lines), rows[1]);

    // Bottom bar for Sessions picker rename/delete/hints
    if footer_height > 0 {
        if let Some(ref ren) = picker.rename_mode {
            let ren_block = Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan))
                .title(format!(
                    " Rename {} (Enter save · empty/'-' clears · Esc cancel) ",
                    &ren.session_id[..ren.session_id.len().min(12)]
                ));
            let ren_inner = ren_block.inner(rows[2]);
            let (h_scroll, cursor_offset) =
                horizontal_scroll_and_cursor(&ren.input, ren_inner.width);
            frame.render_widget(
                Paragraph::new(ren.input.clone())
                    .block(ren_block)
                    .scroll((0, h_scroll)),
                rows[2],
            );
            if ren_inner.width > 0 && ren_inner.height > 0 {
                frame.set_cursor_position(Position::new(ren_inner.x + cursor_offset, ren_inner.y));
            }
        } else if let Some((_, ref label)) = picker.confirm_delete {
            let bar = Paragraph::new(vec![
                Line::from(""),
                Line::from(vec![
                    Span::styled(
                        format!("Delete session '{label}'?  "),
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("[y/Enter]", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
                    Span::raw(" delete   "),
                    Span::styled("[n/Esc]", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
                    Span::raw(" cancel"),
                ]),
            ])
            .alignment(Alignment::Center);
            frame.render_widget(bar, rows[2]);
        } else if let Some(ref hint) = picker.status_hint {
            let bar = Paragraph::new(vec![
                Line::from(""),
                Line::from(Span::styled(hint.clone(), Style::default().fg(Color::Yellow))),
            ])
            .alignment(Alignment::Center);
            frame.render_widget(bar, rows[2]);
        } else if picker.kind == PickerKind::Sessions {
            let bar = Paragraph::new(vec![
                Line::from(""),
                Line::from(vec![
                    Span::styled("[Enter]", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
                    Span::raw(" resume   "),
                    Span::styled("[Ctrl-R]", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                    Span::raw(" rename   "),
                    Span::styled("[Ctrl-D]", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
                    Span::raw(" delete   "),
                    Span::styled("[Esc]", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                    Span::raw(" close"),
                ]),
            ])
            .alignment(Alignment::Center);
            frame.render_widget(bar, rows[2]);
        }
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let popup_v = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);

    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(popup_v[1])[1]
}

/// One character as it appears on screen, with its width in columns.
#[derive(Clone, Copy)]
struct Cell<'a> {
    symbol: &'a str,
    style: Style,
    width: usize,
}

/// Break a line at word boundaries to fit `width` columns. Continuation rows
/// line up with the text of the first one, and the bar of a code block or quote
/// runs on beside them. Tabs become spaces, and other control characters are
/// dropped: printed as they are, they would move the terminal's cursor.
fn wrap_line(line: Line<'static>, width: usize) -> Vec<Line<'static>> {
    let printable = !line.spans.iter().any(|span| span.content.contains(char::is_control));
    if printable && line.width() <= width {
        return vec![line];
    }
    let line = if printable { line } else { without_escapes(&line) };
    let mut cells = Vec::new();
    for grapheme in line.styled_graphemes(Style::default()) {
        let (symbol, style) = (grapheme.symbol, grapheme.style);
        if symbol == "\t" {
            cells.extend([Cell { symbol: " ", style, width: 1 }; 4]);
        } else if !symbol.contains(char::is_control) {
            let width = if symbol.len() == 1 { 1 } else { Span::raw(symbol).width() };
            cells.push(Cell { symbol, style, width });
        }
    }

    let mut indent = hanging_indent(&cells);
    if indent.len() > width / 2 {
        indent.truncate(width / 2);
    }
    let mut rows = Vec::new();
    let mut start = 0;
    loop {
        let margin: &[Cell<'_>] = if rows.is_empty() { &[] } else { &indent };
        let mut room = width - margin.len();
        // The first cell always goes in, or a wide one could stall the loop.
        let fits = cells[start..].iter().enumerate()
            .take_while(|(i, cell)| {
                let ok = *i == 0 || cell.width <= room;
                room = room.saturating_sub(cell.width);
                ok
            })
            .count();
        let mut end = start + fits;
        let mut next = end;
        if end < cells.len() {
            // Not inside the first row's own indent, which would leave it empty.
            let text_start = if rows.is_empty() { indent.len() } else { start };
            if let Some(space) = (text_start + 1..=end).rev().find(|&i| cells[i].symbol == " ") {
                end = space;
                next = space;
            }
            while cells.get(next).is_some_and(|cell| cell.symbol == " ") {
                next += 1;
            }
        }
        rows.push(to_line(margin.iter().chain(&cells[start..end])));
        if next >= cells.len() {
            return rows;
        }
        start = next;
    }
}

/// The margin for a line's continuation rows: its leading spaces and markers
/// (`• `, `12. `, `▸ ✓ `), blanked except for a bar, which continues.
fn hanging_indent<'a>(cells: &[Cell<'a>]) -> Vec<Cell<'a>> {
    let symbol = |i: usize| cells.get(i).map(|cell| cell.symbol);
    let mut end = 0;
    loop {
        while symbol(end) == Some(" ") {
            end += 1;
        }
        let digits = (end..cells.len()).take_while(|&i| cells[i].symbol.chars().all(|c| c.is_ascii_digit())).count();
        let marker = if digits > 0 && symbol(end + digits) == Some(".") {
            digits + 1
        } else if symbol(end).is_some_and(|s| !s.contains(char::is_alphanumeric)) {
            1
        } else {
            break;
        };
        if symbol(end + marker) != Some(" ") {
            break;
        }
        end += marker;
    }
    cells[..end].iter()
        .flat_map(|cell| {
            let symbol = if matches!(cell.symbol, "│" | "▎") { cell.symbol } else { " " };
            std::iter::repeat_n(Cell { symbol, style: cell.style, width: 1 }, cell.width)
        })
        .collect()
}

fn to_line<'a>(cells: impl Iterator<Item = &'a Cell<'a>>) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for cell in cells {
        match spans.last_mut() {
            Some(span) if span.style == cell.style => span.content.to_mut().push_str(cell.symbol),
            _ => spans.push(Span::styled(cell.symbol.to_string(), cell.style)),
        }
    }
    Line::from(spans)
}

/// Remove terminal escape sequences such as colours (`ESC [ 31 m`).
fn without_escapes(line: &Line<'_>) -> Line<'static> {
    let strip = |text: &str| {
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\u{1b}' && chars.next_if_eq(&'[').is_some() {
                while chars.next().is_some_and(|c| !('@'..='~').contains(&c)) {}
            } else {
                out.push(c);
            }
        }
        out
    };
    let spans: Vec<_> = line.spans.iter().map(|span| Span::styled(strip(&span.content), span.style)).collect();
    Line::from(spans).style(line.style)
}

#[cfg(test)]
mod tests {
    use super::{horizontal_scroll_and_cursor, sat_u16};

    #[test]
    fn sat_u16_clamps_values_above_u16_max() {
        assert_eq!(sat_u16(0), 0);
        assert_eq!(sat_u16(123), 123);
        assert_eq!(sat_u16(u16::MAX as usize), u16::MAX);
        assert_eq!(sat_u16(u16::MAX as usize + 1), u16::MAX);
        assert_eq!(sat_u16(usize::MAX), u16::MAX);
    }

    #[test]
    fn horizontal_scroll_and_cursor_measures_wide_unicode_and_scrolls_long_lines() {
        // CJK chars are 2 display columns each; 2 chars = 4 columns.
        assert_eq!(horizontal_scroll_and_cursor("你好", 10), (0, 4));
        // Emoji (2 cols) + ASCII (1 col) = 3 columns.
        assert_eq!(horizontal_scroll_and_cursor("🚀a", 10), (0, 3));
        // Long ASCII line exceeding 10 cols scrolls so cursor sits at column 9.
        assert_eq!(horizontal_scroll_and_cursor("0123456789abc", 10), (4, 9));
        // Long CJK line (6 chars = 12 cols) in 10-col box scrolls by 3, cursor at 9.
        assert_eq!(horizontal_scroll_and_cursor("你好世界测试", 10), (3, 9));
        // Zero-width box never panics.
        assert_eq!(horizontal_scroll_and_cursor("abc", 0), (0, 0));
    }
}
