//! Lightweight streaming-safe markdown and unified-diff styling for `ratatui`.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Render markdown text into styled `ratatui` lines suitable for a live
/// streaming transcript. Handles headings, fenced code blocks, lists,
/// blockquotes, horizontal rules, and inline `` `code` ``, `**bold**`, and
/// `*italic*` spans.
pub fn render_markdown(text: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut in_code_block = false;

    for raw in text.lines() {
        let trimmed = raw.trim_start();
        if let Some(fence_rest) = trimmed.strip_prefix("```") {
            if !in_code_block {
                in_code_block = true;
                let lang = fence_rest.trim();
                let header = if lang.is_empty() {
                    "┌─ code".to_string()
                } else {
                    format!("┌─ {lang}")
                };
                lines.push(Line::from(Span::styled(
                    header,
                    Style::default().fg(Color::DarkGray),
                )));
            } else {
                in_code_block = false;
                lines.push(Line::from(Span::styled(
                    "└─",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            continue;
        }

        if in_code_block {
            lines.push(Line::from(vec![
                Span::styled("│ ", Style::default().fg(Color::DarkGray)),
                Span::styled(raw.to_string(), Style::default().fg(Color::Cyan)),
            ]));
            continue;
        }

        if trimmed.is_empty() {
            lines.push(Line::from(""));
            continue;
        }

        // Horizontal rule
        if matches!(trimmed, "---" | "***" | "___") {
            lines.push(Line::from(Span::styled(
                "────────────────────────────────────────",
                Style::default().fg(Color::DarkGray),
            )));
            continue;
        }

        // Headings
        if let Some(h) = trimmed.strip_prefix("### ") {
            lines.push(Line::from(Span::styled(
                h.to_string(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            lines.push(Line::from(Span::styled(
                h.to_string(),
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )));
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            lines.push(Line::from(Span::styled(
                h.to_string(),
                Style::default()
                    .fg(Color::Rgb(34, 197, 94))
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )));
            continue;
        }

        // Blockquote
        if let Some(q) = trimmed.strip_prefix("> ") {
            let mut spans = vec![Span::styled("▎ ", Style::default().fg(Color::DarkGray))];
            spans.extend(parse_inline_spans(
                q,
                Style::default()
                    .fg(Color::Gray)
                    .add_modifier(Modifier::ITALIC),
            ));
            lines.push(Line::from(spans));
            continue;
        }

        // Unordered list items
        let indent_len = raw.len() - trimmed.len();
        let indent = &raw[..indent_len];
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let mut spans = vec![Span::styled(
                format!("{indent}• "),
                Style::default().fg(Color::Rgb(34, 197, 94)),
            )];
            spans.extend(parse_inline_spans(item, Style::default()));
            lines.push(Line::from(spans));
            continue;
        }

        // Ordered list items (`1. `, `2. `)
        if let Some((num, rest)) = parse_ordered_list_prefix(trimmed) {
            let mut spans = vec![Span::styled(
                format!("{indent}{num}. "),
                Style::default().fg(Color::Rgb(34, 197, 94)),
            )];
            spans.extend(parse_inline_spans(rest, Style::default()));
            lines.push(Line::from(spans));
            continue;
        }

        lines.push(Line::from(parse_inline_spans(raw, Style::default())));
    }

    lines
}

fn parse_ordered_list_prefix(s: &str) -> Option<(&str, &str)> {
    let dot = s.find(". ")?;
    if dot == 0 || dot > 4 {
        return None;
    }
    let num = &s[..dot];
    if num.bytes().all(|b| b.is_ascii_digit()) {
        Some((num, &s[dot + 2..]))
    } else {
        None
    }
}

/// Parse inline markdown spans (`code`, **bold**, *italic*) safely even when
/// delimiters are incomplete mid-stream.
pub fn parse_inline_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut plain_start = 0usize;

    let flush_plain = |spans: &mut Vec<Span<'static>>, start: usize, end: usize| {
        if end > start {
            spans.push(Span::styled(text[start..end].to_string(), base));
        }
    };

    while i < bytes.len() {
        // Inline code: `...`
        if bytes[i] == b'`' {
            if let Some(rel_end) = text[i + 1..].find('`') {
                let end = i + 1 + rel_end;
                flush_plain(&mut spans, plain_start, i);
                spans.push(Span::styled(
                    text[i + 1..end].to_string(),
                    base.fg(Color::Yellow),
                ));
                i = end + 1;
                plain_start = i;
                continue;
            }
        }

        // Bold: **...**
        if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            if let Some(rel_end) = text[i + 2..].find("**") {
                if rel_end > 0 {
                    let end = i + 2 + rel_end;
                    flush_plain(&mut spans, plain_start, i);
                    spans.push(Span::styled(
                        text[i + 2..end].to_string(),
                        base.add_modifier(Modifier::BOLD),
                    ));
                    i = end + 2;
                    plain_start = i;
                    continue;
                }
            }
        }

        // Italic: *...* (single asterisk, not followed by space)
        if bytes[i] == b'*'
            && i + 1 < bytes.len()
            && bytes[i + 1] != b'*'
            && bytes[i + 1] != b' '
        {
            if let Some(rel_end) = text[i + 1..].find('*') {
                if rel_end > 0 && !text[i + 1..i + 1 + rel_end].ends_with(' ') {
                    let end = i + 1 + rel_end;
                    flush_plain(&mut spans, plain_start, i);
                    spans.push(Span::styled(
                        text[i + 1..end].to_string(),
                        base.add_modifier(Modifier::ITALIC),
                    ));
                    i = end + 1;
                    plain_start = i;
                    continue;
                }
            }
        }

        // Advance one UTF-8 char
        let ch_len = text[i..].chars().next().map(char::len_utf8).unwrap_or(1);
        i += ch_len;
    }

    flush_plain(&mut spans, plain_start, bytes.len());
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), base));
    }
    spans
}

/// Style unified-diff or shell-command preview lines for the approval modal.
pub fn style_diff_line(line: &str) -> Line<'static> {
    if line.starts_with("+++") || line.starts_with("---") {
        Line::from(Span::styled(
            line.to_string(),
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ))
    } else if line.starts_with("@@") {
        Line::from(Span::styled(
            line.to_string(),
            Style::default().fg(Color::Cyan),
        ))
    } else if line.starts_with('+') {
        Line::from(Span::styled(
            line.to_string(),
            Style::default().fg(Color::Green),
        ))
    } else if line.starts_with('-') {
        Line::from(Span::styled(
            line.to_string(),
            Style::default().fg(Color::Red),
        ))
    } else if line.starts_with("$ ") {
        Line::from(Span::styled(
            line.to_string(),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ))
    } else if line.starts_with("… (") {
        Line::from(Span::styled(
            line.to_string(),
            Style::default().fg(Color::DarkGray),
        ))
    } else {
        Line::from(Span::raw(line.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_headings_code_lists_and_inline_styles() {
        let md = "# Title\n\nHere is `code` and **bold** and *ital*.\n- item 1\n1. step one\n```rust\nlet x = 1;\n```";
        let lines = render_markdown(md);
        assert!(lines.len() >= 7);
        // Heading has bold + underlined
        assert!(lines[0].spans[0].style.add_modifier.contains(Modifier::BOLD));
        // Inline line splits into styled spans
        let inline_line = &lines[2];
        assert!(inline_line
            .spans
            .iter()
            .any(|s| s.content == "code" && s.style.fg == Some(Color::Yellow)));
        assert!(inline_line
            .spans
            .iter()
            .any(|s| s.content == "bold" && s.style.add_modifier.contains(Modifier::BOLD)));
        assert!(inline_line
            .spans
            .iter()
            .any(|s| s.content == "ital" && s.style.add_modifier.contains(Modifier::ITALIC)));
        // Fenced code body uses cyan
        assert!(lines
            .iter()
            .any(|l| l.spans.iter().any(|s| s.content == "let x = 1;" && s.style.fg == Some(Color::Cyan))));
    }

    #[test]
    fn incomplete_streaming_markdown_does_not_panic() {
        let partial = "Working on **unclosed bold and `unclosed code\n```rust\nfn main() {";
        let lines = render_markdown(partial);
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn diff_line_styling_distinguishes_add_del_hunk_and_command() {
        assert_eq!(style_diff_line("+added").spans[0].style.fg, Some(Color::Green));
        assert_eq!(style_diff_line("-removed").spans[0].style.fg, Some(Color::Red));
        assert_eq!(style_diff_line("@@ -1,2 +1,2 @@").spans[0].style.fg, Some(Color::Cyan));
        assert_eq!(style_diff_line("$ cargo test").spans[0].style.fg, Some(Color::Yellow));
    }
}
