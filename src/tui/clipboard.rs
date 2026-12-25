//! OSC 52 terminal clipboard copy (works over SSH, `tmux`, and `screen`) and
//! fenced code-block extraction from assistant responses.

use anyhow::{bail, Result};
use std::io::{self, IsTerminal, Write};

use crate::commands::CopyTarget;
use crate::llm::Message;
use crate::tui::app::TranscriptEntry;

/// Conservative payload cap for OSC 52 sequences so terminals do not choke on
/// megabyte-sized copies.
pub const MAX_OSC52_BYTES: usize = 100 * 1024;

/// A fenced code block extracted from an assistant markdown response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeBlock {
    pub lang: String,
    pub code: String,
}

/// Extract all fenced code blocks (```` ```lang ... ``` ````) from markdown text
/// in appearance order.
pub fn extract_code_blocks_from_markdown(text: &str) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    let mut in_fence = false;
    let mut lang = String::new();
    let mut buf = Vec::<&str>::new();

    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_fence {
                in_fence = true;
                lang = rest.trim().to_string();
                buf.clear();
            } else {
                in_fence = false;
                let code = buf.join("\n");
                if !code.is_empty() {
                    blocks.push(CodeBlock {
                        lang: std::mem::take(&mut lang),
                        code,
                    });
                }
                buf.clear();
            }
        } else if in_fence {
            buf.push(line);
        }
    }

    // Handle an unclosed trailing code fence gracefully (e.g. truncated reply).
    if in_fence && !buf.is_empty() {
        blocks.push(CodeBlock {
            lang,
            code: buf.join("\n"),
        });
    }

    blocks
}

/// Extract all fenced code blocks from assistant entries in a TUI transcript.
pub fn extract_transcript_code_blocks(entries: &[TranscriptEntry]) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    for entry in entries {
        if let TranscriptEntry::Assistant { text, .. } = entry {
            blocks.extend(extract_code_blocks_from_markdown(text));
        }
    }
    blocks
}

/// Return the text of the most recent non-empty assistant entry in a TUI transcript.
pub fn last_transcript_reply(entries: &[TranscriptEntry]) -> Option<String> {
    entries.iter().rev().find_map(|entry| match entry {
        TranscriptEntry::Assistant { text, .. } if !text.trim().is_empty() => Some(text.clone()),
        _ => None,
    })
}

/// Extract all fenced code blocks from assistant messages in a conversation.
pub fn extract_message_code_blocks(messages: &[Message]) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    for msg in messages {
        if msg.role == "assistant" && !msg.content.trim().is_empty() {
            blocks.extend(extract_code_blocks_from_markdown(&msg.content));
        }
    }
    blocks
}

/// Return the text of the most recent non-empty assistant message.
pub fn last_message_reply(messages: &[Message]) -> Option<String> {
    messages.iter().rev().find_map(|msg| {
        if msg.role == "assistant" && !msg.content.trim().is_empty() {
            Some(msg.content.clone())
        } else {
            None
        }
    })
}

/// Resolve a [`CopyTarget`] against extracted code blocks and last reply,
/// returning `(content, human_label)`.
pub fn resolve_copy_selection(
    blocks: &[CodeBlock],
    last_reply: Option<String>,
    target: CopyTarget,
) -> Result<(String, String)> {
    match target {
        CopyTarget::LastReply => {
            let reply = last_reply.ok_or_else(|| {
                anyhow::anyhow!("No assistant reply to copy yet.")
            })?;
            let lines = reply.lines().count().max(1);
            Ok((reply, format!("last assistant reply ({lines} line{})", if lines == 1 { "" } else { "s" })))
        }
        CopyTarget::LatestCodeOrReply => {
            if let Some(block) = blocks.last() {
                let lines = block.code.lines().count().max(1);
                let lang = if block.lang.is_empty() {
                    "code".to_string()
                } else {
                    format!("{} code", block.lang)
                };
                Ok((
                    block.code.clone(),
                    format!("latest {lang} block ({lines} line{})", if lines == 1 { "" } else { "s" }),
                ))
            } else if let Some(reply) = last_reply {
                let lines = reply.lines().count().max(1);
                Ok((
                    reply,
                    format!(
                        "last assistant reply (no code blocks; {lines} line{})",
                        if lines == 1 { "" } else { "s" }
                    ),
                ))
            } else {
                bail!("Nothing to copy yet (no assistant replies or code blocks).")
            }
        }
        CopyTarget::CodeBlockFromEnd(n) => {
            if blocks.is_empty() {
                bail!("No code blocks found in this conversation. Use '/copy reply' to copy the last reply.");
            }
            if n == 0 || n > blocks.len() {
                bail!(
                    "Requested code block #{n}, but only {} code block{} exist (1 = latest).",
                    blocks.len(),
                    if blocks.len() == 1 { "" } else { "s" }
                );
            }
            let block = &blocks[blocks.len() - n];
            let lines = block.code.lines().count().max(1);
            let lang = if block.lang.is_empty() {
                "code".to_string()
            } else {
                format!("{} code", block.lang)
            };
            Ok((
                block.code.clone(),
                format!("code block #{n} ({lang}, {lines} line{})", if lines == 1 { "" } else { "s" }),
            ))
        }
    }
}

/// Resolve a [`CopyTarget`] directly from TUI transcript entries.
pub fn resolve_transcript_copy(
    entries: &[TranscriptEntry],
    target: CopyTarget,
) -> Result<(String, String)> {
    let blocks = extract_transcript_code_blocks(entries);
    let reply = last_transcript_reply(entries);
    resolve_copy_selection(&blocks, reply, target)
}

/// Resolve a [`CopyTarget`] directly from conversation messages (for `--no-tui` REPL).
pub fn resolve_messages_copy(
    messages: &[Message],
    target: CopyTarget,
) -> Result<(String, String)> {
    let blocks = extract_message_code_blocks(messages);
    let reply = last_message_reply(messages);
    resolve_copy_selection(&blocks, reply, target)
}

/// Build an OSC 52 clipboard escape sequence for `text`, automatically
/// wrapping with DCS passthrough for `tmux` or GNU `screen` when requested.
pub fn encode_osc52_sequence(text: &str, in_tmux: bool, in_screen: bool) -> Result<String> {
    if text.len() > MAX_OSC52_BYTES {
        bail!(
            "Clipboard payload ({} bytes) exceeds OSC 52 limit ({} bytes).",
            text.len(),
            MAX_OSC52_BYTES
        );
    }
    let b64 = crate::banner::base64_encode(text.as_bytes());
    if in_tmux {
        Ok(format!("\x1bPtmux;\x1b\x1b]52;c;{b64}\x07\x1b\\"))
    } else if in_screen {
        Ok(format!("\x1bP\x1b]52;c;{b64}\x07\x1b\\"))
    } else {
        Ok(format!("\x1b]52;c;{b64}\x07"))
    }
}

/// Emit an OSC 52 clipboard copy sequence to `stdout` when attached to a TTY.
/// Never emits escape bytes to non-TTY pipes or eval runners.
pub fn copy_via_osc52(text: &str) -> Result<()> {
    if !io::stdout().is_terminal() {
        bail!("Clipboard copy requires an interactive TTY (OSC 52 suppressed on non-TTY stdout).");
    }
    let in_tmux = std::env::var_os("TMUX").is_some();
    let in_screen = !in_tmux && std::env::var_os("STY").is_some();
    let seq = encode_osc52_sequence(text, in_tmux, in_screen)?;
    let mut out = io::stdout().lock();
    out.write_all(seq.as_bytes())?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_multiple_code_blocks_and_unclosed_trailing_fence() {
        let md = "Intro\n```rust\nfn a() {}\n```\nMiddle\n```python\nprint(1)\nprint(2)\n```\nTail\n```sh\necho hi";
        let blocks = extract_code_blocks_from_markdown(md);
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0].lang, "rust");
        assert_eq!(blocks[0].code, "fn a() {}");
        assert_eq!(blocks[1].lang, "python");
        assert_eq!(blocks[1].code, "print(1)\nprint(2)");
        assert_eq!(blocks[2].lang, "sh");
        assert_eq!(blocks[2].code, "echo hi");
    }

    #[test]
    fn resolve_copy_selection_picks_latest_nth_or_reply_fallback() {
        let blocks = vec![
            CodeBlock {
                lang: "rust".into(),
                code: "let a = 1;".into(),
            },
            CodeBlock {
                lang: "sh".into(),
                code: "cargo test".into(),
            },
        ];
        let (code, label) = resolve_copy_selection(
            &blocks,
            Some("full reply".into()),
            CopyTarget::LatestCodeOrReply,
        )
        .unwrap();
        assert_eq!(code, "cargo test");
        assert!(label.contains("latest sh code block"), "{label}");

        let (prev, prev_label) = resolve_copy_selection(
            &blocks,
            Some("full reply".into()),
            CopyTarget::CodeBlockFromEnd(2),
        )
        .unwrap();
        assert_eq!(prev, "let a = 1;");
        assert!(prev_label.contains("#2"), "{prev_label}");

        assert!(resolve_copy_selection(&blocks, None, CopyTarget::CodeBlockFromEnd(3)).is_err());

        let (reply, reply_label) = resolve_copy_selection(
            &[],
            Some("plain prose answer".into()),
            CopyTarget::LatestCodeOrReply,
        )
        .unwrap();
        assert_eq!(reply, "plain prose answer");
        assert!(reply_label.contains("no code blocks"), "{reply_label}");
    }

    #[test]
    fn encodes_osc52_plain_tmux_and_screen_and_enforces_size_limit() {
        assert_eq!(
            encode_osc52_sequence("hello", false, false).unwrap(),
            "\x1b]52;c;aGVsbG8=\x07"
        );
        assert_eq!(
            encode_osc52_sequence("hello", true, false).unwrap(),
            "\x1bPtmux;\x1b\x1b]52;c;aGVsbG8=\x07\x1b\\"
        );
        assert_eq!(
            encode_osc52_sequence("hello", false, true).unwrap(),
            "\x1bP\x1b]52;c;aGVsbG8=\x07\x1b\\"
        );
        let huge = "x".repeat(MAX_OSC52_BYTES + 1);
        assert!(encode_osc52_sequence(&huge, false, false).is_err());
    }
}
