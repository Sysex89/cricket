//! Scratch-file offloading for oversized tool outputs.
//!
//! When a tool output exceeds its character cap during an active agent turn
//! (outside `--plan` mode), the full **redacted** output is spilled to
//! `<codebase_root>/.cricket/scratch/<session_id>/<seq>_<tool>.txt` so the
//! model receives the usual head+tail preview *plus* a confined, readable path
//! it can inspect with `read_file` or `grep`.

use anyhow::{bail, ensure, Context, Result};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::security::redact;

use super::truncate_output;

/// Default maximum number of spilled files kept per session.
pub const DEFAULT_MAX_FILES: usize = 20;

/// Default maximum total bytes spilled per session (10 MiB).
pub const DEFAULT_MAX_TOTAL_BYTES: u64 = 10 * 1024 * 1024;

/// Default maximum bytes written for a single spilled output (2 MiB).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

const SCRATCH_PARENT: &str = ".cricket";
const SCRATCH_SUBDIR: &str = "scratch";

tokio::task_local! {
    static CURRENT_OFFLOADER: Arc<OutputOffloader>;
}

/// Manages session-scoped scratch files inside `<root>/.cricket/scratch/<sid>`.
#[derive(Debug)]
pub struct OutputOffloader {
    root: PathBuf,
    session_id: String,
    enabled: bool,
    explicit_key: Option<String>,
    max_files: usize,
    max_total_bytes: u64,
    max_file_bytes: u64,
    next_seq: AtomicUsize,
    files_written: AtomicUsize,
    bytes_written: AtomicU64,
}

impl OutputOffloader {
    /// Construct a new offloader for `session_id` anchored at `codebase_root`.
    /// Directories are created lazily on the first spilled output so clean
    /// repositories never gain a `.cricket/` directory unless needed.
    pub fn new(
        codebase_root: PathBuf,
        session_id: impl Into<String>,
        enabled: bool,
        explicit_key: Option<String>,
    ) -> Self {
        Self {
            root: codebase_root,
            session_id: session_id.into(),
            enabled,
            explicit_key,
            max_files: DEFAULT_MAX_FILES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            next_seq: AtomicUsize::new(1),
            files_written: AtomicUsize::new(0),
            bytes_written: AtomicU64::new(0),
        }
    }

    /// Construct a disabled offloader (used in tests or `--plan` mode).
    #[allow(dead_code)]
    pub fn disabled() -> Self {
        Self::new(PathBuf::new(), "disabled", false, None)
    }

    /// Adjust per-session quotas (primarily for unit tests).
    #[cfg(test)]
    pub fn with_limits(mut self, max_files: usize, max_total_bytes: u64, max_file_bytes: u64) -> Self {
        self.max_files = max_files;
        self.max_total_bytes = max_total_bytes;
        self.max_file_bytes = max_file_bytes;
        self
    }

    /// Spill `text` (after redacting known API keys) to a private `0o600` file
    /// and return its project-relative path (forward-slash display form).
    pub fn save(&self, tool_name: &str, text: &str) -> Result<(String, usize, bool)> {
        ensure!(self.enabled, "output offloading is disabled");
        ensure!(
            self.files_written.load(Ordering::Relaxed) < self.max_files,
            "scratch file count quota reached"
        );
        ensure!(
            self.bytes_written.load(Ordering::Relaxed) < self.max_total_bytes,
            "scratch byte quota reached"
        );

        let safe_session = sanitize_segment(&self.session_id);
        let safe_tool = sanitize_segment(tool_name);
        let dot_dir = self.root.join(SCRATCH_PARENT);
        let scratch_dir = dot_dir.join(SCRATCH_SUBDIR);
        let sess_dir = scratch_dir.join(&safe_session);

        ensure_real_dir(&dot_dir)?;
        ensure_real_dir(&scratch_dir)?;
        ensure_real_dir(&sess_dir)?;

        let redacted = redact(text, self.explicit_key.as_deref());
        let line_count = redacted.lines().count();

        let remaining_budget = self
            .max_total_bytes
            .saturating_sub(self.bytes_written.load(Ordering::Relaxed));
        let cap = self.max_file_bytes.min(remaining_budget) as usize;
        let (payload, file_capped) = cap_utf8(&redacted, cap);

        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let filename = format!("{:04}_{}.txt", seq, safe_tool);
        let full_path = sess_dir.join(&filename);

        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&full_path)
            .with_context(|| format!("Failed to create scratch file {}", full_path.display()))?;
        file.write_all(payload.as_bytes())?;
        if file_capped {
            file.write_all(b"\n... [scratch file capped]\n")?;
        }
        file.flush()?;

        let written = payload.len() as u64;
        self.files_written.fetch_add(1, Ordering::Relaxed);
        self.bytes_written.fetch_add(written, Ordering::Relaxed);

        let rel = format!(
            "{}/{}/{}/{}",
            SCRATCH_PARENT, SCRATCH_SUBDIR, safe_session, filename
        );
        Ok((rel, line_count, file_capped))
    }

    /// Remove this session's scratch directory and any empty parent dirs
    /// without following symlinks.
    pub fn cleanup(&self) {
        if !self.enabled && self.root.as_os_str().is_empty() {
            return;
        }
        let dot_dir = self.root.join(SCRATCH_PARENT);
        let scratch_dir = dot_dir.join(SCRATCH_SUBDIR);
        let sess_dir = scratch_dir.join(sanitize_segment(&self.session_id));

        if !is_real_dir(&dot_dir) || !is_real_dir(&scratch_dir) || !is_real_dir(&sess_dir) {
            return;
        }
        let _ = fs::remove_dir_all(&sess_dir);
        let _ = fs::remove_dir(&scratch_dir);
        let _ = fs::remove_dir(&dot_dir);
    }
}

/// Run `fut` with `offloader` bound as the task-local offload target.
pub async fn with_offloader<F>(offloader: Arc<OutputOffloader>, fut: F) -> F::Output
where
    F: std::future::Future,
{
    CURRENT_OFFLOADER.scope(offloader, fut).await
}

/// Truncate `text` to `max_chars`. If an active, enabled offloader is bound to
/// the current task, spill the full redacted output to a scratch file and
/// embed its project-relative path and `read_file` hint inside the elision
/// marker. Always falls back cleanly to [`truncate_output`] on any error.
pub fn truncate_or_offload(tool_name: &str, text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }

    let spilled = CURRENT_OFFLOADER
        .try_with(|offloader| offloader.save(tool_name, text).ok())
        .ok()
        .flatten();

    let Some((rel_path, line_count, file_capped)) = spilled else {
        return truncate_output(text, max_chars);
    };

    let head_len = max_chars * 2 / 3;
    let tail_len = max_chars.saturating_sub(head_len);
    let chars: Vec<char> = text.chars().collect();
    let head: String = chars[..head_len].iter().collect();
    let tail: String = chars[total - tail_len..].iter().collect();
    let omitted = total - head_len - tail_len;
    let cap_note = if file_capped { " (capped)" } else { "" };

    format!(
        "{head}\n\n... [{omitted} characters truncated; full redacted output saved to \
         {rel_path} ({line_count} lines{cap_note}). \
         Use read_file(path='{rel_path}', offset=..., limit=...) or grep to inspect it.] ...\n\n{tail}"
    )
}

fn sanitize_segment(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if cleaned.is_empty() {
        "item".to_string()
    } else {
        cleaned
    }
}

fn is_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_dir() && !m.file_type().is_symlink())
        .unwrap_or(false)
}

fn ensure_real_dir(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("Refusing symlinked scratch directory: {}", path.display());
            }
            if !meta.file_type().is_dir() {
                bail!("Scratch path is not a directory: {}", path.display());
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir(path)
                .with_context(|| format!("Failed to create scratch directory {}", path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
            }
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

fn cap_utf8(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn short_output_skips_scratch_creation() {
        let tmp = tempfile::tempdir().unwrap();
        let off = Arc::new(OutputOffloader::new(tmp.path().to_path_buf(), "s1", true, None));
        let out = with_offloader(Arc::clone(&off), async {
            truncate_or_offload("bash", "hello world", 100)
        })
        .await;
        assert_eq!(out, "hello world");
        assert!(!tmp.path().join(".cricket").exists());
    }

    #[tokio::test]
    async fn long_output_spills_redacted_file_and_cleans_up() {
        let tmp = tempfile::tempdir().unwrap();
        let secret = "sk-super-secret-value-12345";
        let off = Arc::new(OutputOffloader::new(
            tmp.path().to_path_buf(),
            "sess-1",
            true,
            Some(secret.to_string()),
        ));
        let body = format!(
            "header\nkey={}\n{}\nfooter\n",
            secret,
            (0..200).map(|i| format!("line {i}\n")).collect::<String>()
        );
        let out = with_offloader(Arc::clone(&off), async {
            truncate_or_offload("bash", &body, 200)
        })
        .await;
        assert!(out.contains(".cricket/scratch/sess-1/0001_bash.txt"), "got: {out}");
        assert!(out.contains("read_file("));
        let spilled = tmp.path().join(".cricket/scratch/sess-1/0001_bash.txt");
        let saved = fs::read_to_string(&spilled).unwrap();
        assert!(!saved.contains(secret), "secret leaked to scratch file");
        assert!(saved.contains("<redacted>"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&spilled).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        off.cleanup();
        assert!(!tmp.path().join(".cricket").exists());
    }

    #[tokio::test]
    async fn quota_and_disabled_fall_back_to_truncate_output() {
        let tmp = tempfile::tempdir().unwrap();
        let off = Arc::new(
            OutputOffloader::new(tmp.path().to_path_buf(), "q1", true, None)
                .with_limits(1, 100_000, 100_000),
        );
        let text = "x".repeat(500);
        let first = with_offloader(Arc::clone(&off), async {
            truncate_or_offload("grep", &text, 100)
        })
        .await;
        assert!(first.contains(".cricket/scratch/q1/0001_grep.txt"));

        let second = with_offloader(Arc::clone(&off), async {
            truncate_or_offload("grep", &text, 100)
        })
        .await;
        assert!(second.contains("characters truncated to save tokens"));
        assert!(!second.contains("0002_grep.txt"));

        let disabled = Arc::new(OutputOffloader::new(tmp.path().to_path_buf(), "d1", false, None));
        let out = with_offloader(disabled, async {
            truncate_or_offload("bash", &text, 100)
        })
        .await;
        assert!(out.contains("characters truncated to save tokens"));
        assert!(!tmp.path().join(".cricket/scratch/d1").exists());
        off.cleanup();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlinked_scratch_dir_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), tmp.path().join(".cricket")).unwrap();
        let off = Arc::new(OutputOffloader::new(tmp.path().to_path_buf(), "sym", true, None));
        let out = with_offloader(off, async {
            truncate_or_offload("bash", &"y".repeat(400), 100)
        })
        .await;
        assert!(out.contains("characters truncated to save tokens"));
        assert!(fs::read_dir(outside.path()).unwrap().next().is_none());
    }
}
