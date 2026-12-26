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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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
const CAP_NOTICE: &[u8] = b"\n... [scratch file capped]\n";

tokio::task_local! {
    static CURRENT_OFFLOADER: Arc<OutputOffloader>;
}

#[derive(Debug, Default)]
struct QuotaUsage {
    files_written: usize,
    bytes_written: u64,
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
    usage: Mutex<QuotaUsage>,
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
            usage: Mutex::new(QuotaUsage::default()),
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
    #[cfg(test)]
    pub fn save(&self, tool_name: &str, text: &str) -> Result<(String, usize, bool)> {
        ensure!(self.enabled, "output offloading is disabled");
        let redacted = redact(text, self.explicit_key.as_deref());
        self.save_redacted(tool_name, &redacted)
    }

    fn save_redacted(&self, tool_name: &str, redacted: &str) -> Result<(String, usize, bool)> {
        ensure!(self.enabled, "output offloading is disabled");

        let safe_session = sanitize_segment(&self.session_id);
        let safe_tool = sanitize_segment(tool_name);
        let line_count = redacted.lines().count();

        let (payload_len, write_cap_notice, file_capped, reserved_bytes) = {
            let mut usage = self
                .usage
                .lock()
                .map_err(|_| anyhow::anyhow!("scratch quota lock poisoned"))?;
            ensure!(
                usage.files_written < self.max_files,
                "scratch file count quota reached"
            );
            ensure!(
                usage.bytes_written < self.max_total_bytes,
                "scratch byte quota reached"
            );

            let remaining_budget = self.max_total_bytes.saturating_sub(usage.bytes_written);
            let max_bytes = self.max_file_bytes.min(remaining_budget) as usize;
            ensure!(max_bytes > 0, "scratch byte quota reached");

            let (payload, write_cap_notice, file_capped) = if redacted.len() <= max_bytes {
                (redacted, false, false)
            } else if max_bytes >= CAP_NOTICE.len() {
                let (capped, _) = cap_utf8(redacted, max_bytes - CAP_NOTICE.len());
                (capped, true, true)
            } else {
                let (capped, _) = cap_utf8(redacted, max_bytes);
                ensure!(!capped.is_empty(), "scratch byte quota reached");
                (capped, false, true)
            };

            let reserved = payload.len() as u64
                + if write_cap_notice {
                    CAP_NOTICE.len() as u64
                } else {
                    0
                };
            usage.files_written += 1;
            usage.bytes_written += reserved;
            (payload.len(), write_cap_notice, file_capped, reserved)
        };

        let write_result = (|| -> Result<String> {
            let dot_dir = self.root.join(SCRATCH_PARENT);
            let scratch_dir = dot_dir.join(SCRATCH_SUBDIR);
            let sess_dir = scratch_dir.join(&safe_session);

            ensure_real_dir(&dot_dir)?;
            ensure_real_dir(&scratch_dir)?;
            ensure_real_dir(&sess_dir)?;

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
            let mut file = opts.open(&full_path).with_context(|| {
                format!("Failed to create scratch file {}", full_path.display())
            })?;
            let payload = &redacted[..payload_len];
            let io_res = (|| -> std::io::Result<()> {
                file.write_all(payload.as_bytes())?;
                if write_cap_notice {
                    file.write_all(CAP_NOTICE)?;
                }
                file.flush()
            })();
            if let Err(err) = io_res {
                drop(file);
                let _ = fs::remove_file(&full_path);
                return Err(err.into());
            }

            Ok(format!(
                "{}/{}/{}/{}",
                SCRATCH_PARENT, SCRATCH_SUBDIR, safe_session, filename
            ))
        })();

        match write_result {
            Ok(rel) => Ok((rel, line_count, file_capped)),
            Err(err) => {
                if let Ok(mut usage) = self.usage.lock() {
                    usage.files_written = usage.files_written.saturating_sub(1);
                    usage.bytes_written = usage.bytes_written.saturating_sub(reserved_bytes);
                }
                Err(err)
            }
        }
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
    let explicit_key = CURRENT_OFFLOADER
        .try_with(|offloader| offloader.explicit_key.clone())
        .ok()
        .flatten();
    let redacted = redact(text, explicit_key.as_deref());
    let total = redacted.chars().count();
    if total <= max_chars {
        return redacted;
    }

    let spilled = CURRENT_OFFLOADER
        .try_with(|offloader| offloader.save_redacted(tool_name, &redacted).ok())
        .ok()
        .flatten();

    let Some((rel_path, line_count, file_capped)) = spilled else {
        return truncate_output(&redacted, max_chars);
    };

    let head_len = max_chars * 2 / 3;
    let tail_len = max_chars.saturating_sub(head_len);
    let chars: Vec<char> = redacted.chars().collect();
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

fn verify_real_dir(path: &Path, meta: &fs::Metadata) -> Result<()> {
    if meta.file_type().is_symlink() {
        bail!("Refusing symlinked scratch directory: {}", path.display());
    }
    if !meta.file_type().is_dir() {
        bail!("Scratch path is not a directory: {}", path.display());
    }
    Ok(())
}

fn ensure_real_dir(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => verify_real_dir(path, &meta),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => match fs::create_dir(path) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
                }
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let meta = fs::symlink_metadata(path)?;
                verify_real_dir(path, &meta)
            }
            Err(e) => Err(e)
                .with_context(|| format!("Failed to create scratch directory {}", path.display())),
        },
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

    #[tokio::test]
    async fn truncate_or_offload_redacts_head_and_tail_previews() {
        let tmp = tempfile::tempdir().unwrap();
        let reg_secret = "sk-registered-offload-preview-secret-998877";
        let explicit_secret = "sk-explicit-offload-preview-secret-112233";
        crate::security::register_secret(reg_secret);

        let off = Arc::new(OutputOffloader::new(
            tmp.path().to_path_buf(),
            "redact-preview",
            true,
            Some(explicit_secret.to_string()),
        ));
        let body = format!(
            "HEAD reg={reg_secret} exp={explicit_secret}\n{}\nTAIL reg={reg_secret} exp={explicit_secret}\n",
            "middle-padding-line\n".repeat(40)
        );

        let out = with_offloader(Arc::clone(&off), async {
            truncate_or_offload("bash", &body, 220)
        })
        .await;

        // Neither inline head/tail preview nor spilled scratch file may leak secrets.
        assert!(!out.contains(reg_secret), "registered secret leaked in preview: {out}");
        assert!(!out.contains(explicit_secret), "explicit secret leaked in preview: {out}");
        assert!(out.contains("<redacted>"), "expected redaction marker in preview: {out}");
        assert!(out.contains(".cricket/scratch/redact-preview/0001_bash.txt"));

        let saved = fs::read_to_string(
            tmp.path().join(".cricket/scratch/redact-preview/0001_bash.txt"),
        )
        .unwrap();
        assert!(!saved.contains(reg_secret), "registered secret leaked to file");
        assert!(!saved.contains(explicit_secret), "explicit secret leaked to file");

        // Fallback without an active offloader also redacts registered secrets in head/tail.
        let fallback = truncate_or_offload("bash", &body, 220);
        assert!(!fallback.contains(reg_secret), "registered secret leaked in fallback: {fallback}");
        assert!(fallback.contains("<redacted>"));

        off.cleanup();
        crate::security::unregister_secret(reg_secret);
    }

    #[test]
    fn concurrent_saves_respect_file_and_byte_quotas_including_cap_notice() {
        use std::sync::Barrier;

        // 1. Concurrent file-count quota enforcement.
        let tmp1 = tempfile::tempdir().unwrap();
        let max_files = 4usize;
        let off1 = Arc::new(
            OutputOffloader::new(tmp1.path().to_path_buf(), "conc-files", true, None)
                .with_limits(max_files, 100_000, 10_000),
        );
        let threads = 20usize;
        let barrier1 = Arc::new(Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|i| {
                let off = Arc::clone(&off1);
                let b = Arc::clone(&barrier1);
                std::thread::spawn(move || {
                    b.wait();
                    off.save("grep", &format!("payload-{i}-{}", "a".repeat(200)))
                })
            })
            .collect();
        let ok_count = handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter(Result::is_ok)
            .count();
        assert_eq!(ok_count, max_files);
        let sess_dir1 = tmp1.path().join(".cricket/scratch/conc-files");
        let actual_files1 = fs::read_dir(&sess_dir1).unwrap().count();
        assert_eq!(actual_files1, max_files);
        off1.cleanup();

        // 2. Concurrent total-byte quota + cap-notice suffix accounting.
        let tmp2 = tempfile::tempdir().unwrap();
        let max_total_bytes = 250u64;
        let max_file_bytes = 100u64;
        let off2 = Arc::new(
            OutputOffloader::new(tmp2.path().to_path_buf(), "conc-bytes", true, None)
                .with_limits(20, max_total_bytes, max_file_bytes),
        );
        let barrier2 = Arc::new(Barrier::new(16));
        let handles2: Vec<_> = (0..16)
            .map(|_| {
                let off = Arc::clone(&off2);
                let b = Arc::clone(&barrier2);
                std::thread::spawn(move || {
                    b.wait();
                    off.save("bash", &"z".repeat(500))
                })
            })
            .collect();
        let results2: Vec<_> = handles2
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter_map(Result::ok)
            .collect();
        assert!(!results2.is_empty());

        let sess_dir2 = tmp2.path().join(".cricket/scratch/conc-bytes");
        let mut disk_files = 0usize;
        let mut disk_bytes = 0u64;
        for entry in fs::read_dir(&sess_dir2).unwrap() {
            let entry = entry.unwrap();
            let bytes = fs::read(entry.path()).unwrap();
            assert!(
                bytes.len() as u64 <= max_file_bytes,
                "single file exceeded max_file_bytes: {} > {}",
                bytes.len(),
                max_file_bytes
            );
            disk_files += 1;
            disk_bytes += bytes.len() as u64;
        }
        assert_eq!(disk_files, results2.len());
        assert!(
            disk_bytes <= max_total_bytes,
            "total spilled bytes exceeded quota: {disk_bytes} > {max_total_bytes}"
        );
        let usage = off2.usage.lock().unwrap();
        assert_eq!(usage.files_written, disk_files);
        assert_eq!(usage.bytes_written, disk_bytes);
        drop(usage);
        off2.cleanup();

        // 3. Failed save rolls back quota reservation.
        #[cfg(unix)]
        {
            let tmp3 = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), tmp3.path().join(".cricket")).unwrap();
            let off3 = OutputOffloader::new(tmp3.path().to_path_buf(), "rollback", true, None)
                .with_limits(1, 500, 500);
            assert!(off3.save("bash", "some data").is_err());
            let usage3 = off3.usage.lock().unwrap();
            assert_eq!(usage3.files_written, 0);
            assert_eq!(usage3.bytes_written, 0);
        }
    }
}
