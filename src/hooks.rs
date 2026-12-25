//! User-global deterministic lifecycle hooks (`<cricket_home>/hooks.json`).
//!
//! Security invariant: hooks are loaded ONLY from `<cricket_home>/hooks.json`.
//! Repository-local `.cricket/hooks.json` files are never read or executed.

use anyhow::{anyhow, Result};
use log::warn;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

use crate::security::{configure_child, redact};
use crate::tools::shell_tools::kill_process_group;
#[cfg(unix)]
use crate::tools::shell_tools::ProcessGroupGuard;

const DEFAULT_TIMEOUT_SECS: u64 = 10;
const MIN_TIMEOUT_SECS: u64 = 1;
const MAX_TIMEOUT_SECS: u64 = 60;
const MAX_HOOK_OUTPUT_CHARS: usize = 2_000;
const MAX_HOOK_CAPTURE_BYTES: usize = 64 * 1024;
const MAX_HOOKS_CONFIG_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Deserialize, Default)]
struct HookConfig {
    #[serde(default)]
    pre_tool_use: Vec<RawHookEntry>,
    #[serde(default)]
    post_tool_use: Vec<RawHookEntry>,
}

#[derive(Debug, Deserialize)]
struct RawHookEntry {
    matcher: String,
    command: String,
    #[serde(default = "default_timeout_secs")]
    timeout: u64,
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

#[derive(Debug, Clone)]
struct Matcher {
    segments: Vec<String>,
}

impl Matcher {
    fn parse(raw: &str) -> Self {
        let segments = raw
            .split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        Self { segments }
    }

    fn matches(&self, tool_name: &str) -> bool {
        self.segments.iter().any(|seg| seg == "*" || seg == tool_name)
    }
}

#[derive(Debug, Clone)]
struct HookEntry {
    matcher: Matcher,
    command: String,
    timeout: u64,
}

/// Runs user-global `pre_tool_use` and `post_tool_use` hooks configured in `<cricket_home>/hooks.json`.
#[derive(Debug, Clone, Default)]
pub struct HookRunner {
    pre_tool_use: Vec<HookEntry>,
    post_tool_use: Vec<HookEntry>,
}

impl HookRunner {
    /// Load hooks exclusively from `<cricket_home>/hooks.json`.
    ///
    /// Missing files degrade silently to an empty runner; symlinks, non-regular
    /// files, oversized files, and invalid JSON log a warning and degrade safely.
    pub fn load(cricket_home: &Path) -> Self {
        let path = cricket_home.join("hooks.json");
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => return Self::default(),
            Err(err) => {
                warn!("Could not stat hooks file {}: {}", path.display(), err);
                return Self::default();
            }
        };

        if meta.file_type().is_symlink() || !meta.is_file() {
            warn!(
                "Ignoring hooks file {}: must be a regular non-symlink file",
                path.display()
            );
            return Self::default();
        }
        if meta.len() > MAX_HOOKS_CONFIG_BYTES {
            warn!(
                "Ignoring hooks file {}: exceeds {} bytes",
                path.display(),
                MAX_HOOKS_CONFIG_BYTES
            );
            return Self::default();
        }

        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) => {
                warn!("Could not read hooks file {}: {}", path.display(), err);
                return Self::default();
            }
        };

        let config: HookConfig = match serde_json::from_str(&text) {
            Ok(config) => config,
            Err(err) => {
                warn!("Ignoring invalid JSON in hooks file {}: {}", path.display(), err);
                return Self::default();
            }
        };

        Self {
            pre_tool_use: compile_entries(config.pre_tool_use, &path, "pre_tool_use"),
            post_tool_use: compile_entries(config.post_tool_use, &path, "post_tool_use"),
        }
    }

    /// Whether any `pre_tool_use` or `post_tool_use` hook matches `tool_name`.
    pub fn has_hooks_for(&self, tool_name: &str) -> bool {
        self.pre_tool_use
            .iter()
            .chain(self.post_tool_use.iter())
            .any(|hook| hook.matcher.matches(tool_name))
    }

    /// Run matching `pre_tool_use` hooks in order.
    ///
    /// Exit `0` allows execution; exit `2` blocks with `Blocked by pre_tool_use hook: ...`;
    /// any other non-zero exit, spawn error, or timeout fails closed.
    pub async fn run_pre_tool_use(
        &self,
        tool: &str,
        args: &HashMap<String, Value>,
        cwd: &Path,
        api_key: Option<&str>,
    ) -> Result<()> {
        let matching: Vec<&HookEntry> = self
            .pre_tool_use
            .iter()
            .filter(|h| h.matcher.matches(tool))
            .collect();
        if matching.is_empty() {
            return Ok(());
        }

        let payload = build_pre_payload(tool, args, cwd, api_key);
        for hook in matching {
            match run_single_hook(hook, &payload, cwd).await {
                HookOutcome::Completed {
                    status,
                    stdout,
                    stderr,
                } => {
                    let combined = format_output(&stdout, &stderr, api_key);
                    match status.code() {
                        Some(0) => continue,
                        Some(2) => {
                            let detail = if combined.is_empty() {
                                "exit code 2".to_string()
                            } else {
                                combined
                            };
                            return Err(anyhow!("Blocked by pre_tool_use hook: {}", detail));
                        }
                        Some(code) => {
                            return Err(anyhow!(
                                "pre_tool_use hook failed (exit code {}): {}",
                                code,
                                if combined.is_empty() {
                                    "no output".to_string()
                                } else {
                                    combined
                                }
                            ));
                        }
                        None => {
                            return Err(anyhow!(
                                "pre_tool_use hook failed (terminated by signal): {}",
                                if combined.is_empty() {
                                    "no output".to_string()
                                } else {
                                    combined
                                }
                            ));
                        }
                    }
                }
                HookOutcome::Timeout => {
                    return Err(anyhow!(
                        "pre_tool_use hook failed (timed out after {}s): {}",
                        hook.timeout,
                        redact(&hook.command, api_key)
                    ));
                }
                HookOutcome::SpawnError(err) => {
                    return Err(anyhow!(
                        "pre_tool_use hook failed (spawn error): {}",
                        redact(&err, api_key)
                    ));
                }
                HookOutcome::IoError(err) => {
                    return Err(anyhow!(
                        "pre_tool_use hook failed (io error): {}",
                        redact(&err, api_key)
                    ));
                }
            }
        }

        Ok(())
    }

    /// Run matching `post_tool_use` hooks in order.
    ///
    /// Failures log a warning and do not fail the turn. Non-empty output from
    /// successful hooks is redacted, capped at 2,000 chars, and returned as
    /// `\n\n[post_tool_use hook]\n<note>`.
    pub async fn run_post_tool_use(
        &self,
        tool: &str,
        args: &HashMap<String, Value>,
        cwd: &Path,
        success: bool,
        output_preview: &str,
        api_key: Option<&str>,
    ) -> Option<String> {
        let matching: Vec<&HookEntry> = self
            .post_tool_use
            .iter()
            .filter(|h| h.matcher.matches(tool))
            .collect();
        if matching.is_empty() {
            return None;
        }

        let payload = build_post_payload(tool, args, cwd, success, output_preview, api_key);
        let mut notes = Vec::new();

        for hook in matching {
            match run_single_hook(hook, &payload, cwd).await {
                HookOutcome::Completed {
                    status,
                    stdout,
                    stderr,
                } => {
                    let combined = format_output(&stdout, &stderr, api_key);
                    if status.success() {
                        if !combined.is_empty() {
                            notes.push(combined);
                        }
                    } else {
                        let code_desc = status
                            .code()
                            .map(|c| format!("exit code {}", c))
                            .unwrap_or_else(|| "terminated by signal".to_string());
                        warn!(
                            "post_tool_use hook `{}` failed ({}): {}",
                            redact(&hook.command, api_key),
                            code_desc,
                            combined
                        );
                    }
                }
                HookOutcome::Timeout => {
                    warn!(
                        "post_tool_use hook `{}` timed out after {}s",
                        redact(&hook.command, api_key),
                        hook.timeout
                    );
                }
                HookOutcome::SpawnError(err) => {
                    warn!(
                        "post_tool_use hook `{}` failed to spawn: {}",
                        redact(&hook.command, api_key),
                        redact(&err, api_key)
                    );
                }
                HookOutcome::IoError(err) => {
                    warn!(
                        "post_tool_use hook `{}` encountered IO error: {}",
                        redact(&hook.command, api_key),
                        redact(&err, api_key)
                    );
                }
            }
        }

        if notes.is_empty() {
            return None;
        }
        let joined = truncate_chars(&notes.join("\n"), MAX_HOOK_OUTPUT_CHARS);
        Some(format!("\n\n[post_tool_use hook]\n{}", joined))
    }
}

fn compile_entries(raw: Vec<RawHookEntry>, path: &Path, event: &str) -> Vec<HookEntry> {
    raw.into_iter()
        .filter_map(|entry| {
            let command = entry.command.trim().to_string();
            if command.is_empty() {
                warn!("Ignoring empty {} hook command in {}", event, path.display());
                return None;
            }
            let matcher = Matcher::parse(&entry.matcher);
            if matcher.segments.is_empty() {
                warn!(
                    "Ignoring {} hook with empty matcher in {}",
                    event,
                    path.display()
                );
                return None;
            }
            Some(HookEntry {
                matcher,
                command,
                timeout: entry.timeout.clamp(MIN_TIMEOUT_SECS, MAX_TIMEOUT_SECS),
            })
        })
        .collect()
}

fn build_pre_payload(
    tool: &str,
    args: &HashMap<String, Value>,
    cwd: &Path,
    api_key: Option<&str>,
) -> String {
    let payload = json!({
        "event": "pre_tool_use",
        "tool": tool,
        "args": redacted_args_value(args, api_key),
        "cwd": redact(&cwd.to_string_lossy(), api_key),
    });
    serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
}

fn build_post_payload(
    tool: &str,
    args: &HashMap<String, Value>,
    cwd: &Path,
    success: bool,
    output_preview: &str,
    api_key: Option<&str>,
) -> String {
    let preview = truncate_chars(&redact(output_preview, api_key), MAX_HOOK_OUTPUT_CHARS);
    let payload = json!({
        "event": "post_tool_use",
        "tool": tool,
        "args": redacted_args_value(args, api_key),
        "cwd": redact(&cwd.to_string_lossy(), api_key),
        "success": success,
        "output_preview": preview,
    });
    serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
}

fn redacted_args_value(args: &HashMap<String, Value>, api_key: Option<&str>) -> Value {
    let mut map = serde_json::Map::with_capacity(args.len());
    for (k, v) in args {
        map.insert(redact(k, api_key), redact_json_value(v, api_key));
    }
    Value::Object(map)
}

fn redact_json_value(value: &Value, api_key: Option<&str>) -> Value {
    match value {
        Value::String(s) => Value::String(redact(s, api_key)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|v| redact_json_value(v, api_key)).collect())
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (redact(k, api_key), redact_json_value(v, api_key)))
                .collect(),
        ),
        other => other.clone(),
    }
}

enum HookOutcome {
    Completed {
        status: ExitStatus,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    Timeout,
    SpawnError(String),
    IoError(String),
}

async fn run_single_hook(hook: &HookEntry, payload: &str, cwd: &Path) -> HookOutcome {
    let mut cmd = if cfg!(windows) {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(&hook.command);
        cmd
    } else {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(&hook.command);
        cmd
    };

    cmd.current_dir(cwd);
    configure_child(&mut cmd);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = match cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => child,
        Err(err) => return HookOutcome::SpawnError(err.to_string()),
    };

    let pgid = child.id();
    let mut stdin = child.stdin.take();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    #[cfg(unix)]
    let mut pg_guard = ProcessGroupGuard::new(pgid);
    #[cfg(not(unix))]
    let _ = pgid;

    let payload_bytes = payload.as_bytes().to_vec();
    let wait_result = tokio::time::timeout(Duration::from_secs(hook.timeout), async {
        let stdin_fut = async {
            if let Some(mut child_in) = stdin.take() {
                // Ignore write errors (e.g. BrokenPipe if the hook exits early without reading stdin).
                let _ = child_in.write_all(&payload_bytes).await;
                let _ = child_in.flush().await;
                drop(child_in);
            }
        };
        let stdout_fut = async {
            match stdout.as_mut() {
                Some(out) => read_capped(out, MAX_HOOK_CAPTURE_BYTES).await,
                None => Ok(Vec::new()),
            }
        };
        let stderr_fut = async {
            match stderr.as_mut() {
                Some(err) => read_capped(err, MAX_HOOK_CAPTURE_BYTES).await,
                None => Ok(Vec::new()),
            }
        };

        let (_, stdout_res, stderr_res) = tokio::join!(stdin_fut, stdout_fut, stderr_fut);
        let stdout_bytes = stdout_res?;
        let stderr_bytes = stderr_res?;
        let status = child.wait().await?;
        Ok::<_, std::io::Error>((status, stdout_bytes, stderr_bytes))
    })
    .await;

    match wait_result {
        Ok(Ok((status, stdout, stderr))) => {
            #[cfg(unix)]
            pg_guard.disarm();
            HookOutcome::Completed {
                status,
                stdout,
                stderr,
            }
        }
        Ok(Err(err)) => {
            #[cfg(unix)]
            kill_process_group(&mut child, &mut pg_guard).await;
            #[cfg(not(unix))]
            kill_process_group(&mut child).await;
            HookOutcome::IoError(err.to_string())
        }
        Err(_elapsed) => {
            #[cfg(unix)]
            kill_process_group(&mut child, &mut pg_guard).await;
            #[cfg(not(unix))]
            kill_process_group(&mut child).await;
            HookOutcome::Timeout
        }
    }
}

async fn read_capped<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    limit: usize,
) -> std::io::Result<Vec<u8>> {
    let mut kept = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        if kept.len() < limit {
            let take = n.min(limit - kept.len());
            kept.extend_from_slice(&buf[..take]);
        }
    }
    Ok(kept)
}

fn format_output(stdout: &[u8], stderr: &[u8], api_key: Option<&str>) -> String {
    let stdout_str = String::from_utf8_lossy(stdout);
    let stderr_str = String::from_utf8_lossy(stderr);
    let mut combined = String::new();
    if !stdout_str.is_empty() {
        combined.push_str(&stdout_str);
    }
    if !stderr_str.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&stderr_str);
    }
    let trimmed = combined.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    truncate_chars(&redact(trimmed, api_key), MAX_HOOK_OUTPUT_CHARS)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let Some((cut_byte, _)) = text.char_indices().nth(max_chars) else {
        return text.to_string();
    };
    const MARKER: &str = "...[truncated]";
    let marker_len = MARKER.chars().count();
    if max_chars <= marker_len {
        return text[..cut_byte].to_string();
    }
    let keep_chars = max_chars - marker_len;
    let keep_byte = text
        .char_indices()
        .nth(keep_chars)
        .map(|(i, _)| i)
        .unwrap_or(cut_byte);
    format!("{}{}", &text[..keep_byte], MARKER)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    fn load_from_json(json_text: &str) -> (tempfile::TempDir, HookRunner) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("hooks.json"), json_text).unwrap();
        let runner = HookRunner::load(dir.path());
        (dir, runner)
    }

    #[test]
    fn matcher_handles_wildcard_exact_and_pipe_with_whitespace() {
        let star = Matcher::parse("*");
        assert!(star.matches("bash"));
        assert!(star.matches("read_file"));

        let exact = Matcher::parse("  bash  ");
        assert!(exact.matches("bash"));
        assert!(!exact.matches("edit_file"));

        let multi = Matcher::parse(" edit_file | write_file | ");
        assert!(multi.matches("edit_file"));
        assert!(multi.matches("write_file"));
        assert!(!multi.matches("read_file"));

        let empty = Matcher::parse(" |  | ");
        assert!(!empty.matches("bash"));
    }

    #[test]
    fn missing_invalid_and_symlink_hooks_degrade_safely() {
        let empty_dir = tempfile::tempdir().unwrap();
        assert!(!HookRunner::load(empty_dir.path()).has_hooks_for("bash"));

        let (_bad_dir, bad_runner) = load_from_json("{ not valid json");
        assert!(!bad_runner.has_hooks_for("bash"));

        let dir_entry = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir_entry.path().join("hooks.json")).unwrap();
        assert!(!HookRunner::load(dir_entry.path()).has_hooks_for("bash"));

        #[cfg(unix)]
        {
            let target_dir = tempfile::tempdir().unwrap();
            let target = target_dir.path().join("real-hooks.json");
            std::fs::write(
                &target,
                r#"{"pre_tool_use":[{"matcher":"*","command":"exit 2"}]}"#,
            )
            .unwrap();
            let link_dir = tempfile::tempdir().unwrap();
            symlink(&target, link_dir.path().join("hooks.json")).unwrap();
            assert!(!HookRunner::load(link_dir.path()).has_hooks_for("bash"));
        }
    }

    #[tokio::test]
    async fn pre_tool_use_allows_exit_0_blocks_exit_2_and_fails_closed() {
        let cwd = tempfile::tempdir().unwrap();
        let args = HashMap::from([("path".to_string(), Value::String("src/main.rs".into()))]);

        let (_d, allow) = load_from_json(
            r#"{"pre_tool_use":[{"matcher":"edit_file | write_file","command":"exit 0","timeout":5}]}"#,
        );
        assert!(allow.has_hooks_for("edit_file"));
        assert!(!allow.has_hooks_for("read_file"));
        allow
            .run_pre_tool_use("edit_file", &args, cwd.path(), None)
            .await
            .unwrap();

        let (_d, block) = load_from_json(
            r#"{"pre_tool_use":[{"matcher":"edit_file","command":"echo 'secret=tok123 forbidden' >&2; exit 2","timeout":5}]}"#,
        );
        let err = block
            .run_pre_tool_use("edit_file", &args, cwd.path(), Some("tok123"))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("Blocked by pre_tool_use hook:"), "got: {err}");
        assert!(err.contains("forbidden"), "got: {err}");
        assert!(!err.contains("tok123"), "secret leaked: {err}");
        assert!(err.contains("<redacted>"), "got: {err}");

        let (_d, fail_closed) = load_from_json(
            r#"{"pre_tool_use":[{"matcher":"*","command":"echo boom; exit 1","timeout":5}]}"#,
        );
        let err = fail_closed
            .run_pre_tool_use("read_file", &args, cwd.path(), None)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("pre_tool_use hook failed"), "got: {err}");
        assert!(err.contains("exit code 1"), "got: {err}");
        assert!(err.contains("boom"), "got: {err}");

        let (_d, timeout) = load_from_json(
            r#"{"pre_tool_use":[{"matcher":"*","command":"sleep 5","timeout":1}]}"#,
        );
        let start = std::time::Instant::now();
        let err = timeout
            .run_pre_tool_use("read_file", &args, cwd.path(), None)
            .await
            .unwrap_err()
            .to_string();
        assert!(start.elapsed().as_secs() < 4, "hook timeout did not fire promptly");
        assert!(err.contains("timed out after 1s"), "got: {err}");
    }

    #[tokio::test]
    async fn post_tool_use_receives_redacted_json_on_stdin_and_handles_nonzero_exit() {
        let cwd = tempfile::tempdir().unwrap();
        let captured_path = cwd.path().join("payload.json");
        let args = HashMap::from([(
            "command".to_string(),
            Value::String("echo \"my-secret-val\"".to_string()),
        )]);
        let long_preview = format!("prefix-my-secret-val-{}", "a".repeat(2500));

        let cmd = format!("cat > '{}' && echo 'hook ok my-secret-val'", captured_path.display());
        let json = serde_json::json!({
            "post_tool_use": [
                { "matcher": "bash", "command": cmd, "timeout": 5 }
            ]
        });
        let (_d, runner) = load_from_json(&json.to_string());

        let note = runner
            .run_post_tool_use(
                "bash",
                &args,
                cwd.path(),
                true,
                &long_preview,
                Some("my-secret-val"),
            )
            .await
            .expect("expected post_tool_use note");
        assert!(note.starts_with("\n\n[post_tool_use hook]\n"), "got: {note}");
        assert!(note.contains("hook ok <redacted>"), "got: {note}");
        assert!(!note.contains("my-secret-val"), "secret leaked: {note}");

        let payload_text = std::fs::read_to_string(&captured_path).unwrap();
        assert!(!payload_text.contains("my-secret-val"), "secret leaked in stdin: {payload_text}");
        let payload: Value = serde_json::from_str(&payload_text).unwrap();
        assert_eq!(payload["event"], "post_tool_use");
        assert_eq!(payload["tool"], "bash");
        assert_eq!(payload["success"], true);
        assert_eq!(payload["cwd"], cwd.path().to_string_lossy().as_ref());
        assert_eq!(payload["args"]["command"], "echo \"<redacted>\"");
        let preview = payload["output_preview"].as_str().unwrap();
        assert!(preview.starts_with("prefix-<redacted>-"));
        assert!(preview.chars().count() <= MAX_HOOK_OUTPUT_CHARS);

        // Non-zero post_tool_use hook warns and does not fail or append note.
        let (_d, failing) = load_from_json(
            r#"{"post_tool_use":[{"matcher":"*","command":"echo ignored; exit 3","timeout":5}]}"#,
        );
        let note = failing
            .run_post_tool_use("bash", &args, cwd.path(), true, "ok", None)
            .await;
        assert_eq!(note, None);
    }

    #[tokio::test]
    async fn pre_tool_use_receives_redacted_json_on_stdin() {
        let cwd = tempfile::tempdir().unwrap();
        let captured_path = cwd.path().join("pre.json");
        let args = HashMap::from([("note".to_string(), Value::String("key=abc-secret".into()))]);
        let json = serde_json::json!({
            "pre_tool_use": [
                { "matcher": "read_file", "command": format!("cat > '{}'", captured_path.display()), "timeout": 5 }
            ]
        });
        let (_d, runner) = load_from_json(&json.to_string());
        runner
            .run_pre_tool_use("read_file", &args, cwd.path(), Some("abc-secret"))
            .await
            .unwrap();

        let payload_text = std::fs::read_to_string(&captured_path).unwrap();
        assert!(!payload_text.contains("abc-secret"), "secret leaked: {payload_text}");
        let payload: Value = serde_json::from_str(&payload_text).unwrap();
        assert_eq!(payload["event"], "pre_tool_use");
        assert_eq!(payload["tool"], "read_file");
        assert_eq!(payload["args"]["note"], "key=<redacted>");
    }

    #[tokio::test]
    async fn post_tool_use_caps_note_at_2000_chars() {
        let cwd = tempfile::tempdir().unwrap();
        let args = HashMap::new();
        let (_d, runner) = load_from_json(
            r#"{"post_tool_use":[{"matcher":"*","command":"yes a | head -n 3000 | tr -d '\\n'","timeout":5}]}"#,
        );
        let note = runner
            .run_post_tool_use("read_file", &args, cwd.path(), true, "ok", None)
            .await
            .unwrap();
        let body = note.strip_prefix("\n\n[post_tool_use hook]\n").unwrap();
        assert_eq!(body.chars().count(), MAX_HOOK_OUTPUT_CHARS);
        assert!(body.ends_with("...[truncated]"));
    }
}
