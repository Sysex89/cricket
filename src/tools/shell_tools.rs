use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

use serde_json::{json, Value};
use super::{truncate_output, Tool};

fn redact_secrets(s: &str) -> String {
    let mut out = s.to_string();
    if out.contains("key.mistral") || out.contains("key.openrouter") || out.contains("cat key") || out.contains("echo") && (out.contains("key")) {
        if let Ok(re) = regex::Regex::new(r"[A-Za-z0-9_\-]{20,}") {
            out = re.replace_all(&out, "<redacted>").to_string();
        }
    }
    out
}

/// Upper bound on characters of shell output returned to the model. Shell
/// commands can emit huge output (test runs, `cat` of a big file); without a
/// cap that output is re-sent on every subsequent tool iteration.
const MAX_SHELL_OUTPUT_CHARS: usize = 12_000;

/// Hard ceiling on a command's timeout in seconds, so a runaway value the model
/// supplies still can't hang the agent indefinitely.
const MAX_TIMEOUT_SECS: u64 = 600;

/// Tool for executing shell commands
#[derive(Debug, Clone)]
pub struct ShellTool;

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn description(&self) -> &str {
        "Execute a shell command"
    }

    fn parameters(&self) -> &str {
        r#"{"command": "string (required) - Shell command to execute", "timeout": "number (optional, default: 30) - Timeout in seconds", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "timeout": {"type": "integer", "description": "Timeout in seconds"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": ["command"]
        })
    }

    fn is_destructive(&self) -> bool {
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let command = args
            .get("command")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: command"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'command' must be a string"))?;

        let timeout = args
            .get("timeout")
            .and_then(|v| v.as_u64())
            .unwrap_or(30);

        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        execute_command(command, timeout, cwd.as_deref()).await
    }
}

/// Execute a shell command, enforcing a wall-clock timeout.
///
/// The child is spawned with `kill_on_drop`, so if the timeout elapses the
/// future is dropped and the process (and its `sh -c` subtree) is killed rather
/// than left to hang the agent forever.
pub async fn execute_command(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);

    let mut cmd = if cfg!(windows) {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    } else {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    };

    // Set working directory if provided
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }

    // Minimize environment exposure
    cmd.env_clear();
    if let Ok(path) = std::env::var("PATH") {
        cmd.env("PATH", path);
    }
    if let Ok(term) = std::env::var("TERM") {
        cmd.env("TERM", term);
    }
    if let Ok(lang) = std::env::var("LANG") {
        cmd.env("LANG", lang);
    }
    if let Ok(lc_all) = std::env::var("LC_ALL") {
        cmd.env("LC_ALL", lc_all);
    }
    if let Ok(home) = std::env::var("HOME") {
        // Only minimal HOME if absolutely necessary; avoid leaking full env
        // Keep HOME minimal - some tools need it but avoid passing API keys
    }

    let child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to spawn command: {}", command))?;

    let output = match tokio::time::timeout(
        Duration::from_secs(timeout),
        child.wait_with_output(),
    )
    .await
    {
        // Completed within the timeout.
        Ok(result) => result.with_context(|| format!("Failed to run command: {}", command))?,
        // Timed out: the dropped future kills the child via kill_on_drop.
        Err(_elapsed) => {
            return Ok(format!(
                "Command timed out after {}s and was killed: {}\n\
                 (Increase the timeout, or run long-lived processes in the background.)",
                timeout, command
            ));
        }
    };

    let stdout_str = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr_str = String::from_utf8_lossy(&output.stderr).to_string();
    let exit_code = output.status.code().unwrap_or(-1);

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

    let combined = redact_secrets(&combined);
    let combined = truncate_output(&combined, MAX_SHELL_OUTPUT_CHARS);

    if exit_code != 0 {
        Ok(format!("Command exited with code {}:\n{}", exit_code, combined))
    } else {
        Ok(combined)
    }
}

/// Default grace period for a smoke run: long enough for a GUI/server to finish
/// starting up, short enough not to stall the agent.
const SMOKE_DEFAULT_TIMEOUT_SECS: u64 = 5;

/// Tool for smoke-running a program to catch runtime/startup errors that
/// compiling or importing can't (e.g. a GUI that crashes the moment it builds
/// its widgets, a server that dies on a bad config).
#[derive(Debug, Clone)]
pub struct SmokeRunTool;

#[async_trait]
impl Tool for SmokeRunTool {
    fn name(&self) -> &str {
        "smoke_run"
    }

    fn description(&self) -> &str {
        "Smoke-run a program to catch runtime errors that compiling misses. Runs \
         the command briefly: a non-zero exit is a FAILURE (the crash output is \
         returned); exiting 0, or still running after the timeout (a GUI or server \
         that started without crashing), is a PASS. Use after writing or editing \
         runnable code."
    }

    fn parameters(&self) -> &str {
        r#"{"command": "string (required) - Command that launches the program", "timeout": "number (optional, default: 5) - Seconds to wait before treating a still-running process as a clean start", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command that launches the program"},
                "timeout": {"type": "integer", "description": "Seconds before a still-running process counts as a clean start"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": ["command"]
        })
    }

    fn is_destructive(&self) -> bool {
        // Runs arbitrary code, same risk surface as `bash`.
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let command = args
            .get("command")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: command"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'command' must be a string"))?;

        let timeout = args
            .get("timeout")
            .and_then(|v| v.as_u64())
            .unwrap_or(SMOKE_DEFAULT_TIMEOUT_SECS);

        let cwd = args.get("cwd").and_then(|v| v.as_str()).map(|s| s.to_string());

        smoke_run(command, timeout, cwd.as_deref()).await
    }
}

/// Launch `command` and judge whether it *starts cleanly*.
///
/// Unlike [`execute_command`], a process that is still alive when the timeout
/// elapses is treated as success (it launched without an early crash — the
/// normal case for a GUI mainloop or a long-lived server), not as a timeout
/// failure. A non-zero exit is the failure case, and its output (e.g. a Python
/// traceback) is returned so the model can fix it.
pub async fn smoke_run(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);

    let mut cmd = if cfg!(windows) {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    } else {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    };
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }

    let child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to spawn command: {}", command))?;

    match tokio::time::timeout(Duration::from_secs(timeout), child.wait_with_output()).await {
        Ok(result) => {
            let output = result.with_context(|| format!("Failed to run command: {}", command))?;
            let stdout_str = String::from_utf8_lossy(&output.stdout);
            let stderr_str = String::from_utf8_lossy(&output.stderr);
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
            let combined = truncate_output(&combined, MAX_SHELL_OUTPUT_CHARS);
            let exit_code = output.status.code().unwrap_or(-1);

            if exit_code == 0 {
                Ok(format!("SMOKE OK: `{}` exited 0.\n{}", command, combined))
            } else {
                Ok(format!(
                    "SMOKE FAILED: `{}` crashed at runtime with exit code {} \
                     (it may still compile). Output:\n{}",
                    command, exit_code, combined
                ))
            }
        }
        // Still running when the grace period elapsed: it started without
        // crashing. kill_on_drop reaps it as the child handle is dropped.
        Err(_elapsed) => Ok(format!(
            "SMOKE OK: `{}` was still running after {}s with no early crash, \
             and was then stopped.",
            command, timeout
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn shell_output_is_capped() {
        // Emit far more than the cap; the result must be bounded and marked.
        let result = execute_command("for i in $(seq 1 20000); do echo line$i; done", 30, None)
            .await
            .unwrap();
        assert!(result.chars().count() <= MAX_SHELL_OUTPUT_CHARS + 200);
        assert!(result.contains("characters truncated"));
    }

    #[tokio::test]
    async fn slow_command_is_killed_at_timeout() {
        let start = std::time::Instant::now();
        let result = execute_command("sleep 30", 1, None).await.unwrap();
        // Must return promptly (well before the 30s sleep) and report the timeout.
        assert!(start.elapsed().as_secs() < 10, "command was not interrupted");
        assert!(result.contains("timed out"));
    }

    #[tokio::test]
    async fn fast_command_returns_output() {
        let result = execute_command("echo hello", 5, None).await.unwrap();
        assert!(result.contains("hello"));
    }

    #[tokio::test]
    async fn smoke_run_passes_on_clean_exit() {
        let result = smoke_run("echo started; exit 0", 5, None).await.unwrap();
        assert!(result.contains("SMOKE OK"), "got: {result}");
        assert!(result.contains("started"));
    }

    #[tokio::test]
    async fn smoke_run_fails_on_crash_and_surfaces_output() {
        // Mimics a program that compiles but blows up at runtime.
        let result = smoke_run("echo 'Traceback: boom' >&2; exit 1", 5, None)
            .await
            .unwrap();
        assert!(result.contains("SMOKE FAILED"), "got: {result}");
        assert!(result.contains("exit code 1"));
        assert!(result.contains("Traceback: boom"));
    }

    #[tokio::test]
    async fn smoke_run_passes_when_process_keeps_running() {
        // A long-lived process (think GUI mainloop / server) that doesn't crash
        // on startup is a pass, not a timeout failure.
        let start = std::time::Instant::now();
        let result = smoke_run("sleep 30", 1, None).await.unwrap();
        assert!(start.elapsed().as_secs() < 10, "smoke run was not stopped promptly");
        assert!(result.contains("SMOKE OK"), "got: {result}");
        assert!(result.contains("still running"));
    }
}
