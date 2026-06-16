use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

use serde_json::{json, Value};
use super::{truncate_output, Tool};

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

    let combined = truncate_output(&combined, MAX_SHELL_OUTPUT_CHARS);

    if exit_code != 0 {
        Ok(format!("Command exited with code {}:\n{}", exit_code, combined))
    } else {
        Ok(combined)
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
}
