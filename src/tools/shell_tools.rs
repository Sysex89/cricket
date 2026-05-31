use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tokio::time::timeout;

use serde_json::{json, Value};
use super::Tool;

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

    fn is_destructive(&self) -> bool {
        true
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 30},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": ["command"]
        })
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

/// Execute a shell command with an enforced timeout (in seconds). The command
/// runs on the async runtime; if it does not finish within `timeout_secs` the
/// child process is killed and an error is returned.
pub async fn execute_command(command: &str, timeout_secs: u64, cwd: Option<&str>) -> Result<String> {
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

    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Ensure the process is killed if the future is dropped (e.g. on timeout).
        .kill_on_drop(true);

    let child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn command: {}", command))?;

    let output = match timeout(Duration::from_secs(timeout_secs), child.wait_with_output()).await {
        Ok(result) => result.with_context(|| format!("Failed to run command: {}", command))?,
        Err(_) => {
            // The child is killed when the dropped future releases it.
            return Err(anyhow::anyhow!(
                "Command timed out after {} seconds: {}",
                timeout_secs,
                command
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
    async fn runs_command_and_captures_stdout() {
        let out = execute_command("echo hello", 30, None).await.unwrap();
        assert!(out.contains("hello"));
    }

    #[tokio::test]
    async fn nonzero_exit_is_reported() {
        let out = execute_command("exit 3", 30, None).await.unwrap();
        assert!(out.contains("code 3"));
    }

    #[tokio::test]
    async fn times_out_long_running_command() {
        let start = std::time::Instant::now();
        let result = execute_command("sleep 5", 1, None).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("timed out"));
        // Must return promptly rather than waiting out the full sleep.
        assert!(start.elapsed() < std::time::Duration::from_secs(3));
    }
}
