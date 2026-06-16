use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::io::Read;
use std::process::{Command, Stdio};

use serde_json::{json, Value};
use super::{truncate_output, Tool};

/// Upper bound on characters of shell output returned to the model. Shell
/// commands can emit huge output (test runs, `cat` of a big file); without a
/// cap that output is re-sent on every subsequent tool iteration.
const MAX_SHELL_OUTPUT_CHARS: usize = 12_000;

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

/// Execute a shell command using blocking I/O (simplified approach)
pub async fn execute_command(command: &str, _timeout: u64, cwd: Option<&str>) -> Result<String> {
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

    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Failed to spawn command: {}", command))?;

    let mut stdout_buf = vec![];
    let mut stderr_buf = vec![];

    // Read stdout
    if let Some(stdout) = child.stdout.take() {
        let mut stdout_file = stdout;
        stdout_file
            .read_to_end(&mut stdout_buf)
            .context("Failed to read stdout")?;
    }

    // Read stderr
    if let Some(stderr) = child.stderr.take() {
        let mut stderr_file = stderr;
        stderr_file
            .read_to_end(&mut stderr_buf)
            .context("Failed to read stderr")?;
    }

    let status = child
        .wait()
        .with_context(|| format!("Failed to wait for command: {}", command))?;

    let stdout_str = String::from_utf8_lossy(&stdout_buf).to_string();
    let stderr_str = String::from_utf8_lossy(&stderr_buf).to_string();

    let exit_code = status.code().unwrap_or(-1);

    let mut output = String::new();
    if !stdout_str.is_empty() {
        output.push_str(&stdout_str);
    }
    if !stderr_str.is_empty() {
        if !output.is_empty() {
            output.push_str("\n");
        }
        output.push_str(&stderr_str);
    }

    let output = truncate_output(&output, MAX_SHELL_OUTPUT_CHARS);

    if exit_code != 0 {
        Ok(format!("Command exited with code {}:\n{}", exit_code, output))
    } else {
        Ok(output)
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
}
