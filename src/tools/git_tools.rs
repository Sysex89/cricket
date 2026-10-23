use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

use super::truncate_output;
use super::Tool;

/// Upper bound on characters of git output returned to the model.
const MAX_GIT_OUTPUT_CHARS: usize = 12_000;

/// Hard ceiling on a command's timeout in seconds.
const MAX_TIMEOUT_SECS: u64 = 600;

/// Allowlist of git subcommands that are permitted.
const ALLOWED_GIT_SUBCOMMANDS: &[&str] = &[
    "add",
    "am",
    "bisect",
    "branch",
    "checkout",
    "cherry-pick",
    "clean",
    "clone",
    "commit",
    "diff",
    "fetch",
    "grep",
    "log",
    "ls-files",
    "merge",
    "mv",
    "pull",
    "push",
    "rebase",
    "reset",
    "restore",
    "rev-parse",
    "rm",
    "show",
    "stash",
    "status",
    "switch",
    "tag",
    "worktree",
];

/// Tool for executing git commands
#[derive(Debug, Clone)]
pub struct GitTool;

#[async_trait]
impl Tool for GitTool {
    fn name(&self) -> &str {
        "git"
    }

    fn description(&self) -> &str {
        "Execute git commands (allowlisted, destructive operations require approval)"
    }

    fn is_destructive(&self) -> bool {
        true
    }

    fn parameters(&self) -> &str {
        r#"{"command": "string (required) - Git args without the leading 'git', e.g. 'status', 'diff', 'log --oneline -10'", "timeout": "number (optional, default: 30) - Timeout in seconds", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Git args without the leading 'git', e.g. 'status', 'diff', 'log --oneline -10'"},
                "timeout": {"type": "integer", "description": "Timeout in seconds"},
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

        execute_git_command(command, timeout, cwd.as_deref()).await
    }
}

fn is_git_subcommand_allowed(cmd: &str) -> bool {
    // cmd is the args after git, possibly with flags; first token is subcommand
    let mut parts = cmd.split_whitespace();
    let sub = match parts.next() {
        Some(s) => s,
        None => return false,
    };
    ALLOWED_GIT_SUBCOMMANDS.contains(&sub)
}

/// Execute a git command safely using Command::new without shell
pub async fn execute_git_command(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    if !is_git_subcommand_allowed(command) {
        anyhow::bail!(
            "Git subcommand not allowed by allowlist: {}",
            command.split_whitespace().next().unwrap_or(command)
        );
    }

    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);

    let mut cmd_args: Vec<String> = command
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();

    let mut cmd = Command::new("git");
    cmd.args(&cmd_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }

    let child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn git {}", command))?;

    let output = match tokio::time::timeout(Duration::from_secs(timeout), child.wait_with_output()).await {
        Ok(result) => result.with_context(|| format!("Failed to run git {}", command))?,
        Err(_elapsed) => {
            return Ok(format!(
                "Command timed out after {}s and was killed: git {}\n\
                 (Increase the timeout.)",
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

    let combined = truncate_output(&combined, MAX_GIT_OUTPUT_CHARS);

    if exit_code != 0 {
        Ok(format!("Command exited with code {}:\n{}", exit_code, combined))
    } else {
        Ok(combined)
    }
}

/// Specialized git commands as separate tools for easier usage

/// Tool for git status
#[derive(Debug, Clone)]
pub struct GitStatusTool;

#[async_trait]
impl Tool for GitStatusTool {
    fn name(&self) -> &str {
        "git_status"
    }

    fn description(&self) -> &str {
        "Show git status"
    }

    fn parameters(&self) -> &str {
        r#"{"cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": []
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        execute_git_command("status", 30, cwd.as_deref()).await
    }
}

/// Tool for git diff
#[derive(Debug, Clone)]
pub struct GitDiffTool;

#[async_trait]
impl Tool for GitDiffTool {
    fn name(&self) -> &str {
        "git_diff"
    }

    fn description(&self) -> &str {
        "Show git diff"
    }

    fn parameters(&self) -> &str {
        r#"{"range": "string (optional) - Commit range (e.g., 'HEAD~1'); defaults to unstaged changes", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "range": {"type": "string", "description": "Commit range (e.g., 'HEAD~1'); defaults to unstaged changes"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": []
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let range = args
            .get("range")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_default();

        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let command = if range.is_empty() {
            "diff".to_string()
        } else {
            format!("diff {}", range)
        };

        execute_git_command(&command, 30, cwd.as_deref()).await
    }
}

/// Tool for git log
#[derive(Debug, Clone)]
pub struct GitLogTool;

#[async_trait]
impl Tool for GitLogTool {
    fn name(&self) -> &str {
        "git_log"
    }

    fn description(&self) -> &str {
        "Show git log"
    }

    fn parameters(&self) -> &str {
        r#"{"max_count": "number (optional, default: 10) - Maximum number of commits to show", "oneline": "boolean (optional, default: true) - Use oneline format", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "max_count": {"type": "integer", "description": "Maximum number of commits to show"},
                "oneline": {"type": "boolean", "description": "Use oneline format"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": []
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let max_count = args
            .get("max_count")
            .and_then(|v| v.as_u64())
            .map(|v| v.to_string())
            .unwrap_or_else(|| "10".to_string());

        let oneline = args
            .get("oneline")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let format = if oneline {
            "--oneline".to_string()
        } else {
            String::new()
        };

        let command = format!("log -n {} {}", max_count, format);
        execute_git_command(&command, 30, cwd.as_deref()).await
    }
}

/// Tool for git commit
#[derive(Debug, Clone)]
pub struct GitCommitTool;

#[async_trait]
impl Tool for GitCommitTool {
    fn name(&self) -> &str {
        "git_commit"
    }

    fn description(&self) -> &str {
        "Create a git commit"
    }

    fn is_destructive(&self) -> bool {
        true
    }

    fn parameters(&self) -> &str {
        r#"{"message": "string (required) - Commit message", "all": "boolean (optional, default: false) - Commit all changes", "amend": "boolean (optional, default: false) - Amend previous commit", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Commit message"},
                "all": {"type": "boolean", "description": "Commit all changes"},
                "amend": {"type": "boolean", "description": "Amend previous commit"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": ["message"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let message = args
            .get("message")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: message"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'message' must be a string"))?;

        let all = args
            .get("all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let amend = args
            .get("amend")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let mut command = if amend {
            "commit --amend".to_string()
        } else {
            "commit".to_string()
        };

        if all {
            command.push_str(" -a");
        }

        // Escape message for shell
        // Note: This is a simple escape, in production use proper shell escaping
        let escaped_message = message.replace('"', "\\\"").replace('$', "\\$");
        command.push_str(&format!(" -m \"{}\"", escaped_message));

        execute_git_command(&command, 30, cwd.as_deref()).await
    }
}

/// Tool for git add
#[derive(Debug, Clone)]
pub struct GitAddTool;

#[async_trait]
impl Tool for GitAddTool {
    fn name(&self) -> &str {
        "git_add"
    }

    fn description(&self) -> &str {
        "Stage files for commit"
    }

    fn is_destructive(&self) -> bool {
        true
    }

    fn parameters(&self) -> &str {
        r#"{"files": "string (required) - Files to stage (space-separated or use '.' for all)", "all": "boolean (optional, default: false) - Stage all changes", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "files": {"type": "string", "description": "Files to stage (space-separated or use '.' for all)"},
                "all": {"type": "boolean", "description": "Stage all changes"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": ["files"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let all = args
            .get("all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let command = if all {
            "add -A".to_string()
        } else {
            let files = args
                .get("files")
                .ok_or_else(|| anyhow::anyhow!("Missing required parameter: files"))?
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Parameter 'files' must be a string"))?;
            format!("add {}", files)
        };

        execute_git_command(&command, 30, cwd.as_deref()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_repo() -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("cricket-git-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        Command::new("git").arg("init").current_dir(&dir).output().unwrap();
        dir
    }

    #[tokio::test]
    async fn git_command_is_prefixed_and_runs_in_cwd() {
        let dir = temp_repo();
        std::fs::write(dir.join("tracked.txt"), "hi").unwrap();

        // execute_git_command("status") should run `git status` in the repo and
        // report the untracked file.
        let out = execute_git_command("status", 30, dir.to_str()).await.unwrap();
        assert!(out.contains("tracked.txt"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn git_status_tool_reports_untracked() {
        let dir = temp_repo();
        std::fs::write(dir.join("new.rs"), "fn x() {}").unwrap();

        let mut args = HashMap::new();
        args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        let out = GitStatusTool.execute(args).await.unwrap();
        assert!(out.contains("new.rs"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn git_add_then_status_shows_staged() {
        let dir = temp_repo();
        std::fs::write(dir.join("staged.txt"), "data").unwrap();

        execute_git_command("add staged.txt", 30, dir.to_str()).await.unwrap();
        let out = execute_git_command("status", 30, dir.to_str()).await.unwrap();
        // Staged file appears under "Changes to be committed".
        assert!(out.contains("staged.txt"));
        assert!(out.to_lowercase().contains("changes to be committed"));

        std::fs::remove_dir_all(&dir).ok();
    }
}
