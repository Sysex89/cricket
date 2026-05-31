use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;

use super::shell_tools::execute_command;
use super::Tool;

/// Tool for executing git commands
#[derive(Debug, Clone)]
pub struct GitTool;

#[async_trait]
impl Tool for GitTool {
    fn name(&self) -> &str {
        "git"
    }

    fn description(&self) -> &str {
        "Execute git commands"
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Git command to execute (e.g., 'status', 'log --oneline -10', 'diff')"},
                "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 30},
                "cwd": {"type": "string", "description": "Working directory (defaults to codebase path)"}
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

/// Execute a git command
pub async fn execute_git_command(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    let full_command = format!("git {}", command);
    execute_command(&full_command, timeout, cwd).await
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

    fn parameters(&self) -> Value {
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

    fn parameters(&self) -> Value {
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

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "max_count": {"type": "integer", "description": "Maximum number of commits to show", "default": 10},
                "oneline": {"type": "boolean", "description": "Use oneline format", "default": true},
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

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Commit message"},
                "all": {"type": "boolean", "description": "Commit all changes", "default": false},
                "amend": {"type": "boolean", "description": "Amend previous commit", "default": false},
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

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "files": {"type": "string", "description": "Files to stage (space-separated or use '.' for all)"},
                "all": {"type": "boolean", "description": "Stage all changes", "default": false},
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
