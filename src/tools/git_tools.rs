use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

use crate::sandbox::{OsSandboxConfig, SharedSandbox};

use super::offload::truncate_or_offload;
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
#[derive(Debug, Clone, Default)]
pub struct GitTool {
    sandbox: SharedSandbox,
}

impl GitTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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

        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_git_command_with_sandbox(command, timeout, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// Parse shell-style quoting for a command string without invoking a shell.
/// Single and double quotes group text; backslashes follow shell word parsing
/// rules. This intentionally supports only word parsing, not
/// shell expansion, redirection, substitutions, or operators.
fn parse_git_words(command: &str) -> Result<Vec<String>> {
    #[derive(Clone, Copy, PartialEq)]
    enum Quote { None, Single, Double }

    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote = Quote::None;
    let mut escaped = false;
    let mut started = false;

    for ch in command.chars() {
        if escaped {
            if quote == Quote::Double && !matches!(ch, '"' | '\\' | '$' | '`' | '\n') {
                word.push('\\');
            }
            if ch != '\n' {
                word.push(ch);
            }
            escaped = false;
            started = true;
            continue;
        }
        match quote {
            Quote::Single => {
                if ch == '\'' { quote = Quote::None; } else { word.push(ch); }
                started = true;
            }
            Quote::Double => {
                if ch == '"' { quote = Quote::None; }
                else if ch == '\\' { escaped = true; }
                else { word.push(ch); }
                started = true;
            }
            Quote::None => match ch {
                '\'' => { quote = Quote::Single; started = true; }
                '"' => { quote = Quote::Double; started = true; }
                '\\' => { escaped = true; started = true; }
                c if c.is_whitespace() => {
                    if started { words.push(std::mem::take(&mut word)); started = false; }
                }
                _ => { word.push(ch); started = true; }
            },
        }
    }

    if escaped {
        anyhow::bail!("Git command ends with an incomplete escape");
    }
    if quote != Quote::None {
        anyhow::bail!("Git command contains an unterminated quote");
    }
    if started { words.push(word); }
    Ok(words)
}

/// Keep read-only diff output inside this process. Git can otherwise invoke
/// configured external diff and text conversion programs, write arbitrary files
/// via `--output`, or diff paths outside the repository via `--no-index`.
fn harden_read_only_args(args: &[String]) -> Result<Vec<String>> {
    let Some(subcommand) = args.first().map(String::as_str) else {
        return Ok(Vec::new());
    };
    if !matches!(subcommand, "diff" | "log" | "show") {
        return Ok(args.to_vec());
    }

    let options_end = args.iter().position(|arg| arg == "--").unwrap_or(args.len());
    for arg in &args[1..options_end] {
        if matches!(arg.as_str(), "--ext-diff" | "--textconv") {
            anyhow::bail!("External diff and textconv options are disabled for read-only Git commands");
        }
        if arg == "--output" || arg.starts_with("--output=") {
            anyhow::bail!("--output is disabled for read-only Git commands");
        }
        if arg == "--no-index" {
            anyhow::bail!("--no-index is disabled for read-only Git commands");
        }
    }

    let mut hardened = Vec::with_capacity(args.len() + 2);
    hardened.push(args[0].clone());
    hardened.push("--no-ext-diff".to_string());
    hardened.push("--no-textconv".to_string());
    hardened.extend(args[1..].iter().cloned());
    Ok(hardened)
}

/// Execute a git command safely using Command::new without shell.
#[allow(dead_code)]
pub async fn execute_git_command(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    execute_git_command_with_sandbox(command, timeout, cwd, None).await
}

async fn execute_git_command_with_sandbox(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<String> {
    let args = parse_git_words(command)?;
    execute_git_args_with_sandbox(&args, command, timeout, cwd, sandbox).await
}

/// Execute already separated git arguments, keeping helper values as single
/// argv entries even when they contain spaces, quotes, or option-like text.
async fn execute_git_args_with_sandbox(
    args: &[String],
    display_command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<String> {
    if args.is_empty() || !ALLOWED_GIT_SUBCOMMANDS.contains(&args[0].as_str()) {
        anyhow::bail!(
            "Git subcommand not allowed by allowlist: {}",
            args.first().map(String::as_str).unwrap_or(display_command)
        );
    }

    let args = harden_read_only_args(args)?;

    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);

    let mut cmd = if let Some(cfg) = sandbox {
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        crate::sandbox::sandboxed_command(
            cfg,
            std::path::Path::new(cwd.unwrap_or(".")),
            "git",
            &arg_refs,
        )?
    } else {
        let mut cmd = Command::new("git");
        cmd.args(&args);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        crate::security::configure_child(&mut cmd);
        cmd
    };
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn git {}", display_command))?;

    let output = match tokio::time::timeout(Duration::from_secs(timeout), child.wait_with_output()).await {
        Ok(result) => result.with_context(|| format!("Failed to run git {}", display_command))?,
        Err(_elapsed) => {
            anyhow::bail!(
                "Command timed out after {}s and was killed: git {}\n\
                 (Increase the timeout.)",
                timeout, display_command
            );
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

    let combined = truncate_or_offload("git", &combined, MAX_GIT_OUTPUT_CHARS);

    if exit_code != 0 {
        anyhow::bail!("Git command exited with code {}: {}", exit_code, combined);
    }
    Ok(combined)
}

/// Specialized git commands as separate tools for easier usage

/// Tool for git status
#[derive(Debug, Clone, Default)]
pub struct GitStatusTool {
    sandbox: SharedSandbox,
}

impl GitStatusTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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

        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_git_command_with_sandbox("status", 30, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// Tool for git diff
#[derive(Debug, Clone, Default)]
pub struct GitDiffTool {
    sandbox: SharedSandbox,
}

impl GitDiffTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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

        if range.starts_with('-') {
            anyhow::bail!("Invalid git_diff range (must not start with '-')");
        }

        let cwd = args
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let mut command = vec!["diff".to_string()];
        if !range.is_empty() { command.push(range); }
        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_git_args_with_sandbox(&command, "diff", 30, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// Tool for git log
#[derive(Debug, Clone, Default)]
pub struct GitLogTool {
    sandbox: SharedSandbox,
}

impl GitLogTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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

        let mut command = vec!["log".to_string(), "-n".to_string(), max_count];
        if oneline { command.push("--oneline".to_string()); }
        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_git_args_with_sandbox(&command, "log", 30, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// Tool for git commit
#[derive(Debug, Clone, Default)]
pub struct GitCommitTool {
    sandbox: SharedSandbox,
}

impl GitCommitTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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

        let mut command = vec!["commit".to_string()];
        if amend { command.push("--amend".to_string()); }
        if all {
            command.push("-a".to_string());
        }
        command.push("-m".to_string());
        command.push(message.to_string());
        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_git_args_with_sandbox(&command, "commit", 30, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// Tool for git add
#[derive(Debug, Clone, Default)]
pub struct GitAddTool {
    sandbox: SharedSandbox,
}

impl GitAddTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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
        r#"{"files": "string (required) - Files to stage (space-separated; quote paths with spaces, or use '.' for all)", "all": "boolean (optional, default: false) - Stage all changes", "cwd": "string (optional) - Working directory"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "files": {"type": "string", "description": "Files to stage (space-separated; quote paths with spaces, or use '.' for all)"},
                "all": {"type": "boolean", "description": "Stage all changes"},
                "cwd": {"type": "string", "description": "Working directory"}
            },
            "required": []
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
            vec!["add".to_string(), "-A".to_string()]
        } else {
            let files = args
                .get("files")
                .ok_or_else(|| anyhow::anyhow!("Missing required parameter: files"))?
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Parameter 'files' must be a string"))?;
            let paths = parse_git_words(files)?;
            if paths.is_empty() {
                anyhow::bail!("Parameter 'files' must name at least one file (or set all=true)");
            }
            let mut command = vec!["add".to_string(), "--".to_string()];
            command.extend(paths);
            command
        };

        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_git_args_with_sandbox(&command, "add", 30, cwd.as_deref(), active_sandbox.as_ref()).await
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
        let out = GitStatusTool::default().execute(args).await.unwrap();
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

    #[test]
    fn git_command_words_preserve_quotes_spaces_and_options() {
        let args = parse_git_words("log -n 3 --format='%(subject)' -- 'path with spaces.txt'").unwrap();
        assert_eq!(args, ["log", "-n", "3", "--format=%(subject)", "--", "path with spaces.txt"]);
        assert_eq!(parse_git_words(r#"show "a\\b \"quoted\"""#).unwrap(), ["show", "a\\b \"quoted\""]);
        assert_eq!(parse_git_words(r#"show "ordinary\q""#).unwrap(), ["show", "ordinary\\q"]);
        assert!(parse_git_words("log 'unfinished").is_err());
        assert!(parse_git_words("log trailing\\").is_err());
    }

    #[test]
    fn read_only_git_commands_disable_external_diff_and_textconv() {
        let args = ["diff", "HEAD", "--", "--ext-diff"].map(str::to_string);
        assert_eq!(
            harden_read_only_args(&args).unwrap(),
            ["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", "--ext-diff"]
        );
        assert!(harden_read_only_args(&["show".into(), "--ext-diff".into()]).is_err());
        assert!(harden_read_only_args(&["log".into(), "--textconv".into()]).is_err());
        assert_eq!(harden_read_only_args(&["status".into()]).unwrap(), ["status"]);
    }

    #[test]
    fn harden_read_only_args_blocks_output_and_no_index_before_double_dash() {
        for subcmd in ["diff", "log", "show"] {
            assert!(harden_read_only_args(&[subcmd.into(), "--output=/tmp/pwned".into()]).is_err());
            assert!(harden_read_only_args(&[subcmd.into(), "--output".into(), "/tmp/pwned".into()]).is_err());
            assert!(harden_read_only_args(&[subcmd.into(), "--no-index".into()]).is_err());
            assert!(harden_read_only_args(&[subcmd.into(), "--ext-diff".into()]).is_err());
            assert!(harden_read_only_args(&[subcmd.into(), "--textconv".into()]).is_err());
        }

        // Harmless formatting flags starting with --output- should still be allowed.
        let indicator = ["diff", "--output-indicator-new=+"].map(str::to_string);
        assert_eq!(
            harden_read_only_args(&indicator).unwrap(),
            ["diff", "--no-ext-diff", "--no-textconv", "--output-indicator-new=+"]
        );

        // Option-like filenames after `--` must remain allowed.
        let after_sep = [
            "diff",
            "HEAD",
            "--",
            "--output=/tmp/pwned",
            "--output",
            "--no-index",
            "--ext-diff",
            "--textconv",
        ]
        .map(str::to_string);
        assert_eq!(
            harden_read_only_args(&after_sep).unwrap(),
            [
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "HEAD",
                "--",
                "--output=/tmp/pwned",
                "--output",
                "--no-index",
                "--ext-diff",
                "--textconv",
            ]
        );
    }

    #[tokio::test]
    async fn git_diff_rejects_flag_injection_and_does_not_write_files() {
        let dir = temp_repo();
        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&dir).output().unwrap();
        std::fs::write(dir.join("file.txt"), "v1\n").unwrap();
        Command::new("git").args(["add", "file.txt"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["commit", "-m", "initial"]).current_dir(&dir).output().unwrap();
        std::fs::write(dir.join("file.txt"), "v2\n").unwrap();

        let output_target = dir.join("injected-output.txt");
        let output_flag = format!("--output={}", output_target.display());

        for bad_range in [
            output_flag.as_str(),
            "--output",
            "--no-index",
            "--ext-diff",
            "--textconv",
            "-p",
        ] {
            let mut args = HashMap::new();
            args.insert("range".to_string(), Value::String(bad_range.to_string()));
            args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
            let err = GitDiffTool::default().execute(args).await.unwrap_err();
            assert!(
                err.to_string().contains("Invalid git_diff range"),
                "expected invalid range error for {bad_range}, got: {err}"
            );
        }

        assert!(
            !output_target.exists(),
            "git_diff must not create output file via --output"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn git_diff_accepts_empty_and_valid_commit_ranges() {
        let dir = temp_repo();
        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&dir).output().unwrap();

        std::fs::write(dir.join("file.txt"), "line1\n").unwrap();
        Command::new("git").args(["add", "file.txt"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["commit", "-m", "first"]).current_dir(&dir).output().unwrap();

        std::fs::write(dir.join("file.txt"), "line2\n").unwrap();
        Command::new("git").args(["add", "file.txt"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["commit", "-m", "second"]).current_dir(&dir).output().unwrap();

        std::fs::write(dir.join("file.txt"), "line3\n").unwrap();

        // Empty range (unstaged changes)
        let mut empty_args = HashMap::new();
        empty_args.insert("range".to_string(), Value::String(String::new()));
        empty_args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        let unstaged = GitDiffTool::default().execute(empty_args).await.unwrap();
        assert!(unstaged.contains("+line3"));

        // Single commit range (HEAD~1)
        let mut head_prev_args = HashMap::new();
        head_prev_args.insert("range".to_string(), Value::String("HEAD~1".to_string()));
        head_prev_args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        let from_prev = GitDiffTool::default().execute(head_prev_args).await.unwrap();
        assert!(from_prev.contains("-line1"));
        assert!(from_prev.contains("+line3"));

        // Commit-to-commit range (HEAD~1..HEAD)
        let mut range_args = HashMap::new();
        range_args.insert("range".to_string(), Value::String("HEAD~1..HEAD".to_string()));
        range_args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        let between = GitDiffTool::default().execute(range_args).await.unwrap();
        assert!(between.contains("-line1"));
        assert!(between.contains("+line2"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn git_add_and_commit_preserve_spaces_quotes_and_option_like_message() {
        let dir = temp_repo();
        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&dir).output().unwrap();
        let filename = "a file's $name.txt";
        std::fs::write(dir.join(filename), "contents").unwrap();

        let mut add_args = HashMap::new();
        add_args.insert("files".to_string(), Value::String("\"a file's $name.txt\"".to_string()));
        add_args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        GitAddTool::default().execute(add_args).await.unwrap();

        let message = "- preserve spaces, 'single' and \"double\" quotes $ literally";
        let mut commit_args = HashMap::new();
        commit_args.insert("message".to_string(), Value::String(message.to_string()));
        commit_args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        GitCommitTool::default().execute(commit_args).await.unwrap();

        let output = Command::new("git").args(["log", "-1", "--format=%s"]).current_dir(&dir).output().unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim_end(), message);

        let log = execute_git_command("log --oneline", 30, dir.to_str()).await.unwrap();
        assert!(log.contains(message));
        let show = execute_git_command("show HEAD", 30, dir.to_str()).await.unwrap();
        assert!(show.contains(filename));
        let mut diff_args = HashMap::new();
        diff_args.insert("cwd".to_string(), Value::String(dir.to_string_lossy().into_owned()));
        GitDiffTool::default().execute(diff_args).await.unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn git_add_schema_all_empty_files_and_leading_dash() {
        assert_eq!(GitAddTool::default().input_schema()["required"], json!([]));

        let dir = temp_repo();
        let cwd = dir.to_string_lossy().into_owned();

        // all=true works without files
        std::fs::write(dir.join("a.txt"), "alpha").unwrap();
        let mut all_args = HashMap::new();
        all_args.insert("all".to_string(), Value::Bool(true));
        all_args.insert("cwd".to_string(), Value::String(cwd.clone()));
        GitAddTool::default().execute(all_args).await.unwrap();
        let status = execute_git_command("status --short", 30, dir.to_str()).await.unwrap();
        assert!(status.contains("A  a.txt"), "expected a.txt staged, got: {status}");

        // empty and whitespace-only files fail cleanly
        for empty in ["", "   "] {
            let mut args = HashMap::new();
            args.insert("files".to_string(), Value::String(empty.to_string()));
            args.insert("cwd".to_string(), Value::String(cwd.clone()));
            let err = GitAddTool::default().execute(args).await.unwrap_err();
            assert!(
                err.to_string().contains("at least one file"),
                "expected empty files error for {empty:?}, got: {err}"
            );
        }

        // filenames starting with '-' are treated as pathspecs, not flags
        std::fs::write(dir.join("-weird.txt"), "dash").unwrap();
        let mut dash_args = HashMap::new();
        dash_args.insert("files".to_string(), Value::String("-weird.txt".to_string()));
        dash_args.insert("cwd".to_string(), Value::String(cwd));
        GitAddTool::default().execute(dash_args).await.unwrap();
        let status = execute_git_command("status --short", 30, dir.to_str()).await.unwrap();
        assert!(status.contains("A  -weird.txt"), "expected -weird.txt staged, got: {status}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn git_nonzero_exit_is_an_error() {
        let dir = temp_repo();
        let error = execute_git_command("show missing-revision", 30, dir.to_str()).await.unwrap_err();
        assert!(error.to_string().contains("exited with code"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
