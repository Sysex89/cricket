use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::sandbox::{OsSandboxConfig, SharedSandbox};

use super::offload::truncate_or_offload;
use super::shell_tools::kill_process_group;
#[cfg(unix)]
use super::shell_tools::ProcessGroupGuard;
use super::Tool;

/// Upper bound on characters of git output returned to the model.
const MAX_GIT_OUTPUT_CHARS: usize = 12_000;

/// Maximum bytes captured per stream from a git child process.
const MAX_GIT_CAPTURED_BYTES: usize = 16 * 1024 * 1024;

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

/// Return whether a single-dash short option cluster (e.g. `-x`, `-ix`, `-qu`)
/// contains any character in `blocked` before encountering a non-boolean short
/// option that consumes the rest of the cluster as its value.
fn short_option_cluster_has(arg: &str, bool_flags: &[char], blocked: &[char]) -> bool {
    let Some(rest) = arg.strip_prefix('-') else {
        return false;
    };
    if rest.is_empty() || rest.starts_with('-') {
        return false;
    }
    for ch in rest.chars() {
        if blocked.contains(&ch) {
            return true;
        }
        if !bool_flags.contains(&ch) {
            return false;
        }
    }
    false
}

/// Check whether a relative path escapes its base directory via leading `..`
/// after lexical normalization.
fn relative_escapes_base(path: &Path) -> bool {
    if path.is_absolute() {
        return false;
    }
    let mut depth: isize = 0;
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return true;
                }
            }
            Component::Normal(_) => depth += 1,
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    false
}

/// Check whether `dir` (or any ancestor) contains a `.git` directory or file.
fn is_inside_git_worktree(dir: &Path) -> bool {
    let mut cur = Some(dir);
    while let Some(d) = cur {
        if std::fs::symlink_metadata(d.join(".git")).is_ok() {
            return true;
        }
        cur = d.parent();
    }
    false
}

/// Validate a single path-like argument for `git diff` / `git grep` without
/// knowing `cwd` (catches `/dev/null`, relative `..` escapes, and secret names).
fn validate_static_path_arg(subcommand: &str, arg: &str, reject_dev_null: bool) -> Result<()> {
    if reject_dev_null && (arg == "/dev/null" || arg.eq_ignore_ascii_case("NUL")) {
        anyhow::bail!("{} is disabled for git {}", arg, subcommand);
    }
    let path = Path::new(arg);
    if relative_escapes_base(path) {
        anyhow::bail!(
            "Path '{}' escapes the workspace and is disabled for git {}",
            arg,
            subcommand
        );
    }
    if crate::security::is_secret_name(path) {
        anyhow::bail!(
            "Access to secret path '{}' is disabled for git {}",
            arg,
            subcommand
        );
    }
    Ok(())
}

/// Validate a path-like argument against `canon_cwd` (rejects `/dev/null` when
/// requested, paths escaping `canon_cwd`, and paths resolving to secret files).
fn validate_cwd_path_arg(
    subcommand: &str,
    arg: &str,
    canon_cwd: &Path,
    reject_dev_null: bool,
) -> Result<()> {
    validate_static_path_arg(subcommand, arg, reject_dev_null)?;
    let raw = Path::new(arg);
    let candidate = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        canon_cwd.join(raw)
    };
    let resolved = crate::permissions::canonical_or_normalized(&candidate);
    if resolved != canon_cwd && !resolved.starts_with(canon_cwd) {
        anyhow::bail!(
            "Path '{}' is outside the workspace and is disabled for git {}",
            arg,
            subcommand
        );
    }
    if crate::security::is_secret_path(&resolved) {
        anyhow::bail!(
            "Access to secret path '{}' is disabled for git {}",
            arg,
            subcommand
        );
    }
    Ok(())
}

/// Reject dangerous shell-executing flags and sub-subcommands across all
/// allowlisted Git subcommands.
fn validate_dangerous_git_flags(args: &[String]) -> Result<()> {
    let Some(subcommand) = args.first().map(String::as_str) else {
        return Ok(());
    };
    let options_end = args.iter().position(|arg| arg == "--").unwrap_or(args.len());
    let pre_sep = &args[1..options_end];

    for arg in pre_sep {
        if arg == "--upload-pack" || arg.starts_with("--upload-pack=") {
            anyhow::bail!("--upload-pack is disabled for Git commands");
        }
        if arg == "--receive-pack" || arg.starts_with("--receive-pack=") {
            anyhow::bail!("--receive-pack is disabled for Git commands");
        }
        if arg == "--exec" || arg.starts_with("--exec=") {
            anyhow::bail!("--exec is disabled for Git commands");
        }

        if subcommand == "clone" {
            if arg == "--config" || arg.starts_with("--config=") {
                anyhow::bail!("--config is disabled for git clone");
            }
            if short_option_cluster_has(arg, &['q', 'v', 'n', 'l', 's', '4', '6'], &['u']) {
                anyhow::bail!("-u (--upload-pack) is disabled for git clone");
            }
            if short_option_cluster_has(arg, &['q', 'v', 'n', 'l', 's', '4', '6'], &['c']) {
                anyhow::bail!("-c (--config) is disabled for git clone");
            }
        }

        if subcommand == "rebase"
            && short_option_cluster_has(arg, &['i', 'm', 'f', 'q', 'v', 'r', 'p', 'k'], &['x'])
        {
            anyhow::bail!("-x (--exec) is disabled for git rebase");
        }
    }

    if subcommand == "bisect" {
        if let Some(first_positional) = pre_sep.iter().find(|a| !a.starts_with('-')) {
            if first_positional == "run" {
                anyhow::bail!("git bisect run is disabled");
            }
        }
    }

    Ok(())
}

/// Extract the path arguments from `git grep` (`-f`/`--file` targets plus any
/// non-pattern pathspecs before or after `--`).
fn collect_git_grep_paths(args: &[String]) -> Vec<&str> {
    const VALUE_FLAGS: &[&str] = &[
        "-e",
        "--regexp",
        "-f",
        "--file",
        "-m",
        "--max-count",
        "-A",
        "-B",
        "-C",
        "--after-context",
        "--before-context",
        "--context",
        "--threads",
        "--max-depth",
        "--parent-basename",
    ];

    let options_end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    let pre_sep = &args[1..options_end];
    let mut paths = Vec::new();
    let mut has_explicit_pattern = false;
    let mut seen_positional_pattern = false;
    let mut i = 0;

    while i < pre_sep.len() {
        let arg = pre_sep[i].as_str();
        if arg == "-f" || arg == "--file" {
            has_explicit_pattern = true;
            if let Some(file_arg) = pre_sep.get(i + 1) {
                paths.push(file_arg.as_str());
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(file_arg) = arg.strip_prefix("--file=") {
            has_explicit_pattern = true;
            paths.push(file_arg);
            i += 1;
            continue;
        }
        if arg.starts_with("-f") && arg.len() > 2 && !arg.starts_with("--") {
            has_explicit_pattern = true;
            paths.push(&arg[2..]);
            i += 1;
            continue;
        }
        if arg == "-e" || arg == "--regexp" {
            has_explicit_pattern = true;
            i += 2;
            continue;
        }
        if arg.starts_with("--regexp=") || (arg.starts_with("-e") && arg.len() > 2 && !arg.starts_with("--")) {
            has_explicit_pattern = true;
            i += 1;
            continue;
        }
        if VALUE_FLAGS.contains(&arg) {
            i += 2;
            continue;
        }
        if arg.starts_with('-') {
            i += 1;
            continue;
        }
        if !has_explicit_pattern && !seen_positional_pattern {
            seen_positional_pattern = true;
        } else {
            paths.push(arg);
        }
        i += 1;
    }

    if options_end < args.len() {
        for arg in &args[options_end + 1..] {
            paths.push(arg.as_str());
        }
    }
    paths
}

/// Keep read-only diff/grep output inside this process and block dangerous
/// Git flags/sub-subcommands. Git can otherwise invoke configured external
/// diff and text conversion programs, write arbitrary files via `--output`,
/// diff/grep paths outside the repository via `--no-index` / `--untracked`,
/// or execute arbitrary commands via `--upload-pack`, `--receive-pack`,
/// `--exec`/`-x`, `clone -c/-u`, or `bisect run`.
fn harden_read_only_args(args: &[String]) -> Result<Vec<String>> {
    let Some(subcommand) = args.first().map(String::as_str) else {
        return Ok(Vec::new());
    };
    validate_dangerous_git_flags(args)?;

    let options_end = args.iter().position(|arg| arg == "--").unwrap_or(args.len());

    if subcommand == "grep" {
        for arg in &args[1..options_end] {
            if matches!(
                arg.as_str(),
                "--no-index" | "--untracked" | "--no-exclude-standard" | "--textconv"
            ) {
                anyhow::bail!("{} is disabled for git grep", arg);
            }
            if arg == "--open-files-in-pager"
                || arg.starts_with("--open-files-in-pager=")
                || (arg.starts_with("-O") && !arg.starts_with("--"))
            {
                anyhow::bail!("Pager execution options are disabled for git grep");
            }
        }
        for path_arg in collect_git_grep_paths(args) {
            validate_static_path_arg("grep", path_arg, false)?;
        }
        let mut hardened = Vec::with_capacity(args.len() + 1);
        hardened.push(args[0].clone());
        hardened.push("--no-textconv".to_string());
        hardened.extend(args[1..].iter().cloned());
        return Ok(hardened);
    }

    if !matches!(subcommand, "diff" | "log" | "show") {
        return Ok(args.to_vec());
    }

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

    if subcommand == "diff" {
        for arg in &args[1..options_end] {
            if !arg.starts_with('-') {
                validate_static_path_arg("diff", arg, true)?;
            }
        }
        if options_end < args.len() {
            for arg in &args[options_end + 1..] {
                validate_static_path_arg("diff", arg, true)?;
            }
        }
    }

    let mut hardened = Vec::with_capacity(args.len() + 2);
    hardened.push(args[0].clone());
    hardened.push("--no-ext-diff".to_string());
    hardened.push("--no-textconv".to_string());
    hardened.extend(args[1..].iter().cloned());
    Ok(hardened)
}

/// Perform `cwd`-aware path and repository validation for `git diff` and
/// `git grep` to prevent implicit `--no-index`, external path reads, and
/// secret-file reads.
fn validate_git_args_for_cwd(args: &[String], cwd: Option<&str>) -> Result<()> {
    let Some(subcommand) = args.first().map(String::as_str) else {
        return Ok(());
    };
    if !matches!(subcommand, "diff" | "grep") {
        return Ok(());
    }

    let base_dir: PathBuf = match cwd {
        Some(dir) => PathBuf::from(dir),
        None => std::env::current_dir().context("Cannot determine current directory for git")?,
    };
    let canon_cwd = crate::permissions::canonical_or_normalized(&base_dir);

    if subcommand == "diff" {
        if !is_inside_git_worktree(&canon_cwd) {
            anyhow::bail!(
                "git diff requires a git repository (implicit --no-index is disabled)"
            );
        }
        let options_end = args.iter().position(|arg| arg == "--").unwrap_or(args.len());
        for arg in &args[1..options_end] {
            if !arg.starts_with('-') {
                validate_cwd_path_arg("diff", arg, &canon_cwd, true)?;
            }
        }
        if options_end < args.len() {
            for arg in &args[options_end + 1..] {
                validate_cwd_path_arg("diff", arg, &canon_cwd, true)?;
            }
        }
    } else if subcommand == "grep" {
        for path_arg in collect_git_grep_paths(args) {
            validate_cwd_path_arg("grep", path_arg, &canon_cwd, false)?;
        }
    }

    Ok(())
}

async fn drain_git_stream<R: tokio::io::AsyncRead + Unpin>(
    reader: Option<&mut R>,
    buf: &mut Vec<u8>,
) -> std::io::Result<()> {
    if let Some(reader) = reader {
        while reader.read_buf(buf).await? > 0 {
            buf.truncate(MAX_GIT_CAPTURED_BYTES);
        }
    }
    Ok(())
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
    let redacted_display = crate::security::redact(display_command, None);
    if args.is_empty() || !ALLOWED_GIT_SUBCOMMANDS.contains(&args[0].as_str()) {
        anyhow::bail!(
            "Git subcommand not allowed by allowlist: {}",
            args.first()
                .map(|s| crate::security::redact(s, None))
                .unwrap_or(redacted_display)
        );
    }

    validate_git_args_for_cwd(args, cwd)?;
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

    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to spawn git {}", redacted_display))?;

    let pgid = child.id();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    // Declared after `child` so dropping this future kills the entire process
    // group before `child` is dropped or reaped.
    #[cfg(unix)]
    let mut pg_guard = ProcessGroupGuard::new(pgid);
    #[cfg(not(unix))]
    let _ = pgid;

    let (mut stdout_bytes, mut stderr_bytes) = (Vec::new(), Vec::new());
    let wait_result = tokio::time::timeout(Duration::from_secs(timeout), async {
        tokio::try_join!(
            drain_git_stream(stdout.as_mut(), &mut stdout_bytes),
            drain_git_stream(stderr.as_mut(), &mut stderr_bytes),
        )?;
        child.wait().await
    })
    .await;

    let status = match wait_result {
        Ok(result) => {
            if result.is_ok() {
                #[cfg(unix)]
                pg_guard.disarm();
            } else {
                #[cfg(unix)]
                kill_process_group(&mut child, &mut pg_guard).await;
                #[cfg(not(unix))]
                kill_process_group(&mut child).await;
            }
            result.with_context(|| format!("Failed to run git {}", redacted_display))?
        }
        Err(_elapsed) => {
            #[cfg(unix)]
            kill_process_group(&mut child, &mut pg_guard).await;
            #[cfg(not(unix))]
            kill_process_group(&mut child).await;
            anyhow::bail!(
                "Command timed out after {}s and was killed: git {}\n\
                 (Increase the timeout.)",
                timeout,
                redacted_display
            );
        }
    };

    let stdout_str = String::from_utf8_lossy(&stdout_bytes).to_string();
    let stderr_str = String::from_utf8_lossy(&stderr_bytes).to_string();
    let exit_code = status.code().unwrap_or(-1);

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

    let combined = crate::security::redact(&combined, None);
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

    #[tokio::test]
    async fn git_diff_blocks_implicit_no_index_external_and_secret_paths() {
        let repo = temp_repo();
        let outside_dir = std::env::temp_dir().join(format!(
            "cricket-git-outside-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("outside.txt");
        std::fs::write(&outside_file, "outside-secret\n").unwrap();

        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&repo).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&repo).output().unwrap();
        std::fs::create_dir_all(repo.join("src")).unwrap();
        std::fs::write(repo.join("src/a.rs"), "fn a() {}\n").unwrap();
        std::fs::write(repo.join(".env"), "API=1\n").unwrap();
        Command::new("git").args(["add", "src/a.rs"]).current_dir(&repo).output().unwrap();
        Command::new("git").args(["commit", "-m", "init"]).current_dir(&repo).output().unwrap();
        std::fs::write(repo.join("src/a.rs"), "fn a() { 1; }\n").unwrap();

        // Legitimate diffs must continue to work.
        let d1 = execute_git_command("diff HEAD", 30, repo.to_str()).await.unwrap();
        assert!(d1.contains("fn a() { 1; }"));
        let d2 = execute_git_command("diff src/a.rs", 30, repo.to_str()).await.unwrap();
        assert!(d2.contains("fn a() { 1; }"));
        let d3 = execute_git_command("diff -- src/a.rs", 30, repo.to_str()).await.unwrap();
        assert!(d3.contains("fn a() { 1; }"));
        let d4 = execute_git_command("diff HEAD..HEAD", 30, repo.to_str()).await.unwrap();
        assert!(d4.is_empty());

        // /dev/null, external absolute paths, .. escapes, and secret paths must be rejected (even after --).
        let abs_cmd = format!("diff {} /dev/null", outside_file.display());
        let abs_after_sep = format!("diff -- {} src/a.rs", outside_file.display());
        for bad in [
            "diff /dev/null src/a.rs",
            "diff -- /dev/null src/a.rs",
            abs_cmd.as_str(),
            abs_after_sep.as_str(),
            "diff ../outside.txt src/a.rs",
            "diff -- ../outside.txt",
            "diff .env",
            "diff HEAD -- .env",
        ] {
            assert!(
                execute_git_command(bad, 30, repo.to_str()).await.is_err(),
                "expected git command to be rejected: {bad}"
            );
        }

        // Running git diff outside any git repo must be rejected (prevents implicit --no-index).
        assert!(
            execute_git_command("diff outside.txt outside.txt", 30, outside_dir.to_str())
                .await
                .is_err()
        );

        std::fs::remove_dir_all(&repo).ok();
        std::fs::remove_dir_all(&outside_dir).ok();
    }

    #[tokio::test]
    async fn git_grep_blocks_dangerous_flags_and_secret_or_external_paths() {
        let repo = temp_repo();
        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&repo).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&repo).output().unwrap();
        std::fs::write(repo.join("lib.rs"), "const key: i32 = 42;\n").unwrap();
        Command::new("git").args(["add", "lib.rs"]).current_dir(&repo).output().unwrap();
        Command::new("git").args(["commit", "-m", "init"]).current_dir(&repo).output().unwrap();

        // Searching for the pattern "key" (not a pathspec) must still work!
        let found = execute_git_command("grep key", 30, repo.to_str()).await.unwrap();
        assert!(found.contains("lib.rs"));

        // Dangerous grep flags & secret/external targets must be rejected.
        for bad in [
            "grep --no-index foo /etc",
            "grep --untracked foo",
            "grep --no-exclude-standard foo",
            "grep --textconv foo",
            "grep -O foo",
            "grep --open-files-in-pager=sh foo",
            "grep -f /etc/passwd",
            "grep --file=/etc/passwd",
            "grep -f .env",
            "grep foo .env",
            "grep foo -- .env",
            "grep foo -- ../outside",
        ] {
            assert!(
                execute_git_command(bad, 30, repo.to_str()).await.is_err(),
                "expected git grep to be rejected: {bad}"
            );
        }

        std::fs::remove_dir_all(&repo).ok();
    }

    #[test]
    fn blocks_shell_executing_git_flags_and_bisect_run() {
        let blocked_cases: &[&[&str]] = &[
            &["fetch", "--upload-pack", "sh -c id"],
            &["fetch", "--upload-pack=sh -c id"],
            &["pull", "--upload-pack=id"],
            &["clone", "--upload-pack=id", "repo"],
            &["clone", "-u", "id", "repo"],
            &["clone", "-uid", "repo"],
            &["clone", "-qu", "id", "repo"],
            &["clone", "-c", "core.fsmonitor=id", "repo"],
            &["clone", "-ccore.fsmonitor=id", "repo"],
            &["clone", "-qc", "core.fsmonitor=id", "repo"],
            &["clone", "--config", "core.fsmonitor=id", "repo"],
            &["clone", "--config=core.fsmonitor=id", "repo"],
            &["push", "--receive-pack", "id"],
            &["push", "--receive-pack=id"],
            &["push", "--exec=id"],
            &["rebase", "--exec", "id"],
            &["rebase", "--exec=id"],
            &["rebase", "-x", "id"],
            &["rebase", "-xid"],
            &["rebase", "-ix", "id"],
            &["bisect", "run", "./pwn.sh"],
            &["bisect", "--no-checkout", "run", "./pwn.sh"],
        ];

        for case in blocked_cases {
            let owned: Vec<String> = case.iter().map(|s| (*s).to_string()).collect();
            assert!(
                harden_read_only_args(&owned).is_err(),
                "expected git args to be blocked: {case:?}"
            );
        }

        // Benign usages remain allowed (e.g. flags after `--`, or `bisect good run`).
        assert!(harden_read_only_args(&["bisect".into(), "good".into(), "run".into()]).is_ok());
        assert!(harden_read_only_args(&["clone".into(), "--".into(), "--config=foo".into()]).is_ok());
        assert!(harden_read_only_args(&["rebase".into(), "main".into()]).is_ok());
    }

    #[tokio::test]
    async fn git_output_and_errors_redact_registered_secrets() {
        let dir = temp_repo();
        let secret = "cricket-git-test-secret-token-xyz789";
        crate::security::register_secret(secret);

        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&dir).output().unwrap();
        std::fs::write(dir.join("note.txt"), format!("token={secret}\n")).unwrap();
        Command::new("git").args(["add", "note.txt"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["commit", "-m", "add note"]).current_dir(&dir).output().unwrap();

        let out = execute_git_command("show HEAD", 30, dir.to_str()).await.unwrap();
        assert!(!out.contains(secret), "secret leaked in git stdout: {out}");
        assert!(out.contains("<redacted>"), "expected <redacted> in output: {out}");

        // Error output containing the secret (e.g. nonexistent rev) must also be redacted.
        let err = execute_git_command(&format!("show {secret}"), 30, dir.to_str())
            .await
            .unwrap_err();
        let err_str = format!("{err:#}");
        assert!(!err_str.contains(secret), "secret leaked in git error: {err_str}");

        crate::security::unregister_secret(secret);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn git_timeout_kills_process_group_including_grandchildren() {
        let dir = temp_repo();
        let marker = dir.join("grandchild-survived");
        let hook_path = dir.join(".git/hooks/pre-commit");
        std::fs::write(
            &hook_path,
            format!("#!/bin/sh\n(sleep 1.5; touch '{}') & wait\n", marker.display()),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&hook_path, std::fs::Permissions::from_mode(0o755)).unwrap();

        Command::new("git").args(["config", "user.name", "Test User"]).current_dir(&dir).output().unwrap();
        Command::new("git").args(["config", "user.email", "test@example.invalid"]).current_dir(&dir).output().unwrap();
        std::fs::write(dir.join("a.txt"), "hello\n").unwrap();
        Command::new("git").args(["add", "a.txt"]).current_dir(&dir).output().unwrap();

        let err = execute_git_command("commit -m test", 1, dir.to_str())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"), "got: {err}");

        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(
            !marker.exists(),
            "grandchild process survived git timeout and created marker"
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}
