use anyhow::{Context, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use crate::sandbox::{OsSandboxConfig, SharedSandbox};
use crate::security::{configure_child, redact};

use serde_json::{json, Value};
use super::{offload::truncate_or_offload, Tool};

/// Upper bound on characters of shell output returned to the model. Shell
/// commands can emit huge output (test runs, `cat` of a big file); without a
/// cap that output is re-sent on every subsequent tool iteration.
const MAX_SHELL_OUTPUT_CHARS: usize = 12_000;

/// Hard ceiling on a command's timeout in seconds, so a runaway value the model
/// supplies still can't hang the agent indefinitely.
const MAX_TIMEOUT_SECS: u64 = 600;

/// Tool for executing shell commands
#[derive(Debug, Clone, Default)]
pub struct ShellTool {
    sandbox: SharedSandbox,
}

impl ShellTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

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

        refuse_secret_files(command, cwd.as_deref())?;
        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        execute_command_checked_with_sandbox(command, timeout, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// The file tools refuse secret files; without this the model gets them with `cat`.
/// The user's own `! <cmd>` doesn't come through here.
fn refuse_secret_files(command: &str, cwd: Option<&str>) -> Result<()> {
    let cwd = std::path::Path::new(cwd.unwrap_or("."));
    if let Some(word) = crate::security::secret_named_in_command(command, cwd) {
        anyhow::bail!(
            "Access to secrets/keys is blocked: `{word}` leads to a secret file, so the command \
             was not run. Don't look for another way to read it; tell the user it is blocked."
        );
    }
    Ok(())
}

enum ShellOutcome {
    Ok(String),
    Failed(String),
}

struct TimedOutput {
    /// `None` if it ran out of time; the output is what it had printed by then.
    status: Option<std::process::ExitStatus>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

#[cfg(unix)]
pub(crate) struct ProcessGroupGuard {
    pgid: Option<i32>,
}

#[cfg(unix)]
impl ProcessGroupGuard {
    pub(crate) fn new(pid: Option<u32>) -> Self {
        let pgid = pid
            .and_then(|p| i32::try_from(p).ok())
            .filter(|&p| p > 0);
        Self { pgid }
    }

    pub(crate) fn kill_now(&self) {
        self.signal(9);
    }

    /// Ask the group to exit, so that it can clean up after itself.
    fn terminate(&self) {
        self.signal(15);
    }

    fn signal(&self, signal: i32) {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        if let Some(pgid) = self.pgid {
            // Safety: `pgid` was captured from the spawned child's own PID
            // after `process_group(0)`, and the guard is disarmed immediately
            // after `child.wait()` reaps the leader, so `-pgid` refers strictly
            // to this process group.
            unsafe {
                kill(-pgid, signal);
            }
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.pgid = None;
    }
}

#[cfg(unix)]
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

pub(crate) async fn kill_process_group(
    child: &mut tokio::process::Child,
    #[cfg(unix)] pg_guard: &mut ProcessGroupGuard,
) {
    #[cfg(unix)]
    {
        if pg_guard.pgid.is_some() {
            pg_guard.kill_now();
        } else {
            let _ = child.kill().await;
        }
        let _ = child.wait().await;
        pg_guard.disarm();
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

/// Most output kept from one stream. A program that asks for input over and
/// over, though there is none, could otherwise fill the memory.
const MAX_CAPTURED_BYTES: usize = 16 * 1024 * 1024;

/// Read everything, keeping the first `MAX_CAPTURED_BYTES` in `buf`. What was
/// read stays there if this is dropped.
async fn drain<R: tokio::io::AsyncRead + Unpin>(reader: Option<&mut R>, buf: &mut Vec<u8>) -> std::io::Result<()> {
    if let Some(reader) = reader {
        while reader.read_buf(buf).await? > 0 {
            buf.truncate(MAX_CAPTURED_BYTES);
        }
    }
    Ok(())
}

/// How long a command that ran out of time gets to exit before it is killed.
#[cfg(unix)]
const TERMINATE_GRACE: Duration = Duration::from_millis(300);

async fn run_with_timeout(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<TimedOutput> {
    let mut cmd = if let Some(cfg) = sandbox {
        let cwd_path = std::path::Path::new(cwd.unwrap_or("."));
        if cfg!(windows) {
            crate::sandbox::sandboxed_command(cfg, cwd_path, "cmd", &["/C", command])?
        } else {
            crate::sandbox::sandboxed_command(cfg, cwd_path, "sh", &["-c", command])?
        }
    } else {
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

        configure_child(&mut cmd);
        cmd
    };

    #[cfg(unix)]
    cmd.process_group(0);

    // No input, rather than Cricket's own: the terminal belongs to the TUI, and
    // the system freezes a background program that tries to read from it.
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to spawn command: {}", redact(command, None)))?;
    let pgid = child.id();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    // Declared after `child` so dropping this future kills the entire process
    // group before `child` is dropped or reaped.
    #[cfg(unix)]
    let mut pg_guard = ProcessGroupGuard::new(pgid);
    #[cfg(not(unix))]
    let _ = pgid;

    // Drain stdout and stderr concurrently to avoid pipe-buffer deadlocks, and
    // reap `child` only after both reach EOF so `pgid` stays pinned until we
    // either finish normally or kill the process group on timeout/cancellation.
    let (mut stdout_bytes, mut stderr_bytes) = (Vec::new(), Vec::new());
    let wait_result = tokio::time::timeout(Duration::from_secs(timeout), async {
        tokio::try_join!(
            drain(stdout.as_mut(), &mut stdout_bytes),
            drain(stderr.as_mut(), &mut stderr_bytes),
        )?;
        child.wait().await
    })
    .await;

    match wait_result {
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
            let status = result
                .with_context(|| format!("Failed to run command: {}", redact(command, None)))?;
            Ok(TimedOutput { status: Some(status), stdout: stdout_bytes, stderr: stderr_bytes })
        }
        Err(_elapsed) => {
            #[cfg(unix)]
            {
                pg_guard.terminate();
                tokio::time::sleep(TERMINATE_GRACE).await;
                kill_process_group(&mut child, &mut pg_guard).await;
            }
            #[cfg(not(unix))]
            kill_process_group(&mut child).await;
            Ok(TimedOutput { status: None, stdout: stdout_bytes, stderr: stderr_bytes })
        }
    }
}

async fn run_command(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<ShellOutcome> {
    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);

    let output = run_with_timeout(command, timeout, cwd, sandbox).await?;
    let Some(status) = output.status else {
        return Ok(ShellOutcome::Failed(format!(
            "Command timed out after {}s and was killed: {}\n\
             (Increase the timeout, or run long-lived processes in the background.)",
            timeout, redact(command, None)
        )));
    };

    let stdout_str = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr_str = String::from_utf8_lossy(&output.stderr).to_string();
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

    let combined = redact(&combined, None);
    let combined = truncate_or_offload("bash", &combined, MAX_SHELL_OUTPUT_CHARS);

    if exit_code != 0 {
        Ok(ShellOutcome::Failed(format!("Command exited with code {}:\n{}", exit_code, combined)))
    } else {
        Ok(ShellOutcome::Ok(combined))
    }
}

/// Execute a shell command, enforcing a wall-clock timeout.
///
/// On Unix, the shell is placed in its own process group so a timeout kills
/// the entire process group (including forked grandchildren) and reaps the
/// shell cleanly. `kill_on_drop` additionally kills the child if the future
/// itself is dropped before completion.
#[allow(dead_code)]
pub async fn execute_command(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    match run_command(command, timeout, cwd, None).await? {
        ShellOutcome::Ok(out) | ShellOutcome::Failed(out) => Ok(out),
    }
}

/// Execute a shell command, returning `Err` on non-zero exit or timeout.
#[allow(dead_code)]
pub async fn execute_command_checked(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    execute_command_checked_with_sandbox(command, timeout, cwd, None).await
}

async fn execute_command_checked_with_sandbox(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<String> {
    match run_command(command, timeout, cwd, sandbox).await? {
        ShellOutcome::Ok(out) => Ok(out),
        ShellOutcome::Failed(msg) => Err(anyhow::anyhow!("{}", msg)),
    }
}

/// Execute a direct user `! <cmd>` shell invocation anchored to `cwd`,
/// reusing the same process-group cleanup, environment allowlist, and optional
/// `bwrap` OS sandbox as `bash`, without passing through the LLM.
pub async fn execute_user_shell(
    command: &str,
    timeout: u64,
    cwd: &std::path::Path,
    sandbox: Option<&OsSandboxConfig>,
    explicit_key: Option<&str>,
) -> Result<(i32, String)> {
    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);
    let cwd_str = cwd.to_string_lossy();
    let output = run_with_timeout(command, timeout, Some(cwd_str.as_ref()), sandbox).await?;
    let Some(status) = output.status else {
        anyhow::bail!(
            "Command timed out after {}s and was killed: {}",
            timeout,
            redact(command, explicit_key)
        );
    };

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let mut combined = String::new();
    if !stdout_str.is_empty() {
        combined.push_str(&stdout_str);
    }
    if !stderr_str.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&stderr_str);
    }
    let exit_code = status.code().unwrap_or(-1);
    Ok((exit_code, redact(&combined, explicit_key)))
}

/// Default grace period for a smoke run: long enough for a GUI/server to finish
/// starting up, short enough not to stall the agent.
const SMOKE_DEFAULT_TIMEOUT_SECS: u64 = 5;

/// Some versions of `xvfb-run` sleep this long before starting the program.
/// Without it, a short smoke run would end before the program had begun.
const XVFB_RUN_START_SECS: u64 = 3;

/// Starts the result of a smoke run that says nothing about the program.
pub const SMOKE_NOT_RUN: &str = "SMOKE NOT RUN";

/// Tool for smoke-running a program to catch runtime/startup errors that
/// compiling or importing can't (e.g. a GUI that crashes the moment it builds
/// its widgets, a server that dies on a bad config).
#[derive(Debug, Clone, Default)]
pub struct SmokeRunTool {
    sandbox: SharedSandbox,
}

impl SmokeRunTool {
    pub fn with_sandbox(sandbox: SharedSandbox) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl Tool for SmokeRunTool {
    fn name(&self) -> &str {
        "smoke_run"
    }

    fn description(&self) -> &str {
        "Smoke-run a program to catch runtime errors that compiling misses. Runs \
         the command briefly: a non-zero exit is a FAILURE (the crash output is \
         returned); exiting 0, or still running after the timeout (a GUI or server \
         that started without errors), is a PASS. A program that needs a \
         display gets a virtual one. There is no keyboard: to test a program that asks for \
         input, pipe it in (printf 'a\\nb\\n' | python3 x.py). Use after writing or editing runnable code."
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

        refuse_secret_files(command, cwd.as_deref())?;
        let active_sandbox = self.sandbox.read().ok().and_then(|g| g.clone());
        smoke_run_checked_with_sandbox(command, timeout, cwd.as_deref(), active_sandbox.as_ref()).await
    }
}

/// Whether a program gave up because there was no screen to open a window on.
/// It may have caught the error and exited with 0, so the exit code can't tell.
fn lacks_display(output: &str) -> bool {
    const COMPLAINTS: &[&str] = &[
        "no display",                      // Tk, and most programs' own messages
        "graphical display",
        "needs a display",
        "requires a display",
        "connect to display",              // Tk, Qt
        "open display",                    // GTK, X11
        "display environment variable is missing", // GLFW
        "nor display is set",              // winit
        "nosuchdisplay",                   // pyglet
        "no available video device",       // SDL, pygame
    ];
    let output = output.to_lowercase();
    COMPLAINTS.iter().any(|complaint| output.contains(complaint))
}

/// What a Python program printed before it ended because it asked for input, or
/// `None` if it ended for another reason. Asking is not a fault: a user at the
/// keyboard would have answered.
fn output_before_asking_for_input(output: &str) -> Option<&str> {
    let (before, traceback) = output.rsplit_once("Traceback (most recent call last)")?;
    (traceback.trim_end().lines().last()? == "EOFError: EOF when reading a line").then_some(before.trim_end())
}

/// Whether a program that is still running printed an error nobody handled. GUI
/// toolkits and threads carry on after one, so the program need not have exited.
fn reports_an_error(output: &str) -> bool {
    ["Traceback (most recent call last)", "Exception in thread", "panicked at"]
        .iter()
        .any(|sign| output.contains(sign))
}

async fn run_smoke(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<ShellOutcome> {
    run_smoke_with(command, timeout, cwd, sandbox, "xvfb-run").await
}

/// Commands don't see the user's display, so one that asks for a display is run
/// again on a virtual one. If that doesn't help, the program was never tried.
async fn run_smoke_with(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
    xvfb_run: &str,
) -> Result<ShellOutcome> {
    let first = launch(command, &format!("{command}`"), timeout, cwd, sandbox).await?;
    if !first.lacks_display {
        return Ok(first.outcome);
    }
    let on_virtual = format!("{xvfb_run} -a sh -c {}", crate::agent::shell_quote(command));
    let label = format!("{command}` on a virtual display");
    let second = launch(&on_virtual, &label, timeout, cwd, sandbox).await?;
    if second.lacks_display || second.exit_code == Some(127) {
        return Ok(ShellOutcome::Failed(redact(&format!(
            "{SMOKE_NOT_RUN}: `{command}` needs a display, and `{xvfb_run}` could not provide \
             one. That is not a fault in the program: don't change it to pass without a \
             display. Say that it was not run."
        ), None)));
    }
    Ok(second.outcome)
}

struct Launched {
    outcome: ShellOutcome,
    /// `None` if it was still running when its time was up.
    exit_code: Option<i32>,
    lacks_display: bool,
}

/// Run `command` once. `label` names it in the result, after an opening backtick.
async fn launch(
    command: &str,
    label: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<Launched> {
    let timeout = timeout.clamp(1, MAX_TIMEOUT_SECS);
    let start = if command.contains("xvfb-run") { XVFB_RUN_START_SECS } else { 0 };

    let output = run_with_timeout(command, start + timeout, cwd, sandbox).await?;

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
    let combined = redact(&combined, None);
    let failed_inside = reports_an_error(&combined);
    let missing_display = lacks_display(&combined);

    let Some(status) = output.status else {
        let shown = truncate_or_offload("smoke_run", &combined, MAX_SHELL_OUTPUT_CHARS);
        // Still running when its time was up, and stopped since. That is how a
        // GUI or a server starts cleanly, unless it reported an error.
        let outcome = if failed_inside {
            ShellOutcome::Failed(redact(&format!(
                "SMOKE FAILED: `{label} kept running but hit an error (seen within {timeout}s). Output:\n{shown}"
            ), None))
        } else {
            ShellOutcome::Ok(redact(&format!(
                "SMOKE OK: `{label} was still running after {timeout}s with no early crash, \
                 and was then stopped.\n{shown}"
            ), None))
        };
        return Ok(Launched { outcome, exit_code: None, lacks_display: false });
    };
    let exit_code = status.code().unwrap_or(-1);

    let outcome = if exit_code == 0 {
        let shown = truncate_or_offload("smoke_run", &combined, MAX_SHELL_OUTPUT_CHARS);
        ShellOutcome::Ok(redact(&format!("SMOKE OK: `{} exited 0.\n{}", label, shown), None))
    } else if let Some(before) = output_before_asking_for_input(&combined)
        .filter(|before| !reports_an_error(before))
    {
        let shown = truncate_or_offload("smoke_run", before, MAX_SHELL_OUTPUT_CHARS);
        ShellOutcome::Ok(redact(&format!(
            "SMOKE OK: `{label} started and then asked for input, which it doesn't get here. To \
             test what comes after, pipe the input in: printf 'first\\nsecond\\n' | COMMAND\n{shown}"
        ), None))
    } else {
        let shown = truncate_or_offload("smoke_run", &combined, MAX_SHELL_OUTPUT_CHARS);
        ShellOutcome::Failed(redact(&format!(
            "SMOKE FAILED: `{} crashed at runtime with exit code {} \
             (it may still compile). Output:\n{}",
            label, exit_code, shown
        ), None))
    };
    Ok(Launched {
        outcome,
        exit_code: Some(exit_code),
        lacks_display: missing_display,
    })
}

/// Launch `command` and judge whether it *starts cleanly*.
///
/// Unlike [`execute_command`], a process that is still alive when the timeout
/// elapses is treated as success (it launched without an early crash — the
/// normal case for a GUI mainloop or a long-lived server), not as a timeout
/// failure. A non-zero exit is the failure case, and its output (e.g. a Python
/// traceback) is returned so the model can fix it.
#[allow(dead_code)]
pub async fn smoke_run(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    match run_smoke(command, timeout, cwd, None).await? {
        ShellOutcome::Ok(out) | ShellOutcome::Failed(out) => Ok(out),
    }
}

/// Launch `command` like [`smoke_run`], returning `Err` on a non-zero exit.
#[allow(dead_code)]
pub async fn smoke_run_checked(command: &str, timeout: u64, cwd: Option<&str>) -> Result<String> {
    smoke_run_checked_with_sandbox(command, timeout, cwd, None).await
}

async fn smoke_run_checked_with_sandbox(
    command: &str,
    timeout: u64,
    cwd: Option<&str>,
    sandbox: Option<&OsSandboxConfig>,
) -> Result<String> {
    checked(run_smoke(command, timeout, cwd, sandbox).await?)
}

fn checked(outcome: ShellOutcome) -> Result<String> {
    match outcome {
        ShellOutcome::Ok(out) => Ok(out),
        ShellOutcome::Failed(msg) => Err(anyhow::anyhow!("{}", msg)),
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

    /// A project with a key file in it, and what `bash` answers to a command there.
    async fn bash_beside_secrets(command: &str) -> Result<String> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("deploy/prod")).unwrap();
        for name in ["key.mistral", ".env", "deploy/key", "deploy/prod/server.pem"] {
            std::fs::write(dir.path().join(name), "SECRET-VALUE\n").unwrap();
        }
        for name in [".env.example", "app.py", "deploy/notes.txt"] {
            std::fs::write(dir.path().join(name), "ordinary\n").unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink("key.mistral", dir.path().join("innocent.txt")).unwrap();
        let args = HashMap::from([
            ("command".to_string(), json!(command)),
            ("cwd".to_string(), json!(dir.path().to_string_lossy())),
        ]);
        ShellTool::default().execute(args).await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_refuses_commands_that_name_secret_files() {
        for command in [
            "cat key.mistral",
            "cat ./key.mistral | base64",
            "cat 'key.mistral'",
            "cat key.'mistral'",
            "cat ke\\y.mistral",
            "head -c 5 <key.mistral",
            "dd if=key.mistral 2>/dev/null",
            "python3 -c \"print(open('key.mistral').read())\"",
            "sh -c 'cat .env'",
            "set -a; . ./.env; env",
            "cat key.*",
            "cat .e*",
            "cat *",
            "cat */key",
            "cat deploy/key",
            "cd deploy && cat key",
            "cd deploy && cd prod && cat server.pem",
            "cat innocent.txt",
            "git show HEAD:key.openai",
        ] {
            let error = match bash_beside_secrets(command).await {
                Ok(output) => panic!("`{command}` ran and printed {output:?}"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains("Access to secrets/keys is blocked"), "`{command}`: {error}");
            assert!(!error.contains("SECRET-VALUE"), "`{command}`: {error}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_still_runs_commands_that_only_look_like_they_name_secrets() {
        for command in [
            "echo add key lookup",
            "echo 'event.key self.key process.env'",
            "printf 'b\\na\\n' | sort --key=1",
            "for key in a b; do echo $key; done",
            "cat .env.example app.py",
            "cat deploy/*.txt",
            "ls -la",
            "ls deploy",
            "echo id_rsa auth.json key.openai",
        ] {
            if let Err(error) = bash_beside_secrets(command).await {
                panic!("`{command}` was refused: {error}");
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn smoke_run_refuses_commands_that_name_secret_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".env"), "SECRET-VALUE").unwrap();
        let args = HashMap::from([
            ("command".to_string(), json!("cat .env")),
            ("cwd".to_string(), json!(dir.path().to_string_lossy())),
        ]);
        let error = SmokeRunTool::default().execute(args).await.unwrap_err().to_string();
        assert!(error.contains("Access to secrets/keys is blocked"), "got: {error}");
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

    #[tokio::test]
    async fn checked_helpers_use_exit_status_not_stdout_prefixes() {
        for output in [
            "Command exited with code 1\n",
            "Command timed out after 5s\n",
            "SMOKE FAILED: test\n",
        ] {
            let cmd = format!("printf '{}'", output.replace('\n', "\\n"));
            let got = execute_command_checked(&cmd, 5, None).await.unwrap();
            assert_eq!(got, output);
            let smoke = smoke_run_checked(&cmd, 5, None).await.unwrap();
            assert!(smoke.starts_with("SMOKE OK"), "got: {smoke}");
        }

        let err = execute_command_checked("printf 'looks fine\\n'; exit 2", 5, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Command exited with code 2"));

        let err = execute_command_checked("sleep 30", 1, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Command timed out after 1s"));

        let err = smoke_run_checked("echo 'boom' >&2; exit 1", 5, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("SMOKE FAILED"));
        assert!(err.to_string().contains("boom"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn execute_command_timeout_kills_process_group_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let cwd = dir.path().to_str().unwrap();

        let result = execute_command("(sleep 1.5; touch marker) & wait", 1, Some(cwd))
            .await
            .unwrap();
        assert!(result.contains("timed out"), "got: {result}");

        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(
            !marker.exists(),
            "grandchild survived execute_command timeout and created marker"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn execute_command_timeout_kills_background_grandchild_outliving_shell() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let cwd = dir.path().to_str().unwrap();

        let result = execute_command("(sleep 1.5; touch marker) &", 1, Some(cwd))
            .await
            .unwrap();
        assert!(result.contains("timed out"), "got: {result}");

        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(
            !marker.exists(),
            "background grandchild outliving sh survived execute_command timeout"
        );
    }

    #[cfg(unix)]
    /// A stand-in for `xvfb-run -a CMD…`; `setup` runs before the command.
    #[cfg(unix)]
    fn fake_xvfb_run(dir: &std::path::Path, setup: &str) -> String {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("xvfb-run");
        std::fs::write(&path, format!("#!/bin/sh\nshift\n{setup}\nexec \"$@\"\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_str().unwrap().to_string()
    }

    #[cfg(unix)]
    const NEEDS_DISPLAY: &str = "[ -n \"$DISPLAY\" ] || { echo 'no display name and no $DISPLAY environment variable' >&2; exit 1; }";

    #[cfg(unix)]
    #[tokio::test]
    async fn smoke_run_waits_for_xvfb_run_to_start_the_program() {
        let dir = tempfile::tempdir().unwrap();
        let xvfb = fake_xvfb_run(dir.path(), "sleep 3");
        // One second is over long before xvfb-run gets to the program.
        let result = smoke_run(&format!("{xvfb} -a sh -c 'echo bad colour >&2; exit 1'"), 1, None).await.unwrap();
        assert!(result.starts_with("SMOKE FAILED") && result.contains("bad colour"), "got: {result}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn program_without_a_display_is_judged_on_a_virtual_one() {
        let dir = tempfile::tempdir().unwrap();
        let xvfb = fake_xvfb_run(dir.path(), "export DISPLAY=:99");
        for (then, verdict) in [("echo 'it'\\''s bad' >&2; exit 1", "SMOKE FAILED"), ("echo fine", "SMOKE OK"), ("sleep 30", "SMOKE OK")] {
            let command = format!("{NEEDS_DISPLAY}; {then}");
            let (ShellOutcome::Ok(out) | ShellOutcome::Failed(out)) =
                run_smoke_with(&command, 1, None, None, &xvfb).await.unwrap();
            assert!(out.starts_with(verdict), "{then}: {out}");
            assert!(out.contains("virtual display") && !out.contains("no display name and no $DISPLAY environment variable\n"), "{out}");
        }
    }

    #[tokio::test]
    async fn program_that_asks_for_input_has_started() {
        let ask = "echo 'Welcome to the tower'; read line || { echo 'Traceback (most recent call last):' >&2; \
                   echo 'EOFError: EOF when reading a line' >&2; ";
        let result = smoke_run(&format!("{ask} exit 1; }}"), 5, None).await.unwrap();
        assert!(result.starts_with("SMOKE OK") && result.contains("asked for input"), "got: {result}");
        assert_eq!(result.split_once("COMMAND\n").unwrap().1, "Welcome to the tower");

        // Something else went wrong while it dealt with the missing input.
        let result = smoke_run(&format!("{ask} echo 'NameError: name' >&2; exit 1; }}"), 5, None).await.unwrap();
        assert!(result.starts_with("SMOKE FAILED"), "got: {result}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn commands_get_no_input_and_cannot_fill_the_memory() {
        let start = std::time::Instant::now();
        assert_eq!(run_with_timeout("wc -c", 5, None, None).await.unwrap().stdout.trim_ascii(), b"0");
        assert!(start.elapsed().as_secs() < 3, "waited for input");

        let flood = run_with_timeout("yes", 1, None, None).await.unwrap();
        assert!(flood.status.is_none() && flood.stdout.len() == MAX_CAPTURED_BYTES, "{}", flood.stdout.len());
    }

    #[tokio::test]
    async fn still_running_after_an_error_is_not_a_pass() {
        // Tkinter reports an error in a callback and keeps the window open.
        let broken = "echo 'Exception in Tkinter callback' >&2; echo 'Traceback (most recent call last):' >&2; \
                      echo \"NameError: name 'dt' is not defined\" >&2; sleep 30";
        let result = smoke_run(broken, 1, None).await.unwrap();
        assert!(result.starts_with("SMOKE FAILED") && result.trim_end().ends_with("NameError: name 'dt' is not defined"), "got: {result}");

        let result = smoke_run("echo listening on port 8080; sleep 30", 1, None).await.unwrap();
        assert!(result.starts_with("SMOKE OK") && result.contains("\nlistening on port 8080"), "got: {result}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bowing_out_politely_without_a_display_is_not_a_pass() {
        let dir = tempfile::tempdir().unwrap();
        let xvfb = fake_xvfb_run(dir.path(), "export DISPLAY=:99");
        let game = "[ -n \"$DISPLAY\" ] || { echo 'This game needs a graphical display.'; exit 0; }; echo bad colour; exit 1";
        for (xvfb, verdict) in [(xvfb.as_str(), "SMOKE FAILED"), ("/nonexistent/xvfb-run", SMOKE_NOT_RUN)] {
            let error = run_smoke_with(game, 5, None, None, xvfb).await.and_then(checked).unwrap_err();
            assert!(error.to_string().starts_with(verdict), "{error}");
        }
        // Showing something is not the same as lacking a display.
        let out = run_smoke_with("echo Displaying 3 results", 5, None, None, "false").await.and_then(checked).unwrap();
        assert!(out.starts_with("SMOKE OK"), "{out}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn program_that_gets_no_display_is_not_called_broken() {
        let dir = tempfile::tempdir().unwrap();
        let no_help = fake_xvfb_run(dir.path(), "");
        for xvfb in ["/nonexistent/xvfb-run", &no_help] {
            let Err(error) = run_smoke_with(NEEDS_DISPLAY, 5, None, None, xvfb).await.and_then(checked) else {
                panic!("a program that never ran must not pass");
            };
            assert!(error.to_string().starts_with(SMOKE_NOT_RUN), "{xvfb}: {error}");
        }
    }

    #[tokio::test]
    async fn smoke_run_timeout_kills_process_group_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let cwd = dir.path().to_str().unwrap();

        let result = smoke_run("(sleep 1.5; touch marker) &", 1, Some(cwd))
            .await
            .unwrap();
        assert!(result.contains("SMOKE OK"), "got: {result}");
        assert!(result.contains("still running"), "got: {result}");

        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(
            !marker.exists(),
            "grandchild survived smoke_run timeout and created marker"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_execute_command_future_kills_process_group_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let cwd = dir.path().to_str().unwrap();

        let fut = execute_command("(sleep 1.0; touch marker) & wait", 30, Some(cwd));
        let dropped = tokio::time::timeout(Duration::from_millis(200), fut).await;
        assert!(dropped.is_err(), "expected execute_command to still be running");

        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(
            !marker.exists(),
            "grandchild survived dropped execute_command future and created marker"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_smoke_run_future_kills_process_group_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker");
        let cwd = dir.path().to_str().unwrap();

        let fut = smoke_run("(sleep 1.0; touch marker) & wait", 30, Some(cwd));
        let dropped = tokio::time::timeout(Duration::from_millis(200), fut).await;
        assert!(dropped.is_err(), "expected smoke_run to still be running");

        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(
            !marker.exists(),
            "grandchild survived dropped smoke_run future and created marker"
        );
    }

    #[tokio::test]
    async fn smoke_run_prior_crash_before_eof_error_is_failed() {
        let cases = [
            // Prior Python traceback before cleanup hits input() EOF.
            "echo 'Traceback (most recent call last):' >&2; \
             echo 'RuntimeError: boom' >&2; \
             echo 'Traceback (most recent call last):' >&2; \
             echo 'EOFError: EOF when reading a line' >&2; exit 1",
            // Background thread exception before main hits input() EOF.
            "echo 'Exception in thread Thread-1:' >&2; \
             echo 'Traceback (most recent call last):' >&2; \
             echo 'EOFError: EOF when reading a line' >&2; exit 1",
            // Panic before trailing EOFError.
            "echo \"thread 'main' panicked at src/main.rs:10\" >&2; \
             echo 'Traceback (most recent call last):' >&2; \
             echo 'EOFError: EOF when reading a line' >&2; exit 1",
        ];
        for cmd in cases {
            let result = smoke_run(cmd, 5, None).await.unwrap();
            assert!(
                result.starts_with("SMOKE FAILED"),
                "expected SMOKE FAILED for `{cmd}`, got: {result}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn smoke_run_detects_missing_display_even_after_truncation_limit() {
        let dir = tempfile::tempdir().unwrap();
        let xvfb = fake_xvfb_run(dir.path(), "export DISPLAY=:99");
        // Emit > MAX_SHELL_OUTPUT_CHARS with the display complaint buried in the middle
        // so truncate_or_offload strips it out of the truncated view.
        let cmd = "[ -n \"$DISPLAY\" ] || { \
            head -c 10000 /dev/zero | tr '\\0' 'A'; echo; \
            echo 'no display name and no $DISPLAY environment variable' >&2; \
            head -c 10000 /dev/zero | tr '\\0' 'B'; echo; \
            exit 1; }; echo ok_on_xvfb";
        let outcome = run_smoke_with(cmd, 5, None, None, &xvfb).await.unwrap();
        match outcome {
            ShellOutcome::Ok(out) => {
                assert!(out.contains("virtual display"), "got: {out}");
                assert!(out.contains("ok_on_xvfb"), "got: {out}");
            }
            ShellOutcome::Failed(out) => panic!("expected retry on virtual display to pass, got: {out}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn smoke_run_before_asking_offloads_only_once() {
        let dir = tempfile::tempdir().unwrap();
        let offloader = std::sync::Arc::new(crate::tools::offload::OutputOffloader::new(
            dir.path().to_path_buf(),
            "smoke_test",
            true,
            None,
        ));
        let cmd = "head -c 20000 /dev/zero | tr '\\0' 'X'; echo; \
                   echo 'Traceback (most recent call last):' >&2; \
                   echo 'EOFError: EOF when reading a line' >&2; exit 1";
        let result = crate::tools::offload::with_offloader(offloader, smoke_run(cmd, 5, None))
            .await
            .unwrap();
        assert!(result.starts_with("SMOKE OK") && result.contains("asked for input"), "got: {result}");

        let scratch_dir = dir.path().join(".cricket/scratch/smoke_test");
        let files: Vec<_> = std::fs::read_dir(&scratch_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(
            files.len(),
            1,
            "expected exactly 1 offload file, found {}: {:?}",
            files.len(),
            files
        );
    }
}
