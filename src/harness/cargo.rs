//! Cargo backend for the build/test harness.
//!
//! Runs cargo in two phases — a JSON-diagnostics compile pass and a text-parsed
//! test pass — plus an optional best-effort miri pass. Unlike the shell tool's
//! `execute_command`, `run_cargo` keeps stdout, stderr, and the exit status
//! distinct, which the diagnostic and test parsers depend on.

use async_trait::async_trait;
use regex::Regex;
use serde_json::Value;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tokio::time::timeout;

use super::{
    Backend, Diagnostic, HarnessOptions, HarnessResult, RuntimeSignal, SignalSource, TestResult,
};

/// Raw, stream-separated output of one cargo invocation.
struct RawOutput {
    stdout: String,
    stderr: String,
    code: Option<i32>,
}

pub struct CargoBackend;

#[async_trait]
impl Backend for CargoBackend {
    async fn run(&self, root: &Path, opts: &HarnessOptions) -> HarnessResult {
        let mut result = HarnessResult {
            compiled: false,
            toolchain: "cargo+stable".to_string(),
            ..Default::default()
        };

        // Phase A — compile (test targets included) with machine-readable JSON.
        let mut compile_args = vec![
            "test".to_string(),
            "--no-run".to_string(),
            "--message-format=json".to_string(),
            "--quiet".to_string(),
        ];
        if let Some(pkg) = &opts.package {
            compile_args.push("--package".to_string());
            compile_args.push(pkg.clone());
        }

        let raw = match run_cargo(root, &compile_args, opts.timeout_secs).await {
            Ok(r) => r,
            Err(e) => {
                result.harness_errors.push(e);
                return result;
            }
        };

        let (build_finished, diagnostics) = parse_compile_stream(&raw.stdout);
        let error_count = diagnostics.iter().filter(|d| d.level == "error").count();
        result.compiled = match build_finished {
            Some(b) => b,
            None => raw.code == Some(0) && error_count == 0,
        };
        result.diagnostics = diagnostics;

        // A non-compile failure with no diagnostics and no JSON terminator means
        // cargo bailed for another reason (e.g. a malformed manifest) — surface it.
        if !result.compiled && result.diagnostics.is_empty() && build_finished.is_none() {
            let snippet = raw.stderr.trim();
            if !snippet.is_empty() {
                result
                    .harness_errors
                    .push(truncate(snippet, 2000).to_string());
            }
        }

        // Phase B — run the tests, but only if compilation succeeded. Note: no
        // `--quiet` here — it would switch libtest to terse dot output and hide
        // the per-test "test NAME ... ok" lines the parser depends on.
        if result.compiled {
            let mut test_args = vec!["test".to_string()];
            if let Some(pkg) = &opts.package {
                test_args.push("--package".to_string());
                test_args.push(pkg.clone());
            }
            if let Some(filter) = &opts.test_filter {
                test_args.push(filter.clone());
            }
            test_args.push("--".to_string());
            test_args.push("--test-threads=1".to_string());

            match run_cargo(root, &test_args, opts.timeout_secs).await {
                Ok(r) => result.test_results = parse_test_output(&r.stdout),
                Err(e) => result.harness_errors.push(e),
            }
        }

        // Phase C — optional, best-effort miri. Findings land in runtime_signals.
        if opts.run_miri {
            if probe_miri(root).await {
                let miri_args = vec![
                    "+nightly".to_string(),
                    "miri".to_string(),
                    "test".to_string(),
                    "--quiet".to_string(),
                ];
                match run_cargo(root, &miri_args, opts.timeout_secs).await {
                    Ok(r) => result.runtime_signals.extend(parse_miri_output(&r.stderr)),
                    Err(e) => result.harness_errors.push(format!("miri run failed: {}", e)),
                }
            } else {
                result.harness_errors.push(
                    "miri requested but `cargo +nightly miri` is unavailable; skipped".to_string(),
                );
            }
        }

        finalize_summary(&mut result);
        result
    }
}

/// Run cargo with the given args, keeping stdout/stderr/status distinct. Returns
/// `Err` only for harness-level failures (cargo absent, spawn error, timeout).
async fn run_cargo(root: &Path, args: &[String], timeout_secs: u64) -> Result<RawOutput, String> {
    let mut cmd = Command::new("cargo");
    cmd.args(args)
        .current_dir(root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Kill the child if the future is dropped (e.g. on timeout).
        .kill_on_drop(true);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(format!("cargo not available (failed to spawn): {}", e)),
    };

    match timeout(Duration::from_secs(timeout_secs), child.wait_with_output()).await {
        Ok(Ok(output)) => Ok(RawOutput {
            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
            code: output.status.code(),
        }),
        Ok(Err(e)) => Err(format!("failed to run cargo: {}", e)),
        Err(_) => Err(format!("cargo timed out after {} seconds", timeout_secs)),
    }
}

/// Probe whether `cargo +nightly miri` is installed (short timeout).
async fn probe_miri(root: &Path) -> bool {
    let args = vec![
        "+nightly".to_string(),
        "miri".to_string(),
        "--version".to_string(),
    ];
    matches!(run_cargo(root, &args, 30).await, Ok(r) if r.code == Some(0))
}

/// Parse cargo's newline-delimited JSON stream into a `(build_finished, diagnostics)`
/// pair. Non-JSON lines are skipped. Only error/warning diagnostics are retained.
fn parse_compile_stream(stdout: &str) -> (Option<bool>, Vec<Diagnostic>) {
    let mut diagnostics = Vec::new();
    let mut build_finished = None;
    // Cargo compiles the lib both as a lib target and a test target, so the same
    // diagnostic is emitted once per target — dedup on its identifying fields.
    let mut seen = std::collections::HashSet::new();

    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        match v.get("reason").and_then(|r| r.as_str()) {
            Some("compiler-message") => {
                if let Some(msg) = v.get("message") {
                    if let Some(d) = diagnostic_from_message(msg) {
                        let key = format!(
                            "{:?}|{:?}|{:?}|{}|{:?}|{}",
                            d.file, d.line, d.column, d.level, d.code, d.message
                        );
                        if seen.insert(key) {
                            diagnostics.push(d);
                        }
                    }
                }
            }
            Some("build-finished") => {
                build_finished = v.get("success").and_then(|s| s.as_bool());
            }
            _ => {}
        }
    }

    (build_finished, diagnostics)
}

/// Convert one rustc `message` object into a [`Diagnostic`], or `None` if it is
/// not an error/warning or is a redundant rustc summary line.
fn diagnostic_from_message(msg: &Value) -> Option<Diagnostic> {
    let level = msg.get("level").and_then(|l| l.as_str()).unwrap_or("");
    if level != "error" && level != "warning" {
        return None;
    }

    let message = msg
        .get("message")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();

    let spans = msg.get("spans").and_then(|s| s.as_array());
    let has_spans = spans.map(|s| !s.is_empty()).unwrap_or(false);

    // Drop rustc's roll-up lines ("aborting due to N previous errors", "N
    // warnings emitted") so they don't double-count against real diagnostics.
    if is_summary_line(&message, has_spans) {
        return None;
    }

    let code = msg
        .get("code")
        .and_then(|c| c.get("code"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string());

    let rendered = msg
        .get("rendered")
        .and_then(|r| r.as_str())
        .map(|s| s.to_string());

    let (file, line, column) = spans
        .and_then(|arr| {
            arr.iter()
                .find(|s| {
                    s.get("is_primary")
                        .and_then(|b| b.as_bool())
                        .unwrap_or(false)
                })
                .or_else(|| arr.first())
        })
        .map(|s| {
            (
                s.get("file_name")
                    .and_then(|f| f.as_str())
                    .map(|x| x.to_string()),
                s.get("line_start").and_then(|l| l.as_u64()).map(|x| x as u32),
                s.get("column_start")
                    .and_then(|c| c.as_u64())
                    .map(|x| x as u32),
            )
        })
        .unwrap_or((None, None, None));

    Some(Diagnostic {
        file,
        line,
        column,
        level: level.to_string(),
        message,
        code,
        rendered,
    })
}

/// True for rustc's spanless roll-up summary lines.
fn is_summary_line(message: &str, has_spans: bool) -> bool {
    if has_spans {
        return false;
    }
    message.starts_with("aborting due to")
        || message.ends_with("warning emitted")
        || message.ends_with("warnings emitted")
        || message.contains("previous error")
}

/// Parse libtest's textual output (stable Rust has no JSON test format) into a
/// list of [`TestResult`]s, handling multiple test binaries and capturing the
/// failure block for each failed test.
fn parse_test_output(stdout: &str) -> Vec<TestResult> {
    let lines: Vec<&str> = stdout.lines().collect();
    let test_re = Regex::new(r"^test (?P<name>.+?) \.\.\. (?P<status>ok|FAILED|ignored)\b").unwrap();

    let mut results: Vec<TestResult> = Vec::new();
    for line in &lines {
        let l = line.trim_end();
        if l.starts_with("test result:") {
            continue;
        }
        if let Some(caps) = test_re.captures(l) {
            let status = caps.name("status").unwrap().as_str();
            results.push(TestResult {
                name: caps.name("name").unwrap().as_str().to_string(),
                passed: status == "ok",
                ignored: status == "ignored",
                message: None,
            });
        }
    }

    // Attach each failure block. libtest prints a blank line right after the
    // `---- <name> stdout ----` header, so capture everything up to the next
    // section boundary (another stdout header, the trailing `failures:` name
    // list, or the `test result:` summary), then trim surrounding blanks.
    let is_boundary = |t: &str| {
        (t.starts_with("---- ") && t.ends_with(" stdout ----"))
            || t == "failures:"
            || t.starts_with("test result:")
    };

    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(name) = trimmed
            .strip_prefix("---- ")
            .and_then(|r| r.strip_suffix(" stdout ----"))
        {
            let mut block: Vec<&str> = Vec::new();
            let mut j = i + 1;
            while j < lines.len() && !is_boundary(lines[j].trim()) {
                block.push(lines[j]);
                j += 1;
            }
            while block.first().map(|l| l.trim().is_empty()).unwrap_or(false) {
                block.remove(0);
            }
            while block.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
                block.pop();
            }
            if !block.is_empty() {
                if let Some(tr) = results.iter_mut().find(|t| t.name == name && !t.passed) {
                    tr.message = Some(block.join("\n"));
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }

    results
}

/// Parse miri's stderr for `error: Undefined Behavior:` blocks into runtime signals.
fn parse_miri_output(stderr: &str) -> Vec<RuntimeSignal> {
    let lines: Vec<&str> = stderr.lines().collect();
    let mut signals = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("error: Undefined Behavior:") {
            let message = rest.trim().to_string();
            // Look for a nearby `--> file:line:col` source pointer.
            let (mut file, mut lineno) = (None, None);
            for look in lines.iter().skip(idx + 1).take(8) {
                if let Some(loc) = look.trim().strip_prefix("--> ") {
                    let parts: Vec<&str> = loc.rsplitn(3, ':').collect();
                    if parts.len() == 3 {
                        file = Some(parts[2].to_string());
                        lineno = parts[1].parse::<u32>().ok();
                    }
                    break;
                }
            }
            signals.push(RuntimeSignal {
                source: SignalSource::Miri,
                kind: "undefined-behavior".to_string(),
                message,
                file,
                line: lineno,
                rendered: None,
            });
        }
    }

    signals
}

/// Roll up counts from diagnostics and test results.
fn finalize_summary(result: &mut HarnessResult) {
    result.summary.errors = result.diagnostics.iter().filter(|d| d.level == "error").count();
    result.summary.warnings = result
        .diagnostics
        .iter()
        .filter(|d| d.level == "warning")
        .count();
    result.summary.passed = result
        .test_results
        .iter()
        .filter(|t| t.passed && !t.ignored)
        .count();
    result.summary.failed = result
        .test_results
        .iter()
        .filter(|t| !t.passed && !t.ignored)
        .count();
    result.summary.ignored = result.test_results.iter().filter(|t| t.ignored).count();
}

/// Truncate a string to at most `max` bytes on a char boundary, appending `…`.
fn truncate(s: &str, max: usize) -> std::borrow::Cow<'_, str> {
    if s.len() <= max {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    std::borrow::Cow::Owned(format!("{}…", &s[..end]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compiler_message_into_diagnostic() {
        let line = r#"{"reason":"compiler-message","message":{"level":"error","message":"mismatched types","code":{"code":"E0308"},"rendered":"error[E0308]: mismatched types\n --> src/x.rs:3:5","spans":[{"file_name":"src/x.rs","line_start":3,"column_start":5,"is_primary":true}]}}"#;
        let (finished, diags) = parse_compile_stream(line);
        assert!(finished.is_none());
        assert_eq!(diags.len(), 1);
        let d = &diags[0];
        assert_eq!(d.level, "error");
        assert_eq!(d.code.as_deref(), Some("E0308"));
        assert_eq!(d.file.as_deref(), Some("src/x.rs"));
        assert_eq!(d.line, Some(3));
        assert_eq!(d.column, Some(5));
        assert!(d.rendered.as_deref().unwrap().contains("E0308"));
    }

    #[test]
    fn dedups_identical_diagnostics_across_targets() {
        // The same diagnostic emitted for the lib and test targets collapses to one.
        let dup = r#"{"reason":"compiler-message","message":{"level":"error","message":"mismatched types","code":{"code":"E0308"},"spans":[{"file_name":"src/lib.rs","line_start":1,"column_start":23,"is_primary":true}]}}"#;
        let stream = format!("{}\n{}", dup, dup);
        let (_finished, diags) = parse_compile_stream(&stream);
        assert_eq!(diags.len(), 1, "identical diagnostics must be deduped");
    }

    #[test]
    fn parses_build_finished_success() {
        let line = r#"{"reason":"build-finished","success":true}"#;
        let (finished, diags) = parse_compile_stream(line);
        assert_eq!(finished, Some(true));
        assert!(diags.is_empty());
    }

    #[test]
    fn skips_non_json_and_summary_lines() {
        let stream = concat!(
            "Compiling foo v0.1.0\n",
            r#"{"reason":"compiler-message","message":{"level":"error","message":"aborting due to 1 previous error","spans":[]}}"#,
            "\n",
            r#"{"reason":"build-finished","success":false}"#,
        );
        let (finished, diags) = parse_compile_stream(stream);
        assert_eq!(finished, Some(false));
        assert!(diags.is_empty(), "rustc roll-up line must be dropped");
    }

    #[test]
    fn parses_libtest_textual_output() {
        let out = concat!(
            "running 3 tests\n",
            "test tests::alpha ... ok\n",
            "test tests::beta ... FAILED\n",
            "test tests::gamma ... ignored\n",
            "\n",
            "failures:\n",
            "\n",
            "---- tests::beta stdout ----\n",
            "\n",
            "thread 'tests::beta' panicked at src/lib.rs:10:5:\n",
            "assertion `left == right` failed\n",
            "\n",
            "\n",
            "failures:\n",
            "    tests::beta\n",
            "\n",
            "test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out\n",
        );
        let tests = parse_test_output(out);
        assert_eq!(tests.len(), 3);

        let beta = tests.iter().find(|t| t.name == "tests::beta").unwrap();
        assert!(!beta.passed && !beta.ignored);
        assert!(beta.message.as_deref().unwrap().contains("panicked"));

        let gamma = tests.iter().find(|t| t.name == "tests::gamma").unwrap();
        assert!(gamma.ignored);

        let alpha = tests.iter().find(|t| t.name == "tests::alpha").unwrap();
        assert!(alpha.passed);
    }

    #[test]
    fn parses_miri_undefined_behavior() {
        let stderr = concat!(
            "error: Undefined Behavior: out-of-bounds pointer use\n",
            "  --> src/lib.rs:42:9\n",
            "   |\n",
        );
        let signals = parse_miri_output(stderr);
        assert_eq!(signals.len(), 1);
        assert_eq!(signals[0].source, SignalSource::Miri);
        assert!(signals[0].message.contains("out-of-bounds"));
        assert_eq!(signals[0].file.as_deref(), Some("src/lib.rs"));
        assert_eq!(signals[0].line, Some(42));
    }

    /// Spin up a throwaway crate with a type error and confirm the harness reports
    /// `compiled = false` with a real diagnostic. Skips if cargo is unavailable.
    #[tokio::test]
    async fn temp_crate_with_error_reports_not_compiled() {
        let Some(dir) = make_temp_crate(
            "harness_err",
            "pub fn f() -> i32 { \"not an int\" }\n",
        ) else {
            return; // cargo not present; nothing to assert
        };

        let result = super::super::Harness::new(dir.clone()).run().await;
        let _ = std::fs::remove_dir_all(&dir);

        // If cargo could not run at all, skip rather than fail.
        if !result.harness_errors.is_empty() && result.diagnostics.is_empty() {
            return;
        }
        assert!(!result.compiled, "a type error must report compiled = false");
        assert!(
            result.diagnostics.iter().any(|d| d.level == "error"),
            "expected at least one error diagnostic, got {:?}",
            result.diagnostics
        );
        assert!(result.summary.errors >= 1);
    }

    /// A crate that compiles and has a passing test reports `compiled = true` and
    /// one passing test. Skips if cargo is unavailable.
    #[tokio::test]
    async fn temp_crate_passing_reports_tests() {
        let Some(dir) = make_temp_crate(
            "harness_ok",
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n\
             #[cfg(test)]\nmod tests {\n  #[test]\n  fn works() { assert_eq!(super::add(2, 2), 4); }\n}\n",
        ) else {
            return;
        };

        let result = super::super::Harness::new(dir.clone()).run().await;
        let _ = std::fs::remove_dir_all(&dir);

        if !result.compiled && !result.harness_errors.is_empty() {
            return; // cargo unavailable / sandbox without registry — skip
        }
        assert!(result.compiled, "valid crate must compile: {:?}", result.harness_errors);
        assert!(
            result.test_results.iter().any(|t| t.passed),
            "expected a passing test, got {:?}",
            result.test_results
        );
    }

    /// Create a minimal library crate in a unique temp dir, returning its path,
    /// or `None` if cargo is not on PATH.
    fn make_temp_crate(tag: &str, lib_rs: &str) -> Option<std::path::PathBuf> {
        if std::process::Command::new("cargo")
            .arg("--version")
            .output()
            .is_err()
        {
            return None;
        }
        let dir = std::env::temp_dir().join(format!("cricket_{}_{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).ok()?;
        std::fs::write(
            dir.join("Cargo.toml"),
            format!(
                "[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n",
                tag
            ),
        )
        .ok()?;
        std::fs::write(dir.join("src").join("lib.rs"), lib_rs).ok()?;
        Some(dir)
    }
}
