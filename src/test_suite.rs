//! The project's own tests, as the verify gate runs them.
//!
//! Code that compiles or starts can still be wrong; the project's tests are the
//! strongest evidence available without asking the user. This module finds the
//! test command that covers a changed file and reads what the runner printed.
//! An exit code is not enough: `cargo test` and `go test` succeed when there is
//! nothing to test, and pytest fails when there is nothing to test.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::agent::shell_quote;

/// How long a test run may take. A run that is still going counts as a failure,
/// since a change that hangs the tests looks the same as a slow suite.
pub const TIMEOUT_SECS: u64 = 300;

/// Source files by path relative to the project root, as the harness tracks them.
pub type Sources = BTreeMap<PathBuf, String>;

/// The Python to run the project at `root` with, relative to it. A virtual
/// environment holds the project's packages, which the system Python cannot
/// import. `exists` follows links, so one whose Python is gone is passed over.
pub fn python_interpreter(root: &Path) -> &'static str {
    [".venv/bin/python", "venv/bin/python"]
        .into_iter()
        .find(|venv| root.join(venv).exists())
        .unwrap_or("python3")
}

/// A kind of test suite Cricket can find and run unaided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TestSuite {
    Cargo,
    Go,
    Python,
    Node,
    Make,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Passed,
    Failed,
    /// The runner worked but had nothing to run, which proves nothing.
    NoTests,
    /// The runner is not installed.
    RunnerMissing,
}

impl TestSuite {
    /// The suite that tests `file` (relative to `root`), if the project has one.
    pub fn covering(root: &Path, file: &Path, sources: &Sources) -> Option<TestSuite> {
        let name = file.file_name()?.to_str()?;
        let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        match (name, ext.as_str()) {
            ("Cargo.toml" | "Cargo.lock", _) | (_, "rs") => {
                root.join("Cargo.toml").is_file().then_some(TestSuite::Cargo)
            }
            ("go.mod", _) | (_, "go") => (root.join("go.mod").is_file()
                && sources.keys().any(|p| file_name(p).ends_with("_test.go")))
            .then_some(TestSuite::Go),
            (_, "py") => sources.keys().any(|p| is_python_test(p)).then_some(TestSuite::Python),
            ("package.json" | "tsconfig.json", _)
            | (_, "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx") => {
                has_npm_test_script(root).then_some(TestSuite::Node)
            }
            ("Makefile", _) | (_, "c" | "cc" | "cpp" | "cxx" | "h" | "hpp") => {
                std::fs::read_to_string(root.join("Makefile"))
                    .is_ok_and(|makefile| has_make_test_target(&makefile))
                    .then_some(TestSuite::Make)
            }
            _ => None,
        }
    }

    /// Commands that run this suite, best first. Each later one is a fallback
    /// for when the runner before it is not installed.
    pub fn commands(self, root: &Path, sources: &Sources) -> Vec<String> {
        match self {
            // --quiet keeps a passing run to a few lines, so the summary is not
            // lost when long output is truncated.
            TestSuite::Cargo => vec!["cargo test --quiet".to_string()],
            TestSuite::Go => vec!["go test ./...".to_string()],
            TestSuite::Make => vec!["make test".to_string()],
            TestSuite::Python => {
                let python = python_interpreter(root);
                // -B: Python reuses cached bytecode when size and modification
                // second both match, so a quick `-` to `+` fix would be tested
                // against the old code. It also keeps __pycache__ out of the project.
                vec![
                    format!("{python} -B -m pytest -q"),
                    unittest_discover_command(python, sources),
                ]
            }
            TestSuite::Node => {
                let runner = if root.join("pnpm-lock.yaml").exists() {
                    "pnpm test"
                } else if root.join("yarn.lock").exists() {
                    "yarn test"
                } else if root.join("bun.lock").exists() || root.join("bun.lockb").exists() {
                    "bun run test"
                } else {
                    "npm test"
                };
                // CI=1 stops runners such as Vitest and react-scripts from
                // entering watch mode, which never exits.
                let ci = if cfg!(windows) { "" } else { "CI=1 " };
                vec![format!("{ci}{runner}")]
            }
        }
    }

    /// Read a finished run. `exit_ok` is whether the command exited 0; `output`
    /// is the text the shell tool returned for it.
    pub fn judge(self, exit_ok: bool, output: &str) -> Verdict {
        let nothing_to_run = match self {
            // The summary can only be missing from output long enough to have
            // been truncated, and output that long means tests ran.
            TestSuite::Cargo => {
                exit_ok && cargo_tests_passed(output) == 0 && !output.contains("characters truncated")
            }
            TestSuite::Go => {
                exit_ok
                    && !output.lines().any(|line| line.starts_with("ok"))
                    && !output.contains("characters truncated")
            }
            TestSuite::Python => {
                (!exit_ok && output.contains("Command exited with code 5:"))
                    || (exit_ok && python_unittest_ran_zero(output))
            }
            TestSuite::Node => {
                (!exit_ok
                    && (output.contains("No tests found") || output.contains("No test files found"))
                    && !node_has_test_failure(output))
                    || (exit_ok && output.lines().any(|line| line.trim_end().ends_with(" tests 0")))
            }
            TestSuite::Make => exit_ok && make_test_target_skipped(output),
        };
        let runner_missing = !exit_ok
            && (output.contains("Command exited with code 127:")
                || output.lines().any(|line| line.trim_end().ends_with(": No module named pytest")));
        if runner_missing {
            Verdict::RunnerMissing
        } else if nothing_to_run {
            Verdict::NoTests
        } else if exit_ok {
            Verdict::Passed
        } else {
            Verdict::Failed
        }
    }
}

/// The one line of a failed run that says what went wrong. The last line, which
/// serves for compilers, is often only advice on how to rerun the tests.
pub fn failure_line(output: &str) -> String {
    let lines = || output.lines().map(str::trim).filter(|line| !line.is_empty());
    if let Some(at) = output.find("timed out after ") {
        let rest = &output[at..];
        return rest.split(" and was killed").next().unwrap_or(rest).to_string();
    }
    lines()
        .find(|line| {
            line.starts_with("test result: FAILED")
                || line.starts_with("--- FAIL:")
                || line.starts_with("FAILED (")
        })
        .or_else(|| lines().last())
        .unwrap_or("")
        .to_string()
}

/// The program `make` stopped for because this machine does not have it. `make`
/// itself exits 2 then; only its text has the shell's 127. `None` if something
/// else failed too, or if the name is a path: that file is the project's to supply.
pub fn program_missing_for_make(output: &str) -> Option<&str> {
    let mut before_error = None;
    for (at, line) in output.lines().enumerate() {
        let Some((_, code)) = line.split_once("*** [").and_then(|(_, rest)| rest.rsplit_once("] Error ")) else {
            continue;
        };
        match code.trim() {
            "127" => before_error = before_error.or(Some(at)),
            // An outer make passing on the failure of the one it started.
            "2" if before_error.is_some() => {}
            _ => return None,
        }
    }
    let name = output.lines().take(before_error?).filter_map(|line| {
        let line = line.trim_end();
        [": No such file or directory", ": command not found", ": Command not found", ": not found"]
            .iter()
            .find_map(|ending| line.strip_suffix(ending))
            .and_then(|rest| rest.rsplit(": ").next())
    }).last()?;
    (!name.is_empty() && !name.contains(['/', ' '])).then_some(name)
}

/// Whether running a Python file by path failed only because it belongs to a
/// package: it uses relative imports, or imports a module that exists in this
/// project but is not on the path. Correct code fails that way too, so the
/// failure says nothing and the tests have to decide.
pub fn is_package_import_error(output: &str, sources: &Sources) -> bool {
    if output.contains("attempted relative import with no known parent package") {
        return true;
    }
    let Some((_, rest)) = output.split_once("ModuleNotFoundError: No module named '") else {
        return false;
    };
    let module = rest.split(['\'', '.']).next().unwrap_or("");
    !module.is_empty()
        && sources.keys().any(|path| {
            path.extension().is_some_and(|e| e == "py")
                && path.with_extension("").components().any(|c| c.as_os_str() == module)
        })
}

fn file_name(path: &Path) -> &str {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("")
}

/// Whether `path` is a test file by the naming pytest and unittest share.
fn is_python_test(path: &Path) -> bool {
    let name = file_name(path);
    name.ends_with("_test.py") || (name.starts_with("test_") && name.ends_with(".py"))
}

/// Build the `unittest discover` command covering all Python test directories.
///
/// `unittest discover` only descends into subdirectories that are Python
/// packages (contain `__init__.py`). When tests live in one or more non-package
/// subdirectories (e.g. `tests/`, or sibling `api/tests/` and `cli/tests/`),
/// collapse any package subdirectories up to their enclosing discoverable root
/// and run `-s <dir>` for each distinct start directory so sibling suites are
/// never silently skipped.
fn unittest_discover_command(python: &str, sources: &Sources) -> String {
    let raw_dirs: Vec<&Path> = sources
        .keys()
        .filter(|p| is_python_test(p))
        .filter_map(|p| p.parent())
        .collect();

    if raw_dirs.is_empty() || raw_dirs.iter().any(|d| d.as_os_str().is_empty()) {
        return format!("{python} -B -m unittest discover");
    }

    let mut start_dirs: BTreeSet<&Path> = BTreeSet::new();
    for dir in raw_dirs {
        let mut cur = dir;
        while !cur.as_os_str().is_empty() && sources.contains_key(&cur.join("__init__.py")) {
            cur = cur.parent().unwrap_or_else(|| Path::new(""));
        }
        start_dirs.insert(cur);
    }

    start_dirs
        .into_iter()
        .map(|dir| {
            if dir.as_os_str().is_empty() {
                format!("{python} -B -m unittest discover")
            } else {
                format!(
                    "{python} -B -m unittest discover -s {}",
                    shell_quote(&dir.to_string_lossy())
                )
            }
        })
        .collect::<Vec<_>>()
        .join(" && ")
}

/// Whether package.json has a `test` script other than npm's failing placeholder.
fn has_npm_test_script(root: &Path) -> bool {
    std::fs::read_to_string(root.join("package.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|json| json["scripts"]["test"].as_str().map(str::to_string))
        .is_some_and(|script| !script.trim().is_empty() && !script.contains("no test specified"))
}

/// Whether a Makefile defines a `test` target (not a variable of that name).
fn has_make_test_target(makefile: &str) -> bool {
    makefile
        .lines()
        .filter(|line| !line.starts_with(['\t', ' ', '#']))
        .filter_map(|line| line.split_once(':'))
        .any(|(targets, rest)| {
            !rest.starts_with('=') && targets.split_whitespace().any(|target| target == "test")
        })
}

/// Total of the "N passed" counts; cargo prints one summary per test binary.
fn cargo_tests_passed(output: &str) -> usize {
    output
        .lines()
        .filter_map(|line| line.trim().strip_prefix("test result: ok. "))
        .filter_map(|rest| rest.split(' ').next()?.parse::<usize>().ok())
        .sum()
}

/// Whether Python `unittest` output reported running zero tests in total across
/// all `Ran <N> test(s)` summary lines.
fn python_unittest_ran_zero(output: &str) -> bool {
    if output.contains("characters truncated") {
        return false;
    }
    let mut saw_summary = false;
    let mut total: usize = 0;
    for line in output.lines() {
        let Some(rest) = line.strip_prefix("Ran ") else {
            continue;
        };
        let Some((count_str, after)) = rest.split_once(' ') else {
            continue;
        };
        let unit = after.split_whitespace().next().unwrap_or("");
        if matches!(unit, "test" | "tests") {
            if let Ok(count) = count_str.parse::<usize>() {
                saw_summary = true;
                total = total.saturating_add(count);
            }
        }
    }
    saw_summary && total == 0
}

/// Whether Node test runner output contains explicit failure indicators
/// (preventing a failing test that mentions "No tests found" from looking like `NoTests`).
fn node_has_test_failure(output: &str) -> bool {
    if output.contains("AssertionError") {
        return true;
    }
    for line in output.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("FAIL ") || trimmed.starts_with("FAIL\t") {
            return true;
        }
        if let Some(rest) = trimmed.strip_prefix("# fail ") {
            if rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n > 0)
            {
                return true;
            }
        }
        let mut prev_num: Option<usize> = None;
        for token in trimmed.split_whitespace() {
            let clean = token.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if clean == "failed" && prev_num.is_some_and(|n| n > 0) {
                return true;
            }
            prev_num = clean.parse::<usize>().ok();
        }
    }
    false
}

/// Whether `make test` reported that the `test` target itself had nothing to do
/// or was already up to date (ignoring prerequisites like `'all'` or `'build'`).
fn make_test_target_skipped(output: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "Nothing to be done for 'test'",
        "Nothing to be done for `test'",
        "Nothing to be done for \u{2018}test\u{2019}",
        "'test' is up to date",
        "`test' is up to date",
        "\u{2018}test\u{2019} is up to date",
    ];
    PATTERNS.iter().any(|pat| output.contains(pat))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sources(paths: &[&str]) -> Sources {
        paths.iter().map(|p| (PathBuf::from(p), String::new())).collect()
    }

    fn covering(root: &Path, file: &str, all: &[&str]) -> Option<TestSuite> {
        TestSuite::covering(root, Path::new(file), &sources(all))
    }

    #[test]
    fn finds_the_suite_that_covers_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // Nothing to find in an empty project.
        for file in ["src/lib.rs", "main.go", "app.py", "app.ts", "main.c", "run.sh"] {
            assert_eq!(covering(root, file, &[file]), None, "{file}");
        }

        for (name, text) in [
            ("Cargo.toml", "[package]"),
            ("go.mod", "module x"),
            ("package.json", r#"{"scripts":{"test":"vitest"}}"#),
            ("Makefile", "all:\n\tcc main.c\n\ntest: all\n\t./main --self-test\n"),
        ] {
            std::fs::write(root.join(name), text).unwrap();
        }
        assert_eq!(covering(root, "src/lib.rs", &[]), Some(TestSuite::Cargo));
        assert_eq!(covering(root, "crates/a/Cargo.toml", &[]), Some(TestSuite::Cargo));
        assert_eq!(covering(root, "x.go", &["x.go"]), None, "no _test.go files");
        assert_eq!(covering(root, "x.go", &["x.go", "pkg/x_test.go"]), Some(TestSuite::Go));
        assert_eq!(covering(root, "app.py", &["app.py", "latest.py", "contest.py"]), None);
        assert_eq!(covering(root, "app.py", &["tests/test_app.py"]), Some(TestSuite::Python));
        assert_eq!(covering(root, "app.py", &["app_test.py"]), Some(TestSuite::Python));
        assert_eq!(covering(root, "src/app.tsx", &[]), Some(TestSuite::Node));
        assert_eq!(covering(root, "main.c", &[]), Some(TestSuite::Make));
        assert_eq!(covering(root, "run.sh", &[]), None);
    }

    #[test]
    fn ignores_placeholder_scripts_and_lookalike_make_lines() {
        let dir = tempfile::tempdir().unwrap();
        for script in [
            r#"{"scripts":{"test":"echo \"Error: no test specified\" && exit 1"}}"#,
            r#"{"scripts":{"build":"tsc"}}"#,
            "not json",
        ] {
            std::fs::write(dir.path().join("package.json"), script).unwrap();
            assert_eq!(covering(dir.path(), "app.js", &[]), None, "{script}");
        }
        assert!(has_make_test_target("check test: all\n"));
        for text in [".PHONY: test\n", "test := 1\n", "tests: all\n", "all:\n\ttest: x\n", "# test: x\n"] {
            assert!(!has_make_test_target(text), "{text:?}");
        }
    }

    #[test]
    fn picks_commands_for_the_project_layout() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let python = |all: &[&str]| TestSuite::Python.commands(root, &sources(all));
        assert_eq!(
            python(&["test_a.py", "tests/test_b.py"]),
            ["python3 -B -m pytest -q", "python3 -B -m unittest discover"]
        );
        assert_eq!(python(&["a.py", "tests/test_b.py"])[1], "python3 -B -m unittest discover -s 'tests'");
        // Sibling non-package test directories are all discovered rather than silently skipping later dirs.
        assert_eq!(
            python(&["api/tests/test_api.py", "cli/tests/test_cli.py"])[1],
            "python3 -B -m unittest discover -s 'api/tests' && python3 -B -m unittest discover -s 'cli/tests'"
        );
        // Nested package test subdirectories collapse to their shared enclosing start dir.
        assert_eq!(
            python(&[
                "tests/unit/__init__.py",
                "tests/unit/test_a.py",
                "tests/integration/__init__.py",
                "tests/integration/test_b.py",
            ])[1],
            "python3 -B -m unittest discover -s 'tests'"
        );
        // Full package trees under the project root discover from root so relative imports work.
        assert_eq!(
            python(&[
                "api/__init__.py",
                "api/tests/__init__.py",
                "api/tests/test_api.py",
                "cli/__init__.py",
                "cli/tests/__init__.py",
                "cli/tests/test_cli.py",
            ])[1],
            "python3 -B -m unittest discover"
        );
        // A directory name from the repository must not reach the shell unquoted.
        assert_eq!(
            python(&["a; touch pwned/test_b.py"])[1],
            "python3 -B -m unittest discover -s 'a; touch pwned'"
        );
        std::fs::create_dir_all(root.join(".venv/bin")).unwrap();
        std::fs::write(root.join(".venv/bin/python"), "").unwrap();
        assert_eq!(python(&["test_a.py"])[0], ".venv/bin/python -B -m pytest -q");

        assert!(TestSuite::Node.commands(root, &sources(&[]))[0].ends_with("npm test"));
        std::fs::write(root.join("pnpm-lock.yaml"), "").unwrap();
        assert!(TestSuite::Node.commands(root, &sources(&[]))[0].ends_with("pnpm test"));
    }

    /// What GNU make prints when a recipe's program cannot be found.
    #[test]
    fn names_the_program_make_could_not_find() {
        let cases = [
            ("unitlint x\nmake: unitlint: No such file or directory\nmake: *** [Makefile:4: lint] Error 127", Some("unitlint")),
            ("make: unitlint: Command not found\nmake: *** [lint] Error 127", Some("unitlint")),
            ("/bin/sh: line 1: unitlint: command not found\nmake: *** [Makefile:4: lint] Error 127", Some("unitlint")),
            ("/bin/sh: 1: unitlint: not found\nmake: *** [Makefile:4: lint] Error 127", Some("unitlint")),
            // From a make started by make, which reports its own failure as 2.
            ("make[1]: unitlint: No such file or directory\nmake[1]: *** [Makefile:2: lint] Error 127\n\
              make[1]: Leaving directory '/x'\nmake: *** [Makefile:8: all] Error 2", Some("unitlint")),
            // An ignored failure earlier on is not what stopped it.
            ("make: optional: No such file or directory\nmake: [Makefile:2: a] Error 127 (ignored)\n\
              make: unitlint: No such file or directory\nmake: *** [Makefile:4: lint] Error 127", Some("unitlint")),
            // A script of the project's own is the project's to supply.
            ("make: ./gen.sh: No such file or directory\nmake: *** [Makefile:6: gen] Error 127", None),
            // The code is broken as well, so there is something to fix.
            ("make: unitlint: No such file or directory\nmake: *** [Makefile:4: lint] Error 127\n\
              a.c:1:1: error: unknown type name 'x'\nmake: *** [Makefile:7: a.o] Error 1", None),
            // A test that reports a missing program itself has failed.
            ("sh: jq: command not found\nmake: *** [test] Error 1", None),
            ("cat: data: No such file or directory\nmake: *** [Makefile:2: all] Error 1", None),
            ("make: *** No rule to make target 'x'.  Stop.", None),
        ];
        for (output, program) in cases {
            assert_eq!(program_missing_for_make(output), program, "{output}");
        }
    }

    /// Outputs below are what the runners print, behind the shell tool's banner.
    #[test]
    fn judges_real_runner_output() {
        use TestSuite::*;
        use Verdict::*;
        let failed = |code: u32, text: &str| {
            format!("Error: Failed to execute tool 'bash': Command exited with code {code}:\n{text}")
        };
        let cases = [
            (Cargo, true, "running 2 tests\n..\ntest result: ok. 2 passed; 0 failed; 0 ignored\n\nrunning 0 tests\n\ntest result: ok. 0 passed; 0 failed\n".to_string(), Passed),
            (Cargo, true, "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored\n".to_string(), NoTests),
            (Cargo, true, "....\n\n... [900 characters truncated to save tokens] ...\n\ntest result: ok. 0 passed; 0 failed\n".to_string(), Passed),
            (Cargo, false, failed(101, "test result: FAILED. 0 passed; 1 failed\n\nerror: test failed, to rerun pass `--lib`"), Failed),
            (Cargo, false, failed(127, "sh: cargo: command not found"), RunnerMissing),
            (Go, true, "?   \tx/cmd\t[no test files]\nok  \tx\t0.003s\n".to_string(), Passed),
            (Go, true, "?   \tx\t[no test files]\n".to_string(), NoTests),
            (Go, false, failed(1, "--- FAIL: TestAdd (0.00s)\n    x_test.go:3: bad\nFAIL\nFAIL\tx\t0.003s\nFAIL"), Failed),
            (Python, true, ".    [100%]\n1 passed in 0.01s\n".to_string(), Passed),
            (Python, false, failed(1, "FAILED test_calc.py::test_add - assert -1 == 5\n1 failed in 0.01s"), Failed),
            (Python, false, failed(5, "\nno tests ran in 0.00s"), NoTests),
            (Python, false, failed(5, "Ran 0 tests in 0.000s\n\nNO TESTS RAN"), NoTests),
            (Python, true, "Ran 0 tests in 0.000s\n\nOK\n".to_string(), NoTests),
            (Python, false, failed(1, "/usr/bin/python3: No module named pytest"), RunnerMissing),
            // A test file importing pytest under unittest is a real failure.
            (Python, false, failed(1, "ModuleNotFoundError: No module named 'pytest'"), Failed),
            (Node, true, "# tests 3\n# pass 3\n# fail 0\n".to_string(), Passed),
            (Node, true, "# tests 0\n# pass 0\n".to_string(), NoTests),
            (Node, false, failed(1, "No tests found, exiting with code 1"), NoTests),
            (Node, false, failed(127, "sh: vitest: not found"), RunnerMissing),
            (Node, false, failed(1, "# pass 0\n# fail 1"), Failed),
            (Make, true, "./main --self-test\nall good\n".to_string(), Passed),
            (Make, true, "make: Nothing to be done for 'test'.\n".to_string(), NoTests),
            (Make, true, "make: Nothing to be done for `test'.\n".to_string(), NoTests),
            (Make, true, "make: 'test' is up to date.\n".to_string(), NoTests),
            (Make, true, "make: `test' is up to date.\n".to_string(), NoTests),
            // Prerequisite up-to-date messages must NOT be mistaken for a no-op `test` target.
            (Make, true, "make: 'all' is up to date.\n./main --self-test\nok\n".to_string(), Passed),
            (Make, true, "make[1]: Nothing to be done for 'build'.\n./main --self-test\nok\n".to_string(), Passed),
            // A test that itself reports a missing command is still a failure.
            (Make, false, failed(2, "sh: jq: command not found\nmake: *** [test] Error 1"), Failed),
            // Chained Python unittest runs where one suite has 0 tests and another runs >0 tests.
            (Python, true, "Ran 0 tests in 0.000s\n\nOK\n.\n----------------------------------------------------------------------\nRan 2 tests in 0.001s\n\nOK\n".to_string(), Passed),
            (Python, true, "Ran 0 tests in 0.000s\n\nOK\nRan 0 tests in 0.000s\n\nOK\n".to_string(), NoTests),
            (Python, true, "Ran 0 tests in 0.000s\n... [500 characters truncated to save tokens] ...\nOK\n".to_string(), Passed),
            (Python, true, "Ran 1 test in 0.001s\n\nOK\n".to_string(), Passed),
            (Python, true, "test printed: Ran 0 tests\nRan 1 test in 0.001s\n\nOK\n".to_string(), Passed),
            // Node failures whose output mentions "No tests found" must stay Failed.
            (Node, false, failed(1, "FAIL src/cli.test.ts\n  expected 'No tests found' to equal 'ok'\nTests: 1 failed, 1 total"), Failed),
            (Node, false, failed(1, "No test files found\n# fail 1\n# pass 0"), Failed),
            (Node, false, failed(1, "AssertionError: expected output to not contain 'No tests found'"), Failed),
            (Node, false, failed(1, "Tests: 2 failed, 3 passed\nNo tests found in fixture"), Failed),
            // Genuine Node NoTests still classified as NoTests.
            (Node, false, failed(1, "No test files found, exiting with code 1\n# fail 0"), NoTests),
        ];
        for (suite, exit_ok, output, want) in cases {
            assert_eq!(suite.judge(exit_ok, &output), want, "{suite:?}: {output}");
        }
    }

    #[test]
    fn failure_line_names_the_failure() {
        for (output, want) in [
            ("test result: FAILED. 0 passed; 1 failed\n\nerror: test failed, to rerun pass `--lib`", "test result: FAILED. 0 passed; 1 failed"),
            ("--- FAIL: TestAdd (0.00s)\n    x_test.go:3: bad\nFAIL", "--- FAIL: TestAdd (0.00s)"),
            ("Ran 1 test in 0.001s\n\nFAILED (failures=1)\n", "FAILED (failures=1)"),
            ("FAILED test_calc.py::test_add - assert -1 == 5\n1 failed in 0.01s\n", "1 failed in 0.01s"),
            ("Error: Command timed out after 300s and was killed: cargo test\n(Increase the timeout.)", "timed out after 300s"),
            ("", ""),
        ] {
            assert_eq!(failure_line(output), want);
        }
    }

    #[test]
    fn package_import_errors_are_told_from_real_ones() {
        let project = sources(&["src/mypkg/__init__.py", "src/mypkg/util.py", "helpers.py"]);
        for output in [
            "ImportError: attempted relative import with no known parent package",
            "ModuleNotFoundError: No module named 'mypkg'",
            "ModuleNotFoundError: No module named 'mypkg.util'",
            "ModuleNotFoundError: No module named 'helpers'",
        ] {
            assert!(is_package_import_error(output, &project), "{output}");
        }
        for output in [
            "ModuleNotFoundError: No module named 'reqeusts'",
            "ImportError: cannot import name 'x' from 'mypkg'",
            "SyntaxError: invalid syntax",
        ] {
            assert!(!is_package_import_error(output, &project), "{output}");
        }
    }
}
