//! Closed-loop build/run/test harness (spec T1).
//!
//! Compiles and tests a project and returns a *structured* result so the
//! reasoning layer (the ReAct loop, and the future verifier/reflexion stages)
//! can ground against the real compiler instead of the model's own judgment.
//!
//! The schema is deliberately forward-compatible: compile-time `diagnostics`
//! are kept strictly distinct from `runtime_signals` (sanitizer/miri/panic
//! findings), and `SignalSource` has an `Other` escape hatch so additional
//! backends (C/C++ sanitizers) can be added without breaking the format.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub mod cargo;

use cargo::CargoBackend;

/// Structured outcome of a build/test run — the deterministic grounding signal.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct HarnessResult {
    /// Whether the project compiled (test targets included).
    pub compiled: bool,
    /// Compile-time diagnostics (errors/warnings). Never holds runtime findings.
    #[serde(default)]
    pub diagnostics: Vec<Diagnostic>,
    /// Per-test outcomes from running the suite.
    #[serde(default)]
    pub test_results: Vec<TestResult>,
    /// Sanitizer / miri / panic findings — kept distinct from `diagnostics`.
    #[serde(default)]
    pub runtime_signals: Vec<RuntimeSignal>,
    /// The toolchain that produced this result, e.g. "cargo+stable".
    pub toolchain: String,
    /// Rolled-up counts for quick inspection.
    pub summary: Summary,
    /// Harness-level failures (cargo missing, timeout, unsupported project) —
    /// distinct from compile errors, which live in `diagnostics`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub harness_errors: Vec<String>,
}

/// Rolled-up counts across diagnostics and test results.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct Summary {
    pub errors: usize,
    pub warnings: usize,
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
}

/// A single compile-time diagnostic.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Diagnostic {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    /// "error" | "warning" (note/help arrive folded into `rendered`).
    pub level: String,
    pub message: String,
    /// rustc error code (e.g. "E0308") or lint name, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// The full human-rendered diagnostic block, kept verbatim for reflexion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

/// The outcome of a single test.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TestResult {
    pub name: String,
    pub passed: bool,
    #[serde(default)]
    pub ignored: bool,
    /// Captured failure output (panic message / assertion), when the test failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// A runtime finding from a sanitizer, miri, or a panic — never a compile error.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RuntimeSignal {
    pub source: SignalSource,
    /// e.g. "undefined-behavior", "data-race", "memory-leak".
    pub kind: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

/// Where a runtime signal came from. `Other` keeps the schema open-ended.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum SignalSource {
    Miri,
    ASan,
    UBSan,
    TSan,
    Panic,
    Other(String),
}

/// Knobs for a harness run.
#[derive(Debug, Clone)]
pub struct HarnessOptions {
    /// Also run `cargo +nightly miri test` (best-effort; skipped if unavailable).
    pub run_miri: bool,
    /// Only run tests whose name contains this substring.
    pub test_filter: Option<String>,
    /// Limit the build/test to a specific workspace package.
    pub package: Option<String>,
    /// Per-cargo-invocation timeout, in seconds.
    pub timeout_secs: u64,
}

impl Default for HarnessOptions {
    fn default() -> Self {
        HarnessOptions {
            run_miri: false,
            test_filter: None,
            package: None,
            timeout_secs: 300,
        }
    }
}

/// A build/test backend for one toolchain. v1 ships only [`CargoBackend`];
/// future C/C++ (cmake/meson) backends implement the same trait.
#[async_trait]
pub trait Backend: Send + Sync {
    async fn run(&self, root: &Path, opts: &HarnessOptions) -> HarnessResult;
}

/// Front door to the harness. Detects the backend from the project root and
/// runs it, returning a structured [`HarnessResult`] (never an `Err`: harness-
/// level failures are reported in `harness_errors` with `compiled = false`).
pub struct Harness {
    root: PathBuf,
    opts: HarnessOptions,
}

impl Harness {
    pub fn new(root: PathBuf) -> Self {
        Harness {
            root,
            opts: HarnessOptions::default(),
        }
    }

    pub fn with_options(mut self, opts: HarnessOptions) -> Self {
        self.opts = opts;
        self
    }

    pub async fn run(&self) -> HarnessResult {
        if self.root.join("Cargo.toml").exists() {
            return CargoBackend.run(&self.root, &self.opts).await;
        }

        let mut result = HarnessResult {
            compiled: false,
            toolchain: "none".to_string(),
            ..Default::default()
        };
        result.harness_errors.push(format!(
            "No supported build system found at {} (expected a Cargo.toml).",
            self.root.display()
        ));
        result
    }
}
