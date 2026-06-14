//! `build_test` tool — the ReAct-callable wrapper around the T1 harness.
//!
//! Compiles and tests the configured project and returns the structured
//! [`HarnessResult`](crate::harness::HarnessResult) as pretty JSON so the model
//! can react to real diagnostics. The working directory is fixed to the agent's
//! codebase path at construction, so a model argument can never redirect it.

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;

use super::Tool;
use crate::harness::{Harness, HarnessOptions};

#[derive(Debug, Clone)]
pub struct BuildTestTool {
    root: PathBuf,
}

impl BuildTestTool {
    pub fn new(root: PathBuf) -> Self {
        BuildTestTool { root }
    }
}

#[async_trait]
impl Tool for BuildTestTool {
    fn name(&self) -> &str {
        "build_test"
    }

    fn description(&self) -> &str {
        "Compile and test the project, returning structured JSON: { compiled, diagnostics, \
         test_results, runtime_signals, summary }. Use this to verify code against the real \
         compiler and test suite instead of guessing whether a change is correct."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "test_filter": {"type": "string", "description": "Only run tests whose name contains this substring"},
                "package": {"type": "string", "description": "Limit the build/test to a specific workspace package"},
                "run_miri": {"type": "boolean", "description": "Also run `cargo +nightly miri test` for undefined-behavior checks (best-effort; skipped if miri is unavailable)", "default": false}
            },
            "required": []
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let opts = HarnessOptions {
            run_miri: args.get("run_miri").and_then(|v| v.as_bool()).unwrap_or(false),
            test_filter: args
                .get("test_filter")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            package: args
                .get("package")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            ..Default::default()
        };

        let result = Harness::new(self.root.clone())
            .with_options(opts)
            .run()
            .await;

        Ok(serde_json::to_string_pretty(&result)?)
    }
}
