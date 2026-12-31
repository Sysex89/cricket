# Design

How Cricket works, why it is built that way, and where to change it. Names refer to
functions and constants you can search for.

## The loop

One request runs through `run_turn_inner` in `src/agent.rs`:

```
        your request
             |
             v
   +--> shorten history if it is too long      maybe_mask_observations, maybe_compact
   |         |
   |         v
   |    ask the model                          src/llm/providers.rs
   |         |
   |         +-- it calls tools --> check policy, ask you, run them --+
   |         |                      run_tool_call                     |
   |         |                                                        |
   |<--------------------- results go back ---------------------------+
   |         |
   |         +-- it says it is done --> run the code and the tests
   |                                    run_verify_gate
   |                                         |
   +<------------- failed: raw error --------+
                                             |
                                             v
                                    answer and receipt
```

A turn also ends when the model keeps repeating itself or reaches the step limit. It then
gets one last request, without tools, to say what is done and what is left.

## Decisions and their reasons

**The model proposes, the program verifies.** Whether a task is done is decided by an exit
code, not by the model's own judgement. The gate, `run_verify_gate`, first checks that changed files
build or start and then runs the tests that cover them (`src/test_suite.rs`). If nothing can
be checked, the turn ends `unverified` and says so.

**The receipt is evidence, the answer is a claim.** `src/receipt.rs` is filled only from
what Cricket observes: files changed, commands run, results. Nothing the model writes can alter it.

**Few tools, described well.** The model sees 15 of the registered tools
(`ADVERTISED_TOOLS`). Every description costs tokens in every request, and small models follow a tool's
description more readily than the system prompt.

**The start of the prompt never changes.** Servers can reuse work on a prompt whose
beginning is identical. So the system prompt and tool list stay fixed for a session, and
instructions from subfolders arrive with tool results instead. `src/cache_audit.rs` reports every break; see
`/cache`.

**Errors should say what to do next.** A model that runs a script it has not written yet
is told to write it first, not `No such file`. The missing program is named, not only the
failed build.

**Policy comes before convenience.** Deny rules win over everything, including `-y`. A repository can
only add restrictions, never permissions, because its contents may be hostile
(`src/permissions.rs`).

## Where to change things

| Question | Look at |
|---|---|
| What does the model see first? | `get_system_prompt_with_listing` in `src/config.rs` |
| Which tools can it use? | `ADVERTISED_TOOLS` in `src/agent.rs` |
| How does it read and edit files? | `src/tools/file_tools.rs` |
| When is work finished? | `run_verify_gate`, `choose_verifier_with_source` |
| When is it stuck? | `LOOP_NUDGE_AFTER`, `LOOP_STOP_AFTER`, `repeats_earlier_step` |
| What is forgotten in long sessions? | `mask_older_observations`, `split_conversation`, `summarize` |
| Which model does which job? | `src/router.rs` |
| How are tool calls recovered from plain text? | `src/llm/providers.rs` |
| What needs your approval? | `approve` in `src/agent.rs`, `src/permissions.rs` |
| What can a command reach? | `src/sandbox.rs`, `src/security.rs` |
| What gets recorded? | `src/obs/mod.rs`; set `CRICKET_OBS=1` |

## Adding a tool

A tool is a type that implements `Tool`. This one counts lines:

```rust
// src/tools/count_tools.rs
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;

use super::Tool;

pub struct CountLinesTool;

#[async_trait]
impl Tool for CountLinesTool {
    fn name(&self) -> &str {
        "count_lines"
    }

    // The model decides from this sentence when to call the tool.
    fn description(&self) -> &str {
        "Count the lines of a file. Use it before reading a file that may be large."
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (required) - File to count"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "path": { "type": "string", "description": "File to count" } },
            "required": ["path"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = args.get("path").and_then(Value::as_str).context("path is required")?;
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
        Ok(format!("{} lines", text.lines().count()))
    }
}
```

Then:

1. Add `pub mod count_tools;` to `src/tools/mod.rs`.
2. Register it in `register_default_tools` in `src/agent.rs`:
   `tool_registry.register(Arc::new(crate::tools::count_tools::CountLinesTool));`
3. Try it without a model: `cargo run -- -c "count_lines(path='README.md')"`.
4. Add `"count_lines"` to `ADVERTISED_TOOLS`, so the model sees it.
5. Run some evals and look in the transcripts for whether it is ever called.

A tool that changes anything must return `true` from `is_destructive`, so that Cricket
asks first. Paths in an argument called `path` are resolved against the project folder and checked
by `--confine` before the tool runs.

## Testing a change

```bash
cargo test                                                  # no network or key needed
python3 -m unittest evals.test_runner evals.test_hard_tasks # checks the evals themselves
./evals/run.sh --task write_fizzbuzz --trials 3             # one task with a real model
```

Tests sit beside the code they test. To compare two versions, build each one, keep both
binaries and pass them to the runner with `--agent`.

## Source map

| Area | Files |
|---|---|
| Loop, verification, history, undo | `agent.rs`, `test_suite.rs`, `receipt.rs`, `git_undo.rs`, `session.rs` |
| Models | `llm/`, `router.rs`, `catalog.rs`, `local.rs`, `endpoints.rs` |
| Tools | `tools/`, `mcp.rs`, `skills.rs`, `hooks.rs` |
| Safety | `permissions.rs`, `sandbox.rs`, `security.rs`, `preview.rs`, `worktree.rs` |
| Interface | `main.rs`, `commands.rs`, `ui.rs`, `tui/`, `banner.rs` |
| Settings and keys | `config.rs`, `auth.rs` |
| Measurement | `obs/`, `cache_audit.rs`, `judge.rs`, and `evals/` |
