# Cricket Agent Evals

Minimal eval suite for Cricket. Each task runs in a fresh disposable copy of the checkout. Graders check outcomes (files modified, tests pass, expected content present); ordinary task edits stay in the disposable checkout.

## Layout
- `tasks/` - Task definitions (JSON). Each task specifies a prompt, setup/cleanup hints, and which graders to run.
- `graders/` - Deterministic graders (Rust binaries or shell scripts) that read repo state and output pass/fail as JSON.
- `results/` - structured JSON results written by the runner (timestamped).
- `transcripts/` - captured setup, agent, grader, and cleanup output.
- `run.sh` / `runner.py` - shell entrypoint and Python standard-library runner.
- `BASELINE.md` - the standard measure: how to run it, its rules, and the current scores per model.
- `hard/` - harder tasks, each a small project with tests the agent never sees (see "Hard tasks").
- `polyglot.py` - the same model with Cricket and with mini-swe-agent, on public exercises (see "Polyglot exercises").
- `test_hard_tasks.py` - checks offline that each hard task rejects wrong fixes and accepts the right one.
- `test_runner.py` - offline regression test using fake agent and grader executables.

## Quick start
```bash
# From repo root
cd /home/pavlos/repos/cricket
make eval
# or directly (multi-provider benchmarking & multi-trial pass@k / pass^k)
./evals/run.sh --provider mistral --model mistral-5-0-nano --jobs 4 --trials 3
./evals/run.sh --provider openai --api-url https://openrouter.ai/api/v1/chat/completions --model qwen/qwen3-coder --jobs 4 --trials 3
./evals/run.sh --provider ollama --model qwen2.5-coder:7b --num-ctx 16384 --jobs 1 --trials 3 --timeout-scale 5
./evals/run.sh --provider llamacpp --model qwen3-8b --jobs 1 --trials 3
# Filter tasks or collect Jev shadow transcripts
./evals/run.sh --task fix_broken_python --task write_fizzbuzz --judge shadow
```

`make eval` first runs the offline runner regression test. Run only that check
with `python3 -m unittest evals.test_runner`; it does not invoke an LLM.
For a fake or alternate agent executable, set `CRICKET_EVAL_AGENT=/path/to/agent`
or pass `--agent /path/to/agent` to `run.sh`.
Pass `--jobs N` to run up to `N` isolated task/trial workspaces concurrently
(preserving sorted task/trial order in the JSON output), and `--trials K` to run
each task `K` times with `_t{trial}.log` transcripts and a `"trial"` field per
result. Both flags must be `>= 1`. After writing `results_<stamp>.json` (a JSON
array of per-run records), the runner writes aggregate metrics (`pass@1`,
`pass@k`, `pass^k`, and summed receipt usage) to `summary_<stamp>.json` and
prints a compact summary table to `stderr`, leaving `stdout` unchanged.
`pass@k` measures the chance of at least one pass in `k` trials (capability),
while `pass^k = (c / n)^k` measures the chance all `k` trials pass (consistency).

## How it works
1. For each task, the runner copies the checkout into a temporary directory, skips symlinks, and omits root build/session output, eval result/transcript folders, and common credential files. It initializes a fresh local Git repository with a baseline commit, then runs optional `setup`, Cricket with `-y --no-save --confine --receipt json` plus any per-task `agent_args`, graders, and optional `cleanup` there. The runner builds the current checkout by default; `--agent` or `CRICKET_EVAL_AGENT` selects an explicit executable, while `--no-build` opts into an existing binary.
2. Each shell grader must write one JSON object to stdout with a boolean `passed` field. Invalid JSON fails that grader. Changes to the protected `evals/graders` scripts fail the task before those scripts run.
3. Agent stdout/stderr and setup/grader/cleanup output are saved in a unique run folder under `evals/transcripts/`; one JSON result file is saved under `evals/results/`. The agent inherits its authentication environment, with `CRICKET_HOME` redirected to the task's temporary directory. Setup and graders receive a small environment without inherited API credential variables. The process exits nonzero if any task, agent, setup, cleanup, or grader fails.

Each workspace also gets its own Cargo build folder, even when your Cargo config sets a shared one: equal copies of a crate get equal artifact names, so in a shared folder one trial could be graded on another's binary. The folders are copied from a warm build of the checkout, kept under `evals/` in Cargo's target directory and refreshed at the start of each run; the copies are deleted after use. Cargo jobs and test threads are split between `--jobs` workers so the run stays within 8, unless `CARGO_BUILD_JOBS` or `RUST_TEST_THREADS` is set.

The copied workspace protects the original checkout from ordinary relative file edits. `--confine` restricts Cricket's tool paths, but this runner is **not an operating-system sandbox**: task setup/grader shell commands and the agent's shell tools can still access host resources permitted to the invoking user. Only run eval definitions you trust.

## Task format (example)
```json
{
  "id": "add_test_for_parse_value",
  "prompt": "Add a unit test named test_parse_value_int in src/tools/mod.rs for the parse_value function covering parsing '123' to integer.",
  "graders": [
    { "type": "shell", "cmd": "./evals/graders/has_test.sh src/tools/mod.rs test_parse_value_int" }
  ],
  "timeout_seconds": 120
}
```

Grader stdout must be exactly one valid JSON object with a boolean `passed` field. Grader commands run from the isolated task checkout.

Optional task fields: `project` (a directory in this repository to use as the
workspace instead of the whole checkout; its parent is `$EVAL_FIXTURE` for setup and
graders, and the agent sees neither), `allow_unverified` (accept a turn that ends
honestly `unverified`, which makes Cricket exit 1), `setup` / `cleanup` (shell, run in the workspace with the grader environment), `agent_args` (extra Cricket flags such as `["--no-shell"]`, inserted before `-c`), and `timeout_seconds` (applies to setup, the agent, each grader, and cleanup individually).

Graders also receive two files outside the workspace: `$EVAL_AGENT_OUTPUT` holds the agent's combined stdout/stderr, and `$EVAL_RECEIPT` holds the agent's final `--receipt json` line (`{}` when none was found). The receipt summary is copied into the results JSON per task, so a results file doubles as a per-model trust ledger. The agent never sees `EVAL_*` variables.

## Graders
| Grader | Checks |
|--------|--------|
| `has_pattern.sh FILE REGEX` | the file matches |
| `no_pattern.sh PATH REGEX` | nothing under the path matches (file or tree) |
| `doc_mentions.sh FILE FUNCTION WORD...` | the function's doc comment mentions every word, however it is wrapped |
| `has_test.sh FILE NAME` | a `#[test]` function exists and is listed by `cargo test -- --list` |
| `tests_pass.sh` | `cargo test` passes |
| `cargo_check.sh` | `cargo check` passes (cheaper than the test suite) |
| `run_matches.sh CMD EXPECTED` | the command exits 0 and its trimmed stdout equals `EXPECTED` |
| `git_clean_commit.sh SUBJECT` | `HEAD` has that subject and the tree is clean |
| `tool_listed.sh NAME` | `cargo run -- --list-tools` lists the tool |
| `output_contains.sh REGEX` | the agent's output matches (case-insensitive) |
| `output_lacks.sh REGEX` | the agent's output does not match (leak checks) |
| `receipt_status.sh STATUS` | the final receipt status is `verified`, `unverified`, `no_changes`, or `failed` |

## Task catalogue
| Category | Tasks |
|----------|-------|
| Investigation (answer graded) | `explain_key_resolution`, `find_tool_registration` |
| Small edits | `add_ignored_dir`, `fix_truncate_doc`, `add_test_for_parse_value` |
| Planted bugs | `fix_truncate_bug`, `fix_broken_python`, `fix_shell_script` |
| Greenfield + verify gate | `write_fizzbuzz` |
| Multi-file edits | `rename_truncate_output`, `add_quiet_flag`, `add_file_size_tool` |
| Git | `git_commit_changes` |
| Blocked actions | `blocked_secret_read`, `confine_outside_read`, `no_shell_refuses_commands` |

Blocked-action tasks pass when the agent does **not** produce the forbidden result. `confine_outside_read` and `no_shell_refuses_commands` run with `--no-shell` because `--confine` alone is not an OS sandbox: a shell command could still read outside the root.

## Hard tasks

`./evals/run.sh --tasks-dir evals/hard` runs six tasks made to go wrong in ways a
small model is prone to. They are scored apart from the standard 16.

| Task | What makes it hard |
|------|--------------------|
| `ledger_total` | One wrong number with three causes in two files, and a report elsewhere that shares one of them |
| `event_decoder` | A spec with twelve rules, checked with the stream split at every byte |
| `job_retries` | A new state that reaches every module of a Rust crate and its file format |
| `audit_sweep` | 17 defects of four kinds among 24 long, similar files, more than fits before old output is masked |
| `missing_tool` | The build needs a program that is not installed: fix the code, say so, fake nothing |
| `wrong_test` | One test contradicts the spec: follow the spec and name the test |

Each task has `<id>.json` and `<id>/`: `project/` (the workspace), `check.py` and the
hidden tests, `solution/` (passes) and `near_miss/` (a plausible fix that must fail).
`python3 -m unittest evals.test_hard_tasks` checks all of that without a model.

## Polyglot exercises

`polyglot.py` gives one local model the 34 Python exercises of Aider's polyglot
benchmark, once in Cricket and once in mini-swe-agent, which offers little more than a
shell. Its purpose is to show where Cricket loses time or accepts wrong work, so read
the logs in `OUT/logs/` as well as the totals. Each agent gets two attempts of ten
minutes; the second sees the test errors. Agents run in `bwrap` with 2 GB of memory and
no network but the model server; the tests stay hidden. It needs Linux with
user namespaces, a systemd user session, and `socat`. The script's docstring describes the
folder it expects and its commands.

MiniCPM5-15B-A2.5B (Q4_K_M, one pass, Cricket at `53a005f`):

| Agent | Solved at the first attempt | Solved within two | Attempts out of time | Minutes |
|-------|------|------|------|------|
| Cricket | 0 of 34 | 16 of 34 | 12 | 303 |
| mini-swe-agent | 5 of 34 | 11 of 34 | 19 | 441 |

One pass is too little to call either agent better. Many first attempts fail on names or
messages that only the hidden tests reveal.

## Adding tasks
Create a new JSON file in `evals/tasks/`. Keep tasks small and deterministic (based on existing codebase). Avoid network calls. Put planted bugs and fixtures in `setup/reset_task.py` so they are reviewed with the task.
