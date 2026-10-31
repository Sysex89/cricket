# Cricket Agent Evals

Minimal eval suite for Cricket. Each task runs in a fresh disposable copy of the checkout. Graders check outcomes (files modified, tests pass, expected content present); ordinary task edits stay in the disposable checkout.

## Layout
- `tasks/` - Task definitions (JSON). Each task specifies a prompt, setup/cleanup hints, and which graders to run.
- `graders/` - Deterministic graders (Rust binaries or shell scripts) that read repo state and output pass/fail as JSON.
- `results/` - structured JSON results written by the runner (timestamped).
- `transcripts/` - captured setup, agent, grader, and cleanup output.
- `run.sh` / `runner.py` - shell entrypoint and Python standard-library runner.
- `test_runner.py` - offline regression test using fake agent and grader executables.

## Quick start
```bash
# From repo root
cd /home/pavlos/repos/cricket
make eval
# or directly
./evals/run.sh
```

`make eval` first runs the offline runner regression test. Run only that check
with `python3 -m unittest evals.test_runner`; it does not invoke an LLM.
For a fake or alternate agent executable, set `CRICKET_EVAL_AGENT=/path/to/agent`
or pass `--agent /path/to/agent` to `run.sh`.

## How it works
1. For each task, the runner copies the checkout into a temporary directory, skips symlinks, and omits root build/session output, eval result/transcript folders, and common credential files. It initializes a fresh local Git repository with a baseline commit, then runs optional `setup`, Cricket with `-y --no-save --confine`, graders, and optional `cleanup` there. The runner builds the current checkout by default; `--agent` or `CRICKET_EVAL_AGENT` selects an explicit executable, while `--no-build` opts into an existing binary.
2. Each shell grader must write one JSON object to stdout with a boolean `passed` field. Invalid JSON fails that grader. Changes to the protected `evals/graders` scripts fail the task before those scripts run.
3. Agent stdout/stderr and setup/grader/cleanup output are saved in a unique run folder under `evals/transcripts/`; one JSON result file is saved under `evals/results/`. The agent inherits its authentication environment, with `CRICKET_HOME` redirected to the task's temporary directory. Setup and graders receive a small environment without inherited API credential variables. The process exits nonzero if any task, agent, setup, cleanup, or grader fails.

The copied workspace protects the original checkout from ordinary relative file edits. `--confine` restricts Cricket's tool paths, but this runner is **not an operating-system sandbox**: task setup/grader shell commands and the agent's shell tools can still access host resources permitted to the invoking user. Only run eval definitions you trust.

## Task format (example)
```json
{
  "id": "add_test_for_parse_value",
  "prompt": "Add a unit test in src/tools/mod.rs for the parse_value function covering parsing '123' to integer.",
  "graders": [
    { "type": "shell", "cmd": "./evals/graders/has_test.sh src/tools/mod.rs test_parse_value_int" }
  ],
  "timeout_seconds": 120
}
```

Grader stdout must be exactly one valid JSON object with a boolean `passed` field. Grader commands run from the isolated task checkout.

## Adding tasks
Create a new JSON file in `evals/tasks/`. Keep tasks small and deterministic (based on existing codebase). Avoid network calls.
