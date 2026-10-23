# Cricket Agent Evals

Minimal deterministic eval suite for Cricket. Tasks run via the agent in single-command mode with specific prompts; graders check outcomes (files modified, tests pass, expected content present).

## Layout
- `tasks/` - Task definitions (JSON). Each task specifies a prompt, setup/cleanup hints, and which graders to run.
- `graders/` - Deterministic graders (Rust binaries or shell scripts) that read repo state and output pass/fail as JSON.
- `results/` - JSON results written by the runner (timestamped).
- `run.sh` - Simple shell runner (uses `cargo test`/grader scripts). Also a Rust runner possible, but shell is minimal.

## Quick start
```bash
# From repo root
cd /home/pavlos/repos/cricket
make eval
# or directly
./evals/run.sh
```

## How it works
1. For each task, the runner prepares the repo (optionally applies setup), runs `cricket -c "<prompt>"` with `-y` (auto-approve) in the repo.
2. After execution, each grader for the task runs and produces `{ "task": "...", "grader": "...", "passed": true/false, "details": "..." }`.
3. Results aggregated into `evals/results/$(date).json`.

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

Grader stdout must be valid JSON with `passed` boolean.

## Adding tasks
Create a new JSON file in `evals/tasks/`. Keep tasks small and deterministic (based on existing codebase). Avoid network calls.
