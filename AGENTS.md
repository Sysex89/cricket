# Cricket

Rust CLI coding agent tuned for small/open-weights LLMs driving filesystem,
AST, shell, git, skill, and MCP tools in a verified agentic loop. Binary crate
only — `src/main.rs` is the entrypoint. Rust 1.89+ is required.

## Commands

- `cargo test` — full suite (local `wiremock` HTTP servers need loopback sockets);
  use as the verification baseline. Filter with `cargo test <name-substring>`.
- `cargo build --release` / `make build`; `make test`; `make dist` installs
  `~/.local/bin/cricket` plus a symlinked `cricket-run` wrapper and seeds
  `~/.cricket/docs`. Scripts find the binary through `scripts/target-dir`, since
  Cargo config can move it out of `./target`.
- `cargo run -- --list-tools` and explicit `cargo run -- -c "list_files(path='src')"`
  work without an API key.
- GitHub Actions CI (`.github/workflows/ci.yml`) runs `cargo test` and
  `cargo build --release` with `RUSTFLAGS="-D warnings"`, plus
  `python3 -m unittest evals.test_runner evals.test_hard_tasks`. Keep builds warning-free. No rustfmt
  or pre-commit hook is enforced.
- Tests are inline `#[cfg(test)] mod tests` in each source file; there is no
  `tests/` directory or lib target.
- API key resolution: `--api-key` > env vars (`LLM_API_KEY`, provider-specific
  `MISTRAL_API_KEY`/`OPENROUTER_API_KEY`/`OPENAI_API_KEY`, Jev `JEV_API_KEY`/
  `TYPESAFE_API_KEY`) > `~/.cricket/auth.json` (`0o600`, symlink-rejected) >
  legacy `key.<provider>`/`key` in project root then `~/.cricket`
  (`CRICKET_HOME`). `key.*` and `auth.json` are secret-filtered and redacted;
  never commit or print key contents.

## Architecture

- `main.rs` — clap CLI, `-e`/`--endpoint`, `auth` (`login`/`status`/`logout`)
  and `local` (`status`/`ollama`/`llamacpp`/`tailscale`/`add`/`remove`)
  subcommands, `--worktree` lifecycle, Ctrl-C turn cancellation, and interactive
  TUI (`tui/`) or `--no-tui` REPL.
- `commands.rs` — strict `/` command router (`/help`, `/about`, `/model`,
  `/auth`, `/local`, `/setup`, `/plan`, `/tools`, `/sessions`, `/resume`,
  `/new`, `/save`, `/compact`, `/diff`, `/copy`, `/undo`, `/cache`, `/status`,
  `/permissions`, `/clear`, `/quit`/`/exit`; zero bare-word interception;
  nearest-command suggestions) and `! <cmd>` direct shell parser.
- `agent.rs` — async `AgentEvent`-driven loop, parallel read-only tool batching
  (max 4), read-hash edit guard, oneshot approvals, interleaved reasoning
  retention, two-stage compaction (Stage 1 batched observation + older-reasoning masking
  + Stage 2 summarization with pinned task, current request & active
  `PlanChecklist`), step limit (50, doubled under an active plan) and loop guard
  (`repeats_earlier_step`: nudge after 3 repeated steps, stop after 6), both
  ending in a tool-free progress report, continuation of replies cut off at the
  token limit, depth-1 read-only `explore` subagent, git-tree/file `/undo`,
  scoped instructions, verify-before-done gate.
- `ui.rs` & `tui/` — typed async `AgentEvent` stream + oneshot approval
  protocol; `PlainFrontend` (for `-c`, non-TTY pipes, `--no-tui`, `--receipt json`,
  evals) and full-screen alternate-buffer `ratatui` + `crossterm` TUI (`mod.rs`,
  `app.rs`, `clipboard.rs`, `markdown.rs`, `render.rs`) tested headlessly with
  `TestBackend`.
- `config.rs`, `catalog.rs`, `auth.rs`, `local.rs`, `endpoints.rs`, `banner.rs` —
  `Config` + `~/.cricket/config.toml` (CLI > `--endpoint` > env > `config.toml` >
  defaults) + `[endpoints.<name>]` GPU profiles, curated model presets & live
  `/v1/models` + `/api/tags` discovery, atomic `0o600` `auth.json` store +
  OpenRouter OAuth 2.0 `S256` PKCE & masked key paste, Ollama `/api/show` +
  `llama-server` `/health`/`/props` + remote URL fingerprinting / Tailscale
  peer discovery / ephemeral `ssh -N -L` tunnels, and embedded Orbitron
  `"Cricket L I"` banner (`ab_glyph`).
- `llm/` — `CancelToken`, message/request/usage types (`mod.rs`, including
  `Message.reasoning` and `ToolChoice::Tool`), and providers (`providers.rs`:
  Mistral, OpenAI-compatible, Ollama with explicit `options.num_ctx`, and
  `Provider::Llamacpp` with `"cache_prompt": true` + `--jinja` detection) with
  typed retries (`Retry-After`, jitter, deadline, pre-stream retries, and once
  without `temperature` when a model refuses it),
  `--strict-tools`, `--prompt-cache-key`, and streaming text-fallback tool
  parsing. `router.rs` — main vs. light model routing (`ministral-3b-2512` on
  Mistral).
- `tools/` — `Tool` trait/registry (`mod.rs`), `LINE:HASH|content` reads and
  anchored/indent-tolerant edits with instant post-edit Tree-sitter syntax
  checks (`file_tools.rs`), `grep_tools.rs`, process-group bounded
  `bash`/`smoke_run` + user `! <cmd>` (`shell_tools.rs`), argv-only allowlisted
  `git_tools.rs`, `docs_tools.rs` (`search_docs`), Tree-sitter AST engine
  (`ast.rs`) backing `repo_map` (`map_tools.rs`), `find_symbol`
  (`symbol_tools.rs`), and syntax checks, `agent_tools.rs` (`explore`,
  `update_plan`), and `.cricket/scratch/<sid>/` spill files (`offload.rs`).
- `sandbox.rs` — `--confine` path/symlink checks and Linux `bwrap` OS sandbox
  (`--sandbox`, `--sandbox-allow-network`) with bounded recursive secret masking.
- `permissions.rs` — deny-first O(P×T) glob rules (`--allow`, `--deny`,
  `~/.cricket/permissions.json`, deny-only `.cricket/permissions.json`).
- `hooks.rs` — user-global `~/.cricket/hooks.json` `pre_tool_use` and
  `post_tool_use` hooks (never loaded from target repositories).
- `skills.rs` — progressive-disclosure `SKILL.md` catalog (`~/.cricket/skills/`
  and `.cricket/skills/`) loaded via `load_skill` (instruction-only).
- `mcp.rs` — allowlisted stdio MCP client (`~/.cricket/mcp.json`, `--mcp`) with
  KV-cache-invariant `mcp_search` + static `mcp_call(tool, arguments)` routing.
- `worktree.rs` — isolated `--worktree [<name>]` sessions on branch
  `cricket/<slug>` under sibling `.cricket-worktrees/`.
- `session.rs` & `git_undo.rs` — atomic OS-random session storage,
  writer-lifetime lock, v2 verification checkpoints, persisted `PlanChecklist`,
  and off-index `GIT_INDEX_FILE` + `git write-tree` `/undo` snapshots.
- `test_suite.rs` — finds the test command covering a changed file and judges
  the runner's output (passed / failed / no tests / runner missing).
- `receipt.rs` — per-turn harness receipt (`--receipt text|json|off`), including
  what kind of check each file passed (`CheckKind`);
  `judge.rs` — optional fail-open TypeSafe Jev claim checker and verify-gate
  `code` vs. `environment` failure triage (`--judge off|shadow|on`);
  `cache_audit.rs` — KV-cache prefix stability/hit-rate auditor; `preview.rs` —
  diff/command approval preview; `obs/mod.rs` — `CRICKET_OBS` JSONL telemetry;
  `security.rs` — secret-path filtering (`bash`/`smoke_run` refuse commands naming
  an existing secret file), key redaction, child env allowlist.
- Add a tool in `tools/`, declare it in `tools/mod.rs`, register it in
  `Agent::register_default_tools`, and add it to `ADVERTISED_TOOLS` in
  `agent.rs` if the model should see it. Registered-but-unadvertised tools
  remain callable via explicit `tool(...)` syntax.
- Docs: `README.md` introduces the project, `docs/USAGE.md` is the reference for options
  and commands, `docs/DESIGN.md` says where to change things, and `docs/EXPERIMENTS.md`
  records what worked. Update the one your change touches.
- `evals/runner.py` runs disposable task workspaces (`--jobs`, `--trials` for
  `pass@1`, `pass@k`, `pass^k`); `evals/BASELINE.md` holds the standard scores and
  `evals/hard/` harder tasks with hidden tests. `python3 -m unittest
  evals.test_runner evals.test_hard_tasks` runs offline regressions.

## Behavior Gotchas

- Relative `path` args and shell/git working directories anchor to `-p` even
  without `--confine`. `--confine` rejects escaping paths/symlinks in-process.
  `--sandbox` wraps `bash`, `smoke_run`, `! <cmd>`, and `git` in Linux `bwrap`
  (implies `--confine`, unshares network unless `--sandbox-allow-network`, mounts
  an empty `/sandbox-home`, recursively masks project secret files including
  `auth.json` to `/dev/null`, and fails closed if `bwrap`/userns is unavailable).
  `--no-shell` blocks `bash`, `smoke_run`, `! <cmd>`, all Git helpers, and `--mcp`.
- Untrusted repos cannot grant privileges: repo `.cricket/permissions.json`
  honors `deny` rules only; `hooks.json`, `mcp.json`, `config.toml`, and
  `auth.json` load only from `CRICKET_HOME` (symlinks rejected on config/auth);
  `mcp_call` defaults to destructive (`Ask`).
- Destructive tools prompt interactively (`[y/N/a/e]`; denied on non-TTY stdin
  unless `-y` or matched by `--allow`; `--deny` beats `-y`). Model `edit_file`
  calls require a prior unchanged `read_file`/`write_file` hash or
  `start_anchor`. `/undo` reverts workspace state via off-index `git write-tree`
  snapshots in git repos (covering `bash`/codegen and surviving `--resume`) or
  per-file snapshots outside git.
- Verify-before-done gate (on by default) tracks source edits and shell/Git
  source changes, checkpoints before mutating calls, persists pending files and
  SHA-256 snapshots across resume, and requires rescan + fresh checks after
  interruptions. Precedence: `--verify-cmd` > `CRICKET_VERIFY` >
  `.cricket/verify` > auto-detect (`cargo check`, `make`, `go build ./...`,
  `tsc --noEmit`, Godot, per-file Python/shell/JS), then the project's tests
  (cargo, Go, pytest/unittest, npm-style, `make test`). An explicit command
  replaces both. A program that asks for a display is judged under `xvfb-run`;
  without one it stays unverified, not failed. Failing tests go back to the model once per change, then the
  turn ends unverified. `--no-verify`, `--no-shell`,
  and `--plan` disable enforcement.
- `search_docs` is suppressed under `--confine` and when `~/.cricket/docs` is
  empty; `load_skill` is advertised only when skills exist. Root instructions
  load once (`CRICKET.md` > `AGENTS.md` > `.cricket.md`, 8k-char cap); nested
  instructions append once per directory to file/search tool outputs to keep the
  cached system-prompt prefix stable. Keep this file concise.
