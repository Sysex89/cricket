# Cricket

Rust CLI coding agent tuned for small/open-weights LLMs driving filesystem,
AST, shell, git, skill, and MCP tools in a verified agentic loop. Binary crate
only — `src/main.rs` is the entrypoint. Rust 1.89+ is required.

## Commands

- `cargo test` — full suite (local `wiremock` HTTP servers need loopback sockets);
  use as the verification baseline. Filter with `cargo test <name-substring>`.
- `cargo build --release` / `make build`; `make test`; `make dist` installs
  `~/.local/bin/cricket` plus a symlinked `cricket-run` wrapper and seeds
  `~/.cricket/docs`.
- `cargo run -- --list-tools` and explicit `cargo run -- -c "list_files(path='src')"`
  work without an API key.
- GitHub Actions CI (`.github/workflows/ci.yml`) runs `cargo test` and
  `cargo build --release` with `RUSTFLAGS="-D warnings"`, plus
  `python3 -m unittest evals.test_runner`. Keep builds warning-free. No rustfmt
  or pre-commit hook is enforced.
- Tests are inline `#[cfg(test)] mod tests` in each source file; there is no
  `tests/` directory or lib target.
- API key resolution: `--api-key`/`LLM_API_KEY`, then `key.<provider>`/`key` in
  the project root, then `~/.cricket` (`CRICKET_HOME`). `key.*` is gitignored;
  never commit or print key contents.

## Architecture

- `main.rs` — clap CLI, `--worktree` lifecycle, Ctrl-C turn cancellation, and
  interactive REPL (`compact`/`/compact`, `undo`/`/undo`, `cache`/`/cache`,
  `plan`/`plan off`, `tools`, `sessions`, `save`, `new`).
- `agent.rs` — agent loop, parallel read-only tool batching (max 4), read-hash
  edit guard, approvals, two-stage compaction (Stage 1 observation masking +
  Stage 2 summarization with pinned task), `/undo` stack, scoped instructions,
  verify-before-done gate.
- `config.rs` — `Config`, cache-stable system prompt, root and nested
  (`load_scoped_instructions`) `CRICKET.md`/`AGENTS.md`/`.cricket.md` loading.
- `llm/` — `CancelToken`, message/request/usage types (`mod.rs`), and providers
  (`providers.rs`: Mistral, OpenAI-compatible, Ollama) with typed retries
  (`Retry-After`, jitter, deadline, pre-stream retries), `--strict-tools`
  schema conversion, `--prompt-cache-key`, and streaming text-fallback tool
  parsing. `router.rs` — main vs. light model routing (`ministral-3b-2512` on
  Mistral).
- `tools/` — `Tool` trait/registry (`mod.rs`), `LINE:HASH|content` reads and
  anchored/indent-tolerant edits (`file_tools.rs`), `grep_tools.rs`,
  process-group bounded `bash`/`smoke_run` (`shell_tools.rs`), argv-only
  allowlisted `git_tools.rs`, `docs_tools.rs` (`search_docs`), Tree-sitter AST
  engine (`ast.rs`) backing `repo_map` (`map_tools.rs`) and `find_symbol`
  (`symbol_tools.rs`), and `.cricket/scratch/<sid>/` spill files (`offload.rs`).
- `sandbox.rs` — `--confine` path/symlink checks and Linux `bwrap` OS sandbox
  (`--sandbox`, `--sandbox-allow-network`).
- `permissions.rs` — deny-first O(P×T) glob rules (`--allow`, `--deny`,
  `~/.cricket/permissions.json`, deny-only `.cricket/permissions.json`).
- `hooks.rs` — user-global `~/.cricket/hooks.json` `pre_tool_use` and
  `post_tool_use` hooks (never loaded from target repositories).
- `skills.rs` — progressive-disclosure `SKILL.md` catalog (`~/.cricket/skills/`
  and `.cricket/skills/`) loaded via `load_skill` (instruction-only).
- `mcp.rs` — allowlisted stdio MCP client (`~/.cricket/mcp.json`, `--mcp`) with
  deferred `mcp_search` tool unlocking.
- `worktree.rs` — isolated `--worktree [<name>]` sessions on branch
  `cricket/<slug>` under sibling `.cricket-worktrees/`.
- `session.rs` — atomic OS-random session storage, writer-lifetime lock, and v2
  verification checkpoints.
- `receipt.rs` — per-turn harness receipt (`--receipt text|json|off`);
  `judge.rs` — optional TypeSafe Jev claim checker (`--judge off|shadow|on`);
  `cache_audit.rs` — KV-cache prefix stability/hit-rate auditor; `preview.rs` —
  diff/command approval preview; `obs/mod.rs` — `CRICKET_OBS` JSONL telemetry;
  `security.rs` — secret-path filtering, key redaction, child env allowlist.
- Add a tool in `tools/`, declare it in `tools/mod.rs`, register it in
  `Agent::register_default_tools`, and add it to `ADVERTISED_TOOLS` in
  `agent.rs` if the model should see it. Registered-but-unadvertised tools
  remain callable via explicit `tool(...)` syntax.
- `evals/runner.py` runs disposable task workspaces (`--jobs`, `--trials` for
  `pass@1`, `pass@k`, `pass^k`); `python3 -m unittest evals.test_runner` runs
  offline regressions.

## Behavior Gotchas

- Relative `path` args and shell/git working directories anchor to `-p` even
  without `--confine`. `--confine` rejects escaping paths/symlinks in-process.
  `--sandbox` wraps `bash`, `smoke_run`, and `git` in Linux `bwrap` (implies
  `--confine`, unshares network unless `--sandbox-allow-network`, mounts an
  empty `/sandbox-home`, masks top-level project secret files to `/dev/null`,
  and fails closed if `bwrap`/userns is unavailable). `--no-shell` blocks
  `bash`, `smoke_run`, all Git helpers, and `--mcp`.
- Untrusted repos cannot grant privileges: repo `.cricket/permissions.json`
  honors `deny` rules only; `hooks.json` and `mcp.json` load only from
  `CRICKET_HOME`; proxied MCP tools default to destructive (`Ask`).
- Destructive tools prompt interactively (`[y/N/a/e]`; denied on non-TTY stdin
  unless `-y` or matched by `--allow`; `--deny` beats `-y`). Model `edit_file`
  calls require a prior unchanged `read_file`/`write_file` hash or
  `start_anchor`. `/undo` reverts file-tool mutations (`write`/`edit`/`delete`).
- Verify-before-done gate (on by default) tracks source edits and shell/Git
  source changes, checkpoints before mutating calls, persists pending files and
  SHA-256 snapshots across resume, and requires rescan + fresh checks after
  interruptions. Precedence: `--verify-cmd` > `CRICKET_VERIFY` >
  `.cricket/verify` > auto-detect (`cargo check`, `make`, `go build ./...`,
  `tsc --noEmit`, Godot, per-file Python/shell/JS). `--no-verify`, `--no-shell`,
  and `--plan` disable enforcement.
- `search_docs` is suppressed under `--confine` and when `~/.cricket/docs` is
  empty; `load_skill` is advertised only when skills exist. Root instructions
  load once (`CRICKET.md` > `AGENTS.md` > `.cricket.md`, 8k-char cap); nested
  instructions append once per directory to file/search tool outputs to keep the
  cached system-prompt prefix stable. Keep this file concise.
