# Cricket

Rust CLI coding agent: a small LLM drives filesystem/shell/git tools in an
agentic loop. Binary crate only — `src/main.rs` is the entrypoint.

## Commands

- `cargo test` — full suite (122 unit tests, ~1s, no network); use as the
  verification baseline. Filter with `cargo test <name-substring>`.
- `cargo build --release` / `make build`; `make test`; `make dist` installs
  `~/.local/bin/cricket` plus a symlinked `cricket-run` wrapper and seeds
  `~/.cricket/docs`.
- `cargo run -- --list-tools` and explicit `cargo run -- -c "list_files(path='src')"`
  work without an API key.
- No CI, clippy, rustfmt, or pre-commit config exists.
- Tests are inline `#[cfg(test)] mod tests` in each source file; there is no
  `tests/` directory or lib target. Integration tests cannot import internals.
- API key resolution: `--api-key`/`LLM_API_KEY`, then `key.<provider>`/`key` in
  the project root, then `~/.cricket`. `key.*` is gitignored; never commit or
  print key contents.

## Architecture

- `main.rs` — clap CLI and interactive REPL.
- `agent.rs` — agent loop, tool dispatch, approval gate, compaction, docs hint,
  verify-before-done gate.
- `config.rs` — `Config`, system prompt, project-instruction loading.
- `llm/` — message/request types and providers (Mistral, OpenAI-compatible,
  Ollama). `router.rs` — main vs. light model routing.
- `tools/` — `Tool` trait, registry, and tool implementations.
- `sandbox.rs` — `--confine` path checks.
- Add a tool in `tools/`, declare it in `tools/mod.rs`, register it in
  `Agent::register_default_tools`, and add it to `ADVERTISED_TOOLS` in
  `agent.rs` if the model should see it. Registered-but-unadvertised tools are
  still callable by explicit `tool(...)` syntax.
- `src/harness/`, `src/rag/`, `src/models.rs`, `src/tools/build_test_tool.rs`,
  `src/tools/retrieve_tool.rs`, and `src/repl.rs` are **not compiled** (not
  declared as modules). Don't assume `build_test`, `search_api`, or `--repl`
  work; check `src/main.rs` for real flags. `README.md`'s CLI list is stale
  (e.g. misses `--plan`, `--verify-cmd`, `--no-verify`).

## Behavior Gotchas

- Relative `path` args and shell/git working directories are anchored to the
  codebase root (`-p`), even without `--confine`. `--confine` additionally
  rejects absolute/`..`/symlink escapes; `--no-shell` removes `bash`,
  `smoke_run`, and freeform `git`.
- Destructive tools prompt interactively. In `-c` single-command mode stdin is
  usually unavailable, so they are denied unless `-y/--yes` is passed.
- The verify-before-done gate (on by default) blocks a final answer after a
  successful write/edit of a runnable file until a deterministic check passes.
  Command precedence: `--verify-cmd` > `CRICKET_VERIFY` > `.cricket/verify` >
  auto-detection (`cargo check` with `Cargo.toml`, `make`, Godot, per-file
  checker). `--no-verify` disables it; `--no-shell`/plan mode also turn it off.
- `search_docs` is only advertised when `~/.cricket/docs` is non-empty and the
  session is not `--confine`d.
- Sessions live under `~/.cricket/sessions`; `CRICKET_HOME` overrides the base.
- Project instructions are loaded from `CRICKET.md`, then `AGENTS.md`, then
  `.cricket.md` (first found, 8k-char cap). This file is therefore injected
  into Cricket's own prompt when working here — keep it short.
