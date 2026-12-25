# Cricket roadmap

Reviewed 2026-12-25. "Completed foundations" describes the compiled application
at `HEAD` (422 Rust tests + 13 offline eval-runner tests passing); the numbered
phases below define the next implementation roadmap.

## Completed foundations

- **Session storage & durable verification (`src/session.rs`, `src/agent.rs`):**
  128-bit OS-random session IDs, private `0o600` atomic writes, process-lifetime
  writer locks, and v2 verification state with pre-operation crash checkpoints,
  SHA-256 workspace source snapshots (covering file tools and shell/Git changes),
  interrupted-call repair without auto-replay, and rescan + fresh-check recovery.
  Verifier ladder: `--verify-cmd` > `CRICKET_VERIFY` > `.cricket/verify` >
  auto-detect (`cargo check`, `make`, `go build ./...`, `tsc --noEmit`, Godot,
  per-file Python/shell/JS).
- **Provider resilience & schema handling (`src/llm/providers.rs`):** Typed
  HTTP/transport retry classification across Mistral, OpenAI-compatible, and
  Ollama endpoints with `Retry-After` / `retry-after-ms` parsing, jitter,
  overall retry deadlines, pre-stream setup retries, `--strict-tools` JSON
  Schema conversion, `--prompt-cache-key`, and stream-gated text-fallback tool
  parsing (`TextStreamGate`).
- **Small-LLM edit & AST navigation ACI (`src/tools/`):** `LINE:HASH|content`
  file reads, `start_anchor`/`end_anchor` + prefix-stripping + indent-delta
  whitespace-normalized `edit_file`, read-before-edit SHA-256 staleness guard,
  parallel read-only tool batching (max 4), per-turn `/undo` for file tools, and
  Tree-sitter AST parsing (`src/tools/ast.rs`) backing reference-ranked
  `repo_map` and `find_symbol` (definitions with `LINE:HASH` anchors and AST
  identifier references across Rust, Python, JS/TS, Go, C/C++, plus GDScript).
- **Context scaling & KV-cache auditing (`src/agent.rs`, `src/tools/offload.rs`,
  `src/cache_audit.rs`, `src/config.rs`):** Two-stage hybrid compaction (Stage 1
  deterministic observation masking at 75% of `--compact-threshold` + Stage 2
  `--light-model` summarization with pinned initial user task), redacted `0o600`
  `.cricket/scratch/<sid>/` spill files for oversized tool outputs, nested
  subdirectory `CRICKET.md`/`AGENTS.md`/`.cricket.md` injection via tool outputs
  (preserving the cached system-prompt prefix), and `PrefixAuditor` (`/cache`
  and receipt `cache_busts`).
- **Isolation, permissions, hooks, skills & MCP (`src/sandbox.rs`,
  `src/worktree.rs`, `src/permissions.rs`, `src/hooks.rs`, `src/skills.rs`,
  `src/mcp.rs`, `src/security.rs`):** `--confine` path/symlink guards, Linux
  `bubblewrap` OS sandbox (`--sandbox`, `--sandbox-allow-network`, isolated
  `/sandbox-home`, top-level project secret masking, fail-closed probe),
  `--worktree [<name>]` isolated git worktrees on `cricket/<slug>`, O(P×T)
  deny-first glob permission rules (`--allow`, `--deny`, global
  `permissions.json`, deny-only repo `.cricket/permissions.json`), global-only
  `pre_tool_use`/`post_tool_use` hooks (`~/.cricket/hooks.json`), progressive
  instruction-only `SKILL.md` skills (`load_skill`), and allowlisted stdio MCP
  client (`~/.cricket/mcp.json`, `--mcp`) with deferred `mcp_search` unlocking.
- **Receipts, claim checking, telemetry & CI (`src/receipt.rs`, `src/judge.rs`,
  `src/obs/mod.rs`, `evals/runner.py`, `.github/workflows/ci.yml`):**
  Unified diff/command approval previews (`src/preview.rs`), per-turn receipts
  (`--receipt text|json|off`), optional fail-open TypeSafe Jev (`jev-1.14.0`)
  prose claim checker (`--judge off|shadow|on`), `CRICKET_OBS` JSONL spans with
  session/turn/request trace IDs, 16-task disposable eval runner with `--jobs`
  and `--trials` (`pass@1`, `pass@k`, `pass^k`), and GitHub Actions CI enforcing
  `RUSTFLAGS="-D warnings"`.

---

## Next roadmap: UX, onboarding, local stack, full TUI & vanguard core

All phases preserve single-command (`-c`), non-TTY pipe, and `evals/runner.py`
contracts without ANSI/TUI bleed, keep new config/credential files atomic and
`0o600` under `CRICKET_HOME`, and pass `RUSTFLAGS="-D warnings" cargo test`.

### Phase 1: Strict `/` commands, CLI subcommands, `config.toml`, Model Catalog & Orbitron banner

1. **Strict `/` command router (`src/commands.rs`):** Move every interactive
   meta-command strictly behind `/` (`/help`, `/about`, `/model`, `/auth`,
   `/local`, `/setup`, `/plan [on|off]`, `/tools`, `/sessions`, `/resume <id>`,
   `/new`, `/save`, `/compact`, `/undo`, `/cache`, `/status`, `/permissions`,
   `/clear`, `/quit` / `/exit`). Zero bare-word command interception (even bare
   `quit`/`exit` are treated as user text; `Ctrl-D` EOF still exits). Reject
   unknown `/foo` locally with nearest-command suggestions instead of sending
   typos to the LLM. Add `! <cmd>` direct user shell execution anchored to `-p`
   (respecting `--no-shell` and `--sandbox`).
2. **CLI setup subcommands (`src/main.rs`):** Add optional `clap` subcommands
   coexisting with default `cricket [OPTIONS]` runs:
   - `cricket auth login [<provider>] [--no-browser]`
   - `cricket auth status`
   - `cricket auth logout <provider>`
   - `cricket local [status | ollama | llamacpp]`
3. **Persistent settings & Model Catalog (`src/catalog.rs`, `config.toml`):**
   Load optional defaults from `~/.cricket/config.toml` (precedence: CLI flags >
   env vars > `config.toml` > compiled defaults; reject symlinks). Pair a
   curated preset registry (Mistral, OpenRouter, Ollama, `llama.cpp` small/coding
   models with context window, auto-scaled `compact_threshold`, `num_ctx`, tool
   / strict-schema / reasoning flags, and recommended `light_model`) with live
   `GET /v1/models` and Ollama `GET /api/tags` discovery and `/model` hot-swap.
4. **`"Cricket L I"` Orbitron wordmark (`src/banner.rs`, `assets/Orbitron/`):**
   Embed `assets/Orbitron/static/Orbitron-ExtraBold.ttf` (~24.7 KB, SIL OFL in
   `assets/Orbitron/OFL.txt`) via `include_bytes!` and rasterize `"Cricket L I"`
   with pure-Rust `ab_glyph`:
   - Aspect-corrected 2×2 Unicode quadrant renderer (~65 cols × 6 rows) with
     two-tone accent highlighting on **`C`** — **`L`** — **`I`**, exposed as
     both `ratatui::text::Text` (TUI welcome header & `/about`) and ANSI output
     (`--no-tui` REPL startup), degrading cleanly below 68 columns.
   - Optional pixel-perfect 32-bit RGBA Kitty Graphics Protocol output on
     compatible terminals outside alternate-screen mode, plus an outlined
     `assets/cricket-li.svg` wordmark for `README.md`.
   - Strictly suppressed in `-c`, subcommands, `--list-*`, `--receipt json`, and
     non-TTY stdout.

### Phase 2: Auth setup & OpenRouter OAuth 2.0 PKCE (`src/auth.rs`)

5. **Atomic `0o600` credential store (`~/.cricket/auth.json`):** Same-directory
   atomic writes, symlink rejection, `auth.json` added to `security::is_secret_name`,
   and active tokens registered with `security::redact`. Key precedence:
   `--api-key` / env vars (`LLM_API_KEY`, provider-specific env vars) >
   `~/.cricket/auth.json` > legacy `key.<provider>` / `key` files.
6. **OpenRouter OAuth 2.0 PKCE & guided masked login:** Client-secret-free
   `S256` PKCE flow via ephemeral `127.0.0.1:0` loopback callback (plus
   `--no-browser` manual code-paste fallback for SSH) exchanging authorization
   codes at `https://openrouter.ai/api/v1/auth/keys`. For Mistral, OpenAI,
   TypeSafe Jev, and custom endpoints, provide raw-mode masked key paste (never
   echoed to terminal or history) with live `/v1/models` validation.

### Phase 3: First-class Ollama & `llama.cpp` (`llama-server`) setup (`src/local.rs`)

7. **Ollama `num_ctx` & capability validation (`src/llm/providers.rs`):** Pass
   explicit `"num_ctx"` (default `16384` or catalog/model-derived `--num-ctx`)
   in Ollama `options` so Ollama's 2k–4k default does not silently truncate the
   system prompt and pinned task. Inspect `POST /api/show` for tool-template
   support and maximum context length; honor `ToolChoice` hints.
8. **Dedicated `Provider::Llamacpp` (`llama-server`):** Probe `127.0.0.1:8080`
   (`/health`, `/props`, `/v1/models`), auto-scale `compact_threshold` from the
   active slot's real `n_ctx`, pass `"cache_prompt": true` for local LCP KV-cache
   reuse, and detect missing `--jinja` launch flags with an actionable
   `llama-server --jinja --ctx-size ...` diagnostic. Expose a concurrent
   Ollama + `llama-server` discovery wizard via `/local` and `cricket local`.

### Phase 4: Async `AgentEvent` decoupling & full-screen `ratatui` TUI

9. **Event-driven `Agent` I/O (`src/ui.rs`):** Decouple `agent.rs` from direct
   `StdoutSink` / `println!` / blocking `stdin().read_line()` via typed async
   `AgentEvent` messages and a oneshot `ApprovalRequested` channel. Keep
   `PlainFrontend` active for `-c`, non-TTY pipes, `--no-tui`, and evals.
10. **Full-screen alternate-buffer `ratatui` TUI (`src/tui/`):** `ratatui` +
    `crossterm` frontend with panic-safe `TerminalGuard`, Orbitron `"Cricket L I"`
    welcome card, dirty-gated streaming markdown transcript, collapsible
    tool-call and reasoning blocks, scrollable diff/command approval modal with
    single-keystroke `[y/n/e/a]`, filterable `/`-command and `@`-file fuzzy
    popups, interactive `/model` and `/sessions` pickers, multi-line bracketed-paste
    composer, and live telemetry footer (model, branch/worktree, sandbox,
    context %, KV-cache hit %, verification status). Tested headlessly via
    `ratatui::backend::TestBackend`.

### Phase 5: Vanguard small-LLM core enhancements

11. **Interleaved reasoning preservation:** Retain `reasoning_content` /
    `thinking` on `Message` across active tool-call loops instead of dropping
    `LLMResponse.reasoning`, and clear older turns' reasoning blocks during
    Stage 1 observation masking to protect small context budgets.
12. **Instant post-edit Tree-sitter syntax sensor:** Check `root_node().has_error()`
    inside `edit_file` / `write_file` for supported languages and append an
    immediate line-numbered syntax warning before the turn ends.
13. **KV-cache-invariant MCP routing & recursive sandbox secret masking:** Route
    MCP invocations through a static `mcp_call(tool, arguments)` tool so
    `mcp_search` discoveries never mutate advertised tool schemas mid-session
    (zero `tools_changed` cache busts), and extend `bwrap` secret masking in
    `src/sandbox.rs` from top-level files to nested project subdirectories.
14. **Read-only `explore` subagent, persisted plan checklist & git-tree `/undo`:**
    Add a bounded depth-1 read-only `explore(question, path?)` subagent to keep
    multi-file search noise out of the main context, persist active plan
    checklists across Stage 2 compaction with loop-guarded higher step budgets,
    and snapshot workspace state via off-index `GIT_INDEX_FILE` + `git write-tree`
    so `/undo` covers `bash`/codegen mutations and survives session resume.
    Continue Jev roadmap Candidate #2 (verify-gate failure triage: `code` vs.
    `environment`) once shadow-mode transcripts are collected.
