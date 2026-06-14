# Cricket — Current State

A CLI coding agent in Rust. It connects a small open LLM (Mistral, Qwen via
OpenRouter, etc.) to a set of filesystem/shell/git tools and drives a real
tool-calling loop: the model decides which tools to call, Cricket executes them,
feeds results back, and repeats until the model answers.

## Architecture

```
main.rs        CLI parsing, key loading, mode dispatch, confirmation policy
agent.rs       Agentic loop, tool dispatch, confirmation gate, conversation history, A2 injection
config.rs      Config + per-provider URLs/headers + system prompt (api_key redacted in Debug)
models.rs      Name → (provider, model_id) registry
llm/mod.rs     Message / ToolCall / LLMRequest / LLMResponse / Conversation / RequestBuilder
llm/providers.rs  LLMProvider trait + per-provider chat()/response parsing
tools/         Tool trait + ToolRegistry; file / shell / grep / git / build_test / search_api tools
harness/       T1 build/test harness: structured cargo build+test result (mod.rs + cargo.rs backend)
rag/           T2 retrieval: BM25 index over project source, Cargo.lock version pinning
repl.rs        Standalone direct-chat REPL (no tools)
```

### Run modes
- **Interactive** (default): REPL prompt; destructive tools prompt for `y/n`.
- **Single command** (`-c "..."`): run once and exit; destructive tools are
  **denied** unless `--yes` is passed.
- **REPL** (`--repl`): plain LLM chat, no tools.
- `--list-tools`, `-v` (verbose), `-y/--yes` (auto-approve destructive calls).

## The agentic loop (`agent.rs`)

`execute_command` routes input:
1. Explicit `tool(name=val)` syntax → runs the tool directly, offline, no LLM.
2. Anything else → `run_agentic_loop`.

`run_agentic_loop`:
- Builds a local message vector (system prompt + history) — kept separate from
  `Conversation` so its trimming can't split an assistant tool-call from its
  required tool-result.
- Each iteration sends messages + `tool_specs()` with `stream=false`. If the
  response has no tool calls, it returns the text. Otherwise it appends the
  assistant message, executes each call, appends one `tool` result per call
  (tool errors are fed back as text so the model can self-correct), and loops.
- Bounded by `MAX_TOOL_ITERATIONS = 10`; on exhaustion it returns a stop message.

## Tools (`tools/`)

Each tool implements `Tool { name, description, parameters() -> JSON Schema,
is_destructive() -> bool, execute(args) }`. `ToolRegistry::tool_specs()` emits
OpenAI-style function definitions from the schemas.

| Tool | Destructive |
|------|:-----------:|
| `read_file`, `list_files`, `grep` | no |
| `git_status`, `git_diff`, `git_log` | no |
| `build_test`, `search_api` | no |
| `write_file`, `delete_file`, `bash` | **yes** |
| `git_add`, `git_commit` | **yes** |
| `git` (generic) | no¹ |

¹ The generic `git` tool runs arbitrary git commands and is not currently gated.

- Relative `path` arguments are resolved against the configured codebase path.
- `bash` (and git tools, which route through it) run on `tokio::process` with an
  enforced timeout (`kill_on_drop`); the command is killed if it exceeds it.

## Build/test harness — T1 (`harness/`)

`Harness::new(root).run()` returns a structured `HarnessResult { compiled,
diagnostics[], test_results[], runtime_signals[], summary, toolchain,
harness_errors[] }` (serde). The `CargoBackend` runs cargo in two phases:

1. **Compile** — `cargo test --no-run --message-format=json`: the newline-JSON
   stream is parsed into `Diagnostic { file, line, column, level, message, code,
   rendered }`. `build-finished.success` sets `compiled`. Identical diagnostics
   emitted per target (lib + test) are deduped; rustc roll-up lines are dropped.
2. **Test** (only if compiled) — `cargo test -- --test-threads=1`: libtest's
   textual output (stable has no JSON test format) is regex-parsed into
   `TestResult { name, passed, ignored, message }`, capturing each failure block.

`runtime_signals` (sanitizer/miri/panic) are kept **distinct** from compile
`diagnostics`. miri is opt-in (`run_miri`), best-effort, toolchain-probed, and
degrades silently when `cargo +nightly miri` is absent. Harness-level failures
(cargo missing, timeout, no Cargo.toml) go to `harness_errors`, never as an `Err`.
The `build_test` tool wraps this, fixing cwd to `codebase_path` (not a model arg).

## Retrieval — T2 + A2 (`rag/`)

`RetrievalEngine` lazily builds a pure-Rust **BM25** inverted index over the
project's `.rs` source, chunked at item level (fn/struct/enum/trait/impl/… with
their docs/attrs). Identifiers are indexed whole and split into snake/camelCase
subwords. `Cargo.lock` is parsed for exact `crate→version` pins (registry
packages only). Snippets carry `{ source_path, line, kind, symbol, version_tag }`.

**A2 (retrieve-then-reason):** `run_agentic_loop` queries the index with the
user's input and injects a version-pinned context bundle as a **system message at
index 1** — before the first LLM call and before any tool-call/result pair. The
bundle is always present (it states when nothing matched), so the pass is
auditable in `requests[0]`. `search_api` is the secondary explicit query path for
mid-loop re-lookups; it shares the one index instance.

Scope (v1): local first-party source only; dependency-source signature indexing,
on-disk persistence, and semantic embeddings are deferred.

## Safety gate (`agent.rs`)

Before the loop runs any `is_destructive()` tool it consults a `Confirmer`:
- `AllowAll` (`--yes`), `DenyAll` (non-interactive default), `StdinConfirmer`
  (interactive `y/n`). A decline is fed back as a normal tool result.
- The explicit `tool(...)` syntax path is **not** gated (treated as direct user intent).

## LLM providers & models

`LLMProvider::chat` per provider. OpenAI-compatible providers (Mistral, OpenAI,
Qwen, Codestral, OpenRouter) send `tools` + `tool_choice:"auto"` and parse
`tool_calls`. Ollama is best-effort. **Anthropic is text-only** (its tool format
differs and is deferred — not wired up).

Keys load from `key.<provider>` files (or `--api-key` / `LLM_API_KEY`). Model
names resolve through `models.rs`:

| `--model` | Provider | Tool calling |
|-----------|----------|:------------:|
| `mistral-small` (default) | Mistral | ✅ verified |
| `qwen-9b` | OpenRouter | ✅ verified |

## Configuration

`Config` holds codebase path, provider, model, key, URL, max_tokens (4096),
temperature (0.7), timeout (30s), stream, extra headers. `validate()` checks the
path exists, temperature ∈ [0,1], and max_tokens > 0. `Debug` redacts `api_key`.

## Testing

41 unit tests (`cargo test`), all passing. Coverage: agentic loop via a scripted
`MockProvider` (tool round-trip + `tool_call_id` threading, unknown-tool
feedback, max-iteration cap, no-tool passthrough), safety gate
(approve/decline/read-only), shell timeout + exit codes, file tool round-trip,
grep, config validation, tool-call parsing, and `tool_specs` shape. Plus T1/T2:
harness cargo-JSON + libtest parsing, diagnostic dedup, miri parse, and live
temp-crate build/test runs (skip if cargo absent); BM25 ranking + subword match,
chunker, lockfile parsing; and the A2 guarantee (retrieval present in the first
request before any generation).

## Known limitations / follow-ups
- Harness/RAG are Rust/cargo-only; C/C++ (cmake/meson) backends, Rust
  `-Zsanitizer`, dependency-source signature indexing, on-disk index
  persistence, and semantic embeddings are deferred (see `coding_agent_spec.md`).
- Anthropic tool calling not implemented (text-only).
- Streaming not implemented (`stream` forced false when tools are present).
- `qwen-9b` slug is `qwen/qwen3.5-9b`; pin a known-stable Qwen if desired.
- Generic `git` tool is not gated by the safety check.
- `LLMProvider::is_available()` is a stub; `models.rs` registry is minimal.
- `--api-key` (if passed via flag) still appears in the `Args` debug log line.
