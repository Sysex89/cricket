<p align="center">
  <img src="assets/cricket-li.svg" alt="Cricket L I" width="420">
</p>

# Cricket - A CLI Coding Agent

A Rust-based CLI coding agent that navigates and modifies codebases by letting
an LLM drive filesystem, AST, shell, git, skill, and MCP tools. It is tuned to
run reliably on cheap, open-weights models (Mistral, local Ollama, OpenAI-compatible
servers) without giving up strong harness guarantees.

## Features

- **Agentic tool-calling loop**: the model decides which tools to call, sees the
  results, and iterates until the task is done — with parallel batching for
  contiguous read-only calls and scoped `Ctrl-C` turn cancellation.
- **Native function calling + text fallback**: supports Mistral, OpenAI-compatible
  endpoints, and Ollama (plus `--strict-tools` JSON Schema enforcement), with a
  stream-gated text parser that recovers inline tool calls emitted by smaller
  open-weights models without leaking raw JSON to stdout.
- **Hash-anchored & indentation-tolerant editing**: `read_file` formats lines as
  `LINE:HASH|content`; `edit_file` supports exact `old_string` replacement,
  hash-verified `start_anchor`/`end_anchor` spans, accidental prefix stripping,
  whitespace/indentation normalization, and a read-before-edit staleness guard.
- **Tree-sitter structural navigation**: `repo_map` builds compact AST outlines
  ranked by cross-file references, and `find_symbol` jumps to symbol definitions
  (with `LINE:HASH` edit anchors) or AST identifier references across Rust,
  Python, JavaScript, TypeScript, Go, C, C++, and GDScript.
- **Two-stage context compaction & scratch offloading**: Stage 1 deterministically
  masks stale bulky tool outputs at 75% of the context threshold; Stage 2
  summarizes older turns via a cheap `--light-model` while pinning the original
  task. Truncated tool outputs spill redacted full text to `.cricket/scratch/`
  for selective inspection.
- **KV-cache prefix auditing**: freezes session-start prompt metadata, injects
  nested subdirectory `CRICKET.md`/`AGENTS.md` instructions via tool outputs
  instead of mutating the system prompt, supports `--prompt-cache-key`, and
  reports prefix busts and cache hit rates via `/cache` and turn receipts.
- **Progressive-disclosure skills, docs, hooks, and MCP**: loads instruction-only
  `SKILL.md` packages on demand (`load_skill`), greps vendored reference docs in
  `~/.cricket/docs` (`search_docs`), runs user-global `pre_tool_use` /
  `post_tool_use` hooks, and connects allowlisted stdio MCP servers (`--mcp`)
  with deferred `mcp_search` discovery.
- **Layered safety & isolation**: unified diff/command approval previews,
  declarative `--allow`/`--deny` glob rules (`permissions.json`), path
  confinement (`--confine`), Linux `bubblewrap` OS sandboxing (`--sandbox`),
  isolated `--worktree` branches, and per-turn `/undo`.
- **Durable verification, receipts, and claim checking**: SHA-256 source
  snapshots and crash checkpoints enforce deterministic checks before completion,
  print a harness-observed receipt (`--receipt text|json|off`), and optionally
  cross-check assistant prose claims via TypeSafe Jev (`--judge`).

## Installation

```bash
git clone https://github.com/Sysex89/cricket
cd cricket
make dist          # build release + install onto your PATH
```

`make dist` (alias `make install`) builds the release binary (requires **Rust
1.89+**), installs it to `~/.local/bin/cricket`, symlinks the `cricket-run`
wrapper next to it, and seeds `~/.cricket/docs` (see
[Reference docs](#reference-docs)). Override the location with `PREFIX` or
`BINDIR`:

```bash
make dist PREFIX=/usr/local        # -> /usr/local/bin/cricket  (may need sudo)
make uninstall                     # remove the binary + wrapper (keeps your data)
```

Plain cargo also works if you only want the binary:

```bash
cargo build --release && cp target/release/cricket /usr/local/bin/cricket
# or
cargo install --path .
```

## Quick Start

Set your API key and run:

```bash
export LLM_API_KEY="your-mistral-key"
cricket            # interactive mode (default), uses mistral-small-latest
```

Single command, then exit:

```bash
cricket -c "what does src/agent.rs do?"
cricket --worktree -c "add a doc comment to the run_turn function"
```

Inspect tools or invoke one deterministically without any API key:

```bash
cricket --list-tools
cricket -c "repo_map(path='src', max_files=10)"
```

## How it works

When you type a request, Cricket sends it to the model along with a lean set of
tool definitions. The model either answers directly or requests tool calls;
Cricket executes them (running contiguous read-only calls concurrently up to 4
at a time), feeds the results back, and loops (up to `--max-iterations`, default
10) until the model produces a verified final answer.

You can also call any registered tool directly with `tool(arg='value')` syntax,
bypassing the LLM while still flowing through policy, approval, verification,
and receipt tracking.

### Cheap / open-weights models

Smaller models don't always emit well-formed `tool_calls`. Cricket advertises a
focused tool set, optionally enforces `--strict-tools` JSON schemas, and falls
back to parsing tool calls out of free text (Mistral's `[TOOL_CALLS]` marker,
fenced ```` ```json ```` blocks, and bare JSON) when structured tool calls are
absent.

To counter first-turn *hedging* ("which project do you mean?"), Cricket folds a
frozen top-level snapshot of the working directory into the system prompt, uses
a low default temperature (`0.2`), and **forces a tool call on the first turn**
(disable with `--no-force-first-tool`).

### Reprompting (`--reprompt`)

With `--reprompt`, Cricket makes one extra text-only model call on the first
turn to sharpen a terse request into a concrete, **scope-preserving** task
statement with testable acceptance criteria, printing it before acting.

## Configuration

### Command Line Options

```
Usage: cricket [OPTIONS] [COMMAND]

Commands:
  auth    Manage provider authentication and inspect key resolution
          (auth login [<provider>] [--no-browser] | auth status | auth logout <provider>)
  local   Probe local Ollama and llama.cpp (llama-server) runtimes
          (local [status | ollama | llamacpp])

Options:
  -p, --path <DIRECTORY>            Codebase directory (default: current directory)
      --provider <PROVIDER>         LLM provider [default: mistral]
                                    [possible values: mistral, openai, ollama]
      --model <MODEL>               Model to use [default: mistral-small-latest]
      --light-model <MODEL>         Smaller model for light tasks like compaction
                                    (default on Mistral: ministral-3b-2512)
  -a, --api-key <API_KEY>           API key for the provider [env: LLM_API_KEY]
      --api-url <API_URL>           Override the provider endpoint [env: LLM_API_URL]
      --max-tokens <N>              Max tokens in a response [default: 4096]
      --temperature <T>             Sampling temperature [default: 0.2]
      --timeout <SECS>              Timeout for LLM API requests in seconds [default: 30]
      --max-iterations <N>          Max model<->tool round trips per turn [default: 10]
  -y, --yes                         Auto-approve destructive tool calls
      --plan                        Start in read-only plan mode
      --no-stream                   Disable streaming output
      --strict-tools                Send OpenAI-style strict JSON schemas for tools
      --prompt-cache-key <KEY>      Opt-in prompt cache routing key for OpenAI-compatible APIs
      --worktree [<NAME>]           Run inside an isolated git worktree (branch cricket/<name>)
      --resume <SESSION_ID>         Resume a saved session by id
      --continue                    Resume the most recently updated session
      --list-sessions               List saved sessions and exit
      --no-save                     Do not auto-save the session
      --no-compact                  Disable automatic conversation compaction
      --compact-threshold <TOKENS>  Context-token threshold for compaction (Stage 1 masking
                                    triggers at 75%; default: 6000)
      --no-force-first-tool         Don't force a tool call on the first turn
      --confine                     Restrict all tool file access to the -p directory
      --sandbox                     Run shell, smoke_run, and git inside a Linux bubblewrap
                                    (bwrap) OS sandbox (implies --confine; fails closed)
      --sandbox-allow-network       Allow network access inside --sandbox
      --no-shell                    Disable bash, smoke_run, git tools, and MCP servers
      --reprompt                    Sharpen a terse first request before acting on it
      --no-verify                   Disable the verify-before-done gate
      --verify-cmd <CMD>            Override verify gate command (e.g. "cargo test")
      --receipt <FORMAT>            Per-turn receipt: text, json, or off [default: text]
      --judge <MODE>                Optional TypeSafe Jev receipt claim checker [default: off]
                                    [possible values: off, shadow, on]
      --judge-url <URL>             TypeSafe Jev API endpoint URL [env: TYPESAFE_API_URL]
      --judge-model <MODEL>         TypeSafe Jev model name [default: jev-1.14.0]
      --judge-api-key <KEY>         TypeSafe Jev API key [env: TYPESAFE_API_KEY]
      --mcp <SERVER_NAME>           Connect an allowlisted stdio MCP server from
                                    ~/.cricket/mcp.json (repeatable)
      --allow <RULE>                Always allow matching tool calls (repeatable,
                                    e.g. --allow "bash(cargo test:*)")
      --deny <RULE>                 Always deny matching tool calls (repeatable,
                                    overrides --allow and -y)
      --list-tools                  List available tools and exit
  -v, --verbose                     Enable verbose logging
  -i, --interactive                 Start in interactive mode (default)
  -c, --command <COMMAND>           Execute a single command and exit
  -h, --help                        Print help
  -V, --version                     Print version
```

### Persistent Config (`~/.cricket/config.toml`)

Optional defaults can be stored in `~/.cricket/config.toml` (`$CRICKET_HOME/config.toml`),
or saved from inside the REPL with `/setup save` (written atomically with `0o600`
permissions; symlinks are rejected). Precedence is strictly:

**CLI flags > environment variables > `config.toml` > compiled defaults.**

```toml
provider = "mistral"          # mistral | openai | openrouter | ollama | llamacpp
model = "devstral-small-latest"
compact_threshold = 24000
```

### Environment Variables

- `LLM_API_KEY` — API key for the LLM provider.
- `LLM_API_URL` — custom API endpoint URL.
- `CRICKET_PROVIDER` / `CRICKET_MODEL` — default provider and model overrides.
- `CRICKET_HOME` — base directory for Cricket data (default: `~/.cricket`).
- `CRICKET_VERIFY` — project verification command override (below `--verify-cmd`,
  above `.cricket/verify`).
- `CRICKET_OBS` — enable JSONL span/trace observability (`1`/`true` writes to
  `$CRICKET_HOME/obs.jsonl` or `./cricket-obs.jsonl`, or pass an explicit file path).
- `TYPESAFE_API_URL` / `TYPESAFE_API_KEY` — endpoint and key for `--judge`.

### API key resolution

Cricket resolves the API key in this order, using the first non-empty match
(always trimmed of trailing whitespace):

1. `--api-key`/`-a` or `LLM_API_KEY`.
2. `key.<provider>` (e.g. `key.mistral`) in the original project root, then in
   `~/.cricket` (`$CRICKET_HOME`).
3. A generic `key` file in the same two locations.

### Project instructions & progressive-disclosure skills

- **Root & nested instructions**: Cricket loads `CRICKET.md`, `AGENTS.md`, or
  `.cricket.md` (first non-empty match, 8,000-char cap) from the project root
  into the system prompt. Subdirectory instruction files along touched paths are
  injected once per directory (4,000-char cap) into file/search tool outputs so
  the system prompt stays byte-stable for KV caching.
- **Skills (`SKILL.md`)**: Drop instruction-only skills into
  `~/.cricket/skills/<dir>/SKILL.md` (user-global) or
  `<project>/.cricket/skills/<dir>/SKILL.md` (project override) with optional
  `name`/`description` YAML frontmatter. Cricket lists up to 30 short skill
  summaries in the system prompt and exposes `load_skill(name="...")` so full
  instructions (up to 8,000 chars) are loaded only when relevant.

### Reference docs

`make dist` creates `~/.cricket/docs` (`$CRICKET_HOME/docs`) — a greppable local
store for personal notes and vendored text API docs (e.g. `sdl3/`, `godot4/`).
When non-empty and not running under `--confine`, Cricket advertises a dedicated
`search_docs` tool and nudges the model to check local docs before guessing
library signatures.

## Interactive mode

```bash
cricket
```

All interactive meta-commands require a leading `/`. Bare words (even `quit` or
`exit`) are passed straight to the model, and unknown `/foo` commands are rejected
locally with nearest-command suggestions. Press `Ctrl-C` during an active turn to
cancel cleanly, or `Ctrl-D` to exit.

| Command | Description |
|---------|-------------|
| `/help` | Show available commands and shortcuts |
| `/about` | Show the Orbitron `"Cricket L I"` banner, version, and active environment |
| `/model [list\|discover\|<id>]` | Inspect, list curated presets, discover live models, or hot-swap mid-session |
| `/auth [status\|login\|logout]` | Inspect or manage provider authentication |
| `/local [status\|ollama\|llamacpp]` | Probe local Ollama and `llama-server` instances |
| `/setup [save]` | Inspect active configuration or persist defaults to `config.toml` (`0o600`) |
| `/plan [on\|off\|status]` | Enter/leave read-only plan mode (offers execution after producing a plan) |
| `/tools` | List available tools |
| `/sessions` | List saved sessions |
| `/resume <id\|latest>` | Resume a saved session by id (or `latest`) |
| `/new` | Start a fresh session (preserves pending workspace verification) |
| `/save` | Save the current session to disk |
| `/compact` | Mask stale tool outputs and summarize older history now |
| `/undo` | Revert file-tool edits (`write_file`, `edit_file`, `delete_file`) from the last turn |
| `/cache` | Show KV-cache prefix hashes, bust reasons, and hit rate |
| `/status` | Show session, model, context usage, sandbox, and verification status |
| `/permissions` | Show active allow/deny rules and isolation flags |
| `/clear` | Clear the terminal screen |
| `/quit`, `/exit` | Exit interactive mode (`Ctrl-D` also exits) |
| `! <command>` | Execute a shell command directly in `-p` (honors `--no-shell` & `--sandbox`) |
| *anything else* | A natural-language request or an explicit `tool(...)` call |

## Isolation, Permissions, Hooks, and MCP

### Confinement (`--confine`), OS Sandbox (`--sandbox`), and Worktrees (`--worktree`)

- **`--confine`**: In-process path guard. Every tool `path` and shell/git `cwd`
  is resolved against `-p` and rejected if it escapes via absolute paths, `..`,
  or symlinks. Recursive listings/searches skip symlinks; `search_docs` is
  disabled. Combine with **`--no-shell`** to disable `bash`, `smoke_run`, Git
  helpers, and MCP servers entirely, or use `scripts/cricket-run <folder>`.
- **`--sandbox`** (Linux `bubblewrap`): Kernel-level namespace sandbox for
  `bash`, `smoke_run`, and `git` (automatically enables `--confine` and fails
  closed if `bwrap` or unprivileged user namespaces are unavailable). Unshares
  all namespaces including network by default (opt in with
  `--sandbox-allow-network`), binds system paths and Rust toolchains read-only,
  mounts an isolated tmpfs `$HOME` (`/sandbox-home`), mounts the project root
  read-write, and masks top-level project secret files (`key.*`, `.env*`) to
  `/dev/null`.
- **`--worktree [<NAME>]`**: Creates an isolated linked git worktree on branch
  `cricket/<slug>` under `<repo-parent>/.cricket-worktrees/` (compatible with
  `--sandbox`). Clean, unadvanced worktrees auto-remove on exit; dirty or
  committed worktrees are preserved with inspection/cleanup commands.

### Approvals & Permission Rules (`--allow` / `--deny`)

Destructive tools prompt with a concrete diff or command preview (`[y/N/a(ll session)/e(dits session)]`).
Declarative glob rules evaluate deny-first before prompting:

- CLI flags: `--allow "bash(cargo test:*)"`, `--allow "edit_file(src/**)"`,
  `--deny "bash(rm -rf*)"`.
- Disk config: `~/.cricket/permissions.json` (`{"allow": [...], "deny": [...]}`)
  and repository `.cricket/permissions.json` (**`deny` rules only** — repository
  `allow` entries are ignored so untrusted repos cannot self-approve tools).

File tools block `key`, `key.*`, and real `.env` variants (including symlink
aliases). Child processes receive an allowlisted environment without API keys,
and known key values are redacted from tool outputs, previews, hooks, receipts,
and diagnostics.

### Lifecycle Hooks & Allowlisted MCP Servers

- **Hooks (`~/.cricket/hooks.json`)**: Loaded exclusively from `CRICKET_HOME`
  (never from target repos). Supports pipe-delimited tool matchers (`"*"` or
  `"edit_file | write_file"`) for `pre_tool_use` (exit `0` allow, exit `2` block,
  other/timeout fail-closed) and `post_tool_use` (appends redacted stdout/stderr
  notes back into the tool observation).
- **MCP (`~/.cricket/mcp.json` + `--mcp <SERVER>`)**: Connects explicitly
  requested stdio MCP servers from user-global config. Rather than bloating
  every turn with external schemas, Cricket advertises `mcp_search` to discover
  and unlock `mcp__<server>__<tool>` proxies on demand. Every proxied MCP tool
  is treated as destructive unless explicitly `--allow`'d.

## Sessions, Compaction, Scratch Offloading, and KV Caching

- **Sessions**: Auto-saved atomically as private JSON files under
  `~/.cricket/sessions/` with 128-bit OS-random IDs and a process-lifetime
  exclusive writer lock (`--list-sessions`, `--continue`, `--resume <ID>`,
  `--no-save`).
- **Two-stage compaction & scratch spill**: Oversized tool outputs spill their
  full redacted contents to `<root>/.cricket/scratch/<session_id>/` (up to 20
  files / 10 MiB, cleaned up on session reset/resume) with inline `read_file`
  pointers. When context reaches 75% of `--compact-threshold` (default 6,000
  tokens), Stage 1 masks older bulky tool outputs in place; at 100%, Stage 2
  summarizes older history with `--light-model` while keeping the initial user
  task and recent tail verbatim.
- **KV-cache audit**: Run `/cache` in the REPL (or inspect `cache_busts` and
  `cached_tokens` in receipts / `CRICKET_OBS`) to monitor `(system_prompt, tools)`
  prefix stability and provider cache hit rates.

## Verification accounting, Receipts, and Claim Checking

The harness tracks source edits and detects source changes around `bash`/Git
calls via SHA-256 workspace snapshots, writing durable pre-operation checkpoints
before every mutating call or verifier. Before finishing, pending files must be
covered by a passing check: `--verify-cmd` > `CRICKET_VERIFY` > `.cricket/verify`
> auto-detection (`cargo check`, `make`, `go build ./...`, `tsc --noEmit`,
Godot, or per-file Python/shell/JS checks). Interrupted runs require a full
rescan and fresh checks on resume.

After every turn, Cricket emits a **receipt** (`--receipt text|json|off`) built
solely from harness observations: per-file diffstats, checks executed, files
remaining unverified, token/cache usage, and duration. With `--judge shadow|on`
(configured via `TYPESAFE_API_URL` and `TYPESAFE_API_KEY`), Cricket additionally
evaluates the model's final prose with TypeSafe Jev (`jev-1.14.0`, fail-open)
and flags claims of edits or passing tests when no edit or check was observed.

## Tools Reference

| Tool | Description | Key parameters |
|------|-------------|----------------|
| `read_file` | Read file content in `LINE:HASH\|content` format | path, offset, limit |
| `edit_file` | Targeted replace via `old_string` or `start_anchor`/`end_anchor` (destructive) | path, old_string, new_string, replace_all, start_anchor, end_anchor |
| `write_file` | Create or overwrite a whole file (destructive) | path, content, overwrite |
| `list_files` | List directory contents (skips symlinks & build dirs when recursive) | path, recursive, pattern |
| `delete_file` | Delete a file (destructive) | path |
| `grep` | Regex search across files | pattern, path, max_matches, recursive, case_sensitive, include, exclude |
| `repo_map` | Tree-sitter AST outline of symbols with line spans & reference ranking | path, max_files, max_symbols_per_file |
| `find_symbol` | Jump to symbol definitions (`LINE:HASH` bodies) or AST references | name, mode (`definition`\|`references`), path, max_results |
| `search_docs` | Search vendored reference docs in `~/.cricket/docs` (not `--confine`d) | query, subdir, max_matches |
| `load_skill` | Load full `SKILL.md` instructions for an indexed skill | name |
| `mcp_search` | Search and unlock tools from connected `--mcp` servers | query |
| `bash` | Run a shell command with process-group timeout cleanup (destructive) | command, timeout, cwd |
| `smoke_run` | Run a program briefly to catch startup/runtime crashes (destructive) | command, timeout, cwd |
| `git` | Run an allowlisted git command without a shell | command, timeout, cwd |
| `git_status`, `git_diff`, `git_log`, `git_add`, `git_commit` | Specialized git helpers (`status`/`diff`/`log` allowed in `--plan` mode) | see `--list-tools` |

## Supported LLM Providers & Retries

| Provider | Default Endpoint | Tool calling | Streaming |
|----------|------------------|--------------|-----------|
| **Mistral** (`mistral`) | `https://api.mistral.ai/v1/chat/completions` | native + text fallback | yes |
| **OpenAI-compatible** (`openai`) | `https://api.openai.com/v1/chat/completions` | native + text fallback | yes |
| **Ollama** (`ollama`) | `http://localhost:11434/api/chat` | native + text fallback | yes |

Point `--provider openai --api-url <url>` at any OpenAI-compatible server
(OpenRouter, vLLM, `llama-server`). Transient transport errors and HTTP 408,
429, 5xx, and 529 responses retry up to 3 attempts with jitter, `Retry-After` /
`retry-after-ms` parsing, and an overall deadline (including pre-stream setup
before response bytes are emitted).

## Architecture

```
cricket/
├── Cargo.toml
├── Makefile                  # build / test / dist / eval
├── evals/                    # 16-task isolated eval suite (pass@1, pass@k, pass^k)
├── scripts/
│   └── cricket-run           # Wrapper: run against another folder, confined, repo key
└── src/
    ├── main.rs               # CLI entry point, subcommands, worktree setup, REPL
    ├── agent.rs              # Agent loop, batching, compaction, undo, verify gate
    ├── banner.rs             # Orbitron "Cricket L I" quadrant, Kitty RGBA & SVG renderer
    ├── catalog.rs            # Curated model presets, live discovery & local probes
    ├── commands.rs           # Strict '/' command router, suggestions & '!' shell parser
    ├── config.rs             # Config, config.toml loader/saver, system prompt & scoped instructions
    ├── cache_audit.rs        # KV-cache prefix stability & hit-rate auditor
    ├── hooks.rs              # Global pre_tool_use / post_tool_use hook runner
    ├── judge.rs              # Optional TypeSafe Jev receipt claim checker
    ├── mcp.rs                # Allowlisted stdio MCP client & deferred mcp_search
    ├── permissions.rs        # Deny-first glob permission rules & session approvals
    ├── preview.rs            # Unified diff & command approval previews
    ├── receipt.rs            # Per-turn harness receipt (changes, checks, tokens)
    ├── router.rs             # Main vs. light model routing
    ├── sandbox.rs            # --confine path guard & Linux bwrap OS sandbox
    ├── security.rs           # Secret-path filtering, key redaction, child env
    ├── session.rs            # Atomic locked session persistence & checkpoints
    ├── skills.rs             # Progressive-disclosure SKILL.md catalog & loader
    ├── worktree.rs           # Automatic isolated git worktree sessions
    ├── obs/
    │   └── mod.rs            # CRICKET_OBS JSONL span & trace logging
    ├── llm/
    │   ├── mod.rs            # CancelToken, message/request/usage types
    │   └── providers.rs      # Mistral, OpenAI-compatible, Ollama + retries/SSE
    └── tools/
        ├── mod.rs            # Tool trait, registry, explicit tool(...) parser
        ├── ast.rs            # Tree-sitter multi-language symbol & ref extractor
        ├── docs_tools.rs     # search_docs: grep ~/.cricket/docs
        ├── file_tools.rs     # LINE:HASH reads & anchored/fuzzy edits
        ├── git_tools.rs      # Shell-free allowlisted git tools
        ├── grep_tools.rs     # Bounded regex file search
        ├── map_tools.rs      # repo_map: reference-ranked AST outlines
        ├── offload.rs        # .cricket/scratch/ spill files for large outputs
        ├── shell_tools.rs    # Process-group bounded bash & smoke_run
        └── symbol_tools.rs   # find_symbol: definitions & AST references
```

## Development & Evals

```bash
make build                                    # cargo build --release
make test                                     # cargo test
python3 -m unittest evals.test_runner         # offline eval-runner regressions
./evals/run.sh --jobs 4 --trials 3            # live evals with pass@k and pass^k
```

## License

MIT License
