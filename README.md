<p align="center">
  <img src="assets/cricket-li.svg" alt="Cricket L I" width="420">
</p>

# Cricket - A CLI Coding Agent

A Rust-based CLI coding agent that navigates and modifies codebases by letting
an LLM drive filesystem, AST, shell, git, skill, and MCP tools. It is tuned to
run reliably on cheap, open-weights models (Mistral, OpenRouter, local Ollama,
`llama.cpp` / `llama-server`, and OpenAI-compatible servers) without giving up
strong harness guarantees.

## Features

- **Full-screen `ratatui` TUI & clean plain mode**: interactive TTY sessions
  open an alternate-buffer TUI with the Orbitron `"Cricket L I"` welcome card,
  streaming markdown transcript, collapsible tool/reasoning blocks, scrollable
  diff approval modal (`[y/n/a/e]`), `/` command & `@` file fuzzy popups,
  interactive `/model` / `/sessions` / `/local` pickers, multi-line
  bracketed-paste composer, and live telemetry footer. `-c`, pipes, `--no-tui`,
  and `--receipt json` stay on a clean plain-text frontend with zero ANSI bleed.
- **Agentic tool-calling loop**: parallel batching for contiguous read-only
  calls, scoped `Ctrl-C` turn cancellation, interleaved `reasoning_content` /
  `thinking` preservation across active tool loops, a bounded depth-1 read-only
  `explore` subagent, a persisted `update_plan` checklist, a loop guard that
  nudges before it stops, and a progress report when a turn is cut off.
- **Native function calling + text fallback**: supports Mistral, OpenAI-compatible
  endpoints (including OpenRouter OAuth 2.0 PKCE login), Ollama (explicit
  `options.num_ctx` and `/api/show` capability checks), and dedicated
  `llama.cpp` (`llama-server` with `"cache_prompt": true`, `/props` `n_ctx`
  auto-scaling, and `--jinja` diagnostics), plus `--strict-tools` and a
  stream-gated text fallback parser.
- **Hash-anchored editing & instant syntax sensor**: `read_file` formats lines as
  `LINE:HASH|content`; `edit_file` supports exact `old_string` replacement,
  hash-verified `start_anchor`/`end_anchor` spans, accidental prefix stripping,
  whitespace/indentation normalization, a read-before-edit staleness guard, and
  immediate post-edit Tree-sitter syntax warnings.
- **Tree-sitter structural navigation**: `repo_map` builds compact AST outlines
  ranked by cross-file references, and `find_symbol` jumps to symbol definitions
  (with `LINE:HASH` edit anchors) or AST identifier references across Rust,
  Python, JavaScript, TypeScript, Go, C, C++, and GDScript.
- **Two-stage context compaction & scratch offloading**: Stage 1 deterministically
  masks stale bulky tool outputs and older turns' reasoning blocks at 75% of the
  context threshold; Stage 2 summarizes older turns via `--light-model` while
  pinning the original task and active plan checklist. Truncated tool outputs
  spill redacted full text to `.cricket/scratch/` for selective inspection.
- **KV-cache prefix auditing & static MCP routing**: freezes session-start prompt
  metadata, injects nested subdirectory `CRICKET.md`/`AGENTS.md` instructions via
  tool outputs instead of mutating the system prompt, routes discovered MCP tools
  through a static `mcp_call(tool, arguments)` tool (zero `tools_changed` cache
  busts), supports `--prompt-cache-key`, and reports prefix busts and cache hit
  rates via `/cache` and turn receipts.
- **Progressive-disclosure skills, docs, hooks, and MCP**: loads instruction-only
  `SKILL.md` packages on demand (`load_skill`), greps vendored reference docs in
  `~/.cricket/docs` (`search_docs`), runs user-global `pre_tool_use` /
  `post_tool_use` hooks, and connects allowlisted stdio MCP servers (`--mcp`).
- **Layered safety, isolation & git-tree `/undo`**: unified diff/command approval
  previews, declarative `--allow`/`--deny` glob rules (`permissions.json`), path
  confinement (`--confine`), Linux `bubblewrap` OS sandboxing (`--sandbox`) with
  recursive project secret masking, isolated `--worktree` branches, and off-index
  `git write-tree` `/undo` covering `bash`/codegen edits across `--resume`.
- **Durable verification, receipts, and Jev guardrails**: SHA-256 source
  snapshots and crash checkpoints enforce deterministic checks before completion,
  print a harness-observed receipt (`--receipt text|json|off`), and optionally
  cross-check assistant prose claims and triage verify-gate failures (`code` vs.
  `environment`) via TypeSafe Jev (`--judge`).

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
cargo install --path . --root /usr/local     # -> /usr/local/bin/cricket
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
at a time), feeds the results back, and loops until the model produces a verified
final answer.

Two things can end a turn early:

- **Going in circles.** After 3 steps in a row that only repeat earlier calls with
  the same results (one call over and over, or a few in rotation), Cricket tells
  the model to try something else. After 6 it stops the turn.
- **The step limit**, `--max-iterations` (default 50, doubled while an
  `update_plan` checklist has unfinished items).

Either way the model gets one last request, without tools, to report what is done
and what is left. The turn still counts as failed (`-c` exits with an error), and
the report stays in the conversation, so you can reply "continue".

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
  local   Probe local Ollama, llama.cpp, and saved remote GPU endpoints
          (local [status | ollama | llamacpp | tailscale | add <url> | remove <name>] | --tailscale)

Options:
  -p, --path <DIRECTORY>            Codebase directory (default: current directory)
  -e, --endpoint <NAME>             Connect to a saved `[endpoints.<name>]` profile [env: CRICKET_ENDPOINT]
      --provider <PROVIDER>         LLM provider [default: mistral]
                                    [possible values: mistral, openai, ollama, llamacpp]
      --model <MODEL>               Model to use [default: mistral-small-latest]
      --light-model <MODEL>         Smaller model for light tasks like compaction
                                    (default on Mistral: ministral-3b-2512)
      --num-ctx <TOKENS>            Context window override for local providers (Ollama default: 16384)
  -a, --api-key <API_KEY>           API key for the provider (overrides env & auth.json)
      --api-url <API_URL>           Override the provider endpoint [env: LLM_API_URL]
      --max-tokens <N>              Max tokens in a response, thinking included
                                    [default: 16384]; lower it if a model refuses that many
      --temperature <T>             Sampling temperature [default: 0.2]; left out for models
                                    that only accept their own
      --timeout <SECS>              Timeout for LLM API requests in seconds [default: 30];
                                    long replies get extra time
      --max-iterations <N>          Max model<->tool round trips per turn [default: 50]
  -y, --yes                         Auto-approve destructive tool calls
      --plan                        Start in read-only plan mode
      --no-tui                      Use the plain line-oriented REPL instead of the full-screen TUI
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
                                    triggers at 75%; default: based on the model's
                                    context size, or 6000 if unknown)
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
      --judge <MODE>                Optional TypeSafe Jev claim checker & verify-failure triage [default: off]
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
  -v, --verbose                     Enable verbose logging (the TUI hides logs; add 2>FILE to
                                    keep them)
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
model = "ministral-8b-2512"
compact_threshold = 24000

[endpoints.home-gpu]
url = "https://winpc-ts.tailnet.ts.net"
provider = "llamacpp"         # llamacpp | ollama | openai (vLLM, SGLang, llama-swap, Aperture)
model = "qwen3-coder-30b"
num_ctx = 32768

[endpoints.lab-ssh]
provider = "llamacpp"
ssh = "alice@lab-gpu"
remote_port = 8080
```

Add remote GPUs automatically with `cricket local add <host-or-url>` (or
`/local add <host-or-url>`), discover online Tailscale peers with
`cricket local --tailscale`, and connect with `cricket -e home-gpu` or
`/local use home-gpu`. Optional bearer tokens are stored in `~/.cricket/auth.json`
under `endpoint.<name>`.

### Environment Variables

- `LLM_API_KEY` (and provider-specific `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`,
  `OPENAI_API_KEY`) — API key overrides for the LLM provider.
- `LLM_API_URL` — custom API endpoint URL.
- `CRICKET_PROVIDER` / `CRICKET_MODEL` / `CRICKET_NUM_CTX` / `CRICKET_NO_TUI` —
  default provider, model, local context window, and plain-REPL overrides.
- `CRICKET_HOME` — base directory for Cricket data (default: `~/.cricket`).
- `CRICKET_VERIFY` — project verification command override (below `--verify-cmd`,
  above `.cricket/verify`).
- `CRICKET_OBS` — enable JSONL span/trace observability (`1`/`true` writes to
  `$CRICKET_HOME/obs.jsonl` or `./cricket-obs.jsonl`, or pass an explicit file path).
- `TYPESAFE_API_URL` / `JEV_API_KEY` / `TYPESAFE_API_KEY` — endpoint and key for `--judge`.

### Authentication & API key resolution

Run `cricket auth login openrouter` for client-secret-free OpenRouter OAuth 2.0
`S256` PKCE login (with `--no-browser` fallback for SSH), or `cricket auth login
<provider>` for raw-mode masked key paste validated against `/v1/models`.
Credentials are stored atomically with `0o600` permissions in
`~/.cricket/auth.json` (symlinks rejected, registered for runtime redaction).

Cricket resolves API keys in strict order (first non-empty match):

1. `--api-key`/`-a`
2. Environment variables (`LLM_API_KEY`, then provider-specific `MISTRAL_API_KEY`
   / `OPENROUTER_API_KEY` / `OPENAI_API_KEY`; for Jev: `JEV_API_KEY` > `TYPESAFE_API_KEY`)
3. `~/.cricket/auth.json` (`$CRICKET_HOME/auth.json`)
4. Legacy `key.<provider>` then generic `key` in the project root, then `$CRICKET_HOME`.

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
| `/local [status\|ollama\|llamacpp\|tailscale\|add\|use\|remove]` | Probe local & saved GPU endpoints, add/remove remote GPUs, or discover Tailscale peers |
| `/setup [save]` | Inspect active configuration or persist defaults to `config.toml` (`0o600`) |
| `/plan [on\|off\|status]` | Enter/leave read-only plan mode (offers execution after producing a plan) |
| `/tools` | List available tools |
| `/sessions [search\|rename\|delete]` | List, search, rename, or delete saved sessions (interactive picker in TUI with `Ctrl-R` / `Ctrl-D`) |
| `/resume <id\|latest>` | Resume a saved session by id (or `latest`) |
| `/new` | Start a fresh session (preserves pending workspace verification) |
| `/save` | Save the current session to disk |
| `/compact` | Mask stale tool outputs and summarize older history now |
| `/diff` | Open scrollable workspace git diff viewer (secret-redacted) |
| `/copy [<n>\|reply]` | Copy latest/Nth code block (or last reply) to clipboard via OSC 52 (`Ctrl-Y` in TUI) |
| `/undo [preview]` | Preview and confirm reverting the last turn (off-index git tree in git repos, surviving `--resume`, or file-tool snapshots outside git) |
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
  read-write, and recursively masks project secret files (`key.*`, `.env*`,
  `auth.json`, private keys) across subdirectories to `/dev/null`.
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

The model's `bash` and `smoke_run` refuse a command that names such a file, also
through a wildcard, a symlink or `cd`. That stops a model from reaching for `cat`,
not a program that finds the file by itself: use `--sandbox` for that. Your own
`! <cmd>` is not checked.

### Lifecycle Hooks & Allowlisted MCP Servers

- **Hooks (`~/.cricket/hooks.json`)**: Loaded exclusively from `CRICKET_HOME`
  (never from target repos). Supports pipe-delimited tool matchers (`"*"` or
  `"edit_file | write_file"`) for `pre_tool_use` (exit `0` allow, exit `2` block,
  other/timeout fail-closed) and `post_tool_use` (appends redacted stdout/stderr
  notes back into the tool observation).
- **MCP (`~/.cricket/mcp.json` + `--mcp <SERVER>`)**: Connects explicitly
  requested stdio MCP servers from user-global config. Rather than bloating or
  mutating tool schemas mid-session, Cricket advertises static `mcp_search` and
  `mcp_call(tool, arguments)` tools from turn 0 (zero `tools_changed` KV-cache
  busts). Every `mcp_call` invocation is treated as destructive unless
  explicitly `--allow`'d.

## Sessions, Compaction, Scratch Offloading, and KV Caching

- **Sessions**: Auto-saved atomically as private JSON files under
  `~/.cricket/sessions/` with 128-bit OS-random IDs and a process-lifetime
  exclusive writer lock (`--list-sessions`, `--continue`, `--resume <ID>`,
  `--no-save`).
- **Two-stage compaction & scratch spill**: Oversized tool outputs spill their
  full redacted contents to `<root>/.cricket/scratch/<session_id>/` (up to 20
  files / 10 MiB, cleaned up on session reset/resume) with inline `read_file`
  pointers. When context reaches 75% of `--compact-threshold`, Stage 1 masks older bulky tool outputs in place; at 100%, Stage 2
  summarizes older history with `--light-model` while keeping the initial user
  task, the current request and the recent tail verbatim. Each masking pass makes
  the provider re-process part of the prompt instead of reading it from its cache,
  so Stage 1 waits until it can free a quarter of the threshold, unless Stage 2 is
  about to run. The default threshold comes from the model's preset. For other
  hosted models it is a quarter of the context size listed at `/v1/models`, between
  4,000 and 32,000 tokens, or 6,000 if none is listed.
- **KV-cache audit**: Run `/cache` in the REPL (or inspect `cache_busts` and
  `cached_tokens` in receipts / `CRICKET_OBS`) to monitor `(system_prompt, tools)`
  prefix stability and provider cache hit rates.

## Verification accounting, Receipts, and Claim Checking

The harness tracks source edits and detects source changes around `bash`/Git
calls via SHA-256 workspace snapshots, writing durable pre-operation checkpoints
before every mutating call or verifier. Before finishing, every pending file must
pass a check, in two rounds:

1. **Does it build or start?** `cargo check`, `make`, `go build ./...`,
   `tsc --noEmit`, Godot, or a per-file Python/shell/JS check.
2. **Do the project's tests pass?** Whichever of these covers the changed files:

| Files | Test command | Needs |
|-------|--------------|-------|
| Rust | `cargo test --quiet` | root `Cargo.toml` |
| Go | `go test ./...` | `go.mod` and a `_test.go` file |
| Python | `python3 -B -m pytest -q`, or `unittest discover` without pytest | a `test_*.py` or `*_test.py` file; like the per-file run, uses `.venv` or `venv` if present |
| JS/TS | `npm`, `pnpm`, `yarn` or `bun` `test` | a `test` script in `package.json` |
| C/C++ | `make test` | a `test` target in the `Makefile` |

A failure goes back to the model with the raw output. If the tests still fail and
the model has changed nothing since, the turn ends as unverified, so tests that
were already failing do not trap it in a loop. A test run may take 300 seconds.

`--verify-cmd` > `CRICKET_VERIFY` > `.cricket/verify` replaces both rounds with
your own command, for example `cargo check` where the test suite is slow.
Interrupted runs require a full rescan and fresh checks on resume.

After every turn, Cricket emits a **receipt** (`--receipt text|json|off`) built
solely from harness observations: per-file diffstats, checks executed, files
remaining unverified, token/cache usage, and duration. Its `verified` line names
the evidence: `tests passed`, `ran`, `compiled`, `syntax only` or
`your check passed`, and says why when no test ran:

```
  changed     calc.py                  +2 −0   (created)
  checked     python3 'calc.py'        ok     0.0s
  checked     python3 -B -m pytest -q  ok     0.2s
  verified    1/1 files · tests passed
```

In JSON, each change has `checked_by` and each check has `kind` (`syntax`,
`compile`, `run`, `custom` or `test`). Git commits made during the turn get a
`committed` row, or `commits` in JSON. With `--judge shadow|on`
(configured via `TYPESAFE_API_URL` and `JEV_API_KEY`/`TYPESAFE_API_KEY`, or
`cricket auth login jev`), Cricket runs two fail-open TypeSafe Jev
(`jev-1.14.0`) classifiers. If the key or the endpoint is missing, it says so at
startup and runs without them:

- **Receipt claim checker**: evaluates final prose and flags claims of edits or
  passing tests when no edit, commit or check was observed.
- **Verify-gate failure triage**: classifies failing verify checks and test runs
  as `code` defects (continue fixing) vs. `environment` issues (missing tool,
  network/registry outage, lock contention, flaky host setup). In `--judge on`,
  environment failures stop retry loops immediately, keep files honestly
  `unverified`, and surface actionable host guidance; `--judge shadow` logs
  triage telemetry to `CRICKET_OBS` without altering agent behavior.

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
| `explore` | Bounded depth-1 read-only subagent for multi-file codebase exploration | question, path |
| `update_plan` | Maintain a structured plan checklist persisted across compaction & resume | items |
| `mcp_search` | Search and unlock tools from connected `--mcp` servers | query |
| `mcp_call` | Invoke an unlocked MCP tool without mutating tool schemas (destructive) | tool, arguments |
| `bash` | Run a shell command with process-group timeout cleanup (destructive) | command, timeout, cwd |
| `smoke_run` | Run a program briefly to catch startup/runtime crashes (destructive). One that needs a display runs on a virtual one if `xvfb-run` is installed, and otherwise counts as not checked. There is no keyboard input, so a program that asks for some passes at that point | command, timeout, cwd |
| `git` | Run an allowlisted git command without a shell | command, timeout, cwd |
| `git_status`, `git_diff`, `git_log`, `git_add`, `git_commit` | Specialized git helpers (`status`/`diff`/`log` allowed in `--plan` mode) | see `--list-tools` |

## Supported LLM Providers & Retries

| Provider | Default Endpoint | Tool calling | Streaming |
|----------|------------------|--------------|-----------|
| **Mistral** (`mistral`) | `https://api.mistral.ai/v1/chat/completions` | native + text fallback | yes |
| **OpenAI-compatible** (`openai`) | `https://api.openai.com/v1/chat/completions` | native + text fallback | yes |
| **Ollama** (`ollama`) | `http://localhost:11434/api/chat` (`num_ctx` default `16384`) | native + text fallback | yes |
| **llama.cpp** (`llamacpp`) | `http://127.0.0.1:8080/v1/chat/completions` (`cache_prompt: true`) | native + text fallback | yes |

Point `--provider openai --api-url <url>` at any OpenAI-compatible server
(OpenRouter, vLLM), or run `cricket local` / `/local` to discover and configure
local Ollama and `llama-server` instances automatically. Transient transport errors and HTTP 408,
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
    ├── main.rs               # CLI entry point, auth/local subcommands, worktree, TUI/REPL dispatch
    ├── agent.rs              # AgentEvent loop, batching, compaction, explore, plan, undo, verify gate
    ├── auth.rs               # Atomic 0o600 auth.json store, OpenRouter OAuth PKCE & masked login
    ├── banner.rs             # Orbitron "Cricket L I" quadrant, Kitty RGBA & SVG renderer
    ├── catalog.rs            # Curated model presets & live /v1/models + /api/tags discovery
    ├── commands.rs           # Strict '/' command router, suggestions & '!' shell parser
    ├── config.rs             # Config, config.toml loader/saver, [endpoints.*], system prompt
    ├── endpoints.rs          # Self-hosted/remote GPU auto-probing, Tailscale peers & SSH tunnels
    ├── cache_audit.rs        # KV-cache prefix stability & hit-rate auditor
    ├── git_undo.rs           # Off-index GIT_INDEX_FILE + git write-tree /undo snapshots
    ├── hooks.rs              # Global pre_tool_use / post_tool_use hook runner
    ├── judge.rs              # Optional TypeSafe Jev claim checker & verify-failure triage
    ├── local.rs              # Ollama /api/show + llama-server /props discovery & wizard
    ├── mcp.rs                # Allowlisted stdio MCP client & static mcp_search / mcp_call
    ├── permissions.rs        # Deny-first glob permission rules & session approvals
    ├── preview.rs            # Unified diff & command approval previews
    ├── receipt.rs            # Per-turn harness receipt (changes, checks, tokens)
    ├── router.rs             # Main vs. light model routing
    ├── sandbox.rs            # --confine path guard & Linux bwrap OS sandbox
    ├── security.rs           # Secret-path filtering, runtime key redaction, child env
    ├── session.rs            # Atomic locked session persistence, plan & checkpoints
    ├── skills.rs             # Progressive-disclosure SKILL.md catalog & loader
    ├── test_suite.rs         # Finds the project's test command & judges its output
    ├── ui.rs                 # Typed async AgentEvent stream & PlainFrontend
    ├── worktree.rs           # Automatic isolated git worktree sessions
    ├── tui/                  # Full-screen ratatui + crossterm TUI (mod/app/clipboard/markdown/render)
    ├── obs/
    │   └── mod.rs            # CRICKET_OBS JSONL span & trace logging
    ├── llm/
    │   ├── mod.rs            # CancelToken, message/reasoning/request/usage types
    │   └── providers.rs      # Mistral, OpenAI-compatible, Ollama, llama.cpp + retries/SSE
    └── tools/
        ├── mod.rs            # Tool trait, registry, explicit tool(...) parser
        ├── agent_tools.rs    # Depth-1 read-only explore subagent & update_plan checklist
        ├── ast.rs            # Tree-sitter multi-language symbol, ref & syntax checker
        ├── docs_tools.rs     # search_docs: grep ~/.cricket/docs
        ├── file_tools.rs     # LINE:HASH reads, anchored/fuzzy edits & post-edit syntax sensor
        ├── git_tools.rs      # Shell-free allowlisted git tools
        ├── grep_tools.rs     # Bounded regex file search
        ├── map_tools.rs      # repo_map: reference-ranked AST outlines
        ├── offload.rs        # .cricket/scratch/ spill files for large outputs
        ├── shell_tools.rs    # Process-group bounded bash, smoke_run & user '! <cmd>'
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
