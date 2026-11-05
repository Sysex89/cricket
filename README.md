# Cricket - A CLI Coding Agent

A Rust-based CLI coding agent that navigates and modifies codebases by letting
an LLM drive a set of tools. It is tuned to run well on cheap, open-weights
models (Mistral, local Ollama) without giving up core agent features.

## Features

- **Agentic tool-calling loop**: the model decides which tools to call, sees the
  results, and iterates until the task is done — not a fixed script.
- **Native function calling** for Mistral, OpenAI, and Ollama, with a **text
  fallback parser** that recovers tool calls emitted inline by smaller
  open-weights models (so cheap models keep working).
- **Streaming output** by default, so responses appear as they are generated.
- **Tools**: read/edit/write/list/delete files, grep search, shell commands, and
  git. `edit_file` does targeted find-and-replace so the model doesn't rewrite a
  whole file to change one line.
- **Project instructions**: a `CRICKET.md` (or `AGENTS.md`) at the project root is
  folded into the system prompt automatically.
- **Build-artifact aware**: recursive `grep`/`list_files` skip `.git`, `target`,
  `node_modules`, and similar directories.
- **Bounded shell**: `bash` enforces a real timeout and kills runaway commands.
- **Approval prompts** before destructive actions (write, delete, shell).
- **Sessions**: conversations auto-save to disk and can be resumed.
- **Automatic compaction**: long histories are summarized instead of silently
  truncated, to stay within small context windows.
- **Token accounting**: per-call and per-session token usage is reported.
- **Interactive REPL** with command history, plus a single-command mode.

## Installation

```bash
git clone https://github.com/Sysex89/cricket
cd cricket
make dist          # build release + install onto your PATH
```

`make dist` (alias `make install`) builds the release binary, installs it to
`~/.local/bin/cricket`, symlinks the `cricket-run` wrapper next to it, and
creates a reference-docs directory at `~/.cricket/docs` (see
[Reference docs](#reference-docs)). Override the location with `PREFIX` or
`BINDIR`:

```bash
make dist PREFIX=/usr/local        # -> /usr/local/bin/cricket  (may need sudo)
make uninstall                     # remove the binary + wrapper (keeps your data)
```

The wrapper is **symlinked**, not copied, so it can still find this repo (and
its API key file) from its real path — keep the clone around after installing.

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
cricket -c "add a doc comment to the run_turn function"
```

Just inspect tools without any API key:

```bash
cricket --list-tools
cricket -c "list_files(path='src')"     # explicit tool call, no LLM needed
```

## How it works

When you type a request, Cricket sends it to the model along with a lean set of
tool definitions. The model either answers directly or asks to call tools;
Cricket executes them, feeds the results back, and loops (up to
`--max-iterations`, default 10) until the model produces a final answer.

You can also call a tool directly with `tool(arg='value')` syntax, which bypasses
the model — handy for quick, deterministic operations.

### Cheap / open-weights models

Smaller models don't always emit well-formed `tool_calls`. Cricket advertises a
small, terse tool set to save tokens and keep them focused, and falls back to
parsing tool calls out of free text (it understands Mistral's `[TOOL_CALLS]`
marker, fenced ```json blocks, and bare JSON) when the structured field is
missing.

Cheap models also tend to *hedge* — asked "what is this project about?" they
reply "which project do you mean?" instead of just looking. To counter this,
Cricket folds a snapshot of the working directory into the system prompt and
**forces a tool call on the first turn** of each request, so the model inspects
the codebase it already has access to before answering. The default sampling
temperature is low (0.2) for the same reason: consistent tool-use decisions.
Disable the forced first call with `--no-force-first-tool`.

### Reprompting (`--reprompt`)

With `--reprompt`, Cricket makes one extra model call on the first turn to rewrite
a terse request into a tighter task statement — adding sensible defaults and
testable acceptance criteria — and prints it before acting. It is deliberately
**scope-preserving**: it sharpens intent without inventing features or files. (An
unconstrained "expand into a full spec" reprompt does the opposite — it balloons a
"small game" into a multi-module project — which is why this is opt-in and
constrained.) Example: `minesweeper in python3 with tkinter` becomes "Write a
Python 3 Minesweeper game using Tkinter with a 9x9 grid, 10 mines… and display a
win/lose message when the game ends."

## Configuration

### Command Line Options

```
Usage: cricket [OPTIONS]

Options:
  -p, --path <DIRECTORY>      Codebase directory (default: current directory)
      --provider <PROVIDER>   LLM provider [default: mistral]
                              [possible values: mistral, openai, ollama]
      --model <MODEL>         Model to use [default: mistral-small-latest]
      --light-model <MODEL>   Smaller model for light tasks like compaction
                              (default on Mistral: ministral-3b-2512)
  -a, --api-key <API_KEY>     API key for the provider [env: LLM_API_KEY]
      --api-url <API_URL>     Override the provider endpoint [env: LLM_API_URL]
      --max-tokens <N>        Max tokens in a response [default: 4096]
      --temperature <T>       Sampling temperature [default: 0.2]
      --max-iterations <N>    Max model<->tool round trips per turn [default: 10]
  -y, --yes                   Auto-approve destructive tool calls
      --plan                  Start in read-only plan mode
      --no-stream             Disable streaming output
      --resume <SESSION_ID>   Resume a saved session by id
      --continue              Resume the most recently updated session
      --list-sessions         List saved sessions and exit
      --no-save               Do not auto-save the session
      --no-compact            Disable automatic conversation compaction
      --no-force-first-tool   Don't force a tool call on the first turn
      --confine               Restrict all tool file access to the -p directory
      --no-shell              Disable bash, smoke_run, and all git tools
      --reprompt              Sharpen a terse first request before acting on it
      --no-verify             Disable the verify-before-done gate
      --verify-cmd <CMD>      Override verify gate command (e.g. "make test")
      --receipt <FORMAT>      Per-turn receipt: text, json, or off [default: text]
      --list-tools            List available tools and exit
  -v, --verbose               Enable verbose logging
  -i, --interactive           Start in interactive mode (default)
  -c, --command <COMMAND>     Execute a single command and exit
  -h, --help                  Print help
  -V, --version               Print version
```

### Environment Variables

- `LLM_API_KEY` — API key for the LLM provider.
- `LLM_API_URL` — custom API endpoint URL.
- `CRICKET_HOME` — base directory for Cricket data (default: `~/.cricket`).

### API key resolution

Cricket resolves the API key in this order, using the first match:

1. The `--api-key`/`-a` flag or the `LLM_API_KEY` environment variable.
2. A `key.<provider>` file (e.g. `key.mistral`) in the project root, then in
   `~/.cricket` (or `$CRICKET_HOME`).
3. A generic `key` file in the same two locations.

Drop your key in `key.mistral` at the project root and Cricket will pick it up —
no flag needed. Key files are read verbatim and **trimmed**, so a trailing
newline won't break authentication. Add `key`, `key.*` to your `.gitignore` so
secrets aren't committed.

### Project instructions

If a `CRICKET.md` file exists at the root of the codebase, its contents are
appended to the system prompt on every turn — use it for project-specific
conventions, the build/test commands, or anything you'd otherwise have to repeat.
`AGENTS.md` and `.cricket.md` are accepted as fallbacks (first match wins), and
the file is capped so it can't dominate the prompt budget.

```markdown
<!-- CRICKET.md -->
- Run `cargo test` before declaring a task done.
- Keep functions small; match the surrounding style.
```

### Reference docs

`make dist` creates `~/.cricket/docs` (honors `CRICKET_HOME`) — a greppable doc
store that follows *you* across every project instead of living in one repo. Two
things belong here:

- **Personal notes**: shell snippets, the way you like to deploy, command
  incantations, conventions you keep re-explaining.
- **Vendored library/API docs**: drop in the text source of references the model
  may not know well or have stale knowledge of — the SDL3 wiki, Godot's
  `doc/classes/*.xml`, a library's `.md`/`.rst`/headers. Now *"how do I create a
  window in SDL3?"* is answered from your local copy, not a guess.

When the directory exists and is non-empty, Cricket advertises a dedicated
`search_docs` tool (and tells the model to reach for it first) so a request like
*"find the SDL haptic API"* searches your local copy before falling back on
training knowledge, the system, or the web. A plain system-prompt hint wasn't
enough — cheap models ignore "grep your docs" prose and reach for `find`/`curl`;
a first-class, purpose-named tool is what they actually pick.

Practical notes:

- Grep reads files as UTF-8 text — great for `.md`/`.rst`/`.txt`/`.h`/`.xml`,
  not PDFs or binaries. Vendor the text source, not rendered output.
- It's recursive and reads every file on a *miss*, so for large doc sets use
  subfolders (`docs/sdl3/`, `docs/godot4/`) and keep one topic per file; the
  agent can then grep just the relevant subtree.
- Suppressed under `--confine` (and therefore in `cricket-run`): a session locked
  to someone else's folder can't reach — and isn't told about — your docs.

## Interactive mode

```bash
cricket
```

Commands available at the prompt:

| Command | Description |
|---------|-------------|
| `help`, `?` | Show help |
| `exit`, `quit`, `q` | Exit |
| `clear`, `cls` | Clear the screen |
| `tools` | List available tools |
| `sessions` | List saved sessions |
| `save` | Save the current session to disk |
| `new` | Start a fresh session |
| *anything else* | A natural-language request or an explicit `tool(...)` call |

## Running against another folder

To point Cricket at a project elsewhere while keeping your key in this repo, use
the `scripts/cricket-run` wrapper:

```bash
scripts/cricket-run ~/code/myapp                          # confined to ~/code/myapp
scripts/cricket-run ~/code/myapp -c "what is this about?"
scripts/cricket-run ~/code/myapp --no-shell               # also block bash/git
```

The wrapper reads the key from this repo (`key.mistral`, or `$CRICKET_KEY_FILE`),
passes it via `$LLM_API_KEY`, and launches `cricket --confine -p <folder>`. Symlink
it onto your `PATH` to use it from anywhere:

```bash
ln -s "$(pwd)/scripts/cricket-run" ~/.local/bin/cricket-run
```

### Confinement (`--confine`)

With `--confine`, every path a tool touches is resolved against the `-p`
directory and **rejected if it escapes** — whether via an absolute path, `..`, or
a symlink pointing out of the tree. `bash` and `git` also run with their working
directory inside it. Recursive searches and listings do not follow symlinks. `search_docs` is blocked
under confinement, including explicit calls. Add **`--no-shell`** to block
`bash`, `smoke_run`, and every Git helper at execution time.

These are in-process guards, not an OS sandbox. When enabled, shell commands and
Git can access files outside their working directory. Use an OS sandbox for
untrusted repositories or concurrent hostile filesystem changes. The wrapper
applies `--confine` by default.

## Sessions

Conversations are saved as JSON under `~/.cricket/sessions/` (or
`$CRICKET_HOME/sessions/`) and auto-saved after each turn.

New sessions use 128-bit OS-random IDs; older timestamp IDs remain readable.
Saves write and synchronize a temporary file beside the session, then atomically
replace the JSON. On Unix, the directory entry is synchronized too. New session
files have private permissions on Unix.

A process holds an exclusive session lock from resume or first save until the
session is dropped, replaced with `new`, or the process exits. A second writer
gets an error; listing sessions remains available. The small `.lock` files stay
on disk intentionally and are not themselves evidence of an active session.
Storage and resume failures are reported; a failed resume does not start a fresh
session silently. Session locking requires Rust 1.89 or newer to build.

```bash
cricket --list-sessions          # see saved sessions
cricket --continue               # resume the most recent one
cricket --resume 1718531200      # resume a specific session id
cricket --no-save -c "..."       # run without persisting
```

## Compaction

To stay within small context windows, when a conversation grows past an internal
token threshold Cricket asks the model to summarize the older messages and
replaces them with that summary, keeping the recent turns intact. Disable with
`--no-compact`.

## Token usage

Because the agent re-sends the conversation on every tool round trip, large tool
outputs are the main token cost. Cricket bounds them: `read_file` returns at most
2000 lines by default (request more with `offset`), `bash` output is capped, and
`grep` is limited by `max_matches`. Oversized output is truncated head-and-tail
with a marker. Per-call and per-session token usage is logged (use `-v` for
detail). For compaction, point `--summary-model` at a cheaper model so
summarizing old history costs almost nothing.

### Model routing

Cricket routes work to two model tiers: the main `--model` handles reasoning and
tool use, while a smaller `--light-model` handles auxiliary tasks such as
compaction summaries. On Mistral the light tier defaults to `ministral-3b-2512`
(a small, cheap model that still supports function calling); on other providers
it falls back to the main model unless you set `--light-model` explicitly. As
more lightweight functionality is added, it will route through the same tier.

## Safety / approvals

Tools that can modify your system — `write_file`, `delete_file`, and `bash` —
prompt for confirmation before running:

```
⚠  Cricket wants to run a potentially destructive operation:
   edit_file(new_string="fn b() { todo!() }", old_string="fn b() {}", path="lib.rs")

   edit lib.rs
   --- a/lib.rs
   +++ b/lib.rs
   @@ -1,3 +1,3 @@
    fn a() {}
   -fn b() {}
   +fn b() { todo!() }
    fn c() {}

   Proceed? [y/N]
```

The prompt shows the concrete change, not just the arguments: a unified diff for
`edit_file` and overwriting `write_file` calls, the full content of a new file,
the line count for `delete_file`, and the complete command for `bash`,
`smoke_run`, and `git`. The preview is computed from the current file without
running the tool, and it mirrors the tool's own rules, so an `edit_file` whose
`old_string` is missing or ambiguous is labelled as a call that will fail.
Previews are cut at 60 lines.

Pass `-y`/`--yes` to auto-approve (useful for non-interactive runs). Read-only tools (`read_file`, `list_files`, `grep`, and specialized Git queries)
never prompt. Freeform `git` always requires approval; arguments are parsed
without a shell, and specialized Git helpers preserve spaces and quotes.

File tools block `key`, `key.*`, and real `.env` variants (including symlink
aliases). Recursive search skips these files. Child processes inherit an
allowlist of environment variables rather than API credentials; ordinary build
settings such as `HOME`, `PATH`, `CARGO_HOME`, and `RUSTUP_HOME` remain available.
Known API key values are redacted from tool results and diagnostics. This does
not prevent approved code from reading credentials from disk.

Single-command mode exits nonzero on execution errors, denied operations,
iteration exhaustion, or a final answer with unverified changes.

## Verification accounting

The harness tracks successful source edits and detects source-content changes
inside the project around shell/Git calls, even when those calls fail. An
arbitrary successful `smoke_run` does not clear this state. Before finishing,
the harness checks each pending file with a matching project or file checker;
only covered files are cleared. Unverified files remain pending across turns
and saved sessions. Direct `tool(...)` commands use the same gate.

`--verify-cmd`, `CRICKET_VERIFY`, or `.cricket/verify` provides a project-wide
check. Otherwise Rust uses `cargo check`, C/C++ uses `make`, Godot uses its
checker, Python runs briefly, and shell/JavaScript receive syntax checks.
These defaults are not substitutes for a test suite; use `--verify-cmd 'cargo test'`
when that is the intended acceptance check. Unsupported source types are marked
unverified. A failed checker gets a bounded repair opportunity. Final answer
streaming is deferred while changes are pending.

Source-change detection covers known source extensions and build manifests inside
the project, excluding symlinks and dependency/build directories. Sessions save
pending paths, SHA-256 source snapshots, and incomplete-scan state. On resume,
Cricket validates the project root and paths, then detects additions, edits, and
deletions since the saved snapshot. Legacy sessions without metadata require
fresh coverage of their current sources. Unsupported metadata versions and unsafe
paths are rejected. The current run's configuration selects checks; no saved
commands are replayed.

Explicit tool calls and failed operations also save their verification state.
`--no-save` keeps it in memory only; `--no-verify` disables enforcement but still
tracks changes. Starting `new` clears conversation history while preserving
workspace verification obligations.

Before each approved mutating operation, including automatic verifiers, Cricket
saves a durable checkpoint with the operation's tool name. A checkpoint failure
prevents execution. The source state is reconciled and saved again after the
operation, including failure results. `--no-save` explicitly skips these disk
checkpoints.

After an interruption or incomplete scan, recovery requires a complete rescan
and fresh checks covering every known runnable source. A successful rescan alone
cannot restore verified status. Failed or unavailable checks, unsupported source
types, disabled verification, and plan/no-shell mode leave recovery pending.
With no applicable automatic checker, provide a project-wide `--verify-cmd`.
An unfinished tool call receives an explicit unknown-result observation on
resume; saved operations are not automatically replayed.

New verification records use version 2; version-1 records remain readable and
are upgraded by the agent. External writes remain outside snapshot coverage,
and a project rescan cannot clear a known out-of-scope change. Session snapshots
and checks do not isolate the project from concurrent external processes.

## Receipts

After every request Cricket prints a receipt built from what the harness itself
observed, not from the model's answer: files changed (line counts for file-tool
edits, `~` for changes detected around shell/Git calls), checks that ran and
whether they passed (`(model)` marks the model's own `smoke_run`), files still
pending verification with the reason, and token use. `--receipt json` prints it
as one JSON line instead; `--receipt off` hides it. With `CRICKET_OBS` set, each
receipt is also logged. From `cricket -y -c "write_file(path='hello.py', ...)"`:

```
── receipt ─────────────────────────────────────
  changed     hello.py            +1 −0   (created)
  checked     python3 'hello.py'  ok     0.0s
  verified    1/1 files
  tokens      0 in / 0 out · 1 tool call · mistral-small-latest · 0.0s
────────────────────────────────────────────────
```

## Tools Reference

The model is advertised a lean core set; additional specialized git tools are
also available for explicit calls.

| Tool | Description | Key parameters |
|------|-------------|----------------|
| `read_file` | Read file content | path, offset, limit |
| `edit_file` | Find-and-replace an exact snippet in a file (destructive) | path, old_string, new_string, replace_all |
| `write_file` | Write/overwrite a whole file (destructive) | path, content, overwrite |
| `list_files` | List directory contents | path, recursive, pattern |
| `delete_file` | Delete a file (destructive) | path |
| `search_docs` | Search your vendored reference docs in `~/.cricket/docs` (case-insensitive). Only advertised when that dir is non-empty and not `--confine`d. | query, subdir, max_matches |
| `grep` | Search for a regex pattern | pattern, path, max_matches, recursive, case_sensitive, include, exclude |
| `bash` | Run a shell command (destructive) | command, timeout, cwd |
| `smoke_run` | Run a program to catch runtime/startup errors (non-zero exit = fail; still running after the timeout = pass) | command, timeout, cwd |
| `git` | Run a git command | command, timeout, cwd |
| `git_status`, `git_diff`, `git_log`, `git_add`, `git_commit` | Specialized git helpers | see `--list-tools` |

## Supported LLM Providers

All providers speak the OpenAI standard chat/tools format. Cricket is built and
tuned around Mistral and other open-weights models.

| Provider | Endpoint | Tool calling | Streaming |
|----------|----------|--------------|-----------|
| **Mistral** (default) | `https://api.mistral.ai/v1/chat/completions` | native + text fallback | yes |
| **OpenAI-compatible** | `https://api.openai.com/v1/chat/completions` | native + text fallback | yes |
| **Ollama** (local) | `http://localhost:11434/api/chat` | native + text fallback | yes |

Point `--provider openai --api-url <url>` at any OpenAI-standard endpoint (e.g. a
local vLLM/llama.cpp server or a hosted open-weights gateway) to use it.

## Provider retries

Non-streaming calls (including `--no-stream`) use typed failures to decide whether
retrying can help. HTTP 408, 429, and server errors, plus connection failures and
timeouts, receive up to three total attempts with the existing exponential delay.
Other HTTP failures and malformed JSON responses are returned immediately,
regardless of words such as "timeout" in the server's error message.

HTTP status and retry headers are retained separately from redacted diagnostics.
Retry-After scheduling, jitter, an overall retry deadline, and streaming retries
remain future work.

## Architecture

```
cricket/
├── Cargo.toml
├── Makefile            # build / test / dist (install onto PATH)
├── scripts/
│   └── cricket-run     # Wrapper: run against another folder, confined, repo key
└── src/
    ├── main.rs          # CLI entry point and interactive REPL
    ├── config.rs        # Configuration, system prompt, provider headers
    ├── agent.rs         # Agent loop, tool dispatch, approvals, compaction
    ├── receipt.rs       # Per-turn harness receipt (changes, checks, tokens)
    ├── sandbox.rs       # Path confinement for --confine
    ├── session.rs       # Session save/load/list
    ├── llm/
    │   ├── mod.rs       # Message/request/response types, conversation, sinks
    │   └── providers.rs # Provider implementations + tool-call parsing
    └── tools/
        ├── mod.rs       # Tool trait, registry, tool-call parsing
        ├── file_tools.rs
        ├── shell_tools.rs
        ├── grep_tools.rs
        ├── docs_tools.rs   # search_docs: grep ~/.cricket/docs
        └── git_tools.rs
```

## Development

```bash
make build       # cargo build --release
make test        # run the test suite
make dist        # install onto your PATH
cargo run -- -c "list_files(path='src')"
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes
4. Push the branch and open a Pull Request

## License

MIT License
