<p align="center">
  <img src="assets/cricket-li.svg" alt="cricket" width="420">
</p>

# cricket

[![CI](https://github.com/Sysex89/cricket/actions/workflows/ci.yml/badge.svg)](https://github.com/Sysex89/cricket/actions/workflows/ci.yml)

A coding agent for the terminal, written in Rust. It is made for small models, the kind
you can run at home or rent for next to nothing.

I use it to try out ideas about agents and see which ones hold up. Expect rough edges.
Things change often and some of them don't work.

```
$ cricket -c "write calc.py so that the tests pass"
...
  changed     calc.py                  +2 −0   (created)
  checked     python3 'calc.py'        ok     0.0s
  checked     python3 -B -m pytest -q  ok     0.2s
  verified    1/1 files · tests passed
```

## Features

- reads, searches and edits files, runs shell commands and git
- runs your code and your tests before it calls a task done
- asks before it changes anything, with a diff
- `/undo`
- works with Ollama, llama.cpp, Mistral, OpenRouter and anything that speaks the OpenAI API
- full-screen UI, or plain text for scripts and pipes
- MCP servers, hooks, skills
- optional sandbox (Linux, uses bubblewrap)

## Install

You need Rust 1.89 or newer. I only test on Linux.

```bash
git clone https://github.com/Sysex89/cricket
cd cricket
make install
```

This puts `cricket` in `~/.local/bin`. Use `make install PREFIX=/usr/local` to put it
somewhere else and `make uninstall` to get rid of it.

## Usage

With a local model:

```bash
cricket local            # looks for Ollama and llama-server
cricket --provider ollama --model qwen2.5-coder:7b
```

With a hosted one:

```bash
export MISTRAL_API_KEY=...
cricket
```

Run a single request and exit:

```bash
cricket -c "why does the date parser fail on leap years?"
```

You can also call the tools yourself, no model or key needed:

```bash
cricket --list-tools
cricket -c "repo_map(path='src/router.rs')"
```

Type `/help` once you are inside. All the options, config files and commands are in
[docs/USAGE.md](docs/USAGE.md).

## Hacking

Fork it and break things. [docs/DESIGN.md](docs/DESIGN.md) explains how the loop works,
where everything is and how to add a tool (about 40 lines).

Some places to start:

- take a tool away from the model: `ADVERTISED_TOOLS` in `src/agent.rs`
- reword a tool's description in `src/tools/` and watch the model change its habits
- change what gets forgotten in long sessions: `maybe_compact`
- change when a task counts as done: `run_verify_gate`

Run the tests with `make test`. To see if a change made the agent any better, run the evals
before and after:

```bash
./evals/run.sh --provider ollama --model qwen2.5-coder:7b --trials 3 --timeout-scale 5
```

See [evals/README.md](evals/README.md) for the tasks and
[evals/BASELINE.md](evals/BASELINE.md) for scores.

## Notes

I keep a log of what I tried in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). A few things
from it:

- Asking a small model to check its own work did nothing. Running the check for it did.
- Code that runs is often still wrong. In one test, 34 of the 46 answers cricket marked as
  verified were wrong, because there were no project tests to run.
- I wrote three tools for finding your way around a code base. The models hardly touch them.

## TODO

- write a test from the request when the project has none
- fix summaries that come back empty with models that think first
- notice when the model is stuck but not repeating itself
- more edit formats, the smallest models trip over the current one
- split up `src/agent.rs`, it got huge

More in [next_steps.md](next_steps.md).

## Contributing

Issues and pull requests are welcome. If you tried something and it didn't work, I'd like to
hear about that too.

## License

MIT, see [LICENSE](LICENSE). The Orbitron font in `assets/` is under the
[SIL Open Font License](assets/Orbitron/OFL.txt).
