<p align="center">
  <img src="assets/cricket-li.svg" alt="Cricket L I" width="420">
</p>

# Cricket

A small coding agent for the command line, written in Rust, that I use to find out what
makes agents work with **small models**. I try an idea, measure it, and write down
whether it helped.

It is a workbench, not a product. Some of what is in here works well, some does not, and
some I have not measured yet. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) says which is
which. Fork it, swap a part, and see what happens.

## The idea

Large models recover from a clumsy harness; small ones do not. So Cricket gives the
model as little as possible to get wrong and lets ordinary code check the rest: **the
model proposes, the program verifies.** When the model says it is done, Cricket runs the
code and the project's tests itself, and reports what it saw:

```
  changed     calc.py                  +2 −0   (created)
  checked     python3 'calc.py'        ok     0.0s
  checked     python3 -B -m pytest -q  ok     0.2s
  verified    1/1 files · tests passed
```

This receipt comes from Cricket, never from the model's own account. How far it can be
trusted is one of the open questions below.

## What I have learned so far

| Finding | Evidence |
|---|---|
| Asking a small model to check its work did nothing. Checking it in the loop does | One task, same broken result with and without the request |
| "It runs" is weak proof. Without project tests, 34 of 46 answers marked `verified` were wrong | [34 Python exercises](evals/POLYGLOT.md) |
| The tools built for understanding code are hardly used: 33 of 4,491 calls | All standard and hard eval logs |
| An edit format that suits one model breaks another: 1 of 49 edits failed for Mistral 5 Nano, 72 of 89 for Ministral 3B | Standard evals |
| The measuring goes wrong as often as the agent: 8 of the first 9 failures were faults in my evals | [Lessons about measuring](docs/EXPERIMENTS.md#lessons-about-measuring) |

The numbers are small and mostly come from a few models, so read them as leads.
[EXPERIMENTS.md](docs/EXPERIMENTS.md) has the details, including what backfired.

## Try it

Needs Rust 1.89 or later. Linux is where it is developed and tested.

```bash
git clone https://github.com/Sysex89/cricket
cd cricket
cargo build --release
```

Look at the tools without a model or an API key:

```bash
cargo run --release -- --list-tools
cargo run --release -- -c "repo_map(path='src/router.rs')"
```

Then give it a model. A local one is free:

```bash
cargo run --release -- local                             # finds Ollama and llama-server
cargo run --release -- --provider ollama --model qwen2.5-coder:7b
```

or a hosted one:

```bash
export MISTRAL_API_KEY=...
cargo run --release -- -p ~/some/project -c "why does the date parser fail on leap years?"
```

Cricket asks before it changes a file or runs a command. `--worktree` keeps its edits on a
separate branch, `--sandbox` runs commands without network or access to your home folder
(Linux, needs `bwrap`), and `/undo` takes back the last turn.
[docs/USAGE.md](docs/USAGE.md) covers the rest.

## Fork it and play

Good places to start, roughly from small to large:

| Try | Where | What it could show |
|---|---|---|
| Hide a tool from the model | `ADVERTISED_TOOLS` in `src/agent.rs` | Whether a shorter list helps a small model |
| Reword a tool's description | `description()` in `src/tools/` | How much behaviour lives in that one sentence |
| Notice a model that is stuck without repeating itself | `LOOP_NUDGE_AFTER` in `src/agent.rs` | When to interrupt and when to wait |
| Add a tool of your own | `src/tools/`, about 40 lines | Whether the model picks it up unprompted |
| Replace how long conversations are shortened | `maybe_compact` in `src/agent.rs` | What a model needs to remember |
| Decide differently when work is done | `run_verify_gate` in `src/agent.rs` | How to catch wrong code that runs |

[docs/DESIGN.md](docs/DESIGN.md) explains the loop, the reasons behind each part and how
to add a tool. To see whether a change helped, run the same tasks before and after:

```bash
./evals/run.sh --provider ollama --model qwen2.5-coder:7b --trials 3 --timeout-scale 5
```

[evals/README.md](evals/README.md) describes the three sets of tasks: 16 everyday ones, six
made to go wrong, and 34 public exercises that compare Cricket with another agent. If
you find that one of my conclusions is wrong, I would like to hear about it in an issue.

## Where things are

| | |
|---|---|
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | What I tried, what it showed, what is unmeasured |
| [docs/DESIGN.md](docs/DESIGN.md) | How it works, why, and where to change it |
| [docs/USAGE.md](docs/USAGE.md) | Options, configuration, commands, tools, providers |
| [evals/](evals/README.md) | The tasks, the runners and the results |
| [next_steps.md](next_steps.md) | What I plan to try next |
| [AGENTS.md](AGENTS.md) | Notes for coding agents working on this repository |

## Limits

- Results come from few trials and few models. Nothing here is a general benchmark.
- `src/agent.rs` has grown to 5,300 lines plus its tests. It works, but it is the first
  thing I would split.
- The command sandbox works on Linux only. Without `--sandbox`, an approved command can do
  anything you can.
- Interfaces change whenever an experiment needs them to.

## License

[MIT](LICENSE). The Orbitron font in `assets/` has its own licence, the
[SIL Open Font License](assets/Orbitron/OFL.txt).
