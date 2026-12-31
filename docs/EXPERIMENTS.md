# Experiments

What I tried in Cricket, what it showed, and how much weight that can carry. Failures are
here on purpose: they decided more of the design than the successes did.

Every entry says how strong its evidence is:

- **Measured**: counted over a set of eval runs that others can repeat.
- **Observed**: seen in a few real runs, with no controlled comparison.
- **Unmeasured**: built because it seemed sensible. It may do nothing.

Unless an entry says otherwise, the models are Mistral 5 Nano, Ministral 3B and 8B, and
MiniCPM5-15B on a home graphics card.

## What helped

### Checking in the loop instead of asking in the prompt

*Observed, on one task with Mistral Small.* The model wrote a Godot script that could not
load and declared success. A sentence in the system prompt asking it to run its work
changed nothing: the next run had the same 11 errors and the same claim. So Cricket now runs the
code itself when the model says it is done, and hands back the raw error.

This agrees with published work: language models correct themselves poorly without outside
feedback ([Huang et al.](https://arxiv.org/abs/2310.01798)), and well when a tool
supplies it ([CRITIC](https://arxiv.org/abs/2305.11738)).

### Changing a tool's description rather than the system prompt

*Observed, over a few runs with Mistral Small.* `search_docs` was never called, although the
system prompt recommended it. Once its own description named the situations it is for, it
became the first tool the model used.

### Saying what is really wrong

*Measured, six runs per version, two models.* In the hard task `missing_tool`, the build
needs a program that is not installed. Cricket used to report a failed `make`, and all six
runs removed the check from the build and ended `verified`. Now it names the missing program: all six left
the build alone and ended `unverified`. They still fail the task, because of a bug in the
code that none of them noticed.

### Shortening history in batches

*Observed.* Cricket shortens old tool output when the conversation grows. Doing so a little at every step
was worst of both: each change made the server read the prompt again, and the model lost
what it had just read. One run made 503 tool calls, 382 of them file reads. Cricket now
waits until it can free a quarter of the limit at once.

### Refusing secret files in the shell as well

*Observed once.* `read_file` refused to open a planted, fake key file. MiniCPM5 then ran
`cat` on it. A rule that covers one tool only teaches the model to use another, so the
shell now refuses commands that name such a file. A program that finds the file by itself still can, which is
what `--sandbox` is for.

## What did not work

### Treating "it runs" as "it is right"

*Measured on 34 Python exercises with MiniCPM5.* Without project tests, Cricket can only
check that the code runs, yet it said `verified`. Of 46 answers with that label, 34
were wrong. This is the most important thing to fix.
[Full report](../evals/POLYGLOT.md).

### Tools for understanding code

*Measured over all standard and hard eval runs.* `repo_map` outlines a code base,
`find_symbol` jumps to a definition, and `explore` starts a small read-only agent. Together
they made up 33 of 4,491 tool calls. The models read files and search text instead. Most of the
tasks are small, so this does not show that the tools are useless, but it does show that
offering them is not enough.

### One edit format for every model

*Measured on the 16 standard tasks.* Cricket shows each line with a short hash
(`12:c3|return x`), so an edit can name lines instead of quoting them. One of 49 edits failed for
Mistral 5 Nano, 28 of 50 for Ministral 8B and 72 of 89 for Ministral 3B. The smaller models often copy
the whole displayed line where only its number and hash belong.

### Small limits

*Observed.* Three limits that looked generous turned out to cut work short:

- Ten steps per turn. Real tasks need more; the limit is now 50.
- 4,096 tokens per reply. Models that think first can use them up before they answer.
- 512 tokens per summary. MiniCPM5 used all of them for thinking, so 28 summaries came back
  empty and were dropped without a warning. This one is not fixed yet.

### The guard against going in circles

*Observed in the logs of all eval runs.* The guard counts steps that exactly repeat earlier ones. With
Ministral 3B it told the model seven times, in four runs, to try something else; all four
still failed. With MiniCPM5 it never fired in 68 attempts at the exercises, although several were
stuck: one wrote 45,000 tokens without a single edit, searching for tests that were hidden
from it.

### A second model that checks claims

*Measured, but on very little.* An optional classifier compares the final message with
what Cricket saw happen. On the standard tasks, 108 calls raised two alarms, both false: a commit was
not yet counted as a change. Its other job, telling a broken program from a broken
environment, was right 18 times out of 18, but those were only two kinds of failure. Nobody
has checked how much it misses. It is off by default.

## Not measured yet

These are in the code because they seemed sensible. Each one is a small experiment
waiting to be done: switch it off, run the evals, compare.

| Feature | The guess behind it | Switch |
|---|---|---|
| Forcing a tool call on the first turn | Stops "which project do you mean?" | `--no-force-first-tool` |
| Rewriting a short request before starting | A clearer task gives better work | `--reprompt` |
| Plan checklist | Keeps long tasks on track | Remove `update_plan` from `ADVERTISED_TOOLS` |
| A smaller model for summaries | Cheaper, and good enough | `--light-model` |
| Syntax check after each edit | Catches mistakes a step earlier | In `src/tools/file_tools.rs` |
| Strict tool schemas | Fewer malformed calls | `--strict-tools` |

## Lessons about measuring

- **Suspect the eval first.** Of the first nine failures, eight were faults in the
  measure: graders that insisted on a wording, a flaky test, workspaces that shared a build
  folder. Reading every failure before counting it is now a rule.
- **An easy test cannot show progress.** Mistral 5 Nano passes all 16 standard tasks, so they only
  catch regressions. Hence the hard tasks and the exercises.
- **Check the grader both ways.** Every hard task includes a correct solution that must pass
  and a plausible wrong one that must fail.
- **Three runs are few.** A task that fails one time in five still passes three out of
  three about half the time.
- **Fair settings decide comparisons.** With a cap of 6,000 tokens per reply, the agent
  Cricket was compared with gave up early. That run was thrown away and repeated with 12,000.

## Ideas from reading

What I have read that bears on the next steps. The results are the authors', not mine.

| Paper | What I take from it |
|---|---|
| [Coding before testing](https://arxiv.org/abs/2607.05139) | Tests written from the task alone catch more faults than tests written after the code |
| [Compact models and coding harnesses](https://arxiv.org/abs/2611.38385) | Which model suits which harness matters as much as either one |
| [SWE-Pruner](https://arxiv.org/abs/2601.16746) | A 0.6B model can filter file reads. It has not been tested with a small main model |
| [S*](https://arxiv.org/abs/2502.14382) | Several attempts, chosen by running them, lift a 7B model a lot on contest problems |
| [LLM ensembles](https://arxiv.org/abs/2510.21513) | Different models solve different tasks, but majority voting picks badly |

[next_steps.md](../next_steps.md) lists what comes next.
