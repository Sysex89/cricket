# Polyglot exercises: MiniCPM5 in Cricket and in mini-swe-agent

What 34 Python exercises show about where Cricket loses work, and what to change.
`polyglot.py` runs the comparison; [README.md](README.md) describes how.

## Summary

- Cricket solved 16 of 34 exercises within two attempts, none at the first.
  mini-swe-agent solved 11, five of them at the first. One pass cannot say which is
  better: a gap of this size appears by chance about one time in six.
- **Cricket's `verified` cannot be relied on here.** Of 46 answers it marked `verified`,
  34 failed the exercise's tests. Without project tests, the check only proves that
  the file runs.
- **Cricket stops early.** Its median first attempt took 173 seconds and 15,000 output
  tokens, against 421 seconds and 32,000 for mini-swe-agent.
- **Summaries of long conversations get lost.** 28 of the 37 that reached their
  512-token limit came back empty and were dropped without a warning.
- The next changes, in order: fix the summaries, build the completion check, then stop
  long searches that lead nowhere.

## Setup

| | |
|---|---|
| Model | MiniCPM5-15B-A2.5B, Q4_K_M, `llama-server` b13808 on an RTX 2060 12 GB |
| Exercises | The 34 Python exercises of Aider's polyglot benchmark (`7e0611e`) |
| Cricket | Commit `74f6800`, judge off, compaction from 20,000 tokens |
| mini-swe-agent | Its default configuration, which has no compaction |
| Same for both | Task text, temperature 1.0, 32,768-token context, 12,000 tokens per reply, 50 steps, 10 minutes per attempt |
| Attempts | Two. The second starts from the first answer and sees the test errors |
| Isolation | No network except the model server, 2 GB of memory, hidden tests |

## Results

| | Cricket | mini-swe-agent |
|---|---|---|
| Solved at the first attempt | 0 | 5 |
| Solved at the second attempt | 16 | 6 |
| **Solved in total** | **16 of 34** | **11 of 34** |
| Attempts made | 68 | 63 |
| Attempts out of time | 12 | 19 |
| Attempts that overflowed the context | 0 | 10 |
| Total time | 303 min | 441 min |

Nine exercises were solved by both, seven only by Cricket, two only by mini-swe-agent
and 16 by neither. The chance figures come from an exact sign test on the exercises
where the two differ: p = 0.18 for the totals (7 against 2) and p = 0.06 for first
attempts (0 against 5).

## Findings

### 1. Most first attempts could not have passed

Reading each request beside the failed tests gives two groups:

| Why Cricket's first answer failed | Exercises |
|---|---|
| It broke something the request states | 10 |
| It only missed names, types or messages that the hidden tests reveal | 24 |

In the second group, for example, `book-store` wants cents where the request speaks of
dollars, and `connect` wants an empty string where Cricket returned `None`. No check
could have caught those. The first group is where a better Cricket can gain at the first
attempt: `affine-cipher`, `beer-song`, `bowling`, `dominoes`, `pig-latin`,
`scale-generator`, `sgf-parsing`, `simple-linked-list`, `transpose` and `zebra-puzzle`.
mini-swe-agent solved four of these ten at the first attempt. The split is one reader's
judgement, and a few cases are close.

### 2. `verified` says too little

| Receipt | First attempts | of these passed | Second attempts | of these passed |
|---|---|---|---|---|
| `verified` | 29 | 0 | 17 | 12 |
| `unverified`, `failed` or `pending` | 2 | 0 | 9 | 3 |
| None, out of time | 3 | 0 | 8 | 1 |

The five wrong `verified` answers at the second attempt (`bottle-song`, `grep`,
`hangman`, `phone-number`, `poker`) are the worst case: the request contained the
failing tests' output, so there was something concrete to check against.

Running the request's own examples is not enough either. Eight of the ten answers in the
first group have examples to run, and four of them (`affine-cipher`, `bowling`,
`pig-latin`, `scale-generator`) pass every one while breaking a stated rule.

### 3. Summaries are lost to thinking

`summarize` in `src/agent.rs` allows 512 tokens. MiniCPM5 thinks before it writes and can
use them all, which leaves no summary. Cricket then drops the result without a warning,
keeps the full conversation and tries again at a later step.

- 28 summaries were lost, in 13 of 68 attempts.
- The lost calls took about four minutes in total. Each also pushed the conversation out
  of the server's cache, so about 20,000 tokens had to be read again.
- The time is small. The larger risk is that the model keeps working in a crowded context. How many
  exercises that cost is not known.

### 4. Second attempts search too much

| Share of Cricket's output tokens | First attempts | Second attempts |
|---|---|---|
| Steps that only search the system or git history | 19% | 35% |
| Tokens beyond 4,000 in a single reply | 17% | 17% |
| Tokens before the first edit | 36% | 46% |

The second request names the failing tests, and the model goes looking for them:
`find / -name "connect_test.py"`, `git fsck`, `git cat-file`. The second attempt at
`transpose` wrote 45,000 tokens without an edit. The loop guard does not notice, because it
only counts repeated steps. The shares come from pattern matching on
the commands, so they are approximate.

## What to change

Each change is measured on its own with these exercises, then on another language.

1. **Fix the summaries.** Turn thinking off for that call where the server allows it,
   leave more room where it does not, warn when a summary is empty, and do not retry at
   every step. It comes first because it is small and would blur later measurements.
2. **Build the completion check.** The model writes a test from the request alone, in a
   fresh context, with inputs of its own for every stated rule. At the first attempt it
   can help with at most 10 of the 34 exercises; at the second, the pasted errors give it
   something to check in every one. It also makes `verified` mean more. The generated
   test can itself be wrong, so the receipt labels it as generated.
3. **Notice a lack of progress.** Nudge the model after several steps in a row that only search or think,
   even when no two are the same.
4. **Limit thinking per reply.** Last, because the possible gain is smaller
   and a limit that is too tight could hurt the hard exercises.

The design of the second change is in [next_steps.md](../next_steps.md).

## Limits of this measurement

- One pass at temperature 1.0. A repeat will move several exercises either way.
- One model, one language, small single-file tasks.
- The exercises are public, so the model may have seen solutions in training.
- mini-swe-agent has no compaction, which explains its overflows. A larger context would
  help it more than Cricket.
- `zebra-puzzle` has one fixed answer, and the test errors reveal it. Cricket's pass at the
  second attempt shows nothing.
- An agent can read its own output log inside the sandbox. It contains no answers.

## Every exercise

Seconds per attempt; "time" means the 10 minutes ran out. An answer is graded even then,
so `book-store` and `connect` each have one pass at the limit.

| Exercise | Cricket 1 | Cricket 2 | mini 1 | mini 2 |
|---|---|---|---|---|
| `affine-cipher` | fail 354 | **pass** 289 | **pass** 325 |  |
| `beer-song` | fail 90 | fail 440 | fail 373 | fail 226 |
| `book-store` | fail 146 | **pass** time | fail time | fail 266 |
| `bottle-song` | fail 162 | fail 26 | fail 241 | fail 143 |
| `bowling` | fail 57 | fail time | fail 472 | fail time |
| `connect` | fail 424 | **pass** 170 | fail time | **pass** time |
| `dominoes` | fail 84 | **pass** 587 | **pass** 401 |  |
| `dot-dsl` | fail 211 | fail 136 | fail 535 | fail 208 |
| `food-chain` | fail 75 | fail 173 | fail 105 | fail 466 |
| `forth` | fail 169 | fail time | fail time | fail 538 |
| `go-counting` | fail time | fail 311 | fail time | fail time |
| `grade-school` | fail 77 | **pass** 105 | fail 279 | **pass** 306 |
| `grep` | fail 188 | fail 261 | fail 365 | fail time |
| `hangman` | fail 122 | fail 305 | fail 260 | fail time |
| `list-ops` | fail 54 | **pass** 482 | fail 111 | fail 201 |
| `paasio` | fail 121 | fail 502 | fail 589 | fail 527 |
| `phone-number` | fail 223 | fail 140 | fail 531 | **pass** 127 |
| `pig-latin` | fail 93 | **pass** 158 | **pass** 253 |  |
| `poker` | fail 115 | fail 91 | fail time | **pass** 269 |
| `pov` | fail time | **pass** 138 | fail time | fail time |
| `proverb` | fail 232 | **pass** 284 | fail 430 | fail 168 |
| `react` | fail 189 | fail time | fail 489 | fail 491 |
| `rest-api` | fail 187 | fail time | fail 258 | fail time |
| `robot-name` | fail 374 | **pass** 45 | **pass** 449 |  |
| `scale-generator` | fail 192 | **pass** 303 | fail time | fail 510 |
| `sgf-parsing` | fail time | fail time | fail time | fail time |
| `simple-linked-list` | fail 240 | fail time | fail 476 | fail 595 |
| `transpose` | fail 177 | fail time | fail 204 | fail time |
| `tree-building` | fail 190 | **pass** 117 | fail 412 | fail 456 |
| `two-bucket` | fail 151 | **pass** 93 | fail 218 | **pass** 447 |
| `variable-length-quantity` | fail 107 | **pass** 20 | fail 311 | **pass** 307 |
| `wordy` | fail 168 | **pass** 76 | fail 307 | fail 228 |
| `zebra-puzzle` | fail 67 | **pass** 108 | **pass** 215 |  |
| `zipper` | fail 568 | fail time | fail time | fail time |
