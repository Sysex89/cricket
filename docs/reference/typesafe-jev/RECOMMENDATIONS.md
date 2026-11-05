# Jev integration recommendations for Cricket

Written 2026-11-05 against the compiled code (receipts, approval previews, verify
gate, 16-task eval suite) and the research notes in [README.md](README.md). This
is a design proposal; nothing here is implemented. Official docs are linked, not
restated; confirm API details against them before writing a client.

## Where Jev fits

Jev is a System One model: it answers typed questions (`choice`, `noul`, `score`)
with calibrated probabilities and does not generate text, call tools, or write
code. It is therefore **not** a replacement for `--model`. It fits Cricket at the
points where the harness currently makes a *judgment* with a regex, a heuristic,
or by trusting the cheap model's prose. Cricket's thesis is "LLM proposes,
deterministic harness verifies"; Jev extends the harness's side of that line with
calibrated judgments, not the model's side.

Design rules, derived from Cricket's own findings and Jev's documented limits:

1. **Jev judges, code acts.** Every judgment feeds a branch that already exists in
   code. No judgment may widen what the harness permits: plan mode, `--confine`,
   `--no-shell`, credential-path blocking, and the approval gate stay
   deterministic and run first.
2. **Confidence-gated, fail-open to today's behavior.** Each use has a threshold;
   below it, on timeout, HTTP error, or an invalid answer, Cricket does exactly
   what it does now. Thresholds come from a labeled dataset, not from the docs'
   examples.
3. **Evidence only, filtered in code.** State is the smallest relevant slice: the
   diff hunk, the last 40 lines of checker output, the command string. Never
   whole files, never the conversation, never credentials (extend `security::redact`
   to the TypeSafe key, and keep Jev state out of the obs log unless redacted).
4. **Literal questions.** Jev reads instructions literally. Put every boundary case
   in the criteria; split anything that needs interpretation into two questions
   combined in code. Counting, arithmetic, and path logic stay in code.
5. **Ship in shadow mode first.** A `--judge off|shadow|on` flag. In `shadow`, Jev
   is asked and the answer is logged to obs with the question id, answer,
   confidence, latency, and what the harness actually did. This builds the labeled
   dataset from real sessions at zero behavioral risk.
6. **Pin the model version** (`jev-1.14.0`, not `jev-latest`) so evals compare.

## Candidate integrations, ranked

Each entry names the decision point in code, the question, the action, and how to
measure it. Estimates of value are judgments, not measurements.

### 1. Claim checker in the receipt (recommended first)

- **Decision point:** `finish_receipt` in `src/agent.rs`, after the model's final
  prose and before the receipt is rendered.
- **Problem:** The model routinely says "tests pass" or "I verified it runs" when
  the receipt shows no check ran (see the benchmark notes). Today the receipt
  silently contradicts the prose; the user has to notice.
- **Questions (one request, same state):** state = `{ "answer": <final prose>,
  "checks_run": <receipt.checks command list>, "files_changed": <paths> }`.
  - `noul claims_tests_ran`: "Does `answer` state or imply that tests, a build,
    or the program were run and succeeded?"
  - `noul claims_edits`: "Does `answer` state that files were created or edited?"
- **Action:** display only. If `claims_tests_ran` > 0.8 and `receipt.checks` is
  empty, add a receipt row `claim  "tests pass" — no check ran`. If `claims_edits`
  > 0.8 and `receipt.changes` is empty, add `claim  edits — none observed`. Status
  is unchanged. In `-c` mode the JSON receipt gains a `claims` array.
- **Why first:** zero permission risk, exactly on the product thesis ("prose is a
  claim, the receipt is evidence"), and the eval runner already captures both the
  prose and the receipt, so precision and recall can be measured on the transcripts
  of every eval run without any new labeling tool.
- **Measure:** label 50 to 100 final answers from eval transcripts; report
  precision/recall at the chosen threshold and the false-positive rate on honest
  answers. Target: no false claim rows on receipts with status `verified`.

### 2. Verify-gate failure triage

- **Decision point:** `run_verify_gate`, where a failed check consumes retry budget
  and the raw output is fed back. Today only exit 127 is treated as "environment".
- **Problem:** The environment rabbit-hole. On a missing library or toolchain the
  model runs `ldconfig`, `strace`, blames X11, and burns the whole budget; on a real
  code bug it sometimes gives up and blames the environment instead.
- **Question:** state = `{ "command": ..., "output_tail": <last 40 lines>,
  "diff": <hunk of the file just written, truncated> }`.
  `choice failure_cause` with criteria `code` (a syntax, type, import, or runtime
  error in the written code), `environment` (missing interpreter, library, header,
  permission, display, or network), `test_expectation` (code ran; an assertion or
  expected output differed), `unclear`.
- **Action:**
  - `environment` with confidence > 0.85: do not spend a retry. Accept with the
    unverified note `environment: <first error line>`, and if `search_docs` is
    available, append a nudge naming the missing symbol (code extracts it) so the
    next turn reaches for docs rather than `ldconfig`. This addresses the open
    "search_docs doesn't fire on failing runs" item.
  - `code` or `test_expectation`: current behavior (CRITIC feedback, retry).
  - anything else or below threshold: current behavior.
- **Risk:** a wrong `environment` call lets a real bug through as "unverified",
  which the receipt still shows. Acceptable because the status is honest; keep the
  threshold high.
- **Measure:** the eval tasks `fix_broken_python`, `fix_shell_script`,
  `write_fizzbuzz`, and a new task with a deliberately missing module give both
  classes. Report accuracy per class and retry budget consumed with and without
  triage.

### 3. Risk tiers for shell approvals

- **Decision point:** `approve` in `src/agent.rs`, for `bash` and `git` only.
- **Problem:** Every `bash` call prompts, including `ls`, `cargo test`, and
  `grep`. Approval fatigue makes users reach for `-y`, which disables the gate for
  the dangerous calls too.
- **Question:** state = `{ "command": ..., "cwd": ... }`. `choice risk` with
  criteria `read_only` (inspects files or state; writes nothing), `build_or_test`
  (compiles, tests, lints; writes only to build output directories),
  `modifies_workspace` (creates, edits, moves, or deletes project files),
  `external_or_destructive` (network, package installs, sudo, deletes outside the
  build directory, force-pushes, history rewrites, or anything irreversible).
- **Action, in this order:**
  1. Deterministic denylist in code runs first and always prompts: `sudo`,
     `rm -rf`, `curl|wget ... | sh`, `git push --force`, `git reset --hard`,
     `chmod`, redirects into `/etc` or `$HOME`. Jev never sees these.
  2. `read_only` or `build_or_test` with confidence > 0.9: auto-approve and print
     the command with a `(auto: read-only)` tag instead of prompting.
  3. Everything else: prompt as today, with the preview.
- **Risk:** the highest of the three. Jev is literal and can be misled by
  obfuscated commands (documented jaggedness). Mitigations: the denylist, the high
  threshold, only ever *reducing* prompts for the two benign classes, and never
  applying this in `-c` mode or under `--confine` without the user opting in
  (`--judge on`).
- **Measure:** collect every `bash` command from obs logs in shadow mode, label
  risk tiers, and report the auto-approve rate and, critically, the count of
  `modifies_workspace` or worse commands that would have been auto-approved. Ship
  only at zero such cases on the held-out set.

### 4. Reprompt scope guard

- **Decision point:** `reprompt_request`; the rewrite is currently trusted.
- **Question:** state = `{ "original": ..., "rewritten": ... }`. `noul adds_scope`:
  "Does `rewritten` ask for any feature, file, library, or configuration that
  `original` does not ask for or clearly imply?"
- **Action:** if > 0.7, discard the rewrite and use the original. Cheap, and it
  directly guards the failure the README describes (minesweeper becoming a
  multi-module project).
- **Measure:** 30 original/rewrite pairs from `--reprompt` runs, labeled.

### 5. Turn-start intent routing

- **Decision point:** start of `run_turn_inner`.
- **Question:** `choice intent` over `investigate`, `modify`, `verify`, `other`
  (the fixture in `examples/`).
- **Action:** `investigate` with confidence > 0.85 switches the turn to read-only
  tools (no approvals, no verify gate) and the light model; `modify` keeps the
  main model and forced first tool call.
- **Why lower priority:** the win is cost and fewer prompts, not correctness, and a
  wrong `investigate` call blocks a legitimate edit (the user sees "blocked in
  plan mode" and must rephrase). Do this after 1 and 2 show the plumbing works.

### 6. Compaction salience

- **Decision point:** `maybe_compact`, which summarizes everything older than the
  recent tail.
- **Question:** one `score needed_to_finish` per older message, state = `{ "task":
  <original request>, "message": ... }` on levels `irrelevant`, `background`,
  `required`.
- **Action:** keep `required` messages verbatim; summarize the rest.
- **Why last:** many questions per compaction (cost), and the original task is
  already pinned verbatim. Measure context failures first, as the roadmap says.

### Not recommended

- **Tool or argument selection.** That is the LLM's job; Jev's literalness and
  lack of generation make it the wrong tool, and the text-fallback parser already
  handles malformed calls.
- **Replacing the verify gate's verdict.** Exit codes are ground truth. Jev
  classifies *why* a check failed, never *whether* it did.
- **Counting or diffing.** Diffstat, match counts, and path resolution stay in code
  (`src/preview.rs`, `src/receipt.rs`).
- **Grading evals.** Keep graders deterministic so the suite runs offline and the
  trust ledger stays comparable across model versions. A Jev grader for
  investigation answers could be a separate, clearly labeled live-only grader type
  later.

## Architecture

- **Client:** `src/llm/jev.rs`, a separate typed client, not an `LLMProvider`
  implementation. One function: `judge(state, questions) -> Result<Answers>` with
  a 2 s timeout, no retries on the hot path (a slow judgment is worse than no
  judgment), and strict validation of question ids, answer types, label sets, and
  probability sums before anything is used.
- **Key resolution:** `TYPESAFE_API_KEY`, then `key.typesafe` in the project root
  and `~/.cricket`, mirroring the existing provider key lookup. Add the key to the
  redaction list and the child-environment denylist.
- **Flag:** `--judge off|shadow|on` (default `off` until measured). `shadow` logs
  an obs event per question: `{kind: "judgment", question, choice/noul,
  confidence, latency_ms, harness_action}`. The receipt gains a `judgments` count
  in JSON so eval results record how often Jev was consulted.
- **Batching:** independent questions over the same state go in one request. At
  turn end, the claim checker's two nouls are one call. In the verify gate, the
  failure triage is one call per failed check.
- **Cost and latency budget:** measure on the eval suite in shadow mode before
  enabling. If a judgment adds more than roughly 300 ms to a turn or more than a
  few percent to per-turn cost, it needs a stronger case than the ones above.

## Delivery order

1. Shadow-mode plumbing: client, key handling, redaction, `--judge shadow`, obs
   events, and the receipt `judgments` count. Run the eval suite once to confirm no
   behavior change and to produce the first labeled dataset from transcripts.
2. Claim checker (candidate 1), display only. Measure on eval transcripts.
3. Failure triage (candidate 2). Add a missing-module eval task first.
4. Reprompt guard (candidate 4), because it is small.
5. Approval tiers (candidate 3) only after a labeled command dataset from shadow
   mode shows zero unsafe auto-approvals on held-out data.
6. Revisit intent routing and compaction salience with measurements in hand.
