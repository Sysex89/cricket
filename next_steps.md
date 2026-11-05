# Cricket roadmap

Reviewed 2026-11-01. Status describes the compiled application, not proposed features.

## Completed foundations

- Git commands use argv without a shell, an allowlist, and destructive-operation
  approvals. `--no-shell` blocks all Git helpers; plan mode permits specialized
  read-only queries.
- Recursive file tools skip symlinks; confinement and disabled-tool rules are
  enforced at dispatch.
- Credential-file guards, known-key redaction, and child environment filtering
  close the reproduced leaks. Approved code can still read host credentials.
- Verification tracks covered source files and project manifests, including changes
  made by shell/Git commands inside the project. Arbitrary smoke output cannot
  clear pending changes.
- Evals use disposable task copies, setup/reset, strict JSON grading, protected
  graders, transcripts, timeout cleanup, and failure exit statuses.
- README and AGENTS.md reflect the compiled code. The previously named dormant
  RAG/harness modules are absent; do not plan around reviving them.

## Near-term reliability

1. **Reliable session storage — completed 2026-11-01.** Sessions now use
   OS-random 128-bit IDs, atomic same-directory replacement, synchronized file
   contents (and directory entries on Unix), and a writer-lifetime session lock.
   Legacy timestamp IDs remain supported. Invalid IDs, mismatched file identities,
   and concurrent writers are rejected. Resume/save failures propagate instead of
   silently starting fresh or dropping writes. Locks release on normal exit and
   process termination; new session files have private permissions on Unix.
   Regression tests cover rapid/concurrent creation, partial-write failures,
   concurrent readers, legacy updates, and cross-process locking/release.
   Validation: all 157 Rust tests, the build, and isolated CLI checks passed.
   Building now requires Rust 1.89 or newer.

2. **Typed retries — partial; classification completed 2026-11-01.**
   Non-streaming Mistral, OpenAI-compatible, and Ollama calls now classify typed
   HTTP/transport failures instead of diagnostic
   substrings. HTTP status and retry headers survive redaction and context;
   transient statuses, connect errors, and timeouts use the existing three-attempt
   policy. Regression tests cover 429/503 recovery, immediate 400/401 failures,
   attempt exhaustion, malformed successful responses, and credential redaction.
   Validation: all 163 Rust tests and the build passed.
   Remaining: honor Retry-After, add jitter and an overall deadline, and share the
   policy with streaming request setup. Never silently replay streams after
   content has been emitted. Test interrupted streams when adding that behavior.

3. **Persistent verification state — checkpoint/recovery integration implemented.**
   The session record is the agent's verification source of truth. It stores
   canonical project identity, pending relative paths, stable SHA-256 snapshots,
   and incomplete-scan state. Version 2 adds interrupted-operation markers and
   known out-of-scope changes; version-1 records remain readable and are upgraded.
   Saves/resumes include direct tool calls and failed operations. Resume validates
   paths/fingerprints and detects source additions, edits, and deletions. Legacy
   sessions require fresh coverage; new conversations retain workspace obligations.
   Mutating tools and verifiers publish a checkpoint before execution; failed
   checkpoint persistence blocks the operation. Post-operation state is saved even
   after tool failure. Interrupted calls get explicit unknown-result observations
   and are not automatically replayed. `--no-save` skips disk checkpoints.
   Recovery from interruptions/incomplete scans requires a complete rescan and
   fresh checks covering known runnable sources. Failed, missing, unsupported, or
   disabled checks leave recovery pending. Root-only checks cannot clear known
   external changes. `--no-verify` bypasses enforcement, not bookkeeping.
   Validation: all 185 Rust tests, the build, and an isolated killed-process/CLI
   recovery check pass, including no-replay and checkpoint-failure cases.
   Remaining: verification-policy change tracking and a separate review workflow
   for changes outside snapshot coverage. Current configuration selects checks;
   no stored commands are replayed. Use `.cricket/verify` with `cargo test` for
   Cricket and keep generic autodetection conservative. Defer automatic test
   generation/self-review until evals demonstrate a benefit.

4. **Offline CI — open.** Run the Rust suite and offline eval-runner regressions
   on each change. Add checks incrementally, cleaning existing warnings before
   adopting warnings-as-errors. Keep paid provider evals separate initially.

## Measurement and classifier evaluation

5. **Finish existing observability — partial.** JSONL logging exists. Cover
   streaming model calls and direct tool calls consistently; add session, turn,
   request, and attempt IDs plus retry, usage, latency, and verification events.
   Make log failures nonfatal. Begin with transcript inspection; distinguish that
   from deterministic replay. Defer OpenTelemetry until a consumer needs it.

6. **Representative agent benchmark — tasks in place 2026-11-05.** Sixteen
   tasks cover investigation, planted bugs, multi-file edits, verification
   recovery, Git, and blocked actions; graders can read the agent's output and
   its final receipt (`EVAL_AGENT_OUTPUT`, `EVAL_RECEIPT`), and results record
   the receipt summary per task. Not yet run live. Prefer behavioral checks; keep
   pattern checks supplementary. Establish a budgeted live baseline, repeat runs,
   and record success rate, latency, tokens, and cost. Pin model/prompt versions.

7. **Jev classifier — recommendations written 2026-11-05.** See
   `docs/reference/typesafe-jev/RECOMMENDATIONS.md`: shadow-mode plumbing first,
   then a receipt claim checker, verify-gate failure triage, a reprompt scope
   guard, and approval risk tiers last. Keep notes and synthetic examples in
   `docs/reference/typesafe-jev/`; link official docs rather than redistributing
   them. Define one narrow task and a labeled dataset
   with held-out and ambiguous examples. Evaluate alongside current behavior
   before changing routing. Measure accuracy, coverage, latency, cost, and fallback
   behavior. Classification must never override deterministic tool permissions.
   Add dedicated credential handling/redaction if a client is implemented.

## Boundary before unattended or untrusted execution

8. **OS sandbox — open.** Prototype one Linux backend with explicit filesystem,
   subprocess, and network policy. Expose the project and required toolchains,
   provide isolated temporary/home directories, and omit host credentials. Fail
   closed when requested sandboxing is unavailable. Validate build compatibility
   and escape cases before recommending it for untrusted repositories. Existing
   `--confine --no-shell` remains an in-process guard, not an OS sandbox.

9. **Complete secret isolation — partial; depends on sandboxing.** Keep provider
   credentials in the host/client boundary and out of executed code. Extend
   redaction when providers are added. Do not substitute ever-larger filename
   heuristics for filesystem isolation.

## Focused product improvements

10. **Context scaling — partial.** Root instructions, grep, and compaction exist.
    Measure context-related failures first. Improve token budgeting using provider
    usage and conservative estimates, then add nested project instructions with
    defined precedence and size limits. Add a compact symbol/repository map only
    if measurements justify it. Defer embeddings and a full RAG subsystem.

11. **Diff previews and structured CLI output — previews and receipts done
    2026-11-05.** The approval prompt shows a unified diff / new-file body /
    full command (`src/preview.rs`); `--receipt json` gives a per-turn
    machine-readable record (`src/receipt.rs`). Remaining: stable status/error
    fields for the final answer itself. Audit actual unused code and dependencies
    as routine maintenance; do not perform unrelated broad upgrades.

12. **Structured goals and plans — open.** Persist task state separately from
    conversation summaries after session/verification persistence is reliable.

13. **Checkpoint/undo — open.** Record session-owned changes and preserve edits
    that existed before the session. Avoid implementing undo through destructive
    repository resets.

14. **Parallel read-only tools — deferred.** Establish a strict safe-tool set,
    bounded concurrency, stable result ordering, and approval/state semantics.
    Keep writes sequential until there is a demonstrated need otherwise.

15. **Background execution — deferred.** Depends on reliable storage, cancellation,
    resource ownership, and usable progress reporting.

16. **MCP, skills, and hooks — deferred and separate features.** Start with a
    concrete integration requirement. MCP tools need the same approval,
    confinement, timeout, credential, and logging boundaries as built-ins;
    explicitly approve servers/tool definitions and detect schema changes.
    Treat executable hooks separately from instruction-only skills.

## Suggested delivery order

Session storage → typed retries → persistent verification → offline CI → complete
telemetry → live benchmark and Jev evaluation. Build the OS sandbox before
expanding unattended/untrusted execution. Diff previews and structured output
precede background sessions and ecosystem expansion.
