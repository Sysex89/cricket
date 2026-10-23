P0 — before any autonomous use
1. Close the git shell hole. Use Command::new(git).args([...]) instead of sh -c git ...; allowlist git subcommands; mark freeform git destructive; block every git* tool under --no-shell and plan mode.
2. Add a real sandbox mode. bubblewrap/Landlock/container, project-only mount, network egress policy, no home directory. Make safe mode the default for untrusted repos.
3. Isolate secrets. Inject credentials at the tool boundary; do not expose key files or the full environment to read_file/bash; redact tool output.
4. Add retries/backoff and rate-limit handling. Distinguish retryable provider errors from permanent ones.
P1 — quality loop
5. Build an agent eval suite and CI. 20–50 tasks, deterministic graders, transcript review, cost/latency, run on every model/prompt change. Start with your own repo and a small Terminal-Bench-style set.
6. Wire context at scale. Revive the RAG code or add a tree-sitter repo map; add progressive disclosure (nested AGENTS.md, skills); use real tokenizer/usage data for compaction.
7. Add observability. JSONL or OpenTelemetry-style spans for model calls, tool calls, compaction, verification, tokens, and latency; make runs replayable.
8. Expand verification. Post-edit lint/typecheck, full test suite option, multi-language checkers, test-generation/self-review pass.
P2 — long-running and ecosystem
 9. Persistent goal/plan state, checkpoint/undo, background sessions, parallel read-only tool calls.
10. MCP client with allowlist/schema pinning, plus a skills/hooks mechanism.
11. Diff preview in approvals, JSON output, dependency updates, remove dead modules, sync README.
