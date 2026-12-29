# Cricket — Next Steps

Updated 2026-12-29. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels),
Kitty Graphics Protocol Orbitron logo rendering (Konsole + TUI welcome card &
`/about` overlay with explicit lifecycle cleanup and block fallback),
multi-provider eval runner & cross-terminal TUI test coverage, and TypeSafe Jev
Candidate #2 (fail-open verify-gate `code` vs. `environment` failure triage) are
implemented on `main` (729 Rust unit tests + 25 offline eval tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items (Live / Empirical Evaluation)

[evals/BASELINE.md](evals/BASELINE.md) is the standard measure. Mistral 5 Nano and
Flash both score 48/48.

1. **Missing tools behind `make`:** when `make` fails because a program it calls is
   not installed (`make: unitlint: No such file or directory`, `Error 127`),
   `verifier_unavailable` in `src/agent.rs` does not notice, and the gate asks the
   model to fix it. The model then weakens the build and ends `verified`. End such a
   turn as unverified instead, and mention on the receipt when a turn edits
   the file its own check comes from. `missing_tool` in `evals/hard` measures this.

2. **Flash's extra tool calls:** `add_file_size_tool` takes Flash 124 calls on average
   since `650b2d2` and took 58 on `9e15c65`. Run both versions with more trials to
   see whether masking is the cause, then try `-- --compact-threshold 96000`.

3. **Live Jev shadow-mode calibration:** collect real sessions with
   `--judge shadow` and `CRICKET_OBS`, including false claims and failing checks,
   to measure misses as well as false alarms.

4. **Other providers and terminals:**
   - Run the baseline on OpenRouter, Ollama, and `llama-server`.
   - Manually exercise the full-screen TUI in real terminal emulators (Kitty,
     Ghostty, WezTerm, Konsole, Alacritty, tmux) for Kitty image alignment,
     keybinding feel, and `/auth` / `/local` / `/model` flows.
