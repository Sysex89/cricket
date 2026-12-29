# Cricket — Next Steps

Updated 2026-12-29. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels),
Kitty Graphics Protocol Orbitron logo rendering (Konsole + TUI welcome card &
`/about` overlay with explicit lifecycle cleanup and block fallback),
multi-provider eval runner & cross-terminal TUI test coverage, and TypeSafe Jev
Candidate #2 (fail-open verify-gate `code` vs. `environment` failure triage) are
implemented on `main` (733 Rust unit tests + 25 offline eval tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items (Live / Empirical Evaluation)

[evals/BASELINE.md](evals/BASELINE.md) is the standard measure. Mistral 5 Nano
scores 48/48.

1. **Edits to the build a check runs:** when a turn changes the Makefile (or another
   file that decides what the check does), a passing check says less. Mention it on
   the receipt.

2. **Baseline for smaller models:** Cricket is for small models, and Nano passes all 16
   standard tasks. Score `ministral-8b-2512` and `ministral-3b-2512`, where the harness
   has more to make up for, and work on what fails there.

3. **Live Jev shadow-mode calibration:** collect real sessions with
   `--judge shadow` and `CRICKET_OBS`, including false claims and failing checks,
   to measure misses as well as false alarms.

4. **Other providers and terminals:**
   - Run the baseline on OpenRouter, Ollama, and `llama-server`.
   - Manually exercise the full-screen TUI in real terminal emulators (Kitty,
     Ghostty, WezTerm, Konsole, Alacritty, tmux) for Kitty image alignment,
     keybinding feel, and `/auth` / `/local` / `/model` flows.
