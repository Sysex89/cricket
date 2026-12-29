# Cricket — Next Steps

Updated 2026-12-29. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels),
Kitty Graphics Protocol Orbitron logo rendering (Konsole + TUI welcome card &
`/about` overlay with explicit lifecycle cleanup and block fallback),
multi-provider eval runner & cross-terminal TUI test coverage, and TypeSafe Jev
Candidate #2 (fail-open verify-gate `code` vs. `environment` failure triage) are
implemented on `main` (725 Rust unit tests + 16 offline eval-runner tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items (Live / Empirical Evaluation)

1. **Live Jev shadow-mode calibration:**
   - Collect shadow-mode transcripts (`--judge shadow` with `CRICKET_OBS`
     enabled) across real sessions and `evals/runner.py --judge shadow` runs to
     measure claim-checker and verify-triage false-positive / false-negative
     baselines and tune thresholds if needed.

2. **Live multi-provider evals & real-terminal manual pass:**
   - Run live multi-trial evals (`./evals/run.sh --jobs 4 --trials 3 --provider
     ... --model ...`) against Mistral, OpenRouter, Ollama, and `llama-server`
     to measure `pass@1` and `pass^k` gains from interleaved reasoning, the
     post-edit syntax sensor, `explore`, and persisted plan checklists.
   - Manually exercise the full-screen TUI in real terminal emulators (Kitty,
     Ghostty, WezTerm, Konsole, Alacritty, tmux) for Kitty image alignment,
     keybinding feel, and `/auth` / `/local` / `/model` flows.
