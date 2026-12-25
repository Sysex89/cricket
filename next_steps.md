# Cricket — Next Steps

Updated 2026-12-25. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels),
and Kitty Graphics Protocol Orbitron logo rendering (Konsole + TUI welcome card
& `/about` overlay with explicit lifecycle cleanup and block fallback) are
implemented on `main` (588 Rust unit tests + 14 offline eval-runner tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items

1. **TypeSafe Jev — Candidate #2 (verify-gate failure triage):**
   - Collect shadow-mode transcripts (`--judge shadow`) across real sessions and
     `evals/runner.py` runs to establish false-positive/false-negative baselines.
   - Add a fail-open Jev classifier on failing verify-gate outputs distinguishing
     `code` defects (continue fixing) from `environment` issues (missing tool,
     network/lock contention, flaky host setup) so the agent surfaces actionable
     environment guidance instead of burning iterations editing code.

2. **Real-world TUI & local-stack polish:**
   - Exercise the full-screen `ratatui` TUI (`src/tui/`) across terminals
     (Kitty, Ghostty, WezTerm, Konsole, Alacritty, tmux) for keybinding
     ergonomics, Kitty image alignment/cleanup, scroll performance on long
     transcripts, and `/auth` / `/local` / `/model` interactive flows.
   - Run live multi-trial evals (`./evals/run.sh --jobs 4 --trials 3`) against
     Mistral, OpenRouter, Ollama, and `llama-server` to measure `pass@1` and
     `pass^k` gains from interleaved reasoning, the post-edit syntax sensor,
     `explore`, and persisted plan checklists.
