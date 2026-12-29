# Cricket — Next Steps

Updated 2026-12-29. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels),
Kitty Graphics Protocol Orbitron logo rendering (Konsole + TUI welcome card &
`/about` overlay with explicit lifecycle cleanup and block fallback),
multi-provider eval runner & cross-terminal TUI test coverage, and TypeSafe Jev
Candidate #2 (fail-open verify-gate `code` vs. `environment` failure triage) are
implemented on `main` (726 Rust unit tests + 17 offline eval-runner tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items (Live / Empirical Evaluation)

[evals/BASELINE.md](evals/BASELINE.md) is the standard measure. Mistral 5 Nano and
Flash both score 48/48.

1. **Harder eval tasks:** bugs that span files and tasks whose first attempt
   usually fails its checks, so the suite can show an improvement and Jev's
   failure triage gets data.

2. **Findings from the baseline runs:**
   - Mistral 5 Flash refuses Cricket's temperature, so the first request of every
     run is rejected and sent again. Only Nano is listed in `has_fixed_temperature`.
   - Old tool output is masked from 32k tokens even on 1M-context models. In the
     one run that hit the step limit it was masked 53 times, and 86 of 382 file
     reads repeated an earlier one. Whether a higher limit helps is untested.
   - Receipts do not count a `git commit` as a change, which causes both of Jev's
     false flags.
   - `--judge` without `TYPESAFE_API_URL` is skipped with no visible message.

3. **Live Jev shadow-mode calibration:** collect real sessions with
   `--judge shadow` and `CRICKET_OBS`, including false claims and failing checks,
   to measure misses as well as false alarms.

4. **Other providers and terminals:**
   - Run the baseline on OpenRouter, Ollama, and `llama-server`.
   - Manually exercise the full-screen TUI in real terminal emulators (Kitty,
     Ghostty, WezTerm, Konsole, Alacritty, tmux) for Kitty image alignment,
     keybinding feel, and `/auth` / `/local` / `/model` flows.
