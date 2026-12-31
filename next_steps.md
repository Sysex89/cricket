# Cricket — Next Steps

Updated 2026-12-29. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels),
Kitty Graphics Protocol Orbitron logo rendering (Konsole + TUI welcome card &
`/about` overlay with explicit lifecycle cleanup and block fallback),
multi-provider eval runner & cross-terminal TUI test coverage, and TypeSafe Jev
Candidate #2 (fail-open verify-gate `code` vs. `environment` failure triage) are
implemented on `main` (737 Rust unit tests + 27 offline eval tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items (Live / Empirical Evaluation)

[evals/BASELINE.md](evals/BASELINE.md) is the standard measure. Mistral 5 Nano
scores 48/48.

1. **Edits to the build a check runs:** when a turn changes the Makefile (or another
   file that decides what the check does), a passing check says less. Mention it on
   the receipt.

2. **Edits by smaller models:** in one trial of the 16 standard tasks, `edit_file` failed
   72 of 89 times for `ministral-3b-2512` and 28 of 50 for `ministral-8b-2512`, against 1
   of 49 for Nano. Often the anchor is the whole line as `read_file` shows it
   (`2:c3|    return name`), which `parse_anchor` rejects although the hash in it is
   right. Accept that form, then look at the edits that still fail, such as
   the literal `LINE:575|...`, which copies the format name from the tool description.

3. **Baseline for smaller models:** after that, three trials of the 16 tasks on both.
   One trial costs about 31 cents per model. `fix_broken_python` and
   `write_fizzbuzz` have no valid score yet.

4. **Live Jev shadow-mode calibration:** collect real sessions with
   `--judge shadow` and `CRICKET_OBS`, including false claims and failing checks,
   to measure misses as well as false alarms.

5. **Completion check from the request:** when a turn changes code and no test covers it,
   the verify gate only proves that the file runs, and the receipt still says
   `verified`. With MiniCPM5, 24 of 27 first answers to Exercism exercises were marked
   `verified`, and all of them failed the exercise's tests. Planned behaviour:
   - When the request states expected results (examples, or pasted test failures), have
     the main model write a test from the request alone, in a fresh context that contains
     neither the solution nor the conversation that produced it, so that a
     misreading in the code is not copied into the test.
   - Run that test. A failure goes back to the model once per change, like a failing
     project test; the turn does not end as `verified` while it fails.
   - The generated test can be wrong too: show it on the receipt as its own kind of
     check, never as the project's tests, and keep it out of the project.
   - Without expected results in the request, say that nothing was checked beyond running.
   - Measure Cricket with and without it on the same exercises, then on another
     language and another model.

6. **Other providers and terminals:**
   - Run the baseline on OpenRouter, Ollama, and `llama-server`.
   - Manually exercise the full-screen TUI in real terminal emulators (Kitty,
     Ghostty, WezTerm, Konsole, Alacritty, tmux) for Kitty image alignment,
     keybinding feel, and `/auth` / `/local` / `/model` flows.
