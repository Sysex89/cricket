# Cricket — Next Steps

Updated 2026-12-25. Phases 1–5, TUI power-user polish (OSC 52 copy, `/diff` &
`/undo` preview modals, session rename/delete/search, `tok/s` & cost telemetry),
and self-hosted/remote GPU endpoints (`[endpoints.<name>]`, `-e/--endpoint`,
URL-first `cricket local add`, Tailscale peer discovery, ephemeral SSH tunnels)
are implemented on `main` (587 Rust unit tests + 14 offline eval-runner tests
passing with `RUSTFLAGS="-D warnings"`). See [README.md](README.md) and
[AGENTS.md](AGENTS.md) for the current architecture and feature reference.

## Open items

1. **Real Orbitron logo rendering via Kitty graphics protocol (`src/banner.rs`, `src/tui/render.rs`):**
   - Render `"Cricket L I"` as an antialiased RGBA image in terminals that
     support the Kitty graphics protocol (keeping the 2×2 block banner as
     fallback for tmux, `NO_COLOR`, `CRICKET_NO_KITTY`, and unsupported
     terminals).
   - `render_kitty_rgba` in `src/banner.rs` already renders and encodes the
     font outlines, but is currently used only for the `--no-tui` startup
     banner and `supports_kitty_graphics_env` does not yet detect Konsole.
   - Work items:
     1. Detect Konsole via `KONSOLE_VERSION` so the plain REPL shows the image
        (previewable with `env KITTY_WINDOW_ID=1 cricket --no-tui`).
     2. In the TUI welcome card and `/about` (`src/tui/render.rs`), reserve
        blank rows for the logo and draw the image over them after the
        `ratatui` frame, sized from the terminal's real cell dimensions;
        explicitly delete/clear the image on scroll, resize, `/clear`, popups,
        and exit (since `ratatui` only tracks character cells).
     3. Show the image only while the logo is fully visible and uncovered,
        falling back to blocks otherwise (avoiding fragile terminal-specific
        image cropping during scrolling).

2. **TypeSafe Jev — Candidate #2 (verify-gate failure triage):**
   - Collect shadow-mode transcripts (`--judge shadow`) across real sessions and
     `evals/runner.py` runs to establish false-positive/false-negative baselines.
   - Add a fail-open Jev classifier on failing verify-gate outputs distinguishing
     `code` defects (continue fixing) from `environment` issues (missing tool,
     network/lock contention, flaky host setup) so the agent surfaces actionable
     environment guidance instead of burning iterations editing code.

3. **Real-world TUI & local-stack polish:**
   - Exercise the full-screen `ratatui` TUI (`src/tui/`) across terminals
     (Kitty, Ghostty, WezTerm, Konsole, Alacritty, tmux) for keybinding
     ergonomics, scroll performance on long transcripts, and `/auth` / `/local`
     / `/model` interactive flows.
   - Run live multi-trial evals (`./evals/run.sh --jobs 4 --trials 3`) against
     Mistral, OpenRouter, Ollama, and `llama-server` to measure `pass@1` and
     `pass^k` gains from interleaved reasoning, the post-edit syntax sensor,
     `explore`, and persisted plan checklists.
