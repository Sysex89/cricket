# Cricket — Next Steps

Updated 2026-12-25. Phases 1–5 of the UX, onboarding, local-stack, full-screen
`ratatui` TUI, and vanguard small-LLM core roadmap are implemented on `main`
(534 Rust unit tests + 14 offline eval-runner tests passing with
`RUSTFLAGS="-D warnings"`). See [README.md](README.md) and [AGENTS.md](AGENTS.md)
for the current architecture and feature reference.

## Open items

1. **Self-hosted & remote GPU endpoints (`src/local.rs`, `src/config.rs`, `src/auth.rs`, `src/tui/`):**
   - **Named `[endpoints.<name>]` profiles in `~/.cricket/config.toml`:**
     Store user-global named GPU endpoints (`url`, `provider`, optional `model`,
     optional `ssh` / `remote_port`) strictly in `$CRICKET_HOME/config.toml`
     (never loaded from target repos), with CLI selection (`-e`/`--endpoint
     <name>`) and concurrent live probing alongside `localhost` in `/local` and
     `/model` pickers.
   - **URL-first auto-probing (`cricket local add <host-or-url>`):**
     Given a bare hostname or URL (LAN IP, Tailscale `*.ts.net`, reverse proxy,
     cloud pod), probe in parallel to fingerprint `llama-server` (`/health` +
     `/props`, `n_ctx` auto-scaling, `cache_prompt: true`, `--jinja` check),
     Ollama (`/api/tags` + `/api/show`, `options.num_ctx`), or generic
     OpenAI-compatible backends (vLLM, SGLang, LM Studio, `llama-swap`,
     Tailscale Aperture via `/v1/models`, picking up `max_model_len` when
     exposed). On `401`/`403`, prompt once via masked input and save the bearer
     token under `~/.cricket/auth.json` keyed by endpoint name.
   - **Optional zero-dependency transport helpers:**
     - **Tailscale:** works out of the box over `tailscale serve` HTTPS or
       tailnet hostnames with zero SDK/CGO deps; optionally add an interactive
       `cricket local --tailscale` peer picker backed by `tailscale status
       --json` only when invoked.
     - **SSH-only GPUs:** optional `ssh = "user@gpu-box"` + `remote_port`
       profile opening an ephemeral `ssh -N -L` tunnel tied to session lifetime
       (respecting `--no-shell` and process-group cleanup) while keeping
       `--sandbox` child tools network-unshared.

2. **Real Orbitron logo rendering via Kitty graphics protocol (`src/banner.rs`, `src/tui/render.rs`):**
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

3. **TypeSafe Jev — Candidate #2 (verify-gate failure triage):**
   - Collect shadow-mode transcripts (`--judge shadow`) across real sessions and
     `evals/runner.py` runs to establish false-positive/false-negative baselines.
   - Add a fail-open Jev classifier on failing verify-gate outputs distinguishing
     `code` defects (continue fixing) from `environment` issues (missing tool,
     network/lock contention, flaky host setup) so the agent surfaces actionable
     environment guidance instead of burning iterations editing code.

4. **Real-world TUI & local-stack polish:**
   - Exercise the full-screen `ratatui` TUI (`src/tui/`) across terminals
     (Kitty, Ghostty, WezTerm, Konsole, Alacritty, tmux) for keybinding
     ergonomics, scroll performance on long transcripts, and `/auth` / `/local`
     / `/model` interactive flows.
   - Run live multi-trial evals (`./evals/run.sh --jobs 4 --trials 3`) against
     Mistral, OpenRouter, Ollama, and `llama-server` to measure `pass@1` and
     `pass^k` gains from interleaved reasoning, the post-edit syntax sensor,
     `explore`, and persisted plan checklists.
