# Ideas

## Draw the real Orbitron logo instead of blocks

Show "Cricket L I" as an antialiased image in terminals that support the Kitty
graphics protocol, keeping the 2×2 block banner as the fallback.

What exists:

- `render_kitty_rgba` in `src/banner.rs` already renders the font outlines to an
  RGBA image and encodes it for the protocol.
- `supports_kitty_graphics_env` accepts Kitty, Ghostty and WezTerm, but not
  Konsole, which also supports the protocol.
- Only the `--no-tui` startup banner uses the image. The TUI welcome card and
  `/about` (`src/tui/render.rs`) always use the block version,
  `render_ratatui_banner`.

Proposed work:

1. Detect Konsole through `KONSOLE_VERSION`, so the plain REPL shows the image.
2. In the TUI, reserve blank rows for the logo and draw the image over them after
   the ratatui frame, sized from the terminal's real cell dimensions. Ratatui only
   tracks cells, so Cricket must remove the image itself on scroll, resize,
   `/clear`, popups and exit.
3. Show the image only while the logo is fully visible and uncovered; use blocks
   otherwise. Cropping the image during scrolling would be smoother, but needs more
   code and depends more on each terminal's image support.

Blocks stay for tmux, `NO_COLOR`, `CRICKET_NO_KITTY`, and terminals without image
support.

To preview the image in the plain REPL on Konsole (untested):
`env KITTY_WINDOW_ID=1 cricket --no-tui`
