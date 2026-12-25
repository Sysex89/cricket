//! `"Cricket L I"` Orbitron wordmark renderer.
//!
//! Embeds `assets/Orbitron/static/Orbitron-ExtraBold.ttf` (SIL OFL) and renders:
//! - Aspect-corrected 2×2 Unicode quadrant terminal banner (~65 cols × 6 rows)
//!   with two-tone accent highlighting on `C`, `L`, `I`, exposed as both
//!   `ratatui::text::Text<'static>` and ANSI text, degrading cleanly below
//!   [`BANNER_MIN_WIDTH`] (68 columns).
//! - Optional 32-bit RGBA Kitty Graphics Protocol output for compatible
//!   terminals outside alternate-screen mode.
//! - Outlined vector SVG (`assets/cricket-li.svg`) generated directly from the
//!   font's `ab_glyph::OutlineCurve` contours.

use ab_glyph::{point, Font, FontRef, OutlineCurve, PxScale, ScaleFont};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use std::fmt::Write as _;

use crate::receipt::ReceiptFormat;

/// Embedded Orbitron ExtraBold TTF font (SIL OFL 1.1).
const ORBITRON_EXTRABOLD_TTF: &[u8] =
    include_bytes!("../assets/Orbitron/static/Orbitron-ExtraBold.ttf");

/// Wordmark text rendered by the banner.
pub const WORDMARK_TEXT: &str = "Cricket L I";

/// Minimum terminal width required for the full 2×2 quadrant wordmark.
/// Below this threshold, the banner degrades cleanly to a single-line header.
pub const BANNER_MIN_WIDTH: usize = 68;

/// Vibrant emerald green accent for the `C` — `L` — `I` glyphs.
const ACCENT_RGB: (u8, u8, u8) = (34, 197, 94);
/// Light slate primary color used for Kitty RGBA (high contrast on dark/translucent terminals).
const PRIMARY_RGBA_RGB: (u8, u8, u8) = (226, 232, 240);

/// Quadrant characters indexed by a 4-bit mask:
/// bit 0 = top-left, bit 1 = top-right, bit 2 = bottom-left, bit 3 = bottom-right.
const QUADRANTS: [char; 16] = [
    ' ', '▘', '▝', '▀', '▖', '▌', '▞', '▛', '▗', '▚', '▐', '▜', '▄', '▙', '▟', '█',
];

fn is_accent_char(idx: usize, ch: char) -> bool {
    matches!((idx, ch), (0, 'C') | (_, 'L') | (_, 'I'))
}

fn load_font() -> FontRef<'static> {
    FontRef::try_from_slice(ORBITRON_EXTRABOLD_TTF)
        .expect("embedded Orbitron-ExtraBold.ttf must be a valid TrueType font")
}

/// Pixel cell storing separate coverage for primary vs. accent (`C`, `L`, `I`) glyphs.
#[derive(Clone, Copy, Default)]
struct DualPixel {
    primary: f32,
    accent: f32,
}

impl DualPixel {
    fn max_cov(self) -> f32 {
        self.primary.max(self.accent)
    }

    fn is_accent(self) -> bool {
        self.accent >= self.primary && self.accent > 0.0
    }
}

struct RasterGrid {
    width: usize,
    height: usize,
    pixels: Vec<DualPixel>,
}

impl RasterGrid {
    fn get(&self, x: usize, y: usize) -> DualPixel {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x]
        } else {
            DualPixel::default()
        }
    }
}

/// Rasterize [`WORDMARK_TEXT`] using `ab_glyph` at the given `(scale_x, scale_y)`.
fn rasterize_wordmark(scale_x: f32, scale_y: f32, tracking_px: f32) -> RasterGrid {
    let font = load_font();
    let scale = PxScale {
        x: scale_x,
        y: scale_y,
    };
    let scaled = font.as_scaled(scale);

    let mut glyphs = Vec::new();
    let mut caret_x = 0.0f32;
    let baseline_y = scaled.ascent();
    let mut prev_id = None;

    for (idx, ch) in WORDMARK_TEXT.chars().enumerate() {
        let id = font.glyph_id(ch);
        if let Some(prev) = prev_id {
            caret_x += scaled.kern(prev, id);
        }
        let glyph = id.with_scale_and_position(scale, point(caret_x, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            glyphs.push((outlined, is_accent_char(idx, ch)));
        }
        caret_x += scaled.h_advance(id) + tracking_px;
        prev_id = Some(id);
    }

    if glyphs.is_empty() {
        return RasterGrid {
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
    }

    let min_x = glyphs
        .iter()
        .map(|(g, _)| g.px_bounds().min.x)
        .fold(f32::INFINITY, f32::min)
        .floor() as i32;
    let min_y = glyphs
        .iter()
        .map(|(g, _)| g.px_bounds().min.y)
        .fold(f32::INFINITY, f32::min)
        .floor() as i32;
    let max_x = glyphs
        .iter()
        .map(|(g, _)| g.px_bounds().max.x)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as i32;
    let max_y = glyphs
        .iter()
        .map(|(g, _)| g.px_bounds().max.y)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as i32;

    let width = (max_x - min_x).max(0) as usize;
    let height = (max_y - min_y).max(0) as usize;
    let mut pixels = vec![DualPixel::default(); width * height];

    for (outlined, accent) in &glyphs {
        let bounds = outlined.px_bounds();
        let ox = bounds.min.x.floor() as i32 - min_x;
        let oy = bounds.min.y.floor() as i32 - min_y;
        outlined.draw(|gx, gy, cov| {
            let px = ox + gx as i32;
            let py = oy + gy as i32;
            if px >= 0 && py >= 0 && (px as usize) < width && (py as usize) < height {
                let slot = &mut pixels[py as usize * width + px as usize];
                if *accent {
                    slot.accent = slot.accent.max(cov);
                } else {
                    slot.primary = slot.primary.max(cov);
                }
            }
        });
    }

    RasterGrid {
        width,
        height,
        pixels,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellTone {
    Space,
    Primary,
    Accent,
}

struct QuadrantRow {
    cells: Vec<(char, CellTone)>,
}

/// Build the aspect-corrected 2×2 Unicode quadrant rows (~65 cols × 6 rows).
///
/// Terminal cells are roughly twice as tall as they are wide, so each 2×2
/// subpixel is ~1:2 (width:height). Scaling horizontally by ~1.95× compensates
/// for cell aspect ratio while targeting ~65 columns × 6 rows.
fn build_quadrant_rows() -> Vec<QuadrantRow> {
    // Target ~64-66 columns × 6 rows with aspect-corrected Orbitron geometry.
    let grid = rasterize_wordmark(15.6 * 1.85, 16.0, 0.5);
    let cols = grid.width.div_ceil(2);
    let rows = grid.height.div_ceil(2);
    const THRESHOLD: f32 = 0.40;

    let mut out = Vec::with_capacity(rows);
    for cy in 0..rows {
        let mut cells = Vec::with_capacity(cols);
        for cx in 0..cols {
            let x0 = cx * 2;
            let y0 = cy * 2;
            let samples = [
                grid.get(x0, y0),
                grid.get(x0 + 1, y0),
                grid.get(x0, y0 + 1),
                grid.get(x0 + 1, y0 + 1),
            ];

            let mut mask = 0usize;
            let mut accent_weight = 0.0f32;
            let mut primary_weight = 0.0f32;

            for (bit, sample) in samples.iter().enumerate() {
                if sample.max_cov() >= THRESHOLD {
                    mask |= 1 << bit;
                    if sample.is_accent() {
                        accent_weight += sample.accent;
                    } else {
                        primary_weight += sample.primary;
                    }
                }
            }

            let ch = QUADRANTS[mask];
            let tone = if mask == 0 {
                CellTone::Space
            } else if accent_weight >= primary_weight {
                CellTone::Accent
            } else {
                CellTone::Primary
            };
            cells.push((ch, tone));
        }

        // Trim trailing empty cells on each row so lines stay neat.
        while matches!(cells.last(), Some((' ', CellTone::Space))) {
            cells.pop();
        }
        out.push(QuadrantRow { cells });
    }

    // Drop completely blank leading/trailing rows.
    while out.first().map(|r| r.cells.is_empty()).unwrap_or(false) {
        out.remove(0);
    }
    while out.last().map(|r| r.cells.is_empty()).unwrap_or(false) {
        out.pop();
    }

    out
}

/// Dimensions `(cols, rows)` of the full 2×2 quadrant wordmark.
#[allow(dead_code)]
pub fn quadrant_dimensions() -> (usize, usize) {
    let rows = build_quadrant_rows();
    let max_cols = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
    (max_cols, rows.len())
}

fn accent_style() -> Style {
    Style::default()
        .fg(Color::Rgb(ACCENT_RGB.0, ACCENT_RGB.1, ACCENT_RGB.2))
        .add_modifier(Modifier::BOLD)
}

fn primary_style() -> Style {
    Style::default().add_modifier(Modifier::BOLD)
}

/// Render the `"Cricket L I"` wordmark as a `ratatui::text::Text<'static>`
/// (used for Phase 4 TUI welcome header and `/about`).
///
/// Degrades cleanly to a compact single-line styled header below
/// [`BANNER_MIN_WIDTH`] (68 columns).
pub fn render_ratatui_banner(width: usize) -> Text<'static> {
    if width < BANNER_MIN_WIDTH {
        return Text::from(vec![Line::from(vec![
            Span::styled("C", accent_style()),
            Span::styled("ricket ", primary_style()),
            Span::styled("L", accent_style()),
            Span::raw(" "),
            Span::styled("I", accent_style()),
        ])]);
    }

    let rows = build_quadrant_rows();
    let mut lines = Vec::with_capacity(rows.len());
    for row in rows {
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut current_tone: Option<CellTone> = None;
        let mut buf = String::new();

        for (ch, tone) in row.cells {
            if current_tone == Some(tone) {
                buf.push(ch);
            } else {
                if let Some(prev) = current_tone.replace(tone) {
                    spans.push(span_for_tone(prev, std::mem::take(&mut buf)));
                }
                buf.push(ch);
            }
        }
        if let Some(last) = current_tone {
            spans.push(span_for_tone(last, buf));
        }
        lines.push(Line::from(spans));
    }

    Text::from(lines)
}

fn span_for_tone(tone: CellTone, text: String) -> Span<'static> {
    match tone {
        CellTone::Space => Span::raw(text),
        CellTone::Primary => Span::styled(text, primary_style()),
        CellTone::Accent => Span::styled(text, accent_style()),
    }
}

/// Render the `"Cricket L I"` wordmark as an ANSI-colored (or plain Unicode)
/// string for REPL startup and `/about`.
///
/// Built directly from [`render_ratatui_banner`] so TUI and REPL output stay
/// identical. Degrades cleanly to a compact single-line header below
/// [`BANNER_MIN_WIDTH`].
pub fn render_ansi_banner(width: usize, use_color: bool) -> String {
    let text = render_ratatui_banner(width);
    let accent_on = format!(
        "\x1b[1;38;2;{};{};{}m",
        ACCENT_RGB.0, ACCENT_RGB.1, ACCENT_RGB.2
    );
    let primary_on = "\x1b[1m";
    let reset = "\x1b[0m";

    let mut out = String::new();
    for (idx, line) in text.lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        for span in &line.spans {
            if !use_color {
                out.push_str(&span.content);
                continue;
            }
            if matches!(
                span.style.fg,
                Some(Color::Rgb(r, g, b)) if (r, g, b) == ACCENT_RGB
            ) {
                out.push_str(&accent_on);
                out.push_str(&span.content);
                out.push_str(reset);
            } else if span.style.add_modifier.contains(Modifier::BOLD) {
                out.push_str(primary_on);
                out.push_str(&span.content);
                out.push_str(reset);
            } else {
                out.push_str(&span.content);
            }
        }
    }
    out
}

/// Strict gate controlling whether the startup banner may be printed.
///
/// Suppressed in single-command (`-c`), subcommands (`auth`, `local`),
/// `--list-tools`/`--list-sessions`, `--receipt json`, and non-TTY stdout.
pub fn should_show_banner(
    is_tty: bool,
    is_single_command: bool,
    is_subcommand: bool,
    is_list_flag: bool,
    receipt_format: ReceiptFormat,
) -> bool {
    is_tty
        && !is_single_command
        && !is_subcommand
        && !is_list_flag
        && receipt_format != ReceiptFormat::Json
}

/// Whether the current terminal supports the Kitty Graphics Protocol outside
/// alternate-screen mode.
pub fn supports_kitty_graphics() -> bool {
    supports_kitty_graphics_env(
        std::env::var("KITTY_WINDOW_ID").ok().as_deref(),
        std::env::var("TERM").ok().as_deref(),
        std::env::var("TERM_PROGRAM").ok().as_deref(),
        std::env::var("TMUX").ok().as_deref(),
        std::env::var("NO_COLOR").ok().as_deref(),
        std::env::var("CRICKET_NO_KITTY").ok().as_deref(),
    )
}

pub(crate) fn supports_kitty_graphics_env(
    kitty_window_id: Option<&str>,
    term: Option<&str>,
    term_program: Option<&str>,
    tmux: Option<&str>,
    no_color: Option<&str>,
    no_kitty: Option<&str>,
) -> bool {
    if no_color.is_some() || no_kitty.is_some() {
        return false;
    }
    // Avoid sending raw APC graphics sequences through tmux without passthrough.
    if tmux.map(|v| !v.is_empty()).unwrap_or(false) {
        return false;
    }
    if kitty_window_id.map(|v| !v.is_empty()).unwrap_or(false) {
        return true;
    }
    if matches!(term, Some("xterm-kitty" | "xterm-ghostty")) {
        return true;
    }
    matches!(
        term_program.map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("ghostty" | "wezterm" | "kitty")
    )
}

/// Render a crisp 32-bit RGBA Kitty Graphics Protocol payload (`a=T,f=32`)
/// for `"Cricket L I"`, chunked to <= 4096 base64 bytes per APC sequence.
pub fn render_kitty_rgba(height_px: u32) -> Option<String> {
    let scale = (height_px.clamp(24, 160)) as f32;
    let grid = rasterize_wordmark(scale, scale, scale * 0.03);
    if grid.width == 0 || grid.height == 0 {
        return None;
    }

    let pad = 4usize;
    let w = grid.width + pad * 2;
    let h = grid.height + pad * 2;
    let mut rgba = vec![0u8; w * h * 4];

    for y in 0..grid.height {
        for x in 0..grid.width {
            let p = grid.get(x, y);
            let cov = p.max_cov().clamp(0.0, 1.0);
            if cov <= 0.001 {
                continue;
            }
            let (r, g, b) = if p.is_accent() {
                ACCENT_RGB
            } else {
                PRIMARY_RGBA_RGB
            };
            let alpha = (cov * 255.0).round().clamp(0.0, 255.0) as u8;
            let idx = ((y + pad) * w + (x + pad)) * 4;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = alpha;
        }
    }

    let encoded = base64_encode(&rgba);
    const CHUNK_SIZE: usize = 4096;
    let chunks: Vec<&str> = encoded
        .as_bytes()
        .chunks(CHUNK_SIZE)
        .map(|c| std::str::from_utf8(c).expect("base64 is valid ASCII"))
        .collect();

    let mut out = String::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let more = usize::from(i + 1 < chunks.len());
        if i == 0 {
            let _ = write!(out, "\x1b_Ga=T,f=32,s={w},v={h},m={more};{chunk}\x1b\\");
        } else {
            let _ = write!(out, "\x1b_Gm={more};{chunk}\x1b\\");
        }
    }
    Some(out)
}

/// Render the startup banner for the interactive REPL: uses Kitty Graphics
/// Protocol when supported and allowed (outside alternate-screen mode), else
/// falls back to the ANSI 2×2 quadrant banner (or compact header below 68 cols).
pub fn render_startup_banner(width: usize, use_color: bool, allow_kitty: bool) -> String {
    if allow_kitty && use_color && width >= BANNER_MIN_WIDTH && supports_kitty_graphics() {
        if let Some(kitty) = render_kitty_rgba(56) {
            return kitty;
        }
    }
    render_ansi_banner(width, use_color)
}

/// Detect current terminal column width (checks `COLUMNS`, then `TIOCGWINSZ`
/// on Unix, defaulting to 80).
pub fn terminal_width() -> usize {
    if let Ok(cols) = std::env::var("COLUMNS") {
        if let Ok(n) = cols.trim().parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Winsize {
            ws_row: u16,
            ws_col: u16,
            ws_xpixel: u16,
            ws_ypixel: u16,
        }
        extern "C" {
            fn ioctl(fd: i32, request: u64, ...) -> i32;
        }
        // TIOCGWINSZ on Linux is 0x5413; macOS/BSD is 0x40087468.
        #[cfg(target_os = "linux")]
        const TIOCGWINSZ: u64 = 0x5413;
        #[cfg(not(target_os = "linux"))]
        const TIOCGWINSZ: u64 = 0x4008_7468;

        let mut ws = Winsize {
            ws_row: 0,
            ws_col: 0,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // Safety: standard POSIX TIOCGWINSZ ioctl on stdout (fd 1).
        let rc = unsafe { ioctl(1, TIOCGWINSZ, &mut ws) };
        if rc == 0 && ws.ws_col > 0 {
            return ws.ws_col as usize;
        }
    }
    80
}

/// Generate the outlined `"Cricket L I"` vector SVG directly from
/// `Orbitron-ExtraBold.ttf` glyph curves (`ab_glyph::OutlineCurve`).
#[allow(dead_code)]
pub fn render_svg_wordmark() -> String {
    let font = load_font();
    let scale = PxScale::from(72.0);
    let scaled = font.as_scaled(scale);
    let sf = scale.y / font.height_unscaled();

    let mut caret_x = 0.0f32;
    let baseline_y = scaled.ascent();
    let mut prev_id = None;
    let mut primary_path = String::new();
    let mut accent_path = String::new();

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let mut update_bounds = |x: f32, y: f32| {
        if x < min_x {
            min_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if x > max_x {
            max_x = x;
        }
        if y > max_y {
            max_y = y;
        }
    };

    for (idx, ch) in WORDMARK_TEXT.chars().enumerate() {
        let id = font.glyph_id(ch);
        if let Some(prev) = prev_id {
            caret_x += scaled.kern(prev, id);
        }
        if let Some(outline) = font.outline(id) {
            let target = if is_accent_char(idx, ch) {
                &mut accent_path
            } else {
                &mut primary_path
            };
            let mut last_end: Option<(f32, f32)> = None;
            let map_pt = |p: ab_glyph::Point| -> (f32, f32) {
                (caret_x + p.x * sf, baseline_y - p.y * sf)
            };

            for curve in &outline.curves {
                match *curve {
                    OutlineCurve::Line(p0, p1) => {
                        let a = map_pt(p0);
                        let b = map_pt(p1);
                        update_bounds(a.0, a.1);
                        update_bounds(b.0, b.1);
                        if !points_close(last_end, a) {
                            if last_end.is_some() {
                                target.push_str("Z ");
                            }
                            let _ = write!(target, "M{:.2} {:.2} ", a.0, a.1);
                        }
                        let _ = write!(target, "L{:.2} {:.2} ", b.0, b.1);
                        last_end = Some(b);
                    }
                    OutlineCurve::Quad(p0, p1, p2) => {
                        let a = map_pt(p0);
                        let c = map_pt(p1);
                        let b = map_pt(p2);
                        update_bounds(a.0, a.1);
                        update_bounds(c.0, c.1);
                        update_bounds(b.0, b.1);
                        if !points_close(last_end, a) {
                            if last_end.is_some() {
                                target.push_str("Z ");
                            }
                            let _ = write!(target, "M{:.2} {:.2} ", a.0, a.1);
                        }
                        let _ = write!(target, "Q{:.2} {:.2} {:.2} {:.2} ", c.0, c.1, b.0, b.1);
                        last_end = Some(b);
                    }
                    OutlineCurve::Cubic(p0, p1, p2, p3) => {
                        let a = map_pt(p0);
                        let c1 = map_pt(p1);
                        let c2 = map_pt(p2);
                        let b = map_pt(p3);
                        update_bounds(a.0, a.1);
                        update_bounds(c1.0, c1.1);
                        update_bounds(c2.0, c2.1);
                        update_bounds(b.0, b.1);
                        if !points_close(last_end, a) {
                            if last_end.is_some() {
                                target.push_str("Z ");
                            }
                            let _ = write!(target, "M{:.2} {:.2} ", a.0, a.1);
                        }
                        let _ = write!(
                            target,
                            "C{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} ",
                            c1.0, c1.1, c2.0, c2.1, b.0, b.1
                        );
                        last_end = Some(b);
                    }
                }
            }
            if last_end.is_some() {
                target.push_str("Z ");
            }
        }
        caret_x += scaled.h_advance(id) + 2.0;
        prev_id = Some(id);
    }

    let pad_x = 28.0f32;
    let pad_y = 22.0f32;
    let vb_x = (min_x - pad_x).floor();
    let vb_y = (min_y - pad_y).floor();
    let vb_w = ((max_x - min_x) + pad_x * 2.0).ceil();
    let vb_h = ((max_y - min_y) + pad_y * 2.0).ceil();

    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb_x:.0} {vb_y:.0} {vb_w:.0} {vb_h:.0}" width="{vb_w:.0}" height="{vb_h:.0}" role="img" aria-label="Cricket L I">
  <title>Cricket L I</title>
  <rect x="{vb_x:.0}" y="{vb_y:.0}" width="{vb_w:.0}" height="{vb_h:.0}" rx="12" fill="#0f172a"/>
  <path d="{primary}" fill="#f8fafc" fill-rule="nonzero"/>
  <path d="{accent}" fill="#22c55e" fill-rule="nonzero"/>
</svg>
"##,
        primary = primary_path.trim(),
        accent = accent_path.trim(),
    )
}

#[allow(dead_code)]
fn points_close(prev: Option<(f32, f32)>, next: (f32, f32)) -> bool {
    match prev {
        Some((px, py)) => (px - next.0).abs() < 0.05 && (py - next.1).abs() < 0.05,
        None => false,
    }
}

/// Minimal pure-Rust RFC 4648 standard base64 encoder (used for Kitty Graphics Protocol).
pub(crate) fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadrant_dimensions_are_compact_and_well_proportioned() {
        let (cols, rows) = quadrant_dimensions();
        assert!(
            (55..=72).contains(&cols),
            "expected ~65 columns, got {cols}"
        );
        assert!(
            (4..=7).contains(&rows),
            "expected ~6 rows, got {rows}"
        );
    }

    #[test]
    fn ratatui_banner_degrades_cleanly_below_68_cols() {
        let narrow = render_ratatui_banner(67);
        assert_eq!(narrow.lines.len(), 1);
        let text: String = narrow.lines[0]
            .spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect();
        assert_eq!(text, "Cricket L I");

        let wide = render_ratatui_banner(80);
        assert!(wide.lines.len() >= 4, "expected multi-row quadrant banner");
        let has_accent = wide.lines.iter().any(|l| {
            l.spans.iter().any(|s| {
                s.style.fg == Some(Color::Rgb(ACCENT_RGB.0, ACCENT_RGB.1, ACCENT_RGB.2))
            })
        });
        assert!(has_accent, "expected C/L/I accent spans in ratatui banner");
    }

    #[test]
    fn ansi_banner_respects_width_and_color_flag() {
        let plain_narrow = render_ansi_banner(60, false);
        assert_eq!(plain_narrow, "Cricket L I");
        assert!(!plain_narrow.contains('\x1b'));

        let color_narrow = render_ansi_banner(60, true);
        assert!(color_narrow.contains("\x1b[1;38;2;34;197;94mC"));

        let plain_wide = render_ansi_banner(80, false);
        assert!(!plain_wide.contains('\x1b'));
        assert!(plain_wide.lines().count() >= 4);

        let color_wide = render_ansi_banner(80, true);
        assert!(color_wide.contains("\x1b[1;38;2;34;197;94m"));
    }

    #[test]
    fn suppression_matrix_blocks_non_tty_single_cmd_subcommand_list_and_json() {
        assert!(should_show_banner(true, false, false, false, ReceiptFormat::Text));
        assert!(should_show_banner(true, false, false, false, ReceiptFormat::Off));
        assert!(!should_show_banner(false, false, false, false, ReceiptFormat::Text));
        assert!(!should_show_banner(true, true, false, false, ReceiptFormat::Text));
        assert!(!should_show_banner(true, false, true, false, ReceiptFormat::Text));
        assert!(!should_show_banner(true, false, false, true, ReceiptFormat::Text));
        assert!(!should_show_banner(true, false, false, false, ReceiptFormat::Json));
    }

    #[test]
    fn kitty_detection_and_rgba_chunking_work() {
        assert!(supports_kitty_graphics_env(Some("1"), None, None, None, None, None));
        assert!(supports_kitty_graphics_env(None, Some("xterm-kitty"), None, None, None, None));
        assert!(supports_kitty_graphics_env(None, None, Some("ghostty"), None, None, None));
        assert!(!supports_kitty_graphics_env(Some("1"), None, None, Some("/tmp/tmux"), None, None));
        assert!(!supports_kitty_graphics_env(Some("1"), None, None, None, Some("1"), None));
        assert!(!supports_kitty_graphics_env(Some("1"), None, None, None, None, Some("1")));
        assert!(!supports_kitty_graphics_env(None, Some("xterm-256color"), None, None, None, None));

        let payload = render_kitty_rgba(40).expect("kitty rgba payload");
        assert!(payload.starts_with("\x1b_Ga=T,f=32,s="));
        assert!(payload.ends_with("\x1b\\"));
        assert!(
            payload.contains("m=0;"),
            "final chunk must terminate with m=0"
        );
    }

    #[test]
    fn base64_encoder_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn svg_wordmark_contains_outlined_primary_and_accent_paths() {
        let svg = render_svg_wordmark();
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("aria-label=\"Cricket L I\""));
        assert!(svg.contains("fill=\"#f8fafc\""));
        assert!(svg.contains("fill=\"#22c55e\""));
        assert!(svg.contains("M"));
        assert!(svg.contains("Z\""));

        let asset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("cricket-li.svg");
        if std::env::var_os("CRICKET_UPDATE_SVG").is_some() {
            std::fs::write(&asset_path, &svg).unwrap();
        }
        let on_disk = std::fs::read_to_string(&asset_path)
            .expect("assets/cricket-li.svg must exist");
        assert_eq!(on_disk, svg, "assets/cricket-li.svg is out of sync with render_svg_wordmark()");
    }
}
