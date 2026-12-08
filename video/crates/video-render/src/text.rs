//! Text drawn at any size into a picture (`video/DESIGN.md` "Scenes"): a TrueType font (`fontdue`), or the game's own
//! font, its 8 x 8 background tiles (asm:Chr_CommonBackgroundPatterns: `$00`-`$09` digits, `$0A`-`$23` A-Z, `$24`
//! blank, `$28`-`$2F` punctuation; zelda-asm `docs/rom-data.md`) scaled up by a whole number, sharp. Each glyph of
//! each size is drawn once and kept.

use crate::Image;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// A glyph drawn: its coverage (0-255, `width` x `height`), its top-left from the pen on the baseline, its advance.
#[derive(Clone, Debug)]
struct Glyph {
    width: usize,
    height: usize,
    left: i32,
    top: i32,
    advance: f32,
    coverage: Vec<u8>,
}

enum Kind {
    Outline(Box<fontdue::Font>),
    /// The game's tiles by character, each 8 x 8, set or not.
    Tiles(HashMap<char, [bool; 64]>),
}

/// A font, its glyphs kept by (character, size).
pub struct Font {
    kind: Kind,
    glyphs: Mutex<HashMap<(char, u32), Arc<Glyph>>>,
}

impl std::fmt::Debug for Font {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.kind {
            Kind::Outline(_) => "Font(outline)",
            Kind::Tiles(_) => "Font(game)",
        })
    }
}

/// The game's character codes, by background tile (zelda-asm `docs/rom-data.md`).
const GAME_CHARS: &[(u8, char)] = &[
    (0x28, ','),
    (0x29, '!'),
    (0x2A, '\''),
    (0x2B, '&'),
    (0x2C, '.'),
    (0x2D, '"'),
    (0x2E, '?'),
    (0x2F, '-'),
];

impl Font {
    /// A TrueType or OpenType font file.
    pub fn open(path: &Path) -> anyhow::Result<Font> {
        let bytes = std::fs::read(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let font = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default())
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        Ok(Font { kind: Kind::Outline(Box::new(font)), glyphs: Mutex::new(HashMap::new()) })
    }

    /// The game's own font, from the ROM's program (`prg`): its digits, letters and punctuation, a colon and a plus
    /// made from its full stop and dash (it has neither), and a slash, a percent sign and a "greater than".
    pub fn game(prg: &[u8]) -> Font {
        let tiles = zelda::graphics::background_patterns(prg, true);
        let tile = |i: u8| -> [bool; 64] { std::array::from_fn(|p| tiles.0[usize::from(i)][p] != 0) };
        let mut glyphs: HashMap<char, [bool; 64]> = HashMap::new();
        for d in 0..10u8 {
            glyphs.insert(char::from(b'0' + d), tile(d));
        }
        for l in 0..26u8 {
            glyphs.insert(char::from(b'A' + l), tile(0x0A + l));
        }
        glyphs.insert(' ', [false; 64]);
        for &(code, c) in GAME_CHARS {
            glyphs.insert(c, tile(code));
        }
        // The full stop's dot, lifted for a colon's upper dot; a plus from the dash's bar crossed.
        let stop = tile(0x2C);
        let rows = |g: &[bool; 64]| (0..8).filter(|r| (0..8).any(|c| g[r * 8 + c])).collect::<Vec<usize>>();
        let dot_rows = rows(&stop);
        let mut colon = stop;
        if let (Some(&first), Some(&last)) = (dot_rows.first(), dot_rows.last()) {
            let lift = (last - first + 1) * 2;
            for r in dot_rows.iter().filter(|&&r| r >= lift) {
                for c in 0..8 {
                    colon[(r - lift) * 8 + c] |= stop[r * 8 + c];
                }
            }
        }
        glyphs.insert(':', colon);
        let dash = tile(0x2F);
        let mut plus = dash;
        let bar: Vec<usize> = rows(&dash);
        let cols: Vec<usize> = (0..8).filter(|c| bar.iter().any(|r| dash[r * 8 + c])).collect();
        if let (Some(&mid_r), Some(&c0), Some(&c1)) = (bar.first(), cols.first(), cols.last()) {
            let (mid_c, half) = ((c0 + c1) / 2, (c1 - c0) / 2);
            for r in mid_r.saturating_sub(half)..=(mid_r + half).min(7) {
                plus[r * 8 + mid_c] = true;
                plus[r * 8 + mid_c + 1 - (c1 - c0 + 1) % 2] = true;
            }
        }
        glyphs.insert('+', plus);
        // A slash, two pixels wide like the letters' strokes, over their seven rows (row 7 is the gap below).
        let mut slash = [false; 64];
        for r in 0..7usize {
            let c = ((6 - r) * 5 + 3) / 6;
            slash[r * 8 + c] = true;
            slash[r * 8 + c + 1] = true;
        }
        glyphs.insert('/', slash);
        // A percent: the slash with a two-pixel dot at its top-left and its bottom-right.
        let mut percent = slash;
        for (r, c) in [(0, 0), (0, 1), (1, 0), (1, 1), (5, 5), (5, 6), (6, 5), (6, 6)] {
            percent[r * 8 + c] = true;
        }
        glyphs.insert('%', percent);
        // A "greater than", two pixels wide, its point at the middle of the seven rows.
        let mut greater = [false; 64];
        for r in 0..7usize {
            let c = 1 + r.min(6 - r);
            greater[r * 8 + c] = true;
            greater[r * 8 + c + 1] = true;
        }
        glyphs.insert('>', greater);
        Font { kind: Kind::Tiles(glyphs), glyphs: Mutex::new(HashMap::new()) }
    }

    /// The height above the baseline of capitals and digits at `px` (an outline font's capital H).
    pub fn ascent(&self, px: f32) -> f32 {
        match &self.kind {
            Kind::Outline(f) => {
                let m = f.metrics('H', px);
                (m.height as i32 + m.ymin) as f32
            }
            Kind::Tiles(_) => 7.0 * tile_scale(px) as f32,
        }
    }

    /// How wide `text` is at `px`.
    pub fn width(&self, text: &str, px: f32) -> f32 {
        text.chars().map(|c| self.glyph(c, px).advance).sum()
    }

    /// Draw `text` at `px` (an outline font's em size; the game's, its height rounded to whole tiles of 8) with its
    /// baseline's start at (`x`, `baseline`), in `color` (straight alpha), over `image`. Returns the pen's end.
    pub fn draw(&self, image: &mut Image, text: &str, px: f32, x: f32, baseline: f32, color: [u8; 4]) -> f32 {
        let mut pen = x;
        for c in text.chars() {
            let g = self.glyph(c, px);
            let (gx, gy) = (pen.round() as i32 + g.left, baseline.round() as i32 + g.top);
            for row in 0..g.height {
                let y = gy + row as i32;
                if y < 0 || y >= image.height as i32 {
                    continue;
                }
                for col in 0..g.width {
                    let xx = gx + col as i32;
                    let cover = g.coverage[row * g.width + col];
                    if cover == 0 || xx < 0 || xx >= image.width as i32 {
                        continue;
                    }
                    let alpha = (u32::from(color[3]) * u32::from(cover) / 255) as u8;
                    let i = (y as usize * image.width as usize + xx as usize) * 4;
                    crate::canvas::over(&mut image.rgba[i..i + 4], [color[0], color[1], color[2], alpha]);
                }
            }
            pen += g.advance;
        }
        pen
    }

    /// The glyph of `c` at `px`, drawn the first time; the lock is held only to find or keep it.
    fn glyph(&self, c: char, px: f32) -> Arc<Glyph> {
        let key = (c, (px * 16.0).round() as u32);
        if let Some(g) = self.glyphs.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return Arc::clone(g);
        }
        let g = Arc::new(self.draw_glyph(c, px));
        let mut glyphs = self.glyphs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(glyphs.entry(key).or_insert(g))
    }

    fn draw_glyph(&self, c: char, px: f32) -> Glyph {
        match &self.kind {
            Kind::Outline(f) => {
                let (m, coverage) = f.rasterize(c, px);
                Glyph {
                    width: m.width,
                    height: m.height,
                    left: m.xmin,
                    top: -(m.height as i32 + m.ymin),
                    advance: m.advance_width,
                    coverage,
                }
            }
            Kind::Tiles(tiles) => {
                let s = tile_scale(px);
                let bits = tiles.get(&c.to_ascii_uppercase()).copied().unwrap_or([false; 64]);
                let size = 8 * s;
                let mut coverage = vec![0u8; size * size];
                for (i, cover) in coverage.iter_mut().enumerate() {
                    let (r, col) = (i / size / s, i % size / s);
                    if bits[r * 8 + col] {
                        *cover = 255;
                    }
                }
                // A tile's letters sit on its row 7: the baseline under it.
                Glyph { width: size, height: size, left: 0, top: -(7 * s as i32), advance: size as f32, coverage }
            }
        }
    }
}

/// The game font's whole-number scale for `px`: its 8-pixel tiles the largest whole step no taller than `px` (so text
/// laid out for a size fits it).
fn tile_scale(px: f32) -> usize {
    ((px / 8.0).floor() as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ink(image: &Image) -> usize {
        image.rgba.chunks_exact(4).filter(|p| p[3] > 0).count()
    }

    #[test]
    fn an_outline_font_draws_wider_text_wider() {
        let Ok(font) = Font::open(Path::new("/usr/share/fonts/noto/NotoSans-Regular.ttf")) else { return };
        assert!(font.width("12:34.5", 40.0) > font.width("1:23", 40.0));
        let mut image = Image::new(300, 60);
        let end = font.draw(&mut image, "Level 3", 40.0, 10.0, 45.0, [255, 255, 255, 255]);
        assert!((end - 10.0 - font.width("Level 3", 40.0)).abs() < 0.01);
        assert!(ink(&image) > 200);
    }

    #[test]
    fn the_game_font_is_its_tiles_whole_and_has_a_colon_and_a_plus() {
        let Some(bytes) = test_rom::bytes() else { return };
        let rom = zcore::Rom::from_ines(&bytes).unwrap();
        let font = Font::game(rom.prg());
        assert_eq!(font.width("ZELDA", 24.0), 5.0 * 24.0, "tiles of 8 scaled 3 times");
        for c in ['A', '7', ':', '+', '.', '-', '/'] {
            let mut image = Image::new(24, 24);
            font.draw(&mut image, &c.to_string(), 24.0, 0.0, 21.0, [255, 255, 255, 255]);
            assert!(ink(&image) > 0, "{c:?} draws");
            assert_eq!(ink(&image) % 9, 0, "{c:?}: whole 3 x 3 blocks");
        }
        let (mut colon, mut stop) = (Image::new(8, 8), Image::new(8, 8));
        font.draw(&mut colon, ":", 8.0, 0.0, 7.0, [255; 4]);
        font.draw(&mut stop, ".", 8.0, 0.0, 7.0, [255; 4]);
        assert_eq!(ink(&colon), 2 * ink(&stop), "a colon is two full stops");
    }
}
