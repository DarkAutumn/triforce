//! A room's name shown as Link comes into it (`video/DESIGN.md` "Scenes"): a plate with the name fades in, holds and
//! fades out each time the run comes to play in a named room, once the scroll into it is done (`crate::moments`),
//! drawn `detail` times finer than its canvas. A room entered again starts its plate again; another named room
//! entered replaces it.

use crate::Image;
use crate::canvas::{Live, LiveFrame};
use crate::moments::Moments;
use crate::splits::{fill_rounded, stroke_rounded};
use crate::text::Font;
use std::collections::HashMap;
use std::sync::Arc;

/// Frames to fade in, to hold, to fade out.
pub const FADE_IN: u32 = 24;
pub const HOLD: u32 = 150;
pub const FADE_OUT: u32 = 36;

const PLATE: [u8; 4] = [11, 15, 28, 215];
const EDGE: [u8; 4] = [232, 196, 104, 230];
const TEXT: [u8; 4] = [244, 236, 214, 255];

/// The room names of a run, a live render: frame `t` is replay frame `frames[t]`.
pub struct RoomNames {
    /// Each entry into a named room: its replay frame and the name.
    entries: Vec<(u32, String)>,
    font: Arc<Font>,
    frames: Arc<[u32]>,
    width: u32,
    height: u32,
    detail: u32,
}

impl std::fmt::Debug for RoomNames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RoomNames({} entries)", self.entries.len())
    }
}

impl RoomNames {
    /// The names (by level and room) of the rooms the run with `moments` enters, `width` x `height` canvas pixels
    /// drawn `detail` times finer; frame t is replay frame `frames[t]`.
    pub fn new(
        names: &HashMap<(u8, u8), String>,
        moments: &Moments,
        font: Arc<Font>,
        frames: Arc<[u32]>,
        (width, height): (u32, u32),
        detail: u32,
    ) -> RoomNames {
        let entries = moments
            .rooms
            .iter()
            .filter_map(|&(f, level, room)| names.get(&(level, room)).map(|n| (f, n.clone())))
            .collect();
        RoomNames { entries, font, frames, width: width.max(1), height: height.max(1), detail: detail.max(1) }
    }

    /// The replay frame frame `t` shows (none past the end: `u32::MAX`, after every entry's fade).
    fn shown(&self, t: u64) -> u32 {
        usize::try_from(t).ok().and_then(|t| self.frames.get(t)).copied().unwrap_or(u32::MAX)
    }

    /// The name showing at replay frame `f` and how strongly (0-1).
    pub fn showing(&self, f: u32) -> Option<(&str, f32)> {
        let i = self.entries.partition_point(|(at, _)| *at <= f).checked_sub(1)?;
        let (at, name) = &self.entries[i];
        let age = f - at;
        let strength = if age < FADE_IN {
            (age + 1) as f32 / FADE_IN as f32
        } else if age < FADE_IN + HOLD {
            1.0
        } else if age < FADE_IN + HOLD + FADE_OUT {
            1.0 - (age - FADE_IN - HOLD) as f32 / FADE_OUT as f32
        } else {
            return None;
        };
        Some((name, strength))
    }

    /// The plate with `name` at `strength`: a rounded plate the box's size, the name centred on it.
    pub fn draw(&self, name: &str, strength: f32) -> Image {
        let (w, h) = (self.width * self.detail, self.height * self.detail);
        let mut image = Image::new(w, h);
        let fade = |c: [u8; 4]| [c[0], c[1], c[2], (f32::from(c[3]) * strength).round() as u8];
        let (wf, hf) = (w as f32, h as f32);
        let edge = (hf / 18.0).max(1.0);
        fill_rounded(&mut image, (0.0, 0.0, wf, hf), hf / 2.0, |_| fade(PLATE));
        stroke_rounded(&mut image, (0.0, 0.0, wf, hf), hf / 2.0, edge, fade(EDGE));
        let px = hf * 0.55;
        let x = (wf - self.font.width(name, px)) / 2.0;
        let baseline = (hf + self.font.ascent(px)) / 2.0;
        self.font.draw(&mut image, name, px, x, baseline, fade(TEXT));
        image
    }
}

impl Live for RoomNames {
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let f = self.shown(t);
        Ok(self.showing(f).map(|(name, s)| LiveFrame { image: Arc::new(self.draw(name, s)), x: 0, y: 0 }))
    }

    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        let f = self.shown(t);
        Ok(self.showing(f).map(|_| (0, 0, self.width * self.detail, self.height * self.detail)))
    }

    fn in_order(&self) -> bool {
        false
    }

    fn detail(&self) -> u32 {
        self.detail
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(moments: &Moments) -> Option<RoomNames> {
        let rom = zcore::Rom::from_ines(&test_rom::bytes()?).ok()?;
        let font = Font::game(rom.prg());
        let named = HashMap::from([((4, 0x32), "Breakfast Room".to_string()), ((5, 0x05), "Olive Garden".to_string())]);
        Some(RoomNames::new(&named, moments, Arc::new(font), Arc::from([0]), (120, 16), 4))
    }

    /// A named room's plate fades in, holds and fades out, through rooms without names entered meanwhile; the next
    /// named room replaces it at once.
    #[test]
    fn a_named_room_shows_its_name_for_a_while() {
        let rooms = vec![(100, 4, 0x31), (200, 4, 0x32), (300, 4, 0x33), (1000, 5, 0x05), (1010, 5, 0x15)];
        let moments = Moments { rooms, ..Moments::default() };
        let Some(names) = names(&moments) else { return };
        assert_eq!(names.showing(150), None, "4:0x31 has no name");
        let (name, s) = names.showing(200).unwrap();
        assert_eq!(name, "Breakfast Room");
        assert!(s > 0.0 && s < 0.1, "fading in: {s}");
        assert_eq!(names.showing(200 + FADE_IN + 10).unwrap().1, 1.0, "held past leaving the room");
        assert!(names.showing(200 + FADE_IN + HOLD + FADE_OUT / 2).unwrap().1 < 0.6);
        assert_eq!(names.showing(200 + FADE_IN + HOLD + FADE_OUT), None);
        assert_eq!(names.showing(1020).unwrap().0, "Olive Garden", "held into the next, unnamed, room");
    }
}
