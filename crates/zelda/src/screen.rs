//! What the screen is showing, read from RAM: a room being played, a room scroll, the stairs, a cave or a cellar, the
//! passage into or out of one (still showing the place left, or already the place entered), a level's curtain
//! opening, the menuing, or no room at all (`zelda-asm/mechanics.md` "Game modes"). Only the game's state: what a
//! tool does with it (leave frames out, place them) is the tool's.
//!
//! Every reading is of the RAM a frame left (after its update ran).

const CUR_LEVEL: usize = 0x10;
const IS_UPDATING_MODE: usize = 0x11;
const GAME_MODE: usize = 0x12;
const GAME_SUBMODE: usize = 0x13;
const PAUSE_STATE: usize = 0xE0;
const SUBMENU_STATE: usize = 0xE1;
/// The curtain's two columns, `ObjX[$0C]` and `ObjX[$0D]` (asm:Mode_UpdateCurtainEffect).
const CURTAIN_LEFT: usize = 0x7C;
const CURTAIN_RIGHT: usize = 0x7D;

/// A place under the ground: an overworld cave (modes `$0B`, `$0C`: the shortcut stairs' cave too) or a dungeon
/// cellar (mode 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Underground {
    Cave,
    Cellar,
}

/// What the play area shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Screen {
    /// No room: the title and its demo, the file menus, the continue / save menu, the ending (modes 0, 1, 8, `$0D`,
    /// `$0E`, `$0F`, `$13`).
    NoRoom,
    /// A level loading (mode 2) or its curtain opening on the level's first room (mode 3, asm:Mode3Unfurl_Update).
    /// `laid_out`: the room is laid out and the curtain opens on it (mode 3's update); `open`: the play area's pixel
    /// columns the curtain has drawn, `x0..x1` (empty while loading and laying out).
    Curtain { laid_out: bool, open: (u16, u16) },
    /// A room of the overworld or a dungeon: walked into or out of through a door or an edge (modes 4, 6), played
    /// (5), Link dying in it (`$11`) or taking a Triforce piece (`$12`).
    Room,
    /// Scrolling from one room to the next (mode 7).
    Scroll,
    /// Link going down a staircase or into a cave's mouth (mode `$10`), in the room he leaves.
    Stairs,
    /// Played in a cave or a cellar (its mode's update).
    Inside(Underground),
    /// Going into a cave or a cellar (`into`) or out of one (its mode's init: asm:ModeBCave_Init,
    /// asm:ModeCShortcut_Init, asm:Mode9Cellar_Init, asm:ModeALeaveCellar_Init). Until the place entered is
    /// `laid_out` (its layout submode has run) the picture is the place left (in a dungeon fading out), then the place
    /// entered (black until it fades in, in a dungeon); in between the screen is blank.
    Passing { underground: Underground, into: bool, laid_out: bool },
}

impl Screen {
    /// What the frame that left `ram` shows.
    pub fn read(ram: &[u8; 0x800]) -> Screen {
        let (mode, submode) = (ram[GAME_MODE], ram[GAME_SUBMODE]);
        let updating = ram[IS_UPDATING_MODE] != 0;
        let underground = |mode: u8| if mode == 0x09 { Underground::Cellar } else { Underground::Cave };
        match mode {
            0x02 => Screen::Curtain { laid_out: false, open: (0, 0) },
            0x03 if !updating => Screen::Curtain { laid_out: false, open: (0, 0) },
            0x03 => Screen::Curtain { laid_out: true, open: curtain_open(ram[CURTAIN_LEFT], ram[CURTAIN_RIGHT]) },
            0x04 | 0x05 | 0x06 | 0x11 | 0x12 => Screen::Room,
            0x07 => Screen::Scroll,
            0x10 => Screen::Stairs,
            0x09 | 0x0B | 0x0C if updating => Screen::Inside(underground(mode)),
            // The init's layout submode (3; mode $A's 4) lays the place entered out; the frame that runs it is the
            // first to leave the submode past it.
            0x09 | 0x0B | 0x0C => Screen::Passing { underground: underground(mode), into: true, laid_out: submode > 3 },
            // Mode $A's update never runs: its init goes on to mode 4. RoomId is already the room returned to.
            0x0A => {
                let from = if ram[CUR_LEVEL] == 0 { Underground::Cave } else { Underground::Cellar };
                Screen::Passing { underground: from, into: false, laid_out: submode > 4 }
            }
            _ => Screen::NoRoom,
        }
    }

    /// Whether the picture is a cave's (or a cellar's, `Cellar`): played in one, or passing with it on screen.
    pub fn shows(self, place: Underground) -> bool {
        match self {
            Screen::Inside(u) => u == place,
            Screen::Passing { underground, into, laid_out } => underground == place && into == laid_out,
            _ => false,
        }
    }
}

/// The play area's pixel columns `x0..x1` the curtain has drawn, its columns at `left` and `right` (each a play area
/// tile column + 1, the first moving left from `$10`, the second right from `$11`, a pair a step:
/// asm:Mode_UpdateCurtainEffect): tile columns `left + 1` to `right - 1` counted from 1.
fn curtain_open(left: u8, right: u8) -> (u16, u16) {
    let (x0, x1) = (u16::from(left) * 8, (u16::from(right).saturating_sub(1) * 8).min(256));
    if x1 > x0 { (x0, x1) } else { (0, 0) }
}

/// Whether the frame that left `ram` is menuing: the item submenu open (or opening, closing) or the game paused by
/// Select.
pub fn menuing(ram: &[u8; 0x800]) -> bool {
    ram[SUBMENU_STATE] != 0 || ram[PAUSE_STATE] == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ram(level: u8, mode: u8, submode: u8, updating: bool) -> [u8; 0x800] {
        let mut ram = [0u8; 0x800];
        (ram[CUR_LEVEL], ram[GAME_MODE], ram[GAME_SUBMODE], ram[IS_UPDATING_MODE]) =
            (level, mode, submode, u8::from(updating));
        ram
    }

    /// Into a cellar and out of it, as the frames of 2.0.1.2's run show them: the room above until the cellar's
    /// layout (mode 9 submode 3), the cellar from then on; the cellar until the room's layout (mode $A submode 4).
    #[test]
    fn a_cellar_is_on_screen_from_its_layout_to_the_layout_of_the_room() {
        let shown: Vec<bool> = [(0x10, 0, false), (0x09, 0, false), (0x09, 3, false), (0x09, 4, false),
            (0x09, 9, false), (0x09, 9, true), (0x0A, 0, false), (0x0A, 4, false), (0x0A, 5, false), (0x04, 0, false)]
            .iter()
            .map(|&(mode, sub, up)| Screen::read(&ram(3, mode, sub, up)).shows(Underground::Cellar))
            .collect();
        assert_eq!(shown, [false, false, false, true, true, true, true, true, false, false]);
        assert_eq!(Screen::read(&ram(3, 0x09, 9, true)), Screen::Inside(Underground::Cellar));
    }

    /// A cave is the same, in the overworld; mode $A out of one is told from a cellar by the level.
    #[test]
    fn a_cave_is_on_screen_from_its_layout_to_the_layout_of_the_overworld() {
        let shown: Vec<bool> = [(0x0B, 1, false), (0x0B, 3, false), (0x0B, 4, false), (0x0B, 0, true),
            (0x0C, 8, false), (0x0A, 1, false), (0x0A, 4, false), (0x0A, 5, false), (0x0A, 9, false)]
            .iter()
            .map(|&(mode, sub, up)| Screen::read(&ram(0, mode, sub, up)).shows(Underground::Cave))
            .collect();
        assert_eq!(shown, [false, false, true, true, true, true, true, false, false]);
        assert!(!Screen::read(&ram(0, 0x0A, 1, false)).shows(Underground::Cellar));
    }

    #[test]
    fn the_curtain_opens_from_the_middle() {
        let curtain = |left: u8, right: u8| {
            let mut r = ram(1, 0x03, 0, true);
            (r[CURTAIN_LEFT], r[CURTAIN_RIGHT]) = (left, right);
            Screen::read(&r)
        };
        assert_eq!(curtain(0x10, 0x11), Screen::Curtain { laid_out: true, open: (0, 0) }, "the first pair not yet");
        assert_eq!(curtain(0x0F, 0x12), Screen::Curtain { laid_out: true, open: (120, 136) });
        assert_eq!(curtain(0x01, 0x20), Screen::Curtain { laid_out: true, open: (8, 248) }, "the edges still black");
        assert_eq!(curtain(0x00, 0x21), Screen::Curtain { laid_out: true, open: (0, 256) });
        let mut laying_out = ram(1, 0x03, 4, false);
        (laying_out[CURTAIN_LEFT], laying_out[CURTAIN_RIGHT]) = (0x00, 0x21);
        assert_eq!(Screen::read(&laying_out), Screen::Curtain { laid_out: false, open: (0, 0) }, "old columns");
        assert_eq!(Screen::read(&ram(1, 0x02, 0, false)), Screen::Curtain { laid_out: false, open: (0, 0) });
    }

    #[test]
    fn the_other_modes() {
        assert_eq!(Screen::read(&ram(0, 0x05, 0, true)), Screen::Room);
        assert_eq!(Screen::read(&ram(0, 0x07, 0, true)), Screen::Scroll);
        assert_eq!(Screen::read(&ram(0, 0x10, 0, true)), Screen::Stairs);
        assert_eq!(Screen::read(&ram(0, 0x01, 0, true)), Screen::NoRoom);
        let mut r = ram(0, 0x05, 0, true);
        assert!(!menuing(&r));
        r[SUBMENU_STATE] = 1;
        assert!(menuing(&r));
    }
}
