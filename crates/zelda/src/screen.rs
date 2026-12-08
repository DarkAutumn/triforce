//! What the screen is showing, read from RAM (`zelda-asm/docs/mechanics.md` "Game modes"): every game mode and the step
//! it is at, by the mode's init and update jump tables. Only the game's state: what a tool does with it (leave frames
//! out, place them) is the tool's.
//!
//! Two layers:
//! - [`Screen::read`]: what the frame that left `ram` left, stateless (the mode, its submode, `IsUpdatingMode` and
//!   the bytes each step keeps its progress in).
//! - [`Tracker`]: frame after frame, what each frame's *picture* shows in game terms ([`Picture`]): which place it is
//!   drawn at, how far a room scroll has slid, a curtain's columns, whether the play area is blank. A frame's picture
//!   is drawn with what the frame before left: its NMI sends the tile and palette transfers the frame before queued,
//!   writes the scroll and sprites it left, and turns the video off when it left the sprite-0 split on (measured on
//!   three whole runs: the curtain's black tile columns, the blank screens of caves and cellars, the room scrolls).
//!   What RAM alone cannot say comes from the frames before: where Link died (a cave keeps the overworld room's
//!   `RoomId`), which kind of cave mode `$0A` leaves.

use crate::enums::Direction;
use crate::graphics::{ROOM_HEIGHT, ROOM_WIDTH};

/// This file's source: a cache of anything read through it is keyed by its hash (edit this file, the cache goes).
pub const SOURCE: &str = include_str!("screen.rs");

/// RAM read here (`zelda-asm/asm/Variables.inc`).
mod ram {
    pub const CUR_LEVEL: usize = 0x10;
    pub const IS_UPDATING_MODE: usize = 0x11;
    pub const GAME_MODE: usize = 0x12;
    pub const GAME_SUBMODE: usize = 0x13;
    /// `ObjTimer` of slot 0 (asm:Mode_UpdateCurtainEffect waits on it).
    pub const FLUTE_TIMER: usize = 0x3C;
    pub const VSCROLL_ADDR_HI: usize = 0x58;
    pub const UNDERGROUND_EXIT_TYPE: usize = 0x5A;
    pub const MODE_AFTER_STAIRS: usize = 0x5B;
    pub const ODD_BASE_NAME_TABLE: usize = 0x5F;
    pub const UNDERGROUND_ENTRANCE_TILE: usize = 0x65;
    /// Link's `ObjX`, `ObjY`, `ObjDir` (object slot 0).
    pub const OBJ_X: usize = 0x70;
    pub const OBJ_Y: usize = 0x84;
    pub const OBJ_DIR: usize = 0x98;
    /// The curtain's two columns, `ObjX[$0C]` and `ObjX[$0D]` (asm:Mode_UpdateCurtainEffect).
    pub const CURTAIN_LEFT: usize = 0x7C;
    pub const CURTAIN_RIGHT: usize = 0x7D;
    pub const PAUSE_STATE: usize = 0xE0;
    pub const SUBMENU_STATE: usize = 0xE1;
    pub const VSCROLL_ADDR_LO: usize = 0xE2;
    pub const ROOM_ID: usize = 0xEB;
    pub const CUR_H_SCROLL: usize = 0xFD;
    /// `ObjGridOffset` of slot 0.
    pub const OBJ_GRID_OFFSET: usize = 0x394;
    /// `ObjCollidedTile` of slot 0.
    pub const OBJ_COLLIDED_TILE: usize = 0x49E;
    pub const IS_ROOM_BRIGHTENING: usize = 0x51E;
    pub const WHIRLWIND_TELEPORTING_STATE: usize = 0x522;
}

/// The overworld's cave and dungeon entrance tile (asm:Warp_HandleOW).
const ENTRANCE_TILE: u8 = 0x24;

/// A place under the ground: an overworld cave (mode `$0B`), the shortcut stairs' cave (mode `$0C`), a dungeon cellar
/// (mode 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Underground {
    Cave,
    ShortcutCave,
    Cellar,
}

impl Underground {
    /// An overworld cave, the shortcut stairs' too.
    pub fn is_cave(self) -> bool {
        matches!(self, Underground::Cave | Underground::ShortcutCave)
    }
}

/// The file menus: choosing a file (mode 1), registering a name (`$0E`), eliminating a file (`$0F`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FileMenu {
    Select,
    Register,
    Eliminate,
}

/// A level's curtain (mode 3, asm:Mode3Unfurl_Init, asm:Mode3Unfurl_Update).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Curtain {
    /// The init's nine steps (clear the screen, choose the start room, attributes, status bar, lay the room out): the
    /// video held off (asm:Mode3Unfurl_Init_Sub0 sets `IsVideoHeldOff`).
    Blank,
    /// The room opening from the middle, a pair of tile columns every 6 frames: `open`, the play area's pixel
    /// columns `x0..x1` queued so far (empty before the first pair).
    Opening { open: (u16, u16) },
}

/// Walking into a room (mode 4, asm:Mode4Enter_Init, asm:Mode4Enter_UpdateEnterOrLeave).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Entering {
    /// The room is entered next frame (`Room_EnterCommon`, submode 0 of the init).
    Arriving,
    /// After a scroll (submode 1): the play area rows sent again, one a frame, only after scrolling into a dark room
    /// (`CurRow` < `$80`); else one frame.
    Redraw,
    /// Out of a dark room into a lit one: the palette fading in (submodes 2 and 3).
    FadeIn,
    /// Coming up out of a cave's or a dungeon's opening onto the overworld, a pixel every 4 frames
    /// (asm:Mode4Enter_StepOutside).
    RisingOut,
    /// Walking in through a doorway or an edge to the grid (or, out of a cellar or stairs, one frame).
    WalkingIn,
}

/// What holds play still in a room, cave or cellar (asm:Mode5Play_Update, in the order it tests them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Hold {
    /// The flute's tune (`FluteTimer`; asm:Flute_Wield).
    Flute,
    /// A candle's fire lighting a dark room (`IsRoomBrightening`; asm:Candle_UpdateRoomLight).
    Brightening,
    /// The item submenu open, opening or closing (`SubmenuState`).
    Submenu,
    /// Paused with Select (`PauseState` 1).
    Paused,
    /// The potion's heart refill (`PauseState` 2; asm:Potion_Wield, asm:World_FillHearts).
    PotionRefill,
    /// The whirlwind carrying Link off, or dropping him (`WhirlwindTeleportingState` 1, 2; asm:Whirlwind_Update_Full).
    Whirlwind { dropping: bool },
}

impl Hold {
    /// The item submenu or the pause: what a video leaves out as menuing.
    pub fn menuing(self) -> bool {
        matches!(self, Hold::Submenu | Hold::Paused)
    }
}

/// A room scroll (mode 7): its direction (Link's `ObjDir`), whether the whirlwind delivers Link, and how far along.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Scroll {
    pub dir: Direction,
    pub whirlwind: bool,
    pub phase: ScrollPhase,
}

/// The steps of a room scroll (asm:Mode7Scroll_InitSubmodes_JumpTable, asm:Mode7Scroll_UpdateSubmode_JumpTable).
/// Through the init `RoomId` is the room left (a whirlwind's: `WhirlwindPrevRoomId` from its first step); through
/// the update it is the room entered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScrollPhase {
    /// Init submode 0: a flute pond's colours run back before leaving (asm:Mode7Scroll_Init_Sub0).
    Waiting,
    /// Init submodes 1-5: the next room found (a dungeon's door out of the level goes to mode 2 from here,
    /// asm:Mode7Scroll_Init_Sub1), laid out and sent to the other name table.
    Loading,
    /// Init submode 6: fading to black into a dark room (asm:Mode7Scroll_Init_Sub6).
    FadeToDark,
    /// Update submode 0: the init just ended, the sprite-0 split armed (asm:Mode7Scroll_Init_Finish).
    Armed,
    /// Update submodes 1-2: the start position set (asm:Mode7Scroll_Update_Sub0, asm:Mode7Scroll_Update_Sub2).
    Starting,
    /// Update submode 3: sliding, `px` pixels from the room left (asm:Mode7Scroll_ScrollWorld).
    Moving { px: u16 },
    /// Update submodes 4-7: the room entered whole, its attributes sent, then mode 4 (asm:Mode7Scroll_Update_Sub7).
    Settling,
}

/// The mode stairs lead to (`ModeAfterStairs`; asm:Warp_StartStairsMode).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AfterStairs {
    /// Mode 9.
    Cellar,
    /// Mode `$0B`.
    Cave,
    /// Mode `$0C`.
    ShortcutCave,
    /// Mode 2: a level (asm:Warp_HandleOW). The game writes no other mode there.
    Level,
}

/// Which way a passage goes: into a cave or cellar (its mode's init) or out of one (mode `$0A`, which RAM tells from
/// a cellar only by the level: the shortcut cave's is [`Way::OutOfCave`] too).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Way {
    Into(Underground),
    OutOfCave,
    OutOfCellar,
}

/// Passing into or out of a cave or cellar (asm:ModeBCave_Init, asm:ModeCShortcut_Init, asm:Mode9Cellar_Init,
/// asm:ModeALeaveCellar_Init). `laid_out`: the place entered is in the tile map (its layout submode, 3, or mode
/// `$0A`'s 4, has run).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Passage {
    pub way: Way,
    pub phase: PassagePhase,
    pub laid_out: bool,
}

/// How far a passage has got, as the frame leaves it (the next frame's picture shows it). In the overworld the
/// sprite-0 split blanks the play area (asm:Scroll_WaitSprite0AndSplit turns the video off below the status bar in
/// modes 8 to `$10`); in a dungeon the background palette fades to black and back (asm:Palette_AnimateFade).
///
/// | Phase | into a cave (`$0B`, `$0C`) | into a cellar (`$09`) | out of a cave (`$0A`) | out of a cellar (`$0A`) |
/// |---|---|---|---|---|
/// | `Start` | 0 | 0-1 | 0 | 0-2 |
/// | `FadeOut` | | 2 | | 3 |
/// | `Blank` | 1-6 (split on) | 3-6 | 1-7 (split on) | 4-8 |
/// | `FadeIn` | | 7 | | 9 |
/// | `Arrived` | 7 | 8 | 8-`$0A` | `$0A` |
/// | `WalkIn` | 8 | 9 | | |
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassagePhase {
    /// Nothing changed on screen yet: the place left.
    Start,
    /// The place left fading out (a cellar's way only): never black on screen, Link's sprite and the background's
    /// first two palette rows do not fade (asm:Palette_AnimateFade), and the darkest step shows with `Blank`.
    FadeOut,
    /// The play area off or black while the place entered is laid out and sent.
    Blank,
    /// The place entered fading in (a cellar's way only), Link not drawn yet: black while its darkest step shows.
    FadeIn,
    /// The place entered on screen, Link not walking in yet (out of one: mode 4 next).
    Arrived,
    /// Link walking in: down a cave's mouth, down a cellar's stairs.
    WalkIn,
}

/// Link dying (mode `$11`, asm:Mode11Death_Init, asm:Mode11Death_Update_Full_JumpTable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Death {
    /// The init: Link flashing, 32 frames.
    Flash,
    /// Update submodes 0-6: the play area copied and turned red.
    Redraw,
    /// Submode 7: Link spinning four times.
    Spin,
    /// Submode 8: the room fading.
    Fade,
    /// Submode 9: Link turned grey (one frame).
    Grey,
    /// Submode `$0A`: grey Link waiting, then the spark.
    Spark,
    /// Submode `$0B`: the spark gone, waiting.
    Gone,
    /// Submode `$0C`: GAME OVER, then mode 8.
    GameOver,
}

/// The end of a level, a Triforce piece taken (mode `$12`, asm:Mode12EndLevel_Update_Full_JumpTable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EndLevel {
    /// The init and submode 0: Link lifting the piece, waiting.
    Lift,
    /// Submode 1: the background flashing.
    Flash,
    /// Submode 2: the hearts refilled.
    FillHearts,
    /// Submode 3: a wait, then the curtain closing from both edges, a pair of tile columns every 6 frames
    /// (asm:Mode12EndLevel_Update_Sub3CloseCurtain); `open`, the pixel columns `x0..x1` not yet covered.
    Closing { open: (u16, u16) },
    /// Submode 4: closed, Link holding the piece over black for `$80` frames, then mode 2 to the overworld
    /// (asm:Mode12EndLevel_Update_Sub4LeaveLevel).
    Closed,
}

/// The game won (mode `$13`, asm:Mode13WinGame_Init_JumpTable, asm:Mode13WinGame_Update_JumpTable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ending {
    /// Init submode 0: the curtain closing over Zelda's room (`open` as [`EndLevel::Closing`]'s;
    /// asm:Mode13WinGame_Init_Sub0Curtain).
    Closing { open: (u16, u16) },
    /// Init submodes 1-4: Link and Zelda, her thanks typed out, a pause.
    Thanks,
    /// Update submode 0: both holding Triforce pieces, the background flashing (asm:Mode13WinGame_Update_Sub0Flash).
    Flash,
    /// Update submodes 1-2: the peace text, a wait.
    Peace,
    /// Update submode 3: the credits scrolling (asm:Mode13WinGame_Update_Sub3Credits).
    Credits,
    /// Update submode 4 on: the last screen, waiting for Start (asm:Mode13WinGame_Update_Sub4WaitStart).
    WaitStart,
}

/// What the frame that left RAM left: the game mode and its step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Screen {
    /// Mode 0: the title and its story demo.
    Title,
    FileMenu(FileMenu),
    /// Mode 2: a level's patterns and data loading, the video off every frame (asm:Mode2Load_Init).
    LevelLoad,
    Curtain(Curtain),
    Entering(Entering),
    /// Mode 5: playing a room (overworld or dungeon); `Some` while held.
    Play(Option<Hold>),
    /// Mode 6: walking out of a dungeon room, through a wall when `through_wall` (a false or bombed wall; the walk
    /// asm:Mode6Leave_Init sets as `ObjGridOffset`).
    Leaving { through_wall: bool },
    Scroll(Scroll),
    /// Mode 8: the continue / save / retry menu.
    Continue,
    Passage(Passage),
    /// Playing in a cave or a cellar (its mode's update, the play update); `Some` while held.
    Inside(Underground, Option<Hold>),
    /// Mode `$0D`: saving.
    Save,
    /// Mode `$10`: Link going down stairs or (`sinking`) into an overworld opening, a pixel every 4 frames
    /// (asm:Mode10Stairs_Update_Full); `then` the mode after.
    Stairs { sinking: bool, then: AfterStairs },
    Death(Death),
    EndLevel(EndLevel),
    Ending(Ending),
    /// A game mode past `$13`, which the game never sets.
    Unknown { mode: u8 },
}

impl Screen {
    /// What the frame that left `ram` left.
    pub fn read(ram: &[u8; 0x800]) -> Screen {
        let (mode, sub) = (ram[ram::GAME_MODE], ram[ram::GAME_SUBMODE]);
        let updating = ram[ram::IS_UPDATING_MODE] != 0;
        let level = ram[ram::CUR_LEVEL];
        let under = |mode: u8| match mode {
            0x09 => Underground::Cellar,
            0x0B => Underground::Cave,
            _ => Underground::ShortcutCave,
        };
        match mode {
            0x00 => Screen::Title,
            0x01 => Screen::FileMenu(FileMenu::Select),
            0x0E => Screen::FileMenu(FileMenu::Register),
            0x0F => Screen::FileMenu(FileMenu::Eliminate),
            0x02 => Screen::LevelLoad,
            0x03 if !updating => Screen::Curtain(Curtain::Blank),
            // The tile columns after the left one and before the right one are queued (counted from 1).
            0x03 => Screen::Curtain(Curtain::Opening {
                open: columns(ram[ram::CURTAIN_LEFT].wrapping_add(1), ram[ram::CURTAIN_RIGHT].wrapping_sub(1)),
            }),
            0x04 => Screen::Entering(entering(ram, sub, updating)),
            0x05 => Screen::Play(hold(ram)),
            0x06 => Screen::Leaving { through_wall: updating && ram[ram::OBJ_GRID_OFFSET] != 0 },
            0x07 => Screen::Scroll(scroll(ram, sub, updating)),
            0x08 => Screen::Continue,
            0x09 | 0x0B | 0x0C if updating => Screen::Inside(under(mode), hold(ram)),
            0x09 | 0x0B | 0x0C => Screen::Passage(passage_in(under(mode), sub)),
            // Its update never runs: the init's last step goes on to mode 4 (asm:ModeALeaveCellar_Init_SubA_GoToMode4).
            0x0A => Screen::Passage(passage_out(level, sub)),
            0x0D => Screen::Save,
            0x10 => Screen::Stairs {
                sinking: ram[ram::OBJ_COLLIDED_TILE] == ENTRANCE_TILE,
                then: match ram[ram::MODE_AFTER_STAIRS] {
                    0x09 => AfterStairs::Cellar,
                    0x0B => AfterStairs::Cave,
                    0x0C => AfterStairs::ShortcutCave,
                    _ => AfterStairs::Level,
                },
            },
            0x11 => Screen::Death(match (updating, sub) {
                (false, _) => Death::Flash,
                (true, 0..=6) => Death::Redraw,
                (true, 7) => Death::Spin,
                (true, 8) => Death::Fade,
                (true, 9) => Death::Grey,
                (true, 0x0A) => Death::Spark,
                (true, 0x0B) => Death::Gone,
                (true, _) => Death::GameOver,
            }),
            0x12 => Screen::EndLevel(match (updating, sub) {
                (false, _) | (true, 0) => EndLevel::Lift,
                (true, 1) => EndLevel::Flash,
                (true, 2) => EndLevel::FillHearts,
                // The columns still open run from the right one (moving right) to the left one (moving left).
                (true, 3) => EndLevel::Closing { open: closing(ram) },
                (true, _) => EndLevel::Closed,
            }),
            0x13 => Screen::Ending(match (updating, sub) {
                (false, 0) => Ending::Closing { open: closing(ram) },
                (false, _) => Ending::Thanks,
                (true, 0) => Ending::Flash,
                (true, 1 | 2) => Ending::Peace,
                (true, 3) => Ending::Credits,
                (true, _) => Ending::WaitStart,
            }),
            mode => Screen::Unknown { mode },
        }
    }

    /// The item submenu or the pause holding play.
    pub fn menuing(self) -> bool {
        matches!(self, Screen::Play(Some(h)) | Screen::Inside(_, Some(h)) if h.menuing())
    }

    /// Whether the picture this leaves is of a place played or walked in, the place being `RoomId` (with the
    /// underground's kind inside one): a room being played, walked into or out of, a level's first room opening.
    fn settled(self) -> bool {
        matches!(
            self,
            Screen::Curtain(Curtain::Opening { .. })
                | Screen::Entering(_)
                | Screen::Play(_)
                | Screen::Leaving { .. }
                | Screen::Inside(..)
        )
    }
}

/// Mode 4's step.
fn entering(ram: &[u8; 0x800], sub: u8, updating: bool) -> Entering {
    match (updating, sub) {
        (false, 0) => Entering::Arriving,
        (false, 1) => Entering::Redraw,
        (false, _) => Entering::FadeIn,
        (true, _)
            if ram[ram::UNDERGROUND_EXIT_TYPE] != 0
                && ram[ram::CUR_LEVEL] == 0
                && ram[ram::UNDERGROUND_ENTRANCE_TILE] == ENTRANCE_TILE =>
        {
            Entering::RisingOut
        }
        (true, _) => Entering::WalkingIn,
    }
}

/// What holds play, in the order asm:Mode5Play_Update tests it.
fn hold(ram: &[u8; 0x800]) -> Option<Hold> {
    Some(if ram[ram::FLUTE_TIMER] != 0 {
        Hold::Flute
    } else if ram[ram::IS_ROOM_BRIGHTENING] != 0 {
        Hold::Brightening
    } else if ram[ram::SUBMENU_STATE] != 0 {
        Hold::Submenu
    } else if ram[ram::PAUSE_STATE] == 1 {
        Hold::Paused
    } else if ram[ram::PAUSE_STATE] == 2 {
        Hold::PotionRefill
    } else if ram[ram::WHIRLWIND_TELEPORTING_STATE] != 0 {
        Hold::Whirlwind { dropping: ram[ram::WHIRLWIND_TELEPORTING_STATE] == 2 }
    } else {
        return None;
    })
}

/// Mode 7's step.
fn scroll(ram: &[u8; 0x800], sub: u8, updating: bool) -> Scroll {
    let dir = Direction::from_value(ram[ram::OBJ_DIR] & 0x0F).unwrap_or(Direction::None);
    let phase = match (updating, sub) {
        (false, 0) => ScrollPhase::Waiting,
        (false, 1..=5) => ScrollPhase::Loading,
        (false, _) => ScrollPhase::FadeToDark,
        (true, 0) => ScrollPhase::Armed,
        (true, 1 | 2) => ScrollPhase::Starting,
        (true, 3) => ScrollPhase::Moving { px: scrolled(ram, dir) },
        (true, _) => ScrollPhase::Settling,
    };
    Scroll { dir, whirlwind: ram[ram::WHIRLWIND_TELEPORTING_STATE] != 0, phase }
}

/// How far a scroll has slid from the room left, in pixels (asm:Mode7Scroll_ScrollWorld). Horizontal: the position
/// over the two name tables side by side (`OddBaseNameTableOverride` * 256 + `CurHScroll`) runs 4 -> 256 going
/// right, 508 -> 256 going left (0 before the first step). Vertical: the play area's top row (`VScrollAddr`) moves
/// a tile row at a time through the name tables stacked (table 0 rows 0-29, table 2 rows 30-59): from row 8 to 30
/// going down, 30 to 8 going up.
fn scrolled(ram: &[u8; 0x800], dir: Direction) -> u16 {
    match dir {
        Direction::E | Direction::W => {
            let at = u16::from(ram[ram::ODD_BASE_NAME_TABLE] & 1) * 256 + u16::from(ram[ram::CUR_H_SCROLL]);
            match (at, dir) {
                (0, _) | (_, Direction::E) => at,
                _ => 512 - at,
            }
        }
        Direction::S | Direction::N => {
            let addr = u16::from(ram[ram::VSCROLL_ADDR_HI]) << 8 | u16::from(ram[ram::VSCROLL_ADDR_LO]);
            if !(0x2000..0x3000).contains(&addr) {
                return 0;
            }
            let row = ((addr >> 11) & 1) * 30 + ((addr & 0x3FF) >> 5);
            let rows = if dir == Direction::S { row.saturating_sub(8) } else { 30u16.saturating_sub(row) };
            rows * 8
        }
        _ => 0,
    }
}

/// Into a cave, the shortcut cave or a cellar: the init's step (the table at [`PassagePhase`]).
fn passage_in(place: Underground, sub: u8) -> Passage {
    let phase = match (place, sub) {
        (_, 0) | (Underground::Cellar, 1) => PassagePhase::Start,
        (Underground::Cellar, 2) => PassagePhase::FadeOut,
        (Underground::Cellar, 3..=6) | (_, 1..=6) => PassagePhase::Blank,
        (Underground::Cellar, 7) => PassagePhase::FadeIn,
        (Underground::Cellar, 8) | (_, 7) => PassagePhase::Arrived,
        _ => PassagePhase::WalkIn,
    };
    Passage { way: Way::Into(place), phase, laid_out: sub > 3 }
}

/// Out of a cave (the overworld) or a cellar (a dungeon): mode `$0A`'s step.
fn passage_out(level: u8, sub: u8) -> Passage {
    let (way, phase) = if level == 0 {
        let phase = match sub {
            0 => PassagePhase::Start,
            1..=7 => PassagePhase::Blank,
            _ => PassagePhase::Arrived,
        };
        (Way::OutOfCave, phase)
    } else {
        let phase = match sub {
            0..=2 => PassagePhase::Start,
            3 => PassagePhase::FadeOut,
            4..=8 => PassagePhase::Blank,
            9 => PassagePhase::FadeIn,
            _ => PassagePhase::Arrived,
        };
        (Way::OutOfCellar, phase)
    };
    Passage { way, phase, laid_out: sub > 4 }
}

/// The play area's pixel columns of tile columns `first..=last` (counted from 1), `(0, 0)` when there are none.
fn columns(first: u8, last: u8) -> (u16, u16) {
    let (x0, x1) = (u16::from(first.max(1) - 1) * 8, (u16::from(last) * 8).min(256));
    if x1 > x0 { (x0, x1) } else { (0, 0) }
}

/// A closing curtain's columns still open: from its right-moving column to its left-moving one (it starts at 1 and
/// `$20`: all open; asm:Mode12EndLevel_Init, asm:Zelda_State1WaitForEnding).
fn closing(ram: &[u8; 0x800]) -> (u16, u16) {
    columns(ram[ram::CURTAIN_RIGHT], ram[ram::CURTAIN_LEFT])
}

/// Whether the frame that left `ram` is menuing: the item submenu open (or opening, closing) or the game paused by
/// Select. Read in any mode (a replay's timeline leaves these frames out).
pub fn menuing(ram: &[u8; 0x800]) -> bool {
    ram[ram::SUBMENU_STATE] != 0 || ram[ram::PAUSE_STATE] == 1
}

/// A place a picture is drawn at: a room of the overworld (level 0) or a dungeon, or under it (`under`: a cave keeps
/// the overworld room it is entered from, a cellar has its own room in the level).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Place {
    pub level: u8,
    pub room: u8,
    pub under: Option<Underground>,
}

/// Whether a picture's play area is blank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Blank {
    /// The game draws a picture there (which may happen to be of one colour, a dark room).
    No,
    /// Off or black: a level loading, its curtain's init and its first frame with no column open, between two places
    /// of a passage.
    Yes,
    /// A palette fade that may be black: a cellar's place fading in from the black of a passage (black while its
    /// darkest step shows), a death's room faded with Link gone (`Death::Gone`). The colours are the level's
    /// (`LevelInfo_PaletteCycles`), not read here.
    Fading,
}

/// What a frame's picture shows, in game terms: the state it is drawn with (what the frame before left) and what
/// that puts on screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Picture {
    /// The state the picture is drawn with.
    pub screen: Screen,
    /// Where the play area is drawn: None when it shows no place (the title, the menus, a level loading, the
    /// curtain's init, the credits).
    pub place: Option<Place>,
    /// Where the play area's top-left is from the place's room top-left, in pixels: a room scroll's slide, from the
    /// room entered (from `-256` or `+256`, `-176` or `+176`, to 0; a vertical scroll's picture is 5 lines lower
    /// while the split writes its address: asm:Scroll_WaitSprite0AndSplit, measured on the golden run); else 0.
    pub offset: (i32, i32),
    /// A curtain's pixel columns `x0..x1` showing the place (black outside them): opening on a level, closing at
    /// its end and on the ending; None without a curtain.
    pub curtain: Option<(u16, u16)>,
    pub blank: Blank,
    /// Link's `ObjX`, `ObjY` as his sprite is drawn.
    pub link: (u8, u8),
}

/// A frame: what it left, what its picture shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Frame {
    pub left: Screen,
    pub drawn: Picture,
}

/// What a frame left that the next frame's picture is drawn with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Left {
    screen: Screen,
    level: u8,
    room: u8,
    link: (u8, u8),
}

impl Left {
    fn of(ram: &[u8; 0x800]) -> Left {
        Left {
            screen: Screen::read(ram),
            level: ram[ram::CUR_LEVEL],
            room: ram[ram::ROOM_ID],
            link: (ram[ram::OBJ_X], ram[ram::OBJ_Y]),
        }
    }
}

/// Frame after frame, what each frame's picture shows ([`Frame`]): carries what the frame before left and the place
/// last shown settled. Start one at power on (or with no frame before: the first picture is the title's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tracker {
    before: Left,
    /// The place last played or walked in, as of `before`.
    settled: Option<Place>,
}

impl Default for Tracker {
    fn default() -> Tracker {
        Tracker { before: Left::of(&[0; 0x800]), settled: None }
    }
}

impl Tracker {
    /// The frame that just ran and left `ram`: what it left and what its picture shows.
    pub fn after(&mut self, ram: &[u8; 0x800]) -> Frame {
        let drawn = self.picture();
        let left = Left::of(ram);
        if left.screen.settled() {
            let under = match left.screen {
                Screen::Inside(u, _) => Some(u),
                _ => None,
            };
            self.settled = Some(Place { level: left.level, room: left.room, under });
        }
        self.before = left;
        Frame { left: left.screen, drawn }
    }

    /// The picture drawn with what the frame before left.
    fn picture(&self) -> Picture {
        let Left { screen, level, room, link } = self.before;
        let here = |under| Some(Place { level, room, under });
        let (mut place, mut offset, mut curtain, mut blank) = (self.settled, (0, 0), None, Blank::No);
        match screen {
            Screen::Title
            | Screen::FileMenu(_)
            | Screen::Continue
            | Screen::Save
            | Screen::Ending(Ending::Credits | Ending::WaitStart)
            | Screen::Unknown { .. } => place = None,
            Screen::LevelLoad | Screen::Curtain(Curtain::Blank) => (place, blank) = (None, Blank::Yes),
            Screen::Curtain(Curtain::Opening { open }) => {
                (place, curtain) = (here(None), Some(open));
                if open == (0, 0) {
                    blank = Blank::Yes;
                }
            }
            Screen::Entering(_) | Screen::Play(_) | Screen::Leaving { .. } => place = here(None),
            Screen::Inside(u, _) => place = here(Some(u)),
            // The init still shows the room left; the update slides from it to the room entered (`RoomId`).
            Screen::Scroll(Scroll { dir, phase, .. }) => {
                if !matches!(phase, ScrollPhase::Waiting | ScrollPhase::Loading | ScrollPhase::FadeToDark) {
                    (place, offset) = (here(None), slide(dir, phase));
                }
            }
            Screen::Death(Death::Gone) => blank = Blank::Fading,
            Screen::Stairs { .. } | Screen::Death(_) => {}
            Screen::EndLevel(EndLevel::Lift | EndLevel::Flash | EndLevel::FillHearts) => {}
            Screen::Ending(Ending::Thanks | Ending::Flash | Ending::Peace) => {}
            Screen::EndLevel(EndLevel::Closing { open }) | Screen::Ending(Ending::Closing { open }) => {
                curtain = Some(open);
            }
            Screen::EndLevel(EndLevel::Closed) => curtain = Some((0, 0)),
            Screen::Passage(Passage { way, phase, laid_out }) => {
                let entered = match way {
                    Way::Into(u) => here(Some(u)),
                    Way::OutOfCave | Way::OutOfCellar => here(None),
                };
                match phase {
                    PassagePhase::Start | PassagePhase::FadeOut => {}
                    PassagePhase::Blank => (place, blank) = (if laid_out { entered } else { place }, Blank::Yes),
                    PassagePhase::FadeIn => (place, blank) = (entered, Blank::Fading),
                    PassagePhase::Arrived | PassagePhase::WalkIn => place = entered,
                }
            }
        }
        Picture { screen, place, offset, curtain, blank, link }
    }
}

/// Where a scroll's update puts the play area from the room entered, its picture drawn with `phase` (see
/// [`Picture::offset`]): the room left until it moves, then the slide, the room entered once it is whole.
fn slide(dir: Direction, phase: ScrollPhase) -> (i32, i32) {
    let (w, h) = (ROOM_WIDTH as i32, ROOM_HEIGHT as i32);
    let (dx, dy) = match dir {
        Direction::E => (1, 0),
        Direction::W => (-1, 0),
        Direction::S => (0, 1),
        Direction::N => (0, -1),
        _ => (0, 0),
    };
    let back = (-dx * w, -dy * h);
    // The split writes a vertical scroll's address once the update has set it (asm:Mode7Scroll_Update_Sub0).
    let split = if dy != 0 { 5 } else { 0 };
    match phase {
        ScrollPhase::Moving { px } if px > 0 => (back.0 + dx * i32::from(px), back.1 + dy * i32::from(px) + split),
        ScrollPhase::Moving { .. } | ScrollPhase::Starting => (back.0, back.1 + split),
        ScrollPhase::Settling => (0, split),
        _ => back,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ram(level: u8, mode: u8, sub: u8, updating: bool) -> [u8; 0x800] {
        let mut ram = [0u8; 0x800];
        (ram[ram::CUR_LEVEL], ram[ram::GAME_MODE], ram[ram::GAME_SUBMODE], ram[ram::IS_UPDATING_MODE]) =
            (level, mode, sub, u8::from(updating));
        ram
    }

    fn read(level: u8, mode: u8, sub: u8, updating: bool) -> Screen {
        Screen::read(&ram(level, mode, sub, updating))
    }

    /// (level, mode, submode, updating) and the state it reads as.
    type Row = ((u8, u8, u8, bool), Screen);

    /// Every mode, its init and update, by the jump tables.
    #[test]
    fn every_mode_reads_as_its_state() {
        use Screen as S;
        let passage = |way, phase, laid_out| S::Passage(Passage { way, phase, laid_out });
        let table: &[Row] = &[
            ((0, 0x00, 0, false), S::Title),
            ((0, 0x00, 2, true), S::Title),
            ((0, 0x01, 0, true), S::FileMenu(FileMenu::Select)),
            ((0, 0x0E, 4, true), S::FileMenu(FileMenu::Register)),
            ((0, 0x0F, 0, false), S::FileMenu(FileMenu::Eliminate)),
            ((3, 0x02, 0, false), S::LevelLoad),
            ((3, 0x02, 0, true), S::LevelLoad),
            ((3, 0x03, 8, false), S::Curtain(Curtain::Blank)),
            ((0, 0x04, 0, false), S::Entering(Entering::Arriving)),
            ((2, 0x04, 1, false), S::Entering(Entering::Redraw)),
            ((2, 0x04, 2, false), S::Entering(Entering::FadeIn)),
            ((2, 0x04, 3, false), S::Entering(Entering::FadeIn)),
            ((2, 0x04, 0, true), S::Entering(Entering::WalkingIn)),
            ((0, 0x05, 0, true), S::Play(None)),
            ((1, 0x06, 0, true), S::Leaving { through_wall: false }),
            ((0, 0x08, 0, true), S::Continue),
            ((1, 0x09, 9, true), S::Inside(Underground::Cellar, None)),
            ((0, 0x0B, 0, true), S::Inside(Underground::Cave, None)),
            ((0, 0x0C, 0, true), S::Inside(Underground::ShortcutCave, None)),
            ((0, 0x0D, 1, true), S::Save),
            ((1, 0x10, 0, true), S::Stairs { sinking: false, then: AfterStairs::Level }),
            ((1, 0x11, 1, false), S::Death(Death::Flash)),
            ((1, 0x11, 0, true), S::Death(Death::Redraw)),
            ((1, 0x11, 6, true), S::Death(Death::Redraw)),
            ((1, 0x11, 7, true), S::Death(Death::Spin)),
            ((1, 0x11, 8, true), S::Death(Death::Fade)),
            ((1, 0x11, 9, true), S::Death(Death::Grey)),
            ((1, 0x11, 0x0A, true), S::Death(Death::Spark)),
            ((1, 0x11, 0x0B, true), S::Death(Death::Gone)),
            ((1, 0x11, 0x0C, true), S::Death(Death::GameOver)),
            ((1, 0x12, 0, false), S::EndLevel(EndLevel::Lift)),
            ((1, 0x12, 0, true), S::EndLevel(EndLevel::Lift)),
            ((1, 0x12, 1, true), S::EndLevel(EndLevel::Flash)),
            ((1, 0x12, 2, true), S::EndLevel(EndLevel::FillHearts)),
            ((1, 0x12, 4, true), S::EndLevel(EndLevel::Closed)),
            ((9, 0x13, 1, false), S::Ending(Ending::Thanks)),
            ((9, 0x13, 4, false), S::Ending(Ending::Thanks)),
            ((9, 0x13, 0, true), S::Ending(Ending::Flash)),
            ((9, 0x13, 2, true), S::Ending(Ending::Peace)),
            ((9, 0x13, 3, true), S::Ending(Ending::Credits)),
            ((9, 0x13, 4, true), S::Ending(Ending::WaitStart)),
            ((0, 0x14, 0, true), S::Unknown { mode: 0x14 }),
            // Into and out of caves and cellars, step by step (the table at `PassagePhase`).
            ((0, 0x0B, 0, false), passage(Way::Into(Underground::Cave), PassagePhase::Start, false)),
            ((0, 0x0B, 1, false), passage(Way::Into(Underground::Cave), PassagePhase::Blank, false)),
            ((0, 0x0C, 6, false), passage(Way::Into(Underground::ShortcutCave), PassagePhase::Blank, true)),
            ((0, 0x0B, 7, false), passage(Way::Into(Underground::Cave), PassagePhase::Arrived, true)),
            ((0, 0x0B, 8, false), passage(Way::Into(Underground::Cave), PassagePhase::WalkIn, true)),
            ((4, 0x09, 1, false), passage(Way::Into(Underground::Cellar), PassagePhase::Start, false)),
            ((4, 0x09, 2, false), passage(Way::Into(Underground::Cellar), PassagePhase::FadeOut, false)),
            ((4, 0x09, 3, false), passage(Way::Into(Underground::Cellar), PassagePhase::Blank, false)),
            ((4, 0x09, 6, false), passage(Way::Into(Underground::Cellar), PassagePhase::Blank, true)),
            ((4, 0x09, 7, false), passage(Way::Into(Underground::Cellar), PassagePhase::FadeIn, true)),
            ((4, 0x09, 8, false), passage(Way::Into(Underground::Cellar), PassagePhase::Arrived, true)),
            ((4, 0x09, 9, false), passage(Way::Into(Underground::Cellar), PassagePhase::WalkIn, true)),
            ((0, 0x0A, 0, false), passage(Way::OutOfCave, PassagePhase::Start, false)),
            ((0, 0x0A, 1, false), passage(Way::OutOfCave, PassagePhase::Blank, false)),
            ((0, 0x0A, 7, false), passage(Way::OutOfCave, PassagePhase::Blank, true)),
            ((0, 0x0A, 8, false), passage(Way::OutOfCave, PassagePhase::Arrived, true)),
            ((0, 0x0A, 0x0A, false), passage(Way::OutOfCave, PassagePhase::Arrived, true)),
            ((4, 0x0A, 2, false), passage(Way::OutOfCellar, PassagePhase::Start, false)),
            ((4, 0x0A, 3, false), passage(Way::OutOfCellar, PassagePhase::FadeOut, false)),
            ((4, 0x0A, 4, false), passage(Way::OutOfCellar, PassagePhase::Blank, false)),
            ((4, 0x0A, 8, false), passage(Way::OutOfCellar, PassagePhase::Blank, true)),
            ((4, 0x0A, 9, false), passage(Way::OutOfCellar, PassagePhase::FadeIn, true)),
            ((4, 0x0A, 0x0A, false), passage(Way::OutOfCellar, PassagePhase::Arrived, true)),
        ];
        for &((level, mode, sub, updating), want) in table {
            assert_eq!(read(level, mode, sub, updating), want, "level {level} mode {mode:#04x} sub {sub} {updating}");
        }
    }

    #[test]
    fn the_bytes_each_step_keeps() {
        let with = |level, mode, sub, updating, bytes: &[(usize, u8)]| {
            let mut r = ram(level, mode, sub, updating);
            for &(at, v) in bytes {
                r[at] = v;
            }
            Screen::read(&r)
        };
        // Holds, in the order the play update tests them.
        let play = |bytes: &[(usize, u8)]| with(0, 0x05, 0, true, bytes);
        assert_eq!(play(&[(ram::FLUTE_TIMER, 9), (ram::SUBMENU_STATE, 1)]), Screen::Play(Some(Hold::Flute)));
        assert_eq!(play(&[(ram::IS_ROOM_BRIGHTENING, 1)]), Screen::Play(Some(Hold::Brightening)));
        assert_eq!(play(&[(ram::SUBMENU_STATE, 3)]), Screen::Play(Some(Hold::Submenu)));
        assert_eq!(play(&[(ram::PAUSE_STATE, 1)]), Screen::Play(Some(Hold::Paused)));
        assert_eq!(play(&[(ram::PAUSE_STATE, 2)]), Screen::Play(Some(Hold::PotionRefill)));
        let whirlwind = play(&[(ram::WHIRLWIND_TELEPORTING_STATE, 2)]);
        assert_eq!(whirlwind, Screen::Play(Some(Hold::Whirlwind { dropping: true })));
        assert!(play(&[(ram::PAUSE_STATE, 1)]).menuing() && !play(&[(ram::PAUSE_STATE, 2)]).menuing());
        let r = ram(0, 0x05, 0, true);
        assert!(!menuing(&r));
        // Rising out of an overworld opening, and not out of stairs.
        let rising = [(ram::UNDERGROUND_EXIT_TYPE, 1), (ram::UNDERGROUND_ENTRANCE_TILE, 0x24)];
        assert_eq!(with(0, 0x04, 0, true, &rising), Screen::Entering(Entering::RisingOut));
        assert_eq!(with(0, 0x04, 0, true, &rising[..1]), Screen::Entering(Entering::WalkingIn));
        assert_eq!(with(2, 0x04, 0, true, &rising), Screen::Entering(Entering::WalkingIn), "out of a cellar");
        assert_eq!(with(1, 0x06, 0, true, &[(ram::OBJ_GRID_OFFSET, 0x28)]), Screen::Leaving { through_wall: true });
        let stairs = with(0, 0x10, 0, true, &[(ram::OBJ_COLLIDED_TILE, 0x24), (ram::MODE_AFTER_STAIRS, 0x0C)]);
        assert_eq!(stairs, Screen::Stairs { sinking: true, then: AfterStairs::ShortcutCave });
        // A scroll: its direction, the whirlwind, how far it has slid.
        let scroll = |sub, updating, bytes: &[(usize, u8)]| match with(0, 0x07, sub, updating, bytes) {
            Screen::Scroll(s) => s,
            other => panic!("{other:?}"),
        };
        let right = [(ram::OBJ_DIR, 1), (ram::CUR_H_SCROLL, 0x40)];
        assert_eq!(scroll(3, true, &right).phase, ScrollPhase::Moving { px: 0x40 });
        let left = [(ram::OBJ_DIR, 2), (ram::ODD_BASE_NAME_TABLE, 1), (ram::CUR_H_SCROLL, 0xFC)];
        assert_eq!(scroll(3, true, &left).phase, ScrollPhase::Moving { px: 4 });
        let down = [(ram::OBJ_DIR, 4), (ram::VSCROLL_ADDR_HI, 0x21), (ram::VSCROLL_ADDR_LO, 0x40)];
        assert_eq!(scroll(3, true, &down).phase, ScrollPhase::Moving { px: 16 });
        let up = [(ram::OBJ_DIR, 8), (ram::VSCROLL_ADDR_HI, 0x23), (ram::VSCROLL_ADDR_LO, 0xA0)];
        assert_eq!(scroll(3, true, &up).phase, ScrollPhase::Moving { px: 8 });
        let whirl = scroll(2, false, &[(ram::OBJ_DIR, 1), (ram::WHIRLWIND_TELEPORTING_STATE, 1)]);
        assert_eq!(whirl, Scroll { dir: Direction::E, whirlwind: true, phase: ScrollPhase::Loading });
        assert_eq!(scroll(0, false, &[]).phase, ScrollPhase::Waiting);
        assert_eq!(scroll(6, false, &[]).phase, ScrollPhase::FadeToDark);
        assert_eq!(scroll(0, true, &[]).phase, ScrollPhase::Armed);
        assert_eq!(scroll(1, true, &[]).phase, ScrollPhase::Starting);
        assert_eq!(scroll(7, true, &[]).phase, ScrollPhase::Settling);
    }

    /// The curtains' columns: opening from the middle (mode 3: its init sets `$10`, `$11` and each step queues the
    /// pair, then moves them out; the step that queues 1 and `$20` leaves mode 4), closing from the edges (from 1
    /// and `$20` in).
    #[test]
    fn the_curtains_columns() {
        let at = |level, mode, sub, left: u8, right: u8| {
            let mut r = ram(level, mode, sub, true);
            (r[ram::CURTAIN_LEFT], r[ram::CURTAIN_RIGHT]) = (left, right);
            if mode == 0x13 {
                r[ram::IS_UPDATING_MODE] = 0;
            }
            Screen::read(&r)
        };
        let opening = |open| Screen::Curtain(Curtain::Opening { open });
        assert_eq!(at(1, 0x03, 0, 0x10, 0x11), opening((0, 0)), "laid out, no pair yet");
        assert_eq!(at(1, 0x03, 0, 0x0F, 0x12), opening((120, 136)));
        assert_eq!(at(1, 0x03, 0, 0x01, 0x20), opening((8, 248)), "the last mode-3 frame: the edges still black");
        let closing = |open| Screen::EndLevel(EndLevel::Closing { open });
        assert_eq!(at(1, 0x12, 3, 0x20, 0x01), closing((0, 256)), "the wait before it closes");
        assert_eq!(at(1, 0x12, 3, 0x1F, 0x02), closing((8, 248)));
        assert_eq!(at(1, 0x12, 3, 0x11, 0x10), closing((120, 136)));
        assert_eq!(at(9, 0x13, 0, 0x18, 0x09), Screen::Ending(Ending::Closing { open: (64, 192) }));
    }

    /// A tracker fed the frames of a sequence: each frame's picture.
    fn pictures(frames: &[[u8; 0x800]]) -> Vec<Picture> {
        let mut t = Tracker::default();
        frames.iter().map(|r| t.after(r).drawn).collect()
    }

    fn at(level: u8, room: u8, mode: u8, sub: u8, updating: bool) -> [u8; 0x800] {
        let mut r = ram(level, mode, sub, updating);
        r[ram::ROOM_ID] = room;
        r
    }

    /// A frame's picture is what the frame before left: the curtain's columns one frame late, the stairs at the room
    /// left, a cellar from its blank screens on once it is laid out.
    #[test]
    fn a_picture_is_what_the_frame_before_left() {
        let mut opening = at(3, 0x45, 0x03, 0, true);
        (opening[ram::CURTAIN_LEFT], opening[ram::CURTAIN_RIGHT]) = (0x0F, 0x12);
        let p = pictures(&[at(3, 0x45, 0x03, 8, false), opening, at(3, 0x45, 0x04, 0, false)]);
        assert_eq!((p[1].place, p[1].blank), (None, Blank::Yes), "the curtain's init");
        assert_eq!(p[2].curtain, Some((120, 136)));
        assert_eq!(p[2].place, Some(Place { level: 3, room: 0x45, under: None }));
        // Down a dungeon's stairs into a cellar (RoomId is the cellar's from the stairs on) and up again.
        let room = Some(Place { level: 3, room: 0x45, under: None });
        let cellar = Some(Place { level: 3, room: 0x7E, under: Some(Underground::Cellar) });
        let frames = [
            at(3, 0x45, 0x05, 0, true),
            at(3, 0x7E, 0x10, 0, true),
            at(3, 0x7E, 0x09, 2, false),
            at(3, 0x7E, 0x09, 3, false),
            at(3, 0x7E, 0x09, 4, false),
            at(3, 0x7E, 0x09, 7, false),
            at(3, 0x7E, 0x09, 9, true),
            at(3, 0x45, 0x0A, 3, false),
            at(3, 0x45, 0x0A, 4, false),
            at(3, 0x45, 0x0A, 5, false),
            at(3, 0x45, 0x0A, 9, false),
        ];
        let p = pictures(&frames);
        let shown: Vec<(Option<Place>, Blank)> = p[2..].iter().map(|p| (p.place, p.blank)).collect();
        assert_eq!(
            shown,
            [
                (room, Blank::No),        // drawn with the stairs
                (room, Blank::No),        // the room fading, Link still drawn
                (room, Blank::Yes),       // black, the cellar not laid out
                (cellar, Blank::Yes),     // laid out
                (cellar, Blank::Fading),  // fading in
                (cellar, Blank::No),      // played in
                (cellar, Blank::No),      // fading out
                (cellar, Blank::Yes),     // black
                (room, Blank::Yes),       // the room laid out
            ]
        );
    }

    /// Mode `$0A` out of the shortcut cave is told from the cave by the place last played in; a death is where Link
    /// died (a cellar keeps its own room; a cave would keep the overworld room's `RoomId`).
    #[test]
    fn the_place_settled_last_answers_what_ram_cannot() {
        let frames = [
            at(0, 0x22, 0x0C, 0, true),
            at(0, 0x33, 0x0A, 0, false),
            at(0, 0x33, 0x0A, 1, false),
            at(0, 0x33, 0x05, 0, true),
        ];
        let p = pictures(&frames);
        let shortcut = Some(Place { level: 0, room: 0x22, under: Some(Underground::ShortcutCave) });
        assert_eq!([p[1].place, p[2].place], [shortcut, shortcut]);
        let frames = [at(5, 0x7F, 0x09, 9, true), at(5, 0x7F, 0x11, 0, false), at(5, 0x7F, 0x11, 7, true)];
        let p = pictures(&frames);
        let cellar = Some(Place { level: 5, room: 0x7F, under: Some(Underground::Cellar) });
        assert_eq!([p[1].place, p[2].place], [cellar, cellar]);
        // The ending: Zelda's room until the credits.
        let frames = [
            at(9, 0x0E, 0x05, 0, true),
            at(9, 0x0E, 0x13, 0, false),
            at(9, 0x0E, 0x13, 3, true),
            at(9, 0x0E, 0x13, 3, true),
        ];
        let p = pictures(&frames);
        assert_eq!(p[2].place, Some(Place { level: 9, room: 0x0E, under: None }));
        assert_eq!(p[2].curtain, Some((0, 0)), "the ending's curtain (both columns 0 here)");
        assert_eq!(p[3].place, None, "the credits");
    }

    /// A scroll's init shows the room left; its update slides from it to the room entered (`RoomId`), placed from
    /// the room entered: right, then down (the split's 5 lines), the room entered whole at the end.
    #[test]
    fn a_scroll_slides_from_the_room_left_into_the_room_entered() {
        let scroll = |room, sub, updating, h: u8, odd: u8| {
            let mut r = at(0, room, 0x07, sub, updating);
            (r[ram::OBJ_DIR], r[ram::CUR_H_SCROLL], r[ram::ODD_BASE_NAME_TABLE]) = (1, h, odd);
            r
        };
        let frames = [
            at(0, 0x10, 0x05, 0, true),
            scroll(0x10, 2, false, 0, 0),
            scroll(0x11, 0, true, 0, 0),
            scroll(0x11, 3, true, 0, 0),
            scroll(0x11, 3, true, 4, 0),
            scroll(0x11, 4, true, 0, 1),
            scroll(0x11, 6, true, 0, 0),
            at(0, 0x11, 0x04, 1, false),
        ];
        let p = pictures(&frames);
        let place = |room| Some(Place { level: 0, room, under: None });
        let shown: Vec<_> = p[2..].iter().map(|p| (p.place, p.offset)).collect();
        assert_eq!(
            shown,
            [
                (place(0x10), (0, 0)),     // the init: the room left
                (place(0x11), (-256, 0)),  // armed: still the room left, from the room entered
                (place(0x11), (-256, 0)),  // started, not moved
                (place(0x11), (-252, 0)),
                (place(0x11), (0, 0)),     // whole
                (place(0x11), (0, 0)),     // the name table switched back: the room entered at 0
            ]
        );
        let down = |sub, hi, lo| {
            let mut r = at(2, 0x23, 0x07, sub, true);
            (r[ram::OBJ_DIR], r[ram::VSCROLL_ADDR_HI], r[ram::VSCROLL_ADDR_LO]) = (4, hi, lo);
            r
        };
        let frames = [down(0, 0, 0), down(2, 0x21, 0), down(3, 0x21, 0x20), down(4, 0x28, 0), at(2, 0x23, 4, 1, false)];
        let p = pictures(&frames);
        let offsets: Vec<_> = p[1..].iter().map(|p| p.offset).collect();
        assert_eq!(offsets, [(0, -176), (0, -171), (0, -163), (0, 5)]);
    }
}
