//! Timed options frame by frame with interrupts, and uncontrollable-frame skipping.

use crate::actions::{Action, Form};
use crate::attack;
use crate::blocks::{ProjectileBlock, ShieldWatch};
use crate::clips::{
    ClipAbort, ClipOutcome, Controller, Decision, Input, MAX_SKIP_FRAMES, MAX_STILL_FRAMES, Phase, SkipKind, SkipTarget,
    skip_target,
};
use crate::enums::{ActionKind, Direction, ObjectClass, Tile};
use crate::game::GameView;
use crate::nes::Nes;
use crate::room_entry::is_pre_entry;
use crate::tables::{RAM_SIZE, SRAM_OFFSET, TILE_LAYOUT};
use crate::split::SplitPlay;
use crate::submenu;
use crate::vars::Var;
use crate::watch::Watch;
use crate::wand::WandSwing;
use crate::whirlwind::Warp;
use std::fmt;

pub const MODE_DUNGEON_TRANSITION: u8 = 2;
pub const MODE_REVEAL: u8 = 3;
pub const MODE_SCROLL_COMPLETE: u8 = 4;
pub const MODE_GAMEPLAY: u8 = 5;
pub const MODE_SCROLL_START: u8 = 6;
pub const MODE_SCROLL: u8 = 7;
pub const MODE_GAME_OVER: u8 = 8;
pub const MODE_UNDERGROUND: u8 = 9;
pub const MODE_UNDERGROUND_TRANSITION: u8 = 10;
pub const MODE_CAVE: u8 = 11;
pub const MODE_CAVE_TRANSITION: u8 = 16;
pub const MODE_DYING: u8 = 17;
pub const MODE_HOLDING_TRIFORCE: u8 = 18;

pub const SCROLLING_MODES: [u8; 8] = [
    MODE_SCROLL_COMPLETE,
    MODE_SCROLL,
    MODE_SCROLL_START,
    MODE_UNDERGROUND_TRANSITION,
    MODE_CAVE_TRANSITION,
    MODE_REVEAL,
    MODE_DUNGEON_TRANSITION,
    MODE_HOLDING_TRIFORCE,
];

pub fn is_game_over_mode(mode: u8) -> bool {
    matches!(mode, MODE_DYING | MODE_GAME_OVER)
}

pub const STUN_FLAG: u8 = 0x40;
/// Link's state in the boomerang's catch pose (`$20` one frame, `$21` six; the high nibble): his move is zeroed and A
/// and B are refused (asm:Walker_Move@SetMovingDir, asm:Link_HandleInput).
pub(crate) const CATCH_POSE: u8 = 0x20;
/// The frames a cave entry waits after the cave's init (mode `$B` with `IsUpdatingMode` 0: the layout, then Link's
/// 8-pixel walk-in to Y `$D5`, asm:ModeBCave_Init_Sub8_WalkIn) before Link's first decision. asm:Room_RunEntryTasks,
/// run on the frame after the walk ends, starts the update (`IsUpdatingMode` 1); this counts from that frame. The
/// init is 37 frames from the mode's first: its submodes' 35 (asm:ModeBCave_Init_JumpTable; submode 4 lays out one
/// of 22 tile rows a frame) and two frames whose NMI is lost in submode 4 (the frame counter `$15` holds), measured
/// alike at all 74 cave entries (8 caves) of 8 of 2.0.4.0's games. So this is the 60 frames the executor always
/// waited from the mode's first frame, and a load inside the init (its last frame is the last pre-entry frame
/// `room_entry::is_pre_entry` holds, what `visit_index` and `_native.replay_arrivals` save) decides on the chain's
/// frame and machine, as a load before the cave mode does (CaveEntry, Dec 17: counted from the load, such a start
/// decided 37 frames after the chain had).
pub const CAVE_COOLDOWN: u32 = 23;
pub const MAX_ANIMATION_WAIT: u32 = 60;
pub const MAX_UNCONTROLLABLE_FRAMES: u32 = 2000;
pub const INTERRUPT_RADIUS: i32 = 24;

const ADDR_LEVEL: usize = 0x10;
pub(crate) const ADDR_MODE: usize = 0x12;
const ADDR_LOCATION: usize = 0xEB;
pub(crate) const ADDR_IS_UPDATING_MODE: usize = 0x11;
const ADDR_LINK_X: usize = 0x70;
const ADDR_LINK_Y: usize = 0x84;
const ADDR_GRID_OFFSET: usize = 0x394;
pub(crate) const ADDR_LINK_STATUS: usize = 0xAC;
/// Link's knockback direction (ObjShoveDir slot 0); the game takes no direction input while it is set.
pub(crate) const ADDR_LINK_SHOVE_DIR: usize = 0xC0;
/// The type of the room's tile object (`ObjType` of slot `$0B`; the power bracelet's rock, `crate::rocks`).
const ROCK_SLOT_TYPE: usize = 0x34F + crate::rocks::TILE_OBJECT_SLOT;
pub(crate) const ADDR_SWORD_ANIMATION: usize = 0xB9;
const ADDR_TREASURE_FLAG: usize = 0xBF;
const ADDR_TRIGGERED_DOOR_CMD: usize = 0x54;
const ADDR_OPENED_DOORS: usize = 0xEE;
const ADDR_HEARTS: usize = 0x66F;
const ADDR_PARTIAL_HEARTS: usize = 0x670;
/// Turn frames an attack may take beyond its plan (lag frames repeat a decision) before it gives up.
const TURN_SLACK_FRAMES: u32 = 4;
/// Frames an attack waits for Link's item-use pose (a boomerang caught during the turn) to end before its press.
pub(crate) const MAX_POSE_FRAMES: u32 = 32;
/// Frames of Link's shove a MOVE waits out beyond its duration (his is $20 pixels at up to 4 a frame,
/// asm:Shove_Update; a cap with slack).
pub(crate) const MAX_SHOVE_FRAMES: u32 = 16;
/// asm:FluteTimer: frames left of the recorder's freeze ($98 when played; the NMI counts it down).
const ADDR_FLUTE_TIMER: usize = 0x3C;
/// The freeze's length plus slack (a cap, never reached in play).
const MAX_FREEZE_FRAMES: u32 = 0x98 + 8;
/// asm:ObjDir of Link (`$98`).
pub(crate) const ADDR_LINK_DIRECTION: usize = 0x98;
/// asm:InvTriforce.
const ADDR_TRIFORCE: usize = 0x671;
/// Plays the dock warp may make in all (a sequence needs two: r36's search, docs/routes/d3first.md).
const MAX_DOCK_PLAYS: u32 = 3;
/// Frames the dock warp waits after its last play for the whirlwind to pick Link up (it reaches X `$7E` about 70
/// frames after the freeze with its spawn cloud; a cap, never reached in play).
const MAX_DOCK_WAIT_FRAMES: u32 = 200;
/// Frames in a row the opening walk-stab's walk may leave Link where he was before it gives up on that leg
/// ([`Executor::walk_ganon_opening`]; Link's walk moves him on every frame or two).
const MAX_OPENING_STILL_FRAMES: u32 = 8;
/// Frames [`Executor::ganon_opening_stab_spot`] plays a stab ahead for its hit (it lands 5 frames after the press).
const OPENING_STAB_LOOKAHEAD: u32 = 16;
/// Frames the opening's stab may wait for the hit's parity ([`Executor::walk_ganon_opening`]): one where the press
/// sets the hit's frame, more where his own step does.
const OPENING_WAIT_TRIES: u32 = 4;
/// asm:FrameCounter, asm:ObjTimer and asm:ObjHP (+ slot).
const ADDR_FRAME_COUNTER: usize = 0x15;
const OBJ_TIMER: usize = 0x28;
const OBJ_HP: usize = 0x485;
const ADDR_LADDER_SLOT: usize = 0x64;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_ID: usize = 0x34F;
const OBJ_SPAWN_STATE: usize = 0x405;
/// The inventory bytes (asm:InvItems up to asm:InvRupeesToAdd) an item taken changes.
const INVENTORY: (usize, usize) = (0x657, 0x67E);
/// asm:InvRupees and asm:InvRupeesToAdd: a rupee taken goes to the second, which asm:Inv_ChangeRupees counts into the
/// first one at a time on even frames (30 a second: 0x0f's 100 rupees take 200 frames).
const ADDR_RUPEES: usize = 0x66D;
const ADDR_RUPEES_TO_ADD: usize = 0x67D;

/// NES controller bits.
pub mod buttons {
    pub const A: u8 = 0x01;
    pub const B: u8 = 0x02;
    pub const SELECT: u8 = 0x04;
    pub const START: u8 = 0x08;
    pub const UP: u8 = 0x10;
    pub const DOWN: u8 = 0x20;
    pub const LEFT: u8 = 0x40;
    pub const RIGHT: u8 = 0x80;
}

/// The controller byte for a direction (diagonals press both).
pub fn direction_buttons(direction: Direction) -> u8 {
    use buttons::*;
    match direction {
        Direction::N => UP,
        Direction::S => DOWN,
        Direction::W => LEFT,
        Direction::E => RIGHT,
        Direction::NW => UP | LEFT,
        Direction::NE => UP | RIGHT,
        Direction::SW => DOWN | LEFT,
        Direction::SE => DOWN | RIGHT,
        Direction::None => 0,
    }
}

/// Reasons a MOVE or WAIT ended early.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Interrupt {
    Damage,
    Spawn,
    EnemyNear,
    Transition,
    Item,
    Door,
    Wall,
    GameOver,
}

impl Interrupt {
    pub const ALL: [Interrupt; 8] = [
        Interrupt::Damage,
        Interrupt::Spawn,
        Interrupt::EnemyNear,
        Interrupt::Transition,
        Interrupt::Item,
        Interrupt::Door,
        Interrupt::Wall,
        Interrupt::GameOver,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Interrupt::Damage => "damage",
            Interrupt::Spawn => "spawn",
            Interrupt::EnemyNear => "enemy-near",
            Interrupt::Transition => "transition",
            Interrupt::Item => "item",
            Interrupt::Door => "door",
            Interrupt::Wall => "wall",
            Interrupt::GameOver => "game-over",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Errors of the session/executor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZeldaError {
    /// Link stayed uncontrollable for 2000 frames.
    LinkNeverControllable { mode: u8 },
    /// `act` before `load`.
    NotLoaded,
    /// The power-on sequence (`power_on`) can't run or left the screens it expects.
    Boot(String),
}

impl fmt::Display for ZeldaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ZeldaError::LinkNeverControllable { mode } => {
                write!(f, "Link never became controllable (mode={mode})")
            }
            ZeldaError::NotLoaded => f.write_str("call load() first"),
            ZeldaError::Boot(reason) => write!(f, "power on: {reason}"),
        }
    }
}

impl std::error::Error for ZeldaError {}

/// What happened while executing one option.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptionResult {
    /// Every frame the option played (the item sub-screen's included).
    pub frames: u32,
    pub interrupt: Option<Interrupt>,
    /// Frames of the option itself, before uncontrollable skipping.
    pub control_frames: u32,
    pub projectile_blocks: Vec<ProjectileBlock>,
    /// The skip a CLIP performed (`crate::clips`).
    pub clip: Option<ClipOutcome>,
    /// Frames the game was paused or frozen (`crate::submenu`, the recorder), included in `frames`: the item
    /// sub-screen choosing the B item, and the recorder's tune, during which nothing is updated (no input, no
    /// movement, no hit: asm:Mode5Play_Update; only the NMI's frame timers run). They don't count against the
    /// action (discounting, frame penalties and the observation's history use `frames - menu_frames`).
    pub menu_frames: u32,
    /// A split swing's play (`crate::split`): when its press was read and when its turn landed.
    pub split: Option<crate::split::SplitPlay>,
    /// A swing with the wand in it ([`Executor::execute_wand`]).
    pub wand: Option<WandSwing>,
}

impl OptionResult {
    pub fn blocks(&self) -> usize {
        self.projectile_blocks.len()
    }
}

/// What an option's own frames did ([`Executor::run_option`]'s `play`).
struct Played {
    interrupt: Option<Interrupt>,
    clip: Option<ClipOutcome>,
    menu_frames: u32,
    /// A MOVE or WAIT played out Link's shove: no closing frame.
    in_shove: bool,
    /// A split swing's play (`crate::split`).
    split: Option<SplitPlay>,
    wand: Option<WandSwing>,
}

/// A per-frame callback (watching).
pub type FrameSink<N> = Box<dyn FnMut(&N) + Send>;

/// The emulator plus the session's frame counter, render flag, frame sink, watch and per-frame hit log.
pub struct Machine<N: Nes> {
    pub nes: N,
    /// Real frames emulated since the session was created (look-ahead frames excluded).
    pub frame: u64,
    pub render: bool,
    pub sink: Option<FrameSink<N>>,
    /// What a player watching the room remembers ([`crate::watch`]), after every real frame.
    pub watch: Watch,
    /// Every real frame's monster drops and the weapons that made them ([`crate::ledger::HitFrame`]), since the
    /// option began ([`Executor::execute`] empties it): the look-ahead's settlement reads it (`Change::new`).
    pub hits: crate::ledger::FrameLog,
    /// Every real frame's controller bytes (controller 1, controller 2) while on ([`crate::Session::set_input_log`]):
    /// what a recording of the episode presses (2.0.5.1's demonstration rewrite writes its visits as replays).
    pub inputs: Option<Vec<[u8; 2]>>,
}

impl<N: Nes> Machine<N> {
    pub fn new(nes: N) -> Machine<N> {
        Machine {
            nes,
            frame: 0,
            render: false,
            sink: None,
            watch: Watch::default(),
            hits: crate::ledger::FrameLog::default(),
            inputs: None,
        }
    }

    /// Holds `buttons` for `frames` real frames.
    pub fn step(&mut self, buttons: u8, frames: u32) {
        self.step_pads(buttons, 0, frames);
    }

    /// Holds `buttons` on controller 1 and `buttons2` on controller 2 for `frames` real frames.
    pub fn step_pads(&mut self, buttons: u8, buttons2: u8, frames: u32) {
        let mut before = crate::ledger::HitFrame::read(self.nes.ram());
        for _ in 0..frames {
            self.nes.run_frame_pads(buttons, buttons2, self.render);
            self.frame += 1;
            let after = crate::ledger::HitFrame::read(self.nes.ram());
            before.log(&after, self.frame, &mut self.hits);
            before = after;
            self.watch.frame_with_tiles(self.nes.ram(), Some(self.nes.prg_ram()));
            if let Some(inputs) = self.inputs.as_mut() {
                inputs.push([buttons, buttons2]);
            }
            if let Some(sink) = self.sink.as_mut() {
                sink(&self.nes);
            }
        }
    }

    pub fn read(&self, addr: usize) -> u8 {
        self.nes.ram()[addr]
    }

    pub fn ram(&self) -> &[u8; 0x800] {
        self.nes.ram()
    }

    /// RAM followed by PRG-RAM.
    pub fn ram_image(&self) -> Box<[u8; RAM_SIZE]> {
        let mut out = Box::new([0u8; RAM_SIZE]);
        out[..0x800].copy_from_slice(self.nes.ram());
        out[0x800..].copy_from_slice(self.nes.prg_ram());
        out
    }

    /// Writes `ram_image` index `index` (CPU RAM below 0x800, PRG-RAM above).
    pub fn write_image(&mut self, index: usize, value: u8) {
        let addr = if index < 0x800 {
            index
        } else {
            index + SRAM_OFFSET
        };
        self.nes.poke(addr as u16, value);
    }

    pub fn set_var(&mut self, var: Var, value: u8) {
        self.nes.poke(var.addr(), value);
    }
}

/// A spawn or an object near Link that interrupts: anything that can hurt Link ([`ObjectClass::can_hurt`]) but the
/// cave's standing fires, which never move (the walk to a cave's ware passes them).
fn is_threat(id: u8) -> bool {
    ObjectClass::can_hurt(id) && id != crate::enums::object::STANDING_FIRE
}

/// The RAM fields interrupts compare.
#[derive(Clone, Debug)]
pub(crate) struct FrameWatch {
    mode: u8,
    location: u8,
    level: u8,
    health: (u8, u8),
    containers: u8,
    ids: [u8; 11],
    /// The inventory without asm:InvRupees and asm:InvRupeesToAdd, whose count ticks are no item ([`FrameWatch::rupees`]).
    inventory: [u8; INVENTORY.1 - INVENTORY.0],
    /// Rupees held plus rupees still to be counted in: a rupee taken raises it, a tick of the count moves one from
    /// the second to the first and leaves it alone, a debt counted off (asm:InvRupeesToSubtract) lowers it
    /// (asm:Inv_ChangeRupees). Inspect817 (2.0.1.0's seed 817): after 0x0f's 100 rupees every MOVE ended `item` after
    /// 2 frames for 200 frames, and in 0x1f MOVE S then MOVE W from 3 pixels off the grid (the game walks Link back
    /// to the grid point, where W is blocked) looped 11 times.
    rupees: u16,
    treasure_flag: u8,
    doors: (u8, u8),
    pub(crate) link: (u8, u8),
    /// `LadderSlot` ($64): a frame that lays or puts away the ladder doesn't move Link.
    pub(crate) ladder: u8,
    pub(crate) near: u16,
}

impl FrameWatch {
    /// `ganon_unseen`: invisible Ganon is no enemy near (`obs.ganon_masked`, [`Executor::ganon_unseen`]).
    pub(crate) fn new(ram: &[u8; 0x800], ganon_unseen: bool) -> FrameWatch {
        let mut w = FrameWatch {
            mode: ram[ADDR_MODE],
            location: ram[ADDR_LOCATION],
            level: ram[ADDR_LEVEL],
            health: (ram[ADDR_HEARTS] & 0x0F, ram[ADDR_PARTIAL_HEARTS]),
            containers: ram[ADDR_HEARTS] >> 4,
            ids: ram[OBJ_ID + 1..OBJ_ID + 12].try_into().unwrap(),
            inventory: {
                let mut inventory: [u8; INVENTORY.1 - INVENTORY.0] = ram[INVENTORY.0..INVENTORY.1].try_into().unwrap();
                inventory[ADDR_RUPEES - INVENTORY.0] = 0;
                inventory[ADDR_RUPEES_TO_ADD - INVENTORY.0] = 0;
                inventory
            },
            rupees: u16::from(ram[ADDR_RUPEES]) + u16::from(ram[ADDR_RUPEES_TO_ADD]),
            treasure_flag: ram[ADDR_TREASURE_FLAG],
            doors: (ram[ADDR_OPENED_DOORS], ram[ADDR_TRIGGERED_DOOR_CMD]),
            link: (ram[ADDR_LINK_X], ram[ADDR_LINK_Y]),
            ladder: ram[ADDR_LADDER_SLOT],
            near: 0,
        };
        let (lx, ly) = (w.link.0 as i32, w.link.1 as i32);
        for i in 0..11 {
            let id = w.ids[i];
            if !is_threat(id) {
                continue;
            }
            let slot = i + 1;
            if id <= 0x48 && ram[OBJ_SPAWN_STATE + slot] != 0 {
                continue;
            }
            if ganon_unseen && crate::object_rules::ganon_unseen(ram, slot) {
                continue;
            }
            let dx = ram[OBJ_X + slot] as i32 - lx;
            let dy = ram[OBJ_Y + slot] as i32 - ly;
            if dx * dx + dy * dy < INTERRUPT_RADIUS * INTERRUPT_RADIUS {
                w.near |= 1 << slot;
            }
        }
        w
    }
}

/// Compares two consecutive frames (`detect_interrupt`).
pub(crate) fn detect_interrupt(before: &FrameWatch, after: &FrameWatch, start_near: u16) -> Option<Interrupt> {
    if is_game_over_mode(after.mode) {
        return Some(Interrupt::GameOver);
    }
    if after.mode != before.mode || after.location != before.location || after.level != before.level
    {
        return Some(Interrupt::Transition);
    }
    if after.health < before.health || after.containers < before.containers {
        return Some(Interrupt::Damage);
    }
    for i in 0..11 {
        if is_threat(after.ids[i]) && after.ids[i] != before.ids[i] {
            return Some(Interrupt::Spawn);
        }
    }
    if after.inventory != before.inventory
        || after.rupees > before.rupees
        || after.treasure_flag != before.treasure_flag
        || after.health > before.health
        || after.containers > before.containers
    {
        return Some(Interrupt::Item);
    }
    if after.doors != before.doors {
        return Some(Interrupt::Door);
    }
    if after.near & !before.near & !start_near != 0 {
        return Some(Interrupt::EnemyNear);
    }
    None
}

/// Runs actions until Link is controllable again (`OptionExecutor`).
pub struct Executor<S> {
    pub was_in_cave: bool,
    /// Link just came out of a cave or dungeon mouth and stands on it (kept by `Session`, which sets and clears it).
    pub just_exited_cave: bool,
    /// Keep the last frame before each room entry an action causes.
    pub capture_pre_entry: bool,
    pub last_pre_entry: Option<S>,
    blocks: Option<Vec<ProjectileBlock>>,
    /// Dungeon doorways a MOVE may not walk into ([`Direction::value`] bits; round 27, kept by `Session`: the
    /// route's `keep_out` doorways the objective does not leave through): a MOVE toward one ends at its mouth.
    pub vetoed_doorways: u8,
    /// Every lying clock fenced (2.0.4.0's clock rule, kept by `Session`: `crate::Session::set_walk_fence`), not only
    /// while a Wallmaster is still to come: a MOVE ends at its fence.
    pub walk_fence: bool,
    /// The whirlwind step the engine plays here (round 36's dock warp, round 40's whirlwind macro; kept by `Session`:
    /// `crate::Session::set_warp`): RECORDER played in the water on a dock's row, or anywhere the whirlwind macro is
    /// offered, plays the whole sequence ([`Executor::run_warp`]).
    pub warp: Option<Warp>,
    /// The session offers CLIP (`crate::Session::clips_effective`, set before every action): a dock-warp step's MOVE
    /// W or E stops on the clip's column only then ([`Executor::run_timed`]).
    pub dock_clips: bool,
    /// Invisible Ganon is no enemy near: no MOVE or WAIT ends `enemy-near` for him (GanonScout, Dec 8: the MASK arm's
    /// `obs.ganon_masked`, kept by `crate::Session::set_ganon_masked`; `crate::object_rules::ganon_unseen`). The
    /// interrupt shows in the observation's `history`: one bit of where he is.
    pub ganon_unseen: bool,
    /// This action is the opening walk-stab (GanonScout, Dec 8; routes.yaml `macros: {ganon_opening: true}`, set by
    /// `crate::Session::act` for the one decision `crate::objectives::ganon_opening` names, cleared by the action): a
    /// SWORD walks the line first ([`Executor::walk_ganon_opening`]), then swings.
    pub ganon_opening: bool,
    /// The route's opening walk-stab is on and could play (set by `crate::Session::act`: the macro on, the sword
    /// ready): on the frames an action plays with no buttons, Up instead while
    /// [`crate::objectives::ganon_opening_lead_in`] holds (GanonOpening, Dec 17: the scene's one free frame and the
    /// frame after control, 2 and 1 pixels up the line before its walk starts).
    pub ganon_lead_in: bool,
    /// The power bracelet's rocks (kept by `Session`: `crate::Session::set_rock_pushes`; on where the route's map pushes
    /// one): a MOVE that pushes the room's rock or follows its slide (`crate::rocks::move_pushes`) holds its press
    /// behind the sliding rock and ends on the frame the slide does.
    pub rock_pushes: bool,
    /// The latched buttons (A, B, Select, Start) the game read as held when this action began
    /// ([`latched_held`]): the action's first frame that presses one of them is preceded by one frame of no buttons.
    release: u8,
}

/// The game's held buttons of controller 1 (`ButtonsDown`, $FA: A $80, B $40, Select $20, Start $10, the read's bit
/// order) as the executor's latched button bits ([`buttons`]). The game takes A, B, Select and Start as new presses
/// only (`ButtonsPressed`: held now, not at the last read; asm:Input_ReadOneController; asm:Link_HandleInput for the
/// sword and the B item, asm:Mode5Play_Update for Select and Start) and the directions as held (`ButtonsDown`,
/// asm:Mode5Play_Update@CheckMenu -> `ObjInputDir`).
fn latched_held<N: Nes>(m: &Machine<N>) -> u8 {
    let down = m.read(0xFA);
    [(0x80, buttons::A), (0x40, buttons::B), (0x20, buttons::SELECT), (0x10, buttons::START)]
        .iter()
        .filter(|(game, _)| down & game != 0)
        .fold(0, |bits, (_, ours)| bits | ours)
}

impl<S> Default for Executor<S> {
    fn default() -> Self {
        Executor {
            was_in_cave: false,
            just_exited_cave: false,
            capture_pre_entry: false,
            last_pre_entry: None,
            blocks: None,
            vetoed_doorways: 0,
            walk_fence: false,
            warp: None,
            dock_clips: false,
            ganon_unseen: false,
            ganon_opening: false,
            ganon_lead_in: false,
            rock_pushes: false,
            release: 0,
        }
    }
}

impl<S> Executor<S> {
    /// Clears per-episode state.
    pub fn reset(&mut self) {
        self.was_in_cave = false;
        self.just_exited_cave = false;
        self.last_pre_entry = None;
        // A load's frames before its first decision are the state's own, not the last episode's lead-in.
        self.ganon_lead_in = false;
    }

    /// Skips frames until Link is controllable, then one frame more (a load's first decision is where it always
    /// was; an action closes with no such frame, round 40).  Returns frames elapsed.
    pub fn gain_control<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        capture: &mut dyn FnMut(&Machine<N>, &Self) -> S,
    ) -> Result<u32, ZeldaError> {
        let start = m.frame;
        self.step(m, 0, 1);
        self.skip_uncontrollable(m, None, capture)?;
        self.step(m, 0, 1);
        Ok((m.frame - start) as u32)
    }

    /// Executes `action` from the controllable `state`, until Link is controllable again; no frame of no buttons
    /// closes it (round 40, decisions 2026-11-23: it stopped Link for a frame between every two MOVEs, and the game
    /// needs a released frame only before a new press of a button it still reads as held, [`latched_held`]).
    /// `capture` builds `last_pre_entry` (with `capture_pre_entry`).
    pub fn execute<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        action: &Action,
        state: &GameView,
        capture: &mut dyn FnMut(&Machine<N>, &Self) -> S,
    ) -> Result<OptionResult, ZeldaError> {
        if action.form.has_wand() {
            return self.execute_wand(m, WandSwing::of(action), state, capture);
        }
        self.run_option(m, state, capture, action.kind == ActionKind::Move, |this, m| {
            // A MOVE or WAIT decided in Link's shove ends with it (`run_shove`).
            let timed = matches!(action.kind, ActionKind::Move | ActionKind::Wait);
            let in_shove = timed && m.read(ADDR_LINK_SHOVE_DIR) != 0;
            let mut clip = None;
            let mut menu_frames = 0;
            let mut split = None;
            let opening = std::mem::take(&mut this.ganon_opening)
                && action.kind == ActionKind::Sword
                && action.direction == Direction::W;
            let interrupt = if action.kind == ActionKind::Clip {
                // The overworld's one N clip, the dock warp's (round 36), is offered only on a dock-warp step.
                let target = skip_target(state, action.direction).or_else(|| {
                    (action.direction == Direction::N).then(|| crate::clips::dock_clip_target(state)).flatten()
                });
                let (interrupt, outcome) = this.run_skip(m, action.direction, target);
                clip = Some(outcome);
                interrupt
            } else if in_shove {
                this.run_shove(m)
            } else if timed {
                this.run_timed(m, action, state)
            } else {
                let walked = if opening { this.walk_ganon_opening(m) } else { None };
                match walked {
                    Some(interrupt) => Some(interrupt),
                    None => {
                        let (interrupt, frames, played) = this.run_attack(m, action, state);
                        menu_frames = frames;
                        split = played;
                        interrupt
                    }
                }
            };
            Played { interrupt, clip, menu_frames, in_shove, split, wand: None }
        })
    }

    /// Executes a swing with the wand in it from the controllable `state` (`crate::wand`: SWORD's and BEAMS' WAND forms)
    /// as [`Self::execute`] executes an attack: the item sub-screen to slot 8 when the wand isn't on B,
    /// the turn and the press of [`attack::next_wand`] by the controller alone ([`Self::run_wand`]), then until Link is
    /// controllable again, with the same closing frame of no buttons.
    pub fn execute_wand<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        swing: WandSwing,
        state: &GameView,
        capture: &mut dyn FnMut(&Machine<N>, &Self) -> S,
    ) -> Result<OptionResult, ZeldaError> {
        self.run_option(m, state, capture, false, |this, m| {
            // Armed for a plain SWORD W only (`Session::act`): a wand swing consumes it as every other option does.
            this.ganon_opening = false;
            let (interrupt, menu_frames, split, wand) = this.run_wand(m, swing, state);
            Played { interrupt, clip: None, menu_frames, in_shove: false, split, wand }
        })
    }

    /// One option from the controllable `state`: `play` plays its frames, then the frames until Link is controllable
    /// again are skipped and, but after a MOVE (`is_move`) or a shove, one frame of no buttons closes it.
    fn run_option<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        state: &GameView,
        capture: &mut dyn FnMut(&Machine<N>, &Self) -> S,
        is_move: bool,
        play: impl FnOnce(&mut Self, &mut Machine<N>) -> Played,
    ) -> Result<OptionResult, ZeldaError> {
        self.last_pre_entry = None;
        // Frames played outside an option (a load's settling, a trial's padding) are no step's.
        m.hits.clear();
        let start = m.frame;
        let location = (state.level(), state.location(), state.full_location().in_cave);
        self.blocks = Some(Vec::new());
        let result = (|| {
            self.release = latched_held(m);
            let Played { interrupt, clip, menu_frames, in_shove, split, wand } = play(self, m);
            let control_frames = (m.frame - start) as u32;
            if interrupt != Some(Interrupt::GameOver) && !is_game_over_mode(m.read(ADDR_MODE)) {
                let transition = self.skip_uncontrollable(m, Some(location), capture)?;
                // Every action but a MOVE keeps one frame of no buttons after it (round 40, measured): only after a
                // MOVE does the frame cost anything (Link standing still between two steps), and without it after
                // the others the docks broke: a WAIT cut short by the raft's landing at 0x55 and 0x3f, then MOVE N on
                // the next frame, sails the raft back (post-d5 0x55: 34 runs lost against 5; post-d7 0x3f: 159
                // against 3, also with a CLIP's frame kept). A MOVE that ended in a transition (a scroll, stairs,
                // a cave, a stun) keeps it too: the next decision comes where it always did, out of play's own init
                // (asm:IsUpdatingMode; without it the first decision out of Level 5 at 0x0b came while the game read
                // no input and its RECORDER's sub-screen never opened). So does a MOVE that played no frame (one that
                // stops before its first frame): no action passes without the game running a frame (post-d7: 2 runs
                // in 0x3f repeated MOVE E so, to the 2000-step limit in a few hundred frames). An action that ended
                // with Link's shove keeps none either: the next decision comes on his first free frame. Nor does a
                // MOVE after which only the boomerang's catch pose was waited out: Link is in its `$31` tail, six
                // frames in which he walks and the mask offers the attacks (`run_attack` waits it out before its press).
                if (!is_move && !in_shove) || transition || m.frame == start {
                    // Up on the opening's lead-in, the frame after Ganon's scene (`idle_pad`).
                    let pad = self.idle_pad(m);
                    self.step(m, pad, 1);
                    // A boomerang caught on that frame puts Link in its pose: no decision comes in it either.
                    if m.read(ADDR_LINK_STATUS) & 0xF0 == CATCH_POSE {
                        self.skip_uncontrollable(m, Some(location), capture)?;
                    }
                }
            }
            Ok(OptionResult {
                frames: (m.frame - start) as u32,
                interrupt,
                control_frames,
                projectile_blocks: self.blocks.take().unwrap_or_default(),
                clip,
                menu_frames,
                split,
                wand,
            })
        })();
        self.blocks = None;
        result
    }

    /// One or more real frames, watching shield collisions while an option executes. The action's first frame that
    /// presses a latched button the game still reads as held is preceded by one frame of no buttons, so the game sees
    /// a new press (asm:Input_ReadOneController).
    fn step<N: Nes>(&mut self, m: &mut Machine<N>, buttons: u8, frames: u32) {
        if std::mem::take(&mut self.release) & buttons != 0 {
            self.step_frames(m, 0, 1);
        }
        self.step_frames(m, buttons, frames);
    }

    fn step_frames<N: Nes>(&mut self, m: &mut Machine<N>, buttons: u8, frames: u32) {
        let Some(blocks) = self.blocks.as_mut() else {
            m.step(buttons, frames);
            return;
        };
        for _ in 0..frames {
            let before = ShieldWatch::new(m.ram());
            m.step(buttons, 1);
            blocks.extend(before.collisions(m.ram(), m.frame));
        }
    }

    fn run_timed<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        action: &Action,
        state: &GameView,
    ) -> Option<Interrupt> {
        let is_move = action.kind == ActionKind::Move;
        // The secret gravestone (round 27): pushed from below it slides for 32 frames with Link behind it at half
        // speed, so the press is held as for a push block; the MOVE ends on the stairs square it uncovers.
        let stone = if is_move { state.secret_push() } else { None };
        let pushing_stone = is_move
            && action.direction == Direction::N
            && (state.is_secret_push_direction(Direction::N) || state.secret_push_sliding());
        // Round 40: a MOVE into the route's secret Armos holds its press too. The game wakes it from the tile Link's
        // walk collides with (asm:Spawn_CheckTouchedArmosOrGravestone reads ObjCollidedTile), and a one-frame press
        // (the wall's single frame) lands on a frame Link's walk does not step only by its phase: with the closing
        // frame gone the d7 probe's phase moved and the Armos never woke.
        let armos = is_move && state.is_secret_armos_direction(action.direction);
        // The power bracelet's rock (only with `rock_pushes`): held as the gravestone's push, ended with the slide below.
        let mut rock = is_move && self.rock_pushes && crate::rocks::move_pushes(state, action.direction);
        let pushing = is_move && (state.is_push_block_direction(action.direction) || pushing_stone || armos || rock);
        let mut first = true;
        // Round 36: on a dock-warp step a MOVE along the land below the dock's row ends on the clip's column (the
        // water spot nearest the dock, `crate::clips::dock_spot`), where the session offers the clip: only while it
        // does (clips on, the whirlwind still to be called) and only where the clip is legal, the CLIP's own test
        // (Noops52, Nov 27: with the whirlwind gone by the stop held Link facing N on the column with no CLIP to take,
        // every MOVE W or E ending before its first frame, 887 decisions in one run).
        let dock_column = match (self.warp, action.direction) {
            (Some(Warp::Dock { level, .. }), Direction::W | Direction::E)
                if is_move
                    && self.dock_clips
                    && matches!(crate::whirlwind::dock_plan(state, level),
                        crate::whirlwind::Plan::Play { .. } | crate::whirlwind::Plan::Wait { .. }) =>
            {
                crate::clips::dock_spot(state.room()).map(|(x, _)| x)
            }
            _ => None,
        };
        // Where a MOVE ends without another frame of its direction (round 27): on a grid point facing a gravestone
        // square (one frame of pressing releases a flying Ghini, asm:Spawn_CheckTouchedArmosOrGravestone; the
        // route's own stone from below excepted), on the stairs the pushed stone uncovered (walking on leaves them
        // and presses into the moved stone), at the mouth of a doorway the route keeps out of, and (2.0.3.0, the owner,
        // Dec 4, 7:0x0d: "Fence it") where the next frame's walk would take Link into a lying clock's fence while a
        // Wallmaster is still to come, or (2.0.4.0) while the session fences them all (`crate::game::fence_blocks`; a
        // shove carries him whatever is pressed).
        let walk_fence = self.walk_fence;
        let stops = |m: &Machine<N>, first: bool, vetoed: u8| -> bool {
            let ram = m.ram();
            if vetoed & action.direction.value() != 0 && crate::game::at_doorway_mouth(ram, action.direction) {
                return true;
            }
            if ram[ADDR_LINK_SHOVE_DIR] == 0 {
                let clocks =
                    if walk_fence { crate::game::lying_clocks(ram) } else { crate::game::fenced_clocks(ram) };
                let link = (i32::from(ram[ADDR_LINK_X]), i32::from(ram[ADDR_LINK_Y]));
                if crate::game::fence_blocks(&clocks, link, crate::game::walk_way(ram, action.direction)) {
                    return true;
                }
            }
            if ram[ADDR_LEVEL] != 0 || ram[ADDR_MODE] != MODE_GAMEPLAY || ram[ADDR_GRID_OFFSET] != 0 {
                return false;
            }
            let (px, py) = (i32::from(ram[ADDR_LINK_X]), i32::from(ram[ADDR_LINK_Y]));
            if let Some(x) = dock_column
                && px == x
                && ram[ADDR_LINK_STATUS] == 0
                && ram[ADDR_LINK_SHOVE_DIR] == 0
                && crate::clips::dock_clip_at(state.room(), px, py).is_some()
            {
                return true;
            }
            let tiles = &m.nes.prg_ram()[TILE_LAYOUT.0 - 0x800..][..TILE_LAYOUT.1];
            let tile = |(c, r): Tile| {
                let inside = (0..crate::room::COLS).contains(&c) && (0..crate::room::ROWS).contains(&r);
                if inside { tiles[(c * crate::room::ROWS + r) as usize] } else { 0 }
            };
            if let Some((c, r)) = stone
                && (!first || action.direction == Direction::N)
                && tile((c, r)) == crate::room::STAIRS_TOP_LEFT_TILE
                && (px, py) == (c * 8, r * 8 + 0x3D)
            {
                return true;
            }
            !(first && pushing_stone)
                && crate::room::Room::hotspot_tiles(px, py, action.direction)
                    .into_iter()
                    .any(|t| crate::game::is_gravestone_tile(tile(t)))
        };
        // On the stairs the pushed stone uncovered the game takes them on a frame Link presses nothing (walking on
        // presses into the moved stone; measured round 40: the closing frame of no buttons used to give it, without it
        // every MOVE ended there at once and the run stood still).
        let on_stairs = |m: &Machine<N>| -> bool {
            let Some((c, r)) = stone else { return false };
            let tiles = &m.nes.prg_ram()[TILE_LAYOUT.0 - 0x800..][..TILE_LAYOUT.1];
            let inside = (0..crate::room::COLS).contains(&c) && (0..crate::room::ROWS).contains(&r);
            let (px, py) = (i32::from(m.ram()[ADDR_LINK_X]), i32::from(m.ram()[ADDR_LINK_Y]));
            inside && tiles[(c * crate::room::ROWS + r) as usize] == crate::room::STAIRS_TOP_LEFT_TILE
                && (px, py) == (c * 8, r * 8 + 0x3D)
        };
        if is_move && stops(m, first, self.vetoed_doorways) {
            if on_stairs(m) {
                self.step(m, 0, 1);
            }
            return Some(Interrupt::Wall);
        }
        if is_move && !pushing && !state.can_link_move(action.direction) {
            // A move into a wall costs one frame.
            self.step(m, direction_buttons(action.direction), 1);
            return Some(Interrupt::Wall);
        }
        let buttons = if is_move {
            direction_buttons(action.direction)
        } else {
            0
        };
        // A WAIT toward another way than Link faces (schema 4) first presses it for one frame, which turns him (and
        // may move him a pixel or two; asm:Link_HandleInput), then holds nothing for its duration: WAIT D 0 is that
        // frame alone. Its frame is not one of the duration's; toward his facing it is a plain WAIT.
        let mut turn = (!is_move
            && action.direction != Direction::None
            && action.direction != crate::actions::facing(state))
            .then(|| direction_buttons(action.direction));
        let mut before = FrameWatch::new(m.ram(), self.ganon_unseen);
        let start_near = before.near;
        let mut stalled = 0;
        // A MOVE's frames of Link's shove (knockback) are not its own: the game reads no direction then
        // (asm:Link_HandleInput returns while ObjShoveDir is set), so they neither count toward its duration nor as
        // still frames (round 40: without the closing frame a MOVE right after a hit starts in the shove).
        // Nor are the frames of the boomerang's catch pose (`$20` one frame, `$21` six), a MOVE's or a WAIT's: the
        // game zeroes Link's move then (asm:Walker_Move@SetMovingDir) and refuses A and B (asm:Link_HandleInput), as in
        // an attack's animation. They don't count, the action goes on through them (a MOVE N or WAIT N plays N frames
        // and the pose's, 7, or 8 when its `$20` lasts a lag frame longer), and a MOVE holds its direction, which the
        // game still takes as Link's facing (Noops52, Nov 27: 1,912
        // of the new team's 303,440 non-WAIT decisions were a MOVE in the pose that moved nothing).
        let (mut walked, mut shoved, mut posed) = (0, 0, 0);
        let posing = |m: &Machine<N>| m.read(ADDR_LINK_STATUS) & 0xF0 == CATCH_POSE;
        while turn.is_some() || walked < action.duration || (posing(m) && posed < MAX_POSE_FRAMES) {
            if is_move && !first && stops(m, first, self.vetoed_doorways) {
                if on_stairs(m) {
                    self.step(m, 0, 1);
                }
                return Some(Interrupt::Wall);
            }
            first = false;
            let pose = posing(m) && posed < MAX_POSE_FRAMES;
            let turning = turn.take();
            self.step(m, turning.unwrap_or(buttons), 1);
            let after = FrameWatch::new(m.ram(), self.ganon_unseen);
            if let Some(i) = detect_interrupt(&before, &after, start_near) {
                return Some(i);
            }
            if SCROLLING_MODES.contains(&after.mode) {
                return Some(Interrupt::Transition);
            }
            // A walk up or down the rock's column starts its slide as soon as Link comes within its reach (with the
            // bracelet the game needs no spot): from that frame the MOVE is held behind it too.
            if is_move && self.rock_pushes && !rock && crate::rocks::slides_toward(m.ram(), action.direction) {
                rock = true;
            }
            if pose {
                posed += 1;
            } else if is_move {
                let shove = m.read(ADDR_LINK_SHOVE_DIR) != 0 && shoved < MAX_SHOVE_FRAMES;
                if shove {
                    shoved += 1;
                } else {
                    walked += 1;
                }
                if after.link != before.link {
                    stalled = 0;
                } else if !pushing && !rock && after.ladder == before.ladder && !shove {
                    // Link moves at least every other frame; two still frames means he hit something (a frame that
                    // puts the ladder away or lays it is still too, asm:Ladder_CheckAndDraw@StashLadder).
                    stalled += 1;
                    if stalled >= 2 {
                        return Some(Interrupt::Wall);
                    }
                }
            } else if turning.is_none() {
                walked += 1;
            }
            // The rock has come to rest and its stairs show (the slot is emptied on the slide's last frame).
            if rock && m.read(ROCK_SLOT_TYPE) != crate::rocks::ROCK {
                return None;
            }
            before = after;
        }
        None
    }

    /// A MOVE or WAIT decided while Link is shoved (knockback, `ObjShoveDir` set): the game reads no direction until
    /// the shove ends (asm:Link_HandleInput) and A and B still work, so the mask offers the attacks and one MOVE the
    /// shove's way (`crate::actions::compute_action_mask`), and it ends on the frame the shove does (asm:Shove_Reset
    /// clears `ObjShoveDir`; the next frame Link walks again), whatever its duration: its frames are the shove's, and
    /// the next decision sees where Link landed. Link's shove is `$20` pixels at 4 a frame (asm:Shove_MovePixels;
    /// shorter against a wall or a room bound), after a first frame that only validates it and before a last that
    /// clears it. A hit, a room change or game over end it sooner (Noops52, Nov 27: a MOVE decided in a shove did
    /// nothing in 573 of 2,000, cut by a monster coming near before the shove was over). Nothing is pressed: the game
    /// moves Link by no direction during the shove, but the held bits stay in `ObjInputDir` (asm:Link_HandleInput
    /// returns before filtering them), where the ladder (asm:Link_EndMoveAndAnimate@SetUpLadder), a push block's timer
    /// (asm:PushBlock_State0Idle) and a gravestone (asm:Rock_Update) read them, and a shove ends on the grid point
    /// before an unwalkable square: holding the MOVE's direction would push or lay what nobody chose (Review46).
    fn run_shove<N: Nes>(&mut self, m: &mut Machine<N>) -> Option<Interrupt> {
        let mut before = FrameWatch::new(m.ram(), self.ganon_unseen);
        for _ in 0..MAX_SHOVE_FRAMES {
            self.step(m, 0, 1);
            let after = FrameWatch::new(m.ram(), self.ganon_unseen);
            match detect_interrupt(&before, &after, 0) {
                Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) => return Some(i),
                _ if SCROLLING_MODES.contains(&after.mode) => return Some(Interrupt::Transition),
                _ => {}
            }
            if m.read(ADDR_LINK_SHOVE_DIR) == 0 {
                break;
            }
            before = after;
        }
        None
    }

    /// The grid-point skip toward `target` (`crate::clips`): the decision table every frame until Link stands at the
    /// end point (a wrap exit: then Left until the room change starts). A hit, a room change or game over end it at
    /// once (as a MOVE); spawns and nearby monsters don't. Missed presses back off and retry; the presses, a
    /// stand-still and a frame cap end it cleanly. Link is left where he stands, from where MOVE (and the skip itself,
    /// after its back-off) works again; a wrap exit cut past the bound leaves him at X `$F1`-`$00` on its row, where
    /// MOVE E or W goes on and MOVE W from X `$00` leaves by the W edge (zelda-asm/docs/mechanics.md). A returning boomerang
    /// caught during the skip puts Link in the catch pose (`$20` a frame, `$21` six, then `$31` six), in which the game
    /// zeroes his move (`$2x`, asm:Walker_Move@SetMovingDir) and refuses A and B: those frames are waited out with
    /// nothing pressed (at most `MAX_POSE_FRAMES`), outside the decision table and the stand-still count, as
    /// `run_attack` does before its press.
    fn run_skip<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        direction: Direction,
        target: Option<SkipTarget>,
    ) -> (Option<Interrupt>, ClipOutcome) {
        let Some(target) = target else {
            let outcome =
                ClipOutcome { direction, kind: None, abort: Some(ClipAbort::Unavailable), presses: 0, target: None };
            return (None, outcome);
        };
        let mut controller = Controller::new(target);
        let mut before = FrameWatch::new(m.ram(), self.ganon_unseen);
        let (mut still, mut posed) = (0, 0);
        let mut abort = Some(ClipAbort::FrameCap);
        let mut interrupt = None;
        let ended = |before: &FrameWatch, after: &FrameWatch| match detect_interrupt(before, after, 0) {
            Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) => Some(i),
            _ if SCROLLING_MODES.contains(&after.mode) => Some(Interrupt::Transition),
            _ => None,
        };
        for _ in 0..MAX_SKIP_FRAMES {
            if m.read(ADDR_LINK_STATUS) != 0 && posed < MAX_POSE_FRAMES {
                posed += 1;
                self.step(m, 0, 1);
                let after = FrameWatch::new(m.ram(), self.ganon_unseen);
                if let Some(i) = ended(&before, &after) {
                    interrupt = Some(i);
                    abort = Some(ClipAbort::Interrupted(i));
                    break;
                }
                before = after;
                continue;
            }
            let s = target.read(m.ram());
            let input = match controller.decide(s) {
                Decision::Done => {
                    abort = None;
                    break;
                }
                Decision::GiveUp => {
                    abort = Some(ClipAbort::Missed);
                    break;
                }
                Decision::Input(input) => input,
            };
            let buttons = match input {
                Input::Toward => target.walk(true),
                Input::Away => target.walk(false),
                Input::Press => target.press(),
                Input::Release => 0,
            };
            self.step(m, buttons, 1);
            let after = FrameWatch::new(m.ram(), self.ganon_unseen);
            if let Some(i) = ended(&before, &after) {
                interrupt = Some(i);
                // A block or ladder clip past its press, holding the heading, that runs on into the next room (4:$21's
                // N wall already open) did what it set out to: Link is past the skipped point. A wrap exit ends this
                // way: its Left on the landing frame starts the room change. A wrap never changes rooms on its
                // crossing; one that does walked out the ordinary way.
                let carried_on = i == Interrupt::Transition
                    && match target.kind {
                        SkipKind::WrapExit => controller.phase == Phase::Exit && input == Input::Away,
                        SkipKind::Wrap => false,
                        SkipKind::Block | SkipKind::Ladder => {
                            controller.phase == Phase::Crossing && input == Input::Toward
                        }
                    };
                abort = if carried_on { None } else { Some(ClipAbort::Interrupted(i)) };
                break;
            }
            let now = target.read(m.ram());
            if input == Input::Press {
                controller.pressed(now);
            }
            // A frame that puts Link in the catch pose is no stand-still: the pose's frames are waited out above.
            still = if now.raw == s.raw && m.read(ADDR_LINK_STATUS) == 0 { still + 1 } else { 0 };
            if still >= MAX_STILL_FRAMES {
                abort = Some(ClipAbort::Stalled);
                break;
            }
            before = after;
        }
        let outcome =
            ClipOutcome { direction, kind: Some(target.kind), abort, presses: controller.presses, target: Some(target) };
        (interrupt, outcome)
    }

    /// The walk of the opening walk-stab ([`Executor::ganon_opening`]; C115): UP until Link's Y is
    /// `crate::objectives::GANON_OPENING_ROW` or above, then LEFT until his X is
    /// `crate::objectives::GANON_OPENING_STAB_X` or less, each frame watched as any walk is, then frames of no buttons
    /// while the stab would send him to the other corner ([`Executor::ganon_opening_stab_spot`]). A hit, a room
    /// change or game over ends it (returned; no swing follows); so does a leg that stops moving him (a wall: the
    /// swing comes from where he stands).
    fn walk_ganon_opening<N: Nes>(&mut self, m: &mut Machine<N>) -> Option<Interrupt> {
        use crate::objectives::{GANON_OPENING_ROW, GANON_OPENING_STAB_X};
        let mut before = FrameWatch::new(m.ram(), self.ganon_unseen);
        let start_near = before.near;
        for (pad, addr, to) in [(buttons::UP, ADDR_LINK_Y, GANON_OPENING_ROW), (buttons::LEFT, ADDR_LINK_X, GANON_OPENING_STAB_X)] {
            let mut still = 0;
            while m.read(addr) > to && still < MAX_OPENING_STILL_FRAMES {
                self.step(m, pad, 1);
                let after = FrameWatch::new(m.ram(), self.ganon_unseen);
                if let Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) =
                    detect_interrupt(&before, &after, start_near)
                {
                    return Some(i);
                }
                still = if after.link == before.link { still + 1 } else { 0 };
                before = after;
            }
        }
        // A frame's wait flips the hit's parity when the press decides the hit's frame; when he walks into a blade
        // already out, it does not, so look again (a few frames: his step brings him into reach within them).
        for _ in 0..OPENING_WAIT_TRIES {
            if self.ganon_opening_stab_spot(m).is_none_or(|spot| spot == crate::objectives::GANON_OPENING_SPOT) {
                break;
            }
            self.step(m, 0, 1);
            let after = FrameWatch::new(m.ram(), self.ganon_unseen);
            if let Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) =
                detect_interrupt(&before, &after, start_near)
            {
                return Some(i);
            }
            before = after;
        }
        None
    }

    /// The jump spot (`crate::objectives::GANON_JUMP_SPOTS`) the opening's stab, pressed on this frame, sends Ganon
    /// to: the swing played ahead on the emulator (A on two frames, then no buttons: A is read as a new press only,
    /// so this is [`Executor::run_attack`]'s press whether or not it holds its second frame) until his sword-phase
    /// counter drops, the frame counter and his timer read on that frame
    /// (`crate::objectives::ganon_jump_spot`), and the machine put back. None when no hit lands within
    /// [`OPENING_STAB_LOOKAHEAD`] frames.
    fn ganon_opening_stab_spot<N: Nes>(&mut self, m: &mut Machine<N>) -> Option<usize> {
        let slot = (1..=11).find(|&s| m.read(OBJ_ID + s) == crate::enums::enemy::GANON)?;
        let hp = m.read(OBJ_HP + slot);
        let (saved, rendered) = (m.nes.snapshot(), m.nes.rendered());
        let mut spot = None;
        for i in 0..OPENING_STAB_LOOKAHEAD {
            m.nes.run_frame(if i < 2 { buttons::A } else { 0 }, false);
            if m.read(OBJ_HP + slot) != hp {
                spot = Some(crate::objectives::ganon_jump_spot(m.read(ADDR_FRAME_COUNTER), m.read(OBJ_TIMER + slot)));
                break;
            }
        }
        m.nes.restore_keeping_frame(&saved, rendered);
        spot
    }

    /// The buttons of a frame an action plays without input of its own: Up on the opening's lead-in
    /// ([`Executor::ganon_lead_in`]), else none.
    fn idle_pad<N: Nes>(&self, m: &Machine<N>) -> u8 {
        let lead_in = self.ganon_lead_in && crate::objectives::ganon_opening_lead_in(|a| m.read(usize::from(a)));
        if lead_in { buttons::UP } else { 0 }
    }

    /// An attack played with the controller alone ([`crate::attack`]; no RAM is written): the item sub-screen
    /// first when the B item isn't the selected one ([`Self::select_item`]), then the turn frames the game needs and
    /// the press, then the weapon's own frames. RECORDER's press freezes the game for the tune ($98 frames), which
    /// the option waits out: those frozen frames are menu frames too. An attack the buttons can't make from here (the
    /// mask doesn't offer it) presses nothing. A split swing (`crate::split`) presses facing the opposite of its
    /// direction and turns to it by [`crate::split::turn_now`]'s rule. Returns the interrupt that cut the turn short
    /// (a hit, a room change, game over), the paused or frozen frames, and a split's play.
    fn run_attack<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        action: &Action,
        state: &GameView,
    ) -> (Option<Interrupt>, u32, Option<SplitPlay>) {
        let split = action.form == Form::Split;
        let (kind, mut d) = (action.kind, if split { action.direction.opposite() } else { action.direction });
        // Round 40: the whirlwind macro's RECORDER first turns Link to the facing that starts the sequence.
        let whirlwind = match self.warp {
            Some(Warp::Whirlwind { level }) if kind == ActionKind::Recorder => {
                crate::whirlwind::macro_facing(state, level).map(|facing| (level, facing))
            }
            _ => None,
        };
        if let Some((_, facing)) = whirlwind {
            d = facing;
        }
        // The dock warp's RECORDER (helped or unaided) first turns Link to the facing its first play needs
        // (`whirlwind::dock_facing`), as `run_warp` turns him before each later play: played with his own facing, a
        // facing S at 0x3f stepped the index the wrong way (CaveReentry, Dec 17). Where that facing can't be had (the
        // masks don't offer RECORDER there), nothing is pressed.
        if kind == ActionKind::Recorder
            && let Some(Warp::Dock { level, .. }) = self.warp
            && crate::clips::on_dock_spot(state)
        {
            match crate::whirlwind::dock_facing(state, level) {
                Some(facing) => d = facing,
                None => return (None, 0, None),
            }
        }
        let Some(turn_frames) = attack::plan(state, kind, d) else {
            return (None, 0, None);
        };
        let (press, mut menu_frames) =
            match self.select_and_turn(m, submenu::slot(kind), turn_frames, |link| attack::next(kind, d, link)) {
                Ok(pressed) => pressed,
                Err((interrupt, frames)) => return (interrupt, frames, None),
            };
        if kind == ActionKind::Recorder {
            // asm:Flute_Wield sets FluteTimer and leaves Link's state at 0. Every frame that ends with the timer
            // still running had no play update (asm:Mode5Play_Update): those are the freeze's frames; the frame
            // that counts it to 0 plays again.
            menu_frames += self.play_recorder(m, press);
            if let Some((level, _)) = whirlwind {
                let (interrupt, frozen) = self.run_warp(m, level, true);
                return (interrupt, menu_frames + frozen, None);
            }
            if let Some(Warp::Dock { level, .. }) = self.warp
                && crate::clips::on_dock_spot(state)
            {
                let (interrupt, frozen) = self.run_warp(m, level, false);
                return (interrupt, menu_frames + frozen, None);
            }
            return (None, menu_frames, None);
        }
        // In a busy room the game skips input on lag frames: a one-frame press can go unread. Hold the buttons one
        // more frame when nothing started (holding is no new press once the game has read it).
        self.step(m, press, 1);
        if m.read(ADDR_LINK_STATUS) == 0 && m.read(ADDR_SWORD_ANIMATION) == 0 {
            self.step(m, press, 1);
        }
        // The split's turn: the game's swing clock (`split::swing_frame`) decides the frame, the step's hit log the
        // first side's hit; the turn's direction is held until Link faces it (a lag frame may eat one press).
        let mut play = split.then(SplitPlay::default);
        let sword = crate::ledger::weapon_bit(crate::ledger::SWORD);
        for _ in 0..MAX_ANIMATION_WAIT {
            let mut input = 0;
            if play.as_ref().is_some_and(|p| p.turn.is_none()) {
                let first_side_hit = m.hits.hits.iter().any(|h| h.weapons & sword != 0);
                if crate::split::turn_now(m.ram(), first_side_hit) {
                    input = direction_buttons(action.direction);
                }
            }
            self.step(m, input, 1);
            if let Some(p) = play.as_mut()
                && p.turn.is_none()
                && m.read(ADDR_LINK_DIRECTION) == action.direction.value()
            {
                p.turn = crate::split::swing_frame(m.ram()).map(|f| (f, m.frame));
            }
            if m.read(ADDR_LINK_STATUS) == 0 && m.read(ADDR_SWORD_ANIMATION) == 0 {
                break;
            }
        }
        (None, menu_frames, play)
    }

    /// A swing with the wand in it as [`Self::run_attack`] plays a B item ([`attack::next_wand`]): slot 8 chosen on the
    /// item sub-screen when the wand isn't on B, the turn, the press (with the sword, A and B on one frame, where both
    /// make their swing: [`attack::next`]), then the swing until Link's state, the rod's slot (`$12`) and the sword's
    /// are 0 (the swing's frame 15, the first a new swing can start on; the magic shot flies on), its split turn on the
    /// way ([`crate::split::turn_now_with_wand`]). A swing the buttons can't make from here presses nothing. Returns
    /// the interrupt that cut the turn short, the sub-screen's frames, the split's play and the swing the wand made (none
    /// with an arrow in its slot, where only the sword swings; `sword`: the blade came out too).
    fn run_wand<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        swing: WandSwing,
        state: &GameView,
    ) -> (Option<Interrupt>, u32, Option<SplitPlay>, Option<WandSwing>) {
        let d = swing.pressed();
        let sword = swing.sword.then(|| attack::plan(state, ActionKind::Sword, d));
        let (Some(turn_frames), false) = (attack::plan_wand(state, d), sword == Some(None)) else {
            return (None, 0, None, None);
        };
        // Both presses want the same way, so while one still turns the other waits for it.
        let next = |link: &attack::Link| match attack::next_wand(d, link) {
            attack::Next::Press(b) if swing.sword => match attack::next(ActionKind::Sword, d, link) {
                attack::Next::Press(a) => attack::Next::Press(a | b),
                other => other,
            },
            other => other,
        };
        let (press, menu_frames) = match self.select_and_turn(m, Some(crate::wand::SLOT), turn_frames, next) {
            Ok(pressed) => pressed,
            Err((interrupt, frames)) => return (interrupt, frames, None, None),
        };
        // An arrow holds the slot in states below `$30`, and the rod can't swing over it (asm:Rod_Wield).
        let rod_out = |m: &Machine<N>| m.read(usize::from(crate::wand::ADDR_ROD)) & 0xF0 == 0x30;
        let idle = |m: &Machine<N>| {
            m.read(ADDR_LINK_STATUS) == 0 && !rod_out(m) && (!swing.sword || m.read(ADDR_SWORD_ANIMATION) == 0)
        };
        // In a busy room the game skips input on lag frames: a one-frame press can go unread, so the buttons are held
        // one more frame when nothing started (holding is no new press once the game has read it).
        self.step(m, press, 1);
        if idle(m) {
            self.step(m, press, 1);
        }
        let swung = rod_out(m);
        // The split's turn as [`Self::run_attack`]'s, its clock the wand's own (the sword's when it swings alone). The
        // first side's hit is one of a frame the blade hits on, from 4: the wand's wind-up reaches monsters over Link's
        // shoulder, on neither side.
        let clock = |m: &Machine<N>| crate::split::rod_frame(m.ram()).or_else(|| crate::split::swing_frame(m.ram()));
        let mut play = swing.split.then(SplitPlay::default);
        let mut first_side_hit = false;
        // Of A and B on one frame the game reads B alone while a Bubble's touch blocks the sword: the wand's own swing.
        let bladed = swing.sword && m.read(ADDR_SWORD_ANIMATION) != 0;
        let blade = crate::ledger::weapon_bit(if bladed { crate::ledger::SWORD } else { crate::ledger::ARROW });
        for _ in 0..MAX_ANIMATION_WAIT {
            let mut input = 0;
            if play.is_some_and(|p| p.turn.is_none()) {
                first_side_hit |= clock(m).is_some_and(|f| f >= crate::split::EARLIEST_TURN - 1)
                    && m.hits.hits.iter().any(|h| h.frame == m.frame && h.weapons & blade != 0);
                if crate::split::turn_now_with_wand(m.ram(), bladed, first_side_hit) {
                    input = direction_buttons(swing.direction);
                }
            }
            self.step(m, input, 1);
            if let Some(p) = play.as_mut()
                && p.turn.is_none()
                && m.read(ADDR_LINK_DIRECTION) == swing.direction.value()
            {
                p.turn = clock(m).map(|f| (f, m.frame));
            }
            if idle(m) {
                break;
            }
        }
        (None, menu_frames, play, swung.then_some(WandSwing { sword: bladed, ..swing }))
    }

    /// An attack's way to its press: B item `slot` chosen on the item sub-screen first when it isn't the selected one
    /// ([`Self::select_item`]), then `next`'s turn frames on the real game. Ok: the press's buttons (not played yet) and
    /// the sub-screen's frames; Err: what the attack returns without a press (the selection failed, the turn found no
    /// press, or a hit, room change or game over cut the turn short) and those frames.
    fn select_and_turn<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        slot: Option<u8>,
        turn_frames: u32,
        next: impl Fn(&attack::Link) -> attack::Next,
    ) -> Result<(u8, u32), (Option<Interrupt>, u32)> {
        let mut menu_frames = 0;
        if let Some(slot) = slot
            && m.read(submenu::ADDR_SELECTED_ITEM) != slot
        {
            menu_frames = self.select_item(m, slot);
            if m.read(submenu::ADDR_SELECTED_ITEM) != slot {
                return Err((None, menu_frames));
            }
        }
        // The turn, closed loop on the real game (a lag frame repeats a decision); a few frames past the plan's
        // count end it. A returning boomerang caught during the turn puts Link in the catch pose ($20 -> $21 -> $31
        // -> 0, the `$31` six frames), and the game reads A and B only once his state is 0 again (asm:Link_HandleInput):
        // those frames are waited out with nothing pressed, so the press that follows is a new one. So is the `$31`
        // tail a decision comes in after a catch (the mask offers the attacks there, `GameView::weapon_ready`).
        let mut before = FrameWatch::new(m.ram(), self.ganon_unseen);
        let start_near = before.near;
        let (mut turns, mut posed) = (0, 0);
        let press = loop {
            let link = attack::Link::read(m.ram());
            let input = if link.state != 0 && posed < MAX_POSE_FRAMES {
                posed += 1;
                0
            } else {
                match next(&link) {
                    attack::Next::Press(buttons) => break Some(buttons),
                    attack::Next::Turn(t) if turns <= turn_frames + TURN_SLACK_FRAMES => {
                        turns += 1;
                        direction_buttons(t)
                    }
                    attack::Next::Turn(_) | attack::Next::Impossible => break None,
                }
            };
            self.step(m, input, 1);
            let after = FrameWatch::new(m.ram(), self.ganon_unseen);
            match detect_interrupt(&before, &after, start_near) {
                Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) => {
                    return Err((Some(i), menu_frames));
                }
                _ if SCROLLING_MODES.contains(&after.mode) => return Err((Some(Interrupt::Transition), menu_frames)),
                _ => {}
            }
            before = after;
        };
        press.map(|press| (press, menu_frames)).ok_or((None, menu_frames))
    }

    /// One play of the recorder: the press (held a second frame when the first started nothing) and the freeze waited
    /// out. Returns the frozen frames.
    fn play_recorder<N: Nes>(&mut self, m: &mut Machine<N>, press: u8) -> u32 {
        let mut frozen = 0;
        self.step(m, press, 1);
        if m.read(ADDR_FLUTE_TIMER) == 0 {
            self.step(m, press, 1);
        }
        for _ in 0..MAX_FREEZE_FRAMES {
            if m.read(ADDR_FLUTE_TIMER) == 0 {
                break;
            }
            self.step(m, 0, 1);
            if m.read(ADDR_FLUTE_TIMER) != 0 {
                frozen += 1;
            }
        }
        frozen
    }

    /// A whirlwind step after its first play: the plays that leave the game's index on `level` with the whirlwind out
    /// ([`crate::whirlwind::plays`], recomputed after each), each on the first free frame after the freeze; then
    /// nothing pressed until the whirlwind picks Link up (`WhirlwindTeleportingState` 1), goes by (a hit left him
    /// invincible or off the row), or a hit, room change or game over cuts it short. Returns that interrupt and the
    /// frozen frames. In the water on a dock's row (round 36's dock warp, docs/routes/d3first.md "The wrong warps",
    /// `on_land` false) each play faces N for a step up or W for a step down (the water blocks both: the one-frame
    /// turn moves him not; S and E would). On land (round 40's whirlwind macro) a play Link's facing makes needs no
    /// turn, and a turn is E for a step up or W for a step down (along the whirlwind's row).
    fn run_warp<N: Nes>(&mut self, m: &mut Machine<N>, level: u8, on_land: bool) -> (Option<Interrupt>, u32) {
        use crate::whirlwind::{FACING_UP, LEVEL_INDEX, OBJ_WHIRLWIND, SUMMONED, TELEPORTING, plays};
        let mut frozen = 0;
        let row = m.read(OBJ_Y);
        for _ in 1..MAX_DOCK_PLAYS {
            let summoned = m.read(SUMMONED as usize) != 0;
            let Some((n, facings)) = plays(m.read(LEVEL_INDEX as usize), m.read(ADDR_TRIFORCE), summoned, level) else {
                break;
            };
            if n == 0 || m.read(OBJ_Y) != row {
                break;
            }
            let facing = m.read(ADDR_LINK_DIRECTION);
            let face = match (on_land, facings & FACING_UP != 0) {
                (true, _) if facings & facing != 0 => None,
                (true, true) => Some(Direction::E),
                (false, true) => Some(Direction::N),
                (_, false) => Some(Direction::W),
            };
            if let Some(face) = face
                && facing != face.value()
            {
                self.step(m, direction_buttons(face), 1);
            }
            frozen += self.play_recorder(m, buttons::B);
        }
        let mut before = FrameWatch::new(m.ram(), self.ganon_unseen);
        let start_near = before.near;
        for _ in 0..MAX_DOCK_WAIT_FRAMES {
            let whirlwind = (1..=0x0B).any(|slot| m.read(OBJ_ID + slot) == OBJ_WHIRLWIND);
            if m.read(TELEPORTING as usize) != 0 || !whirlwind {
                break;
            }
            self.step(m, 0, 1);
            let after = FrameWatch::new(m.ram(), self.ganon_unseen);
            match detect_interrupt(&before, &after, start_near) {
                Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) => return (Some(i), frozen),
                _ if SCROLLING_MODES.contains(&after.mode) => return (Some(Interrupt::Transition), frozen),
                _ => {}
            }
            before = after;
        }
        (None, frozen)
    }

    /// Selects B item `slot` on the item sub-screen ([`crate::submenu`]): START, the scroll in, one step per frame
    /// toward the slot the shorter way (alternating the direction and the direction with Up, so every frame is a new
    /// input), START on the frame that reaches it, the scroll out. Returns the frames played, all of them with the
    /// game paused; the sub-screen is closed (`SubmenuState` 0, back in play) when it returns.
    fn select_item<N: Nes>(&mut self, m: &mut Machine<N>, slot: u8) -> u32 {
        let start = m.frame;
        let active = submenu::active_state(m.read(ADDR_LEVEL));
        self.step(m, buttons::START, 1);
        // A lag frame reads no input: all game logic runs in the NMI, and a frame that runs past the next vertical
        // blank loses that NMI (asm:Nmi_Isr: no controller read, no FrameCounter step). A one-frame Start can go
        // unread, as the attacks' press can (`run_attack` holds it a second frame). Round 40: with the closing frame
        // gone a BOOMERANG's Start in Manhandla's room fell on one (traced: FrameCounter $15 unchanged over the
        // Start frame, mode 5 updating, no scroll; the second Start was read and opened the sub-screen).
        if m.read(submenu::ADDR_SUBMENU_STATE) == 0 {
            self.step(m, buttons::START, 1);
        }
        if m.read(submenu::ADDR_SUBMENU_STATE) != 0 {
            for _ in 0..submenu::MAX_OPEN_FRAMES {
                if m.read(submenu::ADDR_SUBMENU_STATE) == active {
                    break;
                }
                self.step(m, 0, 1);
            }
            let peek = |m: &Machine<N>| {
                let ram = *m.ram();
                move |addr: u16| ram[addr as usize]
            };
            for _ in 0..submenu::MAX_SELECT_FRAMES {
                if m.read(submenu::ADDR_SUBMENU_STATE) != active {
                    break;
                }
                let selected = m.read(submenu::ADDR_SELECTED_ITEM);
                let inventory = peek(m);
                let Some((dir, _)) = (selected != slot).then(|| submenu::way(inventory, selected, slot)).flatten() else {
                    self.step(m, buttons::START, 1);
                    break;
                };
                let input = if m.read(submenu::ADDR_SEARCH_DIR) == dir { dir | submenu::SEARCH_UP } else { dir };
                let mut pad = if dir == submenu::SEARCH_RIGHT { buttons::RIGHT } else { buttons::LEFT };
                if input & submenu::SEARCH_UP != 0 {
                    pad |= buttons::UP;
                }
                if submenu::search(inventory, selected, dir) == slot {
                    pad |= buttons::START;
                }
                self.step(m, pad, 1);
            }
            for _ in 0..submenu::MAX_CLOSE_FRAMES {
                if m.read(submenu::ADDR_SUBMENU_STATE) == 0 {
                    break;
                }
                self.step(m, 0, 1);
            }
        }
        (m.frame - start) as u32
    }

    /// Steps (no buttons) through scrolls, cave entries, stuns, the boomerang's catch pose and level transitions until
    /// Link is controllable. Returns whether it stepped any frame but the catch pose's (a transition, a stun, a halt).
    fn skip_uncontrollable<N: Nes>(
        &mut self,
        m: &mut Machine<N>,
        start_location: Option<(u8, u8, bool)>,
        capture: &mut dyn FnMut(&Machine<N>, &Self) -> S,
    ) -> Result<bool, ZeldaError> {
        let mut controllable = false;
        let (mut halted, mut transition) = (false, false);
        for _ in 0..MAX_UNCONTROLLABLE_FRAMES {
            let mode = m.read(ADDR_MODE);
            if is_game_over_mode(mode) {
                return Ok(transition);
            }
            if mode == MODE_CAVE && !self.was_in_cave {
                // The cave's init is played out frame by frame, then `CAVE_COOLDOWN` from its end.
                if m.read(ADDR_IS_UPDATING_MODE) == 0 {
                    self.step(m, 0, 1);
                } else {
                    self.step(m, 0, CAVE_COOLDOWN);
                    self.was_in_cave = true;
                }
                transition = true;
                continue;
            }
            let status = m.read(ADDR_LINK_STATUS);
            // The shortcut cave (mode `$C`, the rocks' stairs): its init lays it out and walks Link in, as a cave's
            // (asm:ModeCShortcut_Init_JumpTable), before play resumes (`IsUpdatingMode`). Only with the rocks' switch
            // (`rock_pushes`, a route's own): without it this loop is what it was.
            let shortcut_entry =
                self.rock_pushes && mode == crate::rocks::MODE_SHORTCUT && m.read(ADDR_IS_UPDATING_MODE) == 0;
            let other = held_out(m.ram(), start_location) || shortcut_entry || (halted && halts_next_frame(m));
            if other || status & 0xF0 == CATCH_POSE {
                if self.capture_pre_entry && is_pre_entry(|a| m.read(a as usize)) {
                    self.last_pre_entry = Some(capture(m, self));
                }
                halted = status & STUN_FLAG != 0;
                transition |= other;
                // Up on the opening's lead-in: Ganon's scene lets Link walk on one of its frames (`idle_pad`).
                let pad = self.idle_pad(m);
                self.step(m, pad, 1);
                continue;
            }
            controllable = true;
            break;
        }
        if !controllable {
            return Err(ZeldaError::LinkNeverControllable {
                mode: m.read(ADDR_MODE),
            });
        }
        self.was_in_cave = m.read(ADDR_MODE) == MODE_CAVE;
        Ok(transition)
    }
}

/// Link, free now after a halt, is halted again on the next frame (one emulated look-ahead frame, undone). Ganon's
/// entrance lets go of him for a single frame in the middle of its scene (asm:Ganon_Init's halt, `$40` to 0 and back:
/// Noops52, Nov 27, every MOVE decided on that frame moved nothing): control is taken only where it holds.
fn halts_next_frame<N: Nes>(m: &mut Machine<N>) -> bool {
    let (saved, rendered) = (m.nes.snapshot(), m.nes.rendered());
    m.nes.run_frame(0, false);
    let halted = m.read(ADDR_LINK_STATUS) & STUN_FLAG != 0;
    m.nes.restore_keeping_frame(&saved, rendered);
    halted
}

/// What keeps Link out of control on this frame for the executor's wait (`skip_uncontrollable`), besides a cave's
/// init, game over, the catch pose and Ganon's one-frame lapse: a scroll or a transition mode, a cellar's entry, a
/// stun, a level transition from `start_location` (the action's room: (level, room, in a cave)). Reward play's steps
/// (`crate::by_hand`) wait on the same test.
pub(crate) fn held_out(ram: &[u8; 0x800], start_location: Option<(u8, u8, bool)>) -> bool {
    SCROLLING_MODES.contains(&ram[ADDR_MODE])
        || is_cellar_entry(ram)
        || ram[ADDR_LINK_STATUS] & STUN_FLAG != 0
        || is_level_transition(ram, start_location)
}

/// Mode 9 still entering its cellar: the cellar is laid out over the room above's tiles and Link walks down its
/// ladder (asm:Mode9Cellar_Init_Sub8_EnterCellar / asm:Mode9Cellar_Init_Sub9_WalkIn) until IsUpdatingMode turns on.
fn is_cellar_entry(ram: &[u8; 0x800]) -> bool {
    ram[ADDR_MODE] == MODE_UNDERGROUND && ram[ADDR_IS_UPDATING_MODE] == 0
}

fn is_level_transition(ram: &[u8; 0x800], start_location: Option<(u8, u8, bool)>) -> bool {
    let Some((level, location, in_cave)) = start_location else {
        return false;
    };
    let now_in_cave = ram[ADDR_MODE] == MODE_CAVE;
    if in_cave || now_in_cave {
        return false;
    }
    level != ram[ADDR_LEVEL] && location == ram[ADDR_LOCATION]
}

#[cfg(test)]
pub(crate) mod tests {
    //! The scripted-shield executor tests of tests/test_core.py, on a scripted `Nes` double, plus interrupt
    //! precedence and option edge cases on RAM scripts.
    use super::*;
    use crate::blocks::tests::{parry_frame, shield_ram};
    use crate::enums::enemy;
    use crate::game_map::GameMap;
    use std::sync::{Arc, Mutex};

    /// Deterministic RAM frames: Link stunned before `stunned_until`, a shield parry on frame `collision`.
    struct Scripted {
        ram: [u8; 0x800],
        prg: [u8; 0x2000],
        frame: u64,
        collision: u64,
        stunned_until: u64,
        buttons: Vec<u8>,
    }

    impl Nes for Scripted {
        type State = ([u8; 0x800], u64);

        fn run_frame(&mut self, buttons: u8, _render: bool) {
            self.buttons.push(buttons);
            self.frame += 1;
            self.ram[0xAC] = if self.frame < self.stunned_until {
                0x40
            } else {
                0
            };
            if self.frame == self.collision {
                parry_frame(&mut self.ram, 0x5C);
            }
        }

        fn ram(&self) -> &[u8; 0x800] {
            &self.ram
        }

        fn prg_ram(&self) -> &[u8; 0x2000] {
            &self.prg
        }

        fn poke(&mut self, addr: u16, value: u8) {
            self.ram[addr as usize] = value;
        }

        fn snapshot(&self) -> Self::State {
            (self.ram, self.frame)
        }

        fn restore(&mut self, state: &Self::State) {
            (self.ram, self.frame) = *state;
        }

        fn poke_state(state: &mut Self::State, addr: u16, value: u8) {
            state.0[addr as usize] = value;
        }
    }

    fn machine(collision: u64, stunned_until: u64) -> Machine<Scripted> {
        Machine::new(Scripted {
            ram: shield_ram(0x5C),
            prg: [0; 0x2000],
            frame: 0,
            collision,
            stunned_until,
            buttons: Vec::new(),
        })
    }

    fn run(m: &mut Machine<Scripted>, action: &str) -> OptionResult {
        let view = GameView::new(&m.ram_image(), m.frame, false, Arc::new(GameMap::builtin()));
        let mut executor: Executor<()> = Executor::default();
        executor
            .execute(m, &Action::parse(action).unwrap(), &view, &mut |_, _| ())
            .unwrap()
    }

    #[test]
    fn executor_counts_every_collision_without_interrupting_or_replacing_callback() {
        for duration in [4u32, 16] {
            let mut m = machine(2, 0);
            let observed = Arc::new(Mutex::new(Vec::new()));
            let sink = observed.clone();
            m.sink = Some(Box::new(move |n: &Scripted| {
                sink.lock().unwrap().push(n.frame)
            }));
            let result = run(&mut m, &format!("WAIT {duration}"));
            assert_eq!(
                (result.frames, result.control_frames, result.interrupt),
                (duration + 1, duration, None)
            );
            assert_eq!(result.blocks(), 1);
            assert_eq!(result.projectile_blocks[0].frame, 2);
            assert_eq!(
                *observed.lock().unwrap(),
                (1..=duration as u64 + 1).collect::<Vec<_>>()
            );
            assert!(m.sink.is_some());
            assert_eq!(m.nes.buttons, vec![0; result.frames as usize]);
        }
    }

    /// Schema 4: a WAIT toward another way than Link faces (E in this RAM) presses it on its first frame alone, then
    /// nothing for its duration, then the closing frame; toward his facing, or a plain WAIT, nothing at all. WAIT 0
    /// is the turning frame and the closing one (or the closing one alone).
    #[test]
    fn a_wait_presses_its_direction_one_frame_then_nothing() {
        for (action, pressed) in [
            ("WAIT N 0", vec![buttons::UP, 0]),
            ("WAIT N 4", vec![buttons::UP, 0, 0, 0, 0, 0]),
            ("WAIT W 16", [vec![buttons::LEFT], vec![0; 17]].concat()),
            ("WAIT E 0", vec![0]),
            ("WAIT 0", vec![0]),
            ("WAIT E 4", vec![0; 5]),
        ] {
            let mut m = machine(0, 0);
            let result = run(&mut m, action);
            assert_eq!((result.interrupt, result.frames as usize), (None, pressed.len()), "{action}");
            assert_eq!(result.control_frames as usize, pressed.len() - 1, "{action}: all but the closing frame");
            assert_eq!(m.nes.buttons, pressed, "{action}");
        }
    }

    #[test]
    fn executor_counts_blocks_in_attack_settling_and_uncontrollable_frames() {
        // The script never starts the sword (Link's state stays 0): the press is held a second frame, as on a lag
        // frame. Link already faces E in this RAM, so A goes alone (no turn to press).
        let mut m = machine(3, 0);
        let result = run(&mut m, "SWORD E");
        assert_eq!(
            (result.control_frames, result.frames, result.blocks()),
            (3, 4, 1)
        );
        assert_eq!(m.nes.buttons, vec![buttons::A, buttons::A, 0, 0]);

        let mut m = machine(6, 6);
        let result = run(&mut m, "WAIT 4");
        assert_eq!(
            (result.control_frames, result.frames, result.blocks()),
            (4, 7, 1)
        );
        assert_eq!(result.projectile_blocks[0].frame, 6);
    }

    // --- interrupt detection and option edge cases ---

    /// A playable dungeon frame: Link at (120, 140), full 3 hearts, nothing else.
    pub(crate) fn playable() -> [u8; 0x800] {
        let mut ram = [0u8; 0x800];
        (ram[ADDR_LEVEL], ram[ADDR_MODE], ram[ADDR_LOCATION]) = (1, MODE_GAMEPLAY, 0x44);
        (ram[ADDR_LINK_X], ram[ADDR_LINK_Y]) = (120, 140);
        (ram[ADDR_HEARTS], ram[ADDR_PARTIAL_HEARTS]) = (0x22, 0xFF);
        ram
    }

    fn interrupt(before: &[u8; 0x800], after: &[u8; 0x800]) -> Option<Interrupt> {
        let b = FrameWatch::new(before, false);
        detect_interrupt(&b, &FrameWatch::new(after, false), b.near)
    }

    /// Places object `slot` with `id` at (x, y).
    pub(crate) fn object(ram: &mut [u8; 0x800], slot: usize, id: u8, x: u8, y: u8) {
        (ram[OBJ_ID + slot], ram[OBJ_X + slot], ram[OBJ_Y + slot]) = (id, x, y);
    }

    #[test]
    fn interrupts_follow_detection_precedence() {
        let before = playable();
        // Every change at once, then peel the highest-priority one off each time.
        let mut after = playable();
        after[ADDR_MODE] = MODE_DYING;
        after[ADDR_LOCATION] = 0x45;
        after[ADDR_HEARTS] = 0x21;
        object(&mut after, 3, enemy::STALFOS, 120, 150);
        after[INVENTORY.0 + 1] = 1;
        after[ADDR_OPENED_DOORS] = 1;
        let expected = [
            (Interrupt::GameOver, ADDR_MODE),
            (Interrupt::Transition, ADDR_LOCATION),
            (Interrupt::Damage, ADDR_HEARTS),
            (Interrupt::Spawn, OBJ_ID + 3),
            (Interrupt::Item, INVENTORY.0 + 1),
            (Interrupt::Door, ADDR_OPENED_DOORS),
        ];
        for (want, addr) in expected {
            assert_eq!(interrupt(&before, &after), Some(want));
            after[addr] = before[addr];
        }
        assert_eq!(interrupt(&before, &after), None);
    }

    #[test]
    fn health_and_container_changes() {
        let before = playable();
        let mut after = playable();
        after[ADDR_PARTIAL_HEARTS] = 0x7F;
        assert_eq!(interrupt(&before, &after), Some(Interrupt::Damage));
        let mut after = playable();
        after[ADDR_HEARTS] = 0x12; // one container less, same filled hearts
        assert_eq!(interrupt(&before, &after), Some(Interrupt::Damage));
        let mut hurt = playable();
        hurt[ADDR_HEARTS] = 0x21;
        assert_eq!(interrupt(&hurt, &before), Some(Interrupt::Item), "healed");
        let mut after = playable();
        after[ADDR_HEARTS] = 0x32; // a new heart container
        assert_eq!(interrupt(&before, &after), Some(Interrupt::Item));
        let mut after = playable();
        after[ADDR_TREASURE_FLAG] = 0xFF;
        assert_eq!(
            interrupt(&before, &after),
            Some(Interrupt::Item),
            "treasure taken"
        );
    }

    /// A playable frame with `rupees` held and `to_add` still to count in.
    fn purse(rupees: u8, to_add: u8) -> [u8; 0x800] {
        let mut ram = playable();
        (ram[ADDR_RUPEES], ram[ADDR_RUPEES_TO_ADD]) = (rupees, to_add);
        ram
    }

    /// Inspect817: a rupee taken is an item, the count's ticks (asm:Inv_ChangeRupees) are not.
    #[test]
    fn a_rupee_taken_is_an_item_and_its_count_is_not() {
        assert_eq!(interrupt(&purse(10, 0), &purse(10, 5)), Some(Interrupt::Item), "five rupees taken");
        assert_eq!(interrupt(&purse(10, 5), &purse(11, 4)), None, "one counted in");
        assert_eq!(interrupt(&purse(10, 0), &purse(9, 0)), None, "one of a debt counted off");
        assert_eq!(interrupt(&purse(10, 5), &purse(11, 5)), Some(Interrupt::Item), "one taken as one is counted in");
        assert_eq!(interrupt(&purse(0xFF, 5), &purse(0xFF, 0)), None, "the rest of a gain dropped at 255");
    }

    /// Inspect817: a MOVE through the count of 0x0f's 100 rupees (one each even frame) plays its whole duration.
    #[test]
    fn a_move_plays_through_the_rupee_count() {
        let mut ram = purse(80, 100);
        ram[0x34A] = 0xFF; // every tile walkable
        let mut m = scripted(ram, |frame, ram| {
            ram[ADDR_LINK_X] -= 1;
            if frame % 2 == 0 {
                ram[ADDR_RUPEES_TO_ADD] -= 1;
                ram[ADDR_RUPEES] += 1;
            }
        });
        let result = execute(&mut m, "MOVE W 16").unwrap();
        assert_eq!((result.interrupt, result.frames), (None, 16));
        assert_eq!((m.nes.ram[ADDR_RUPEES], m.nes.ram[ADDR_RUPEES_TO_ADD]), (88, 92));
    }

    #[test]
    fn spawns_count_threats_only() {
        let before = playable();
        // Items, tile objects, people (the cave old men), the standing fire and the invisible boulder generator.
        for id in [0x40, 0x60, 0x63, 0x64, 0x68, 0x6A, 0x6B, 0x6C, 0x1F, 0x2F] {
            let mut after = playable();
            object(&mut after, 2, id, 20, 20);
            assert_eq!(interrupt(&before, &after), None, "{id:#x}");
        }
        let mut after = playable();
        object(&mut after, 2, 0x53, 20, 20); // an octorok rock
        assert_eq!(interrupt(&before, &after), Some(Interrupt::Spawn));
        // A slot that empties is not a spawn.
        let mut with = playable();
        object(&mut with, 2, enemy::STALFOS, 20, 20);
        assert_eq!(interrupt(&with, &before), None);
    }

    #[test]
    fn enemy_near_fires_once_for_newly_close_spawned_threats() {
        let mut before = playable();
        object(&mut before, 4, enemy::STALFOS, 200, 200);
        let approach = |x: u8, y: u8, spawn_state: u8| {
            let mut ram = before;
            (ram[OBJ_X + 4], ram[OBJ_Y + 4]) = (x, y);
            ram[OBJ_SPAWN_STATE + 4] = spawn_state;
            ram
        };
        // Strictly inside the 24-pixel radius.
        assert_eq!(
            interrupt(&before, &approach(120 + 23, 140, 0)),
            Some(Interrupt::EnemyNear)
        );
        assert_eq!(interrupt(&before, &approach(120 + 24, 140, 0)), None);
        assert_eq!(
            interrupt(&before, &approach(120 + 16, 140 + 17, 0)),
            Some(Interrupt::EnemyNear)
        );
        assert_eq!(interrupt(&before, &approach(120 + 17, 140 + 17, 0)), None);
        // A monster still spawning doesn't count; a projectile ignores spawn state.
        assert_eq!(interrupt(&before, &approach(120, 140, 1)), None);
        let near = approach(120, 140, 0);
        // Already near at the option start: no interrupt when it stays near.
        let start = FrameWatch::new(&near, false);
        assert_eq!(
            detect_interrupt(&start, &FrameWatch::new(&near, false), start.near),
            None
        );
        // Near at the start, away, then back: still the same enemy, not a new approach.
        let away = FrameWatch::new(&before, false);
        assert_eq!(
            detect_interrupt(&away, &FrameWatch::new(&near, false), start.near),
            None
        );

        let mut shot = playable();
        object(&mut shot, 5, 0x53, 200, 200);
        let mut close = shot;
        (
            close[OBJ_X + 5],
            close[OBJ_Y + 5],
            close[OBJ_SPAWN_STATE + 5],
        ) = (125, 140, 3);
        assert_eq!(interrupt(&shot, &close), Some(Interrupt::EnemyNear));
    }

    /// `Executor::ganon_unseen` (GanonScout, Dec 8: the MASK arm's `obs.ganon_masked`): invisible Ganon coming close
    /// ends a walk `enemy-near` only without it; shown by a hit, he does with it too.
    #[test]
    fn invisible_ganon_is_near_only_where_his_place_is_shown() {
        const GANON_SCENE_PHASE: usize = 0x445;
        const OBJ_TIMER: usize = 0x28;
        let mut far = playable();
        object(&mut far, 1, crate::enums::enemy::GANON, 200, 200);
        far[GANON_SCENE_PHASE] = 2;
        let mut close = far;
        (close[OBJ_X + 1], close[OBJ_Y + 1]) = (120, 140);
        let near = |unseen: bool, after: &[u8; 0x800]| {
            let b = FrameWatch::new(&far, unseen);
            detect_interrupt(&b, &FrameWatch::new(after, unseen), b.near)
        };
        assert_eq!(near(false, &close), Some(Interrupt::EnemyNear));
        assert_eq!(near(true, &close), None);
        let mut shown = close;
        shown[OBJ_TIMER + 1] = 0x30;
        assert_eq!(near(true, &shown), Some(Interrupt::EnemyNear));
    }

    /// `Nes` double whose frames run a script over RAM.
    pub(crate) struct Script {
        pub(crate) ram: [u8; 0x800],
        prg: [u8; 0x2000],
        frame: u64,
        pub(crate) buttons: Vec<u8>,
        on_frame: fn(u64, &mut [u8; 0x800]),
    }

    impl Nes for Script {
        type State = ([u8; 0x800], u64);

        fn run_frame(&mut self, buttons: u8, _render: bool) {
            self.buttons.push(buttons);
            self.frame += 1;
            (self.on_frame)(self.frame, &mut self.ram);
        }

        fn ram(&self) -> &[u8; 0x800] {
            &self.ram
        }

        fn prg_ram(&self) -> &[u8; 0x2000] {
            &self.prg
        }

        fn poke(&mut self, addr: u16, value: u8) {
            self.ram[addr as usize] = value;
        }

        fn snapshot(&self) -> Self::State {
            (self.ram, self.frame)
        }

        fn restore(&mut self, state: &Self::State) {
            (self.ram, self.frame) = *state;
        }

        fn poke_state(state: &mut Self::State, addr: u16, value: u8) {
            state.0[addr as usize] = value;
        }
    }

    pub(crate) fn scripted(
        ram: [u8; 0x800],
        on_frame: fn(u64, &mut [u8; 0x800]),
    ) -> Machine<Script> {
        Machine::new(Script {
            ram,
            prg: [0; 0x2000],
            frame: 0,
            buttons: Vec::new(),
            on_frame,
        })
    }

    fn execute(m: &mut Machine<Script>, action: &str) -> Result<OptionResult, ZeldaError> {
        let view = GameView::new(&m.ram_image(), m.frame, false, Arc::new(GameMap::builtin()));
        Executor::<()>::default().execute(m, &Action::parse(action).unwrap(), &view, &mut |_, _| ())
    }

    #[test]
    fn link_stunned_forever_is_an_error_after_the_frame_cap() {
        let mut m = scripted(playable(), |_, ram| ram[ADDR_LINK_STATUS] = STUN_FLAG);
        let err = Executor::<()>::default()
            .gain_control(&mut m, &mut |_, _| ())
            .unwrap_err();
        assert_eq!(
            err,
            ZeldaError::LinkNeverControllable {
                mode: MODE_GAMEPLAY
            }
        );
        assert_eq!(err.to_string(), "Link never became controllable (mode=5)");
        assert_eq!(m.frame, 1 + MAX_UNCONTROLLABLE_FRAMES as u64);
    }

    #[test]
    fn game_over_ends_the_option_without_skipping() {
        // Link dies on the third frame of a WAIT: the option stops there and never waits for control.
        let mut m = scripted(playable(), |frame, ram| {
            if frame >= 3 {
                ram[ADDR_MODE] = MODE_DYING;
                ram[ADDR_LINK_STATUS] = STUN_FLAG;
            }
        });
        let result = execute(&mut m, "WAIT 16").unwrap();
        assert_eq!(
            (result.interrupt, result.control_frames, result.frames),
            (Some(Interrupt::GameOver), 3, 3)
        );
        // An attack that ends in death returns once the animation wait is over.
        let mut m = scripted(playable(), |_, ram| ram[ADDR_MODE] = MODE_GAME_OVER);
        let result = execute(&mut m, "SWORD N").unwrap();
        assert_eq!(
            (result.interrupt, result.frames),
            (None, result.control_frames)
        );
    }

    #[test]
    fn attacks_press_buttons_and_write_nothing() {
        // (selected B item, facing, action, first frames pressed). The script's game never reacts, so a turn is
        // repeated until the plan's slack runs out and the B item is never pressed after it.
        let turn = vec![buttons::RIGHT; 1 + 1 + TURN_SLACK_FRAMES as usize];
        for (selected, facing, action, pressed) in [
            (0, 0, "BOOMERANG SW", vec![buttons::DOWN | buttons::LEFT | buttons::B]),
            (0, 8, "BOOMERANG NE", vec![buttons::UP | buttons::RIGHT | buttons::B]),
            (2, 2, "ARROW W", vec![buttons::B]),
            (1, 2, "BOMB E", turn),
            (7, 2, "SWORD S", vec![buttons::DOWN | buttons::A]),
            (7, 4, "SWORD S", vec![buttons::A]),
            // Not the selected B item: the sub-screen first, Start held a second frame when the first went unread
            // (this script never opens it, so nothing follows).
            (7, 2, "BOMB W", vec![buttons::START, buttons::START, 0]),
        ] {
            let mut ram = playable();
            ram[Var::SelectedItem.addr() as usize] = selected;
            ram[Var::LinkDirection.addr() as usize] = facing;
            let mut m = scripted(ram, |_, _| {});
            execute(&mut m, action).unwrap();
            assert_eq!(m.nes.ram, ram, "{action}: no memory written");
            assert_eq!(&m.nes.buttons[..pressed.len()], &pressed[..], "{action} facing {facing}");
        }
    }

    #[test]
    fn level_change_before_the_room_id_changes_is_still_a_transition() {
        // Between levels the level byte switches while $EB still holds the old room: not controllable yet.
        let mut m = scripted(playable(), |_, _| {});
        m.nes.ram[ADDR_LEVEL] = 2;
        assert!(is_level_transition(m.ram(), Some((1, 0x44, false))));
        assert!(!is_level_transition(m.ram(), Some((1, 0x45, false))));
        assert!(!is_level_transition(m.ram(), Some((1, 0x44, true))));
        assert!(!is_level_transition(m.ram(), None));
        m.nes.ram[ADDR_MODE] = MODE_CAVE;
        assert!(!is_level_transition(m.ram(), Some((1, 0x44, false))));
    }

    /// A cave entry as the game plays it (zelda-asm `mechanics.md` "Mode `$B` (cave)"): mode `$10` (the stairs) through
    /// frame 2, then the cave's init (mode `$B`, `IsUpdatingMode` 0) for its 37 frames, 3 to 39, then its update.
    fn cave_entry(frame: u64, ram: &mut [u8; 0x800]) {
        ram[ADDR_MODE] = if frame < 3 { MODE_CAVE_TRANSITION } else { MODE_CAVE };
        ram[ADDR_IS_UPDATING_MODE] = u8::from(frame >= 40);
    }

    /// CaveEntry (Dec 17): a load on the stairs (a chain's `--harvest` holds their last frame, as do the walked states),
    /// one in the middle of the cave's init and one on its last frame (the last pre-entry frame: `visit_index`'s and
    /// `replay_arrivals`' states) gain control on the same frame, the chain's: 60 frames after the cave mode's first,
    /// and one more. No state is captured in the cave's wait, and Link is in the cave after it.
    #[test]
    fn a_load_inside_the_cave_init_decides_where_a_load_before_it_does() {
        for (loaded, elapsed) in [(0, 64), (2, 62), (20, 44), (39, 25)] {
            let mut ram = playable();
            cave_entry(loaded, &mut ram);
            let mut m = scripted(ram, cave_entry);
            m.nes.frame = loaded;
            let mut executor = Executor::<()>::default();
            executor.capture_pre_entry = true;
            let mut in_cave_captures = 0;
            let frames = executor
                .gain_control(&mut m, &mut |m, _| in_cave_captures += u32::from(m.read(ADDR_MODE) == MODE_CAVE))
                .unwrap();
            assert_eq!((m.nes.frame, frames), (3 + 60 + 1, elapsed), "loaded after frame {loaded}");
            assert!(executor.was_in_cave && in_cave_captures == 0, "loaded after frame {loaded}");
            assert!(m.nes.buttons.iter().all(|&b| b == 0));
        }
    }

    /// The boomerang's catch on frame 2: Link's state `$20` after it, `$21` after frames 3-8, `$31` after frames 9-14
    /// (asm:Boomerang_UpdateSlowAndReturn, asm:Link_AdvanceItemUseState; zelda-asm/docs/items.md's trace). Link walks W a
    /// pixel a frame but in the pose (`$2x`; `$31` does not stop him, asm:Walker_Move@SetMovingDir).
    fn catch_on_frame_2(frame: u64, ram: &mut [u8; 0x800]) {
        ram[ADDR_LINK_STATUS] = match frame {
            2 => 0x20,
            3..=8 => 0x21,
            9..=14 => 0x31,
            _ => 0,
        };
        if !(3..=9).contains(&frame) {
            ram[ADDR_LINK_X] -= 1;
        }
    }

    /// Noops52 (Nov 27): the catch pose's frames don't count toward a MOVE or a WAIT, which go on through them (a MOVE
    /// holding its direction), and no decision comes inside the pose. The next decision comes in its `$31` tail
    /// (FableNoops, Nov 28: six frames, where the mask now offers the attacks).
    #[test]
    fn the_boomerang_catch_pose_is_waited_out_inside_the_action() {
        let mut ram = playable();
        ram[0x34A] = 0xFF; // every tile walkable
        let mut m = scripted(ram, catch_on_frame_2);
        let result = execute(&mut m, "MOVE W 4").unwrap();
        assert_eq!((result.interrupt, result.frames), (None, 4 + 7), "4 walked frames and the 7 of the pose");
        assert_eq!(m.nes.buttons, vec![buttons::LEFT; 11], "the direction held through the pose");
        assert_eq!(m.nes.ram[ADDR_LINK_STATUS], 0x31);

        let mut m = scripted(ram, catch_on_frame_2);
        let result = execute(&mut m, "WAIT 4").unwrap();
        assert_eq!((result.control_frames, result.frames), (4 + 7, 4 + 7 + 1));
        assert_eq!(m.nes.ram[ADDR_LINK_STATUS], 0x31);

        // Caught on a WAIT's closing frame (frame 5): the pose is skipped after it, 7 frames.
        let mut m = scripted(ram, |frame, ram| {
            ram[ADDR_LINK_STATUS] = match frame {
                5 => 0x20,
                6..=11 => 0x21,
                12..=17 => 0x31,
                _ => 0,
            }
        });
        let result = execute(&mut m, "WAIT 4").unwrap();
        assert_eq!((result.control_frames, result.frames), (4, 4 + 1 + 7));
        assert_eq!(m.nes.ram[ADDR_LINK_STATUS], 0x31);
    }

    /// A shove: `ObjShoveDir` `$82` (W, first frame), validated on frame 1, 4 pixels on frames 2-9, cleared on frame
    /// 10 (asm:Shove_Update, asm:Shove_MovePixels, asm:Shove_Reset).
    fn shoved_west(frame: u64, ram: &mut [u8; 0x800]) {
        match frame {
            1 => ram[ADDR_LINK_SHOVE_DIR] = 0x02,
            2..=9 => ram[ADDR_LINK_X] -= 4,
            10 => ram[ADDR_LINK_SHOVE_DIR] = 0,
            _ => ram[ADDR_LINK_X] -= 1,
        }
    }

    /// Noops52 (Nov 27): a MOVE decided in a shove plays the shove and ends on its last frame, whatever its duration,
    /// with no closing frame: the next decision is Link's first free frame, where he landed.
    #[test]
    fn a_move_decided_in_a_shove_ends_with_it() {
        for action in ["MOVE W 16", "MOVE W 4", "WAIT 16", "WAIT N 0"] {
            let mut ram = playable();
            ram[ADDR_LINK_SHOVE_DIR] = 0x82;
            let mut m = scripted(ram, shoved_west);
            let result = execute(&mut m, action).unwrap();
            assert_eq!((result.interrupt, result.frames), (None, 10), "{action}");
            assert_eq!((m.nes.ram[ADDR_LINK_X], m.nes.ram[ADDR_LINK_SHOVE_DIR]), (120 - 32, 0), "{action}");
            assert_eq!(m.nes.buttons, vec![0; 10], "{action}: nothing pressed in the shove");
        }
    }

    /// The catch on frame 2 and a Stalfos appearing next to Link on frame 4 (the MOVE ends `spawn` in the pose).
    fn catch_then_a_monster_near(frame: u64, ram: &mut [u8; 0x800]) {
        catch_on_frame_2(frame, ram);
        if frame == 4 {
            object(ram, 3, enemy::STALFOS, 120, 150);
        }
    }

    /// Review46 (D2): a MOVE cut short in the catch pose waits the pose out and keeps no closing frame after it (only a
    /// transition, a stun or a halt does): its last frame is Link's `$31`, already free.
    #[test]
    fn a_move_cut_in_the_pose_keeps_no_closing_frame() {
        let mut ram = playable();
        ram[0x34A] = 0xFF;
        let mut m = scripted(ram, catch_then_a_monster_near);
        let result = execute(&mut m, "MOVE W 16").unwrap();
        assert_eq!((result.interrupt, result.control_frames, result.frames), (Some(Interrupt::Spawn), 4, 9));
        assert_eq!(m.nes.ram[ADDR_LINK_STATUS], 0x31);
    }

    /// Ganon's entrance (asm:Ganon_Init's halt): Link halted, free for a single frame (11), halted again to frame 20.
    fn halt_lapses_once(frame: u64, ram: &mut [u8; 0x800]) {
        ram[ADDR_LINK_STATUS] = if frame < 11 || (12..=20).contains(&frame) { STUN_FLAG } else { 0 };
    }

    /// Noops52 (Nov 27): control is taken where it holds, not on a halt's one-frame lapse.
    #[test]
    fn a_one_frame_lapse_of_a_halt_is_no_control() {
        let mut m = scripted(playable(), halt_lapses_once);
        Executor::<()>::default().gain_control(&mut m, &mut |_, _| ()).unwrap();
        assert_eq!(m.frame, 22, "control on frame 21, one frame more");
        // A halt that ends for good costs no frame more than before.
        let mut m = scripted(playable(), |frame, ram| ram[ADDR_LINK_STATUS] = if frame < 11 { STUN_FLAG } else { 0 });
        Executor::<()>::default().gain_control(&mut m, &mut |_, _| ()).unwrap();
        assert_eq!(m.frame, 12);
    }
}
