//! Steps played by hand (reward play, `docs/reward-play.md` §4): a person's frames cut into the steps the executor
//! would have cut an action into, each read as the nearest action of the vocabulary, with the [`OptionResult`] its
//! frames make, so `Session::close_played` builds the step's `Change` as an action's is built.
//!
//! The cuts are made before each frame plays, from the buttons about to be pressed and the RAM as the last frame left
//! it, with the executor's own tests: [`crate::executor::detect_interrupt`] from the step's starting "near" set, two
//! still frames of a walk ([`Interrupt::Wall`]), a shove's end, the end of the weapon's animation (and the recorder's
//! freeze), and Link's wait for control ([`crate::executor::held_out`]). MOVE closes at 32 frames walked, WAIT at 16
//! still frames and its closing frame; every step but a MOVE (and a MOVE or shove that ended in a transition) takes
//! the executor's closing frame.

use crate::actions::{Action, DURATIONS, WAIT_DURATIONS, shove_move};
use crate::blocks::{ProjectileBlock, ShieldWatch};
use crate::enums::{ActionKind, Direction};
use crate::executor::{
    ADDR_IS_UPDATING_MODE, ADDR_LINK_DIRECTION, ADDR_LINK_SHOVE_DIR, ADDR_LINK_STATUS, ADDR_MODE, ADDR_SWORD_ANIMATION,
    CATCH_POSE, FrameWatch, Interrupt, MAX_POSE_FRAMES, MAX_SHOVE_FRAMES, MODE_CAVE, OptionResult, SCROLLING_MODES,
    buttons, detect_interrupt, held_out, is_game_over_mode,
};
use crate::game::GameView;
use crate::split::{SHOT_FRAME, SplitPlay, swing_frame};

/// MOVE's longest length: a hold is cut into steps of at most this many frames walked.
pub const MAX_MOVE: u32 = 32;
/// A direction other than Link's facing held this long or less, then released to nothing, is a turn (WAIT toward
/// it), not a walk.
pub const TURN_FRAMES: u32 = 2;
/// A direction other than Link's facing held this long or less just before a new A or B press is the attack's turn,
/// part of its step.
pub const ATTACK_TURN_FRAMES: u32 = 3;
/// Still frames a WAIT closes at: its longest length (16) and the closing frame.
const MAX_WAIT_STILL: u32 = WAIT_DURATIONS[3] as u32 + 1;
/// Frames a step may run before it is closed whatever it waits for (a stuck pose, a frozen game).
const MAX_STEP_FRAMES: u32 = 4000;
/// Frames after an A or B press in which the attack must have started (the executor holds a press a second frame when
/// the first started nothing).
const PRESS_FRAMES: u32 = 2;
const ADDR_FLUTE_TIMER: usize = 0x3C;
const ADDR_SELECTED_ITEM: usize = crate::submenu::ADDR_SELECTED_ITEM;
const ADDR_SUBMENU_STATE: usize = crate::submenu::ADDR_SUBMENU_STATE;
const ADDR_PAUSE_STATE: usize = 0xE0;
const ADDR_LINK_X: usize = 0x70;
const ADDR_LINK_Y: usize = 0x84;
const ADDR_LEVEL: usize = 0x10;
const ADDR_LOCATION: usize = 0xEB;
const ATTACKS: u8 = buttons::A | buttons::B;
const NEW_PRESSES: u8 = buttons::A | buttons::B | buttons::START | buttons::SELECT;
const DIRECTIONS: u8 = buttons::UP | buttons::DOWN | buttons::LEFT | buttons::RIGHT;

/// The game modes Link plays in (a room, a cellar, a cave, the shortcut cave; `crate::submenu::can_open`'s).
pub fn in_play(ram: &[u8; 0x800]) -> bool {
    matches!(ram[ADDR_MODE], 5 | 9 | 0x0B | 0x0C)
}

/// Link takes input on the next frame: in play, out of the executor's waits before a decision (a scroll, a cellar's
/// or a cave's entry, a stun, the catch pose, game over) and the item screen and the pause closed. Not covered: the
/// cave's cooldown after its entry (`executor::CAVE_COOLDOWN`, frames the executor idles) and Ganon's one-frame lapse.
pub fn controllable(ram: &[u8; 0x800]) -> bool {
    in_play(ram)
        && !held_out(ram, None)
        && ram[ADDR_LINK_STATUS] & 0xF0 != CATCH_POSE
        && !(ram[ADDR_MODE] == MODE_CAVE && ram[ADDR_IS_UPDATING_MODE] == 0)
        && ram[ADDR_SUBMENU_STATE] == 0
        && ram[ADDR_PAUSE_STATE] == 0
}

fn location(ram: &[u8; 0x800]) -> (u8, u8, bool) {
    (ram[ADDR_LEVEL], ram[ADDR_LOCATION], ram[ADDR_MODE] == MODE_CAVE)
}

/// The cardinal a controller byte holds (None: none, or more than one).
pub fn held_direction(pad: u8) -> Option<Direction> {
    match pad & DIRECTIONS {
        buttons::UP => Some(Direction::N),
        buttons::DOWN => Some(Direction::S),
        buttons::LEFT => Some(Direction::W),
        buttons::RIGHT => Some(Direction::E),
        _ => None,
    }
}

/// The diagonal a controller byte holds (the boomerang's), None otherwise.
fn held_diagonal(pad: u8) -> Option<Direction> {
    let d = pad & DIRECTIONS;
    let v = |b: u8, dir: Direction| if d & b != 0 { dir.value() } else { 0 };
    let value = v(buttons::UP, Direction::N)
        | v(buttons::DOWN, Direction::S)
        | v(buttons::LEFT, Direction::W)
        | v(buttons::RIGHT, Direction::E);
    Direction::from_value(value).filter(|dir| !dir.is_cardinal() && *dir != Direction::None)
}

/// The duration of `durations` nearest `frames` (ties: the shorter).
pub fn nearest(durations: [u8; 4], frames: u32) -> u8 {
    durations.into_iter().min_by_key(|&d| (i64::from(d) - i64::from(frames)).abs()).expect("four durations")
}

/// The shortest duration of `durations` at least `frames` (else the longest): the action an interrupt cut at
/// `frames` plays the same frames as.
pub fn covering(durations: [u8; 4], frames: u32) -> u8 {
    durations.into_iter().find(|&d| u32::from(d) >= frames).unwrap_or(durations[3])
}

/// The B item kind of a selected slot (`crate::submenu::slot`'s inverse).
fn b_kind(slot: u8) -> Option<ActionKind> {
    ActionKind::ALL.into_iter().find(|&k| crate::submenu::slot(k) == Some(slot))
}

/// What a step was read from: how the frames compare with the action they are read as.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// Frames the step played (its menu frames included).
    pub frames: u32,
    /// MOVE: frames walked (shove and catch-pose frames left out, as the executor counts them).
    pub walked: u32,
    /// WAIT: frames with nothing (or the leaning direction) pressed after the turn, the closing frame included.
    pub still: u32,
    /// Notes on the reading (`diagonal held`, `leaning`, `turned off-axis`, `press started nothing`, ...).
    pub notes: Vec<&'static str>,
}

/// A step played by hand, closed: the action it is read as, its option, its inputs and the reading.
#[derive(Clone, Debug)]
pub struct Played {
    pub action: Action,
    pub result: OptionResult,
    pub inputs: Vec<[u8; 2]>,
    pub reading: Reading,
    /// The step ended in game over.
    pub game_over: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    /// A direction (the held bits) walked.
    Move(u8),
    /// Nothing pressed, after a turn toward `turn` if any.
    Wait(Option<Direction>),
    /// A direction held into what Link can't walk into (the network's nearest: WAIT that way).
    Lean(Direction),
    /// A step opened in Link's knockback (the executor's `run_shove`: the mask's one MOVE, ended by the shove).
    Shove(Action),
    /// A or B pressed (`b`: B, `slot` the B item selected at the press: the game moves the selection off an emptied
    /// slot, so it is read there); `started` once the weapon or item is out, `ended` once its animation is over.
    Attack { b: bool, slot: u8, started: bool, ended: bool, press_frames: u32 },
}

/// After the step's own frames: waiting for control, then the closing frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tail {
    Open,
    /// The step's own part ended (an interrupt, the animation's end): frames until Link is controllable join it.
    Waiting { closing: bool },
    /// Controllable again: the next frame is the executor's closing frame.
    Closing,
    Done,
}

#[derive(Clone, Debug)]
struct Open {
    class: Class,
    inputs: Vec<[u8; 2]>,
    location: (u8, u8, bool),
    ganon_unseen: bool,
    /// Link's facing when the step opened.
    facing0: Direction,
    before: FrameWatch,
    start_near: u16,
    shield: Option<ShieldWatch>,
    blocks: Vec<ProjectileBlock>,
    interrupt: Option<Interrupt>,
    control_frames: Option<u32>,
    menu_frames: u32,
    walked: u32,
    shoved: u32,
    posed: u32,
    stalled: u32,
    still: u32,
    pushing: bool,
    /// The frame about to play starts in the boomerang's catch pose: no frame of the action's own count.
    posing: bool,
    transition: bool,
    tail: Tail,
    /// The attack's facing after its press, the split's way and turn, a turn off the press's axis.
    facing: Option<Direction>,
    split: Option<SplitPlay>,
    split_to: Option<Direction>,
    off_axis: bool,
    /// The split's way was pressed during the swing (by swing frame 12): the split, even where the turn never
    /// landed (a lag frame ate it: the executor's `SplitPlay` with no turn).
    split_pressed: bool,
    /// A soft interrupt (a monster near, a spawn, an item, a door) on a turn's first frames, held back while the turn
    /// may still be an attack's (whose turn only a hit, a room change or game over cuts: `run_attack`).
    deferred: Option<(Interrupt, u32)>,
    /// Frames of a second direction rolled in on the way to another (W, W+N, N): kept in the walk they leave.
    rolled: u32,
    start_xy: (u8, u8),
    last_xy: (u8, u8),
    notes: Vec<&'static str>,
}

/// Cuts a person's frames into steps (module doc). Per frame: [`Segmenter::close_before`] (the open step, if this
/// frame doesn't continue it), [`Segmenter::open`] when none is open and Link takes input, [`Segmenter::before`], the
/// frame, [`Segmenter::after`].
#[derive(Clone, Debug, Default)]
pub struct Segmenter {
    open: Option<Open>,
    /// The last frame's controller byte: A, B, Start and Select are new presses only (asm:Input_ReadOneController).
    last: u8,
    /// Frames of the item screen or the pause (Start, Select) since the last step: the next step's menu frames.
    menu: u32,
    menu_open: bool,
    /// The executor's cave flag (`Executor::was_in_cave`): set where a step ends in a cave; a cave entered with it off
    /// is waited out to its init's end and `cooldown` frames more (`executor::CAVE_COOLDOWN`).
    was_in_cave: bool,
    cooldown: u32,
}

impl Segmenter {
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Frames of the item screen or pause waiting for the next step.
    pub fn menu_frames(&self) -> u32 {
        self.menu
    }

    fn new_presses(&self, pad: u8) -> u8 {
        pad & !self.last & NEW_PRESSES
    }

    /// The open step, closed, when the frame about to be pressed (`pad` on controller 1) doesn't continue it; `ram` is
    /// the machine as the last frame left it.
    pub fn close_before(&mut self, ram: &[u8; 0x800], pad: u8) -> Option<Played> {
        let new = self.new_presses(pad);
        let waiting = matches!(self.open.as_ref()?.tail, Tail::Waiting { .. });
        let cave = waiting && ram[ADDR_MODE] == MODE_CAVE && !self.was_in_cave;
        if cave && ram[ADDR_IS_UPDATING_MODE] != 0 && self.cooldown == 0 {
            self.cooldown = crate::executor::CAVE_COOLDOWN;
            self.was_in_cave = true;
        }
        let cooling = self.cooldown > 0 || (cave && ram[ADDR_IS_UPDATING_MODE] == 0);
        let open = self.open.as_mut()?;
        let frames = open.inputs.len() as u32;
        let control = !cooling && controllable(ram) && !held_out(ram, Some(open.location));
        let attack = Class::Attack {
            b: new & buttons::A == 0,
            slot: ram[ADDR_SELECTED_ITEM],
            started: false,
            ended: false,
            press_frames: 0,
        };
        let turned = |bits: u8| held_direction(bits).is_some_and(|d| d != open.facing0);
        // An attack's turn ends with Link facing its way, or the press holds that way too (the executor's press turns
        // him on its frame: `attack::next`'s `A | held`).
        let facing_now = Direction::from_ram_value(ram[ADDR_LINK_DIRECTION]);
        let turned_to = |bits: u8| {
            turned(bits) && (held_direction(bits) == Some(facing_now) || held_direction(pad) == held_direction(bits))
        };
        let close = match open.tail {
            Tail::Done => true,
            // A swing plays out its animation whatever happens to Link (`run_attack`'s wait): only then game over.
            _ if is_game_over_mode(ram[ADDR_MODE])
                && !matches!(open.class, Class::Attack { started: true, ended: false, .. }) =>
            {
                true
            }
            _ if frames >= MAX_STEP_FRAMES => {
                open.notes.push("cut: too long");
                true
            }
            Tail::Waiting { closing } => {
                let tap_bits = match open.class {
                    Class::Move(bits) => Some(bits),
                    Class::Lean(d) => Some(crate::executor::direction_buttons(d)),
                    _ => None,
                };
                // The executor's WAIT turn is one frame; an interrupt there ends it with its closing frame.
                let tap = tap_bits
                    .filter(|&bits| pad == 0 && frames == 1 && turned(bits))
                    .and_then(held_direction);
                // An attack's turn is cut by a hit, a room change or game over only (`run_attack`).
                let soft = !matches!(open.interrupt, Some(Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage));
                let attack_turn = tap_bits
                    .is_some_and(|bits| soft && new & ATTACKS != 0 && frames <= ATTACK_TURN_FRAMES && turned_to(bits));
                if !control {
                    false
                } else if attack_turn {
                    open.class = attack;
                    open.tail = Tail::Open;
                    open.interrupt = None;
                    open.control_frames = None;
                    false
                } else if let Some(d) = tap {
                    open.class = Class::Wait(Some(d));
                    open.tail = Tail::Closing;
                    false
                } else if closing
                    && new == 0
                    && !(pad != 0
                        && matches!(open.class, Class::Wait(_) | Class::Lean(_))
                        && open.control_frames == Some(frames)
                        && WAIT_DURATIONS.contains(&u8::try_from(open.still.saturating_sub(1)).unwrap_or(u8::MAX)))
                {
                    // (Not where the interrupt fell on what closes a WAIT of a length and a press follows: that frame
                    // was the closing frame, `close` reads the WAIT as uncut.)
                    open.tail = Tail::Closing;
                    false
                } else {
                    true
                }
            }
            Tail::Closing => true,
            Tail::Open => match open.class {
                Class::Move(bits) => {
                    if new & ATTACKS != 0 && frames <= ATTACK_TURN_FRAMES && turned_to(bits) {
                        // The turn before an attack: the press joins this step.
                        open.class = attack;
                        false
                    } else if new == 0
                        && bits.count_ones() == 1
                        && pad & bits == bits
                        && (pad & DIRECTIONS).count_ones() == 2
                        && open.rolled < TURN_FRAMES
                    {
                        // A roll from one direction to the next across their diagonal: the walk goes on.
                        open.rolled += 1;
                        false
                    } else if new != 0 || pad & DIRECTIONS != bits {
                        let deferred = open.deferred.take();
                        if let Some((i, at)) = deferred {
                            open.interrupt = Some(i);
                            open.control_frames = Some(at);
                        }
                        if frames <= TURN_FRAMES && pad == 0 && turned(bits) && (deferred.is_none() || frames == 1) {
                            // A tap away from his facing, released: a turn, then still frames (cut by the interrupt
                            // held back on its frame: the WAIT's turn and its closing frame).
                            open.class = Class::Wait(held_direction(bits));
                            open.still = 0;
                            if deferred.is_some() {
                                open.tail = Tail::Closing;
                            }
                            false
                        } else {
                            true
                        }
                    } else if let Some((i, at)) = open.deferred.filter(|_| frames >= ATTACK_TURN_FRAMES) {
                        // No attack came: the walk the held-back interrupt cut (a near step: its frames ran on).
                        open.interrupt = Some(i);
                        open.control_frames = Some(at);
                        open.notes.push("interrupt held for a turn");
                        true
                    } else {
                        open.walked >= MAX_MOVE
                    }
                }
                Class::Wait(turn) => {
                    if new & ATTACKS != 0 && turn.is_some_and(|d| d == facing_now || held_direction(pad) == Some(d)) && open.still == 0 {
                        open.class = attack;
                        false
                    } else {
                        // Held buttons that start nothing (A or Select still down) are still frames too.
                        pad & DIRECTIONS != 0 || new != 0 || open.still >= MAX_WAIT_STILL
                    }
                }
                Class::Lean(d) => {
                    if new & ATTACKS != 0
                        && frames <= ATTACK_TURN_FRAMES
                        && d != open.facing0
                        && (d == facing_now || held_direction(pad) == Some(d))
                    {
                        open.class = attack;
                        false
                    } else if pad == 0 && frames <= TURN_FRAMES && d != open.facing0 {
                        // A turn toward the wall, released: still frames, as the tap's.
                        open.class = Class::Wait(Some(d));
                        open.still = 0;
                        false
                    } else {
                        new != 0 || held_direction(pad) != Some(d) || open.still >= MAX_WAIT_STILL
                    }
                }
                Class::Shove(_) | Class::Attack { .. } => false,
            },
        };
        close.then(|| self.close(ram))
    }

    /// Opens a step for the frame about to be pressed: Link takes input, `state` the game as it stands (the session's
    /// state: the step's start), `pad` the buttons, `ganon_unseen` the task's `obs.ganon_masked` (invisible Ganon is
    /// no monster near, as the executor's watch has it). Start and Select open no step: their frames are the next
    /// step's menu frames. Returns whether a step opened.
    pub fn open(&mut self, ram: &[u8; 0x800], state: &GameView, pad: u8, ganon_unseen: bool) -> bool {
        debug_assert!(self.open.is_none());
        let new = self.new_presses(pad);
        if new & (buttons::START | buttons::SELECT) != 0 && new & ATTACKS == 0 {
            self.menu_open = true;
            return false;
        }
        let shoved = ram[ADDR_LINK_SHOVE_DIR] != 0;
        let mut pushing = false;
        let class = if new & ATTACKS != 0 {
            Class::Attack {
                b: new & buttons::A == 0,
                slot: ram[ADDR_SELECTED_ITEM],
                started: false,
                ended: false,
                press_frames: 0,
            }
        } else if let Some(shove) = shoved.then(|| shove_move(state)).flatten() {
            Class::Shove(shove)
        } else if pad & DIRECTIONS != 0 {
            match held_direction(pad) {
                Some(d) => {
                    pushing = state.is_push_block_direction(d)
                        || state.is_secret_armos_direction(d)
                        || (d == Direction::N && (state.is_secret_push_direction(d) || state.secret_push_sliding()));
                    if !pushing && !shoved && !state.can_link_move(d) { Class::Lean(d) } else { Class::Move(pad & DIRECTIONS) }
                }
                None => Class::Move(pad & DIRECTIONS),
            }
        } else {
            Class::Wait(None)
        };
        let before = FrameWatch::new(ram, ganon_unseen);
        let xy = (ram[ADDR_LINK_X], ram[ADDR_LINK_Y]);
        self.open = Some(Open {
            class,
            inputs: Vec::new(),
            location: location(ram),
            ganon_unseen,
            // The executor's facing: the state's (`actions::facing`), the one its WAIT's turn is judged by.
            facing0: crate::actions::facing(state),
            start_near: before.near,
            before,
            shield: None,
            blocks: Vec::new(),
            interrupt: None,
            control_frames: None,
            menu_frames: std::mem::take(&mut self.menu),
            walked: 0,
            shoved: 0,
            posed: 0,
            stalled: 0,
            still: 0,
            pushing,
            posing: false,
            transition: false,
            tail: Tail::Open,
            facing: None,
            split: None,
            split_to: None,
            off_axis: false,
            split_pressed: false,
            deferred: None,
            rolled: 0,
            start_xy: xy,
            last_xy: xy,
            notes: Vec::new(),
        });
        self.menu_open = false;
        true
    }

    /// Before the frame (`pad`, `pad2`) plays on `ram`: the frame is the open step's, or a menu frame, or unscored.
    /// Returns whether it is unscored (no step, no menu).
    pub fn before(&mut self, ram: &[u8; 0x800], pad: u8, pad2: u8) -> bool {
        let unscored = match self.open.as_mut() {
            Some(open) => {
                open.inputs.push([pad, pad2]);
                open.shield = Some(ShieldWatch::new(ram));
                // The executor reads the catch pose before the frame, the shove after it (`run_timed`).
                open.posing = ram[ADDR_LINK_STATUS] & 0xF0 == CATCH_POSE && open.posed < MAX_POSE_FRAMES;
                false
            }
            None if self.menu_open => {
                self.menu += 1;
                false
            }
            None => true,
        };
        self.last = pad;
        unscored
    }

    /// After the frame: `ram` as it left the machine, `frame` the session's frame counter.
    pub fn after(&mut self, ram: &[u8; 0x800], frame: u64) {
        self.cooldown = self.cooldown.saturating_sub(1);
        let Some(open) = self.open.as_mut() else {
            return;
        };
        if let Some(shield) = open.shield.take() {
            open.blocks.extend(shield.collisions(ram, frame));
        }
        let frames = open.inputs.len() as u32;
        let after = FrameWatch::new(ram, open.ganon_unseen);
        let status = ram[ADDR_LINK_STATUS];
        let flute = ram[ADDR_FLUTE_TIMER] != 0;
        let mut ended = false;
        if let Class::Attack { b, started, ended: done, press_frames, .. } = &mut open.class {
            // The recorder's tune freezes the game: its frames are the step's menu frames, as the executor counts them.
            if flute {
                open.menu_frames += 1;
            }
            if !*started {
                *press_frames += 1;
                if status & 0xF0 == 0x10 || ram[ADDR_SWORD_ANIMATION] != 0 || flute {
                    *started = true;
                    open.facing = Some(Direction::from_ram_value(ram[ADDR_LINK_DIRECTION]));
                    if !*b {
                        open.split_to = open.facing.map(Direction::opposite);
                    }
                } else if *press_frames >= PRESS_FRAMES {
                    // The press started nothing (no sword, an empty slot, the weapon still out): a walk or a wait.
                    open.notes.push("press started nothing");
                    let bits = open.inputs.iter().rev().find_map(|p| (p[0] & DIRECTIONS != 0).then_some(p[0] & DIRECTIONS));
                    open.class = match bits {
                        Some(bits) => Class::Move(bits),
                        None => Class::Wait(None),
                    };
                    open.walked = frames;
                }
            } else if !*done {
                *press_frames += 1;
                let pressed = open.inputs.last().and_then(|p| held_direction(p[0]));
                if open.split_to.is_some() && pressed == open.split_to && swing_frame(ram).is_some_and(|t| t <= SHOT_FRAME) {
                    open.split_pressed = true;
                }
                if !*b && open.split.is_none() {
                    let facing = Direction::from_ram_value(ram[ADDR_LINK_DIRECTION]);
                    if Some(facing) != open.facing && facing != Direction::None {
                        match swing_frame(ram) {
                            Some(t) if Some(facing) == open.split_to && t <= SHOT_FRAME => {
                                open.split = Some(SplitPlay { turn: Some((t, frame)) });
                            }
                            Some(t) if t <= SHOT_FRAME => open.off_axis = true,
                            _ => {}
                        }
                    }
                }
                let gave_up = *press_frames >= PRESS_FRAMES + crate::executor::MAX_ANIMATION_WAIT;
                if (status == 0 && ram[ADDR_SWORD_ANIMATION] == 0 && !flute) || gave_up {
                    *done = true;
                    ended = true;
                }
            }
        }
        if open.tail == Tail::Open {
            let near = detect_interrupt(&open.before, &after, open.start_near);
            // A shove and an attack before its press end on a hit, a room change or game over only (`run_shove`,
            // `run_attack`); a started attack ends with its animation.
            let hard = |i: Option<Interrupt>| match i {
                Some(i @ (Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage)) => Some(i),
                _ => None,
            };
            let interrupt = match open.class {
                Class::Move(_) | Class::Wait(_) | Class::Lean(_) => near,
                Class::Shove(_) | Class::Attack { started: false, .. } => hard(near),
                Class::Attack { .. } => None,
            };
            let scrolling = SCROLLING_MODES.contains(&ram[ADDR_MODE]);
            let interrupt = interrupt.or_else(|| scrolling.then_some(Interrupt::Transition));
            match open.class {
                Class::Move(_) => {
                    let shove = ram[ADDR_LINK_SHOVE_DIR] != 0 && open.shoved < MAX_SHOVE_FRAMES;
                    if open.posing {
                        open.posed += 1;
                    } else {
                        if shove {
                            open.shoved += 1;
                        } else {
                            open.walked += 1;
                        }
                        if after.link != open.before.link {
                            open.stalled = 0;
                        } else if !open.pushing && after.ladder == open.before.ladder && !shove {
                            open.stalled += 1;
                        }
                    }
                }
                Class::Wait(turn) => {
                    if open.posing {
                        open.posed += 1;
                    } else if !(turn.is_some() && open.still == 0 && frames == 1) {
                        open.still += 1;
                    }
                }
                Class::Lean(_) => open.still += 1,
                Class::Shove(_) | Class::Attack { .. } => {}
            }
            let wall = matches!(open.class, Class::Move(_)) && open.stalled >= 2;
            let interrupt = interrupt.or(wall.then_some(Interrupt::Wall));
            let shove_over = matches!(open.class, Class::Shove(_)) && ram[ADDR_LINK_SHOVE_DIR] == 0;
            let soft = !matches!(interrupt, Some(Interrupt::GameOver | Interrupt::Transition | Interrupt::Damage | Interrupt::Wall));
            let turning = matches!(open.class, Class::Move(bits) if frames < ATTACK_TURN_FRAMES
                && held_direction(bits).is_some_and(|d| d != open.facing0));
            if let Some(i) = interrupt.filter(|_| soft && turning && open.deferred.is_none()) {
                open.deferred = Some((i, frames));
            } else if let Some(i) = interrupt.filter(|_| open.deferred.is_none() || !soft) {
                open.interrupt = Some(i);
                open.control_frames = Some(frames);
                open.transition = i == Interrupt::Transition;
                // Every action but a MOVE (and a shove's) keeps a closing frame; those too after a transition.
                let closing = !matches!(open.class, Class::Move(_) | Class::Shove(_)) || open.transition;
                open.tail = if i == Interrupt::GameOver { Tail::Done } else { Tail::Waiting { closing } };
            } else if ended || shove_over {
                open.control_frames = Some(frames);
                open.tail = Tail::Waiting { closing: ended };
            }
        } else if matches!(open.tail, Tail::Waiting { .. }) {
            if is_game_over_mode(ram[ADDR_MODE]) {
                open.tail = Tail::Done;
            }
        } else if open.tail == Tail::Closing {
            open.tail = Tail::Done;
        }
        if in_play(ram) {
            open.last_xy = (ram[ADDR_LINK_X], ram[ADDR_LINK_Y]);
        }
        open.before = after;
    }

    /// Closes the open step now (a savestate saved, the recording saved): the frames so far.
    pub fn flush(&mut self, ram: &[u8; 0x800]) -> Option<Played> {
        self.open.is_some().then(|| self.close(ram))
    }

    /// Forgets the open step and the menu frames (a load or a new start: the frames are no step's); `in_cave`: the
    /// executor's cave flag the machine now stands with (a state saved in a cave).
    pub fn clear(&mut self, in_cave: bool) {
        *self = Segmenter { was_in_cave: in_cave, ..Segmenter::default() };
    }

    fn close(&mut self, ram: &[u8; 0x800]) -> Played {
        let mut open = self.open.take().expect("an open step");
        let frames = open.inputs.len() as u32;
        let game_over = is_game_over_mode(ram[ADDR_MODE]);
        // What the executor's wait for control leaves (`skip_uncontrollable`), as `Session::close_played` sets it.
        if !game_over {
            self.was_in_cave = ram[ADDR_MODE] == MODE_CAVE;
        }
        self.cooldown = 0;
        let facing = Direction::from_ram_value(ram[ADDR_LINK_DIRECTION]);
        let mut reading = Reading::default();
        let action = match open.class {
            Class::Move(bits) => {
                let d = held_direction(bits).unwrap_or_else(|| {
                    // Two directions held: the one Link moved along most, else his facing.
                    let dx = i32::from(open.last_xy.0) - i32::from(open.start_xy.0);
                    let dy = i32::from(open.last_xy.1) - i32::from(open.start_xy.1);
                    if dx == 0 && dy == 0 {
                        if facing == Direction::None { Direction::N } else { facing }
                    } else if dx.abs() >= dy.abs() {
                        if dx > 0 { Direction::E } else { Direction::W }
                    } else if dy > 0 {
                        Direction::S
                    } else {
                        Direction::N
                    }
                });
                if bits.count_ones() > 1 {
                    open.notes.push("diagonal held");
                }
                if open.walked >= MAX_MOVE && open.interrupt.is_none() {
                    open.notes.push("held on: cut at 32");
                }
                reading.walked = open.walked;
                // Cut by an interrupt: the shortest MOVE that runs that long, which the interrupt cuts the same.
                let duration = if open.interrupt.is_some() {
                    covering(DURATIONS, open.walked)
                } else {
                    nearest(DURATIONS, open.walked)
                };
                Action::new(ActionKind::Move, d, duration).expect("a cardinal MOVE")
            }
            Class::Wait(_) | Class::Lean(_) => {
                let (turn, leaning) = match open.class {
                    Class::Lean(d) => (Some(d), true),
                    Class::Wait(turn) => (turn, false),
                    _ => unreachable!(),
                };
                if leaning {
                    open.notes.push("leaning");
                }
                reading.still = open.still;
                // An interrupt seen on the step's last frame, where that frame closes a WAIT of a length (still frames
                // − 1): the executor's closing frame, which watches for none, so that WAIT ran uncut.
                let at_close = open.control_frames == Some(frames)
                    && WAIT_DURATIONS.contains(&u8::try_from(open.still.saturating_sub(1)).unwrap_or(u8::MAX))
                    && open.interrupt.is_some_and(|i| i != Interrupt::GameOver && i != Interrupt::Transition);
                if at_close {
                    open.interrupt = None;
                }
                // Its last still frame is the closing frame; cut by an interrupt, every still frame is the WAIT's.
                let duration = if open.interrupt.is_some() {
                    covering(WAIT_DURATIONS, open.still)
                } else {
                    nearest(WAIT_DURATIONS, open.still.saturating_sub(1))
                };
                Action::new(ActionKind::Wait, turn.unwrap_or(Direction::None), duration).expect("a WAIT")
            }
            Class::Shove(shove) => {
                open.notes.push("knockback");
                shove
            }
            Class::Attack { b, slot, .. } => {
                let d = open.facing.unwrap_or(facing);
                let d = if d == Direction::None { Direction::N } else { d };
                if b {
                    match b_kind(slot) {
                        Some(kind) => {
                            let held = open.inputs.iter().find_map(|p| held_diagonal(p[0]));
                            let d = match kind {
                                ActionKind::Recorder => Direction::None,
                                ActionKind::Boomerang => held.unwrap_or(d),
                                _ => d,
                            };
                            Action::new(kind, d, 0).expect("a B item")
                        }
                        None => {
                            // A potion, the wand, the letter: no action of the vocabulary; the frames are a wait.
                            open.notes.push("B item outside the vocabulary");
                            Action::new(ActionKind::Wait, Direction::None, nearest(WAIT_DURATIONS, frames.saturating_sub(1)))
                                .expect("a WAIT")
                        }
                    }
                } else if open.split.is_some() || open.split_pressed {
                    open.split.get_or_insert(SplitPlay { turn: None });
                    Action::split(ActionKind::Sword, open.split_to.expect("a split's way")).expect("a split")
                } else {
                    if open.off_axis {
                        open.notes.push("turned off-axis");
                    }
                    Action::new(ActionKind::Sword, d, 0).expect("a swing")
                }
            }
        };
        reading.frames = frames + open.menu_frames;
        reading.notes = open.notes;
        // A WAIT run uncut ends on its closing frame, which comes after its own frames (`execute`'s `control_frames`).
        let waited = matches!(open.class, Class::Wait(_) | Class::Lean(_)) && open.interrupt.is_none();
        let control = if waited { frames.saturating_sub(1) } else { open.control_frames.unwrap_or(frames) };
        // The executor counts its item screen and the recorder's freeze in `frames` and `control_frames` alike.
        let result = OptionResult {
            frames: frames + open.menu_frames,
            interrupt: open.interrupt,
            control_frames: control + open.menu_frames,
            projectile_blocks: open.blocks,
            clip: None,
            menu_frames: open.menu_frames,
            split: open.split,
            wand: None,
        };
        Played { action, result, inputs: open.inputs, reading, game_over }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_lengths_take_the_shorter_on_a_tie() {
        assert_eq!(nearest(DURATIONS, 18), 16);
        assert_eq!(nearest(DURATIONS, 11), 8);
        assert_eq!(nearest(DURATIONS, 12), 8);
        assert_eq!(nearest(DURATIONS, 13), 16);
        assert_eq!(nearest(DURATIONS, 1), 4);
        assert_eq!(nearest(DURATIONS, 40), 32);
        assert_eq!(nearest(WAIT_DURATIONS, 0), 0);
        assert_eq!(nearest(WAIT_DURATIONS, 6), 4);
    }

    #[test]
    fn pads_read_as_directions() {
        assert_eq!(held_direction(buttons::LEFT | buttons::A), Some(Direction::W));
        assert_eq!(held_direction(buttons::LEFT | buttons::UP), None);
        assert_eq!(held_diagonal(buttons::LEFT | buttons::UP), Some(Direction::NW));
        assert_eq!(held_diagonal(buttons::LEFT), None);
        assert_eq!(b_kind(1), Some(ActionKind::Bomb));
        assert_eq!(b_kind(3), None);
    }
}
