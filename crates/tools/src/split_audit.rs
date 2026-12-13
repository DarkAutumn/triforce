//! `tf split-audit`: the split swing's mask and executor (docs/split-swing-design.md 2.2-2.3, `zelda::split`) audited
//! on recorded games.
//!
//! - `counterfactual REPLAY... --out DIR`: at every decision of a replay where Link holds the sword (`$657`) and is in
//!   play (mode 5, a cave or a cellar), the machine and the watch there are loaded into a `zelda::Session` with the
//!   split on (controllable, no RNG written). For each ending direction d: whether the mask offers the split (BEAMS
//!   where the mask offers BEAMS, else SWORD; `split::refusal`'s reason where not), and what the split d and the plain
//!   swing toward `d.opposite()` do from there, judged by [`judge`] and [`faults`]. Each decision's place is
//!   classified ([`Place`]). `DIR/<stem>.json` per replay ([`Audit`]).
//! - `report DIR`: the per-replay files merged into `DIR/summary.json` and `DIR/summary.md`: the confusion table by
//!   place (offered and worked, offered and misbehaved, refused and would have worked by reason, refused and would
//!   misbehave by reason), the faults of each cell and up to 10 examples per non-empty cell.
//! - `taken REPLAY...`: every split a replay's decisions took (SWORD or BEAMS whose third head names `SPLIT` in META
//!   `actions.forms`), judged from the replay's own frames ([`judge`]), by room, with examples.
//!
//! The judge reads only RAM, frame by frame: the swing's frame (`split::swing_frame`), Link's facing (`$98`), the
//! blade's (`$98 + $0D`), the monsters' HP (`$485 + slot`) and what touched them (the frame log's collision test). Its
//! rule is the design's (2.2): the turn lands on the frame after the first blade hit on the side the swing started on
//! (a monster's HP dropping on a blade frame, 4-11, the sword's slot touching it, Link still facing that side), no
//! earlier than 5; with no such hit, on 11; from the turn to 11 the blade faces d.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use clap::Subcommand;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use ::zcore::{MachineState, Rom, ZCore};
use zelda::clips::{self, SkipKind};
use zelda::ledger::{FrameLog, HitFrame, SWORD, weapon_bit};
use zelda::room::{COLS, ROWS};
use zelda::split::{self, EARLIEST_TURN, LAST_TURN};
use zelda::watch::Watch;
use zelda::{Action, ActionKind, Direction, GameMap, GameView, LoadOptions, LookAhead, Nes, Session, Var};

#[derive(Subcommand)]
pub enum AuditCmd {
    /// At every decision (sword held, in play) of each replay, the mask's split offer for N/S/W/E against what the
    /// split and the plain swing do from there; `OUT/<stem>.json` per replay. A job (`triforce job run`).
    Counterfactual {
        #[arg(required = true)]
        replays: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        /// Stop after this many audited decisions per replay (a smoke run).
        #[arg(long)]
        limit: Option<usize>,
        /// Where a replay recorded from a named state file finds it (default: triforce/states).
        #[arg(long)]
        states_dir: Option<PathBuf>,
    },
    /// Merge DIR's per-replay files into `DIR/summary.json` and `DIR/summary.md`.
    Report { dir: PathBuf },
    /// Every split the replays' decisions took, judged from their own frames (JSON on stdout, or `--out`). A job.
    Taken {
        #[arg(required = true)]
        replays: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        states_dir: Option<PathBuf>,
    },
    /// One decision's split and plain swing frame by frame (Link's state `$AC`, counter `$3D0`, shove `$C0`, hold
    /// `$512`, the swing frame, every object slot's type, place and state): why a pair misbehaved.
    Trace {
        replay: PathBuf,
        /// The decision's frame.
        #[arg(long)]
        frame: u32,
        /// The split's ending direction (N, S, W, E).
        #[arg(long)]
        d: String,
        /// SWORD or BEAMS (default: as the audit chooses, BEAMS where offered).
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        states_dir: Option<PathBuf>,
    },
}

impl AuditCmd {
    /// Replays play: a job of the machine's queue.
    pub fn heavy(&self) -> bool {
        !matches!(self, AuditCmd::Report { .. })
    }
}

pub fn run(cmd: AuditCmd, rom_bytes: &[u8]) -> Result<i32> {
    let states = |dir: Option<PathBuf>| dir.unwrap_or_else(|| crate::rom::workspace_root().join("triforce/states"));
    match cmd {
        AuditCmd::Counterfactual { replays, out, limit, states_dir } => {
            let rom = Rom::from_ines(rom_bytes)?;
            let dir = states(states_dir);
            let resolve = |name: &str| std::fs::read(crate::state_path(&dir, name));
            std::fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
            for path in &replays {
                let audit = counterfactual(&rom, path, &resolve, limit)?;
                let stem = path.file_stem().context("replay name")?.to_string_lossy().into_owned();
                let file = out.join(format!("{stem}.json"));
                std::fs::write(&file, serde_json::to_vec_pretty(&audit)?)?;
                let all = audit.overall();
                println!(
                    "{}: {} decisions, {} audited ({} pairs): {}; {}",
                    path.display(),
                    audit.decisions,
                    audit.audited,
                    all.values().map(|c| c.n).sum::<u64>(),
                    cell_line(&all),
                    file.display()
                );
            }
            Ok(0)
        }
        AuditCmd::Report { dir } => report(&dir),
        AuditCmd::Trace { replay, frame, d, kind, states_dir } => {
            let rom = Rom::from_ines(rom_bytes)?;
            let dir = states(states_dir);
            let resolve = |name: &str| std::fs::read(crate::state_path(&dir, name));
            let d = Direction::from_name(&d.to_uppercase()).filter(|d| d.is_cardinal()).context("--d: N, S, W or E")?;
            let kind = kind
                .map(|k| {
                    ActionKind::from_name(&k.to_uppercase())
                        .filter(|k| matches!(k, ActionKind::Sword | ActionKind::Beams))
                        .context("--kind: SWORD or BEAMS")
                })
                .transpose()?;
            print!("{}", trace(&rom, &replay, &resolve, frame, d, kind)?);
            Ok(0)
        }
        AuditCmd::Taken { replays, out, states_dir } => {
            let rom = Rom::from_ines(rom_bytes)?;
            let dir = states(states_dir);
            let resolve = |name: &str| std::fs::read(crate::state_path(&dir, name));
            let mut reports = Vec::new();
            for path in &replays {
                let replay = crate::read_replay(path)?;
                reports.push(taken(&rom, &path.display().to_string(), replay, &resolve)?);
            }
            let text = serde_json::to_string_pretty(&reports)?;
            match out {
                Some(out) => std::fs::write(&out, text).with_context(|| format!("writing {}", out.display()))?,
                None => println!("{text}"),
            }
            Ok(0)
        }
    }
}

const INV_SWORD: usize = 0x657;
const MODE: usize = 0x12;
const MODE_PLAY: u8 = zelda::executor::MODE_GAMEPLAY;
const MODE_CELLAR: u8 = zelda::game::MODE_CELLAR;
const MODE_CAVE: u8 = zelda::game::MODE_CAVE;
/// The shortcut cave's mode (`$C`, asm: the overworld's shortcut stairs; `zelda::attack`).
const MODE_CAVE_SHORTCUT: u8 = 0x0C;
/// The examples kept per cell.
const EXAMPLES: usize = 10;

/// zcore as the session's emulator (`zelda`'s own impl sits behind its `zcore` feature), logging the buttons of every
/// frame run when `log` is on (the tests record a replay from a session's play).
pub struct Core {
    pub nes: ZCore,
    pub log: Option<Vec<u8>>,
}

impl Core {
    pub fn new(rom: Arc<Rom>) -> Core {
        Core { nes: ZCore::power_on(rom), log: None }
    }
}

impl Nes for Core {
    type State = MachineState;

    fn run_frame(&mut self, buttons: u8, render: bool) {
        self.nes.run_frame(buttons, render);
        if let Some(log) = &mut self.log {
            log.push(buttons);
        }
    }

    fn ram(&self) -> &[u8; 0x800] {
        self.nes.ram()
    }

    fn prg_ram(&self) -> &[u8; 0x2000] {
        self.nes.prg_ram()
    }

    fn poke(&mut self, addr: u16, value: u8) {
        self.nes.poke(addr, value);
    }

    fn snapshot(&self) -> MachineState {
        self.nes.snapshot()
    }

    fn restore(&mut self, state: &MachineState) {
        self.nes.restore(state);
    }

    fn poke_state(state: &mut MachineState, addr: u16, value: u8) {
        state.poke(addr, value);
    }
}

/// What the judge reads of one frame's RAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameRec {
    /// `split::swing_frame`: None with no swing out.
    pub swing: Option<u32>,
    pub link_dir: u8,
    /// The blade's direction (`ObjDir` of slot `$0D`).
    pub sword_dir: u8,
    pub mode: u8,
    pub level: u8,
    pub room: u8,
    pub x: u8,
    pub y: u8,
    /// Slots 1-11: `ObjType` (`$34F + slot`), HP (`$485 + slot`, the high nibble) and metastate (`$405 + slot`:
    /// `$10` and up dying).
    pub kinds: [u8; 11],
    pub hp: [u8; 11],
    pub meta: [u8; 11],
    /// `ObjShoveDir` of Link: a knockback runs.
    pub shove: u8,
    /// A Like-Like holds Link (`$512`, `GameView::link_held`): the game reads no direction.
    pub held: u8,
    /// Link's state (`$AC`) and the frame counter (`$15`: unchanged on a lag frame).
    pub status: u8,
    pub counter: u8,
    /// Link's animation counter (`$3D0`): at 1 in state `$11`, his last locked frame.
    pub link_counter: u8,
    pub ladder: u8,
    pub doorway: u8,
    pub hearts: u8,
    pub partial: u8,
    pub keys: u8,
    pub bombs: u8,
    /// What the frame log's collision tests read (`zelda::ledger::HitFrame`): which weapon touched a monster.
    pub contact: HitFrame,
}

impl FrameRec {
    pub fn read(ram: &[u8]) -> FrameRec {
        let mut kinds = [0; 11];
        let mut hp = [0; 11];
        let mut meta = [0; 11];
        kinds.copy_from_slice(&ram[0x350..0x35B]);
        hp.copy_from_slice(&ram[0x486..0x491]);
        meta.copy_from_slice(&ram[0x406..0x411]);
        let var = |v: Var| ram[usize::from(v.addr())];
        FrameRec {
            swing: split::swing_frame(ram),
            link_dir: var(Var::LinkDirection),
            sword_dir: ram[0x98 + 0x0D],
            mode: var(Var::Mode),
            level: var(Var::Level),
            room: var(Var::Location),
            x: var(Var::LinkX),
            y: var(Var::LinkY),
            kinds,
            hp,
            meta,
            shove: var(Var::LinkShoveDir),
            held: ram[0x512],
            status: var(Var::LinkStatus),
            counter: ram[0x15],
            link_counter: ram[0x3D0],
            ladder: var(Var::LadderSlot),
            doorway: var(Var::DoorwayDir),
            hearts: var(Var::HeartsAndContainers),
            partial: var(Var::PartialHearts),
            keys: var(Var::Keys),
            bombs: var(Var::Bombs),
            contact: HitFrame::read(ram),
        }
    }

    fn place(&self) -> (u8, u8, u8) {
        (self.mode, self.level, self.room)
    }

    /// Filled hearts (`$66F`'s low nibble) and the partial heart: larger is healthier.
    fn health(&self) -> u32 {
        u32::from(self.hearts & 0x0F) * 256 + u32::from(self.partial)
    }

    /// The slots (0-10 for monster slots 1-11) of the monsters that took a hit from `prev` to here by RAM alone: a live
    /// monster (`ObjType` set, metastate 0, no dead dummy) that lost HP (`$485`'s high nibble), started dying
    /// (metastate `$10` and up) or turned into the dead dummy (`$5D`), as the frame log tells a hit. A Zol's or a
    /// Vire's split (its type changing) is no hit, as the log has it.
    fn dropped(&self, prev: &FrameRec) -> impl Iterator<Item = usize> {
        const DEAD_DUMMY: u8 = 0x5D;
        (0..11).filter(move |&i| {
            let (before, after) = (prev.kinds[i], self.kinds[i]);
            if before == 0 || prev.meta[i] != 0 || before == DEAD_DUMMY {
                return false;
            }
            after == DEAD_DUMMY || (after == before && (self.hp[i] >> 4 < prev.hp[i] >> 4 || self.meta[i] >= 0x10))
        })
    }

    /// The frame log's hits from `prev` to here (`zelda::ledger::HitFrame::log`, what the executor's `m.hits` holds).
    fn log(&self, prev: &FrameRec) -> FrameLog {
        let mut log = FrameLog::default();
        prev.contact.log(&self.contact, 0, &mut log);
        log
    }

    /// The slot (0-10) of a monster the blade hit from `prev` to here: an HP drop ([`FrameRec::dropped`]) the sword's
    /// slot touched by the log's collision test (a beam still flying from an earlier step, a bomb or an arrow hits no
    /// side of the swing).
    fn blade_hit(&self, prev: &FrameRec) -> Option<usize> {
        let mut dropped = self.dropped(prev).peekable();
        dropped.peek()?;
        let log = self.log(prev);
        let sword = weapon_bit(SWORD);
        dropped.find(|&i| log.hits.iter().any(|h| usize::from(h.slot) == i + 1 && h.weapons & sword != 0))
    }

    fn room_text(&self) -> String {
        let cave = matches!(self.mode, MODE_CAVE | MODE_CAVE_SHORTCUT) || (self.mode == MODE_CELLAR && self.level == 0);
        room_text(self.level, self.room, cave)
    }
}

/// The weapon slots in a frame log's `weapons` bits, by name (`sword+shot`; `none`).
fn weapon_names(bits: u8) -> String {
    let names: Vec<&str> = ["sword", "shot", "boomerang", "bomb", "bomb", "arrow-rod"]
        .iter()
        .enumerate()
        .filter(|&(i, _)| bits & (1 << i) != 0)
        .map(|(_, n)| *n)
        .collect();
    if names.is_empty() { "none".to_owned() } else { names.join("+") }
}

fn room_text(level: u8, room: u8, cave: bool) -> String {
    format!("{level}:0x{room:02x}{}", if cave { ":cave" } else { "" })
}

/// A split's swing judged from its frames ([`judge`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Judged {
    /// A swing came out.
    pub swung: bool,
    /// Every swing frame before the turn had Link and the blade facing `d.opposite()`.
    pub started: bool,
    /// The swing frame Link first faced d.
    pub turn: Option<u32>,
    /// The swing frame of the first start-side blade hit ([`FrameRec::blade_hit`]) on a blade frame (4-11) with Link
    /// facing `d.opposite()`, and the monster's slot (1-11) and type.
    pub first_hit: Option<u32>,
    pub hit_slot: Option<u8>,
    pub hit_kind: Option<u8>,
    /// The turn frame the rule gives ([`RuleTurn`] on the judge's hit): None where it presses no turn (Link out of
    /// the lock before any frame it would turn on) or not before the turn that came.
    pub expected: Option<u32>,
    /// The executor's own first-side hit: the swing frame of the first frame-log hit with the sword's bit before the
    /// turn (`m.hits` as `Executor::run_attack` reads it), and the turn frame the rule gives on it.
    pub exec_hit: Option<u32>,
    pub exec_expected: Option<u32>,
    /// Where the HP-drop judge and the executor's hit disagree (none: they agree): `drop by shot` (an HP drop the
    /// sword didn't touch: another weapon's, or none), `sword kill/damage/stun unseen` (a sword-bit log hit the RAM
    /// judge didn't count), `sword hit off the blade frames or facing` (frame < 4 or Link not facing the start side).
    pub disagree: Option<String>,
    /// Where the lock changed the rule's outcome from the hit rule's: `last locked frame` (the turn comes on Link's
    /// last locked frame, before [`LAST_TURN`] with no first-side hit) or `out of the lock` (no turn).
    pub unlock: Option<&'static str>,
    /// The blade faced d on every swing frame from the turn to [`LAST_TURN`].
    pub blade: bool,
    /// Link was knocked back on a frame of the swing (the game ignores the turn then).
    pub shoved: bool,
    /// A Like-Like took hold of Link on a frame of the swing before the turn (the game ignores the turn then).
    pub held: bool,
    /// A lag frame (the frame counter unmoved) in the swing before the turn.
    pub lag: bool,
}

impl Judged {
    /// What went wrong in the swing itself (none: it worked).
    pub fn faults(&self) -> Vec<&'static str> {
        if !self.swung {
            return vec!["no-swing"];
        }
        let mut faults = Vec::new();
        if !self.started {
            faults.push("start-facing");
        }
        match (self.turn, self.expected) {
            (None, None) => {}
            (None, Some(_)) if self.held => faults.push("held"),
            (None, Some(_)) if self.shoved => faults.push("shoved"),
            (None, Some(_)) => faults.push("no-turn"),
            (Some(t), Some(e)) if t == e => {
                if !self.blade {
                    faults.push("blade");
                }
            }
            (Some(_), _) => faults.push("turn-frame"),
        }
        faults
    }

    /// Why the turn missed the rule's frame, with both: `exec Some(10) expected Some(5): knockback` (the executor's
    /// turn, the rule's): `exec-hit` (the rule on the executor's own hit gives its frame: [`Judged::disagree`] says
    /// how), `knockback` (Link shoved), `lag` (a lag frame in the swing), `early` (before the rule's), else `ignored`.
    pub fn turn_why(&self) -> Option<String> {
        if self.turn == self.expected || !self.swung {
            return None;
        }
        let early = match (self.turn, self.expected) {
            (Some(t), Some(e)) => t < e,
            (Some(_), None) => true,
            _ => false,
        };
        let why = if self.turn == self.exec_expected && self.exec_expected != self.expected {
            format!("exec-hit ({})", self.disagree.as_deref().unwrap_or("?"))
        } else if self.held {
            "like-like hold".to_owned()
        } else if self.shoved {
            "knockback".to_owned()
        } else if self.lag {
            "lag".to_owned()
        } else if early {
            "early".to_owned()
        } else {
            "ignored".to_owned()
        };
        Some(format!("exec {:?} expected {:?}: {why}", self.turn, self.expected))
    }
}

/// The turn rule run over a swing's frames as `split::turn_now` runs it (a frame's end decides the next frame's
/// press): pressed only while Link's state locks him (`$1x`), up to the shot's frame; on [`LAST_TURN`] and after, on
/// Link's last locked frame (`$11`, counter `$3D0` at 1) whatever the swing frame, or from [`EARLIEST_TURN`] on once
/// the first side was hit (`next >= 11 || last_locked || (next >= 5 && first_side_hit)`).
#[derive(Clone, Copy, Debug, Default)]
struct RuleTurn {
    turn: Option<u32>,
    /// The press came on the last locked frame alone (no first-side hit rule, before [`LAST_TURN`]).
    by_lock: bool,
}

impl RuleTurn {
    /// The record `f` (swing frame `n`) ended a frame with the first side `hit` or not.
    fn see(&mut self, f: &FrameRec, n: u32, hit: bool) {
        if self.turn.is_some() {
            return;
        }
        let next = n + 1;
        let locked = f.status & 0xF0 == 0x10;
        let last_locked = f.status == 0x11 && f.link_counter == 1;
        let by_hit = next >= LAST_TURN || (next >= EARLIEST_TURN && hit);
        let presses = by_hit || last_locked;
        if locked && next <= split::SHOT_FRAME && presses {
            self.turn = Some(next);
            self.by_lock = !by_hit;
        }
    }
}

/// Judges a split ending toward `d` from the frames of its step (the first: the state it started from).
pub fn judge(frames: &[FrameRec], d: Direction) -> Judged {
    let (start_side, end_side) = (d.opposite().value(), d.value());
    let mut j = Judged::default();
    let Some(start) = frames.iter().position(|f| f.swing.is_some()) else {
        return j;
    };
    j.swung = true;
    j.started = true;
    j.blade = true;
    let sword = weapon_bit(SWORD);
    // The HP drop (any weapon) the RAM judge saw first, and where.
    let mut ram_drop: Option<(u32, usize, usize)> = None;
    let mut exec_at: Option<usize> = None;
    let (mut rule, mut exec_rule) = (RuleTurn::default(), RuleTurn::default());
    for i in start..frames.len() {
        let f = &frames[i];
        let Some(n) = f.swing else { break };
        j.shoved |= f.shove != 0;
        if j.turn.is_none() {
            j.held |= f.held != 0;
        }
        if j.turn.is_none() && f.link_dir == end_side {
            j.turn = Some(n);
        }
        if j.turn.is_some() {
            if n <= LAST_TURN && f.sword_dir != end_side {
                j.blade = false;
            }
            continue;
        }
        j.started &= f.link_dir == start_side && f.sword_dir == start_side;
        if i > 0 {
            let prev = &frames[i - 1];
            j.lag |= f.counter == prev.counter;
            if exec_at.is_none() && f.log(prev).hits.iter().any(|h| h.weapons & sword != 0) {
                exec_at = Some(i);
                j.exec_hit = Some(n);
            }
            if (4..=LAST_TURN).contains(&n) && f.link_dir == start_side {
                if ram_drop.is_none()
                    && let Some(slot) = f.dropped(prev).next()
                {
                    ram_drop = Some((n, i, slot));
                }
                if j.first_hit.is_none()
                    && let Some(slot) = f.blade_hit(prev)
                {
                    j.first_hit = Some(n);
                    j.hit_slot = Some(slot as u8 + 1);
                    j.hit_kind = Some(prev.kinds[slot]);
                }
            }
        }
        rule.see(f, n, j.first_hit.is_some());
        exec_rule.see(f, n, j.exec_hit.is_some());
    }
    j.blade &= j.turn.is_some();
    j.expected = rule.turn;
    j.exec_expected = exec_rule.turn;
    j.unlock = if rule.by_lock {
        Some("last locked frame")
    } else if rule.turn.is_none() && j.turn.is_none() && !j.shoved {
        Some("out of the lock")
    } else {
        None
    };
    // Where the RAM's first drop and the executor's first sword hit part.
    j.disagree = match (ram_drop, exec_at) {
        (Some((n, i, slot)), _) if j.exec_hit.is_none_or(|e| n < e) => {
            let log = frames[i].log(&frames[i - 1]);
            let bits = log.hits.iter().filter(|h| usize::from(h.slot) == slot + 1).fold(0, |b, h| b | h.weapons);
            Some(format!("drop by {}", weapon_names(bits)))
        }
        (_, Some(i)) if ram_drop.is_none_or(|(n, ..)| j.exec_hit.is_some_and(|e| e < n)) => {
            let (f, prev) = (&frames[i], &frames[i - 1]);
            let n = f.swing.unwrap_or(0);
            let hit = f.log(prev).hits.into_iter().find(|h| h.weapons & sword != 0).expect("the sword's hit");
            let what = if hit.killed {
                "kill"
            } else if hit.damage > 0 {
                "damage"
            } else {
                "stun"
            };
            Some(if n < 4 || f.link_dir != start_side {
                format!("sword {what} off the blade frames or facing (frame {n})")
            } else {
                format!("sword {what} unseen in RAM")
            })
        }
        _ => None,
    };
    j
}

/// One action played from a decision's state: its frames (the first the state before it), the executor's turn
/// (`change.split.play.turn`'s swing frame) and the error it failed with.
pub struct Played {
    pub frames: Vec<FrameRec>,
    pub exec_turn: Option<u32>,
    pub error: Option<String>,
}

impl Played {
    fn end(&self) -> &FrameRec {
        self.frames.last().expect("the start frame")
    }

    /// The mode or the room changed on some frame.
    fn moved(&self) -> bool {
        let start = self.frames[0].place();
        self.frames.iter().any(|f| f.place() != start)
    }

    /// Link was knocked back on some frame.
    fn shoved(&self) -> bool {
        self.frames.iter().any(|f| f.shove != 0)
    }

    /// The frame the swing's press was read on (its first swing frame): what the executor's turn toward the start
    /// side moved Link before it is behind it. The start frame where no swing came out.
    fn press(&self) -> &FrameRec {
        self.frames.iter().find(|f| f.swing.is_some()).unwrap_or(&self.frames[0])
    }

    /// How far Link ended from where he stood at the press ([`Played::press`]), in pixels on the larger axis.
    fn step(&self) -> i32 {
        let (a, b) = (self.press(), self.end());
        (i32::from(b.x) - i32::from(a.x)).abs().max((i32::from(b.y) - i32::from(a.y)).abs())
    }

    /// Link was knocked back, held by a Like-Like or lost health in it: a fight touched him.
    fn hit(&self) -> bool {
        self.shoved()
            || self.frames.iter().any(|f| f.held != 0)
            || self.end().health() < self.frames[0].health()
    }
}

/// The faults a fight causes whatever the mask says: a knockback that kept the turn from landing (`shoved`) or
/// delayed it (`shoved-late`), a Like-Like's hold that kept it (`held`) or delayed it (`held-late`: the press read
/// while `$512` was set is ignored, the held press lands a frame later), more health lost (the turned shield), an end
/// position a knockback or a hit of the split's made differ (`position-split-hit`). An end position that differs
/// because only the plain swing was hit (the split dodged) is no fault ([`dodged`]).
pub const COMBAT_FAULTS: [&str; 6] = ["shoved", "shoved-late", "held", "held-late", "hurt", "position-split-hit"];

/// The pair is a fight's outcome, not the mask's: every fault is a fight's ([`COMBAT_FAULTS`]) and the plain swing
/// from the same state was knocked back or hurt too (the `hit-both` column).
fn fight_both(faults: &[&str], split: &Played, plain: &Played) -> bool {
    !faults.is_empty() && faults.iter().all(|f| COMBAT_FAULTS.contains(f)) && split.hit() && plain.hit()
}

/// The split dodged what hit the plain swing: the plain swing was knocked back, held or hurt and the split wasn't.
fn dodged(split: &Played, plain: &Played) -> bool {
    !split.hit() && plain.hit()
}

/// Everything the split d did wrong ([`Judged::faults`]) or did that the plain swing toward `d.opposite()` from the same
/// state did not: the mode or room changed, Link's end position differs, the ladder taken away, the doorway
/// direction changed, more health lost, keys or bombs spent; the executor's recorded turn not the frames' (`exec-turn`).
/// Where only the plain swing was hit ([`dodged`]) the split's end is held to its place at the press instead (the
/// executor's turn before it moves both swings alike, [`Played::press`]). `ladder_step`:
/// Link stands on the laid ladder within [`split::LADDER_SPLIT`] of its point, where a step of 1-2 pixels that keeps
/// the ladder is accepted (the lead's call: harmless). `void` alone where neither swing came out (the press toward
/// `d.opposite()` is dropped whatever the form: the pair says nothing of the split).
pub fn faults(split: &Played, plain: &Played, j: &Judged, ladder_step: bool) -> Vec<&'static str> {
    if split.error.is_some() {
        return vec!["error"];
    }
    if !j.swung && !judge(&plain.frames, Direction::None).swung {
        return vec!["void"];
    }
    let mut faults = j.faults();
    // A turn one frame late with a Like-Like's hold seen: the press read while held was ignored, the held press landed
    // next frame. Any other late turn with a knockback seen is the knockback's.
    let late = match (j.turn, j.expected) {
        (Some(t), Some(e)) if j.held && t == e + 1 => Some("held-late"),
        _ if j.shoved => Some("shoved-late"),
        _ => None,
    };
    if let Some(late) = late
        && let Some(f) = faults.iter_mut().find(|f| **f == "turn-frame")
    {
        *f = late;
    }
    if j.swung && split.exec_turn != j.turn {
        faults.push("exec-turn");
    }
    let (s, p) = (split.end(), plain.end());
    if split.moved() && !plain.moved() {
        faults.push("mode-room");
    }
    let press = split.press();
    let accepted_step = ladder_step && s.ladder != 0 && split.step() <= 2;
    if dodged(split, plain) {
        if (s.x, s.y) != (press.x, press.y) && !accepted_step {
            faults.push("position");
        }
    } else if (s.x, s.y) != (p.x, p.y) {
        if split.hit() || s.health() < p.health() {
            faults.push("position-split-hit");
        } else if !accepted_step {
            faults.push("position");
        }
    }
    if split.frames[0].ladder != 0 && s.ladder == 0 && p.ladder != 0 {
        faults.push("ladder");
    }
    if s.doorway != p.doorway {
        faults.push("doorway");
    }
    if s.health() < p.health() {
        faults.push("hurt");
    }
    if s.keys < p.keys || s.bombs < p.bombs {
        faults.push("keys-bombs");
    }
    faults
}

/// Where a decision stood (the audit's rows), the first that holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Held by a Like-Like or knocked back.
    Other,
    /// On the laid ladder (`$64`).
    Ladder,
    /// Mode not 5: a cave or a cellar.
    CaveCellar,
    /// A dungeon's doorway (`$53` set) or within 16 px of a doorway's mouth and 8 px of its line (X `$78` near the Y
    /// bounds `$5E`/`$BD`, Y `$8D` near the X bounds `$21`/`$D0`).
    DoorStrip,
    /// Overworld, where `zelda::clips` offers a wrap (W/E edge rows).
    ScreenWrap,
    /// Overworld within 16 px of the screen's play bounds (X `$00`-`$F0`, Y `$3D`-`$DD`).
    OverworldEdge,
    OpenFloor,
}

impl Place {
    pub const ALL: [Place; 7] = [
        Place::OpenFloor,
        Place::DoorStrip,
        Place::Ladder,
        Place::CaveCellar,
        Place::OverworldEdge,
        Place::ScreenWrap,
        Place::Other,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Place::Other => "other",
            Place::Ladder => "ladder",
            Place::CaveCellar => "cave-cellar",
            Place::DoorStrip => "door-strip",
            Place::ScreenWrap => "screen-wrap",
            Place::OverworldEdge => "overworld-edge",
            Place::OpenFloor => "open-floor",
        }
    }

    pub fn of(state: &GameView) -> Place {
        let (x, y) = (state.link.position.x, state.link.position.y);
        const NEAR: i32 = 16;
        if state.link_held() || state.var(Var::LinkShoveDir) != 0 {
            Place::Other
        } else if state.var(Var::LadderSlot) != 0 {
            Place::Ladder
        } else if state.mode() != MODE_PLAY {
            Place::CaveCellar
        } else if state.level() > 0 {
            let door = state.var(Var::DoorwayDir) != 0
                || ((x - 0x78).abs() <= 8 && (y < 0x5E + NEAR || y > 0xBD - NEAR))
                || ((y - 0x8D).abs() <= 8 && (x < 0x21 + NEAR || x > 0xD0 - NEAR));
            if door { Place::DoorStrip } else { Place::OpenFloor }
        } else if [Direction::W, Direction::E].into_iter().any(|d| {
            clips::skip_target(state, d).is_some_and(|t| matches!(t.kind, SkipKind::Wrap | SkipKind::WrapExit))
        }) {
            Place::ScreenWrap
        } else if x < NEAR || x > 0xF0 - NEAR || y < 0x3D + NEAR || y > 0xDD - NEAR {
            Place::OverworldEdge
        } else {
            Place::OpenFloor
        }
    }
}

/// One audited (decision, d) or taken split, for people.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Example {
    pub replay: String,
    pub frame: u32,
    pub room: String,
    pub x: u8,
    pub y: u8,
    pub facing: String,
    pub kind: String,
    pub d: String,
    pub faults: Vec<String>,
    pub turn: Option<u32>,
    pub expected: Option<u32>,
    pub first_hit: Option<u32>,
    pub exec_turn: Option<u32>,
    /// The split's end against the plain swing's: position, health, mode/room, `$53`, `$64`; or the error.
    pub detail: String,
}

/// The faults a door can cause ([`faults`]).
const DOOR_FAULTS: [&str; 4] = ["doorway", "position", "mode-room", "keys-bombs"];

/// Link's place against the nearest dungeon doorway line, for the door table: `S off +1 in 6 toward` (the side, the
/// offset across the doorway's line from its mouth, X `$78` or Y `$8D`, the pixels in from the room's bound on that
/// side, `$5E`/`$BD`/`$21`/`$D0`, and d toward that side, away from it or across); None off every line (more than 16
/// px off it or 24 in) or outside a dungeon's play mode.
fn door_key(f: &FrameRec, d: Direction) -> Option<String> {
    if f.mode != MODE_PLAY || f.level == 0 {
        return None;
    }
    let (x, y) = (i32::from(f.x), i32::from(f.y));
    let sides = [
        (Direction::N, x - 0x78, y - 0x5E),
        (Direction::S, x - 0x78, 0xBD - y),
        (Direction::W, y - 0x8D, x - 0x21),
        (Direction::E, y - 0x8D, 0xD0 - x),
    ];
    let (side, off, dist) =
        sides.into_iter().filter(|&(_, off, dist)| off.abs() <= 16 && dist <= 24).min_by_key(|&(_, _, dist)| dist)?;
    let rel = if d == side {
        "toward"
    } else if d.opposite() == side {
        "away"
    } else {
        "across"
    };
    Some(format!("{} {rel} off {off:+} in {dist}", side.name()))
}

/// A cave's, a cellar's or a ladder's pair for the spot table: `cellar side-view N/S 3:0x0f`, `cave top-down W/E
/// 0:0x77:cave` (what, how the room is seen, d's axis, the room), `ladder dist +5 across 4:0x31 laid S` (Link's
/// offset from the laid ladder's point along its heading, `GameView::ladder_line`, or `off-line`; d along the ladder
/// or across it; the room; the way it was laid); None anywhere else.
fn spot_key(state: &GameView, f: &FrameRec, d: Direction) -> Option<String> {
    let axis = |d: Direction| if matches!(d, Direction::N | Direction::S) { "N/S" } else { "W/E" };
    if f.ladder != 0 {
        let Some((heading, offset, _)) = state.ladder_line() else {
            return Some(format!("ladder dist off-line {}", f.room_text()));
        };
        let along = if axis(d) == axis(heading) { "along" } else { "across" };
        Some(format!("ladder dist {offset:+} {along} {} laid {}", f.room_text(), heading.name()))
    } else {
        let (what, view) = match f.mode {
            MODE_CELLAR => ("cellar", "side-view"),
            MODE_CAVE => ("cave", "top-down"),
            MODE_CAVE_SHORTCUT => ("shortcut-cave", "top-down"),
            _ => return None,
        };
        Some(format!("{what} {view} {} {}", axis(d), f.room_text()))
    }
}

/// A cell of the table: its count and the faults of its pairs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Cell {
    pub n: u64,
    pub faults: BTreeMap<String, u64>,
    /// The pairs by their whole set of faults (`shoved+position`).
    #[serde(default)]
    pub combos: BTreeMap<String, u64>,
}

impl Cell {
    fn add(&mut self, other: &Cell) {
        self.n += other.n;
        for (k, v) in &other.faults {
            *self.faults.entry(k.clone()).or_default() += v;
        }
        for (k, v) in &other.combos {
            *self.combos.entry(k.clone()).or_default() += v;
        }
    }
}

/// A counterfactual audit of one or more replays. Cells by place, keyed `ok` (offered, worked), `fp` (offered,
/// misbehaved), `fn:<reason>` (refused, would have worked), `tn:<reason>` (refused, would misbehave), `void` (neither
/// the split nor the plain swing came out), `hit-both` (only a fight's faults, [`fight_both`], and the plain swing was
/// knocked back or hurt too); a reason is `split::Refusal`'s name, `direction` (the split is offered for the kind
/// but the plain swing not toward d) or `unexplained` (no split offered and no refusal).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Audit {
    pub replays: Vec<String>,
    pub decisions: u64,
    pub skipped: BTreeMap<String, u64>,
    pub audited: u64,
    /// Audited decisions by room.
    pub rooms: BTreeMap<String, u64>,
    /// The rooms each replay visited (its ROOM events).
    pub visited: BTreeMap<String, Vec<String>>,
    pub table: BTreeMap<String, BTreeMap<String, Cell>>,
    /// Up to [`EXAMPLES`] per `place|cell|fault set` (`+`-joined; empty: it worked), at most two of one decision.
    pub examples: BTreeMap<String, Vec<Example>>,
    /// Dungeon pairs near a doorway line by [`door_key`]: their count, their [`DOOR_FAULTS`] and `(offered)`.
    pub door: BTreeMap<String, Cell>,
    /// The cave, cellar and ladder pairs by [`spot_key`]: their count, every fault and `(offered)`.
    #[serde(default)]
    pub spots: BTreeMap<String, Cell>,
    /// The turn-frame faults by [`Judged::turn_why`].
    #[serde(default)]
    pub turns: BTreeMap<String, u64>,
    /// The pairs where Link's lock changed the rule's outcome ([`Judged::unlock`]), by outcome and whether they
    /// worked: `last locked frame: worked`.
    #[serde(default)]
    pub unlock: BTreeMap<String, u64>,
    /// Swung splits where the HP-drop judge and the executor's first sword hit disagree ([`Judged::disagree`]).
    #[serde(default)]
    pub disagree: BTreeMap<String, u64>,
    /// The position-only faults (no fight) by what moved Link ([`what_moved`]).
    #[serde(default)]
    pub moves: BTreeMap<String, u64>,
    /// Pairs whose end positions differ only because the plain swing was hit and the split wasn't ([`dodged`]; no
    /// fault), by place.
    #[serde(default)]
    pub dodged: BTreeMap<String, u64>,
    /// Up to [`EXAMPLES`] per `turns|`, `unlock|`, `disagree|`, `moves|` and `dodged|` key.
    #[serde(default)]
    pub diag_examples: BTreeMap<String, Vec<Example>>,
}

impl Audit {
    /// Counts `key` in the diagnostic map `which` (`turns`, `disagree`, `moves`) and keeps up to [`EXAMPLES`] of it.
    fn note(&mut self, which: &str, key: String, example: impl FnOnce() -> Example) {
        let map = match which {
            "turns" => &mut self.turns,
            "unlock" => &mut self.unlock,
            "disagree" => &mut self.disagree,
            "dodged" => &mut self.dodged,
            _ => &mut self.moves,
        };
        *map.entry(key.clone()).or_default() += 1;
        let list = self.diag_examples.entry(format!("{which}|{key}")).or_default();
        if list.len() < EXAMPLES {
            list.push(example());
        }
    }

    /// Counts a pair in its cell and keeps it as an example while the cell has fewer than [`EXAMPLES`], at most two of
    /// one decision (`frame`).
    fn record(&mut self, place: Place, key: String, faults: &[&str], frame: u32, example: impl FnOnce() -> Example) {
        let cell = self.table.entry(place.name().to_owned()).or_default().entry(key.clone()).or_default();
        cell.n += 1;
        for f in faults {
            *cell.faults.entry((*f).to_owned()).or_default() += 1;
        }
        let combo = faults.join("+");
        if !faults.is_empty() {
            *cell.combos.entry(combo.clone()).or_default() += 1;
        }
        let examples = self.examples.entry(format!("{}|{key}|{combo}", place.name())).or_default();
        if examples.len() < EXAMPLES && examples.iter().filter(|e| e.frame == frame).count() < 2 {
            examples.push(example());
        }
    }

    /// Every place's cells summed.
    pub fn overall(&self) -> BTreeMap<String, Cell> {
        let mut all: BTreeMap<String, Cell> = BTreeMap::new();
        for cells in self.table.values() {
            for (key, cell) in cells {
                all.entry(key.clone()).or_default().add(cell);
            }
        }
        all
    }

    fn merge(&mut self, other: &Audit) {
        self.replays.extend(other.replays.iter().cloned());
        self.decisions += other.decisions;
        self.audited += other.audited;
        for (k, v) in &other.skipped {
            *self.skipped.entry(k.clone()).or_default() += v;
        }
        for (k, v) in &other.rooms {
            *self.rooms.entry(k.clone()).or_default() += v;
        }
        self.visited.extend(other.visited.iter().map(|(k, v)| (k.clone(), v.clone())));
        for (place, cells) in &other.table {
            let mine = self.table.entry(place.clone()).or_default();
            for (key, cell) in cells {
                mine.entry(key.clone()).or_default().add(cell);
            }
        }
        for (key, cell) in &other.door {
            self.door.entry(key.clone()).or_default().add(cell);
        }
        for (key, cell) in &other.spots {
            self.spots.entry(key.clone()).or_default().add(cell);
        }
        for (map, theirs) in [
            (&mut self.turns, &other.turns),
            (&mut self.unlock, &other.unlock),
            (&mut self.disagree, &other.disagree),
            (&mut self.moves, &other.moves),
            (&mut self.dodged, &other.dodged),
        ] {
            for (k, v) in theirs {
                *map.entry(k.clone()).or_default() += v;
            }
        }
    }
}

/// `ok 1234, fp 5, fn 67 (door 60, ladder 7), tn 8 (cave 8)`.
fn cell_line(cells: &BTreeMap<String, Cell>) -> String {
    let n = |k: &str| cells.get(k).map_or(0, |c| c.n);
    let (fneg, fn_parts) = by_reason(cells, "fn:");
    let (tneg, tn_parts) = by_reason(cells, "tn:");
    format!("ok {}, fp {}, fn {fneg} ({fn_parts}), tn {tneg} ({tn_parts}), void {}", n("ok"), n("fp"), n("void"))
}

/// Where a replay recorded from a named state file finds it (`tfreplay::Player::open`).
type Resolve<'a> = &'a dyn Fn(&str) -> std::io::Result<Vec<u8>>;

/// Runs one input frame of the replay, keeping `watch` as a session's machine would (`Machine::step`).
fn step(player: &mut tfreplay::Player, watch: &mut Watch) -> Result<bool> {
    Ok(player.step_watched(false, &mut |nes, at| match at {
        tfreplay::Watch::Loaded => watch.reset(),
        tfreplay::Watch::After => watch.frame_with_tiles(nes.ram(), Some(&nes.prg_ram()[..])),
        tfreplay::Watch::Before => {}
    })?)
}

/// The rooms a replay's ROOM events name, in first-visit order.
fn visited(replay: &tfreplay::Replay) -> Vec<String> {
    let mut rooms: Vec<String> = Vec::new();
    for e in replay.events().filter_map(|e| e.ok()) {
        if let tfreplay::Event::Room { level, room, in_cave, .. } = e.event {
            let text = room_text(level, room, in_cave);
            if !rooms.contains(&text) {
                rooms.push(text);
            }
        }
    }
    rooms
}

/// The session the counterfactual plays in, with the frame sink that fills `seen`.
struct Lab {
    session: Session<Core>,
    seen: Arc<Mutex<Vec<FrameRec>>>,
}

impl Lab {
    fn new(rom: &Arc<Rom>) -> Lab {
        let mut session = Session::new(Core::new(rom.clone()), Arc::new(GameMap::builtin()));
        session.look_ahead = LookAhead::Off;
        session.set_split_swings(true);
        let seen = Arc::new(Mutex::new(Vec::with_capacity(256)));
        let sink = seen.clone();
        session.set_frame_sink(Some(Box::new(move |n: &Core| {
            sink.lock().expect("sink").push(FrameRec::read(n.nes.ram()));
        })));
        Lab { session, seen }
    }

    fn play(&mut self, action: Action, start: FrameRec) -> Played {
        {
            let mut seen = self.seen.lock().expect("sink");
            seen.clear();
            seen.push(start);
        }
        let result = self.session.act(action);
        let frames = self.seen.lock().expect("sink").clone();
        match result {
            Ok(change) => Played {
                frames,
                exec_turn: change.split.and_then(|s| s.play.turn).map(|(f, _)| f),
                error: None,
            },
            Err(e) => Played { frames, exec_turn: None, error: Some(e.to_string()) },
        }
    }
}

/// The counterfactual audit of one replay ([`AuditCmd::Counterfactual`]).
pub fn counterfactual(rom: &Arc<Rom>, path: &Path, resolve: Resolve<'_>, limit: Option<usize>) -> Result<Audit> {
    let name = path.display().to_string();
    let replay = crate::read_replay(path)?;
    let decisions: Vec<u32> = replay.decisions()?.map(|d| d.map(|d| d.frame)).collect::<Result<_, _>>()?;
    let mut audit = Audit { replays: vec![name.clone()], ..Audit::default() };
    audit.visited.insert(name.clone(), visited(&replay));
    let mut player = tfreplay::Player::open(rom.clone(), replay, resolve)?;
    let mut watch = Watch::default();
    let mut lab = Lab::new(rom);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let load = LoadOptions { controllable: true, ..LoadOptions::default() };
    let total = decisions.len();
    for (index, &frame) in decisions.iter().enumerate() {
        if index % 2000 == 0 {
            eprintln!("{name}: decision {index}/{total} (frame {frame}), {} audited", audit.audited);
        }
        while player.frame() < frame {
            step(&mut player, &mut watch)?;
        }
        audit.decisions += 1;
        let ram = player.nes().ram();
        let mode = ram[MODE];
        let skip = if ram[INV_SWORD] == 0 {
            Some("no-sword")
        } else if !matches!(ram[MODE], MODE_PLAY | MODE_CELLAR | MODE_CAVE | MODE_CAVE_SHORTCUT) {
            Some("not-in-play")
        } else {
            None
        };
        if let Some(skip) = skip {
            *audit.skipped.entry(skip.to_owned()).or_default() += 1;
            continue;
        }
        lab.session.load_watched(&player.nes().snapshot(), &watch, &load, &mut rng)?;
        if audit_decision(&mut lab, &mut audit, &name, frame) {
            audit.audited += 1;
        } else {
            let key = if mode == MODE_PLAY { "no-swing".to_owned() } else { format!("no-swing (mode ${mode:02X})") };
            *audit.skipped.entry(key).or_default() += 1;
        }
        if limit.is_some_and(|l| audit.audited as usize >= l) {
            break;
        }
    }
    Ok(audit)
}

/// `tf split-audit trace`: the decision at `frame` loaded as the counterfactual loads it, its split toward `d` and the
/// plain swing toward `d.opposite()` played, and every frame of each printed: the swing frame, Link's state `$AC`,
/// counter `$3D0`, shove `$C0`, hold `$512`, place and facing, the frame counter `$15`, and every object slot's type,
/// place and state (`$AC + slot`).
pub fn trace(
    rom: &Arc<Rom>,
    path: &Path,
    resolve: Resolve<'_>,
    frame: u32,
    d: Direction,
    kind: Option<ActionKind>,
) -> Result<String> {
    use std::fmt::Write;
    let replay = crate::read_replay(path)?;
    let mut player = tfreplay::Player::open(rom.clone(), replay, resolve)?;
    let mut watch = Watch::default();
    while player.frame() < frame {
        anyhow::ensure!(step(&mut player, &mut watch)?, "the replay ends before frame {frame}");
    }
    let mut session = Session::new(Core::new(rom.clone()), Arc::new(GameMap::builtin()));
    session.look_ahead = LookAhead::Off;
    session.set_split_swings(true);
    let load = LoadOptions { controllable: true, ..LoadOptions::default() };
    session.load_watched(&player.nes().snapshot(), &watch, &load, &mut ChaCha8Rng::seed_from_u64(0))?;
    // Each frame's buttons (the emulator's log) and RAM after it.
    session.nes_mut().log = Some(Vec::new());
    let rams: Arc<Mutex<Vec<(u8, Box<[u8; 0x800]>)>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = rams.clone();
    session.set_frame_sink(Some(Box::new(move |n: &Core| {
        let buttons = n.log.as_ref().and_then(|l| l.last().copied()).unwrap_or(0);
        sink.lock().expect("sink").push((buttons, Box::new(*n.nes.ram())));
    })));
    let state = session.state().clone();
    let mask = *session.mask();
    let kind = kind.unwrap_or(if mask.kind[ActionKind::Beams.index()] { ActionKind::Beams } else { ActionKind::Sword });
    let start = FrameRec::read(&state.ram()[..0x800]);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} f{frame} {} ({},{}) facing {}: {} split offered {}, refusal {:?}, place {}",
        path.display(),
        start.room_text(),
        start.x,
        start.y,
        Direction::from_ram_value(start.link_dir).name(),
        kind.name(),
        mask.allows_split(kind) && mask.directions(kind).contains(&d),
        split::refusal(&mask, &state, kind, &state.fenced_clocks()).map(|r| r.name()),
        Place::of(&state).name()
    );
    let checkpoint = session.checkpoint();
    for action in [Action::split(kind, d)?, Action::new(kind, d.opposite(), 0)?] {
        session.resume(&checkpoint);
        {
            let mut seen = rams.lock().expect("sink");
            seen.clear();
            seen.push((0, Box::new(*session.nes().nes.ram())));
        }
        let result = session.act(action);
        let frames = rams.lock().expect("sink").clone();
        let played = match &result {
            Ok(change) => format!("executor turn {:?}", change.split.as_ref().and_then(|s| s.play.turn)),
            Err(e) => format!("error {e}"),
        };
        let _ = writeln!(out, "\n== {action}: {played}");
        if action.form == zelda::Form::Split {
            let recs: Vec<FrameRec> = frames.iter().map(|(_, r)| FrameRec::read(&r[..])).collect();
            let j = judge(&recs, d);
            let _ = writeln!(out, "judged: faults {:?}; {}", j.faults(), j.turn_why().unwrap_or_default());
            let _ = writeln!(out, "{j:?}");
        }
        let _ = writeln!(
            out,
            "  i pad  swing $AC $3D0 $B9 $3DD $C0 $512 link(x,y,dir) $15 hearts | slot:type(x,y) state"
        );
        for (i, (pad, r)) in frames.iter().enumerate() {
            let swing = split::swing_frame(&r[..]).map_or_else(|| "-".to_owned(), |n| n.to_string());
            let slots: Vec<String> = (1..=11usize)
                .filter(|&s| r[0x34F + s] != 0)
                .map(|s| format!("s{s}:{:02x}({},{}) {:02x}", r[0x34F + s], r[0x70 + s], r[0x84 + s], r[0xAC + s]))
                .collect();
            let pressed: Vec<&str> = [(0x10, "U"), (0x20, "D"), (0x40, "L"), (0x80, "R"), (0x01, "A"), (0x02, "B")]
                .iter()
                .filter(|&&(bit, _)| pad & bit != 0)
                .map(|&(_, name)| name)
                .collect();
            let dpad = if pressed.is_empty() { "-".to_owned() } else { pressed.join("+") };
            let _ = writeln!(
                out,
                "{i:3} {dpad:<4} {swing:>5} {:02x}  {:02x}   {:02x}  {:02x}  {:02x}  {:02x}  ({},{},{}) {:02x}  {:02x}/{:02x} | {}",
                r[0xAC],
                r[0x3D0],
                r[0xB9],
                r[0x3DD],
                r[0xC0],
                r[0x512],
                r[0x70],
                r[0x84],
                Direction::from_ram_value(r[0x98]).name(),
                r[0x15],
                r[0x66F],
                r[0x670],
                slots.join(" ")
            );
        }
    }
    Ok(out)
}

/// Audits the loaded decision in every direction; false where the mask offers neither SWORD nor BEAMS.
fn audit_decision(lab: &mut Lab, audit: &mut Audit, name: &str, frame: u32) -> bool {
    let state = lab.session.state().clone();
    let mask = *lab.session.mask();
    let kind = if mask.kind[ActionKind::Beams.index()] {
        ActionKind::Beams
    } else if mask.kind[ActionKind::Sword.index()] {
        ActionKind::Sword
    } else {
        return false;
    };
    let start = FrameRec::read(&state.ram()[..0x800]);
    let place = Place::of(&state);
    *audit.rooms.entry(start.room_text()).or_default() += 1;
    let refusal = split::refusal(&mask, &state, kind, &state.fenced_clocks());
    let directions = mask.directions(kind);
    let checkpoint = lab.session.checkpoint();
    let tiles = tiles_under(&state);
    for d in Direction::CARDINALS {
        let offered = mask.allows_split(kind) && directions.contains(&d);
        lab.session.resume(&checkpoint);
        let plain = lab.play(Action::new(kind, d.opposite(), 0).expect("a plain swing"), start);
        lab.session.resume(&checkpoint);
        let split = lab.play(Action::split(kind, d).expect("a split"), start);
        let j = judge(&split.frames, d);
        let ladder_step = start.ladder != 0
            && state.ladder_line().is_some_and(|(_, offset, _)| split::LADDER_SPLIT.contains(&offset.abs()));
        let faults = faults(&split, &plain, &j, ladder_step);
        let worked = faults.is_empty();
        let key = if faults == ["void"] {
            "void".to_owned()
        } else if fight_both(&faults, &split, &plain) {
            "hit-both".to_owned()
        } else if offered {
            (if worked { "ok" } else { "fp" }).to_owned()
        } else {
            let reason = if !mask.allows_split(kind) {
                refusal.map_or("unexplained", |r| r.name())
            } else {
                "direction"
            };
            format!("{}:{reason}", if worked { "fn" } else { "tn" })
        };
        if let Some(door) = door_key(&start, d).filter(|_| faults != ["void"]) {
            let cell = audit.door.entry(door).or_default();
            cell.n += 1;
            for f in faults.iter().copied().filter(|f| DOOR_FAULTS.contains(f)).chain(offered.then_some("(offered)")) {
                *cell.faults.entry(f.to_owned()).or_default() += 1;
            }
        }
        if let Some(spot) = spot_key(&state, &start, d).filter(|_| faults != ["void"]) {
            // How far the split moved Link, and whether it took the ladder away, beside the faults.
            let (end, step) = (split.end(), split.step());
            let notes = [
                offered.then_some("(offered)"),
                (step > 2).then_some("(split moved >2px)"),
                (offered && step > 2).then_some("(offered, moved >2px)"),
                (offered && start.ladder != 0 && end.ladder == 0).then_some("(offered, ladder lost)"),
                (offered && faults.is_empty()).then_some("(offered, worked)"),
                (ladder_step && end.ladder != 0 && (1..=2).contains(&step) && !faults.contains(&"position"))
                    .then_some("(ladder step 1-2px accepted)"),
            ];
            let cell = audit.spots.entry(spot).or_default();
            cell.n += 1;
            for f in faults.iter().copied().chain(notes.into_iter().flatten()) {
                *cell.faults.entry(f.to_owned()).or_default() += 1;
            }
        }
        let moved = faults.contains(&"position").then(|| what_moved(&split, &plain, d));
        let example = || {
            let (s, p) = (split.end(), plain.end());
            let mut detail = match &split.error {
                Some(e) => e.clone(),
                None => format!(
                    "end split ({},{}) plain ({},{}); health split {:#x} plain {:#x}; split moved {} plain {}; \
                     $53 split {} plain {}; $64 start {} split {} plain {}; plain swung {}; hit slot {:?} type {:02x?}; \
                     exec hit {:?} -> {:?}; {tiles}",
                    s.x,
                    s.y,
                    p.x,
                    p.y,
                    s.health(),
                    p.health(),
                    split.moved(),
                    plain.moved(),
                    s.doorway,
                    p.doorway,
                    start.ladder,
                    s.ladder,
                    p.ladder,
                    judge(&plain.frames, Direction::None).swung,
                    j.hit_slot,
                    j.hit_kind,
                    j.exec_hit,
                    j.exec_expected,
                ),
            };
            for note in [j.turn_why(), j.disagree.clone(), moved.clone()].into_iter().flatten() {
                detail += "; ";
                detail += &note;
            }
            Example {
                replay: name.to_owned(),
                frame,
                room: start.room_text(),
                x: start.x,
                y: start.y,
                facing: Direction::from_ram_value(start.link_dir).name().to_owned(),
                kind: kind.name().to_owned(),
                d: d.name().to_owned(),
                faults: faults.iter().map(|f| (*f).to_owned()).collect(),
                turn: j.turn,
                expected: j.expected,
                first_hit: j.first_hit,
                exec_turn: split.exec_turn,
                detail,
            }
        };
        if let Some(why) = j.turn_why() {
            audit.note("turns", why, example);
        }
        if let Some(unlock) = j.unlock {
            let outcome = if faults.is_empty() { "worked".to_owned() } else { faults.join("+") };
            audit.note("unlock", format!("{unlock}: {outcome}"), example);
        }
        if j.swung
            && let Some(disagree) = &j.disagree
        {
            let changes = if j.exec_expected != j.expected { " (changes the turn frame)" } else { "" };
            audit.note("disagree", format!("{disagree}{changes}"), example);
        }
        if (split.end().x, split.end().y) != (plain.end().x, plain.end().y) && dodged(&split, &plain) {
            audit.note("dodged", place.name().to_owned(), example);
        }
        if let Some(moved) = &moved {
            audit.note("moves", format!("{}: {moved}", place.name()), example);
        }
        audit.record(place, key, &faults, frame, example);
    }
    true
}

/// The room's tile codes under Link's feet: the row below his top-left tile, his column and the next.
fn tiles_under(state: &GameView) -> String {
    let (tc, tr) = state.link.position.tile();
    let at = |c: i32, r: i32| ((0..COLS).contains(&c) && (0..ROWS).contains(&r)).then(|| state.room().tile(c, r));
    format!("tiles under Link {:02x?} {:02x?}", at(tc, tr + 1), at(tc + 1, tr + 1))
}

/// What moved Link where the split's end position differs from the plain swing's with no fight in it: the first
/// frame the two part, which of them stepped there, which way against d, on which swing frame and in which state
/// (`$AC`): `split moved toward d (+1,+0) on swing frame 12, state $00`.
fn what_moved(split: &Played, plain: &Played, d: Direction) -> String {
    let (s, p) = (&split.frames, &plain.frames);
    let common = s.len().min(p.len());
    let i = (1..common).find(|&i| (s[i].x, s[i].y) != (p[i].x, p[i].y)).unwrap_or(common);
    let step = |f: &[FrameRec]| {
        f.get(i).map(|g| (i32::from(g.x) - i32::from(f[i - 1].x), i32::from(g.y) - i32::from(f[i - 1].y)))
    };
    let (who, frames, delta) = match (step(s), step(p)) {
        (Some(ds), _) if ds != (0, 0) => ("split", s, ds),
        (_, Some(dp)) if dp != (0, 0) => ("plain", p, dp),
        _ => ("split", s, (0, 0)),
    };
    let f = frames.get(i).unwrap_or_else(|| frames.last().expect("the start frame"));
    let (vx, vy) = match d {
        Direction::N => (0, -1),
        Direction::S => (0, 1),
        Direction::W => (-1, 0),
        _ => (1, 0),
    };
    let rel = match (delta.0 * vx + delta.1 * vy).signum() {
        1 => "toward d",
        -1 => "toward opp(d)",
        _ => "across d",
    };
    let when = f.swing.map_or_else(|| "after the swing".to_owned(), |n| format!("on swing frame {n}"));
    format!("{who} moved {rel} ({:+},{:+}) {when}, state ${:02x}", delta.0, delta.1, f.status)
}

/// The ladder rooms the audit should see (ladder places): 4:0x30, 1:0x33, 4:0x01.
const LADDER_ROOMS: [&str; 3] = ["4:0x30", "1:0x33", "4:0x01"];

/// `tf split-audit report DIR`: DIR's per-replay audits merged into `summary.json` and `summary.md`.
fn report(dir: &Path) -> Result<i32> {
    let mut audits = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json") && p.file_stem().is_some_and(|s| s != "summary"))
        .collect();
    files.sort();
    for file in &files {
        let audit: Audit = serde_json::from_slice(&std::fs::read(file)?).with_context(|| file.display().to_string())?;
        audits.push(audit);
    }
    anyhow::ensure!(!audits.is_empty(), "no audits in {}", dir.display());
    let mut all = Audit::default();
    for a in &audits {
        all.merge(a);
    }
    // Examples interleaved across the replays, up to EXAMPLES per cell and fault set (and per diagnostic key).
    all.examples = merged_examples(&audits, |a| &a.examples);
    all.diag_examples = merged_examples(&audits, |a| &a.diag_examples);
    std::fs::write(dir.join("summary.json"), serde_json::to_vec_pretty(&all)?)?;
    std::fs::write(dir.join("summary.md"), markdown(&all))?;
    println!("{}", cell_line(&all.overall()));
    println!("wrote {} and {}", dir.join("summary.json").display(), dir.join("summary.md").display());
    Ok(0)
}

fn breakdown(map: &BTreeMap<String, u64>) -> String {
    let mut parts: Vec<(&String, &u64)> = map.iter().collect();
    parts.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    parts.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")
}

/// The cells of `cells` whose key starts with `prefix`: their total and `reason n` breakdown.
fn by_reason(cells: &BTreeMap<String, Cell>, prefix: &str) -> (u64, String) {
    let reasons: BTreeMap<String, u64> = cells
        .iter()
        .filter_map(|(k, c)| k.strip_prefix(prefix).map(|r| (r.to_owned(), c.n)))
        .collect();
    (reasons.values().sum(), breakdown(&reasons))
}

fn markdown(a: &Audit) -> String {
    use std::fmt::Write;
    let mut md = String::new();
    let _ = writeln!(md, "# Split swing counterfactual audit\n");
    let _ = writeln!(
        md,
        "`tf split-audit counterfactual` + `report`: at every decision with the sword held and Link in play, the \
         mask's split offer (BEAMS where offered, else SWORD) for each ending direction d against the split d and the \
         plain swing toward `opposite(d)` played from the same state. A pair *works* when the swing started facing \
         `opposite(d)`, turned on the rule's frame (after the first start-side hit, >= 5, else 11), the blade faced d \
         from the turn to 11, and nothing differed from the plain swing (mode/room, end position, `$64`, `$53`, \
         health, keys/bombs). *hit (both)*: every fault a fight's (a knockback or a Like-Like's hold that kept or \
         delayed the turn, more health lost, an end position a knockback or hit of the split's moved; a split that \
         dodged what hit the plain swing is no fault) and the plain swing from the \
         same state was knocked back, held or hurt too: a fight's outcome, not the mask's. *void*: neither the split \
         nor the plain swing came out. \
         *FP not by the fight alone*: FP pairs with a fault other than the fight's.\n"
    );
    let _ = writeln!(md, "Replays: {}\n", a.replays.join(", "));
    let skipped = breakdown(&a.skipped);
    let _ = writeln!(md, "Decisions {}, audited {} (skipped: {skipped}); pairs = audited x 4.\n", a.decisions, a.audited);
    let _ = writeln!(md, "## Confusion table (pairs: decision x ending direction)\n");
    let _ = writeln!(
        md,
        "| place | pairs | offered & worked | offered & misbehaved (FP) | FP not by the fight alone | refused & would \
         work (FN) | refused & would misbehave | hit (both): a fight's, the plain swing hit too | void (neither swung) |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---|---|---:|---:|");
    let overall = a.overall();
    let empty = BTreeMap::new();
    let rows: Vec<(&str, &BTreeMap<String, Cell>)> = Place::ALL
        .iter()
        .map(|p| (p.name(), a.table.get(p.name()).unwrap_or(&empty)))
        .chain(std::iter::once(("**all**", &overall)))
        .collect();
    for (name, cells) in &rows {
        let n = |k: &str| cells.get(k).map_or(0, |c| c.n);
        let (fneg, fn_parts) = by_reason(cells, "fn:");
        let (tneg, tn_parts) = by_reason(cells, "tn:");
        let pairs: u64 = cells.values().map(|c| c.n).sum();
        // FP pairs with a fault other than the fight's ([`COMBAT_FAULTS`]).
        let mechanical: u64 = cells.get("fp").map_or(0, |c| {
            c.combos.iter().filter(|(set, _)| set.split('+').any(|f| !COMBAT_FAULTS.contains(&f))).map(|(_, n)| n).sum()
        });
        let _ = writeln!(
            md,
            "| {name} | {pairs} | {} | {} | {mechanical} | {fneg} ({fn_parts}) | {tneg} ({tn_parts}) | {} | {} |",
            n("ok"),
            n("fp"),
            n("hit-both"),
            n("void")
        );
    }
    let _ = writeln!(md, "\n## Faults by cell\n");
    for (name, cells) in &rows {
        for (key, cell) in cells.iter() {
            if !cell.faults.is_empty() {
                let _ = writeln!(md, "- {name} `{key}` ({}): {}", cell.n, breakdown(&cell.faults));
                let _ = writeln!(md, "  - as sets: {}", breakdown(&cell.combos));
            }
        }
    }
    let _ = writeln!(md, "\n## Examples (up to {EXAMPLES} per non-empty cell, across its fault sets; 3 for `ok`)\n");
    for place in Place::ALL {
        let prefix = format!("{}|", place.name());
        let mut cells: BTreeMap<&str, Vec<&Vec<Example>>> = BTreeMap::new();
        for (key, list) in a.examples.iter().filter(|(k, _)| k.starts_with(&prefix)) {
            cells.entry(key[prefix.len()..].split('|').next().unwrap_or("")).or_default().push(list);
        }
        for (cell, lists) in cells {
            let take = if cell == "ok" { 3 } else { EXAMPLES };
            let _ = writeln!(md, "### {} `{cell}`\n", place.name());
            for e in interleave(&lists, take) {
                let _ = writeln!(md, "- {}", example_line(e));
            }
            let _ = writeln!(md);
        }
    }
    door_table(&mut md, &a.door);
    let _ = writeln!(md, "## Caves, cellars and ladders (`spot_key`)\n");
    let _ = writeln!(md, "By what, view and d's axis (or along/across the ladder): pairs; faults and `(offered)`:\n");
    let mut rollup: BTreeMap<String, Cell> = BTreeMap::new();
    for (key, cell) in &a.spots {
        let group: Vec<&str> = key.split_whitespace().take(3).collect();
        rollup.entry(group.join(" ")).or_default().add(cell);
    }
    for (key, cell) in &rollup {
        let _ = writeln!(md, "- **{key}**: {} pairs; {}", cell.n, breakdown(&cell.faults));
    }
    let _ = writeln!(md, "\nBy room:\n");
    for (key, cell) in &a.spots {
        let _ = writeln!(md, "- {key}: {} pairs; {}", cell.n, breakdown(&cell.faults));
    }
    let _ = writeln!(md);
    for (which, title, map) in [
        ("unlock", "Out of the lock at the hit rule's frame (the lock's own row): outcome", &a.unlock),
        ("turns", "Turn-frame faults: the executor's turn, the rule's, why", &a.turns),
        ("disagree", "The HP-drop judge against the executor's first sword hit (`m.hits`), swung splits", &a.disagree),
        ("moves", "Position-only faults (no fight): what moved Link", &a.moves),
        ("dodged", "The split dodged (only the plain swing was hit; no fault), by place", &a.dodged),
    ] {
        let _ = writeln!(md, "## {title}\n");
        let mut rows: Vec<(&String, &u64)> = map.iter().collect();
        rows.sort_by(|x, y| y.1.cmp(x.1).then(x.0.cmp(y.0)));
        for (key, n) in rows {
            let _ = writeln!(md, "- {n}: {key}");
            for e in a.diag_examples.get(&format!("{which}|{key}")).into_iter().flatten().take(3) {
                let _ = writeln!(md, "  - {}", example_line(e));
            }
        }
        let _ = writeln!(md);
    }
    let _ = writeln!(md, "## Rooms\n");
    for (replay, rooms) in &a.visited {
        let ladders: Vec<&str> = LADDER_ROOMS.iter().copied().filter(|r| rooms.iter().any(|v| v == r)).collect();
        let levels: std::collections::BTreeSet<&str> =
            rooms.iter().filter_map(|r| r.split(':').next()).collect();
        let _ = writeln!(
            md,
            "- {replay}: {} rooms, levels {}, ladder rooms {}",
            rooms.len(),
            levels.into_iter().collect::<Vec<_>>().join(","),
            ladders.join(" ")
        );
    }
    let _ = writeln!(md, "\nAudited decisions by room (top 40):\n");
    let mut rooms: Vec<(&String, &u64)> = a.rooms.iter().collect();
    rooms.sort_by(|x, y| y.1.cmp(x.1));
    let _ = writeln!(md, "{}", rooms.iter().take(40).map(|(r, n)| format!("{r} {n}")).collect::<Vec<_>>().join(", "));
    md
}

/// An example in a line: `00001001-win.tfreplay f6750 3:0x7b (121,93) facing E BEAMS N SPLIT: [faults] ...; detail`.
fn example_line(e: &Example) -> String {
    format!(
        "{} f{} {} ({},{}) facing {} {} {} SPLIT: [{}] turn {:?} expected {:?} first hit {:?} exec {:?}; {}",
        Path::new(&e.replay).file_name().map_or_else(|| e.replay.clone(), |f| f.to_string_lossy().into_owned()),
        e.frame,
        e.room,
        e.x,
        e.y,
        e.facing,
        e.kind,
        e.d,
        e.faults.join(", "),
        e.turn,
        e.expected,
        e.first_hit,
        e.exec_turn,
        e.detail
    )
}

/// The examples of `audits` (`get`: which map) by key, interleaved across the replays, up to [`EXAMPLES`] a key.
fn merged_examples(
    audits: &[Audit],
    get: fn(&Audit) -> &BTreeMap<String, Vec<Example>>,
) -> BTreeMap<String, Vec<Example>> {
    let keys: std::collections::BTreeSet<&String> = audits.iter().flat_map(|a| get(a).keys()).collect();
    keys.into_iter()
        .map(|key| {
            let lists: Vec<&Vec<Example>> = audits.iter().filter_map(|a| get(a).get(key)).collect();
            (key.clone(), interleave(&lists, EXAMPLES).into_iter().cloned().collect())
        })
        .collect()
}

/// Up to `take` of `lists`' items, the first of each list, then the second of each, and so on.
fn interleave<'a, T>(lists: &[&'a Vec<T>], take: usize) -> Vec<&'a T> {
    let mut picked = Vec::new();
    for i in 0..lists.iter().map(|l| l.len()).max().unwrap_or(0) {
        for list in lists {
            if picked.len() < take
                && let Some(item) = list.get(i)
            {
                picked.push(item);
            }
        }
    }
    picked
}

/// The door table's lines: every place near a doorway line where a door fault ([`DOOR_FAULTS`]) happened, and per side
/// and turn the envelope of those places (largest offset off the line, deepest in from the bound) with the pairs
/// inside it that had none.
fn door_table(md: &mut String, door: &BTreeMap<String, Cell>) {
    use std::fmt::Write;
    let parse = |key: &str| -> Option<(String, String, i32, i32)> {
        let p: Vec<&str> = key.split_whitespace().collect();
        Some((p.first()?.to_string(), p.get(1)?.to_string(), p.get(3)?.parse().ok()?, p.get(5)?.parse().ok()?))
    };
    let faulted = |c: &Cell| DOOR_FAULTS.iter().any(|f| c.faults.contains_key(*f));
    let mut rows: Vec<((String, String, i32, i32), &Cell)> =
        door.iter().filter_map(|(k, c)| Some((parse(k)?, c))).collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let _ = writeln!(md, "## Doors: places near a dungeon doorway line with a door fault\n");
    let _ = writeln!(
        md,
        "`side turn off O in I`: the doorway's side, d toward it / away / across, O px off the doorway's line (X $78, \
         Y $8D), I px in from the bound ($5E, $BD, $21, $D0).\n"
    );
    let mut envelopes: BTreeMap<(String, String), (i32, i32)> = BTreeMap::new();
    for ((side, rel, off, dist), cell) in rows.iter().filter(|(_, c)| faulted(c)) {
        let _ = writeln!(md, "- {side} {rel} off {off:+} in {dist}: {} pairs; {}", cell.n, breakdown(&cell.faults));
        let e = envelopes.entry((side.clone(), rel.clone())).or_insert((0, i32::MIN));
        *e = (e.0.max(off.abs()), e.1.max(*dist));
    }
    let _ = writeln!(md, "\nEnvelopes (|off| <= O, in <= I) and the pairs inside them with no door fault:\n");
    for ((side, rel), (off, dist)) in &envelopes {
        let (mut clean, mut all) = (0, 0);
        for ((s, r, o, i), cell) in &rows {
            if s == side && r == rel && o.abs() <= *off && i <= dist {
                all += cell.n;
                if !faulted(cell) {
                    clean += cell.n;
                }
            }
        }
        let _ = writeln!(md, "- {side} {rel}: |off| <= {off}, in <= {dist}: {all} pairs, {clean} in places with no fault");
    }
    let _ = writeln!(md);
}

/// Splits taken in one replay, judged from its frames ([`AuditCmd::Taken`]).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TakenReport {
    pub replay: String,
    /// The replay's META names the forms (a replay without `actions.forms` has plain swings only).
    pub forms: bool,
    pub splits: u64,
    pub works: u64,
    pub faults: BTreeMap<String, u64>,
    /// Swing frames the turns landed on, and the rule's frames.
    pub turns: BTreeMap<String, u64>,
    pub expected: BTreeMap<String, u64>,
    /// By room: (splits, works).
    pub rooms: BTreeMap<String, (u64, u64)>,
    /// Up to [`EXAMPLES`] per fault, and [`EXAMPLES`] that worked.
    pub examples: BTreeMap<String, Vec<Example>>,
}

/// The frames a step runs at most (a split's step is ~30).
const MAX_STEP_FRAMES: u32 = 400;

/// The taken audit of one replay.
pub fn taken(rom: &Arc<Rom>, name: &str, replay: tfreplay::Replay, resolve: Resolve<'_>) -> Result<TakenReport> {
    let names = tfreplay::Names::of(&replay.meta()?);
    let split_form = |kind: usize, third: usize| names.forms(kind).get(third).is_some_and(|f| f == "SPLIT");
    let decisions: Vec<(u32, [u8; 3])> =
        replay.decisions()?.map(|d| d.map(|d| (d.frame, d.action))).collect::<Result<_, _>>()?;
    let mut report = TakenReport {
        replay: name.to_owned(),
        forms: (0..tfreplay::actions::KINDS.len()).any(|k| !names.forms(k).is_empty()),
        ..TakenReport::default()
    };
    let frames = replay.frames();
    let mut player = tfreplay::Player::open(rom.clone(), replay, resolve)?;
    for (i, &(frame, [kind, dir, third])) in decisions.iter().enumerate() {
        let swing = [ActionKind::Sword.index(), ActionKind::Beams.index()].contains(&usize::from(kind));
        if !swing || !split_form(usize::from(kind), usize::from(third)) {
            continue;
        }
        let Some(d) = tfreplay::actions::DIRECTIONS
            .get(usize::from(dir))
            .and_then(|n| Direction::from_name(n))
            .filter(|d| d.is_cardinal())
        else {
            continue;
        };
        player.seek(frame)?;
        let start = FrameRec::read(player.nes().ram());
        let end = decisions.get(i + 1).map_or(frames, |&(f, _)| f).min(frame + MAX_STEP_FRAMES);
        let mut recs = vec![start];
        while player.frame() < end && player.step(false)? {
            recs.push(FrameRec::read(player.nes().ram()));
        }
        let j = judge(&recs, d);
        let faults = j.faults();
        report.splits += 1;
        let room = report.rooms.entry(start.room_text()).or_default();
        room.0 += 1;
        if let Some(t) = j.turn {
            *report.turns.entry(t.to_string()).or_default() += 1;
        }
        *report.expected.entry(format!("{:?}", j.expected)).or_default() += 1;
        if faults.is_empty() {
            report.works += 1;
            room.1 += 1;
        }
        for f in &faults {
            *report.faults.entry((*f).to_owned()).or_default() += 1;
        }
        let key = faults.first().copied().unwrap_or("works");
        let list = report.examples.entry(key.to_owned()).or_default();
        if list.len() < EXAMPLES {
            list.push(Example {
                replay: name.to_owned(),
                frame,
                room: start.room_text(),
                x: start.x,
                y: start.y,
                facing: Direction::from_ram_value(start.link_dir).name().to_owned(),
                kind: ActionKind::from_index(usize::from(kind)).map_or("?", |k| k.name()).to_owned(),
                d: d.name().to_owned(),
                faults: faults.iter().map(|f| (*f).to_owned()).collect(),
                turn: j.turn,
                expected: j.expected,
                first_hit: j.first_hit,
                exec_turn: None,
                detail: String::new(),
            });
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zelda::Change;

    const X: u16 = 0x70;
    const Y: u16 = 0x84;
    const DIR: u16 = 0x98;
    const HP: u16 = 0x485;
    const FLASH: u16 = 0x4F0;
    const GRID: u16 = 0x394;
    const CLOCK: u16 = 0x66C;

    /// The lab of `zelda/tests/split_directions.rs`: level 2 room `$1E` (Red Goriyas) run into play, the sword given,
    /// the clock on, Link at (`$78`, `$8D`) facing `facing`; the first monster 16 px toward `facing`, the second 16 px
    /// the other way, the rest parked in the corner. None without the ROM.
    fn lab(facing: Direction) -> Option<(Arc<Rom>, Session<Core>)> {
        let rom = Rom::from_ines(&test_rom::bytes()?).expect("the ROM");
        let bytes = std::fs::read(test_rom::repo().join("triforce/states/2_1es_0.state")).expect("2_1es_0");
        let state = ::zcore::state_file::decode(&rom, &bytes).expect("state").machine;
        let mut s = Session::new(Core::new(rom.clone()), Arc::new(GameMap::builtin()));
        s.look_ahead = LookAhead::Off;
        s.load(&state, &LoadOptions::default(), &mut ChaCha8Rng::seed_from_u64(0)).unwrap();
        s.press(0, 90);
        let monsters: Vec<u16> = (1..=0xBu16).filter(|&i| s.nes().ram()[0x34F + usize::from(i)] != 0).collect();
        let nes = s.nes_mut();
        nes.poke(INV_SWORD as u16, 1);
        nes.poke(CLOCK, 1);
        nes.poke(X, 0x78);
        nes.poke(Y, 0x8D);
        nes.poke(DIR, facing.value());
        nes.poke(GRID, 0);
        let (dx, dy): (i16, i16) = match facing {
            Direction::N => (0, -16),
            Direction::S => (0, 16),
            Direction::W => (-16, 0),
            _ => (16, 0),
        };
        for (i, &slot) in monsters.iter().enumerate() {
            let (x, y) = match i {
                0 => (0x78 + dx, 0x8D + dy),
                1 => (0x78 - dx, 0x8D - dy),
                _ => (0xD0, 0xBD),
            };
            nes.poke(X + slot, x as u8);
            nes.poke(Y + slot, y as u8);
            nes.poke(HP + slot, 0xF0);
            nes.poke(FLASH + slot, 0);
        }
        s.press(0, 1);
        Some((rom, s))
    }

    fn played(s: &mut Session<Core>, action: Action) -> (Vec<FrameRec>, Change) {
        let seen = Arc::new(Mutex::new(vec![FrameRec::read(s.nes().ram())]));
        let sink = seen.clone();
        s.set_frame_sink(Some(Box::new(move |n: &Core| sink.lock().unwrap().push(FrameRec::read(n.nes.ram())))));
        let change = s.act(action).unwrap();
        s.set_frame_sink(None);
        let frames = seen.lock().unwrap().clone();
        (frames, change)
    }

    /// A split with a monster on each side: the first side hit on 4, the turn on 5, the blade the second way after;
    /// the plain swing from the same state never turns.
    #[test]
    fn the_judge_on_a_real_split_and_a_plain_swing() {
        let Some((_, mut s)) = lab(Direction::N) else { return };
        let start = s.checkpoint();
        let (frames, change) = played(&mut s, Action::split(ActionKind::Sword, Direction::S).unwrap());
        let j = judge(&frames, Direction::S);
        assert_eq!((j.first_hit, j.expected, j.turn), (Some(4), Some(5), Some(5)), "{j:?}");
        assert_eq!((j.exec_hit, j.exec_expected, j.disagree.as_deref()), (Some(4), Some(5), None), "{j:?}");
        assert!(j.faults().is_empty(), "{j:?}");
        assert_eq!(change.split.unwrap().play.turn.map(|t| t.0), j.turn);
        s.resume(&start);
        let (frames, _) = played(&mut s, Action::new(ActionKind::Sword, Direction::N, 0).unwrap());
        let j = judge(&frames, Direction::S);
        assert_eq!(j.faults(), ["no-turn"], "{j:?}");
    }

    /// A replay recorded from the lab: a SPLIT decision (judged, works) and a plain one (not a split).
    #[test]
    fn taken_judges_a_recorded_split() {
        let Some((rom, mut s)) = lab(Direction::W) else { return };
        let encode = |s: &Session<Core>| ::zcore::state_file::encode(&rom, &s.nes().nes.snapshot(), 0);
        let mut rec = tfreplay::Recorder::new(Arc::new(tfreplay::RecordOptions::default()));
        rec.state(tfreplay::StateKind::Start, tfreplay::Context::default(), &encode(&s));
        let dist = vec![0.0f32; tfreplay::actions::DISTRIBUTION];
        s.nes_mut().log = Some(Vec::new());
        for action in [Action::split(ActionKind::Sword, Direction::E).unwrap(), Action::new(ActionKind::Sword, Direction::W, 0).unwrap()] {
            let [k, d, u] = action.to_indices().map(|i| i as u8);
            rec.decision(&tfreplay::Thought {
                policy: 0,
                action: [k, d, u],
                value: 0.0,
                draw: 0,
                low: false,
                dist: &dist,
                danger: None,
                foresight: None,
            });
            s.act(action).unwrap();
            for b in s.nes_mut().log.replace(Vec::new()).unwrap() {
                rec.frame(b);
            }
        }
        let ending = tfreplay::Ending { kind: 0, result: String::new(), outcome: String::new(), reason: String::new() };
        let replay = tfreplay::Replay::parse(rec.finish(0, ending, tfreplay::Context::default(), &encode(&s))).unwrap();
        let no_files = |name: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()));
        let report = taken(&rom, "lab", replay, &no_files).unwrap();
        assert!(report.forms);
        assert_eq!((report.splits, report.works), (1, 1), "{report:?}");
        assert_eq!(report.turns.get("5"), Some(&1), "{report:?}");
        assert_eq!(report.rooms.get("2:0x1e"), Some(&(1, 1)), "{report:?}");
    }
}
