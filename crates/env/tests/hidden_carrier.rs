//! Schema 12 (2.0.3.0; the owner, Nov 30: which Gibdo or Stalfos cannot drop is "hidden knowledge to the player and
//! should be hidden knowledge to the agent"), on `d3first`'s own states of the Gibdo and Stalfos rooms, played in a
//! chain with the drop cycle at 0 (a death then reads column 1 of its drop group: bombs for a Gibdo, group 2) and 2
//! bombs in the bag. Three answers are compared at every decision: the observation's `bomb_carrier` column, the
//! route's carrier targets (`Objective::carriers`: what a replay's TARGETS record and the video lights) and Metric B
//! over the frames played (`env::bomb_windows::BombFrames`, fed as a replay's frames are).
//!
//! - 5:0x66 from S: the key is drawn on the slot-1 Gibdo when Link enters. That Gibdo is no carrier for the whole
//!   visit, after Link takes the key too; its death is a `miss`.
//! - 5:0x66 from S with the key taken on an earlier visit (the room's item-taken flag set, the Gibdos back): every
//!   Gibdo is a carrier, the slot-1 one's death a `hit` that brings no bombs.
//! - 5:0x47 from S: its key is hidden until the room is cleared, so no Gibdo carries anything: as above.
//! - The game's truth stays (asm:Drop_SetUpItem): with the slot's random byte 0 (under every drop rate) the slot-1
//!   monster's death leaves nothing, slot 2's the table's item (a Gibdo's bombs at cycle 0).
//! - Stalfos rooms (1:0x33 from S, the key on the slot-1 Stalfos; 1:0x33 from N, that key taken on the first visit;
//!   1:0x63, no treasure; 1:0x53, a key hidden until the clear): a Stalfos is drop group 1, whose row has no bomb,
//!   so none is ever a carrier; the watch still knows which one was seen carrying.
//!
//! Skipped without the ROM.
//!
//! SETUP (RAM writes): the cycle, the bag, the damage-free kill counters (`$50`, `$51`, `$627` zeroed, as a hit on
//! the way zeroes them: a walked state's forced drop would override the table) and (the second case) the item-taken
//! flag on the start state, before the run loads it. A pickup: Link is placed on the carrier for one action with his
//! invincibility timer running, then back. A death: the monster's metastate set to `$10` (its death sparkle,
//! asm:Obj_UpdateMetastate), the random bytes up to its slot zeroed while it runs. The cycle written back to 0 before
//! the second death.

mod common;

use common::{TfzStore, ZCore, open_core, or_shove};
use env::StateStore;
use env::bomb_windows::{BombFrames, StepFacts};
use env::chain::{ChainEnv, ChainStatus, Route};
use env::observation::{ENTITY_THREAT_SIZE, Observation};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use zelda::bomb_windows::{DropFate, Metric, Outcome, Window, never_drops};
use zelda::enums::{enemy, item};
use zelda::objectives::ObjectiveKind;
use zelda::tables::RAM_SIZE;
use zelda::watch::{Watch, treasure_on_monster};
use zelda::{Action, MapLocation};

type C = ChainEnv<ZCore, TfzStore>;

/// `$52A` WorldKillCycle, `$658` the bag, `$50` HelpDropCount, `$51` IsHelpDropBomb, `$627` WorldKillCount, ObjType,
/// ObjMetastate, ObjX and ObjY per object slot (0: Link), the random bytes (`Random,X` is `$18` + slot), Link's
/// invincibility timer, levels 1-6's room flags (`$10`: item taken).
const CYCLE: u16 = 0x52A;
const BOMBS: u16 = 0x658;
const KILL_COUNTERS: [u16; 3] = [0x50, 0x51, 0x627];
const OBJ_TYPE: u16 = 0x34F;
const OBJ_METASTATE: u16 = 0x405;
const OBJ_X: u16 = 0x70;
const OBJ_Y: u16 = 0x84;
const RANDOM: u16 = 0x18;
const LINK_INVINCIBILITY: u16 = 0x4F0;
const ROOM_FLAGS: u16 = 0x6FF;
const ITEM_TAKEN: u8 = 0x10;
const DROPPED_ITEM: u8 = 0x60;

/// A chain run on `d3first` from a start state, with the frames it plays counted by Metric B.
struct Run {
    c: C,
    obs: Box<Observation>,
    metric: Arc<Mutex<(BombFrames, u64)>>,
    _dir: tempfile::TempDir,
}

/// What the agent is told at a decision: the slots the `bomb_carrier` column lights, the slots the objective aims
/// at as carriers.
#[derive(Debug, PartialEq, Eq)]
struct Told {
    column: BTreeSet<u8>,
    targets: BTreeSet<u8>,
}

fn slots(of: &[u8]) -> BTreeSet<u8> {
    of.iter().copied().collect()
}

impl Run {
    /// `state` with the cycle at 0, 2 bombs and `setup` written (SETUP), saved under its own name and played on
    /// `d3first`, every family observing the threat block. None without the ROM.
    fn enter(state: &str, room: MapLocation, setup: &[(u16, u8)]) -> Option<Run> {
        let nes = open_core()?;
        let data = common::game_data();
        let mut source = common::read_state_file(&common::state_path(state)).unwrap();
        let counters = KILL_COUNTERS.map(|addr| (addr, 0));
        for &(addr, value) in [(CYCLE, 0), (BOMBS, 2)].iter().chain(&counters).chain(setup) {
            let value = if addr == ROOM_FLAGS + u16::from(room.value) { source.machine.peek(addr) | value } else { value };
            source.machine.poke(addr, value);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(format!("{state}.state"));
        TfzStore::new().save(&path, &source).unwrap();
        let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(path.to_str().unwrap())).unwrap();
        let mut c = ChainEnv::new(data.clone(), nes, TfzStore::new(), route);
        for (name, config) in &data.specialists {
            let mut config = (**config).clone();
            config.obs.threat = true;
            c.configs.insert(name.clone(), Arc::new(config));
        }
        let metric = Arc::new(Mutex::new((BombFrames::new(), 0u64)));
        let sink = metric.clone();
        c.session_mut().set_frame_sink(Some(Box::new(move |nes: &ZCore| {
            let mut image = Box::new([0u8; RAM_SIZE]);
            image[..0x800].copy_from_slice(nes.ram());
            image[0x800..].copy_from_slice(nes.prg_ram());
            let mut m = sink.lock().unwrap();
            m.0.push(&image);
            m.1 += 1;
        })));
        let ChainStatus::Act { obs, .. } = c.reset(Some(0), &mut ChaCha8Rng::seed_from_u64(0)).unwrap() else {
            panic!("{state}: the run ended at reset")
        };
        assert_eq!(c.session().state().full_location(), room, "{state}");
        assert_eq!((c.session().state().world_kill_cycle(), c.session().state().bombs()), (0, 2), "{state}");
        Some(Run { c, obs, metric, _dir: dir })
    }

    fn told(&self) -> Told {
        let column = (0..self.obs.entity_threat.len())
            .filter(|&i| self.obs.entity_threat[i][ENTITY_THREAT_SIZE - 1] > 0.0)
            .map(|i| i as u8 + 1)
            .collect();
        let targets = self.c.objective().unwrap().carriers().into_iter().map(|(slot, _)| slot).collect();
        Told { column, targets }
    }

    /// The slots that hold a monster of `kind`.
    fn monsters(&self, kind: u8) -> BTreeSet<u8> {
        self.c.session().state().enemies.iter().filter(|e| e.id == kind).map(|e| e.index).collect()
    }

    /// The watch knows the slot-1 monster carried the room's treasure in this visit.
    fn seen(&self) -> bool {
        let state = self.c.session().state();
        state.watch().treasure_carrier_seen(state.ram())
    }

    fn poke(&mut self, addr: u16, value: u8) {
        self.c.session_mut().nes_mut().poke(addr, value);
    }

    fn peek(&self, addr: u16) -> u8 {
        self.c.session().state().ram()[usize::from(addr)]
    }

    /// One decision, WAIT 4 (the shove's MOVE while one runs): the facts Metric B is given are the decision's.
    fn wait(&mut self) {
        let state = self.c.session().state().clone();
        let kill_all = self.c.objective().unwrap().kind == ObjectiveKind::Fight;
        {
            let mut m = self.metric.lock().unwrap();
            let frame = m.1;
            m.0.facts(frame, StepFacts { kill_all, bomb_allowed: false, tenth_off: false });
        }
        match self.c.step(or_shove(&state, Action::parse("WAIT 4").unwrap())).unwrap() {
            ChainStatus::Act { obs, .. } => self.obs = obs,
            ChainStatus::Done(r) => panic!("the run ended: {}", r.reason),
        }
    }

    /// Waits until the room's monsters are out of their spawn clouds.
    fn monsters_out(&mut self) {
        for _ in 0..40 {
            if self.c.session().state().enemies.iter().all(|e| e.is_active()) {
                return;
            }
            self.wait();
        }
        panic!("the monsters never came out")
    }

    /// SETUP: `slot`'s monster dies (its death sparkle started; the random bytes up to its slot 0 while it runs, so
    /// a drop the table gives is not cancelled). What its slot holds once the sparkle ended: the item dropped (None:
    /// the slot was freed).
    fn kill(&mut self, slot: u8) -> Option<i16> {
        let kind = self.peek(OBJ_TYPE + u16::from(slot));
        self.poke(OBJ_METASTATE + u16::from(slot), 0x10);
        for _ in 0..20 {
            for byte in 0..=u16::from(slot) {
                self.poke(RANDOM + byte, 0);
            }
            self.wait();
            match self.peek(OBJ_TYPE + u16::from(slot)) {
                t if t == kind => {}
                DROPPED_ITEM => return self.c.session().state().item_by_index(slot as i8).map(|i| i.id),
                _ => return None,
            }
        }
        panic!("slot {slot}'s death never ended")
    }

    /// Metric B's window is open on the last frame counted.
    fn window_open(&self) -> bool {
        self.metric.lock().unwrap().0.open().1
    }

    /// Ends the run's count: Metric B's windows, in closing order.
    fn carrier_windows(self) -> Vec<Window> {
        let frames = std::mem::take(&mut self.metric.lock().unwrap().0);
        frames.finish().into_iter().filter(|w| w.metric == Metric::Carrier).collect()
    }
}

const D5_66: MapLocation = MapLocation::new(5, 0x66, false);
const D5_47: MapLocation = MapLocation::new(5, 0x47, false);

/// 5:0x66 entered from S: the key rides the slot-1 Gibdo, so that Gibdo is known to be no carrier for the whole
/// visit; the other two are the column's and the targets'.
#[test]
fn a_gibdo_seen_carrying_the_key_is_no_carrier_for_the_whole_visit() {
    let Some(mut r) = Run::enter("d3first_5_66s_0", D5_66, &[]) else { return };
    assert_eq!(r.c.objective().unwrap().kind, ObjectiveKind::Move, "a crossing: the carriers are targets");
    assert_eq!(r.monsters(enemy::GIBDO), slots(&[1, 2, 3]));
    assert!(treasure_on_monster(r.c.session().state().ram()) && r.seen(), "the key is on the slot-1 Gibdo");
    let others = Told { column: slots(&[2, 3]), targets: slots(&[2, 3]) };
    assert_eq!(r.told(), others, "on entering");
    r.monsters_out();
    assert_eq!(r.told(), others, "the Gibdos out");
    assert!(r.window_open(), "Metric B's window is open with the column");

    // Link takes the key (SETUP: placed on the carrier, invincible, for one action; then back).
    let state = r.c.session().state().clone();
    let (keys, link) = (state.keys(), (r.peek(OBJ_X), r.peek(OBJ_Y)));
    let carrier = (r.peek(OBJ_X + 1), r.peek(OBJ_Y + 1));
    r.poke(LINK_INVINCIBILITY, 0x30);
    r.poke(OBJ_X, carrier.0);
    r.poke(OBJ_Y, carrier.1);
    r.wait();
    r.poke(OBJ_X, link.0);
    r.poke(OBJ_Y, link.1);
    r.wait();
    let state = r.c.session().state().clone();
    assert_eq!(state.keys(), keys + 1, "the key was taken");
    assert_ne!(r.peek(ROOM_FLAGS + 0x66) & ITEM_TAKEN, 0, "asm:RoomFlags_SetItemTaken");
    assert_eq!(r.monsters(enemy::GIBDO), slots(&[1, 2, 3]), "the carrier lives");
    assert!(!treasure_on_monster(state.ram()), "nothing is drawn on it any more");
    assert!(!Watch::default().treasure_carrier_seen(state.ram()), "a first look now could not tell");
    assert!(r.seen(), "a player who saw it carry the key knows");
    for _ in 0..3 {
        r.wait();
        assert_eq!(r.told(), others, "after the pickup too");
    }
    assert!(r.window_open());

    // The truth (asm:Drop_SetUpItem): the slot-1 Gibdo leaves nothing, slot 2's the table's bombs at cycle 0.
    assert!(never_drops(enemy::GIBDO, 1) && !never_drops(enemy::GIBDO, 2));
    assert_eq!(r.kill(1), None, "the slot-1 Gibdo drops nothing");
    assert_eq!(r.c.session().state().world_kill_cycle(), 1, "its death moved the cycle");
    r.wait();
    assert_eq!(r.told(), Told { column: slots(&[]), targets: slots(&[]) }, "cycle 1: no bomb column");
    assert!(!r.window_open());
    r.poke(CYCLE, 0);
    r.wait();
    r.wait();
    assert_eq!(r.told(), others, "cycle 0 again (SETUP)");
    assert_eq!(r.kill(2), Some(item::BOMBS), "slot 2's Gibdo drops the table's bombs");

    let windows = r.carrier_windows();
    let seen: Vec<_> = windows.iter().map(|w| (w.outcome, w.killed)).collect();
    assert_eq!(
        seen,
        [(Outcome::Miss, Some((enemy::GIBDO, 1))), (Outcome::Hit, Some((enemy::GIBDO, 2)))],
        "the known non-carrier's death is a miss: {windows:?}"
    );
    assert!(matches!(windows[1].drop, Some(DropFate::Fell | DropFate::Taken)), "{windows:?}");
}

/// The same room with its key taken on an earlier visit and the Gibdos never killed (they are back), and 5:0x47,
/// whose key appears only on the clear: nothing is drawn on the slot-1 Gibdo when Link enters, so every Gibdo is a
/// carrier alike. The slot-1 one still drops nothing: its death is a `hit` without bombs.
#[test]
fn with_no_treasure_seen_every_gibdo_is_a_carrier() {
    let cases: [(&str, MapLocation, &[(u16, u8)], &[u8]); 2] = [
        ("d3first_5_66s_0", D5_66, &[(ROOM_FLAGS + 0x66, ITEM_TAKEN)], &[1, 2, 3]),
        ("d3first_5_47s_0", D5_47, &[], &[1, 2, 3, 4, 5]),
    ];
    for (state, room, setup, gibdos) in cases {
        let Some(mut r) = Run::enter(state, room, setup) else { return };
        assert_eq!(r.c.objective().unwrap().kind, ObjectiveKind::Move, "{state}: a crossing");
        assert_eq!(r.monsters(enemy::GIBDO), slots(gibdos), "{state}");
        assert!(!treasure_on_monster(r.c.session().state().ram()) && !r.seen(), "{state}: nothing on the Gibdo");
        let all = Told { column: slots(gibdos), targets: slots(gibdos) };
        assert_eq!(r.told(), all, "{state}: on entering");
        r.monsters_out();
        for _ in 0..3 {
            r.wait();
            assert_eq!(r.told(), all, "{state}: the slot-1 Gibdo is told like the others");
        }
        assert!(r.window_open(), "{state}: Metric B's window is open with the column");
        assert_eq!(r.kill(1), None, "{state}: the slot-1 Gibdo drops nothing all the same");
        assert_eq!(r.c.session().state().world_kill_cycle(), 1, "{state}");
        let windows = r.carrier_windows();
        let seen: Vec<_> = windows.iter().map(|w| (w.outcome, w.killed, w.drop)).collect();
        assert_eq!(
            seen,
            [(Outcome::Hit, Some((enemy::GIBDO, 1)), Some(DropFate::NoBombs))],
            "{state}: the death of a monster told a carrier is a hit, and brought no bombs: {windows:?}"
        );
    }
}

/// A Stalfos is drop group 1 (asm:Drop_Group1Types; its row has no bomb): no Stalfos is a carrier in the column,
/// the targets or Metric B, whether the slot-1 one is seen carrying the key (1:0x33 from S) or not (1:0x33 from N,
/// the key taken on the first visit; 1:0x63, no treasure; 1:0x53, a key hidden until the clear). The watch knows
/// which was seen, and the slot-1 one drops nothing where slot 2's drops its table's item.
#[test]
fn no_stalfos_is_a_carrier_seen_carrying_or_not() {
    let cases = [
        ("d3first_1_33s_0", 0x33, true),
        ("d3first_1_33n_0", 0x33, false),
        ("d3first_1_63s_0", 0x63, false),
        ("d3first_1_53s_0", 0x53, false),
    ];
    for (state, room, carried) in cases {
        let Some(mut r) = Run::enter(state, MapLocation::new(1, room, false), &[]) else { return };
        let stalfos = r.monsters(enemy::STALFOS);
        assert!(stalfos.contains(&1) && stalfos.contains(&2), "{state}: {stalfos:?}");
        assert_eq!((treasure_on_monster(r.c.session().state().ram()), r.seen()), (carried, carried), "{state}");
        let none = Told { column: slots(&[]), targets: slots(&[]) };
        assert_eq!(r.told(), none, "{state}: on entering");
        r.monsters_out();
        for _ in 0..3 {
            r.wait();
            assert_eq!(r.told(), none, "{state}");
            assert_eq!(r.seen(), carried, "{state}: known for the visit");
        }
        assert!(!r.window_open(), "{state}");
        assert!(never_drops(enemy::STALFOS, 1));
        assert_eq!(r.kill(1), None, "{state}: the slot-1 Stalfos drops nothing");
        r.poke(CYCLE, 0);
        r.wait();
        assert_eq!(r.kill(2), Some(item::RUPEE), "{state}: slot 2's drops group 1's column 1");
        assert_eq!(r.carrier_windows(), [], "{state}: Metric B never opened");
    }
}

/// The memory travels with a snapshot and with the state file a session writes (`TFZSTATE` 7 carries the watch,
/// `zelda::state_file`), and a version 6 file of the same machine is a first look: restored after the pickup, the
/// snapshot and the version 7 file still know the carrier; the version 6 file sees no treasure on any Gibdo.
#[test]
fn a_snapshot_and_a_version_7_file_keep_what_was_seen_and_a_version_6_file_is_a_first_look() {
    let Some(mut r) = Run::enter("d3first_5_66s_0", D5_66, &[]) else { return };
    r.monsters_out();
    r.poke(ROOM_FLAGS + 0x66, r.peek(ROOM_FLAGS + 0x66) | ITEM_TAKEN);
    r.wait();
    assert!(r.seen() && !treasure_on_monster(r.c.session().state().ram()));
    let snapshot = r.c.session().snapshot();
    assert!(snapshot.watch.treasure_carrier_seen(r.c.session().state().ram()));
    let carriers = |state: &zelda::GameView| -> BTreeSet<u8> {
        zelda::bomb_windows::bomb_carriers(state, state.bombs(), false, false).iter().map(|e| e.index).collect()
    };
    let store = TfzStore::new();
    let version_7 = store.decode(&store.encode(&snapshot).unwrap()).unwrap();
    let state = r.c.session_mut().restore(&version_7).clone();
    assert!(state.watch().treasure_carrier_seen(state.ram()), "a version 7 file carries the watch");
    assert_eq!(carriers(&state), slots(&[2, 3]), "the file's watch knows the carrier");

    let version_6 = store.decode(&common::version_6(&snapshot)).unwrap();
    let state = r.c.session_mut().restore(&version_6).clone();
    assert!(!state.watch().treasure_carrier_seen(state.ram()), "a version 6 file carries no watch: a first look");
    assert_eq!(carriers(&state), slots(&[1, 2, 3]), "nothing hidden is told: every Gibdo alike");

    let state = r.c.session_mut().restore(&snapshot).clone();
    assert!(state.watch().treasure_carrier_seen(state.ram()));
    assert_eq!(carriers(&state), slots(&[2, 3]), "the snapshot's watch knows the carrier");
}

/// "The entering state decides" on a whole game: every frame of the corpus's golden `d3first` run (power on to the
/// end), room visit by room visit (a run of frames in game mode 5). The treasure is on the slot-1 monster on a
/// visit's first frame or on none of its frames, and once gone (taken) it does not come back; so what the watch
/// remembers at any frame of a visit is what its first frame showed. Five of the run's visits begin with a treasure
/// on the slot-1 monster: 1:0x33 from S (the key, taken there; the way back finds none), 5:0x66 and 5:0x65 both ways
/// (the key the route leaves and the bombs it refuses stay on their Gibdos); never 5:0x47, 5:0x26 or 1:0x53, whose
/// keys are hidden until the clear, nor 1:0x63, which has no treasure.
#[test]
fn on_the_golden_run_a_visits_first_frame_decides() {
    const REPLAY: &str = "corpus/replays/golden-d3first-single-network.tfreplay";
    let path = common::repo().join(REPLAY);
    let (Some(rom), Ok(data)) = (common::rom(), std::fs::read(&path)) else {
        eprintln!("skipped: no ROM or no {REPLAY}");
        return;
    };
    let no_files = |name: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()));
    let mut player = replay::Player::open(rom, replay::Replay::parse(data).expect("replay"), &no_files).expect("player");
    let mut watch = Watch::default();
    // The visit under way: (level, room, on its first frame, on now).
    let mut visit: Option<(u8, u8, bool, bool)> = None;
    let mut seen: Vec<(u8, u8)> = Vec::new();
    let mut unseen: BTreeSet<(u8, u8)> = BTreeSet::new();
    while player.step(false).expect("step") {
        let ram = player.nes().ram();
        watch.frame_with_tiles(ram, Some(player.nes().prg_ram()));
        let frame = player.frame();
        if ram[0x12] != 5 {
            visit = None;
            assert!(!watch.treasure_carrier_seen(ram), "frame {frame}: no visit, nothing known");
            continue;
        }
        let (at, on) = ((ram[0x10], ram[0xEB]), treasure_on_monster(ram));
        let (first, was) = match visit {
            Some((level, room, first, was)) if (level, room) == at => (first, was),
            _ => {
                if on {
                    seen.push(at);
                } else {
                    unseen.insert(at);
                }
                (on, on)
            }
        };
        assert!(!on || was, "frame {frame}, {at:02x?}: a treasure came onto the monster mid-visit");
        assert_eq!(watch.treasure_carrier_seen(ram), first, "frame {frame}, {at:02x?}: the first frame decides");
        visit = Some((at.0, at.1, first, on));
    }
    assert_eq!(seen, [(1, 0x33), (5, 0x66), (5, 0x65), (5, 0x65), (5, 0x66)], "the visits entered with a carried treasure");
    for at in [(5, 0x47), (5, 0x26), (1, 0x53), (1, 0x63)] {
        assert!(unseen.contains(&at) && !seen.contains(&at), "{at:02x?}: {seen:02x?}");
    }
}
