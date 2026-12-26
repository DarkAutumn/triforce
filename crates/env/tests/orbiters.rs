//! Patra's orbiters on recorded frames (2.0.4.0, W2), on two of 2.0.3.0's crossings (Review203's slices,
//! `~/zelda/slices/2.0.3.0-a3-mwg-s1/patra-bypass/`, copied into the corpus): 9x16 passed W -> N with 4 bombs (seed
//! 1113, type `$26`: the sword hits two children and kills one), and 9x61's second pass (seed 1726, type `$25`: eight
//! killed).
//!
//! - `zelda::threat::orbit_path` against where the game puts each child.
//! - `reward-orbiter-hit` (`env::critic`) on the steps of the recorded swings: a step is the swing's frames, from the
//!   frame before the sword's slot comes out to the frame it is put away (the slices keep no decisions), and the
//!   children it hit are the game's: HP down, or the child turned into a dead dummy (`$5D`).
//!
//! Skipped without the ROM.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use env::critic::{Critique, GameplayCritic, ORBITER_HITS_PAID};
use env::rewards::{REWARD_SMALL, StepRewards};
use replay::{Player, Replay};
use zcore::Rom;
use zelda::enums::AnimationKind;
use zelda::ledger::{Prediction, Settlement};
use zelda::objectives::{Objective, ObjectiveKind};
use zelda::tables::{OBJ_HEALTH, RAM_SIZE};
use zelda::threat::{is_orbiter, orbit_path};
use zelda::{Action, ActionMask, Change, GameMap, GameView, Observed};

const CROSSING_16: &str = "corpus/replays/patra-9x16-crossing-1113.tfreplay";
const CROSSING_61: &str = "corpus/replays/patra-9x61-second-pass-1726.tfreplay";

/// asm:ObjType, ObjX, ObjY, ObjDir ($34F, $70, $84, $98 + slot), asm:ObjState ($AC + slot), asm:ObjAngleFrac and
/// asm:ObjAngleWhole ($380, $394 + slot), the room ($EB).
const OBJ_TYPE: usize = 0x34F;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_STATE: usize = 0xAC;
/// asm:ObjMetastate ($405 + slot): 1-3 while in the spawn cloud.
const OBJ_METASTATE: usize = 0x405;
const OBJ_ANGLE_FRAC: usize = 0x380;
const OBJ_ANGLE_WHOLE: usize = 0x394;
const ROOM: usize = 0xEB;
/// asm:Patra_ObjManeuverIndex of Patra's slot ($45E + 1).
const PATRA_MANEUVER: usize = 0x45E + 1;
/// Patra's slot.
const PATRA: usize = 1;
/// The frames compared: the observation's touch forecast's horizon.
const AHEAD: usize = zelda::threat::HORIZON;

/// A frame's RAM image as `GameView` reads it: the NES RAM, then the cartridge's.
type Ram = Box<[u8; RAM_SIZE]>;

/// Every frame's RAM image of a corpus replay; None without the ROM or the file.
fn frames(name: &str) -> Option<Vec<Ram>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(name);
    let (Some(bytes), Ok(data)) = (test_rom::bytes(), std::fs::read(&path)) else {
        eprintln!("skipped: no ROM or no {name}");
        return None;
    };
    let rom = Rom::from_ines(&bytes).expect("the Zelda ROM");
    let no_files = |name: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()));
    let mut player = Player::open(rom, Replay::parse(data).expect("replay"), &no_files).expect("player");
    let mut out = Vec::new();
    while player.step(false).expect("step") {
        let mut image = Box::new([0u8; RAM_SIZE]);
        image[..0x800].copy_from_slice(player.nes().ram());
        image[0x800..].copy_from_slice(player.nes().prg_ram());
        out.push(image);
    }
    Some(out)
}

/// Per frame ahead `k + 1`: the child-frames compared, those to the pixel, the worst miss in pixels; and over the
/// frames on which Patra, out of its spawn cloud when predicted (`orbit_path` reads the cloud as lasting), had kept
/// its facing since the prediction, those compared and those to the pixel.
struct Compared {
    by_frame: Vec<(u32, u32, f32)>,
    steady: (u32, u32),
}

fn compare(ram: &[Ram]) -> Compared {
    let mut by_frame = vec![(0u32, 0u32, 0f32); AHEAD];
    let mut steady = (0, 0);
    for (i, now) in ram.iter().enumerate() {
        for slot in 2..10 {
            let Some(path) = orbit_path(&now[..], slot) else { continue };
            let mut facing_kept = now[OBJ_METASTATE + PATRA] == 0;
            for (k, (x, y)) in path.take(AHEAD).enumerate() {
                let (Some(before), Some(after)) = (ram.get(i + k), ram.get(i + k + 1)) else { break };
                // The child still orbits in the same room, and the game updated it (no scroll, no pause).
                let angle = |r: &Ram| (r[OBJ_ANGLE_WHOLE + slot], r[OBJ_ANGLE_FRAC + slot]);
                if after[OBJ_TYPE + slot] != now[OBJ_TYPE + slot] || after[ROOM] != now[ROOM] || angle(after) == angle(before)
                {
                    break;
                }
                // Patra's move on frame `k` is the one the child adds on frame `k + 1`.
                facing_kept &= before[OBJ_DIR + PATRA] == now[OBJ_DIR + PATRA];
                let miss = (x - f32::from(after[OBJ_X + slot])).abs().max((y - f32::from(after[OBJ_Y + slot])).abs());
                let row = &mut by_frame[k];
                row.0 += 1;
                row.1 += u32::from(miss == 0.0);
                row.2 = row.2.max(miss);
                if facing_kept {
                    steady.0 += 1;
                    steady.1 += u32::from(miss == 0.0);
                }
            }
        }
    }
    Compared { by_frame, steady }
}

#[test]
fn the_orbit_path_is_where_the_game_puts_each_child() {
    for (name, kind) in [(CROSSING_16, 0x26u8), (CROSSING_61, 0x25)] {
        let Some(ram) = frames(name) else { return };
        assert!(
            ram.iter().any(|r| (2..10).any(|s| r[OBJ_TYPE + s] == kind && orbit_path(&r[..], s).is_some())),
            "{name}: no orbiting child of type {kind:#04x}"
        );
        // Both pattern flips of the visit fall inside it: the first on slot 3's angle alone, the second on the timer
        // the first reloaded (in 9x61 while slot 2's child dies, whose death runs that timer).
        let flips = ram.windows(2).filter(|w| w[0][PATRA_MANEUVER] != w[1][PATRA_MANEUVER]).count();
        assert_eq!(flips, 2, "{name}");
        let c = compare(&ram);
        let rows = &c.by_frame;
        // The next frame always: the child's angle, orbit and fractions, and the move Patra made last.
        assert!(rows[0].0 > 1000, "{name}: {rows:?}");
        assert_eq!(rows[0].0, rows[0].1, "{name}: the next frame");
        // Further on only Patra's turns are unknown: to the pixel while it keeps its facing.
        assert!(c.steady.0 > 10_000, "{name}: {:?}", c.steady);
        assert_eq!(c.steady.0, c.steady.1, "{name}: Patra kept its facing");
        // A turn is off by at most 2 pixels a carry of Patra's speed (one every 4 frames at most) from the turn on.
        for (k, row) in rows.iter().enumerate() {
            assert!(row.2 <= 2.0 * k.div_ceil(4) as f32, "{name}: frame {} ahead: {row:?}", k + 1);
        }
    }
}

#[test]
fn without_its_orbit_a_child_reads_as_standing() {
    let Some(ram) = frames(CROSSING_16) else { return };
    let mut seen = 0;
    for now in ram.iter().filter(|r| r[OBJ_STATE + PATRA] != 0) {
        for slot in (2..10).filter(|&s| is_orbiter(now[OBJ_TYPE + s])) {
            // asm:Patra_UpdateChild sets ObjDir $80 (nothing reads it): no direction bit, so no velocity.
            assert_eq!(now[OBJ_DIR + slot], 0x80);
            assert_eq!(zelda::contact::velocity(&now[..], slot), (0.0, 0.0));
            seen += 1;
        }
    }
    assert!(seen > 1000, "{seen}");
}

static MAP: LazyLock<Arc<GameMap>> = LazyLock::new(|| Arc::new(GameMap::builtin()));

/// The sword's slot (`$0D`) state, asm:ObjState + `$0D`: nonzero while the sword is out (the rod's too: none here).
const SWORD_STATE: usize = OBJ_STATE + 0x0D;
/// A killed child becomes a dead dummy (asm:DeadDummy_SetObjType).
const DEAD_DUMMY: u8 = 0x5D;
/// The Patra task's `reward.orbiter_hit` (`specialists/d3first/patra.yaml`).
const ORBITER_HIT: f64 = 0.5;

/// The recorded swings: the frame before the sword's slot comes out and the frame it is put away.
fn swings(ram: &[Ram]) -> Vec<(usize, usize)> {
    (1..ram.len())
        .filter(|&i| ram[i][SWORD_STATE] != 0 && ram[i - 1][SWORD_STATE] == 0)
        .map(|i| (i - 1, (i..ram.len()).find(|&j| ram[j][SWORD_STATE] == 0).unwrap_or(ram.len() - 1)))
        .collect()
}

/// The children the game hurt or killed from `prev` to `curr`, with the HP taken.
fn children_hit(prev: &Ram, curr: &Ram) -> Vec<(u8, i32)> {
    (2..10usize)
        .filter(|&s| is_orbiter(prev[OBJ_TYPE + s]))
        .filter_map(|s| {
            let (before, after) = (i32::from(prev[OBJ_HEALTH.0 + s]), i32::from(curr[OBJ_HEALTH.0 + s]));
            if curr[OBJ_TYPE + s] == DEAD_DUMMY {
                Some((s as u8, before.max(1)))
            } else {
                (curr[OBJ_TYPE + s] == prev[OBJ_TYPE + s] && after < before).then_some((s as u8, before - after))
            }
        })
        .collect()
}

/// The step from frame `from` to frame `to` as the critic sees it: `action`, the children it hit credited.
fn step(ram: &[Ram], from: usize, to: usize, action: &str) -> Change {
    let view = |i: usize| Arc::new(GameView::new(&ram[i], i as u64, false, MAP.clone()));
    let (previous, state) = (view(from), view(to));
    let delta = state.health() - previous.health();
    let hit = children_hit(&ram[from], &ram[to]);
    Change {
        action: Action::parse(action).unwrap(),
        frames: (to - from) as u32,
        menu_frames: 0,
        interrupt: None,
        control_frames: (to - from) as u32,
        projectile_blocks: Vec::new(),
        clip: None,
        clip_finished_by_move: false,
        on_demand: None,
        previous,
        state,
        action_mask: ActionMask::default(),
        health_lost: (-delta).max(0.0),
        health_gained: delta.max(0.0),
        observed: Observed { enemies_hit: hit.clone(), ..Observed::default() },
        enemies_hit: hit,
        enemies_stunned: Vec::new(),
        items_gained: Vec::new(),
        credit: Default::default(),
        split: None,
        swing: None,
        wand: None,
        count: None,
    }
}

/// The route's objective in the room: `kind` (a crossing's MOVE; a fight's FIGHT), nothing else asked here.
fn objective(kind: ObjectiveKind) -> Objective {
    Objective {
        kind,
        targets: BTreeSet::new(),
        next_rooms: BTreeSet::new(),
        pbrs_targets: BTreeSet::new(),
        retreats: BTreeSet::new(),
        clips: false,
        wrap_ways: false,
        treasure_refused: false,
        drops_first: false,
        bag_drops: false,
        own_bombs: 0,
        bombs_ahead: 0,
        route_exit: None,
        labels: Vec::new(),
    }
}

fn critique(critic: &mut GameplayCritic, change: &Change, kind: ObjectiveKind) -> StepRewards {
    critique_across(critic, change, kind, kind)
}

/// The step judged with `before` as its start's objective and `after` as its end's.
fn critique_across(critic: &mut GameplayCritic, change: &Change, before: ObjectiveKind, after: ObjectiveKind) -> StepRewards {
    let (prev_objective, objective) = (objective(before), objective(after));
    let c = Critique {
        change,
        map: &MAP,
        prev_objective: &prev_objective,
        objective: &objective,
        prev_wavefront: None,
        wavefront: None,
        quiet_steps: 0,
    };
    let mut rewards = StepRewards::default();
    critic.critique(&c, &mut rewards);
    rewards
}

fn patra_critic() -> GameplayCritic {
    let mut critic = GameplayCritic::new(false, 1.0, 0.0);
    critic.orbiter_hit = ORBITER_HIT;
    critic
}

#[test]
fn the_swing_that_kills_an_orbiter_in_the_crossing_pays() {
    let Some(ram) = frames(CROSSING_16) else { return };
    // The second swing kills the child in slot 9 (its second hit) and hurts slot 8's.
    let swung = swings(&ram);
    let &(from, to) = swung
        .iter()
        .find(|&&(from, to)| (2..10).any(|s| is_orbiter(ram[from][OBJ_TYPE + s]) && ram[to][OBJ_TYPE + s] == DEAD_DUMMY))
        .expect("a swing that kills a child");
    let change = step(&ram, from, to, "SWORD E");
    let hit = &change.enemies_hit;
    assert!(hit.iter().any(|&(s, _)| ram[to][OBJ_TYPE + usize::from(s)] == DEAD_DUMMY), "{hit:?}");
    assert_eq!(change.health_lost, 0.0, "the slice's swings came through clean");
    let r = critique(&mut patra_critic(), &change, ObjectiveKind::Move);
    let paid = r.get("reward-orbiter-hit").expect("paid");
    assert_eq!((paid.count, paid.value), (hit.len() as u32, ORBITER_HIT * hit.len() as f64));
    assert_eq!(r.get("reward-hit").map(|o| o.value), Some(REWARD_SMALL), "beside the hit's own reward");
    // Two children: 0.25 + 2 x 0.5 fills the step's clamp.
    assert_eq!(hit.len(), 2, "{hit:?}");
    assert_eq!(r.value(), 1.0);
    // Not in a fight (its children are its targets), not for a step that is no swing, not with the term off.
    assert!(!critique(&mut patra_critic(), &change, ObjectiveKind::Fight).contains("reward-orbiter-hit"));
    let walked = step(&ram, from, to, "MOVE E 8");
    assert!(!critique(&mut patra_critic(), &walked, ObjectiveKind::Move).contains("reward-orbiter-hit"));
    let mut off = patra_critic();
    off.orbiter_hit = 0.0;
    assert!(!critique(&mut off, &change, ObjectiveKind::Move).contains("reward-orbiter-hit"));
    // The objective the swing was chosen under decides, not the one it leaves.
    let (crossing, fight) = (ObjectiveKind::Move, ObjectiveKind::Fight);
    assert!(critique_across(&mut patra_critic(), &change, crossing, fight).contains("reward-orbiter-hit"));
    assert!(!critique_across(&mut patra_critic(), &change, fight, crossing).contains("reward-orbiter-hit"));
    // The cap within one step: three paid before, so one of its two children pays.
    let mut critic = patra_critic();
    let &(first, first_end) = swung.first().expect("a first swing");
    let one = step(&ram, first, first_end, "SWORD E");
    assert_eq!(one.enemies_hit.len(), 1, "the first swing hits one child");
    for _ in 0..3 {
        critique(&mut critic, &one, ObjectiveKind::Move);
    }
    let r = critique(&mut critic, &change, ObjectiveKind::Move);
    assert_eq!(r.get("reward-orbiter-hit").map(|o| (o.count, o.value)), Some((1, ORBITER_HIT)));
    assert!(!critique(&mut critic, &change, ObjectiveKind::Move).contains("reward-orbiter-hit"));
}

#[test]
fn a_shot_that_never_lands_gives_its_count_back() {
    let Some(ram) = frames(CROSSING_16) else { return };
    let &(from, to) = swings(&ram).first().expect("a swing");
    let slot = children_hit(&ram[from], &ram[to])[0].0;
    // A sword shot credited its look-ahead's hit on the child, then settled without landing it.
    let shot = |id: u64| {
        let mut c = step(&ram, from, to, "BEAMS E");
        c.observed = Observed::default();
        c.credit.predictions.push(Prediction {
            id,
            weapon: Some(AnimationKind::Beams),
            enemy_hits: vec![(slot, 1)],
            credited: vec![(slot, 1)],
            ..Default::default()
        });
        c
    };
    let missed = |id: u64| {
        let mut c = step(&ram, to, to, "MOVE E 8");
        c.credit.settled.push(Settlement {
            id,
            weapon: Some(AnimationKind::Beams),
            credited: vec![(slot, 1)],
            unlanded: vec![slot],
            ..Default::default()
        });
        c
    };
    let mut critic = patra_critic();
    for id in 1..=3 {
        assert!(critique(&mut critic, &shot(id), ObjectiveKind::Move).contains("reward-orbiter-hit"));
        critique(&mut critic, &missed(id), ObjectiveKind::Move);
    }
    // The three shots spent nothing: four more hits pay, then none.
    for id in 4..=7 {
        assert!(critique(&mut critic, &shot(id), ObjectiveKind::Move).contains("reward-orbiter-hit"), "shot {id}");
    }
    assert!(!critique(&mut critic, &shot(8), ObjectiveKind::Move).contains("reward-orbiter-hit"));
}

#[test]
fn a_crossing_pays_its_first_orbiter_hits_only() {
    for (name, least) in [(CROSSING_16, 3), (CROSSING_61, 8)] {
        let Some(ram) = frames(name) else { return };
        let mut critic = patra_critic();
        let (mut hits, mut paid) = (0, 0);
        for (from, to) in swings(&ram) {
            let change = step(&ram, from, to, "SWORD E");
            hits += change.enemies_hit.len() as u32;
            let r = critique(&mut critic, &change, ObjectiveKind::Move);
            paid += r.get("reward-orbiter-hit").map_or(0, |o| o.count);
        }
        assert!(hits >= least, "{name}: {hits} children hit");
        assert_eq!(paid, hits.min(ORBITER_HITS_PAID), "{name}");
        // A new episode pays again.
        critic.clear();
        let &(from, to) = swings(&ram).iter().find(|&&(f, t)| !children_hit(&ram[f], &ram[t]).is_empty()).unwrap();
        assert!(critique(&mut critic, &step(&ram, from, to, "SWORD E"), ObjectiveKind::Move).contains("reward-orbiter-hit"));
    }
}

/// The route's step of `room` in Dungeon 9 entered from `entry` (the first: the clip way's where there are two).
fn route_step(room: u8, entry: &str) -> usize {
    MAP.routes["d3first"]
        .iter()
        .position(|s| (s.level, s.room, s.entry.as_str()) == (9, room, entry))
        .unwrap_or_else(|| panic!("d3first has no step 9x{room:02x} from {entry}"))
}

/// The level ($10).
const LEVEL: usize = 0x10;

#[test]
fn the_recorded_crossings_are_no_fights() {
    // The term pays only where the step's objective is no FIGHT: the route's own objective on every frame of the two
    // recorded visits with a child alive (the 9x16 visit carries 4 bombs, the route's bypass floor).
    for (name, room, entry) in [(CROSSING_16, 0x16u8, "W"), (CROSSING_61, 0x61, "cave")] {
        let Some(ram) = frames(name) else { return };
        let mut route = zelda::objectives::GameCompletion::new(MAP.clone(), "d3first", Some(route_step(room, entry)))
            .expect("the route");
        let mut prev: Option<Arc<GameView>> = None;
        let mut kinds = std::collections::BTreeMap::new();
        for (i, image) in ram.iter().enumerate() {
            let view = Arc::new(GameView::new(image, i as u64, false, MAP.clone()));
            let crossing = image[ROOM] == room && image[LEVEL] == 9 && (2..10).any(|s| is_orbiter(image[OBJ_TYPE + s]));
            if crossing {
                *kinds.entry(format!("{:?}", route.objectives(prev.as_deref(), &view).kind)).or_insert(0) += 1;
                prev = Some(view);
            }
        }
        // A MOVE on every frame (225 of 9x16's, 520 of 9x61's).
        assert_eq!(kinds.keys().collect::<Vec<_>>(), ["Move"], "{name}");
        assert!(kinds["Move"] > 200, "{name}: {kinds:?}");
    }
}

/// Schema 13: the observation's `entity_contact` `vx`, `vy` of an orbiting child are its move to the next frame
/// (`env::observation::danger_blocks` on `orbit_path`), to the pixel on every frame the game moved it (a standing
/// child read 0, 0 before: `without_its_orbit_a_child_reads_as_standing`); the touch forecasts run on the same path.
#[test]
fn the_observation_moves_each_child_on_its_orbit() {
    use env::observation::{ENTITY_FEATURE_SIZE, NUM_ENTITY_SLOTS, danger_blocks, feature_names};
    let names = feature_names();
    let col = |n: &str| names.entity.iter().position(|x| x == n).unwrap();
    let contact = |n: &str| names.entity_contact.iter().position(|x| x == n).unwrap();
    let open = [[0u8; 32]; 22];
    for name in [CROSSING_16, CROSSING_61] {
        let Some(ram) = frames(name) else { return };
        let mut checked = 0;
        for (now, after) in ram.iter().zip(&ram[1..]) {
            let mut feats = [[0f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS];
            let orbiting: Vec<usize> = (2..10).filter(|&s| orbit_path(&now[..], s).is_some()).collect();
            for &s in &orbiting {
                let f = &mut feats[s - 1];
                (f[col("presence")], f[col("visible")]) = (1.0, 1.0);
                f[col("x")] = f32::from(now[OBJ_X + s]) / 255.0;
                f[col("y")] = (f32::from(now[OBJ_Y + s]) - 64.0) / 176.0;
            }
            let (_, con) = danger_blocks(&now[..], &open, &feats, false);
            for s in orbiting {
                let angle = |r: &Ram| (r[OBJ_ANGLE_WHOLE + s], r[OBJ_ANGLE_FRAC + s]);
                if after[OBJ_TYPE + s] != now[OBJ_TYPE + s] || after[ROOM] != now[ROOM] || angle(after) == angle(now) {
                    continue;
                }
                let moved = (
                    f32::from(after[OBJ_X + s]) - f32::from(now[OBJ_X + s]),
                    f32::from(after[OBJ_Y + s]) - f32::from(now[OBJ_Y + s]),
                );
                assert_eq!((con[s - 1][contact("vx")], con[s - 1][contact("vy")]), moved, "{name} slot {s}");
                checked += 1;
            }
        }
        assert!(checked > 1000, "{name}: {checked}");
    }
}

/// Schema 13: the touch forecast of an orbiting child follows its orbit. On every frame from which Patra keeps its
/// facing for the 32 frames `entity_contact` looks ahead (its turns are `orbit_path`'s only unknown), `contact_stand`
/// is the first frame on which the child's real middle came within the touch test of Link's middle as it stood: the
/// orbit indexed frame by frame, as the game moved the child.
#[test]
fn the_touch_forecast_follows_the_orbit() {
    use env::observation::{ENTITY_FEATURE_SIZE, NUM_ENTITY_SLOTS, danger_blocks, feature_names};
    use zelda::contact::{HORIZON, TOUCH, harms_on_touch, middle_x};
    let names = feature_names();
    let col = |n: &str| names.entity.iter().position(|x| x == n).unwrap();
    let stand = names.entity_contact.iter().position(|x| x == "contact_stand").unwrap();
    let open = [[0u8; 32]; 22];
    let (mut checked, mut touching) = (0, 0);
    for name in [CROSSING_16, CROSSING_61] {
        let Some(ram) = frames(name) else { return };
        for (i, now) in ram.iter().enumerate() {
            let Some(ahead) = ram.get(i + 1..=i + HORIZON) else { break };
            let mut feats = [[0f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS];
            let orbiting: Vec<usize> = (2..10).filter(|&s| orbit_path(&now[..], s).is_some()).collect();
            for &s in &orbiting {
                let f = &mut feats[s - 1];
                (f[col("presence")], f[col("visible")]) = (1.0, 1.0);
                f[col("x")] = f32::from(now[OBJ_X + s]) / 255.0;
                f[col("y")] = (f32::from(now[OBJ_Y + s]) - 64.0) / 176.0;
            }
            let (_, con) = danger_blocks(&now[..], &open, &feats, false);
            let (lx, ly) = (f32::from(now[OBJ_X]) + 8.0, f32::from(now[OBJ_Y]) + 8.0);
            for s in orbiting {
                // The game moved the child every frame ahead in this room, Patra keeping its facing and out of its cloud.
                let mut prev = now;
                let steady = now[OBJ_METASTATE + PATRA] == 0
                    && ahead.iter().all(|r| {
                        let ok = r[OBJ_TYPE + s] == now[OBJ_TYPE + s]
                            && r[ROOM] == now[ROOM]
                            && r[OBJ_DIR + PATRA] == now[OBJ_DIR + PATRA]
                            && (r[OBJ_ANGLE_WHOLE + s], r[OBJ_ANGLE_FRAC + s])
                                != (prev[OBJ_ANGLE_WHOLE + s], prev[OBJ_ANGLE_FRAC + s]);
                        prev = r;
                        ok
                    });
                if !steady || !harms_on_touch(&now[..], s) {
                    continue;
                }
                let mid = |r: &Ram| (f32::from(r[OBJ_X + s]) + middle_x(r[0x4BF + s]), f32::from(r[OBJ_Y + s]) + 8.0);
                let first = std::iter::once(now).chain(ahead).position(|r| {
                    let (mx, my) = mid(r);
                    (mx - lx).abs() < TOUCH && (my - ly).abs() < TOUCH
                });
                let want = first.map_or(0.0, |t| ((HORIZON + 1 - t) as f64 / (HORIZON + 1) as f64) as f32);
                assert_eq!(con[s - 1][stand], want, "{name} frame {i} slot {s}");
                checked += 1;
                touching += usize::from(first.is_some());
            }
        }
    }
    // Dec 8: 647 child-frames with Patra steady 32 frames ahead, 8 of them touching Link where he stood.
    assert!(checked > 500 && touching > 5, "{checked} checked, {touching} touching");
}
