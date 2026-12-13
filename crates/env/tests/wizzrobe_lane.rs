//! The blue Wizzrobe's cast lane (schema 13, 2.0.4.0 O1; `zelda::threat::wizzrobe_lane`) against the casts a
//! recorded game made: on every frame a blue Wizzrobe could cast on (the frame counter's beat), the lane said "in" for
//! each Wizzrobe that cast, and every Wizzrobe it said "in" for cast unless the game refused the shot (no free object
//! slot, or 4 counted shots flying: asm:Shooter_ShootLimited). The rule's numbers over 9,000 replays are
//! `~/zelda/research/wizzrobe-lane.md` §4; this pins the code to it on three of the corpus's whole d3first games.
//!
//! Skipped without the ROM.

use std::path::Path;

use replay::{Player, Replay};
use zcore::Rom;
use zelda::watch::Watch;

/// Three of the corpus's whole d3first games: 1,182 beats with a live blue Wizzrobe, 70 casts, each from one the lane
/// said "in" for, and none it said "in" for that did not cast (Dec 8; the corpus's two other d3first games add 850
/// beats and 31 casts alike, at a minute more).
const GAMES: [&str; 3] = [
    "corpus/replays/golden-d3first-single-network.tfreplay",
    "corpus/replays/single-run-d3first-2.0.0.15-55-networks.tfreplay",
    "corpus/replays/single-run-d3first-2.0.0.13-55-networks.tfreplay",
];

/// asm:ObjType, ObjX, ObjY, ObjDir ($34F, $70, $84, $98 + slot), asm:ObjMetastate ($405 + slot), asm:FrameCounter
/// ($15), asm:GameMode ($12), asm:MonsterShotCount ($34C), asm:InvClock ($66C).
const OBJ_TYPE: usize = 0x34F;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_METASTATE: usize = 0x405;
const FRAME_COUNTER: usize = 0x15;
const GAME_MODE: usize = 0x12;
const SHOT_COUNT: usize = 0x34C;
const BLUE_WIZZROBE: u8 = 0x23;
const BLUE_MAGIC: u8 = 0x58;

/// The monster slots 1-$B.
fn monster_slots() -> std::ops::RangeInclusive<usize> {
    1..=0xB
}

/// The beats and the lane's verdicts of one recorded game ([beats, in the lane, casts, refused]), and the frame
/// counter's phases on the frames a cast left; None without the ROM or the file.
fn check(game: &str) -> Option<([u32; 4], std::collections::BTreeSet<u8>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(game);
    let (Some(bytes), Ok(data)) = (test_rom::bytes(), std::fs::read(&path)) else {
        eprintln!("skipped: no ROM or no {game}");
        return None;
    };
    let rom = Rom::from_ines(&bytes).expect("the Zelda ROM");
    let no_files = |name: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()));
    let mut player = Player::open(rom, Replay::parse(data).expect("replay"), &no_files).expect("player");
    let open = [[0u8; 32]; 22];
    let watch = Watch::default();
    let (mut beats, mut casts, mut said_in, mut refused) = (0u32, 0u32, 0u32, 0u32);
    let mut phases = std::collections::BTreeSet::new();
    let mut prev = [0u8; 0x800];
    while player.step(false).expect("step") {
        let now: [u8; 0x800] = player.nes().ram()[..0x800].try_into().unwrap();
        let play = now[GAME_MODE] == 5 && prev[GAME_MODE] == 5 && now[FRAME_COUNTER] != prev[FRAME_COUNTER];
        let blues: Vec<usize> =
            monster_slots().filter(|&s| now[OBJ_TYPE + s] == BLUE_WIZZROBE && now[OBJ_METASTATE + s] == 0).collect();
        if play && !blues.is_empty() {
            // The casts this frame: a $58 new in its slot, tied to the Wizzrobe it left from (it starts at the
            // Wizzrobe's corner, along its facing).
            let fresh: Vec<usize> = monster_slots()
                .filter(|&s| now[OBJ_TYPE + s] == BLUE_MAGIC && prev[OBJ_TYPE + s] != BLUE_MAGIC)
                .collect();
            let caster = |w: usize| {
                fresh.iter().any(|&s| {
                    now[OBJ_DIR + s] == now[OBJ_DIR + w]
                        && now[OBJ_X + s].abs_diff(now[OBJ_X + w]) <= 4
                        && now[OBJ_Y + s].abs_diff(now[OBJ_Y + w]) <= 4
                })
            };
            if !fresh.is_empty() {
                phases.insert(now[FRAME_COUNTER] & 0x1F);
            }
            if now[FRAME_COUNTER] & 0x1F == 0 {
                let room = monster_slots().any(|s| prev[OBJ_TYPE + s] == 0) && prev[SHOT_COUNT] < 4;
                for &w in &blues {
                    let lane = zelda::threat::wizzrobe_lane(&now, w, &open, &watch);
                    let cast = caster(w);
                    beats += 1;
                    casts += u32::from(cast);
                    said_in += u32::from(lane.inside);
                    let frame = player.frame();
                    assert!(!cast || lane.inside, "{game} frame {frame}: slot {w} cast outside its lane");
                    if lane.inside && !cast {
                        assert!(!room, "{game} frame {frame}: slot {w} in its lane with room for a shot, no cast");
                        refused += 1;
                    }
                }
            }
        }
        prev = now;
    }
    Some(([beats, said_in, casts, refused], phases))
}

#[test]
fn the_blue_wizzrobes_lane_says_when_it_casts() {
    let mut total = [0u32; 4];
    for game in GAMES {
        let Some((counts, phases)) = check(game) else { return };
        eprintln!("{game}: {counts:?} (beats, in the lane, casts, refused for want of room)");
        assert!(phases.iter().all(|&p| p == 0), "{game}: every cast on the frame counter's beat: {phases:?}");
        total.iter_mut().zip(counts).for_each(|(t, c)| *t += c);
    }
    assert!(total[2] > 50 && total[0] > 1000, "{total:?}");
}
