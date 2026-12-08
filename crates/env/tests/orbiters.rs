//! Patra's orbiters on recorded frames (2.0.4.0, W2): `zelda::threat::orbit_path` against where the game puts each
//! child, on two of 2.0.3.0's crossings (Review203's slices, `~/zelda/slices/2.0.3.0-a3-mwg-s1/patra-bypass/`, copied
//! into the corpus): 9x16 passed W -> N with 4 bombs (seed 1113, type `$26`: the sword hits two children and kills
//! one), and 9x61's second pass (seed 1726, type `$25`: eight killed).
//!
//! Skipped without the ROM.

use std::path::Path;

use replay::{Player, Replay};
use zcore::Rom;
use zelda::tables::RAM_SIZE;
use zelda::threat::{is_orbiter, orbit_path};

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
            let (_, con) = danger_blocks(&now[..], &open, &feats);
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
