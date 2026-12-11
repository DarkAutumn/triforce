//! The shield in the real game (`zelda::shield`, zelda-asm items.md "Shield (small, magic)"): every shot type
//! `$53`-`$5C` flown at Link from each side with each shield and each facing, Link mid-swing with the sword and the
//! rod and mid-use with a bomb and the boomerang, and the gates that stop any touch; each time the game's own
//! outcome (the frame of the touch, parried or harmed, the damage, what becomes of the shot) against
//! `shield::forecast`, `shield::touch` and the rule `shield::parries`.
//!
//! The arena: the overworld's start room (0:0x77, no monsters, no water: no Zora), every monster slot emptied, Link
//! written to his start square (120, 141) standing, 5 of 8 hearts (no sword beam). The overworld, because a flying
//! rock written in a dungeon room dies on its first move there (trace, 1:0x73's open floor: the tile ahead reads
//! unwalkable to asm:MonsterShot_Update), and no dungeon monster makes one. A shot is written as the game makes one
//! (asm:Shooter_Shoot over asm:Obj_SetTypeAndClear: its type, state `$10`, direction and corner, uninitialized, so
//! the game's own init gives it its q-speed and attributes; a fireball in state 0, so the game aims it), 40 pixels
//! from Link along his row or column. Then only the controller moves the game.
#![cfg(feature = "zcore")]

mod common;

use common::to_play;
use std::sync::LazyLock;
use zcore::{MachineState, ZCore};
use zelda::executor::buttons;
use zelda::object_rules::touch_damage;
use zelda::shield::{
    AfterParry, Forecast, Guard, Needs, Shield, Touch, after_parry, against, bounce_step, forecast, needs, parries,
    touch,
};
use zelda::ActionKind;

const OBJ_TIMER: u16 = 0x28;
const OBJ_STUN: u16 = 0x3D;
const OBJ_X: u16 = 0x70;
const OBJ_Y: u16 = 0x84;
const OBJ_DIR: u16 = 0x98;
const OBJ_STATE: u16 = 0xAC;
const OBJ_SHOVE_DIR: u16 = 0xC0;
const OBJ_SHOVE_DISTANCE: u16 = 0xD3;
const IS_SHOT_COLLIDING: u16 = 0x34B;
const MONSTER_SHOT_COUNT: u16 = 0x34C;
const OBJ_TYPE: u16 = 0x34F;
const OBJ_MOVING_LIMIT: u16 = 0x380;
const OBJ_GRID_OFFSET: u16 = 0x394;
const OBJ_POS_FRAC: u16 = 0x3A8;
const OBJ_QSPEED: u16 = 0x3BC;
const OBJ_ANIM_COUNTER: u16 = 0x3D0;
const OBJ_METASTATE: u16 = 0x405;
const OBJ_REF_ID: u16 = 0x42C;
const OBJ_UNINITIALIZED: u16 = 0x492;
const OBJ_INVINCIBILITY: u16 = 0x4F0;
const IS_LINK_PARALYZED: u16 = 0x512;
const TUNE0_REQUEST: u16 = 0x604;
const SELECTED_ITEM: u16 = 0x656;
const SWORD: u16 = 0x657;
const BOMBS: u16 = 0x658;
const CANDLE: u16 = 0x65B;
const FOOD: u16 = 0x65D;
const MAGIC_ROD: u16 = 0x65F;
const RING: u16 = 0x662;
const INV_CLOCK: u16 = 0x66C;
const HEART_VALUES: u16 = 0x66F;
const HEART_PARTIAL: u16 = 0x670;
const REGULAR_BOOMERANG: u16 = 0x674;
const INV_MAGIC_SHIELD: u16 = 0x676;

/// The shot's slot (the highest, as asm:Obj_FindEmptyMonsterSlot picks).
const SLOT: usize = 11;
/// Link's corner in the arena.
const LINK: (u8, u8) = (120, 141);
/// Every shot type the shot code knows.
const SHOTS: [u8; 10] = [0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, 0x5C];
/// Right, left, down, up.
const DIRS: [u8; 4] = [1, 2, 4, 8];
/// Frames a scenario is followed: a shot 40 pixels away touches Link within about 30.
const HORIZON: u32 = 48;

fn opposite(dir: u8) -> u8 {
    match dir {
        1 => 2,
        2 => 1,
        4 => 8,
        _ => 4,
    }
}

/// The arena (the module's notes) as a machine state: Link standing on his start square of the empty 0:0x77, every
/// item the attacks need, no magic shield.
static ARENA: LazyLock<MachineState> = LazyLock::new(|| {
    let mut core = to_play("0_77n_0", false).expect("0:0x77 reaches play");
    // Come in from N: let the entry end.
    for _ in 0..90 {
        core.run_frame(0, false);
    }
    assert_eq!((core.ram()[0x10], core.ram()[0xEB], core.ram()[0x12]), (0, 0x77, 5));
    for slot in 1..=11u16 {
        core.poke(OBJ_TYPE + slot, 0);
    }
    for (addr, value) in [
        (MONSTER_SHOT_COUNT, 0),
        (OBJ_X, LINK.0),
        (OBJ_Y, LINK.1),
        (OBJ_DIR, 8),
        (OBJ_STATE, 0),
        (OBJ_INVINCIBILITY, 0),
        (OBJ_SHOVE_DIR, 0),
        (OBJ_SHOVE_DISTANCE, 0),
        (OBJ_GRID_OFFSET, 0),
        (OBJ_STUN, 0),
        (INV_CLOCK, 0),
        (RING, 0),
        (HEART_VALUES, 0x75),
        (HEART_PARTIAL, 0x80),
        (SWORD, 1),
        (BOMBS, 8),
        (REGULAR_BOOMERANG, 1),
        (MAGIC_ROD, 1),
        (CANDLE, 2),
        (FOOD, 1),
        (SELECTED_ITEM, 1),
        (INV_MAGIC_SHIELD, 0),
    ] {
        core.poke(addr, value);
    }
    core.run_frame(0, false);
    assert_eq!((core.ram()[OBJ_X as usize], core.ram()[OBJ_Y as usize]), LINK, "Link stands");
    core.snapshot()
});

fn arena() -> ZCore {
    let mut core = common::open_core().expect("ROM");
    core.restore(&ARENA);
    core
}

/// Writes a shot of `kind` flying `dir` with its corner at `(x, y)` in [`SLOT`], as asm:Shooter_Shoot makes one
/// (a Goriya's boomerang as asm:Walker_SetInputDirAndTryThrowBoomerang adds to it; a fireball as
/// asm:Fireball_Shoot leaves it, in state 0 to aim itself).
fn place(core: &mut ZCore, kind: u8, x: u8, y: u8, dir: u8) {
    let slot = SLOT as u16;
    let fireball = matches!(kind, 0x55 | 0x56);
    for (addr, value) in [
        (OBJ_TYPE, kind),
        (OBJ_STATE, if fireball { 0 } else { 0x10 }),
        (OBJ_TIMER, 0),
        (OBJ_DIR, if fireball { 0 } else { dir }),
        (OBJ_X, x),
        (OBJ_Y, y),
        (OBJ_SHOVE_DIR, 0),
        (OBJ_SHOVE_DISTANCE, 0),
        (OBJ_INVINCIBILITY, 0),
        (OBJ_STUN, 0),
        (OBJ_UNINITIALIZED, 1),
        (OBJ_METASTATE, 1),
        (OBJ_POS_FRAC, 0),
        (OBJ_GRID_OFFSET, 0),
    ] {
        core.poke(addr + slot, value);
    }
    if kind == 0x5C {
        // The thrower in slot 1, an empty slot: the boomerang flies home to (0, 0) after its spark.
        for (addr, value) in
            [(OBJ_REF_ID, 1), (OBJ_QSPEED, 0xA0), (OBJ_MOVING_LIMIT, 0x51), (OBJ_METASTATE, 0), (OBJ_ANIM_COUNTER, 3)]
        {
            core.poke(addr + slot, value);
        }
    }
    if !fireball {
        core.poke(MONSTER_SHOT_COUNT, core.ram()[MONSTER_SHOT_COUNT as usize] + 1);
    }
}

/// A shot from side `from` (the direction from Link to it) flying at Link, 40 pixels off along his row or column
/// (its middle on his: a shot's middle is its corner + 4 across).
fn place_from(core: &mut ZCore, kind: u8, from: u8) {
    let (x, y) = match from {
        1 => (LINK.0 + 40, LINK.1),
        2 => (LINK.0 - 40, LINK.1),
        4 => (LINK.0 + 4, LINK.1 + 40),
        _ => (LINK.0 + 4, LINK.1 - 40),
    };
    place(core, kind, x, y, opposite(from));
}

/// Link's hearts in 1/256 (full hearts × 256 + the partial heart).
fn hearts(ram: &[u8]) -> i32 {
    i32::from(ram[HEART_VALUES as usize] & 0x0F) * 256 + i32::from(ram[HEART_PARTIAL as usize])
}

/// What the game did on the first frame the shot touched Link.
#[derive(Debug)]
struct Seen {
    forecast: Forecast,
    /// The shot's direction on the frame of the touch.
    dir: u8,
    /// Hearts lost, 1/256.
    lost: i32,
    /// The shot's slot after the touch frame: type, state, corner.
    after: (u8, u8, u8, u8),
}

/// Runs the controller's `input(frame)` (frame 1 the next) until the shot first touches Link (asm
/// IsShotCollidingWithLink, the only object in the room) or `HORIZON`; the touch read as the game shows it: hearts
/// lost is harm, else the parry tune (`Tune0Request` bit 0) is a parry.
fn run(core: &mut ZCore, input: impl Fn(u32) -> u8) -> Option<Seen> {
    for frame in 1..=HORIZON {
        let before = hearts(core.ram());
        let dir = core.ram()[OBJ_DIR as usize + SLOT];
        core.run_frame(input(frame), false);
        let ram = core.ram();
        if ram[IS_SHOT_COLLIDING as usize] == 0 {
            continue;
        }
        let lost = before - hearts(ram);
        let touch = if lost > 0 {
            Touch::Harmed
        } else {
            assert_eq!(ram[TUNE0_REQUEST as usize] & 1, 1, "a touch without harm plays the parry tune");
            Touch::Parried
        };
        // A fireball aims on its first update; its direction is read on the touch frame (it never changes again).
        let dir = if ram[OBJ_TYPE as usize + SLOT] != 0 { ram[OBJ_DIR as usize + SLOT] } else { dir };
        let i = SLOT;
        return Some(Seen {
            forecast: Forecast { frame, touch },
            dir,
            lost,
            after: (ram[OBJ_TYPE as usize + i], ram[OBJ_STATE as usize + i], ram[OBJ_X as usize + i], ram[OBJ_Y as usize + i]),
        });
    }
    None
}

/// Damage the game takes for a touch of `kind`, 1/256 hearts: the type's byte (`touch_damage`). Link's partial
/// heart of `$80` covers every fraction (half a heart), so no borrow costs the extra 1/256
/// (asm:Link_BeHarmed@BorrowHeart).
fn expected_loss(kind: u8) -> i32 {
    (touch_damage(kind, 0) * 256.0) as i32
}

/// Follows a parried shot after its touch frame: a bounce by `bounce_step(link_dir)` a frame for 15 frames and
/// gone on the 16th; a boomerang's spark, then its flight home; a fireball already gone.
fn check_after_parry(core: &mut ZCore, kind: u8, link_dir: u8, seen: &Seen, label: &str) {
    let (t, state, x, y) = seen.after;
    match after_parry(kind).unwrap() {
        AfterParry::Destroyed => assert_eq!(t, 0, "{label}: destroyed on the touch"),
        AfterParry::Bounce => {
            assert_eq!((t, state), (kind, 0x30), "{label}: bouncing");
            let (dx, dy) = bounce_step(link_dir);
            for i in 1..=16i32 {
                core.run_frame(0, false);
                let ram = core.ram();
                if i == 16 {
                    assert_eq!(ram[OBJ_TYPE as usize + SLOT], 0, "{label}: gone after 16 frames");
                    break;
                }
                let at = (ram[OBJ_X as usize + SLOT], ram[OBJ_Y as usize + SLOT]);
                let want = ((i32::from(x) + i * i32::from(dx)) as u8, (i32::from(y) + i * i32::from(dy)) as u8);
                assert_eq!((ram[OBJ_STATE as usize + SLOT], at), (0x30, want), "{label}: bounce frame {i}");
            }
        }
        AfterParry::SparkAndReturn => {
            assert_eq!((t, state), (kind, 0x20), "{label}: sparking");
            for _ in 0..3 {
                core.run_frame(0, false);
            }
            assert_eq!(core.ram()[OBJ_STATE as usize + SLOT] & 0xF0, 0x50, "{label}: flying home");
        }
    }
}

/// Every shot type, from every side, against every facing of a standing Link, with each shield: the game's touch
/// frame and outcome are the forecast's; the outcome is the rule's (`parries` with the shot's direction then);
/// the damage is the type's; a parried shot does what `after_parry` says; and the expectations of zelda-asm items.md
/// hold (the small shield stops a rock, an arrow, a boomerang only head-on; the magic one adds fireballs `$55`,
/// sword and magic shots; `$56` and `$5A` always harm).
#[test]
fn every_shot_type_against_both_shields_and_every_facing() {
    let mut parried_kinds = std::collections::HashSet::new();
    for kind in SHOTS {
        for shield in [Shield::Small, Shield::Magic] {
            for from in DIRS {
                for facing in DIRS {
                    let label = format!("{kind:#x} {shield:?} from {from} facing {facing}");
                    let mut core = arena();
                    core.poke(INV_MAGIC_SHIELD, u8::from(shield == Shield::Magic));
                    core.poke(OBJ_DIR, facing);
                    place_from(&mut core, kind, from);
                    let predicted = forecast(core.ram(), SLOT, &Guard::standing(core.ram()), HORIZON);
                    let seen = run(&mut core, |_| 0).unwrap_or_else(|| panic!("{label}: no touch"));
                    assert_eq!(predicted, Some(seen.forecast), "{label}: forecast");
                    let rule = parries(kind, seen.dir, facing, 0, shield);
                    assert_eq!(seen.forecast.touch == Touch::Parried, rule, "{label}: the rule");
                    match seen.forecast.touch {
                        Touch::Harmed => assert_eq!(seen.lost, expected_loss(kind), "{label}: damage"),
                        Touch::Parried => {
                            parried_kinds.insert((kind, shield));
                            check_after_parry(&mut core, kind, facing, &seen, &label);
                        }
                    }
                    // The documented table, independent of the code under test.
                    let fits = match kind {
                        0x53 | 0x54 | 0x5B | 0x5C => true,
                        0x55 | 0x57 | 0x58 | 0x59 => shield == Shield::Magic,
                        _ => false,
                    };
                    let head_on = facing == from;
                    if matches!(kind, 0x55 | 0x56) {
                        // A fireball also carries the other axis's bit (left or up on a shared row or column).
                        assert_eq!(seen.forecast.touch == Touch::Parried, fits && against(facing, seen.dir), "{label}");
                        assert_eq!(seen.dir & opposite(from), opposite(from), "{label}: aimed at Link");
                    } else {
                        assert_eq!(seen.forecast.touch == Touch::Parried, fits && head_on, "{label}");
                    }
                }
            }
        }
    }
    for kind in SHOTS {
        let fits = |shield| needs(kind).unwrap().met_by(shield);
        for shield in [Shield::Small, Shield::Magic] {
            assert_eq!(parried_kinds.contains(&(kind, shield)), fits(shield), "{kind:#x} {shield:?} ever parried");
        }
    }
    assert_eq!(needs(0x56), Some(Needs::Unblockable));
}

/// A fireball level with Link aims left or up on that axis (asm:Dir_GetAxisDirAndDistanceToTarget): one from the
/// right flies left + up, so facing down parries it too, and facing up does not (zelda-asm items.md, the trace in
/// level 2 room `$4F`).
#[test]
fn a_level_fireball_is_parried_facing_down() {
    for (facing, want) in [(1, Touch::Parried), (4, Touch::Parried), (8, Touch::Harmed), (2, Touch::Harmed)] {
        let mut core = arena();
        core.poke(INV_MAGIC_SHIELD, 1);
        core.poke(OBJ_DIR, facing);
        place_from(&mut core, 0x55, 1);
        let seen = run(&mut core, |_| 0).unwrap();
        assert_eq!((seen.dir, seen.forecast.touch), (0x0A, want), "facing {facing}");
    }
}

/// Link facing a shot that would be parried from 70 pixels off, the use's button pressed on frame `press` (a new
/// press) for every press up to the touch: the forecast made on the frame before the press with `Guard::attacking`
/// (`lockout`: the frames the test expects it to give; `None`: the candle's, read from Link's animation counter)
/// gives the game's touch frame and outcome, and the game harms Link exactly when the touch falls within the
/// lockout from the press.
fn mid_attack(kind: u8, b_item: Option<u8>, attack: ActionKind, lockout: Option<u32>) {
    let mut core = arena();
    core.poke(OBJ_DIR, 1);
    if let Some(item) = b_item {
        core.poke(SELECTED_ITEM, item);
    }
    place(&mut core, kind, LINK.0 + 70, LINK.1, 2);
    let start = core.snapshot();
    let touch_frame = run(&mut core, |_| 0).unwrap().forecast.frame;
    let button = if b_item.is_some() { buttons::B } else { buttons::A };
    let (mut harmed, mut parried) = (0, 0);
    for press in 1..=touch_frame {
        core.restore(&start);
        for _ in 1..press {
            core.run_frame(0, false);
        }
        let guard = Guard::attacking(core.ram(), attack, 1, 1).expect("a use that drops the shield");
        let frames = guard.down.end - 1;
        if let Some(lockout) = lockout {
            assert_eq!(frames, lockout, "{attack:?}: the lockout");
        }
        let predicted = forecast(core.ram(), SLOT, &guard, HORIZON);
        let seen = run(&mut core, |f| if f == 1 { button } else { 0 }).unwrap();
        assert_eq!(predicted, Some(seen.forecast), "{attack:?} pressed on frame {press}");
        let after = touch_frame - press;
        let want = if after < frames { Touch::Harmed } else { Touch::Parried };
        assert_eq!(seen.forecast, Forecast { frame: after + 1, touch: want }, "{attack:?} pressed on {press}");
        if want == Touch::Harmed { harmed += 1 } else { parried += 1 }
    }
    if let Some(lockout) = lockout {
        assert_eq!(harmed, lockout, "{attack:?}: every press within the lockout harms");
    }
    assert!(harmed > 0 && parried > 0, "{attack:?}: presses within and before the lockout");
}

/// The sword's swing: the shield is down on the press frame and the 12 after it (Link's state `$11`, `$31`).
#[test]
fn mid_swing_with_the_sword() {
    mid_attack(0x53, None, ActionKind::Sword, Some(13));
}

/// The rod swings as the sword does (asm:Sword_UpdateSwordOrRod): 13 frames.
#[test]
fn mid_swing_with_the_rod() {
    mid_attack(0x5B, Some(8), ActionKind::Sword, Some(13));
}

/// A bomb laid: 12 frames.
#[test]
fn mid_use_of_a_bomb() {
    mid_attack(0x5C, Some(1), ActionKind::Bomb, Some(12));
}

/// The boomerang thrown: 12 frames.
#[test]
fn mid_use_of_the_boomerang() {
    mid_attack(0x53, Some(0), ActionKind::Boomerang, Some(12));
}

/// The food put down: 12 frames.
#[test]
fn mid_use_of_the_food() {
    mid_attack(0x5B, Some(6), ActionKind::Food, Some(12));
}

/// The red candle: 12 frames after its wait for Link's animation counter.
#[test]
fn mid_use_of_the_candle() {
    mid_attack(0x53, Some(4), ActionKind::Candle, None);
}

/// The gates of asm:Link_CheckMonsterTouch: the clock, Link's invincibility (counted down on even frames), a
/// Like-Like's hold: the game touches nothing while one is closed, as the forecast and `touch` say.
#[test]
fn closed_gates_let_the_shot_through() {
    for (addr, value) in [(INV_CLOCK, 1u8), (IS_LINK_PARALYZED, 1), (OBJ_INVINCIBILITY, 0x60)] {
        let mut core = arena();
        core.poke(OBJ_DIR, 1);
        core.poke(addr, value);
        place_from(&mut core, 0x53, 1);
        assert_eq!(forecast(core.ram(), SLOT, &Guard::standing(core.ram()), HORIZON), None, "{addr:#x}");
        assert!(run(&mut core, |_| 0).is_none(), "{addr:#x}: the shot flies through");
    }
    // Invincible for a few counts: a rock held by its timer on Link touches him when the timer runs out.
    for invincible in [1u8, 2, 5] {
        let mut core = arena();
        core.poke(OBJ_DIR, 2);
        core.poke(OBJ_INVINCIBILITY, invincible);
        place(&mut core, 0x53, LINK.0 + 4, LINK.1, 2);
        core.poke(OBJ_TIMER + SLOT as u16, 40);
        let predicted = forecast(core.ram(), SLOT, &Guard::standing(core.ram()), HORIZON);
        let seen = run(&mut core, |_| 0).unwrap();
        assert_eq!(predicted, Some(seen.forecast), "invincible {invincible}");
        assert_eq!(seen.forecast.touch, Touch::Harmed);
    }
}

/// `touch` on the RAM between frames agrees with the game's next frame for a shot that does not move on it (a
/// rock held by its timer): parried, harmed, and not at all.
#[test]
fn touch_reads_the_frame_the_game_runs() {
    for (facing, offset) in [(1u8, 6u8), (2, 6), (1, 13)] {
        let mut core = arena();
        core.poke(OBJ_DIR, facing);
        place(&mut core, 0x53, LINK.0 + offset, LINK.1, 2);
        core.poke(OBJ_TIMER + SLOT as u16, 40);
        core.run_frame(0, false); // the init
        let predicted = touch(core.ram(), SLOT);
        core.run_frame(0, false);
        let ram = core.ram();
        let seen = (ram[IS_SHOT_COLLIDING as usize] != 0).then(|| {
            if ram[OBJ_INVINCIBILITY as usize] != 0 { Touch::Harmed } else { Touch::Parried }
        });
        assert_eq!(predicted, seen, "facing {facing} offset {offset}");
    }
}

/// Real shots in real play: the route's entry states of rooms whose monsters shoot, each played 900 frames with Link
/// standing (no direction pressed), swinging at random and his facing turned at random every 40 frames (test setup,
/// as are the hearts kept above 2), with the small shield or the magic one. On every frame, each shot alone in the
/// room (the other slots emptied: its touch is then the frame's only one, its update needs no other object) is run
/// one frame: whether it touched Link and the outcome are the forecast's for that frame, Link's state on it taken
/// from the game. Each new shot, Link standing still and shield up, is followed alone to its first touch (up to 48
/// frames, the room kept empty): the forecast from its first frame gives its frame and outcome.
#[test]
fn real_shots_agree_with_the_forecast_in_play() {
    use rand::{RngExt, SeedableRng};
    // (state, magic shield): Octoroks, Moblins, Lynels, a Zora, Goriyas, Wizzrobes, Gohma, Aquamentus.
    const PLAY: [(&str, bool); 9] = [
        ("d3first_0_64w_0", false),
        ("d3first_0_53e_0", false),
        ("d3first_0_50e_0", true),
        ("d3first_0_60n_0", false),
        ("d3first_0_54n_0", true),
        ("d3first_7_79s_0", false),
        ("d3first_6_78e_0", true),
        ("d3first_6_1cs_0", true),
        ("d3first_7_2aw_0", true),
    ];
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
    let mut checks: std::collections::BTreeMap<(u8, &str), u32> = Default::default();
    for (name, magic) in PLAY {
        let mut core = to_play(name, false).unwrap_or_else(|| panic!("{name} reaches play"));
        core.poke(INV_MAGIC_SHIELD, u8::from(magic));
        let room = core.ram()[0xEB];
        // In from the door (the state's name ends in its side): out there the room bounds end every shot.
        let inward = match name.as_bytes()[name.len() - 3] {
            b'n' => buttons::DOWN,
            b's' => buttons::UP,
            b'e' => buttons::LEFT,
            _ => buttons::RIGHT,
        };
        for _ in 0..40 {
            core.run_frame(inward, false);
        }
        let mut previous = [0u8; 12];
        for frame in 0..900 {
            let snap = core.snapshot();
            let ram = *core.ram();
            if ram[0x12] != 5 || ram[0xEB] != room {
                break;
            }
            let input = if ram[OBJ_STATE as usize] == 0 && rng.random_ratio(1, 10) { buttons::A } else { 0 };
            let shots: Vec<usize> = (1..12).filter(|&s| (0x53..=0x5C).contains(&ram[OBJ_TYPE as usize + s])).collect();
            for &s in &shots {
                let kind = ram[OBJ_TYPE as usize + s];
                let isolate = |core: &mut ZCore| {
                    for other in (1..12).filter(|&o| o != s) {
                        core.poke(OBJ_TYPE + other as u16, 0);
                    }
                };
                // One frame.
                core.restore(&snap);
                isolate(&mut core);
                let alone = *core.ram();
                let before = hearts(&alone);
                core.run_frame(input, false);
                let after = core.ram();
                let seen = (after[IS_SHOT_COLLIDING as usize] != 0)
                    .then(|| if hearts(after) < before { Touch::Harmed } else { Touch::Parried });
                let down = if after[OBJ_STATE as usize] & 0xF0 != 0 { 1..2 } else { 0..0 };
                let guard = Guard { facing: alone[OBJ_DIR as usize], down, shield: Shield::in_ram(&alone) };
                let predicted = forecast(&alone, s, &guard, 1).map(|f| f.touch);
                assert_eq!(predicted, seen, "{name} frame {frame} slot {s} type {kind:#x}");
                let outcome = match seen {
                    Some(Touch::Parried) => "parried",
                    Some(Touch::Harmed) => "harmed",
                    None => "apart",
                };
                *checks.entry((kind, outcome)).or_default() += 1;
                // The whole flight of a new shot.
                let new = previous[s] != kind;
                let still = ram[OBJ_STATE as usize] == 0 && ram[OBJ_SHOVE_DISTANCE as usize] == 0;
                if new && still {
                    core.restore(&snap);
                    isolate(&mut core);
                    let alone = *core.ram();
                    let predicted = forecast(&alone, s, &Guard::standing(&alone), HORIZON);
                    let mut seen = None;
                    for f in 1..=HORIZON {
                        let before = hearts(core.ram());
                        core.run_frame(0, false);
                        if core.ram()[IS_SHOT_COLLIDING as usize] != 0 {
                            let touch = if hearts(core.ram()) < before { Touch::Harmed } else { Touch::Parried };
                            seen = Some(Forecast { frame: f, touch });
                            break;
                        }
                        isolate(&mut core);
                    }
                    assert_eq!(predicted, seen, "{name} frame {frame}: the flight of slot {s} type {kind:#x}");
                    let outcome = match seen.map(|f| f.touch) {
                        Some(Touch::Parried) => "flight parried",
                        Some(Touch::Harmed) => "flight harmed",
                        None => "flight apart",
                    };
                    *checks.entry((kind, outcome)).or_default() += 1;
                }
            }
            core.restore(&snap);
            for s in 1..12 {
                previous[s] = ram[OBJ_TYPE as usize + s];
            }
            if frame % 40 == 0 && ram[OBJ_STATE as usize] == 0 {
                core.poke(OBJ_DIR, DIRS[rng.random_range(0..4)]);
            }
            if ram[HEART_VALUES as usize] & 0x0F < 2 {
                core.poke(HEART_VALUES, ram[HEART_VALUES as usize] & 0xF0 | 2);
            }
            core.run_frame(input, false);
        }
    }
    eprintln!("{checks:?}");
    // Real flights of every shot type these monsters make were followed, and real touches both ways were seen.
    for kind in [0x53, 0x55, 0x56, 0x57, 0x59, 0x5B, 0x5C] {
        assert!(checks.keys().any(|&(k, o)| k == kind && o.starts_with("flight")), "{kind:#x}: no flight followed");
    }
    for outcome in ["parried", "harmed", "flight parried", "flight harmed"] {
        assert!(checks.keys().any(|&(_, o)| o == outcome), "no {outcome} in play");
    }
}
