//! `zelda::graphics::sprites` against the running game: for every named state that reaches a room in play (game
//! mode 5), the sprite pattern table and palette decoded from the ROM equal the PPU's, for some 120 frames of play
//! every monster slot's draw ported from the ROM equals sprites the game wrote to OAM that frame, and each type's
//! idle loop holds its images as many frames as the game does.
#![cfg(feature = "zcore")]

mod common;

use common::{named_states, rom, to_play};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use zelda::graphics::monsters::Monster;
use zelda::graphics::sprites::{
    GleeokView, ObjView, Sprite, draw_object, idle_views, spawn_cloud, sprite_chr, sprite_palette,
};

/// Run `f` over the named states on all cores; `f` gets the state's name.
fn for_states(f: impl Fn(&str) + Sync) {
    let names = named_states();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(name) = names.get(i) else { break };
                    f(name);
                }
            });
        }
    });
}

/// `GleeokNeckXs0-3` and `GleeokNeckYs0-3`.
const GLEEOK_NECK_XS: [usize; 4] = [0x438, 0x452, 0x46C, 0x395];
const GLEEOK_NECK_YS: [usize; 4] = [0x445, 0x45F, 0x479, 0x3BD];

/// Slot `slot`'s view from RAM.
fn view(ram: &[u8; 0x800], slot: usize) -> ObjView {
    let kind = ram[0x34F + slot];
    let gleeok = (slot == 1 && (0x42..=0x45).contains(&kind)).then(|| GleeokView {
        body_frame: ram[0x4E7],
        dead_necks: ram[0x511],
        head_invincibility: ram[0x4F0 + 5],
        neck_xs: GLEEOK_NECK_XS.map(|a| ram[a..a + 6].try_into().unwrap()),
        neck_ys: GLEEOK_NECK_YS.map(|a| ram[a..a + 6].try_into().unwrap()),
    });
    ObjView {
        slot: slot as u8,
        kind,
        x: ram[0x70 + slot],
        y: ram[0x84 + slot],
        dir: ram[0x98 + slot],
        state: ram[0xAC + slot],
        timer: ram[0x28 + slot],
        anim_counter: ram[0x3D0 + slot],
        anim_frame: ram[0x3E4 + slot],
        attr: ram[0x4BF + slot],
        invincibility: ram[0x4F0 + slot],
        angle_frac: ram[0x380 + slot],
        rem_distance: ram[0x394 + slot],
        step: ram[0x412 + slot],
        substate: ram[0x42C + slot],
        dist_traveled: ram[0x437 + slot],
        sub_image: ram[0x46B + slot],
        manhandla_frame: ram[0x478 + slot],
        frame_counter: ram[0x15],
        inv_clock: ram[0x66C],
        lanmola_speed: ram[0x4E6],
        ganon_scene_phase: ram[0x445],
        link_timer: ram[0x28],
        gleeok,
    }
}

/// Types whose draw is not ported, and why (`draw_object` returns nothing for them).
const NOT_PORTED: &[(u8, &str)] = &[
    (0x57, "monster sword shot: a projectile made during play, not a room object"),
    (0x58, "magic shot: a projectile made during play"),
    (0x59, "magic shot: a projectile made during play"),
    (0x5B, "monster arrow: a projectile made during play"),
    (0x5C, "monster boomerang: a projectile made during play"),
    (0x5D, "dead dummy: only ever in a death metastate"),
    (0x5E, "flute secret: no sprite"),
    (0x60, "dropped item: made during play"),
    (0x61, "dock: a tile object"),
    (0x62, "rock: a tile object, a background square until pushed"),
    (0x63, "rock wall: a tile object"),
    (0x64, "tree: a tile object"),
    (0x65, "gravestone: a tile object, a background square until pushed"),
    (0x66, "armos tile object"),
    (0x67, "rock wall: a tile object"),
    (0x68, "push block: a tile object, a background square until pushed"),
];

fn ported(kind: u8) -> bool {
    !NOT_PORTED.iter().any(|&(k, _)| k == kind)
}

#[test]
fn sprite_patterns_and_palettes_match_the_game() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let chr: Vec<Box<[u8; 0x1000]>> = (0..=9).map(|l| sprite_chr(prg, l)).collect();
    let failures = Mutex::new(Vec::new());
    let per_level = Mutex::new(BTreeMap::<u8, usize>::new());
    for_states(|name| {
        let Some(mut core) = to_play(name, false) else { return };
        // The palette Mode5Play_Init cues goes out with the next frame's transfer.
        for _ in 0..2 {
            core.run_frame(0, false);
        }
        if core.ram()[0x12] != 5 {
            return;
        }
        let (level, room) = (core.ram()[0x10], core.ram()[0xEB]);
        let at = format!("{name}: level {level} room 0x{room:02x}");
        let game: Vec<u8> = (0..0x1000).map(|a| core.bus().ppu_bus_peek(a)).collect();
        if let Some(i) = game.iter().zip(chr[usize::from(level)].iter()).position(|(a, b)| a != b) {
            failures.lock().unwrap().push(format!("{at}: sprite CHR differs first at ${i:04X}"));
        }
        let ours = sprite_palette(prg, level, room);
        let game: Vec<u8> = (0..16).map(|i| core.bus().ppu_bus_peek(0x3F10 + i)).collect();
        for r in 0..4 {
            for c in 1..4 {
                // Row 0 colour 1 is the tunic, which a ring changes.
                if (r, c) != (0, 1) && ours[r][c] != game[r * 4 + c] {
                    failures.lock().unwrap().push(format!("{at}: sprite palette {ours:02X?} != game {game:02X?}"));
                }
            }
        }
        *per_level.lock().unwrap().entry(level).or_default() += 1;
    });
    let per_level = per_level.into_inner().unwrap();
    let mut failures = failures.into_inner().unwrap();
    failures.dedup();
    eprintln!("rooms checked per level: {per_level:?}");
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
    assert!((0..=9).all(|l| per_level.contains_key(&l)), "a level is missing");
}

/// Remove `want` from `have` as a multiset; false if some sprite is missing.
fn take_all(have: &mut Vec<Sprite>, want: &[Sprite]) -> bool {
    for s in want {
        match have.iter().position(|h| h == s) {
            Some(i) => {
                have.swap_remove(i);
            }
            None => return false,
        }
    }
    true
}

#[derive(Default)]
struct Tally {
    /// Per type: draws checked, of them drawn empty.
    checked: BTreeMap<u8, (usize, usize)>,
    skipped: BTreeMap<u8, usize>,
    /// Types seen in a slot with metastate 0 (out of the spawn cloud, alive).
    out: BTreeSet<u8>,
    failures: Vec<String>,
    /// Checked draws searched for sprites the port missed, and (up to 3 a state) the misses.
    near: usize,
    extra: Vec<String>,
}

#[test]
fn draws_match_the_game() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let tally = Mutex::new(Tally::default());
    for_states(|name| {
        let Some(mut core) = to_play(name, false) else { return };
        let mut local = Tally::default();
        for frame in 1..=120 {
            // An object that was uninitialized or in its spawn cloud when the frame began runs no update (no
            // draw of its own) this frame, whatever its RAM says afterwards.
            let before = *core.ram();
            core.run_frame(0, false);
            let ram = core.ram();
            if ram[0x12] != 5 {
                break;
            }
            let level = ram[0x10];
            // OAM records the game wrote this frame, Link's own ($12, $13) aside.
            let mut oam: Vec<Sprite> = ram[0x200..0x300]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter(|&(i, r)| i != 0x12 && i != 0x13 && r[0] < 0xEF)
                .map(|(_, r)| Sprite { y: r[0], tile: r[1], attr: r[2], x: r[3] })
                .collect();
            let (mut checked_views, mut skipped_views) = (Vec::new(), Vec::new());
            for slot in 1..=0x0B {
                let v = view(ram, slot);
                if v.kind == 0 {
                    continue;
                }
                let idle_before =
                    before[0x492 + slot] == 0 && before[0x405 + slot] == 0 && before[0x34F + slot] == v.kind;
                // Aquamentus (slot 1, updated last) spreads its type-$55 fireballs after they drew themselves
                // (`Aquamentus_Shoot@SpreadOutFireballs`): their RAM no longer holds where they were drawn. A
                // Like-Like on the frame it catches Link (`ObjCaptureTimer` 1) drew itself, then moved onto Link.
                let moved_after_draw =
                    v.kind == 0x55 && ram[0x34F + 1] == 0x3D || v.kind == 0x17 && v.substate == 1;
                if !idle_before
                    || moved_after_draw
                    || ram[0x405 + slot] != 0
                    || v.invincibility != 0
                    || !ported(v.kind)
                {
                    *local.skipped.entry(v.kind).or_default() += 1;
                    if ram[0x405 + slot] == 0 {
                        local.out.insert(v.kind);
                    }
                    skipped_views.push(v);
                    continue;
                }
                let sprites = draw_object(prg, level, &v);
                let e = local.checked.entry(v.kind).or_default();
                e.0 += 1;
                e.1 += usize::from(sprites.is_empty());
                checked_views.push(v);
                if !take_all(&mut oam, &sprites) {
                    local.failures.push(format!(
                        "{name} frame {frame}: level {level} room 0x{:02x} slot {slot} type ${:02X}: {sprites:02X?} not all in OAM\n  view {v:02X?}\n  OAM left {oam:02X?}",
                        ram[0xEB], v.kind
                    ));
                }
            }
            // A sprite the game drew for a checked object but its port did not (a missing half, a wrong "not
            // drawn"): a leftover record on the object's row, within its 16 pixels, that no skipped slot (a spawn
            // cloud, a flashing monster) standing there could have drawn, nor slots $0C-$13 (Link's weapons, the
            // room item, which a monster can carry).
            for slot in 0x0C..=0x13 {
                skipped_views.push(ObjView { x: ram[0x70 + slot], y: ram[0x84 + slot], ..ObjView::default() });
            }
            let on_row = |s: &Sprite, v: &ObjView| s.y == v.y && s.x.wrapping_sub(v.x) < 16;
            // Skipped slots draw within a box around them: projectiles a few pixels off their Y, a Like-Like
            // where it stood before it caught Link.
            let around = |s: &Sprite, v: &ObjView| {
                s.y.wrapping_sub(v.y).wrapping_add(16) < 32 && s.x.wrapping_sub(v.x).wrapping_add(32) < 64
            };
            for v in &checked_views {
                let missed: Vec<&Sprite> = oam
                    .iter()
                    .filter(|s| s.y >= 0x3D && on_row(s, v) && !skipped_views.iter().any(|w| around(s, w)))
                    .collect();
                local.near += 1;
                if !missed.is_empty() && local.extra.len() < 3 {
                    local.extra.push(format!(
                        "{name} frame {frame}: slot {} type ${:02X} drew {:02X?} but the game also {missed:02X?}",
                        v.slot,
                        v.kind,
                        draw_object(prg, level, v)
                    ));
                }
            }
        }
        let mut t = tally.lock().unwrap();
        for (k, (a, b)) in local.checked {
            let e = t.checked.entry(k).or_default();
            e.0 += a;
            e.1 += b;
        }
        for (k, n) in local.skipped {
            *t.skipped.entry(k).or_default() += n;
        }
        t.out.extend(local.out);
        t.near += local.near;
        t.failures.extend(local.failures.into_iter().take(3));
        t.extra.extend(local.extra);
    });
    let t = tally.into_inner().unwrap();
    for (k, (n, empty)) in &t.checked {
        eprintln!("type ${k:02X}: {n} draws checked ({empty} drawn empty)");
    }
    eprintln!("skipped (metastate, flashing or not ported): {:?}", t.skipped);
    eprintln!("draws searched for missed sprites: {}; misses: {}", t.near, t.extra.len());
    for (k, why) in NOT_PORTED {
        eprintln!("not ported ${k:02X}: {why}");
    }
    assert!(t.failures.is_empty(), "{} mismatches:\n{}", t.failures.len(), t.failures.join("\n"));
    assert!(t.extra.is_empty(), "sprites the ported draws miss:\n{}", t.extra.join("\n"));
    for k in &t.out {
        assert!(t.checked.contains_key(k) || !ported(*k), "type ${k:02X} seen out of its cloud but never checked");
    }
}

/// Every spawn cloud the game draws in the first 120 frames of each named state's room is `spawn_cloud` of the
/// slot's position and the metastate it was in (the image the update draws before it may step on).
#[test]
fn spawn_clouds_match_the_game() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let counts = Mutex::new([0usize; 4]);
    let failures = Mutex::new(Vec::new());
    for_states(|name| {
        let Some(mut core) = to_play(name, false) else { return };
        for frame in 1..=120 {
            let before = *core.ram();
            core.run_frame(0, false);
            let ram = core.ram();
            if ram[0x12] != 5 {
                break;
            }
            let mut oam: Vec<Sprite> = ram[0x200..0x300]
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|r| r[0] < 0xEF)
                .map(|r| Sprite { y: r[0], tile: r[1], attr: r[2], x: r[3] })
                .collect();
            for slot in 1..=0x0B {
                let image = before[0x405 + slot];
                let kind = ram[0x34F + slot];
                if kind == 0 || !(1..=3).contains(&image) || before[0x492 + slot] != 0 || before[0x34F + slot] != kind {
                    continue;
                }
                let want = spawn_cloud(prg, ram[0x70 + slot], ram[0x84 + slot], image);
                counts.lock().unwrap()[usize::from(image)] += 1;
                if !take_all(&mut oam, &want) {
                    failures.lock().unwrap().push(format!(
                        "{name} frame {frame} slot {slot}: cloud image {image} {want:02X?} not all in OAM {oam:02X?}"
                    ));
                }
            }
        }
    });
    let counts = counts.into_inner().unwrap();
    let failures = failures.into_inner().unwrap();
    eprintln!("spawn clouds checked by image 1-3: {:?}", &counts[1..]);
    let mut by_state: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &failures {
        *by_state.entry(f.split(' ').next().unwrap_or("")).or_default() += 1;
    }
    assert!(
        failures.is_empty(),
        "{} mismatches, by state {by_state:?}:\n{}",
        failures.len(),
        failures[..failures.len().min(3)].join("\n")
    );
    assert!(counts[1..].iter().all(|&n| n > 100), "too few clouds: {counts:?}");
}

/// The types of the first quest's room lists and the objects their inits make.
const ROOM_TYPES: &[u8] = &[
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13,
    0x15, 0x16, 0x17, 0x1A, 0x1B, 0x1C, 0x1D, 0x20, 0x21, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2A, 0x2B, 0x2C, 0x2D,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F, 0x40, 0x41, 0x42, 0x43,
    0x44, 0x45, 0x47, 0x48, 0x49, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F, 0x50, 0x51, 0x52,
];

/// Frames of play watched from each named state for the idle timing.
const TIMED_FRAMES: usize = 300;

/// A type's idle loop as [`idle_views`] gives it, standing at a fixed place facing up in a level it appears in.
fn idle_loop(prg: &[u8], kind: u8) -> (u8, Vec<(u16, ObjView)>) {
    let level = if kind <= 0x11 || kind == 0x1A || kind == 0x20 || kind == 0x21 { 0 } else { 9 };
    let slot = if matches!(kind, 0x3A | 0x3B | 0x41) { 5 } else { 1 };
    (level, idle_views(prg, level, &Monster { slot, kind, x: 0x78, y: 0x8D, dir: 8, visible: true }))
}

/// How long the loop holds each image, the loop's last run joined to its first when they are the same image.
fn loop_runs(prg: &[u8], level: u8, views: &[(u16, ObjView)]) -> BTreeSet<u16> {
    let mut runs: Vec<u16> = views.iter().map(|&(n, _)| n).collect();
    if views.len() > 1 && draw_object(prg, level, &views[0].1) == draw_object(prg, level, &views[views.len() - 1].1) {
        let last = runs.pop().unwrap();
        runs[0] += last;
    }
    runs.into_iter().collect()
}

/// The game's object drawn as its idle loop would draw it: `idle` (the loop's view: its pose, place and facing)
/// with the counters the loop steps taken from the game's view. None when the game's object is not in the loop's
/// pose (a Tektite mid-jump or crouching, a Leever underground, a flyer off its top speed `flyer_speed`, a Blue
/// Wizzrobe not walking, a hand holding Link, ...).
fn as_idle(idle: &ObjView, game: &ObjView, flyer_speed: u8) -> Option<ObjView> {
    let posed = match game.kind {
        0x0D | 0x0E => game.state == 0 && game.timer >= 0x21,
        0x0F | 0x10 => game.state == 3,
        // ObjCaptureTimer: Link is free.
        0x17 => game.substate == 0,
        // `Flyer_Move` adds `Flyer_ObjSpeed & $E0` a frame; the loop flies at the type's top speed.
        0x1A => flyer_speed & 0xE0 == 0xA0,
        0x1B..=0x1D => flyer_speed & 0xE0 == 0xC0,
        // Walking (ObjTimer >= $10): the turn counter steps every other frame; it stands while the Wizzrobe
        // waits to teleport (timer $0F-$01) and while it teleports (timer 0).
        0x23 => game.timer >= 0x10,
        0x24 => game.state >> 6 == 2,
        0x25 | 0x26 => game.state == 1,
        // On its trip with Link free: catching him closes the hand at once.
        0x27 => game.state != 0 && game.substate == 0,
        0x42..=0x45 => game.gleeok.is_some(),
        _ => true,
    };
    posed.then(|| {
        let mut v = *idle;
        v.anim_frame = game.anim_frame;
        v.dist_traveled = game.dist_traveled;
        v.step = game.step;
        v.frame_counter = game.frame_counter;
        if let (Some(g), Some(o)) = (v.gleeok.as_mut(), game.gleeok) {
            g.body_frame = o.body_frame;
        }
        v
    })
}

/// Room types whose idle loop is not timed against the game, and why.
const NOT_TIMED: &[(u8, &str)] = &[
    (0x0D, "no named state shows a Blue Tektite on the ground; the Red one ($0E, the same update) is timed"),
    (0x11, "Zora: the loop is one still image"),
    (0x1C, "no named state shows a Red Keese at top speed; the Blue one ($1B, the same update) is timed"),
    (0x1D, "no named state shows a Black Keese at top speed; the Blue one ($1B, the same update) is timed"),
    (0x21, "Ghini: the loop is one still image"),
    (0x2C, "no named state shows a Blue Bubble; the Bubble ($2B, the same update) is timed"),
    (0x2D, "no named state shows a Red Bubble; the Bubble ($2B, the same update) is timed"),
    (0x33, "no named state shows a Blue Gohma; the Red one ($34, the same update) is timed"),
    (0x36, "Grumble: the loop is one still image"),
    (0x37, "Zelda: the loop is one still image"),
    (0x3A, "Lanmola: the loop is one still image (one segment a slot)"),
    (0x3B, "Lanmola: the loop is one still image (one segment a slot)"),
    (0x3C, "Manhandla: the loop is one still image (one part a slot)"),
    (0x3E, "Ganon: the loop is one still image"),
    (0x41, "Moldorm: the loop is one still image (one segment a slot)"),
    (0x42, "the one-necked Gleeok: no room spawns it; $43 and $45 (the same body) are timed"),
    (0x44, "no named state shows the three-necked Gleeok; $43 and $45 (the same body) are timed"),
    (0x49, "trap: the loop is one still image"),
    (0x4B, "person: the loop is one still image"),
    (0x4C, "person: the loop is one still image"),
    (0x4D, "person: the loop is one still image"),
    (0x4E, "person: the loop is one still image"),
    (0x4F, "person: the loop is one still image"),
    (0x50, "person: the loop is one still image"),
    (0x51, "person: the loop is one still image"),
    (0x52, "person: the loop is one still image"),
];

/// Runs of one image every timed type must show at least.
const MIN_RUNS: usize = 50;

/// Per type: how many runs of one image of each length the game showed.
type Runs = BTreeMap<u8, BTreeMap<u16, usize>>;

/// Each type's idle loop ([`idle_views`]) holds each image as long as the game does. For [`TIMED_FRAMES`] frames of
/// play from every named state, every slot out of its spawn cloud (not flashing, stunned or stopped by the clock)
/// and in its loop's pose is drawn as the loop draws it; the runs of one image (a stretch's first and last aside,
/// cut short) last as long as the loop's runs. Lag frames (the game's update did not run) are not counted. Every
/// room type not in [`NOT_TIMED`] shows at least [`MIN_RUNS`] runs; every loop frame draws something.
#[test]
fn idle_animation_timing_matches_the_game() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let loops: BTreeMap<u8, (u8, Vec<(u16, ObjView)>)> = ROOM_TYPES.iter().map(|&k| (k, idle_loop(prg, k))).collect();
    let runs = Mutex::new(Runs::new());
    for_states(|name| {
        let Some(mut core) = to_play(name, false) else { return };
        let mut local = Runs::new();
        // Per slot: the type of the stretch in the loop's pose, its last image, and its runs so far.
        let mut stretches: [Option<(u8, Vec<Sprite>, Vec<u16>)>; 12] = Default::default();
        let end = |stretch: &mut Option<(u8, Vec<Sprite>, Vec<u16>)>, local: &mut Runs| {
            if let Some((kind, _, lens)) = stretch.take()
                && lens.len() > 2
            {
                for &n in &lens[1..lens.len() - 1] {
                    *local.entry(kind).or_default().entry(n).or_default() += 1;
                }
            }
        };
        for _ in 0..TIMED_FRAMES {
            let before = *core.ram();
            core.run_frame(0, false);
            let ram = core.ram();
            if ram[0x15] == before[0x15] && ram[0x12] == 5 {
                // A lag frame: the game's update did not run (FrameCounter stands), so no object stepped.
                continue;
            }
            let (level, playing) = (ram[0x10], ram[0x12] == 5 && ram[0x66C] == 0);
            for (slot, stretch) in stretches.iter_mut().enumerate().skip(1) {
                let game = view(ram, slot);
                let kind = game.kind;
                let out = playing
                    && before[0x34F + slot] == kind
                    && before[0x492 + slot] == 0
                    && before[0x405 + slot] == 0
                    && ram[0x405 + slot] == 0
                    && ram[0x3D + slot] == 0
                    && game.invincibility == 0;
                let drawn = loops
                    .get(&kind)
                    .filter(|_| out)
                    .and_then(|(_, views)| as_idle(&views[0].1, &game, ram[0x41F + slot]))
                    .map(|v| draw_object(prg, level, &v));
                match (drawn, stretch.as_mut()) {
                    (Some(image), Some((k, last, lens))) if *k == kind => {
                        if *last == image {
                            *lens.last_mut().unwrap() += 1;
                        } else {
                            *last = image;
                            lens.push(1);
                        }
                    }
                    (drawn, _) => {
                        end(stretch, &mut local);
                        *stretch = drawn.map(|image| (kind, image, vec![1]));
                    }
                }
            }
            if ram[0x12] != 5 {
                break;
            }
        }
        for stretch in &mut stretches {
            end(stretch, &mut local);
        }
        let mut all = runs.lock().unwrap();
        for (kind, lens) in local {
            for (n, count) in lens {
                *all.entry(kind).or_default().entry(n).or_default() += count;
            }
        }
    });
    let runs = runs.into_inner().unwrap();
    let mut failures = Vec::new();
    for (&kind, (level, views)) in &loops {
        assert!(!views.is_empty(), "type ${kind:02X}: no idle frames");
        assert!(views.iter().all(|(_, v)| !draw_object(prg, *level, v).is_empty()), "type ${kind:02X}: an empty frame");
        let want = loop_runs(prg, *level, views);
        let seen = runs.get(&kind).cloned().unwrap_or_default();
        let not_timed = NOT_TIMED.iter().find(|&&(k, _)| k == kind).map(|&(_, why)| why);
        match not_timed {
            Some(why) => eprintln!("type ${kind:02X}: not timed: {why}"),
            None => eprintln!("type ${kind:02X}: loop runs {want:?}, game runs (length: count) {seen:?}"),
        }
        let wrong: Vec<u16> = seen.keys().copied().filter(|n| !want.contains(n)).collect();
        if !wrong.is_empty() {
            failures.push(format!("type ${kind:02X}: the game holds images {wrong:?} frames, the loop {want:?}"));
        }
        if not_timed.is_none() && seen.values().sum::<usize>() < MIN_RUNS {
            failures.push(format!("type ${kind:02X}: only {seen:?} runs seen"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
