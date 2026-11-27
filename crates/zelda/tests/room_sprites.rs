//! `zelda::graphics::sprites` against the running game: for every named state that reaches a room in play (game
//! mode 5), the sprite pattern table and palette decoded from the ROM equal the PPU's, and for some 120 frames of
//! play every monster slot's draw ported from the ROM equals sprites the game wrote to OAM that frame.
#![cfg(feature = "zcore")]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use zcore::{Rom, ZCore};
use zelda::graphics::monsters::Monster;
use zelda::graphics::sprites::{
    GleeokView, ObjView, Sprite, draw_object, idle_animation, idle_views, spawn_cloud, sprite_chr, sprite_palette,
    type_attr,
};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rom() -> Option<Arc<Rom>> {
    test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("valid Zelda ROM"))
}

/// Every named state (`triforce/states/*.state`), sorted.
fn named_states() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(repo().join("triforce/states"))
        .expect("states dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "state"))
        .collect();
    paths.sort();
    paths
}

/// Load a state and run it to its first frame of mode 5; None if it doesn't get there within 600 frames.
fn to_play(rom: &Arc<Rom>, path: &Path) -> Option<ZCore> {
    let file = zcore::state_file::decode(rom, &std::fs::read(path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut core = ZCore::power_on(rom.clone());
    core.restore(&file.machine);
    for _ in 0..600 {
        if core.ram()[0x12] == 5 {
            return Some(core);
        }
        core.run_frame(0, false);
    }
    None
}

/// Run `f` over the named states on all cores; `f` gets the state's file name.
fn for_states(f: impl Fn(&str, &Path) + Sync) {
    let paths = named_states();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(path) = paths.get(i) else { break };
                    f(&path.file_name().unwrap().to_string_lossy(), path);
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
    for_states(|name, path| {
        let Some(mut core) = to_play(&rom, path) else { return };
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
    for_states(|name, path| {
        let Some(mut core) = to_play(&rom, path) else { return };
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
    for_states(|name, path| {
        let Some(mut core) = to_play(&rom, path) else { return };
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

#[test]
fn idle_animations_are_draws() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let mut checked = 0;
    for &kind in ROOM_TYPES {
        let level = if kind <= 0x11 || kind == 0x1A || kind == 0x20 || kind == 0x21 { 0 } else { 9 };
        let slot = if matches!(kind, 0x3A | 0x3B | 0x41) { 5 } else { 1 };
        let monster = Monster { slot, kind, x: 0x78, y: 0x8D, dir: 8, visible: true };
        let views = idle_views(prg, level, 0, &monster);
        let frames = idle_animation(prg, level, 0, &monster);
        assert!(!frames.is_empty(), "type ${kind:02X}: no frames");
        assert_eq!(frames.len(), views.len());
        for (f, (n, v)) in frames.iter().zip(&views) {
            assert!(f.duration > 0 && f.duration == *n, "type ${kind:02X}: duration {}", f.duration);
            assert!(!f.sprites.is_empty(), "type ${kind:02X}: an empty frame");
            assert_eq!(f.sprites, draw_object(prg, level, v), "type ${kind:02X}");
            assert_eq!(v.attr, type_attr(prg, kind));
        }
        let hidden = Monster { visible: false, ..monster };
        assert!(idle_animation(prg, level, 0, &hidden).is_empty());
        checked += 1;
    }
    eprintln!("idle animations checked: {checked} types");
}
