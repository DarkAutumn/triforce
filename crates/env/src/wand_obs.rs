//! The two observation keys of a task with `items: {wand: true}` (schema 15, [`WAND_OBS_SCHEMA`]): `wand`, what Link's
//! wand, his shot and his fires are doing and what the magic shot of a swing each way would, and `entity_wand`, what a
//! swing with both buttons each way would touch of each monster. A 100% network's alone: any%'s observation is
//! `OBS_SPEC`'s 17 keys, built and laid out as before (the owner, Dec 22).
//!
//! Beside them the network reads `link`'s `rod`, `book`, `sword_blocked` and `sword_blocked_time`, and each monster's
//! health, flash and what it is immune to. Arithmetic on what is on the screen: nothing is played ahead, no random byte
//! is read (`crates/env/tests/wand_obs.rs`), and a monster that isn't drawn has no columns and stops no forecast shot.
//! Every column is 0 while Link holds no wand but the shot's and the fires', which a beam and a candle fill too.

use crate::observation::{NUM_ENTITY_SLOTS, ObsKeySpec};
use zelda::actions::CARDINALS;
use zelda::game::GameView;
use zelda::tiles::Grid;
use zelda::wand::{self, Part};

/// 15: schema 14 and these two keys. Written by a task with `items: {wand: true}` alone; every other task writes
/// [`crate::observation::OBS_SCHEMA_VERSION`].
pub const WAND_OBS_SCHEMA: u32 = 15;

pub const WAND_SIZE: usize = 35;
pub const ENTITY_WAND_SIZE: usize = 9;

/// `frames` columns' scale: a candle's fire from its start to its end (95 frames), the longest of them, and a shot's
/// press to its hit (from the far end of the overworld's screen, 12 + 80).
const FRAMES: f32 = 96.0;
/// `reach`'s: a shot's longest way.
const REACH: f32 = 256.0;

/// The columns of `wand`, then those of `entity_wand`.
pub fn feature_names() -> (Vec<String>, Vec<String>) {
    let ways = CARDINALS.map(|d| d.name());
    let mut link: Vec<String> = ["wand_usable", "wand_on_b", "fire_ready"].map(String::from).to_vec();
    link.extend(["live", "magic", "dx", "dy"].into_iter().chain(ways).map(|c| format!("shot_{c}")));
    for fire in ["fire_a", "fire_b"] {
        link.extend(["live", "dx", "dy", "frames"].map(|c| format!("{fire}_{c}")));
    }
    for c in ["meets", "hurts", "frames", "reach"] {
        link.extend(ways.map(|d| format!("cast_{c}_{d}")));
    }
    let mut entity: Vec<String> = Vec::new();
    for c in ["windup", "blade"] {
        entity.extend(ways.map(|d| format!("{c}_{d}")));
    }
    entity.push("in_fire".into());
    (link, entity)
}

/// The keys, after `OBS_SPEC`'s.
pub const WAND_OBS_SPEC: [ObsKeySpec; 2] = [
    ObsKeySpec { key: "wand", shape: &[WAND_SIZE], vocab: None, dtype: "float32", low: -1.0, high: 1.0 },
    ObsKeySpec {
        key: "entity_wand",
        shape: &[NUM_ENTITY_SLOTS, ENTITY_WAND_SIZE],
        vocab: None,
        dtype: "float32",
        low: 0.0,
        high: 1.0,
    },
];

/// The two keys' values.
#[derive(Clone, Debug, PartialEq)]
pub struct WandBlock {
    pub wand: [f32; WAND_SIZE],
    pub entity_wand: [[f32; ENTITY_WAND_SIZE]; NUM_ENTITY_SLOTS],
}

const SHOT: usize = 3;
const FIRES: usize = SHOT + 8;
const CAST: usize = FIRES + 8;

fn b(v: bool) -> f32 {
    f32::from(u8::from(v))
}

/// The keys of `state`; `seen`: the monster in that object slot (1-11) is drawn. `wand_usable` says the buttons make a
/// swing with it now, not that the mask offers one: the mask counts monsters that aren't drawn (`wand::useful`).
pub fn wand_block(state: &GameView, grid: &Grid, seen: impl Fn(u8) -> bool) -> WandBlock {
    let mut v = [0f32; WAND_SIZE];
    let mut rows = [[0f32; ENTITY_WAND_SIZE]; NUM_ENTITY_SLOTS];
    let (x, y) = (state.link.position.x, state.link.position.y);
    let place = |px: u8, py: u8| [(i32::from(px) - x) as f32 / 255.0, (i32::from(py) - y) as f32 / 176.0].map(|c| c.clamp(-1.0, 1.0));
    if let Some(shot) = wand::flying(state) {
        (v[SHOT], v[SHOT + 1]) = (1.0, b(shot.magic));
        v[SHOT + 2..SHOT + 4].copy_from_slice(&place(shot.x, shot.y));
        for (i, d) in CARDINALS.into_iter().enumerate() {
            v[SHOT + 4 + i] = b(shot.dir & d.value() != 0);
        }
    }
    let fires = wand::fires(state);
    for (i, fire) in fires.iter().enumerate() {
        let Some(fire) = fire else { continue };
        let at = FIRES + 4 * i;
        v[at] = 1.0;
        v[at + 1..at + 3].copy_from_slice(&place(fire.x, fire.y));
        v[at + 3] = (fire.frames as f32 / FRAMES).min(1.0);
    }
    if !wand::holds_rod(state) {
        return WandBlock { wand: v, entity_wand: rows };
    }
    v[0] = b(!wand::directions(state).is_empty());
    v[1] = b(state.peek(zelda::submenu::ADDR_SELECTED_ITEM as u16) == wand::SLOT);
    v[2] = b(wand::lights_fire(state));
    let presses = CARDINALS.map(|d| wand::press(state, d));
    for (i, press) in presses.iter().enumerate() {
        let Some(press) = press else { continue };
        let Some(bound) = wand::shot_end(state, press) else { continue };
        let meet = wand::shot_meets(state, grid, press, &seen);
        let (ex, ey) = meet.map_or(bound, |m| m.at);
        v[CAST + i] = b(meet.is_some());
        v[CAST + 4 + i] = b(meet.is_some_and(|m| m.hurts));
        v[CAST + 8 + i] = meet.map_or(0.0, |m| (m.frame as f32 / FRAMES).min(1.0));
        v[CAST + 12 + i] = ((i32::from(ex) - x).abs().max((i32::from(ey) - y).abs()) as f32 / REACH).min(1.0);
    }
    for e in state.enemies.iter().filter(|e| (1..NUM_ENTITY_SLOTS as u8).contains(&e.index) && seen(e.index)) {
        let row = &mut rows[usize::from(e.index) - 1];
        for (i, stab) in wand::stabs(state, grid, e, &presses).into_iter().enumerate() {
            (row[i], row[4 + i]) = (b(stab.windup), b(stab.blade));
        }
        let middle = wand::middle_of(state, e);
        let burns = wand::hurts_now(state, e, Part::Fire, zelda::Direction::N);
        row[8] = b(burns && fires.iter().flatten().any(|f| wand::fire_touches(f.x, f.y, middle)));
    }
    WandBlock { wand: v, entity_wand: rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_names_are_the_columns() {
        let (link, entity) = feature_names();
        assert_eq!((link.len(), entity.len()), (WAND_SIZE, ENTITY_WAND_SIZE));
        for (i, name) in [
            (SHOT, "shot_live"),
            (SHOT + 4, "shot_N"),
            (FIRES, "fire_a_live"),
            (FIRES + 7, "fire_b_frames"),
            (CAST, "cast_meets_N"),
            (CAST + 4, "cast_hurts_N"),
            (CAST + 15, "cast_reach_E"),
        ] {
            assert_eq!(link[i], name);
        }
        assert_eq!((entity[0].as_str(), entity[7].as_str()), ("windup_N", "blade_E"));
    }
}
