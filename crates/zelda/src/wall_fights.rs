//! Bomb-wall rooms that are also fights (2.0.3.0; the owner, Nov 30: "Rooms where we need to bomb a wall to go
//! through AND kill enemies we should try to train the bomb drop to kill more enemies instead of clearing the room
//! then dropping the bomb. Best example is 1x53 but there are others too"; docs/experiments/wall-fights.md).
//!
//! - **The finder** ([`wall_steps`]): every step of a route that leaves its room through a wall a bomb opens (a
//!   dungeon room's game.yaml `bomb_walls`, an overworld room's `bomb_secret` rock wall over its cave), from route
//!   data alone, with what the step is to the owner's item ([`WallExit`]): it opens the wall on that visit and
//!   fights the room, or the wall is open already, or the room makes no monster, or the plan kills none.
//! - **The visit's record** ([`WallBombStats`], the chain record's `wall_bomb_<field>`): when the wall's bomb went
//!   down, what it caught, when the wall opened.
//!
//! The game's rules the two rest on (zelda-asm `src/bank7/bomb.asm`, `src/bank5/update-doors.asm`,
//! `src/bank1/sword-bomb-arrow-collision.asm`):
//! - a bomb's fuse is `$30` frames, its blast `$18`, its clouds `$0C` (asm:Bomb_StateTimes); only the blast hurts, `$40`
//!   to every monster whose middle is under `$18` pixels from the bomb's on both axes
//!   (asm:Bomb_CheckBombOrFireVsMonster), and nothing in it harms Link (asm:Bomb_Update);
//! - a dungeon wall is tested once, on the frame the blast ends, for a bomb under `$18` pixels from its hotspot on
//!   both axes (asm:Bomb_TryOpenWall, asm:Bomb_WallHotspotsX); the door command it starts opens the wall 8 frames
//!   later and saves it open in this room and, the opposite side, in the room behind it (asm:Door_Update): 80 frames
//!   from the bomb to the hole, and a wall opened from either side stays open from both.

use crate::change::Change;
use crate::enums::{Direction, MapLocation};
use crate::game_map::{GameMap, RouteStep, StepClear, TreasureRule, Way, room_monsters};
use std::collections::HashMap;

/// `banked_kills` that leave the room empty whatever it makes (the game's "all dead", `RouteStep::banked_kills`).
const ALL_DEAD: u8 = 15;

/// What a step leaving through a wall a bomb opens is to the owner's item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallExit {
    /// The step opens the wall on this visit and the plan fights the room (`clear: true|N` with monsters there).
    Fight,
    /// The wall is open before the step: route step `by` opened it, from this side or the other (asm:Door_Update
    /// saves both).
    Open { by: usize },
    /// The room makes no monster on this visit: none in its list but hazards and persons, or all of them banked.
    Empty,
    /// The plan kills none (`clear: false`): the room is crossed to the wall.
    Crossing,
}

impl WallExit {
    /// `fight`, `open`, `empty`, `crossing`.
    pub const fn name(self) -> &'static str {
        match self {
            WallExit::Fight => "fight",
            WallExit::Open { .. } => "open",
            WallExit::Empty => "empty",
            WallExit::Crossing => "crossing",
        }
    }
}

/// One step leaving through a wall a bomb opens ([`wall_steps`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WallStep {
    /// The route step.
    pub index: usize,
    pub location: MapLocation,
    pub entry: String,
    /// `N`/`S`/`E`/`W`: a dungeon bomb wall; `cave`: an overworld rock wall.
    pub exit: String,
    /// The way of the run-time clips switch the row is for. None: the step is on both ways and they agree.
    pub way: Option<Way>,
    pub kind: WallExit,
    /// The monsters the room makes on this visit, at most (its game.yaml list without hazards and persons, less the
    /// step's `banked_kills`; an earlier step's kills the route does not bank are not taken off), and those of them
    /// the plan kills (`clear:`).
    pub monsters: u8,
    pub kills: u8,
    /// What the fight is for: `treasure: clear`, `the room's <treasure>` (a step that takes it), else `clear`.
    /// Empty when the plan kills none.
    pub why: String,
}

/// The wall a step leaves through: (the room behind it, the side it has there). None for any other exit.
fn wall_of(map: &GameMap, step: &RouteStep) -> Option<(MapLocation, Option<Direction>)> {
    let room = map.get(step.location())?;
    let behind = room.exits.get(step.exit.as_str())?.destination;
    match Direction::from_exit(&step.exit) {
        Some(d) if step.level != 0 && room.bomb_walls.contains(&step.exit) => Some((behind, Some(d))),
        None if step.exit == "cave" && step.level == 0 && !step.in_cave && room.bomb_secret.is_some() => {
            Some((behind, None))
        }
        _ => None,
    }
}

/// The step's row on one way: `opened` is who opened each wall (room, side; None: its rock wall) so far.
fn classify(
    map: &GameMap,
    index: usize,
    step: &RouteStep,
    opened: &HashMap<(MapLocation, Option<Direction>), usize>,
) -> Option<WallStep> {
    let (_, side) = wall_of(map, step)?;
    let location = step.location();
    let room = map.get(location)?;
    let made = u8::try_from(room_monsters(location, room)).unwrap_or(u8::MAX);
    let banked = step.banked_kills.unwrap_or(0);
    let monsters = if banked >= ALL_DEAD { 0 } else { made.saturating_sub(banked) };
    let kills = step.clear.unwrap_or(StepClear::None).kills(monsters).min(monsters);
    let kind = match opened.get(&(location, side)) {
        Some(&by) => WallExit::Open { by },
        None if monsters == 0 => WallExit::Empty,
        None if kills == 0 => WallExit::Crossing,
        None => WallExit::Fight,
    };
    let takes = matches!(step.treasure, TreasureRule::Take | TreasureRule::IfBombsBelow(_));
    let why = match (kills, step.treasure, room.treasure.as_deref()) {
        (0, _, _) => String::new(),
        (_, TreasureRule::Clear, _) => "treasure: clear".to_owned(),
        (_, _, Some(treasure)) if takes => format!("the room's {treasure}"),
        _ => "clear".to_owned(),
    };
    Some(WallStep {
        index,
        location,
        entry: step.entry.clone(),
        exit: step.exit.clone(),
        way: None,
        kind,
        monsters,
        kills,
        why,
    })
}

/// Every step of `route` that leaves its room through a wall a bomb opens, in step order (module doc). A wall is
/// open once a step of the same way has left through it, from either side; a step both ways share has one row
/// where they agree, else one a way (clips first). Empty for a route the map lacks.
pub fn wall_steps(map: &GameMap, route: &str) -> Vec<WallStep> {
    let Some(steps) = map.routes.get(route) else { return Vec::new() };
    let map = map.for_route(route);
    let ways = [Way::Clips, Way::Plain].map(|way| {
        let mut opened: HashMap<(MapLocation, Option<Direction>), usize> = HashMap::new();
        steps
            .iter()
            .enumerate()
            .map(|(index, step)| {
                if !step.on_way(way.clips()) {
                    return None;
                }
                let row = classify(map, index, step, &opened);
                if let Some((behind, side)) = wall_of(map, step) {
                    opened.entry((step.location(), side)).or_insert(index);
                    if let Some(d) = side {
                        opened.entry((behind, Some(d.opposite()))).or_insert(index);
                    }
                }
                row
            })
            .collect::<Vec<_>>()
    });
    let [clips, plain] = ways;
    let mut rows = Vec::new();
    for (index, (clip, plain)) in clips.into_iter().zip(plain).enumerate() {
        match (steps[index].way, clip, plain) {
            (Some(way), a, b) => rows.extend(a.or(b).map(|row| WallStep { way: Some(way), ..row })),
            (None, Some(a), Some(b)) if a == b => rows.push(a),
            (None, a, b) => {
                rows.extend(a.map(|row| WallStep { way: Some(Way::Clips), ..row }));
                rows.extend(b.map(|row| WallStep { way: Some(Way::Plain), ..row }));
            }
        }
    }
    rows
}

/// What a step did at the wall the route leaves the room through (`crate::objectives::GameCompletion::wall_event`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WallEvent {
    /// A bomb went down in the wall's reach while it was shut, `age` frames before the step's end
    /// (`crate::bombs::bomb_age`: a BOMB action plays the item sub-screen first when bombs are not in hand).
    pub laid: bool,
    pub age: u32,
    /// The wall opened.
    pub opened: bool,
}

/// The look-ahead's own credit on the step: each credited hit (`Change::enemies_hit`) less the damage the step saw
/// land on that slot (`Change::observed`). On the step that lays a bomb it is the bomb's: its blast is `$30` frames
/// off, so none of it lands in the step, and a sword's or a beam's hit landing in the same step is observed and left
/// out. Short only where an earlier weapon's pending prediction took a hit observed on the same slot in the step
/// (the ledger's discount): the bomb's share then comes out that much smaller.
pub fn look_ahead_hits(change: &Change) -> impl Iterator<Item = (u8, i32)> + '_ {
    change.enemies_hit.iter().filter_map(|&(slot, credited)| {
        let seen: i32 = change.observed.enemies_hit.iter().filter(|&&(s, _)| s == slot).map(|&(_, d)| d).sum();
        (credited > seen).then_some((slot, credited - seen))
    })
}

/// The monsters [`look_ahead_hits`] kill: a share whose damage is the monster's health at the step's end or more
/// (the look-ahead plays from there, after whatever the step itself landed).
pub fn look_ahead_kills(change: &Change) -> u32 {
    let curr = &change.state;
    let kills = |&(slot, damage): &(u8, i32)| curr.enemy_by_index(slot).is_some_and(|e| damage >= e.health.max(1));
    look_ahead_hits(change).filter(kills).count() as u32
}

/// One room visit's bombs at the wall the route leaves through (module doc; the chain record's
/// `wall_bomb_<field>`). What a bomb caught is the look-ahead's own credit on the step that laid it
/// ([`look_ahead_hits`]; `crate::bombs::BombStats::hits` takes every credited hit of that step): the blast played
/// ahead with no input, so a monster Link's sword reaches first, or one his fight draws into the blast later, is not
/// in it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WallBombStats {
    /// Bombs laid in the wall's reach while it was shut.
    pub laid: u32,
    /// The visit's frames when the first of them went down (the frame of the press, from its fuse; 0 with none), and
    /// the living monsters in the room when the step that laid it began.
    pub laid_frame: u64,
    pub laid_alive: u32,
    /// The monsters those bombs hit, and those of them they kill.
    pub hits: u32,
    pub kills: u32,
    /// The wall opened in the visit (0 or 1), and the visit's frames at the end of the step it opened in (0 with
    /// none): 80 frames after its bomb (module doc).
    pub opened: u32,
    pub open_frame: u64,
}

impl WallBombStats {
    /// Counts one step: `event` is what it did at the wall, `visit_frames` the visit's frames before it.
    pub fn update(&mut self, change: &Change, event: WallEvent, visit_frames: u64) {
        let after = visit_frames + u64::from(change.frames + change.menu_frames);
        if event.laid {
            if self.laid == 0 {
                self.laid_frame = after.saturating_sub(u64::from(event.age));
                self.laid_alive = change.previous.enemies.iter().filter(|e| !e.is_dying()).count() as u32;
            }
            self.laid += 1;
            if change.placed_bomb() {
                self.hits += look_ahead_hits(change).count() as u32;
                self.kills += look_ahead_kills(change);
            }
        }
        if event.opened && self.opened == 0 {
            self.opened = 1;
            self.open_frame = after;
        }
    }

    /// `(name, value)` of every field, as the chain record's JSON `wall_bomb_<name>`.
    pub fn fields(&self) -> [(&'static str, u64); 7] {
        [
            ("laid", u64::from(self.laid)),
            ("laid_frame", self.laid_frame),
            ("laid_alive", u64::from(self.laid_alive)),
            ("hits", u64::from(self.hits)),
            ("kills", u64::from(self.kills)),
            ("opened", u64::from(self.opened)),
            ("open_frame", self.open_frame),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loc(level: u8, room: u8) -> MapLocation {
        MapLocation::new(level, room, false)
    }

    fn rows(map: &GameMap) -> Vec<WallStep> {
        wall_steps(map, "d3first")
    }

    fn at(rows: &[WallStep], level: u8, room: u8, entry: &str, exit: &str) -> Vec<WallStep> {
        let here = |r: &&WallStep| r.location == loc(level, room) && r.entry == entry && r.exit == exit;
        rows.iter().filter(here).cloned().collect()
    }

    /// The owner's list (`~/zelda/2.0.3.0-takes.md`, Dec 3): `d3first` has four steps that open a bomb wall and
    /// fight the room on the same visit, in the route's order: 3:0x5b's last pass from W out E (Red Darknuts, the
    /// room's bombs), 1:0x53 from S out N (five Stalfos, the room's key), 9:0x56 from S out W (two Zols and two
    /// Like-Likes, its key; the two Bubbles are no monsters of the room) and 9:0x20 out of the stairs N on the plain
    /// way (five Wizzrobes, `treasure: clear`). No overworld rock wall is one.
    #[test]
    fn d3first_has_four_wall_fights() {
        let rows = rows(&GameMap::builtin());
        let fights: Vec<_> = rows.iter().filter(|r| r.kind == WallExit::Fight).collect();
        let got: Vec<_> = fights
            .iter()
            .map(|r| (r.location, r.entry.as_str(), r.exit.as_str(), r.way, r.monsters, r.kills, r.why.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                (loc(3, 0x5b), "W", "E", None, 3, 3, "the room's bombs"),
                (loc(1, 0x53), "S", "N", None, 5, 5, "the room's key"),
                (loc(9, 0x56), "S", "W", None, 4, 4, "the room's key"),
                (loc(9, 0x20), "cave", "N", Some(Way::Plain), 5, 5, "treasure: clear"),
            ]
        );
        assert!(fights.iter().all(|r| r.location.level != 0 && r.exit != "cave"), "no rock wall is a fight");
        assert!(rows.iter().any(|r| r.exit == "cave"), "the rock walls are listed: {rows:?}");
        assert!(wall_steps(&GameMap::builtin(), "no-such-route").is_empty());
    }

    /// The near misses the owner's sheet names, each for the sheet's reason: 9:0x10 out S after its cellar leaves by
    /// the wall 9:0x20's bomb opened from the other side, and so does 9:0x07 out S after the ring cellar (9:0x17's;
    /// the ring stretch, which 2.0.3.0 takes off the route: checked while a step is there); 9:0x06's one "monster" is
    /// the old man and 4:0x11 is the rupee room: no monster; 8:0x6e's Manhandla and 9:0x20 on the clips way are
    /// crossed (`clear: false`); 3:0x5b's first pass leaves by no wall.
    #[test]
    fn the_near_misses_are_told_apart() {
        let rows = rows(&GameMap::builtin());
        let kinds = |level, room, entry: &str, exit: &str| -> Vec<(Option<Way>, &'static str)> {
            at(&rows, level, room, entry, exit).iter().map(|r| (r.way, r.kind.name())).collect()
        };
        let opener = |level, room, entry: &str, exit: &str| -> Vec<MapLocation> {
            at(&rows, level, room, entry, exit)
                .iter()
                .filter_map(|r| match r.kind {
                    WallExit::Open { by } => Some(rows.iter().find(|o| o.index == by).expect("a wall step").location),
                    _ => None,
                })
                .collect()
        };
        let after_cellar = kinds(9, 0x10, "cave", "S");
        assert!(!after_cellar.is_empty() && after_cellar.iter().all(|&(_, kind)| kind == "open"), "{after_cellar:?}");
        assert!(opener(9, 0x10, "cave", "S").iter().all(|&by| by == loc(9, 0x20)));
        let ring = at(&rows, 9, 0x07, "cave", "S");
        assert!(ring.iter().all(|r| matches!(r.kind, WallExit::Open { .. })), "{ring:?}");
        assert!(opener(9, 0x07, "cave", "S").iter().all(|&by| by == loc(9, 0x17)));
        assert_eq!(kinds(9, 0x06, "S", "W"), [(None, "empty")]);
        assert_eq!(kinds(4, 0x11, "S", "N"), [(None, "empty")]);
        assert_eq!(kinds(8, 0x6e, "S", "N"), [(None, "crossing")]);
        assert_eq!(kinds(9, 0x20, "cave", "N"), [(Some(Way::Clips), "crossing"), (Some(Way::Plain), "fight")]);
        assert!(at(&rows, 3, 0x5b, "S", "N").is_empty());
        assert!(rows.windows(2).all(|w| w[0].index <= w[1].index), "in step order");
    }
}
