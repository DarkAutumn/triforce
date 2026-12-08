//! The env's objective attachment (`ZeldaEnv._attach_objectives`): the route objective of a state plus, with
//! PBRS (or the `target` observation) on, the wavefront to its targets.

use crate::config::{RewardConfig, SpecialistConfig};
use std::borrow::Cow;
use std::sync::Arc;
use zelda::enums::{Direction, Tile, item};
use zelda::game::GameView;
use zelda::objectives::{GameCompletion, GanonPhase, Objective, ObjectiveKind, Role};
use zelda::room::{Target, Wavefront};

/// A state's objective and PBRS wavefront.
#[derive(Clone, Debug)]
pub struct Attached {
    pub objective: Objective,
    /// None with PBRS and `obs.target` off, or on game over.
    pub wavefront: Option<Arc<Wavefront>>,
}

/// A clock Link must not take (round 26, 7:0x0d): one lying in a room while a Wallmaster is still to come
/// (`zelda::game::wallmaster_to_come`: out or waiting in the wall, not dying).  Under the clock a Wallmaster that
/// comes out stays where it starts, two squares inside the wall, out of the sword's and the boomerang's reach, and the
/// room can't be cleared any more.
fn clock_is_a_trap(state: &GameView, id: i16) -> bool {
    id == item::CLOCK && zelda::game::wallmaster_to_come(&state.ram()[..0x800])
}

/// The tiles of the fence round such a clock (2.0.3.0, the owner, Dec 4: "Fence it"; [`clock_is_a_trap`],
/// `zelda::game::clock_fence_tiles`: every place Link or his swing could take it from, which the mask keeps him out
/// of): the path search goes round them and no target lies on them (a hand dies on the wall line, so its clock lies
/// on a spot that would bring the next out). Until 2.0.3.0 the tiles he would touch it from alone.
fn trap_tiles(state: &GameView) -> Vec<Tile> {
    state.clock_fence_tiles()
}

/// Whether the dropped item `id` is a PBRS target under `reward` with Link at `state`'s health:
/// `nearby_items` takes hearts and clocks; `item_targets` every dropped item, hearts and fairies only below max
/// health (and with `drops_first`, the family's or the route step's: [`drops_first`], bombs only below the bomb
/// maximum); `heal_targets` hearts and fairies alone, below max health. Under a route's bomb floor (`bag`,
/// `Objective::bag_drops`, round 37) bombs are one below the bomb maximum and only there, in every family. The
/// room's own treasure is never one (it is the objective's business), nor a clock while a Wallmaster lives
/// ([`clock_is_a_trap`]). The bag is Link's own bombs (`own_bombs`, `Objective::own_bombs`: a cheated wall bomb
/// never fills it).
fn is_item_target(reward: &RewardConfig, drops_first: bool, bag: bool, state: &GameView, own_bombs: i32, id: i16) -> bool {
    if id < 0 || clock_is_a_trap(state, id) {
        return false;
    }
    if bag && id == item::BOMBS {
        return own_bombs < state.bomb_max();
    }
    let heals = id == item::HEART || id == item::FAIRY;
    if reward.item_targets {
        if drops_first && id == item::BOMBS {
            return own_bombs < state.bomb_max();
        }
        return !heals || !state.is_health_full();
    }
    if reward.heal_targets && heals && !state.is_health_full() {
        return true;
    }
    reward.nearby_items && (id == item::HEART || id == item::CLOCK)
}

/// Whether the dropped item `id` is worth a detour to Link at `state` (round 25): bombs below his bomb maximum (his
/// own bombs, `own_bombs`: `Objective::own_bombs`), a heart or fairy below max health.
pub fn wanted_drop(state: &GameView, own_bombs: i32, id: i16) -> bool {
    match id {
        item::BOMBS => own_bombs < state.bomb_max(),
        item::HEART | item::FAIRY => !state.is_health_full(),
        _ => false,
    }
}

/// The wanted bomb drops lying in `state`'s room that are not about to vanish (16 or more lifetime ticks left, about 32
/// frames; the critic's `penalty-left-drop` counts the same): what an exit leaves behind under the task's
/// `endings: {drops-left: ...}` (round 43, Manhandla's and Dodongo's bombs). None while Link's own bombs fill the bag.
pub fn bombs_left_behind(state: &GameView, own_bombs: i32) -> usize {
    state.items.iter().filter(|it| it.id == item::BOMBS && it.timer >= 16 && wanted_drop(state, own_bombs, it.id)).count()
}

/// Whether the wanted drops come first for `objective`: the family's `reward.drops_first` (round 25) or the route
/// step's `drops: first` (round 31, 6:0x78: `Objective::drops_first`).
fn drops_first(reward: &RewardConfig, objective: &Objective) -> bool {
    reward.drops_first || objective.drops_first
}

/// The tiles of the dropped items `reward` (and, `bag`, the route's bomb floor) makes PBRS targets.
fn item_targets<'a>(
    reward: &'a RewardConfig,
    drops_first: bool,
    bag: bool,
    state: &'a GameView,
    own_bombs: i32,
) -> impl Iterator<Item = Target> + 'a {
    state
        .items
        .iter()
        .filter(move |it| is_item_target(reward, drops_first, bag, state, own_bombs, it.id))
        .flat_map(|it| it.take_tiles(state.link_bounds()).into_iter().map(Target::Tile))
}

/// Once `objective` is no fight (the room's monsters are dead, or a room only crossed), the drops that come first
/// as the only targets until taken or gone: with [`drops_first`] the tiles of the wanted drops lying in the room
/// ([`wanted_drop`]; round 25, the owner: "make it a primary objective to pick them up on win"); under the route's
/// bomb floor (`Objective::bag_drops`, round 37) the dropped bombs below the bomb maximum, while Link can reach them
/// (the owner, Nov 22: no push out of the room past bombs he could take). None without any.
fn drops_first_targets(reward: &RewardConfig, state: &GameView, objective: &Objective) -> Option<Vec<Target>> {
    let first = drops_first(reward, objective);
    if !(first || objective.bag_drops) || objective.kind == ObjectiveKind::Fight {
        return None;
    }
    let tiles: Vec<Target> = state
        .items
        .iter()
        .filter(|it| wanted_drop(state, objective.own_bombs, it.id) && (first || it.id == item::BOMBS))
        .flat_map(|it| it.take_tiles(state.link_bounds()).into_iter().map(Target::Tile))
        .collect();
    if tiles.is_empty() || (!first && wavefront_to(state, objective, &tiles).get(state.link.tile()).is_none()) {
        return None;
    }
    Some(tiles)
}

/// The wavefront to `objective`'s `targets` (locked doors count as open while Link holds a key in a dungeon; the
/// grid-point skips are jumps when the objective's specialist has clips on; a clock that must not be taken is
/// walked round, [`trap_tiles`]).
fn wavefront_to(state: &GameView, objective: &Objective, targets: &[Target]) -> Wavefront {
    let locked: Vec<Direction> = if state.keys() > 0 && state.level() > 0 {
        [Direction::N, Direction::S, Direction::E, Direction::W]
            .into_iter()
            .filter(|&d| state.is_door_locked(d))
            .collect()
    } else {
        Vec::new()
    };
    state.room().wavefront(targets, &trap_tiles(state), &locked, objective.clips)
}

/// Whether a specialist needs the wavefront: for PBRS or for its `target` observation.
pub fn needs_wavefront(config: &SpecialistConfig) -> bool {
    config.reward.pbrs || config.obs.target
}

/// The objective of `state` (`prev` is the previous state of the episode) and, with `wavefront` (see
/// [`needs_wavefront`]), the wavefront to its PBRS targets, dropped items included as `reward.nearby_items` /
/// `reward.item_targets` say.
pub fn attach(
    gc: &mut GameCompletion,
    prev: Option<&GameView>,
    state: &GameView,
    reward: &RewardConfig,
    wavefront: bool,
) -> Attached {
    attach_objective(gc.objectives(prev, state), state, reward, wavefront)
}

/// The monsters' tiles among `objective`'s PBRS targets while a Bubble's curse blocks Link's sword (`$4C`/`$52E`,
/// [`GameView::is_sword_blocked`]; 2.0.3.0, the owner's Bubbles ruling, Dec 4: "no walking reward toward monsters while
/// the sword is cursed"): no target while he can't strike (Shape69: in 7x49, 8x3f and 9x56 he spent 78-83% of the
/// cursed time within two tiles of a monster, paid to walk at them). The exit, the treasure and the drops stay; a tile
/// that is also something else's stays. Empty while the sword works.
fn cursed_monsters(objective: &Objective, state: &GameView) -> Vec<Target> {
    if !state.is_sword_blocked() {
        return Vec::new();
    }
    let other = |t: &Target| objective.labels.iter().any(|(u, role)| u == t && !matches!(role, Role::Monster { .. }));
    objective
        .labels
        .iter()
        .filter(|(t, role)| matches!(role, Role::Monster { .. }) && objective.pbrs_targets.contains(t) && !other(t))
        .map(|(t, _)| *t)
        .collect()
}

/// [`attach`] for a route objective computed elsewhere (a chain's): the dropped items `reward` makes PBRS
/// targets join its targets (or, with `drops_first` after the fight, replace them) and, with `wavefront`, the
/// wavefront to them is built. While the sword is cursed the monsters are none ([`cursed_monsters`]).
pub fn attach_objective(
    mut objective: Objective,
    state: &GameView,
    reward: &RewardConfig,
    wavefront: bool,
) -> Attached {
    for target in cursed_monsters(&objective, state) {
        objective.pbrs_targets.remove(&target);
    }
    let first = drops_first(reward, &objective);
    match drops_first_targets(reward, state, &objective) {
        Some(drops) => objective.pbrs_targets = drops.into_iter().collect(),
        None => objective.pbrs_targets.extend(item_targets(reward, first, objective.bag_drops, state, objective.own_bombs)),
    }
    let wavefront = (wavefront && !state.game_over()).then(|| {
        let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
        Arc::new(wavefront_to(state, &objective, &targets))
    });
    Attached {
        objective,
        wavefront,
    }
}

/// The objective the observation is given for `objective` (GanonScout, Dec 8, the MASK arm's `obs.ganon_masked`):
/// while Ganon is hidden, his targets where the watch's memory has him (`zelda::objectives::mask_hidden_ganon`); else
/// `objective` itself. The reward and every other reader keep `objective`, his true position (look-ahead in training
/// only, the same in both arms).
pub fn observed_objective<'a>(objective: &'a Objective, state: &GameView, masked: bool) -> Cow<'a, Objective> {
    if !masked || !matches!(zelda::objectives::ganon(state), Some((_, GanonPhase::Hidden))) {
        return Cow::Borrowed(objective);
    }
    let mut objective = objective.clone();
    zelda::objectives::mask_hidden_ganon(&mut objective, state);
    Cow::Owned(objective)
}

/// [`observed_objective`] of an env's attached objective, its wavefront (if it has one) led to the moved targets: the
/// attached one itself when the targets did not move (the watch has him where RAM does: nearly always).
pub fn observed<'a>(attached: &'a Attached, state: &GameView, masked: bool) -> Cow<'a, Attached> {
    match observed_objective(&attached.objective, state, masked) {
        Cow::Borrowed(_) => Cow::Borrowed(attached),
        Cow::Owned(objective) => {
            let wavefront = attached.wavefront.as_ref().map(|wavefront| {
                if objective.pbrs_targets == attached.objective.pbrs_targets {
                    return wavefront.clone();
                }
                let targets: Vec<Target> = objective.pbrs_targets.iter().copied().collect();
                Arc::new(wavefront_to(state, &objective, &targets))
            });
            Cow::Owned(Attached { objective, wavefront })
        }
    }
}

/// The wavefront [`attach`] gives a specialist with `reward` for `objective` (the route objective without
/// dropped items), for observations built outside its env (chains).  None on game over.
pub fn target_wavefront(
    objective: &Objective,
    state: &GameView,
    reward: &RewardConfig,
) -> Option<Wavefront> {
    if state.game_over() {
        return None;
    }
    Some(wavefront_to(state, objective, &wavefront_targets(objective, state, reward)))
}

/// The targets the wavefront of [`target_wavefront`] leads to (sorted, each once): [`attach_objective`]'s.
fn wavefront_targets(objective: &Objective, state: &GameView, reward: &RewardConfig) -> Vec<Target> {
    let mut targets: Vec<Target> = match drops_first_targets(reward, state, objective) {
        Some(drops) => drops,
        None => {
            let first = drops_first(reward, objective);
            let items = item_targets(reward, first, objective.bag_drops, state, objective.own_bombs);
            let cursed = cursed_monsters(objective, state);
            objective.pbrs_targets.iter().filter(|t| !cursed.contains(t)).copied().chain(items).collect()
        }
    };
    targets.sort_unstable();
    targets.dedup();
    targets
}

/// What a replay's TARGETS record of `objective` holds (round 40): each entity of [`Objective::labels`] once, in
/// the order the objective made them, and whether it is in the target the observation's wavefront leads to (the
/// one [`target_wavefront`] builds for `reward`: true) or only priced by the reward (a dropped item, the
/// critic's targets: false). Nothing here changes what the observation or the reward compute.
pub fn recorded_targets(objective: &Objective, state: &GameView, reward: &RewardConfig) -> Vec<(Role, bool)> {
    let wavefront = wavefront_targets(objective, state, reward);
    let mut out: Vec<(Role, bool)> = Vec::new();
    for (target, role) in &objective.labels {
        let obs = wavefront.binary_search(target).is_ok();
        match out.iter_mut().find(|(r, _)| r == role) {
            Some((_, seen)) => *seen |= obs,
            None => out.push((*role, obs)),
        }
    }
    out
}

/// The objective's target is the bomb wall the route leaves through (round 40; 2.0.2.0: where the wall's bomb is
/// offered on demand, `zelda::cheats::bomb_required`): the objective leaves through an intact bomb wall or a closed rock
/// wall (`zelda::objectives::route_bomb_targets`), and the spot it is bombed from is among the targets the
/// wavefront of [`target_wavefront`] leads to for `reward` (so not while the objective is a fight, a treasure or
/// another exit, nor while a dropped item replaces the exit).
pub fn wall_is_next(objective: &Objective, state: &GameView, reward: &RewardConfig) -> bool {
    if zelda::objectives::route_bomb_targets(state.game_map(), state, objective).is_empty() {
        return false;
    }
    let wavefront = wavefront_targets(objective, state, reward);
    objective.labels.iter().any(|(target, role)| {
        matches!(role, Role::BombWall { .. } | Role::Cave(_)) && wavefront.binary_search(target).is_ok()
    })
}

/// Whether a dropped item pulls Link away from `objective` (the aimless score's `pulled`, `zelda::aimless`): one the
/// shaping of `reward` makes a target, or one he wants ([`wanted_drop`]: a heart or fairy below full health, bombs
/// below his maximum). Dropped items vanish; walking to one is no aimless walk (the owner, round 38: "walking towards
/// a heart that disappears shouldn't count").
pub fn pulled(reward: &RewardConfig, objective: &Objective, state: &GameView) -> bool {
    let first = drops_first(reward, objective);
    state.items.iter().any(|it| {
        wanted_drop(state, objective.own_bombs, it.id)
            || is_item_target(reward, first, objective.bag_drops, state, objective.own_bombs, it.id)
    })
}

/// Direction bits (E 1, W 2, S 4, N 8) of the sides `objective`'s next rooms lie on from `state`'s room (a maze
/// room's next step): the `next_room_*` observation.
pub fn exit_bits(state: &GameView, objective: &Objective) -> u8 {
    let location = state.full_location();
    let maze_step = state.peek(zelda::game_map::MAZE_STEP);
    objective
        .next_rooms
        .iter()
        .fold(0, |bits, next| bits | state.game_map().exit_direction(location, *next, maze_step).value())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use zelda::aimless::AimlessState;
    use zelda::GameMap;
    use zelda::tables::RAM_SIZE;
    use zelda::enums::enemy;

    const LEVEL: usize = 0x10;
    const ROOM_ID: usize = 0xEB;
    const GAME_MODE: usize = 0x12;
    const OBJ_X: usize = 0x70;
    const OBJ_Y: usize = 0x84;
    const OBJ_STATE: usize = 0xAC;
    const OBJ_TYPE: usize = 0x34F;

    /// `item_targets` makes every dropped item a target, a clock too; with a Wallmaster alive the clock is left
    /// out (taken, it freezes the hands in their wall for the rest of the visit) and the rupee stays.
    #[test]
    fn a_clock_is_no_target_while_a_wallmaster_lives() {
        let map = Arc::new(GameMap::builtin());
        let mut ram = [0u8; RAM_SIZE];
        (ram[LEVEL], ram[ROOM_ID], ram[GAME_MODE]) = (7, 0x0d, 5);
        (ram[OBJ_X], ram[OBJ_Y]) = (0x30, 0x9D);
        // Dropped items are object type $60 with the item in ObjState: a clock where a hand died, a rupee.
        for (slot, kind, x, y) in [(3, item::CLOCK, 0x20, 0xA6), (5, item::RUPEE, 0x60, 0x8D)] {
            (ram[OBJ_TYPE + slot], ram[OBJ_STATE + slot], ram[OBJ_X + slot], ram[OBJ_Y + slot]) = (0x60, kind as u8, x, y);
        }
        let targets = |ram: &[u8; RAM_SIZE], reward: &RewardConfig| -> Vec<Target> {
            item_targets(reward, reward.drops_first, false, &GameView::new(ram, 0, false, map.clone()), 0).collect()
        };
        let all = RewardConfig { item_targets: true, ..Default::default() };
        let near = RewardConfig { nearby_items: true, ..Default::default() };
        let (clock_and_rupee, clock) = (targets(&ram, &all), targets(&ram, &near));
        // The tiles Link takes each from (round 40): the clock at ($20, $A6) one (column 3 is beyond the wall X $20,
        // only row 13 lies wholly inside its Y test), the rupee at ($60, $8D) two (columns 11-12, row 10).
        assert_eq!((clock_and_rupee.len(), clock.len()), (3, 1));
        // A Wallmaster waiting in its wall (state 0).
        (ram[OBJ_TYPE + 4], ram[OBJ_STATE + 4]) = (enemy::WALLMASTER, 0);
        let rupee = targets(&ram, &all);
        assert_eq!(rupee.len(), 2);
        assert!(rupee.iter().all(|t| clock_and_rupee.contains(t) && !clock.contains(t)));
        assert!(targets(&ram, &near).is_empty());
    }

    /// Round 38, the aimless score: a dropped heart pulls a hurt Link whatever his family's shaping (it vanishes;
    /// walking to it is no aimless walk), so no decision is calm while it lies there; at full health it pulls nobody
    /// and the empty screen is calm again; a rupee pulls only a family whose shaping makes it a target.
    #[test]
    fn a_heart_that_can_vanish_is_no_calm_goal() {
        const HEARTS: usize = 0x66F;
        const PARTIAL: usize = 0x670;
        let map = Arc::new(GameMap::builtin());
        let mut ram = [0u8; RAM_SIZE];
        (ram[LEVEL], ram[ROOM_ID], ram[GAME_MODE]) = (0, 0x77, 5);
        (ram[OBJ_X], ram[OBJ_Y]) = (0x40, 0x8D);
        (ram[OBJ_TYPE + 3], ram[OBJ_STATE + 3], ram[OBJ_X + 3], ram[OBJ_Y + 3]) = (0x60, item::HEART as u8, 0x60, 0x8D);
        (ram[HEARTS], ram[PARTIAL]) = (0x21, 0x00);
        let objective = Objective {
            kind: ObjectiveKind::Move,
            targets: BTreeSet::new(),
            next_rooms: [zelda::MapLocation::new(0, 0x76, false)].into_iter().collect(),
            pbrs_targets: [Target::Tile((-1, 10))].into_iter().collect(),
            retreats: BTreeSet::new(),
            clips: false,
            treasure_refused: false,
            drops_first: false,
            bag_drops: false,
            own_bombs: 0,
            labels: Vec::new(),
        };
        let plain = RewardConfig::default();
        let view = |ram: &[u8; RAM_SIZE]| GameView::new(ram, 0, false, map.clone());
        let hurt = view(&ram);
        assert!(!hurt.is_health_full());
        assert!(pulled(&plain, &objective, &hurt));
        assert!(!AimlessState::of(&hurt, &objective, true).quiet);

        ram[PARTIAL] = 0xFF;
        ram[HEARTS] = 0x22;
        let full = view(&ram);
        assert!(full.is_health_full());
        assert!(!pulled(&plain, &objective, &full));
        assert!(AimlessState::of(&full, &objective, false).quiet, "an empty screen with an exit to walk to");

        ram[OBJ_STATE + 3] = item::RUPEE as u8;
        let rupee = view(&ram);
        assert!(!pulled(&plain, &objective, &rupee));
        assert!(pulled(&RewardConfig { item_targets: true, ..Default::default() }, &objective, &rupee));
    }

    /// Round 40: a bag that reads 8 with a cheated wall bomb in it (`Objective::own_bombs` 7) is not full: under the
    /// route's floor a dropped pack of bombs is a target and a wanted drop; with 8 of Link's own it is neither.
    #[test]
    fn a_cheated_bomb_never_fills_the_bag() {
        const BOMBS: usize = 0x658;
        const BOMB_MAX: usize = 0x67C;
        let map = Arc::new(GameMap::builtin());
        let mut ram = [0u8; RAM_SIZE];
        (ram[LEVEL], ram[ROOM_ID], ram[GAME_MODE]) = (3, 0x5b, 5);
        (ram[OBJ_X], ram[OBJ_Y]) = (0x40, 0x8D);
        (ram[OBJ_TYPE + 3], ram[OBJ_STATE + 3], ram[OBJ_X + 3], ram[OBJ_Y + 3]) = (0x60, item::BOMBS as u8, 0x60, 0x8D);
        (ram[BOMBS], ram[BOMB_MAX]) = (8, 8);
        let state = GameView::new(&ram, 0, false, map.clone());
        let objective = |own_bombs: i32| Objective {
            kind: ObjectiveKind::Move,
            targets: BTreeSet::new(),
            next_rooms: BTreeSet::new(),
            pbrs_targets: [Target::Tile((-1, 10))].into_iter().collect(),
            retreats: BTreeSet::new(),
            clips: false,
            treasure_refused: false,
            drops_first: false,
            bag_drops: true,
            own_bombs,
            labels: Vec::new(),
        };
        let plain = RewardConfig::default();
        let drop: Vec<Target> =
            state.items.iter().flat_map(|it| it.take_tiles(state.link_bounds())).map(Target::Tile).collect();
        assert!(!drop.is_empty());
        for (own, wanted) in [(7, true), (8, false)] {
            let objective = objective(own);
            assert_eq!(wanted_drop(&state, objective.own_bombs, item::BOMBS), wanted, "own {own}");
            assert_eq!(pulled(&plain, &objective, &state), wanted, "own {own}");
            let attached = attach_objective(objective, &state, &plain, false);
            assert_eq!(drop.iter().all(|t| attached.objective.pbrs_targets.contains(t)), wanted, "own {own}: the drop's tiles");
        }
    }

    /// 2.0.3.0 (the owner's Bubbles ruling, Dec 4): while a Bubble's curse blocks the sword the monsters are no PBRS
    /// target, for the env's attachment and the chains' `target` wavefront alike; the exit stays, and a monster on a
    /// tile that is also the exit's stays with it. Once the curse runs out they are targets again.
    #[test]
    fn no_walking_reward_toward_monsters_while_the_sword_is_cursed() {
        let map = Arc::new(GameMap::builtin());
        let mut ram = [0u8; RAM_SIZE];
        (ram[LEVEL], ram[ROOM_ID], ram[GAME_MODE]) = (7, 0x49, 5);
        (ram[OBJ_X], ram[OBJ_Y]) = (0x40, 0x8D);
        let (monster, shared, exit) = (Target::Tile((10, 8)), Target::Tile((30, 10)), Target::Tile((31, 10)));
        let slot = |slot: u8| Role::Monster { slot, kind: 0x2B };
        let objective = Objective {
            kind: ObjectiveKind::Fight,
            targets: BTreeSet::new(),
            next_rooms: BTreeSet::new(),
            pbrs_targets: [monster, shared, exit].into_iter().collect(),
            retreats: BTreeSet::new(),
            clips: false,
            treasure_refused: false,
            drops_first: false,
            bag_drops: false,
            own_bombs: 0,
            labels: vec![(monster, slot(2)), (shared, slot(3)), (shared, Role::Exit(Direction::E)), (exit, Role::Exit(Direction::E))],
        };
        let plain = RewardConfig::default();
        let targets = |ram: &[u8; RAM_SIZE]| {
            let state = GameView::new(ram, 0, false, map.clone());
            let attached: Vec<Target> = attach_objective(objective.clone(), &state, &plain, false).objective.pbrs_targets.into_iter().collect();
            assert_eq!(attached, wavefront_targets(&objective, &state, &plain));
            attached
        };
        assert_eq!(targets(&ram), vec![monster, shared, exit]);
        for var in [zelda::Var::SwordBlockedLongTimer, zelda::Var::SwordBlocked] {
            let mut cursed = ram;
            cursed[var.addr() as usize] = 0x10;
            assert_eq!(targets(&cursed), vec![shared, exit], "{var:?}");
        }
    }
}
