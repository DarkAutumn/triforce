//! Bomb use per episode, room visit or chain room (the owner, Nov 11): bombs placed and what they did, the 10th
//! damage-free kills (each arms a forced drop: bombs when made with a bomb, else 5 rupees) and the bomb pickups.
//! And where a bomb opens a wall (round 22): [`BombTarget`], [`landing`]. And what a player sees of a live bomb
//! (2.0.6.0, `docs/bomb-proximity.md`): [`live_blasts`], [`blast_proximity`].

use crate::change::Change;
use crate::enums::{ActionKind, Direction, ObjectClass, Position, enemy};
use crate::game::{BombWall, GameView};
use std::ops::AddAssign;

/// Something a bomb opens, with the game's own reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BombTarget {
    /// An intact dungeon bomb wall: the bomb within $18 px of its hotspot on both axes when its blast ends
    /// (asm:Bomb_TryOpenWall; hotspots asm:Bomb_WallHotspotsX / asm:Bomb_WallHotspotsY, [`BombWall::hotspot`]).
    Wall(Direction),
    /// An overworld rock wall's tile object at this position (game.yaml `bomb_secret` tile (c, r): (8c, 8r + $40)):
    /// the blast's middle within $10 px of the object's on both axes (asm:RockWall_Update,
    /// asm:Collision_CheckTileObjWeapon; both middles +8, asm:Obj_GetMiddle), so the positions' difference.
    Rock(Position),
}

impl BombTarget {
    /// The rock wall of a game.yaml `bomb_secret` tile.
    pub fn rock(tile: crate::enums::Tile) -> BombTarget {
        BombTarget::Rock(Position::new(tile.0 * 8, tile.1 * 8 + 0x40))
    }

    /// A bomb lying at `bomb` opens this target.
    pub fn in_reach(&self, bomb: Position) -> bool {
        let near = |a: Position, reach: i32| (a.x - bomb.x).abs() < reach && (a.y - bomb.y).abs() < reach;
        match *self {
            BombTarget::Wall(d) => near(BombWall::hotspot(d), 0x18),
            BombTarget::Rock(at) => near(at, 0x10),
        }
    }

    /// A bomb of Link's already lies in reach of this target ([`live_bombs`]): it opens it when its blast ends (a
    /// wall, asm:Bomb_TryOpenWall) or during it (a rock wall, asm:RockWall_Update), so another bomb adds nothing
    /// until that one is gone (round 23: a second BOMB in the first one's fuse or blast at 4:0x21).
    pub fn awaits_bomb(&self, state: &GameView) -> bool {
        live_bombs(state).any(|b| self.in_reach(b))
    }

    /// The target is open in `state`'s room: its wall's bomb door, or the rock wall's cave found.
    pub fn opened(&self, state: &GameView) -> bool {
        match *self {
            BombTarget::Wall(d) => state.is_bomb_door_open(d),
            BombTarget::Rock(_) => !state.ow_bomb_secret_closed(),
        }
    }
}

/// The shut bomb wall or rock wall of `state`'s room that a bomb lying at `bomb` opens (2.0.3.0: a bomb whose wall
/// then opened is never a spoiled bomb, `crate::ledger::Prediction::wall`).
pub fn wall_in_reach(state: &GameView, bomb: Position) -> Option<BombTarget> {
    let walls = state.bomb_walls().iter().map(|w| BombTarget::Wall(w.wall_direction));
    let rock = state
        .ow_bomb_secret_closed()
        .then(|| state.game_map().get(state.full_location()).and_then(|r| r.bomb_secret))
        .flatten()
        .map(BombTarget::rock);
    walls.chain(rock).find(|t| t.in_reach(bomb))
}

/// Where Link's bombs lie: object slots `$10` and `$11` in a bomb state, `$11` (placed) to `$14` (fading, after the
/// wall test); fires in the same slots (`$21`/`$22`) and empty slots are none (asm:Bomb_UpdateBombOrFire;
/// `ObjState` `$AC`, `ObjX` `$70`, `ObjY` `$84`).
pub fn live_bombs(state: &GameView) -> impl Iterator<Item = Position> + '_ {
    [0x10u16, 0x11].into_iter().filter(move |&slot| (0x11..=0x14).contains(&state.peek(0xAC + slot))).map(
        move |slot| Position::new(i32::from(state.peek(0x70 + slot)), i32::from(state.peek(0x84 + slot))),
    )
}

/// The bombs that went down between `prev` and `state`: live in `state` and not the same bomb in `prev` (its slot was
/// empty, a later stage, or elsewhere). The game takes a second bomb into slot $11 while the first blasts
/// (asm:Bomb_Wield), so a bomb live in both views is never the new one.
pub fn new_bombs<'a>(prev: &'a GameView, state: &'a GameView) -> impl Iterator<Item = Position> + 'a {
    new_bomb_slots(prev, state).map(|(_, at)| at)
}

/// [`new_bombs`] with each bomb's object slot (`$10` or `$11`).
pub fn new_bomb_slots<'a>(prev: &'a GameView, state: &'a GameView) -> impl Iterator<Item = (u8, Position)> + 'a {
    let at = |view: &GameView, slot: u16| (view.peek(0x70 + slot), view.peek(0x84 + slot));
    [0x10u16, 0x11]
        .into_iter()
        .filter(move |&slot| {
            let (now, was) = (state.peek(0xAC + slot), prev.peek(0xAC + slot));
            (0x11..=0x14).contains(&now)
                && (!(0x11..=0x14).contains(&was) || now < was || at(state, slot) != at(prev, slot))
        })
        .map(move |slot| {
            (slot as u8, Position::new(i32::from(state.peek(0x70 + slot)), i32::from(state.peek(0x84 + slot))))
        })
}

/// Object slot `slot` (`$10` or `$11`) holds a bomb that can still hurt: placed (`$11`), its fuse (`$12`) or its blast
/// (`$13`). Its clouds (`$14`), a fire and an empty slot can't (asm:Bomb_CheckBombOrFireVsMonster: the blast only).
pub fn bomb_unspent(state: &GameView, slot: u8) -> bool {
    (0x11..=0x13).contains(&state.peek(0xAC + u16::from(slot)))
}

/// Frames since the bomb lying at `at` went down, from its state and its timer (asm:Bomb_StateTimes: the fuse `$30`
/// frames, the blast `$18`, the clouds `$0C`; `ObjTimer`, `$28` + slot, counts each state down). None: no bomb of
/// Link's lies there past the frame it was placed on.
pub fn bomb_age(state: &GameView, at: Position) -> Option<u32> {
    [0x10u16, 0x11].into_iter().find_map(|slot| {
        let here = Position::new(i32::from(state.peek(0x70 + slot)), i32::from(state.peek(0x84 + slot)));
        let (before, length): (u32, u32) = match state.peek(0xAC + slot) {
            0x12 => (0, 0x30),
            0x13 => (0x30, 0x18),
            0x14 => (0x48, 0x0C),
            _ => return None,
        };
        (here == at).then(|| before + length.saturating_sub(u32::from(state.peek(0x28 + slot))))
    })
}

/// The fuse's frames (state `$12`) and the blast's (state `$13`, the only one that hurts; asm:Bomb_StateTimes).
pub const FUSE_FRAMES: u8 = 0x30;
pub const BLAST_FRAMES: u8 = 0x18;
/// A monster's middle within this of the bomb's on both axes (strictly) is in the blast
/// (asm:Bomb_CheckBombOrFireVsMonster, asm:Collision_TestPointsWithThresholds).
pub const BLAST_REACH: u8 = 0x18;
/// Pixels outside the blast box at which [`blast_proximity`] reaches 0: the fuse's frames, what a monster at a pixel
/// a frame covers in a whole fuse.
pub const PROXIMITY_RANGE: f32 = FUSE_FRAMES as f32;

const OBJ_TYPE: usize = 0x34F;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_STATE: usize = 0xAC;
const OBJ_TIMER: usize = 0x28;
const OBJ_METASTATE: usize = 0x405;
const OBJ_INVINCIBILITY_MASK: usize = 0x4B2;
const OBJ_ATTR: usize = 0x4BF;
/// ObjInvincibilityMask's bomb bit (asm:Bomb_CheckBombOrFireVsMonster's damage type).
const BOMB_DAMAGE_TYPE: u8 = 0x08;
/// ObjAttr: no weapon test at all (the big Digdogger), and the half-width middle (the Gels; asm:Obj_GetMiddle).
const ATTR_UNTOUCHABLE: u8 = 0x20;
const ATTR_HALF_WIDTH: u8 = 0x40;

/// One of Link's bombs that can still hurt, as RAM holds it between frames: its object slot (`$10`/`$11`), its
/// corner, the direction it was laid in (Link's facing then, asm:Link_PlaceWeaponAhead: `ObjDir` `$98` + slot), its
/// state (`$12` fuse, `$13` blast) and that state's timer (`ObjTimer` `$28` + slot, down 1 a frame,
/// asm:Nmi_Isr@DecTimers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveBomb {
    pub slot: u8,
    pub x: u8,
    pub y: u8,
    pub direction: u8,
    pub state: u8,
    pub timer: u8,
}

impl LiveBomb {
    pub fn blasting(&self) -> bool {
        self.state == 0x13
    }

    /// Frames to the blast's first hurting frame: the fuse's timer (weapons update before monsters,
    /// asm:Mode5Play_UpdateWorld, so the blast tests on the frame the timer runs out); 0 in the blast.
    pub fn fuse_left(&self) -> u8 {
        if self.blasting() { 0 } else { self.timer }
    }

    /// The blast's hurting frames left after this one: the timer less 1 (the frame it reaches 0 turns the bomb to its
    /// clouds before the monsters test, asm:Bomb_Update); 0 in the fuse.
    pub fn blast_left(&self) -> u8 {
        if self.blasting() { self.timer.saturating_sub(1) } else { 0 }
    }
}

/// Link's bombs that can still hurt, by state: the one in its fuse (`$12`) and the one blasting (`$13`). The frame of
/// `$11` is never seen between frames; the clouds `$14` and a fire `$2x` hurt nothing. The game lays no bomb while the
/// other slot's is still in its fuse (asm:Bomb_Wield), and a fuse (`$30` frames) outlasts a blast (`$18`), so there is
/// at most one of each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveBombs {
    pub fuse: Option<LiveBomb>,
    pub blast: Option<LiveBomb>,
}

impl LiveBombs {
    pub fn iter(&self) -> impl Iterator<Item = &LiveBomb> {
        self.fuse.iter().chain(self.blast.iter())
    }
}

/// [`LiveBombs`] of CPU RAM (slot `$10` first, were there two alike).
pub fn live_blasts(ram: &[u8]) -> LiveBombs {
    let mut out = LiveBombs::default();
    for slot in [0x10usize, 0x11] {
        let state = ram[OBJ_STATE + slot];
        let bomb = LiveBomb {
            slot: slot as u8,
            x: ram[OBJ_X + slot],
            y: ram[OBJ_Y + slot],
            direction: ram[OBJ_DIR + slot],
            state,
            timer: ram[OBJ_TIMER + slot],
        };
        let at = match state {
            0x12 => &mut out.fuse,
            0x13 => &mut out.blast,
            _ => continue,
        };
        at.get_or_insert(bomb);
    }
    out
}

/// A Darknut parries `bomb` facing exactly against the bomb's direction (`ObjDir[bomb] | ObjDir[darknut]` is `$03` or
/// `$0C`; asm:Damage_HandleWeaponHit@CheckDarknut), whatever its position.
fn parries(ram: &[u8], slot: usize, bomb: &LiveBomb) -> bool {
    matches!(ram[OBJ_TYPE + slot], enemy::RED_DARKNUT | enemy::BLUE_DARKNUT)
        && matches!(bomb.direction | ram[OBJ_DIR + slot], 0x03 | 0x0C)
}

/// The owner's bomb proximity (Dec 12; `docs/bomb-proximity.md` §2) of object slot `slot` (1-11) to `bomb`, from this
/// frame's RAM alone: 0 for an object the blast can't hurt by rule (no monster, dying, a Dodongo, untouchable, the
/// bomb bit in its invincibility mask, a Darknut that parries it now), else `1 − (gx + gy) / 48`, floored at 0, where
/// `gx`, `gy` are the pixels its middle (asm:Obj_GetMiddle) lies outside the blast box on each axis, on the integers
/// (the game's 8-bit wrap reaches the box only beyond 232 px, which no room has): 1 inside, where the blast would
/// test it. Never whether the blast will catch it: it ignores the flash, where the monster goes and the fuse.
pub fn blast_proximity(ram: &[u8], slot: usize, bomb: &LiveBomb) -> f32 {
    let kind = ram[OBJ_TYPE + slot];
    let attr = ram[OBJ_ATTR + slot];
    // A Dodongo eats or is stunned by bombs by its own rules (asm:Dodongo_CheckBombHit), never by this box; its mask
    // `$FF` is written by its own collision code, so read its type.
    if ObjectClass::of(kind) != ObjectClass::Monster
        || matches!(kind, enemy::DODONGO | enemy::DODONGO2)
        || (0x10..=0x13).contains(&ram[OBJ_METASTATE + slot])
        || attr & ATTR_UNTOUCHABLE != 0
        || ram[OBJ_INVINCIBILITY_MASK + slot] & BOMB_DAMAGE_TYPE != 0
        || parries(ram, slot, bomb)
    {
        return 0.0;
    }
    (1.0 - blast_gap(ram, slot, bomb) / PROXIMITY_RANGE).max(0.0)
}

/// The pixels object slot `slot`'s middle (asm:Obj_GetMiddle) lies outside `bomb`'s blast box, X and Y summed, on the
/// integers: 0 inside, where the blast tests it (asm:Bomb_CheckBombOrFireVsMonster: under `$18` on both axes).
pub fn blast_gap(ram: &[u8], slot: usize, bomb: &LiveBomb) -> f32 {
    let half = ram[OBJ_ATTR + slot] & ATTR_HALF_WIDTH != 0;
    let middle_x = i32::from(ram[OBJ_X + slot]) + if half { 4 } else { 8 };
    let middle_y = i32::from(ram[OBJ_Y + slot]) + 8;
    let outside = |a: i32, b: u8| ((a - (i32::from(b) + 8)).abs() - (i32::from(BLAST_REACH) - 1)).max(0) as f32;
    outside(middle_x, bomb.x) + outside(middle_y, bomb.y)
}

/// Link's bomb in object slot `bomb_slot` (`$10`/`$11`) is live: in its fuse or its blast (`$12`/`$13`), able to hurt
/// (its clouds are not). The swing-step charge's gate (`docs/bomb-proximity.md` §8.2), at the swing step's start and
/// end: a swing that made a live bomb miss a target its look-ahead had it catch, wherever that target stood.
pub fn bomb_live(ram: &[u8], bomb_slot: u8) -> bool {
    matches!(ram[OBJ_STATE + usize::from(bomb_slot)], 0x12 | 0x13)
}

/// Where a BOMB in `d` lands from `state`: 16 px ahead of Link, facing `d`, on the frame its press comes after the
/// turn (asm:Link_PlaceWeaponAhead; [`crate::attack::press_link`]).  None where the bomb can't be placed that way.
pub fn landing(state: &GameView, d: Direction) -> Option<Position> {
    let link = crate::attack::press_link(state, ActionKind::Bomb, d)?;
    let (x, y) = (i32::from(link.x), i32::from(link.y));
    Some(match d {
        Direction::N => Position::new(x, y - 0x10),
        Direction::S => Position::new(x, y + 0x10),
        Direction::W => Position::new(x - 0x10, y),
        Direction::E => Position::new(x + 0x10, y),
        _ => return None,
    })
}

/// Counts over the steps of an episode, a visit or a chain room ([`BombStats::update`] per step).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BombStats {
    /// Bombs placed (BOMB actions that started a bomb).
    pub placed: u32,
    /// Enemy hits credited to the placing steps (sessions always look ahead for bombs: `crate::LookAhead`).
    pub hits: u32,
    /// Bombs placed that hit nothing.
    pub misses: u32,
    /// Damage the bombs dealt, in wood-sword hits (an enemy's HP >> 4): each credited hit's HP lost, a kill's
    /// remaining HP (the owner: how hard the bombs hit; a bomb takes 4 off, a Keese or Gel counts 1).
    pub damage: u32,
    /// 10th damage-free kills (`$50` 9 → 10), any weapon: the forced-drop opportunities taken.
    pub tenth_kills: u32,
    /// Bombs placed while the next kill was the 10th: tries for a forced bomb drop.
    pub tenth_tries: u32,
    /// Forced bomb drops armed (the 10th kill made with a bomb).
    pub armed: u32,
    /// Bomb pickups (Link's count went up within a step: a cheated bomb is granted outside the step).
    pub picked_up: u32,
    /// Dropped bombs (item `$00`) that appeared in the room (round 25: a boss's forced drop, the 10th kill's).
    pub dropped: u32,
    /// Dropped bombs taken: gone from the floor while their lifetime was not running out, or with Link's count up
    /// (taken at the bomb maximum counts too: the drop was spent).
    pub drop_taken: u32,
    /// Dropped bombs still on the floor when Link left the room (the exit step, or a maze loop's fresh copy).
    pub drop_left: u32,
    /// Dropped bombs whose lifetime ran out on the floor (asm:Drop_UpdateItem, about 510 frames).
    pub drop_expired: u32,
}

/// (slot, lifetime) of the dropped bombs lying in `state`'s room.
fn bomb_drops(state: &GameView) -> impl Iterator<Item = (i8, u8)> + '_ {
    state.items.iter().filter(|i| i.id == crate::enums::item::BOMBS).map(|i| (i.index, i.timer))
}

impl BombStats {
    /// Counts one step.
    pub fn update(&mut self, change: &Change) {
        if change.placed_bomb() {
            let hits = change.hits() as u32;
            self.placed += 1;
            self.hits += hits;
            self.misses += u32::from(hits == 0);
            self.damage += change.enemies_hit.iter().map(|&(_, damage)| damage.max(0) as u32).sum::<u32>();
            self.tenth_tries += u32::from(change.previous.next_kill_arms_drop());
        }
        self.tenth_kills += u32::from(change.tenth_kill());
        self.armed += u32::from(change.armed_bomb_drop());
        self.picked_up += u32::from(
            change.previous.full_location() == change.state.full_location()
                && change.state.bombs() > change.previous.bombs(),
        );
        self.update_drops(change);
    }

    /// The dropped bombs of one step (the way `crate::hearts::HeartTracker` follows hearts, from the step alone): a
    /// slot that holds a bomb drop it didn't hold (or holds a younger one) is a drop; one that is gone is taken when
    /// its lifetime could not have run out within the step or Link's count rose, else it expired; leaving the room
    /// leaves the ones on its floor.
    fn update_drops(&mut self, change: &Change) {
        let (prev, curr) = (&change.previous, &change.state);
        if change.entered_room() {
            self.drop_left += bomb_drops(prev).count() as u32;
            return;
        }
        let now = |slot: i8| bomb_drops(curr).find(|&(s, _)| s == slot).map(|(_, t)| t);
        let was = |slot: i8| bomb_drops(prev).find(|&(s, _)| s == slot).map(|(_, t)| t);
        let reach = change.frames / 2 + crate::hearts::TIMER_MARGIN;
        let gained = curr.bombs() > prev.bombs();
        for (slot, timer) in bomb_drops(prev) {
            if now(slot).is_none_or(|t| t > timer) {
                if u32::from(timer) > reach || gained {
                    self.drop_taken += 1;
                } else {
                    self.drop_expired += 1;
                }
            }
        }
        self.dropped += bomb_drops(curr).filter(|&(s, t)| was(s).is_none_or(|old| t > old)).count() as u32;
    }

    /// `{placed, hits, misses, damage, tenth_kills, tenth_tries, armed, picked_up, dropped, drop_taken, drop_left,
    /// drop_expired}`.
    pub fn fields(&self) -> [(&'static str, u32); 12] {
        [
            ("placed", self.placed),
            ("hits", self.hits),
            ("misses", self.misses),
            ("damage", self.damage),
            ("tenth_kills", self.tenth_kills),
            ("tenth_tries", self.tenth_tries),
            ("armed", self.armed),
            ("picked_up", self.picked_up),
            ("dropped", self.dropped),
            ("drop_taken", self.drop_taken),
            ("drop_left", self.drop_left),
            ("drop_expired", self.drop_expired),
        ]
    }
}

impl AddAssign for BombStats {
    fn add_assign(&mut self, o: BombStats) {
        self.placed += o.placed;
        self.hits += o.hits;
        self.misses += o.misses;
        self.damage += o.damage;
        self.tenth_kills += o.tenth_kills;
        self.tenth_tries += o.tenth_tries;
        self.armed += o.armed;
        self.picked_up += o.picked_up;
        self.dropped += o.dropped;
        self.drop_taken += o.drop_taken;
        self.drop_left += o.drop_left;
        self.drop_expired += o.drop_expired;
    }
}
