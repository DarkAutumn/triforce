//! Cheated items: the bombs, keys and rupees a room needs that Link may lack (the owner, Nov 8-9), and the blue
//! candle's flame (the owner, Dec 11), shared by the specialist env and the chain runner (`env::specialist_env`,
//! `env::chain`). Memory is edited only when it matters (2.0.2.0; the owner, Nov 28: "I want to stop editing memory
//! to 'prime' bombs"; decisions 2026-11-28 "What goes into 2.0.2.0").
//!
//! **On demand: bombs, the arrows' rupees, the blue candle's flame** ([`CheatLedger::on_demand`]). Where Link must
//! use the item to progress and holds none, its action is offered all the same (`Session::set_on_demand` lifts the
//! game's own refusal from the mask) and choosing it writes the one unit in just before the action plays
//! (`Session::act`, `Change::on_demand`; a bomb comes selected on B too, so it needs no trip to the item screen: the
//! owner, Dec 8): a room's grant used by the action itself, so one cheated use. Nothing is written up front,
//! so nothing is ever taken back unused (2.0.1.x primed a wall's bomb on entering, and seed 817's 9x17 and 9x20 held
//! one for about a second, never used). One unit at a time: none while a room's grant of the item is outstanding.
//! - BOMB with an empty bag ([`bomb_required`]): in a room whose bomb opens something ([`bomb_opens`]: an overworld
//!   rock wall, a dungeon bomb wall) while that is shut and the objective's target is the wall the route leaves
//!   through (`env::objective::wall_is_next`), BOMB kept to the wall (`env::config::ItemsConfig::bomb_targets`); in
//!   a `bomb_weapon` room (Dodongo's 2:0x0e, Manhandla's 3:0x4d: the owner, Nov 23, "we always kill Manhandla with
//!   bombs [...] I'm fine with cheating bombs when needed here") while its boss lives, anywhere in the room. Nowhere
//!   else: no 10th-kill bomb and no weapon bomb is ever offered on demand.
//! - ARROW with no rupee ([`arrow_required`]): in an `arrow_weapon` room (Gohma's 6:0x1c, Ganon's 9:0x42; the owner,
//!   Nov 28: "At 0 rupees in the ghoma fight, unmask arrow firing, at 0 rupees and an arrow action, add the cheated
//!   rupee at that point") while its boss lives (Ganon until he begins to die), with the bow and an arrow, at 0
//!   rupees (asm:Arrow_Wield refuses at an `InvRupees` of 0). Both rooms' `rupee_reserve` is 0 (2.0.2.0: no rupee
//!   kept back for Ganon; his arrow comes on demand too). The granted rupee pays the shot and the purse is left at 0.
//! - CANDLE with the blue candle's flame of this room used (the cheated blue candle, a route's `cheats:
//!   {blue_candle: true}`, off on every route today; the owner, Dec 11: "If we only have the blue candle and
//!   accidently waste its flame [...] let the blue candle go again, but it's now a cheated +1 of blue candles"): the
//!   blue candle makes one fire a room visit (`HasUsedCandle` $513, set by every fire, zeroed on every room entry;
//!   asm:Candle_Wield, asm:Room_EnterCommon), so a fire that missed the route's tree left it standing until Link went
//!   out and back. While Link holds the blue candle and not the red, the flame is used, and the route still wants
//!   the burn (`crate::objectives::GameCompletion::candle_cheat`: a tree secret the objective heads for, not yet
//!   burned, no fire of Link's burning), CANDLE is offered again where its fire burns that tree (the route's CANDLE
//!   facings, `GameCompletion::candle_facings`, the aim test of the CANDLE mask); the "unit" written in is the
//!   flame: `HasUsedCandle` cleared ([`CheatItem::Candles`], [`CheatItem::count`]). Never as a weapon, never in a
//!   dungeon. A flame given back whose fire the game never made (the press dropped) is taken back at once
//!   ([`CheatLedger::after_action`]): the flag is the room's, so it could not outlive the room anyway.
//!
//! **On need: keys and the shops' rupees** ([`needs`]). Where a room needs an item Link lacks, whenever he holds
//! fewer than the need (at the start in the room, on entering it and after every action) the count is topped up to
//! it, and the top-up is *granted* (outstanding):
//! - keys: 1 in a dungeon room whose route step leaves through a door that is still locked (the game's door tiles,
//!   not being opened), unless Link has the magic key (every locked door opens with it and none spends a key,
//!   asm:Door_TouchKey, `crate::locks`: no key is granted while it is held, not by a room and not by a route step) or
//!   a key of the room's own can still come ([`room_key_pending`]). No action spends a key (Link walks into the
//!   door), so the grant stays a grant on need, but it waits (the owner, Nov 28: "If a key is dropped in the room
//!   from an enemy or a treasure, wait. If no key drops in this room and the door is locked and we are at 0 keys, we
//!   should grant the key");
//! - rupees: a shop cave's game.yaml `requires_rupees` (round 26: 0x44's arrows 80, 0x34's food 60) until a ware is
//!   bought there, not while a rupee change is pending ($67D/$67E: the game adds and takes rupees one per frame;
//!   [`shop_need`]): a purchase, no arrow.
//!
//! A route step may grant too (routes.yaml `grant:`, round 32; no route has one since 2.0.0.3: d3first's bag of 8
//! bombs at Dungeon 5's entrance was removed on the owner's word, Nov 21): on entering the step the count is topped
//! up to the grant ([`CheatLedger::route_grant`]) and the units added are *route-granted*.  The two kinds are two
//! tallies of the ledger, never mixed: a room's grant (`granted`, [`CheatLedger::granted`]) and the route's
//! (`route`, [`CheatLedger::route_granted`]).  A route grant outlives the room: leaving takes back only a room's.
//! While a route grant of an item is outstanding, Link's count of it (his own and the route's) is the bag the route
//! set aside, and a room's need is met by the room's own grant alone.
//!
//! One rule for every item, in [`CheatLedger::settle`] order:
//! - every fall of the count is a use (`used`); a fall uses a room's grant first, then a route's, then Link's own:
//!   granted units used are *cheated* uses (`cheated`), counted in the room where they are used (a grant merely
//!   given never counts; a route grant still outstanding when the run ends is not counted);
//! - a natural rise (a pickup) leaves both grants alone (F173): the grants are still used first;
//! - leaving the room takes back what is still granted by the room (never a route's units, never natural units),
//!   counted as `returned` (a grant given and never used: what the on-demand rule exists to avoid);
//! - in the room Link is in now, a count below the need (while a route grant is outstanding: the room's grant below
//!   it) is topped up to it (the new top-up is granted by the room).
//!
//! The env writes the new counts with `Session::apply_ram` and carries the rebuilt state on (mask, observation);
//! the action's `Change` keeps what the action itself did, so a grant is never a pickup to the critic.

use std::ops::{AddAssign, Index, IndexMut};
use std::sync::Arc;

use crate::enums::{ActionKind, ArrowKind, Direction, MapLocation};
use crate::game::GameView;
use crate::game_map::GameMap;
use crate::objectives::{FLAG_ITEM_TAKEN, GameCompletion};
use crate::room_state::room_flags;
use crate::{Change, Nes, Session, Var};

/// The items a room can need (the closed set the ledger cheats).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheatItem {
    Bombs,
    Keys,
    Rupees,
    /// The blue candle's flame of a room visit (the owner, Dec 11; module doc): never needed, only on demand.
    Candles,
}

impl CheatItem {
    pub const ALL: [CheatItem; 4] = [CheatItem::Bombs, CheatItem::Keys, CheatItem::Rupees, CheatItem::Candles];
    /// The items every route cheats and counts ([`Counted`]).
    pub const EVERY_ROUTE: [CheatItem; 3] = [CheatItem::Bombs, CheatItem::Keys, CheatItem::Rupees];

    /// The RAM byte: the count; the candle's `HasUsedCandle` ($513), which [`CheatItem::count`] turns into a count.
    pub const fn var(self) -> Var {
        match self {
            CheatItem::Bombs => Var::Bombs,
            CheatItem::Keys => Var::Keys,
            CheatItem::Rupees => Var::Rupees,
            CheatItem::Candles => Var::CandleUsed,
        }
    }

    /// Link's count of the item in `state`. The candle's is the fire still to make in this room visit: 1 with a
    /// candle held and `HasUsedCandle` clear, else 0; a fire is its fall, a room entry its natural rise (the red
    /// candle's first fire of a visit counts as a use too, which nothing reports).
    pub fn count(self, state: &GameView) -> i32 {
        match self {
            CheatItem::Candles => i32::from(state.var(Var::Candle) != 0 && state.var(Var::CandleUsed) == 0),
            _ => state.var(self.var()),
        }
    }

    /// The byte [`CheatItem::var`] holds for a count of `n` ([`CheatItem::count`]'s inverse): the candle's flag is
    /// clear for a flame to make (`n` 1) and set for none.
    pub const fn byte(self, n: i32) -> u8 {
        match self {
            CheatItem::Candles => (n <= 0) as u8,
            _ => {
                if n < 0 {
                    0
                } else if n > 255 {
                    255
                } else {
                    n as u8
                }
            }
        }
    }

    /// The game itself gives the item back on every room entry: the candle's flame (asm:Room_EnterCommon zeroes
    /// `HasUsedCandle`), so a room's grant of it is never written back out when Link leaves.
    pub const fn room_bound(self) -> bool {
        matches!(self, CheatItem::Candles)
    }

    /// `bombs`, `keys`, `rupees`, `candles` (metric and JSON names: `cheated/<name>`, `cheated_<name>`).
    pub const fn name(self) -> &'static str {
        match self {
            CheatItem::Bombs => "bombs",
            CheatItem::Keys => "keys",
            CheatItem::Rupees => "rupees",
            CheatItem::Candles => "candles",
        }
    }

    /// The item an action offered on demand spends ([`OnDemand`]): BOMB a bomb, ARROW a rupee, CANDLE a blue
    /// candle's flame.
    pub const fn of_kind(kind: ActionKind) -> Option<CheatItem> {
        match kind {
            ActionKind::Bomb => Some(CheatItem::Bombs),
            ActionKind::Arrow => Some(CheatItem::Rupees),
            ActionKind::Candle => Some(CheatItem::Candles),
            _ => None,
        }
    }
}

/// Which cheated items a route's records name (`cheated_<item>` of a room record and a visit, the env's `cheated`
/// and `returned`, a replay's META `cheat_items`, the metrics): the three every route cheats, and beside them the
/// item a route's own routes.yaml `cheats:` turns on. Route data ([`Counted::of`]), carried with the counts from
/// the ledger that made them ([`ItemCounts::counted`]), so a record of a route without the candle cheat (every
/// route today, `d3first` for good: the owner, Dec 22, any% never carries 100%'s items) names bombs, keys and
/// rupees and nothing else, as it did before the cheat existed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Counted {
    /// Bombs, keys, rupees.
    #[default]
    EveryRoute,
    /// And the blue candle's flames (`cheats: {blue_candle: true}`).
    Candles,
}

impl Counted {
    /// What a route with `cheats` counts.
    pub const fn of(cheats: crate::game_map::Cheats) -> Counted {
        if cheats.blue_candle { Counted::Candles } else { Counted::EveryRoute }
    }

    /// The items, in [`CheatItem::ALL`]'s order (a replay's CHEATS `item` byte indexes them).
    pub const fn items(self) -> &'static [CheatItem] {
        match self {
            Counted::EveryRoute => &CheatItem::EVERY_ROUTE,
            Counted::Candles => &CheatItem::ALL,
        }
    }
}

/// One value per [`CheatItem`], and which of them the route that made the counts names in its records
/// ([`Counted`]; the default, every route's three, wherever no ledger set it: needs, grants, a state's counts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ItemCounts<T = u32> {
    pub bombs: T,
    pub keys: T,
    pub rupees: T,
    pub candles: T,
    pub counted: Counted,
}

impl<T> ItemCounts<T> {
    pub fn from_fn(mut f: impl FnMut(CheatItem) -> T) -> Self {
        ItemCounts {
            bombs: f(CheatItem::Bombs),
            keys: f(CheatItem::Keys),
            rupees: f(CheatItem::Rupees),
            candles: f(CheatItem::Candles),
            counted: Counted::EveryRoute,
        }
    }

    /// The items a record of these counts names ([`Counted::items`]).
    pub const fn items(&self) -> &'static [CheatItem] {
        self.counted.items()
    }
}

impl ItemCounts {
    /// Any item counts.
    pub fn any(&self) -> bool {
        CheatItem::ALL.iter().any(|&item| self[item] > 0)
    }
}

impl<T> Index<CheatItem> for ItemCounts<T> {
    type Output = T;
    fn index(&self, item: CheatItem) -> &T {
        match item {
            CheatItem::Bombs => &self.bombs,
            CheatItem::Keys => &self.keys,
            CheatItem::Rupees => &self.rupees,
            CheatItem::Candles => &self.candles,
        }
    }
}

impl<T> IndexMut<CheatItem> for ItemCounts<T> {
    fn index_mut(&mut self, item: CheatItem) -> &mut T {
        match item {
            CheatItem::Bombs => &mut self.bombs,
            CheatItem::Keys => &mut self.keys,
            CheatItem::Rupees => &mut self.rupees,
            CheatItem::Candles => &mut self.candles,
        }
    }
}

impl<T: AddAssign + Copy> AddAssign for ItemCounts<T> {
    fn add_assign(&mut self, other: Self) {
        for item in CheatItem::ALL {
            self[item] += other[item];
        }
        self.counted = self.counted.max(other.counted);
    }
}

/// The actions offered on demand now (module doc, [`CheatLedger::on_demand`]): the game's own refusal (BOMB with no
/// bomb, ARROW with no rupee: `GameView::available_actions`; CANDLE with the blue candle's flame used:
/// `GameView::weapon_ready`) lifted from the mask, the unit written in when the action is chosen (`Session::act`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OnDemand {
    pub bomb: bool,
    pub arrow: bool,
    /// The cheated blue candle (module doc).
    pub candle: bool,
}

impl OnDemand {
    pub const NONE: OnDemand = OnDemand { bomb: false, arrow: false, candle: false };

    /// `kind` is offered on demand.
    pub const fn offers(self, kind: ActionKind) -> bool {
        match kind {
            ActionKind::Bomb => self.bomb,
            ActionKind::Arrow => self.arrow,
            ActionKind::Candle => self.candle,
            _ => false,
        }
    }
}

/// What the room Link is in needs of each item now (module doc): a key at a locked route door, a shop's price; never
/// a bomb or a candle's flame (they come on demand). `prev` is the room the action came from (None at an episode or
/// run start); `completion` is the episode's route state before it follows this step (the key need asks it which
/// edge the route step leaves through: [`GameCompletion::route_edge_exit`]).
pub fn needs(
    map: &GameMap,
    completion: &GameCompletion,
    prev: Option<MapLocation>,
    state: &GameView,
) -> ItemCounts<i32> {
    ItemCounts {
        bombs: 0,
        keys: key_need(map, completion, prev, state),
        rupees: shop_need(map, state),
        candles: 0,
        counted: Counted::EveryRoute,
    }
}

/// The game.yaml `requires_rupees` of Link's room (a shop's cave the route buys in, round 26: 0x44's arrows 80,
/// 0x34's food 60) until a ware is bought there (the overworld room's item flag `$10`, set by any purchase,
/// asm:Cave_State2TalkOrShopOrDoorCharge), and not while a rupee change is pending ($67D/$67E: the game adds and
/// takes rupees one per frame, so the price is still being taken). Only on the overworld: a dungeon's arrows come on
/// demand ([`arrow_required`]).
fn shop_need(map: &GameMap, state: &GameView) -> i32 {
    let room = state.full_location();
    let pending = state.var(Var::RupeesToAdd) != 0 || state.var(Var::RupeesToSubtract) != 0;
    let flags = crate::room_entry::ROOM_FLAGS_OW as usize + usize::from(room.value & 0x7F);
    if room.level != 0 || pending || state.ram()[flags] & FLAG_ITEM_TAKEN != 0 {
        0
    } else {
        i32::from(map.requires_rupees(room))
    }
}

/// Whether `room` is `requires_bombs` for something a bomb opens, whatever its state now: an overworld room with a
/// `bomb_secret` rock wall, a dungeon room with a bomb wall.  Not a room that needs its bomb as the weapon
/// (game.yaml `bomb_weapon`: Dodongo's 2:0x0e, Manhandla's 3:0x4d, which has a bomb wall all the same).
pub fn bomb_opens(map: &GameMap, room: MapLocation) -> bool {
    map.requires_bombs(room)
        && !map.bomb_weapon(room)
        && map.get(room).is_some_and(|info| {
            if room.level == 0 { info.bomb_secret.is_some() } else { info.exits.values().any(|e| e.bomb_wall) }
        })
}

/// A bomb is required to progress in `state` (module doc): in a `bomb_weapon` room while its boss lives (Dodongo,
/// Manhandla: what the bomb is the weapon for) and his death is not yet certain (dying, or a Dodongo that has
/// swallowed his second bomb: he stands bloated for 160 frames before the death sparkle starts,
/// asm:Dodongo_State1Bloated_Wait, asm:Dodongo_State1Bloated_Die, `Dodongo_ObjBombHits` $437); in a room whose bomb
/// opens something ([`bomb_opens`]) while that is still shut (an overworld rock wall closed, a dungeon room's bomb
/// walls not all open) and `wall_next`, the objective's target is the wall the route leaves through
/// (`env::objective::wall_is_next`). Never elsewhere.
pub fn bomb_required(map: &GameMap, state: &GameView, wall_next: bool) -> bool {
    use crate::enums::enemy::{DODONGO, DODONGO2, MANHANDLA};
    let room = state.full_location();
    if !map.requires_bombs(room) {
        return false;
    }
    if map.bomb_weapon(room) {
        let hits = |e: &crate::game::Enemy| state.ram()[crate::tables::DODONGO_BOMB_HITS.0 + usize::from(e.index)];
        let doomed = |e: &crate::game::Enemy| e.is_dying() || (matches!(e.id, DODONGO | DODONGO2) && hits(e) >= 2);
        return state.enemies.iter().any(|e| matches!(e.id, DODONGO | DODONGO2 | MANHANDLA) && !doomed(e));
    }
    let Some(info) = map.get(room) else { return false };
    let shut = if room.level == 0 {
        info.bomb_secret.is_some() && state.ow_bomb_secret_closed()
    } else {
        !state.bomb_walls().is_empty()
    };
    wall_next && shut
}

/// An arrow is required to progress in `state` (module doc): an `arrow_weapon` room (Gohma's 6:0x1c, Ganon's 9:0x42)
/// while its boss lives (Ganon until he begins to die: the silver arrow's hit, asm:Ganon_UpdateDying).
pub fn arrow_required(map: &GameMap, state: &GameView) -> bool {
    use crate::objectives::{GanonPhase, ganon, gohma};
    map.arrow_weapon(state.full_location())
        && (gohma(state).is_some() || ganon(state).is_some_and(|(_, phase)| phase != GanonPhase::Dying))
}

/// A key of the room's own can still come in `state`'s room: its room item is a key not yet taken, whether it lies
/// there, appears on the clear (asm:Room_SetUpItemAndPushBlock) or rides a monster (object slot 1's Stalfos or
/// Gibdo, asm:Item_MoveAndDrawRoomItem). The room item is the only key a room makes: no monster drops one
/// (asm:Drop_ItemTable holds hearts, rupees, fairies, clocks and bombs).
pub fn room_key_pending(map: &GameMap, state: &GameView) -> bool {
    let room = state.full_location();
    map.get(room).is_some_and(|r| r.treasure.as_deref() == Some("key"))
        && room_flags(state.ram(), room.value) & FLAG_ITEM_TAKEN == 0
}

/// 1 when the route step leaves Link's dungeon room through a door that is still locked and no key of the room's
/// own is still to come; else 0, and always 0 while Link holds the magic key (the door opens on touch and the game
/// never reads or lowers `InvKeys` for it, asm:Door_TouchKey). A key of the room's own is waited for
/// ([`room_key_pending`]) only where the step takes the room's treasure: one the step leaves (`treasure: skip` or
/// `refuse`; 3:0x4b on the 100% route, whose W key door an earlier room's key pays) never comes, so a Link who
/// reaches that door with no key is short one now.
fn key_need(map: &GameMap, completion: &GameCompletion, prev: Option<MapLocation>, state: &GameView) -> i32 {
    if state.level() == 0 || state.magic_key() {
        return 0;
    }
    let Some(step) = completion.route_edge_step(prev, state) else {
        return 0;
    };
    let Some(direction) = Direction::from_exit(&step.exit) else {
        return 0;
    };
    let left = matches!(step.treasure, crate::game_map::TreasureRule::Skip | crate::game_map::TreasureRule::Refuse);
    i32::from(door_still_locked(state, direction) && (left || !room_key_pending(map, state)))
}

/// `$54` TriggeredDoorCmd (6-8: a door is opening) and `$55` TriggeredDoorDir (its direction bit).
const TRIGGERED_DOOR_CMD: usize = 0x54;
const TRIGGERED_DOOR_DIR: usize = 0x55;

/// The door in `direction` is locked and not being opened: the game spends the key when the opening animation
/// starts, a few frames before the door tiles change (a key granted then would be a second one). A step from a state
/// where it holds to one where it doesn't, with a key fewer, spent that key on this door (the env critic's
/// `penalty-key-wasted`).
pub fn door_still_locked(state: &GameView, direction: Direction) -> bool {
    let ram = state.ram();
    let opening =
        (6..=8).contains(&ram[TRIGGERED_DOOR_CMD]) && ram[TRIGGERED_DOOR_DIR] & direction.value() != 0;
    state.is_door_locked(direction) && !opening
}

/// What one action (or the start) did to the items.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheatStep {
    /// Units used (every fall of the count: bombs placed, keys spent, rupees paid).
    pub used: ItemCounts,
    /// Granted units used.
    pub cheated: ItemCounts,
    /// The count to write, when the rule changed it.
    pub set: ItemCounts<Option<u8>>,
    /// On leaving a room with granted units outstanding: the count the room was left with, without them. The
    /// pre-entry snapshot of the next room was taken during the action, before this take-back, so a state saved
    /// from it gets these counts written in (F148).
    pub left_with: ItemCounts<Option<u8>>,
}

/// One item's count after the last settle (the ledger's own write included) and how much of it is granted, by a
/// room (`granted`) and by the route (`route`; module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Held {
    count: i32,
    granted: i32,
    route: i32,
}

/// A ledger's outstanding grants, by kind: what a run continued from its state must know is not Link's own (a
/// replay state's context, a chain checkpoint).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grants {
    /// Granted by the room Link is in (taken back on leaving it).
    pub room: ItemCounts<u8>,
    /// Granted by a route step (`grant:`), outstanding until used.
    pub route: ItemCounts<u8>,
}

/// What a run's [`CheatLedger`] holds ([`CheatLedger::memory`]), a value an item in [`CheatItem::ALL`]'s order;
/// `held`: (count, granted by the room, granted by the route).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LedgerMemory {
    pub used: [u32; 4],
    pub cheated: [u32; 4],
    pub returned: [u32; 4],
    pub held: [(i32, i32, i32); 4],
    pub room: Option<MapLocation>,
    pub route_step: Option<usize>,
}

/// An episode's or run's cheated-items bookkeeping (module doc).
#[derive(Clone, Debug, Default)]
pub struct CheatLedger {
    /// Units used so far (only `bombs` is reported: bombs placed).
    pub used: ItemCounts,
    /// Cheated units used so far. Its [`ItemCounts::counted`] (and `returned`'s) is the route's, set when the ledger
    /// starts on a route ([`CheatLedger::begin`], [`CheatLedger::resume`]) and kept across [`CheatLedger::reset`]:
    /// every record made from these counts names the route's items.
    pub cheated: ItemCounts,
    /// Units a room granted and took back on leaving, never used (module doc): a key granted on need, or an on-demand
    /// unit whose action the game dropped (Link hit before the press). Reported with the cheats (the env's terminal
    /// info `returned`, `scripts/on_demand_backtest.py`).
    pub returned: ItemCounts,
    held: ItemCounts<Held>,
    room: Option<MapLocation>,
    /// The furthest route step the run has reached ([`CheatLedger::follow_route`]: a step's grant is given the first
    /// time the run reaches it, never again on coming back).
    route_step: Option<usize>,
    /// Natural items (reward play, `docs/reward-play.md` §2): nothing is granted or written, on need, on demand or by
    /// the route; uses are counted as ever (none cheated). Kept across [`CheatLedger::reset`].
    natural: bool,
    /// In natural mode, what the rule would have granted at the last settle (the need Link's count fell short of),
    /// so a person playing can be told where training grants.
    pub would_grant: ItemCounts<i32>,
}

impl CheatLedger {
    /// Starts counting in `room` with `count` of each item (nothing used or granted yet).
    pub fn reset(&mut self, room: MapLocation, need: ItemCounts<i32>, count: ItemCounts<i32>) -> CheatStep {
        let counted = self.cheated.counted;
        *self = CheatLedger {
            held: ItemCounts::from_fn(|item| Held {
                count: count[item],
                ..Held::default()
            }),
            room: Some(room),
            natural: self.natural,
            cheated: ItemCounts { counted, ..ItemCounts::default() },
            returned: ItemCounts { counted, ..ItemCounts::default() },
            ..CheatLedger::default()
        };
        self.settle(room, need, count)
    }

    /// Natural items on or off ([`CheatLedger::natural`]'s field doc): off by default, as training has it.
    pub fn set_natural(&mut self, natural: bool) {
        self.natural = natural;
    }

    pub fn natural_items(&self) -> bool {
        self.natural
    }

    /// Follows one action to `count` of each item in `room`, which needs `need`.
    pub fn settle(&mut self, room: MapLocation, need: ItemCounts<i32>, count: ItemCounts<i32>) -> CheatStep {
        let need = if self.natural {
            self.would_grant = ItemCounts::from_fn(|item| (need[item] - count[item]).max(0));
            ItemCounts::default()
        } else {
            need
        };
        let left = self.room != Some(room);
        let mut step = CheatStep::default();
        step.cheated.counted = self.cheated.counted;
        for item in CheatItem::ALL {
            let held = &mut self.held[item];
            let now = count[item];
            if now < held.count {
                let fall = held.count - now;
                let room_part = fall.min(held.granted);
                let route_part = (fall - room_part).min(held.route);
                held.granted -= room_part;
                held.route -= route_part;
                step.used[item] = fall as u32;
                step.cheated[item] = (room_part + route_part) as u32;
            }
            // A natural pickup leaves the grants alone (the owner, F173): they are used first, and leaving takes the room's
            // back.
            let mut target = now;
            if left {
                if held.granted > 0 {
                    self.returned[item] += held.granted as u32;
                    // The candle's flame is the room's: the room entry cleared the flag, so what Link holds now is
                    // the new room's own flame and nothing is written (a demanded flame whose action ended in
                    // another room: its fire, if made, went with the room).
                    if !item.room_bound() {
                        step.left_with[item] = Some((now - held.granted).max(0) as u8);
                        target -= held.granted;
                    }
                }
                held.granted = 0;
            }
            // A route grant outstanding sets the bag aside: the room's need is met by the room's own grant alone.
            let have = if held.route > 0 { held.granted } else { target };
            if have < need[item] {
                held.granted += need[item] - have;
                target += need[item] - have;
            }
            held.count = target;
            step.set[item] = (target != now).then_some(target as u8);
        }
        self.used += step.used;
        self.cheated += step.cheated;
        self.room = Some(room);
        step
    }

    /// A route step's grant (`grant:`, [`crate::game_map::RouteStep::grant`]): each item's bag (its count without a
    /// room's grant) topped up to `grant`; the units added are route-granted (module doc).
    pub fn route_grant(&mut self, grant: ItemCounts<u8>) -> CheatStep {
        let mut step = CheatStep::default();
        for item in CheatItem::ALL {
            let held = &mut self.held[item];
            let add = i32::from(grant[item]) - (held.count - held.granted);
            if add > 0 {
                held.route += add;
                held.count += add;
                step.set[item] = Some(held.count.clamp(0, 255) as u8);
            }
        }
        step
    }

    /// The part of `item`'s count a room granted (outstanding, unused).
    pub fn granted(&self, item: CheatItem) -> i32 {
        self.held[item].granted
    }

    /// The part of `item`'s count a route step granted (outstanding, unused).
    pub fn route_granted(&self, item: CheatItem) -> i32 {
        self.held[item].route
    }

    /// Every outstanding grant of `item`, the room's and the route's: the part of the count that is not Link's own
    /// ([`CheatLedger::natural`]); what the route's bag tests leave out (`GameCompletion::set_cheated_bombs`).
    pub fn outstanding(&self, item: CheatItem) -> i32 {
        self.granted(item) + self.route_granted(item)
    }

    /// Both kinds of outstanding grant of every item.
    pub fn grants(&self) -> Grants {
        let of = |part: fn(&Held) -> i32| ItemCounts::from_fn(|item| part(&self.held[item]).clamp(0, 255) as u8);
        Grants { room: of(|h| h.granted), route: of(|h| h.route) }
    }

    /// `state`'s count of `item` without the granted parts (Link's own).
    pub fn natural(&self, item: CheatItem, state: &GameView) -> i32 {
        item.count(state) - self.granted(item) - self.route_granted(item)
    }

    /// [`CheatLedger::reset`] on the session's state, writing the room's grants, then the start step's route grant
    /// ([`CheatLedger::follow_route`]); returns the state to carry on.  `completion` is the episode's route state
    /// (its start step).
    pub fn begin<N: Nes>(&mut self, session: &mut Session<N>, completion: &GameCompletion) -> Arc<GameView> {
        let state = self.start(session, completion);
        self.follow_route(session, completion).unwrap_or(state)
    }

    /// [`CheatLedger::reset`] on a state a run is continued from, where `grants` of each item's count were granted
    /// (and not used) when the state was taken: those units stay granted, each by its kind (using them counts as
    /// cheated; leaving the room takes back the room's).  No route grant is given again: the run has reached its
    /// step already.
    pub fn resume<N: Nes>(&mut self, session: &mut Session<N>, completion: &GameCompletion, grants: Grants) -> Arc<GameView> {
        let state = self.start(session, completion);
        self.route_step = completion.step();
        for item in CheatItem::ALL {
            let held = &mut self.held[item];
            held.granted = (held.granted + i32::from(grants.room[item])).min(held.count);
            held.route = i32::from(grants.route[item]).min(held.count - held.granted);
        }
        state
    }

    fn start<N: Nes>(&mut self, session: &mut Session<N>, completion: &GameCompletion) -> Arc<GameView> {
        let state = session.state().clone();
        let need = needs(session.game_map(), completion, None, &state);
        self.cheated.counted = Counted::of(completion.cheats());
        let step = self.reset(state.full_location(), need, Self::counts(&state));
        Self::write(session, step)
    }

    /// What this run's ledger holds, for a run that goes on in another process (`env::kept`).
    pub fn memory(&self) -> LedgerMemory {
        // Every field by name: a new one is a decision to make here.
        let CheatLedger { used, cheated, returned, held, room, route_step, natural: _, would_grant: _ } = self;
        LedgerMemory {
            used: CheatItem::ALL.map(|item| used[item]),
            cheated: CheatItem::ALL.map(|item| cheated[item]),
            returned: CheatItem::ALL.map(|item| returned[item]),
            held: CheatItem::ALL.map(|item| (held[item].count, held[item].granted, held[item].route)),
            room: *room,
            route_step: *route_step,
        }
    }

    /// Takes up `memory` where the run that left it stood, on `completion`'s route: nothing is granted or written.
    pub fn remember(&mut self, memory: &LedgerMemory, completion: &GameCompletion) {
        let counted = Counted::of(completion.cheats());
        let of = |values: &[u32; 4]| ItemCounts { counted, ..ItemCounts::from_fn(|item| values[item as usize]) };
        *self = CheatLedger {
            used: ItemCounts::from_fn(|item| memory.used[item as usize]),
            cheated: of(&memory.cheated),
            returned: of(&memory.returned),
            held: ItemCounts::from_fn(|item| {
                let (count, granted, route) = memory.held[item as usize];
                Held { count, granted, route }
            }),
            room: memory.room,
            route_step: memory.route_step,
            natural: self.natural,
            would_grant: ItemCounts::default(),
        };
    }

    /// What is offered on demand in `state` (module doc): BOMB with an empty bag where a bomb is required to progress
    /// ([`bomb_required`]; `wall_next`: the objective's target is the wall the route leaves through,
    /// `env::objective::wall_is_next`), ARROW with the bow, an arrow and 0 rupees where an arrow is
    /// ([`arrow_required`]), CANDLE with the blue candle's flame used where the route still wants a fire for its
    /// tree (`burn`: `crate::objectives::GameCompletion::candle_cheat`, the route's switch and the aim), none while
    /// a room's grant of its item is outstanding or a rupee is still being counted in. The env tells the session
    /// (`Session::set_on_demand`) with the rest of the step's masks.
    pub fn on_demand(&self, map: &GameMap, state: &GameView, wall_next: bool, burn: bool) -> OnDemand {
        if self.natural {
            return OnDemand::NONE;
        }
        let bomb = state.bombs() == 0 && self.granted(CheatItem::Bombs) == 0 && bomb_required(map, state, wall_next);
        let arrow = state.bow()
            && state.arrows() != ArrowKind::None
            && self.granted(CheatItem::Rupees) == 0
            && state.var(Var::RupeesToAdd) == 0
            && state.rupees() == 0
            && arrow_required(map, state);
        let candle = burn && state.blue_flame_used() && self.granted(CheatItem::Candles) == 0;
        OnDemand { bomb, arrow, candle }
    }

    /// [`CheatLedger::settle`] on the session's state after `change` (the session's last action), writing the counts
    /// the rule sets; returns the step and the state to carry on (the action's `Change` keeps what the action itself
    /// did). A unit the action asked for on demand (`Change::on_demand`) was written in by the session just before it
    /// played: it is a room's grant, so its use is a cheated one. A blue candle's flame given back that the action
    /// never used (the press dropped: Link hit or shoved first) is taken back at once, counted `returned`: the flag
    /// is the room's (every room entry clears it), so a grant left outstanding could not be told from the next room's
    /// own flame, and a state saved meanwhile would carry a flame nobody counted; the next decision offers it again
    /// where the rule still holds. One whose action ended in another room is returned by [`CheatLedger::settle`],
    /// nothing written ([`CheatItem::room_bound`]). `completion` hasn't followed the action yet.
    pub fn after_action<N: Nes>(
        &mut self,
        session: &mut Session<N>,
        completion: &GameCompletion,
        change: &Change,
    ) -> (CheatStep, Arc<GameView>) {
        if let Some(item) = change.on_demand {
            self.demanded(item);
        }
        let state = session.state().clone();
        let need = needs(session.game_map(), completion, Some(change.previous.full_location()), &state);
        let mut step = self.settle(state.full_location(), need, Self::counts(&state));
        let held = &mut self.held[CheatItem::Candles];
        if held.granted > 0 {
            self.returned.candles += held.granted as u32;
            held.count -= held.granted;
            held.granted = 0;
            step.set.candles = Some(held.count.clamp(0, 255) as u8);
        }
        (step, Self::write(session, step))
    }

    /// The session wrote one unit of `item` in for an action offered on demand: a room's grant, counted in the bag.
    fn demanded(&mut self, item: CheatItem) {
        let held = &mut self.held[item];
        held.count += 1;
        held.granted += 1;
    }

    /// After `completion` has followed an action (or at a run's start): the first time the run reaches a route step
    /// with a `grant:`, [`CheatLedger::route_grant`] written; returns the state to carry on, None when nothing was
    /// granted (the grant is no pickup: the action's `Change` keeps what the action itself did).
    pub fn follow_route<N: Nes>(&mut self, session: &mut Session<N>, completion: &GameCompletion) -> Option<Arc<GameView>> {
        let step = completion.step()?;
        if self.route_step.is_some_and(|reached| reached >= step) {
            return None;
        }
        self.route_step = Some(step);
        let grant = completion.step_grant()?;
        if self.natural {
            return None;
        }
        let grant = Self::held_grant(grant, session.state().magic_key());
        let step = self.route_grant(grant);
        CheatItem::ALL.iter().any(|&item| step.set[item].is_some()).then(|| Self::write(session, step))
    }

    /// A route step's `grant` as given while Link holds the magic key (`magic_key`) or not: no key with it, which the
    /// game never spends (asm:Door_TouchKey).
    fn held_grant(mut grant: ItemCounts<u8>, magic_key: bool) -> ItemCounts<u8> {
        if magic_key {
            grant.keys = 0;
        }
        grant
    }

    fn counts(state: &GameView) -> ItemCounts<i32> {
        ItemCounts::from_fn(|item| item.count(state))
    }

    fn write<N: Nes>(session: &mut Session<N>, step: CheatStep) -> Arc<GameView> {
        let values: Vec<(Var, u8)> = CheatItem::ALL
            .into_iter()
            .filter_map(|item| step.set[item].map(|n| (item.var(), item.byte(i32::from(n)))))
            .collect();
        if values.is_empty() {
            session.state().clone()
        } else {
            session.apply_ram(&values).clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{self, RAM_SIZE};

    const DODONGO: MapLocation = MapLocation::new(2, 0x0e, false);
    const SOUTH: MapLocation = MapLocation::new(2, 0x1e, false);
    const SHOP: MapLocation = MapLocation::new(0, 0x10, true);
    const OUTSIDE: MapLocation = MapLocation::new(0, 0x10, false);

    fn of(bombs: i32, keys: i32, rupees: i32) -> ItemCounts<i32> {
        ItemCounts { bombs, keys, rupees, ..ItemCounts::default() }
    }

    fn set(bombs: Option<u8>, keys: Option<u8>, rupees: Option<u8>) -> ItemCounts<Option<u8>> {
        ItemCounts { bombs, keys, rupees, ..ItemCounts::default() }
    }

    fn cheats(bombs: u32, keys: u32, rupees: u32) -> ItemCounts {
        ItemCounts { bombs, keys, rupees, ..ItemCounts::default() }
    }

    /// A blue candle's flame to make (1) or not (0), nothing else.
    fn flame(n: i32) -> ItemCounts<i32> {
        ItemCounts { candles: n, ..ItemCounts::default() }
    }

    const EVERY: Counted = Counted::EveryRoute;
    const NONE: ItemCounts<i32> = ItemCounts { bombs: 0, keys: 0, rupees: 0, candles: 0, counted: EVERY };
    const BOMB: ItemCounts<i32> = ItemCounts { bombs: 1, keys: 0, rupees: 0, candles: 0, counted: EVERY };
    const KEY: ItemCounts<i32> = ItemCounts { bombs: 0, keys: 1, rupees: 0, candles: 0, counted: EVERY };

    /// The owner, Dec 11 (module doc): the blue candle's flame given back on demand is one cheated candle when its
    /// fire is made; the room's own flame used and a room entry's fresh one are natural, never cheated; a flame given
    /// back and never used is taken back by the session's next step ([`CheatLedger::after_action`]), not here.
    #[test]
    fn a_cheated_flame_is_one_cheated_candle() {
        const TREE: MapLocation = MapLocation::new(0, 0x6d, false);
        const NORTH: MapLocation = MapLocation::new(0, 0x5d, false);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(TREE, NONE, flame(1)), CheatStep::default(), "entering with the room's own flame");
        let s = l.settle(TREE, NONE, flame(0));
        assert_eq!((s.used.candles, s.cheated.candles, s.set.candles), (1, 0, None), "the room's flame, wasted");
        l.demanded(CheatItem::Candles);
        let s = l.settle(TREE, NONE, flame(0));
        assert_eq!((s.used.candles, s.cheated.candles, s.set.candles), (1, 1, None), "the cheated flame");
        assert_eq!((l.outstanding(CheatItem::Candles), l.returned.candles), (0, 0));
        assert_eq!(l.settle(NORTH, NONE, flame(1)), CheatStep::default(), "a room entry's flame is natural");
        assert_eq!(l.settle(TREE, NONE, flame(0)).cheated.candles, 0, "and so is its fire");
        assert_eq!((l.used.candles, l.cheated), (3, ItemCounts { candles: 1, ..ItemCounts::default() }));
        // A demanded flame whose action ended in another room (a shove off the screen): the room entry gave the
        // flag back, so nothing is written there; the grant is returned, never the new room's own flame.
        l.demanded(CheatItem::Candles);
        let s = l.settle(NORTH, NONE, flame(1));
        assert_eq!((s.used.candles, s.cheated.candles, s.set.candles, s.left_with.candles), (0, 0, None, None));
        assert_eq!((l.outstanding(CheatItem::Candles), l.returned.candles), (0, 1));
        assert_eq!(l.settle(NORTH, NONE, flame(0)).cheated.candles, 0, "the new room's own fire");
    }

    #[test]
    fn a_candles_count_is_its_flame_still_to_make() {
        let map = Arc::new(GameMap::builtin());
        let at = |candle: u8, used: u8| {
            let v = view(&map, 0, 0x6d, |ram| {
                ram[Var::Candle.addr() as usize] = candle;
                ram[Var::CandleUsed.addr() as usize] = used;
            });
            (CheatItem::Candles.count(&v), v.blue_flame_used())
        };
        assert_eq!([at(0, 0), at(1, 0), at(1, 1), at(2, 0), at(2, 1)], [
            (0, false),
            (1, false),
            (0, true),
            (1, false),
            (0, false)
        ]);
        assert_eq!((CheatItem::Candles.byte(1), CheatItem::Candles.byte(0)), (0, 1), "the flag clear for a flame");
        assert_eq!((CheatItem::Bombs.byte(3), CheatItem::Bombs.byte(-1), CheatItem::Rupees.byte(300)), (3, 0, 255));
    }

    /// 2.0.2.0, a BOMB asked for on demand (the session wrote the one bomb in, `Change::on_demand`): nothing is
    /// written on entering, the bomb is a room's grant used by the action itself, one cheated bomb, nothing set back,
    /// nothing outstanding, nothing returned.
    #[test]
    fn an_on_demand_bomb_is_one_cheated_use_and_never_returned() {
        const WALL: MapLocation = MapLocation::new(7, 0x19, false);
        const NEXT: MapLocation = MapLocation::new(7, 0x1a, false);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(WALL, NONE, of(0, 5, 0)), CheatStep::default(), "entering: nothing written");
        l.demanded(CheatItem::Bombs);
        let s = l.settle(WALL, NONE, of(0, 5, 0));
        assert_eq!((s.used, s.cheated, s.set), (cheats(1, 0, 0), cheats(1, 0, 0), set(None, None, None)));
        assert_eq!(l.outstanding(CheatItem::Bombs), 0);
        assert_eq!(l.settle(NEXT, NONE, of(0, 5, 0)), CheatStep::default());
        assert_eq!((l.cheated, l.returned), (cheats(1, 0, 0), cheats(0, 0, 0)));
        // The bomb not laid (a press the game dropped): it waits, granted; a pickup leaves it alone (F173) and the
        // next bomb laid is it; Link leaves with his own four.
        let mut l = CheatLedger::default();
        l.reset(WALL, NONE, of(0, 0, 0));
        l.demanded(CheatItem::Bombs);
        assert_eq!(l.settle(WALL, NONE, of(1, 0, 0)), CheatStep::default());
        assert_eq!(l.settle(WALL, NONE, of(5, 0, 0)), CheatStep::default(), "a pickup");
        assert_eq!(l.settle(WALL, NONE, of(4, 0, 0)).cheated, cheats(1, 0, 0));
        assert_eq!(l.settle(NEXT, NONE, of(4, 0, 0)), CheatStep::default(), "his own four leave with him");
        // Never laid: taken back on leaving, and counted as returned.
        let mut l = CheatLedger::default();
        l.reset(WALL, NONE, of(0, 0, 0));
        l.demanded(CheatItem::Bombs);
        l.settle(WALL, NONE, of(1, 0, 0));
        let s = l.settle(NEXT, NONE, of(1, 0, 0));
        assert_eq!((s.set.bombs, l.returned.bombs, l.cheated.bombs), (Some(0), 1, 0));
    }

    /// Natural units count as used only, and none is written back: no bomb is primed.
    #[test]
    fn natural_items_count_as_used_only() {
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(DODONGO, NONE, of(2, 1, 0)), CheatStep::default());
        assert_eq!(l.settle(DODONGO, NONE, of(1, 1, 0)).used, cheats(1, 0, 0));
        let s = l.settle(DODONGO, NONE, of(0, 0, 0));
        assert_eq!((s.used, s.cheated, s.set), (cheats(1, 1, 0), cheats(0, 0, 0), set(None, None, None)));
        assert_eq!((l.used, l.cheated, l.returned), (cheats(2, 1, 0), cheats(0, 0, 0), cheats(0, 0, 0)));
    }

    /// Leaving takes back only what the room still has granted (a key granted at 1:0x33's locked route door, Link
    /// gone back S instead), counted as returned; natural units leave with Link.
    #[test]
    fn leaving_takes_back_only_what_is_still_granted() {
        const ROOM: MapLocation = MapLocation::new(1, 0x33, false);
        const BACK: MapLocation = MapLocation::new(1, 0x43, false);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(ROOM, KEY, of(3, 0, 9)).set, set(None, Some(1), None));
        let s = l.settle(BACK, NONE, of(3, 1, 9));
        assert_eq!((s.used, s.cheated, s.set), (cheats(0, 0, 0), cheats(0, 0, 0), set(None, Some(0), None)));
        assert_eq!(l.returned, cheats(0, 1, 0));
        // Outside, counts go up and down naturally.
        assert_eq!(l.settle(BACK, NONE, of(3, 0, 9)), CheatStep::default());
        assert_eq!(l.settle(BACK, NONE, of(2, 2, 9)).used, cheats(1, 0, 0));
        assert_eq!(l.settle(BACK, NONE, of(1, 1, 9)).used, cheats(1, 1, 0));
        assert_eq!(l.cheated, cheats(0, 0, 0));
        // A natural key leaves with Link.
        let mut l = CheatLedger::default();
        l.reset(ROOM, KEY, of(0, 1, 0));
        assert_eq!(l.settle(BACK, NONE, of(0, 1, 0)), CheatStep::default());
        assert_eq!(l.returned, cheats(0, 0, 0));
    }

    #[test]
    fn rooms_without_a_need_are_untouched() {
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(SOUTH, NONE, of(0, 0, 0)), CheatStep::default());
        assert_eq!(l.settle(SOUTH, NONE, of(0, 0, 0)), CheatStep::default());
        assert_eq!((l.used, l.cheated), (cheats(0, 0, 0), cheats(0, 0, 0)));
    }

    /// A key room (its route exit locked, its key treasure taken): with none Link gets one; spending it on a door
    /// counts one cheated key, and while the route door stays locked the floor re-arms. A natural key spent is used
    /// only. A need that drops (the route door opened) leaves the grant until Link leaves, which takes it back.
    #[test]
    fn a_cheated_key_counts_when_spent_and_is_taken_back_on_leaving() {
        const ROOM: MapLocation = MapLocation::new(1, 0x33, false);
        const NEXT: MapLocation = MapLocation::new(1, 0x23, false);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(ROOM, KEY, of(0, 0, 0)).set, set(None, Some(1), None));
        assert_eq!(l.granted(CheatItem::Keys), 1);
        // Spent on the wrong door: cheated, and the route door is still locked: another one.
        let s = l.settle(ROOM, KEY, of(0, 0, 0));
        assert_eq!((s.used, s.cheated, s.set), (cheats(0, 1, 0), cheats(0, 1, 0), set(None, Some(1), None)));
        // The route door opened some other way: no need, the grant stays while Link is here...
        assert_eq!(l.settle(ROOM, NONE, of(0, 1, 0)), CheatStep::default());
        // ... and is taken back when he leaves.
        assert_eq!(l.settle(NEXT, NONE, of(0, 1, 0)).set, set(None, Some(0), None));
        assert_eq!((l.used.keys, l.cheated.keys), (1, 1));

        // A natural key (Link has one): no grant; spending it is used, then a cheated one arrives.
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(ROOM, KEY, of(0, 1, 0)).set, set(None, None, None));
        let s = l.settle(ROOM, KEY, of(0, 0, 0));
        assert_eq!((s.used.keys, s.cheated.keys, s.set.keys), (1, 0, Some(1)));
        // The key picked up in the room leaves the grant alone (F173): leaving takes the granted one back.
        assert_eq!(l.settle(ROOM, KEY, of(0, 2, 0)).set, set(None, None, None));
        assert_eq!(l.granted(CheatItem::Keys), 1);
        let s = l.settle(NEXT, NONE, of(0, 2, 0));
        assert_eq!((s.set, s.left_with), (set(None, Some(1), None), set(None, Some(1), None)));
    }

    /// The key-treasure-first rule as the ledger sees it: while the room's key treasure is left the need is 0 (no
    /// grant); once it is taken (count 0 → 1, natural) and spent (1 → 0) the need is 1 and the cheated key appears.
    #[test]
    fn the_rooms_key_treasure_comes_before_a_cheated_key() {
        const ROOM: MapLocation = MapLocation::new(1, 0x33, false);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(ROOM, NONE, of(0, 0, 0)), CheatStep::default(), "treasure left: no key");
        assert_eq!(l.settle(ROOM, KEY, of(0, 1, 0)), CheatStep::default(), "the treasure key: natural");
        let s = l.settle(ROOM, KEY, of(0, 0, 0));
        assert_eq!((s.used.keys, s.cheated.keys, s.set.keys), (1, 0, Some(1)), "spent, then the cheated one");
        assert_eq!(l.granted(CheatItem::Keys), 1);
    }

    /// Rupees: topped up to the need; spending uses the top-up first (cheated), a natural rise leaves it alone
    /// (F173), and leaving takes back what is left of the top-up, never natural rupees.
    #[test]
    fn rupees_top_up_to_the_need_and_leave_natural_ones_alone() {
        let need = of(0, 0, 80);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(SHOP, need, of(0, 0, 30)).set, set(None, None, Some(80)));
        assert_eq!(l.granted(CheatItem::Rupees), 50);
        // Paying 60 (the game takes them over several actions; mid-transfer the need is 0: no top-up).
        assert_eq!(l.settle(SHOP, NONE, of(0, 0, 50)).cheated, cheats(0, 0, 30));
        let s = l.settle(SHOP, NONE, of(0, 0, 20));
        assert_eq!((s.used.rupees, s.cheated.rupees, s.set.rupees), (30, 20, None), "the top-up first");
        assert_eq!(l.granted(CheatItem::Rupees), 0);
        // Settled at 20: topped up again (60 granted); a natural 5 leaves the grant as it is.
        assert_eq!(l.settle(SHOP, need, of(0, 0, 20)).set.rupees, Some(80));
        assert_eq!(l.settle(SHOP, need, of(0, 0, 85)), CheatStep::default());
        assert_eq!(l.granted(CheatItem::Rupees), 60);
        // Leaving takes back the 60 still granted: Link leaves with his 20 plus the 5 he found.
        assert_eq!(l.settle(OUTSIDE, NONE, of(0, 0, 85)).set, set(None, None, Some(25)));
        assert_eq!((l.used.rupees, l.cheated.rupees), (60, 50));
        // Natural rupees above the need are never touched.
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(SHOP, need, of(0, 0, 120)), CheatStep::default());
        assert_eq!(l.settle(SHOP, need, of(0, 0, 100)).set, set(None, None, None));
        assert_eq!(l.settle(OUTSIDE, NONE, of(0, 0, 100)), CheatStep::default());
        assert_eq!(l.cheated, cheats(0, 0, 0));
    }

    /// 2.0.2.0, ARROW asked for on demand at 0 rupees: the session wrote the rupee in, the game counts it off over
    /// the next frames (`InvRupeesToSubtract`); the fall that follows is the granted rupee, one cheated.
    #[test]
    fn an_on_demand_rupee_is_the_shot() {
        const GOHMA: MapLocation = MapLocation::new(6, 0x1c, false);
        let mut l = CheatLedger::default();
        l.reset(GOHMA, NONE, of(0, 0, 1));
        l.demanded(CheatItem::Rupees);
        assert_eq!(l.settle(GOHMA, NONE, of(0, 0, 2)), CheatStep::default(), "still being counted off");
        let s = l.settle(GOHMA, NONE, of(0, 0, 1));
        assert_eq!((s.used, s.cheated, s.set), (cheats(0, 0, 1), cheats(0, 0, 1), set(None, None, None)));
        assert_eq!((l.outstanding(CheatItem::Rupees), l.returned), (0, cheats(0, 0, 0)), "his own rupee kept");
    }

    /// Round 32, d3first's bag: Dungeon 5's entrance tops the bag up to 8 (Link's 2 and 6 granted by the route).
    /// Leaving takes none back; the bag is used where it is thrown, the route's units first (cheated there) and then
    /// Link's own; a pickup leaves them alone; what is still granted when the run ends was never used, never counted.
    #[test]
    fn a_route_grant_outlives_the_room_and_counts_where_it_is_used() {
        const ENTRANCE: MapLocation = MapLocation::new(5, 0x76, false);
        const GARDEN: MapLocation = MapLocation::new(5, 0x05, false);
        let mut l = CheatLedger::default();
        assert_eq!(l.reset(ENTRANCE, NONE, of(2, 6, 3)), CheatStep::default());
        let s = l.route_grant(ItemCounts { bombs: 8, ..ItemCounts::default() });
        assert_eq!((s.set, s.used, s.cheated), (set(Some(8), None, None), cheats(0, 0, 0), cheats(0, 0, 0)), "given");
        assert_eq!((l.granted(CheatItem::Bombs), l.route_granted(CheatItem::Bombs)), (0, 6));
        let route = ItemCounts { bombs: 6, ..ItemCounts::default() };
        assert_eq!(l.grants(), Grants { room: ItemCounts::default(), route });
        // Rooms change: nothing is taken back.
        assert_eq!(l.settle(SOUTH, NONE, of(8, 6, 3)), CheatStep::default());
        assert_eq!(l.settle(GARDEN, NONE, of(8, 6, 3)), CheatStep::default());
        // Three thrown in the garden: the route's, cheated there; a 4-bomb pickup leaves the grant as it is.
        let s = l.settle(GARDEN, NONE, of(5, 6, 3));
        assert_eq!((s.used, s.cheated), (cheats(3, 0, 0), cheats(3, 0, 0)));
        assert_eq!(l.settle(GARDEN, NONE, of(8, 6, 3)), CheatStep::default());
        assert_eq!(l.route_granted(CheatItem::Bombs), 3);
        // Five more: the route's last three, then two of Link's own.
        let s = l.settle(GARDEN, NONE, of(3, 6, 3));
        assert_eq!((s.used.bombs, s.cheated.bombs, l.route_granted(CheatItem::Bombs)), (5, 3, 0));
        assert_eq!((l.used.bombs, l.cheated.bombs), (8, 6));
        // A second grant tops up only what the bag lacks; unused at the end, it counts nothing.
        let s = l.route_grant(ItemCounts { bombs: 4, ..ItemCounts::default() });
        assert_eq!((s.set.bombs, l.route_granted(CheatItem::Bombs)), (Some(4), 1));
        assert_eq!(l.cheated.bombs, 6);
        // A bag already full is granted nothing.
        let mut l = CheatLedger::default();
        l.reset(ENTRANCE, NONE, of(8, 0, 0));
        assert_eq!(l.route_grant(ItemCounts { bombs: 8, ..ItemCounts::default() }), CheatStep::default());
        assert_eq!(l.route_granted(CheatItem::Bombs), 0);
    }

    /// A route step's grant while the magic key is held writes no key (`CheatLedger::follow_route`): the bombs and
    /// rupees of the same grant are given as without it, and no key is route-granted or ever counted.
    #[test]
    fn a_route_grant_gives_no_key_while_the_magic_key_is_held() {
        const ROOM: MapLocation = MapLocation::new(9, 0x76, false);
        let grant = ItemCounts { bombs: 4, keys: 2, ..ItemCounts::default() };
        let mut l = CheatLedger::default();
        l.reset(ROOM, NONE, of(1, 0, 0));
        let s = l.route_grant(CheatLedger::held_grant(grant, true));
        assert_eq!(s.set, set(Some(4), None, None));
        assert_eq!((l.route_granted(CheatItem::Keys), l.route_granted(CheatItem::Bombs)), (0, 3));
        assert_eq!(l.settle(ROOM, NONE, of(4, 0, 0)).cheated, cheats(0, 0, 0));
        let mut l = CheatLedger::default();
        l.reset(ROOM, NONE, of(1, 0, 0));
        assert_eq!(l.route_grant(CheatLedger::held_grant(grant, false)).set, set(Some(4), Some(2), None), "without it");
    }

    /// A run continued from a state keeps each kind as it was ([`CheatLedger::grants`] round trip): leaving takes
    /// back the room's units only, the route's stay until used.
    #[test]
    fn grants_round_trip_by_kind() {
        const ROOM: MapLocation = MapLocation::new(5, 0x66, false);
        let mut l = CheatLedger::default();
        l.reset(ROOM, NONE, of(0, 0, 0));
        l.route_grant(ItemCounts { bombs: 8, ..ItemCounts::default() });
        l.settle(ROOM, BOMB, of(8, 0, 0));
        let grants = l.grants();
        assert_eq!((grants.room.bombs, grants.route.bombs), (1, 8));
        let mut m = CheatLedger::default();
        m.reset(ROOM, NONE, of(9, 0, 0));
        for item in CheatItem::ALL {
            m.held[item].granted = i32::from(grants.room[item]);
            m.held[item].route = i32::from(grants.route[item]);
        }
        assert_eq!(m.settle(SOUTH, NONE, of(9, 0, 0)).set.bombs, Some(8));
        assert_eq!(m.settle(SOUTH, NONE, of(6, 0, 0)).cheated.bombs, 2, "the route's");
    }

    /// [`bomb_opens`] on game.yaml: every `requires_bombs` room is bombed for something it opens (a dungeon bomb
    /// wall, an overworld rock wall) but the two where the bomb is the weapon (`bomb_weapon`): Dodongo's 2:0x0e and
    /// Manhandla's 3:0x4d, whatever the state of his W wall; an untagged room is none.
    #[test]
    fn every_requires_bombs_room_but_the_weapon_rooms_has_something_to_open() {
        let map = GameMap::builtin();
        let weapon: Vec<MapLocation> = map
            .rooms()
            .keys()
            .copied()
            .filter(|&room| map.requires_bombs(room) && !bomb_opens(&map, room))
            .collect();
        assert_eq!(weapon, [DODONGO, MapLocation::new(3, 0x4d, false)]);
        for (level, room) in [(0, 0x2c), (0, 0x67), (3, 0x5b), (3, 0x4c), (5, 0x66), (7, 0x69), (7, 0x1a)] {
            assert!(bomb_opens(&map, MapLocation::new(level, room, false)), "{level}:{room:#04x}");
        }
        assert!(!bomb_opens(&map, SOUTH), "2:0x1e is no requires_bombs room");
        assert!(!bomb_opens(&map, MapLocation::new(7, 0x1b, false)), "7:0x1b's W wall is how the route comes in");
    }

    fn view(map: &Arc<GameMap>, level: u8, room: u8, edit: impl FnOnce(&mut [u8; RAM_SIZE])) -> GameView {
        let mut ram = [0u8; RAM_SIZE];
        ram[Var::Mode.addr() as usize] = 5;
        ram[Var::Level.addr() as usize] = level;
        ram[Var::Location.addr() as usize] = room;
        edit(&mut ram);
        GameView::new(&ram, 0, false, map.clone())
    }

    /// Object slot 1's type and spawn state (16-19: dying).
    fn monster(ram: &mut [u8; RAM_SIZE], id: u8, spawn_state: u8) {
        ram[tables::OBJ_ID.0 + 1] = id;
        ram[tables::OBJ_SPAWN_STATE.0 + 1] = spawn_state;
    }

    /// 2.0.2.0: a bomb is required to progress only at the route's wall while the objective's target is that wall
    /// (0:0x2c's rock wall, shut) or, in a `bomb_weapon` room, while its boss lives (Dodongo, 2:0x0e, whatever the
    /// objective); never once the wall is open, the boss dead or dying, nor in a room that requires no bomb.
    #[test]
    fn a_bomb_is_required_only_at_the_route_wall_or_for_the_weapon_rooms_boss() {
        use crate::enums::enemy::DODONGO;
        let map = Arc::new(GameMap::builtin());
        let rock = view(&map, 0, 0x2c, |_| {});
        assert!(rock.ow_bomb_secret_closed());
        assert!(bomb_required(&map, &rock, true), "the rock wall, next");
        assert!(!bomb_required(&map, &rock, false), "the rock wall while the objective is elsewhere");
        let open = view(&map, 0, 0x2c, |r| r[crate::room_entry::ROOM_FLAGS_OW as usize + 0x2c] = 0x80);
        assert!(!bomb_required(&map, &open, true), "the rock wall open");
        assert!(!bomb_required(&map, &view(&map, 0, 0x2b, |_| {}), true), "no requires_bombs room");
        assert!(bomb_required(&map, &view(&map, 2, 0x0e, |r| monster(r, DODONGO, 0)), false), "Dodongo lives");
        assert!(!bomb_required(&map, &view(&map, 2, 0x0e, |r| monster(r, DODONGO, 16)), true), "Dodongo dies");
        // Swallowed bombs ($437 + slot): the second one kills him, after 160 bloated frames
        // (asm:Dodongo_State1Bloated_Wait): a bomb then is no longer needed, so none is offered.
        let swallowed = |n: u8| {
            view(&map, 2, 0x0e, |r| {
                monster(r, DODONGO, 0);
                r[tables::DODONGO_BOMB_HITS.0 + 1] = n;
            })
        };
        assert!(bomb_required(&map, &swallowed(1), false), "one bomb swallowed: one more kills him");
        assert!(!bomb_required(&map, &swallowed(2), false), "two swallowed: his death is certain");
        assert!(!bomb_required(&map, &view(&map, 2, 0x0e, |_| {}), true), "Dodongo's room emptied");
    }

    /// 2.0.2.0 (the owner, Nov 28): ARROW is offered on demand only in an `arrow_weapon` room while its boss lives,
    /// with the bow and an arrow, at 0 rupees (both rooms' `rupee_reserve` is 0), no rupee being counted in and no
    /// room's grant outstanding; never in 8:0x4c (its Pols Voices: "Arrows aren't needed in that room"). BOMB beside
    /// it by its own rule.
    #[test]
    fn arrows_come_on_demand_only_for_the_arrow_bosses() {
        use crate::enums::enemy::{BLUE_GOHMA, GANON, POLS_VOICE};
        let map = Arc::new(GameMap::builtin()).route_map("d3first");
        let at = |level: u8, room: u8| {
            let step = map.routes["d3first"].iter().position(|s| s.location() == MapLocation::new(level, room, false));
            GameCompletion::new(map.clone(), "d3first", step).unwrap()
        };
        assert_eq!((at(6, 0x1c).rupee_reserve(), at(9, 0x42).rupee_reserve()), (0, 0));
        let armed = |r: &mut [u8; RAM_SIZE], rupees: u8| {
            r[Var::Rupees.addr() as usize] = rupees;
            r[Var::Bow.addr() as usize] = 1;
            r[Var::Arrows.addr() as usize] = 2;
        };
        let l = CheatLedger::default();
        let gohma = |rupees: u8, edit: &dyn Fn(&mut [u8; RAM_SIZE])| {
            let v = view(&map, 6, 0x1c, |r| {
                monster(r, BLUE_GOHMA, 0);
                armed(r, rupees);
                edit(r);
            });
            l.on_demand(&map, &v, false, false)
        };
        assert_eq!(gohma(0, &|_| {}), OnDemand { bomb: false, arrow: true, candle: false });
        assert!(!gohma(1, &|_| {}).arrow, "one rupee pays the shot (the game takes it)");
        assert!(!gohma(0, &|r| r[Var::Bow.addr() as usize] = 0).arrow, "no bow");
        assert!(!gohma(0, &|r| r[Var::RupeesToAdd.addr() as usize] = 5).arrow, "rupees counting in");
        assert!(!gohma(0, &|r| monster(r, 0, 0)).arrow, "Gohma dead");
        let mut owed = CheatLedger::default();
        owed.reset(MapLocation::new(6, 0x1c, false), NONE, of(0, 0, 0));
        owed.demanded(CheatItem::Rupees);
        let v = view(&map, 6, 0x1c, |r| {
            monster(r, BLUE_GOHMA, 0);
            armed(r, 0);
        });
        assert!(!owed.on_demand(&map, &v, false, false).arrow, "one rupee at a time");
        let ganon = |rupees: u8, dying: u8| {
            let v = view(&map, 9, 0x42, |r| {
                monster(r, GANON, 0);
                r[0x42C + 1] = dying;
                armed(r, rupees);
            });
            l.on_demand(&map, &v, false, false).arrow
        };
        assert!(ganon(0, 0) && !ganon(1, 0), "Ganon: at 0 rupees only");
        assert!(!ganon(0, 1), "Ganon dying: the silver arrow has hit");
        let pols = view(&map, 8, 0x4c, |r| {
            monster(r, POLS_VOICE, 0);
            armed(r, 0);
        });
        assert!(!l.on_demand(&map, &pols, true, false).arrow, "8:0x4c: no arrow room");
        assert!(!map.arrow_weapon(MapLocation::new(8, 0x4c, false)) && map.requires_rupees(MapLocation::new(8, 0x4c, false)) == 0);
    }

    /// The cheated blue candle (module doc): CANDLE on demand only with the blue candle's flame used, where the route
    /// wants the burn (`burn`), one flame at a time; never with the red candle, a flame still to make or no burn.
    #[test]
    fn the_blue_candle_comes_on_demand_only_for_the_routes_burn() {
        let map = Arc::new(GameMap::builtin());
        let tree = |candle: u8, used: u8| {
            view(&map, 0, 0x6d, |r| {
                r[Var::Candle.addr() as usize] = candle;
                r[Var::CandleUsed.addr() as usize] = used;
            })
        };
        let l = CheatLedger::default();
        let candle = |v: &GameView, burn: bool| l.on_demand(&map, v, false, burn);
        assert_eq!(candle(&tree(1, 1), true), OnDemand { bomb: false, arrow: false, candle: true });
        assert!(!candle(&tree(1, 1), false).candle, "the burn not wanted");
        assert!(!candle(&tree(1, 0), true).candle, "the room's own flame still to make");
        assert!(!candle(&tree(2, 1), true).candle, "the red candle: no limit to lift");
        assert!(!candle(&tree(0, 1), true).candle, "no candle");
        let mut owed = CheatLedger::default();
        owed.reset(MapLocation::new(0, 0x6d, false), NONE, NONE);
        owed.demanded(CheatItem::Candles);
        assert!(!owed.on_demand(&map, &tree(1, 1), false, true).candle, "one flame at a time");
    }

    /// 2.0.2.0 (the owner, Nov 28: "If a key is dropped in the room from an enemy or a treasure, wait"): a key of
    /// the room's own can still come while its room item, a key, is not taken (1:0x33's rides a Stalfos); once it is
    /// taken, none can (asm:Drop_ItemTable drops no key); a room whose item is no key has none to wait for.
    #[test]
    fn a_key_waits_while_the_rooms_own_key_can_still_come() {
        let map = Arc::new(GameMap::builtin());
        let room = |id: u8, flags: u8| {
            view(&map, 1, id, |r| {
                // The level's room flags block at $600 (asm's WorldFlags pointer at $6BAF).
                r[0x6BAF - tables::SRAM_OFFSET] = 0x00;
                r[0x6BB0 - tables::SRAM_OFFSET] = 0x06;
                r[0x600 + usize::from(id)] = flags;
            })
        };
        assert!(room_key_pending(&map, &room(0x33, 0)), "the Stalfos's key still to take");
        assert!(!room_key_pending(&map, &room(0x33, FLAG_ITEM_TAKEN)), "taken: no key of its own can come");
        assert!(!room_key_pending(&map, &room(0x43, 0)), "1:0x43's item is no key");
    }
}
