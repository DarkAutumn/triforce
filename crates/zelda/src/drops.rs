//! What the next kill of each monster on screen drops: ported from the owner's zelda-autosplit drop tracker
//! (`crates/zelda-core/src/drops.rs`, itself re-derived from the game code), without its bomb-drop assist. The game:
//! a killing hit raises `WorldKillCount` ($627) and `HelpDropCount` ($50) (asm:Damage_KillMonster; a bomb kill that
//! takes `$50` to `$0A` sets `$51`); when the death sparkle ends the kill cycle moves on (asm:Obj_EndMetastate) and the
//! drop is decided at once (asm:Drop_SetUpItem): a fairy when `WorldKillCount` is `$10`, else the forced help drop
//! when `$50` >= `$0A` (bombs if `$51`, else 5 rupees), else `Drop_ItemTable[group * 10 + cycle]` kept when the
//! slot's random byte is under the group's rate. A Stalfos or Gibdo in slot 1 (the room item's carrier) drops
//! nothing; an Armos dies as the dead dummy.
//!
//! A killed monster decides its drop only when its sparkle ends, 19 frames after the kill: until then it is not a
//! kill target, and the prediction for the next kill uses the counters as they will be once every object that
//! resolves before that kill has done so ([`counters_for_kill`]).

/// This file: what a drop prediction depends on (a kept artifact made from it is keyed by it).
pub const SOURCE: &str = include_str!("drops.rs");

/// `GameMode`, `ObjTimer`, `HelpDropCount`, `IsHelpDropBomb`, `ObjType`, `ObjMetastate`, `ObjUninitialized`, the
/// flyer bytes, `WorldKillCycle`, `WorldKillCount`, `InvClock`.
mod ram {
    pub const GAME_MODE: usize = 0x012;
    pub const OBJ_TIMER: usize = 0x028;
    pub const HELP_DROP_COUNT: usize = 0x050;
    pub const HELP_DROP_VALUE: usize = 0x051;
    pub const OBJ_TYPE: usize = 0x34F;
    pub const OBJ_METASTATE: usize = 0x405;
    pub const OBJ_UNINITIALIZED: usize = 0x492;
    pub const FLYER_SPEED: usize = 0x41F;
    pub const FLYER_TURNS: usize = 0x42C;
    pub const FLYER_STATE: usize = 0x444;
    pub const WORLD_KILL_CYCLE: usize = 0x52A;
    pub const WORLD_KILL_COUNT: usize = 0x627;
    pub const INV_CLOCK: usize = 0x66C;
    /// Game mode 5: playing a room.
    pub const PLAY: u8 = 0x05;
}

/// A dropped item (`Drop_ItemTable`'s item ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropItem {
    Bomb,
    FiveRupees,
    Rupee,
    Clock,
    Heart,
    Fairy,
}

impl DropItem {
    pub fn from_id(id: u8) -> Option<DropItem> {
        Some(match id {
            0x00 => DropItem::Bomb,
            0x0F => DropItem::FiveRupees,
            0x18 => DropItem::Rupee,
            0x21 => DropItem::Clock,
            0x22 => DropItem::Heart,
            0x23 => DropItem::Fairy,
            _ => return None,
        })
    }

    /// Its item id.
    pub fn id(self) -> u8 {
        match self {
            DropItem::Bomb => 0x00,
            DropItem::FiveRupees => 0x0F,
            DropItem::Rupee => 0x18,
            DropItem::Clock => 0x21,
            DropItem::Heart => 0x22,
            DropItem::Fairy => 0x23,
        }
    }
}

/// A row of `Drop_ItemTable`, or no drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropGroup {
    A,
    B,
    C,
    D,
    NoDrop,
}

/// asm:Drop_NoDropTypes: the dead dummy, a child Gel, a Gel, the Keese, a Like-Like.
pub const NO_DROP_TYPES: [u8; 7] = [0x5D, 0x14, 0x15, 0x1B, 0x1C, 0x1D, 0x17];
/// asm:Drop_Group0Types.
pub const GROUP_A_TYPES: [u8; 6] = [0x07, 0x08, 0x0E, 0x04, 0x0F, 0x23];
/// asm:Drop_Group1Types.
pub const GROUP_B_TYPES: [u8; 9] = [0x21, 0x22, 0x0D, 0x10, 0x13, 0x28, 0x2A, 0x27, 0x16];
/// asm:Drop_Group2Types.
pub const GROUP_C_TYPES: [u8; 9] = [0x09, 0x0A, 0x03, 0x01, 0x12, 0x06, 0x0B, 0x24, 0x30];
/// asm:Drop_GroupRates: an unforced drop is kept when the slot's random byte is under the rate.
pub const DROP_RATES: [u8; 4] = [0x50, 0x98, 0x68, 0x68];
/// asm:Drop_ItemTable, 4 rows of 10 (`WorldKillCycle`).
pub const DROP_TABLE: [[u8; 10]; 4] = [
    [0x22, 0x18, 0x22, 0x18, 0x23, 0x18, 0x22, 0x22, 0x18, 0x18],
    [0x0F, 0x18, 0x22, 0x18, 0x0F, 0x22, 0x21, 0x18, 0x18, 0x18],
    [0x22, 0x00, 0x18, 0x21, 0x18, 0x22, 0x00, 0x18, 0x00, 0x22],
    [0x22, 0x22, 0x23, 0x18, 0x22, 0x23, 0x22, 0x22, 0x22, 0x18],
];
/// Types whose death does not move the kill cycle (asm:Obj_EndMetastate): the dead dummy, a child Gel, a Red Keese.
pub const NO_CYCLE_TYPES: [u8; 3] = [DEAD_DUMMY, 0x14, 0x1C];
pub const DEAD_DUMMY: u8 = 0x5D;
pub const ARMOS: u8 = 0x1E;
pub const STALFOS: u8 = 0x2A;
pub const GIBDO: u8 = 0x30;
pub const MOLDORM: u8 = 0x41;
pub const GHINI: u8 = 0x21;
pub const FLYING_GHINI: u8 = 0x22;
/// `WorldKillCount` a kill makes for a forced fairy.
pub const FAIRY_KILL_COUNT: u8 = 0x10;
/// `HelpDropCount` that forces the help drop.
pub const HELP_FORCE_COUNT: u8 = 0x0A;
/// Object slots that hold monsters.
pub const ENEMY_SLOTS: std::ops::RangeInclusive<usize> = 1..=11;
/// First death-sparkle metastate; the drop is decided at $14.
pub const DYING_METASTATE: u8 = 0x10;

pub fn group_of(kind: u8) -> DropGroup {
    if NO_DROP_TYPES.contains(&kind) {
        DropGroup::NoDrop
    } else if GROUP_A_TYPES.contains(&kind) {
        DropGroup::A
    } else if GROUP_B_TYPES.contains(&kind) {
        DropGroup::B
    } else if GROUP_C_TYPES.contains(&kind) {
        DropGroup::C
    } else {
        DropGroup::D
    }
}

/// A group's chance of an unforced drop, in percent (rounded).
pub fn rate_percent(group: DropGroup) -> u32 {
    let rate = match group {
        DropGroup::A => DROP_RATES[0],
        DropGroup::B => DROP_RATES[1],
        DropGroup::C => DROP_RATES[2],
        DropGroup::D => DROP_RATES[3],
        DropGroup::NoDrop => 0,
    };
    (u32::from(rate) * 100 + 128) / 256
}

pub fn table_item(group: DropGroup, cycle: u8) -> Option<DropItem> {
    let row = match group {
        DropGroup::A => 0,
        DropGroup::B => 1,
        DropGroup::C => 2,
        DropGroup::D => 3,
        DropGroup::NoDrop => return None,
    };
    DropItem::from_id(DROP_TABLE[row][usize::from(cycle % 10)])
}

/// The name of a listed monster type (a weapon can kill it and it can drop: not the Gels, Keese and Like-Likes, the
/// no-drop types; nor the flying Ghini, which dies only with its Ghini; nor the Bubbles, $2B-$2D, which never die;
/// nor the bosses but Digdogger and Moldorm; fast Octoroks are listed as the slow ones, [`row_type`]); None for the
/// others. The drop tracker's names, from the disassembly's type comments.
pub fn name(kind: u8) -> Option<&'static str> {
    Some(match kind {
        0x01 => "Blue Lynel",
        0x02 => "Red Lynel",
        0x03 => "Blue Moblin",
        0x04 => "Red Moblin",
        0x05 => "Blue Goriya",
        0x06 => "Red Goriya",
        0x07 => "Red Octorok",
        0x09 => "Blue Octorok",
        0x0B => "Red Darknut",
        0x0C => "Blue Darknut",
        0x0D => "Blue Tektite",
        0x0E => "Red Tektite",
        0x0F => "Blue Leever",
        0x10 => "Red Leever",
        0x11 => "Zora",
        0x12 => "Vire",
        0x13 => "Zol",
        0x16 => "Pols Voice",
        0x18 => "Digdogger",
        0x1A => "Peahat",
        0x1E => "Armos",
        0x21 => "Ghini",
        0x23 => "Blue Wizzrobe",
        0x24 => "Red Wizzrobe",
        0x27 => "Wallmaster",
        0x28 => "Rope",
        0x2A => "Stalfos",
        0x30 => "Gibdo",
        0x41 => "Moldorm",
        _ => return None,
    })
}

/// Whether a monster type is listed ([`name`]).
pub fn listed(kind: u8) -> bool {
    name(kind).is_some()
}

/// The type a monster is listed under: a fast Octorok shares the slow one's drop group.
pub fn row_type(kind: u8) -> u8 {
    match kind {
        0x08 => 0x07,
        0x0A => 0x09,
        t => t,
    }
}

/// The drop counters in RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counters {
    /// `WorldKillCycle`: the table's column before the next kill moves it on (0-9).
    pub kill_cycle: u8,
    /// `WorldKillCount`: kills since Link was last hurt (the 16th drops a fairy).
    pub kill_count: u8,
    /// `HelpDropCount`: damage-free kills toward the help drop (10).
    pub help_count: u8,
    /// `IsHelpDropBomb`: the help drop will be bombs.
    pub help_value: u8,
}

impl Counters {
    pub fn from_ram(ram: &[u8; 0x800]) -> Counters {
        Counters {
            kill_cycle: ram[ram::WORLD_KILL_CYCLE],
            kill_count: ram[ram::WORLD_KILL_COUNT],
            help_count: ram[ram::HELP_DROP_COUNT],
            help_value: ram[ram::HELP_DROP_VALUE],
        }
    }

    /// The next kill is the 16th: a forced fairy.
    pub fn next_kill_is_fairy(&self) -> bool {
        self.kill_count.wrapping_add(1) == FAIRY_KILL_COUNT
    }

    /// The next kill forces the help drop (when it is not a fairy).
    pub fn next_kill_is_help(&self) -> bool {
        self.help_count >= HELP_FORCE_COUNT - 1
    }
}

/// What a kill will drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// Nothing (a no-drop type, an Armos, a Stalfos or Gibdo in slot 1, a Moldorm segment with others left).
    Nothing,
    /// A fairy, forced on the 16th kill.
    ForcedFairy,
    /// The help drop, forced; `bomb_if_bomb_kill`: 5 rupees unless this kill is made with a bomb.
    ForcedHelp { item: DropItem, bomb_if_bomb_kill: bool },
    /// The table's item, kept `percent` of the time.
    Table { item: DropItem, percent: u32 },
}

/// A listed monster on screen and what its kill drops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EnemyDrop {
    /// Its type as listed ([`row_type`]).
    pub kind: u8,
    pub outcome: Outcome,
}

/// What a frame's RAM says of the drops: in play or not, the counters, each listed monster on screen (once per type
/// and outcome, in slot order; dying ones left out).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DropView {
    pub in_play: bool,
    pub counters: Counters,
    pub enemies: Vec<EnemyDrop>,
}

/// The drop for killing a monster of `kind` in `slot` next, with the counters `c` it will see.
pub fn predict(kind: u8, slot: usize, c: &Counters) -> Outcome {
    if never_drops(kind, slot) {
        return Outcome::Nothing;
    }
    if c.next_kill_is_fairy() {
        return Outcome::ForcedFairy;
    }
    if c.next_kill_is_help() {
        // IsHelpDropBomb becomes nonzero only when the kill that reaches 10 is a bomb kill.
        let reaching_now = c.help_count == HELP_FORCE_COUNT - 1;
        return if c.help_value != 0 {
            Outcome::ForcedHelp { item: DropItem::Bomb, bomb_if_bomb_kill: false }
        } else {
            Outcome::ForcedHelp { item: DropItem::FiveRupees, bomb_if_bomb_kill: reaching_now }
        };
    }
    // The kill moves the cycle on before the lookup.
    let cycle = (c.kill_cycle % 10 + 1) % 10;
    let group = group_of(kind);
    match table_item(group, cycle) {
        Some(item) => Outcome::Table { item, percent: rate_percent(group) },
        None => Outcome::Nothing,
    }
}

/// asm:Drop_SetUpItem destroys the object before it looks at the table or the forced drops.
fn never_drops(kind: u8, slot: usize) -> bool {
    let kind = dies_as(kind);
    group_of(kind) == DropGroup::NoDrop || (slot == 1 && (kind == STALFOS || kind == GIBDO))
}

/// The type a monster dies as: a killed Armos becomes the dead dummy in the update that kills it.
fn dies_as(kind: u8) -> u8 {
    if kind == ARMOS { DEAD_DUMMY } else { kind }
}

/// A monster of `kind` never drops anything, whatever its slot (asm:Drop_NoDropTypes, an Armos as the dead dummy): a
/// Keese, a Gel, a Like-Like, an Armos. As the 16th kill of a streak it throws the fairy away (2.0.4.0, W6: the env's
/// `reward.keep_fairy`).
pub fn no_drop_type(kind: u8) -> bool {
    group_of(dies_as(kind)) == DropGroup::NoDrop
}

/// The type in `slot` and whether it is in its death sparkle.
fn object(ram: &[u8; 0x800], slot: usize) -> (u8, bool) {
    let kind = ram[ram::OBJ_TYPE + slot];
    (kind, kind != 0 && ram[ram::OBJ_METASTATE + slot] >= DYING_METASTATE)
}

/// Frames, counted from the next one (frame 1), until a kill made on frame 1 decides its drop.
const KILL_RESOLVES: u32 = 20;
/// Frames from the update that moves the sparkle off $11 to the one that reaches $14.
const SPARKLE_FROM_12: u32 = 12;

/// The frame the object in `slot`, already in its sparkle, decides its drop; None when it is not dying or still
/// rising from its grave.
fn dying_resolves(ram: &[u8; 0x800], slot: usize) -> Option<u32> {
    let (_, dying) = object(ram, slot);
    if !dying || ram[ram::OBJ_UNINITIALIZED + slot] != 0 {
        return None;
    }
    let timer = u32::from(ram[ram::OBJ_TIMER + slot]);
    Some(match ram[ram::OBJ_METASTATE + slot] {
        0x10 => KILL_RESOLVES - 1,
        meta @ 0x11..=0x13 => timer.max(1) + 6 * u32::from(0x13 - meta),
        _ => 1,
    })
}

/// The frame the Flying Ghini in `slot` decides its drop when the Ghini in `ghini` is killed on frame 1 (the
/// Ghini's death sets every Flying Ghini to $11 and leaves its timer alone).
fn flying_ghini_resolves(ram: &[u8; 0x800], slot: usize, ghini: usize) -> Option<u32> {
    let updates_first = slot > ghini;
    let timer = ram[ram::OBJ_TIMER + slot].saturating_sub(1);
    let meta = ram[ram::OBJ_METASTATE + slot];
    let timer = if ram[ram::OBJ_UNINITIALIZED + slot] != 0 {
        if !(updates_first && timer == 0) {
            return None;
        }
        0
    } else if !updates_first {
        timer
    } else if meta == 0 {
        flight_timer(ram, slot, timer)
    } else {
        let advances = timer == 0 || (meta >= DYING_METASTATE && meta & 0x0F == 0);
        let meta = meta.wrapping_add(u8::from(advances));
        if meta >= DYING_METASTATE && meta & 0x0F >= 4 {
            return Some(1);
        }
        if advances { 6 } else { timer }
    };
    let leaves_11 = (1 + u32::from(timer)).max(1 + u32::from(updates_first));
    Some(leaves_11 + SPARKLE_FROM_12)
}

/// A live Flying Ghini's timer after its own flight update (which the clock skips).
fn flight_timer(ram: &[u8; 0x800], slot: usize, timer: u8) -> u8 {
    if ram[ram::INV_CLOCK] != 0 {
        return timer;
    }
    let speed = ram[ram::FLYER_SPEED + slot];
    match ram[ram::FLYER_STATE + slot] {
        0 if speed.wrapping_add(1) & 0xE0 == 0 => 0x40,
        4 if speed.wrapping_sub(1) & 0xE0 == 0 => 0x40,
        2 | 3 if timer == 0 && ram[ram::FLYER_TURNS + slot] != 1 => 0x10,
        _ => timer,
    }
}

/// The counters the drop of the monster in `slot`, killed on the next frame, will see: every object that decides
/// its drop first does so (each moves the cycle unless its type is exempt; a forced drop resets the help counters).
fn counters_for_kill(ram: &[u8; 0x800], raw: &Counters, slot: usize) -> Counters {
    let ghini = ram[ram::OBJ_TYPE + slot] == GHINI;
    let mut cycling = 0usize;
    let (mut drop_before_kill, mut drop_after_kill) = (false, false);
    for other in ENEMY_SLOTS {
        let kind = ram[ram::OBJ_TYPE + other];
        let resolves = if ghini && kind == FLYING_GHINI {
            flying_ghini_resolves(ram, other, slot)
        } else {
            dying_resolves(ram, other)
        };
        let Some(frame) = resolves else { continue };
        if frame > KILL_RESOLVES || (frame == KILL_RESOLVES && other < slot) {
            continue;
        }
        cycling += usize::from(!NO_CYCLE_TYPES.contains(&dies_as(kind)));
        if !never_drops(kind, other) {
            if frame == 1 && other > slot {
                drop_before_kill = true;
            } else {
                drop_after_kill = true;
            }
        }
    }
    let mut next = *raw;
    next.kill_cycle = ((usize::from(raw.kill_cycle) + cycling) % 10) as u8;
    let forced_before_kill = next.kill_count == FAIRY_KILL_COUNT || next.help_count >= HELP_FORCE_COUNT;
    if drop_before_kill && forced_before_kill {
        next.help_count = 0;
        next.help_value = 0;
    }
    if drop_after_kill && next.next_kill_is_help() {
        next.help_count = 0;
        next.help_value = 0;
    }
    next
}

/// A Moldorm is two chains of five segments (slots 1-5, 6-10); killing a segment while its chain has another only
/// shortens it: only the last dies as a Moldorm.
fn moldorm_chain_has_other_segment(ram: &[u8; 0x800], slot: usize) -> bool {
    let chain = if slot <= 5 { 1..=5 } else { 6..=10 };
    chain.into_iter().any(|s| s != slot && object(ram, s).0 == MOLDORM)
}

/// The drop view of a frame's RAM.
pub fn view(ram: &[u8; 0x800]) -> DropView {
    let counters = Counters::from_ram(ram);
    let in_play = ram[ram::GAME_MODE] == ram::PLAY;
    let mut enemies: Vec<EnemyDrop> = Vec::new();
    if in_play {
        for slot in ENEMY_SLOTS {
            let (kind, dying) = object(ram, slot);
            let row = row_type(kind);
            if dying || !listed(row) {
                continue;
            }
            let outcome = if kind == MOLDORM && moldorm_chain_has_other_segment(ram, slot) {
                Outcome::Nothing
            } else {
                predict(kind, slot, &counters_for_kill(ram, &counters, slot))
            };
            let drop = EnemyDrop { kind: row, outcome };
            if !enemies.contains(&drop) {
                enemies.push(drop);
            }
        }
    }
    DropView { in_play, counters, enemies }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn playing(kinds: &[(usize, u8)]) -> [u8; 0x800] {
        let mut ram = [0u8; 0x800];
        ram[ram::GAME_MODE] = ram::PLAY;
        for &(slot, kind) in kinds {
            ram[ram::OBJ_TYPE + slot] = kind;
        }
        ram
    }

    #[test]
    fn the_table_is_the_disassemblys_rows() {
        // asm:Drop_ItemTable's comment: group 2 carries every bomb (columns 1, 6, 8), group 1 the clock at 6.
        let bombs: Vec<u8> = (0..10).filter(|&c| table_item(DropGroup::C, c) == Some(DropItem::Bomb)).collect();
        assert_eq!(bombs, [1, 6, 8]);
        assert_eq!(table_item(DropGroup::B, 6), Some(DropItem::Clock));
        assert_eq!(table_item(DropGroup::NoDrop, 0), None);
        assert_eq!((rate_percent(DropGroup::A), rate_percent(DropGroup::B), rate_percent(DropGroup::C)), (31, 59, 41));
    }

    #[test]
    fn the_next_kill_after_fifteen_is_a_fairy_and_after_nine_the_help_drop() {
        let fairy = Counters { kill_count: 15, ..Counters::default() };
        assert_eq!(predict(0x07, 2, &fairy), Outcome::ForcedFairy);
        let help = Counters { help_count: 9, ..Counters::default() };
        let five = Outcome::ForcedHelp { item: DropItem::FiveRupees, bomb_if_bomb_kill: true };
        assert_eq!(predict(0x07, 2, &help), five, "the 10th kill: 5 rupees, bombs if a bomb kills");
        let bomb = Counters { help_count: 10, help_value: 1, ..Counters::default() };
        assert_eq!(predict(0x07, 2, &bomb), Outcome::ForcedHelp { item: DropItem::Bomb, bomb_if_bomb_kill: false });
        // Otherwise the table, its cycle moved on by the kill: group 2 at cycle 0 reads column 1, a bomb at 41%.
        assert_eq!(predict(0x09, 2, &Counters::default()), Outcome::Table { item: DropItem::Bomb, percent: 41 });
    }

    #[test]
    fn some_never_drop() {
        assert_eq!(predict(STALFOS, 1, &Counters::default()), Outcome::Nothing, "the room item's carrier");
        assert_ne!(predict(STALFOS, 2, &Counters::default()), Outcome::Nothing);
        assert_eq!(predict(ARMOS, 3, &Counters::default()), Outcome::Nothing, "dies as the dead dummy");
    }

    #[test]
    fn the_view_lists_each_monster_type_once_and_never_the_undroppable() {
        // Two red Octoroks (one fast), a Keese, a Bubble, a dying Moblin.
        let mut ram = playing(&[(1, 0x07), (2, 0x08), (3, 0x1B), (4, 0x2B), (5, 0x04)]);
        ram[ram::OBJ_METASTATE + 5] = 0x12;
        let v = view(&ram);
        assert_eq!(v.enemies.iter().map(|e| e.kind).collect::<Vec<_>>(), [0x07], "{v:?}");
        // The dying Moblin decides first: the Octorok's kill reads the column after next.
        assert_eq!(v.enemies[0].outcome, Outcome::Table { item: DropItem::Heart, percent: 31 });
        ram[ram::GAME_MODE] = 7;
        assert!(view(&ram).enemies.is_empty(), "not in play: none");
    }
}
