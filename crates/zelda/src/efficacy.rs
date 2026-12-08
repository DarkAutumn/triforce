//! The efficacy mask (2.0.4.0, O4; the owner, Dec 8; docs/retrospectives/2.0.4.md): BOMB and BOOMERANG, and the
//! item-screen trip to them (the executor's, `crate::executor`: masking the kind masks the trip), are offered only
//! while a live monster in the room can be hurt or stunned by them, or, the boomerang, while a drop lies for it to
//! fetch. BOMB stays offered wherever the room needs it otherwise ([`bomb_offered`]). A table by monster type from
//! the game's code; a type the code does not settle stays unmasked. The env applies it (`env::config::ItemsConfig`,
//! the mask's reason `efficacy`); the boomerang's action, executor and look-ahead are untouched (the 100% rule).
//!
//! How a weapon meets a monster (zelda-asm/c, the damage types of `objects.h`: `$02` boomerang, `$08` bomb):
//! - asm:Collision_CheckMonsterVsWeaponsAndLink (`bank1/monster-collisions.c`): a type with attribute bit `$20`
//!   (asm:Obj_TypeAttributes: the big Digdogger `$38`/`$39`, the Traps, every shot) is never tested; several
//!   monsters run only their own subset of the tests.
//! - A bomb hurts only in its blast (asm:Bomb_CheckBombOrFireVsMonster, `bank1/sword-bomb-arrow-collision.c`):
//!   damage `$40` and a shove, unless `ObjInvincibilityMask` (`$4B2` + slot) holds bit `$08` (asm:Damage_HandleWeaponHit,
//!   `bank1/weapon-damage-death.c`: a masked hit does nothing, silently). A bomb never stuns.
//! - The boomerang (asm:Collision_CheckWeaponPointVsMonster, `weapon-damage-death.c`) stuns (`ObjStunTimer` = `$10`)
//!   and deals 0 damage, killing only the HP-0 types (Keese, Gel), unless the mask holds bit `$02` (a parry). A stun
//!   always stops the monster's touch from hurting Link (asm:Link_CheckMonsterTouch, `bank1/link-collision-harm.c`),
//!   so a Zora, Lanmola, Moldorm or flying Gleeok head it stuns (they keep moving) counts.
//! - The masks the monsters write (`bank4/`): Darknut `$F6` (`darknut-gibdo.c` asm:Darknut_Init), Wizzrobe `$F6`
//!   every frame and no boomerang test at all (`wizzrobe.c`), Aquamentus `$E2` (`aquamentus-digdogger-dodongo-inits.c`),
//!   Manhandla `$E2`, Gleeok's necks `$FE`, Gohma `$FB` (`gleeok-manhandla-gohma-inits.c`), Patra and its orbiters
//!   `$FE` (`patra-ganon-inits.c`), Pols Voice `$FE` every frame (`pols-voice.c` asm:PolsVoice_DrawAndCheckCollisions),
//!   Dodongo `$FF`/`$FE` (`dodongo.c`: its bombs are eaten from slot `$10` or stun it, its own rules). Ganon tests
//!   only the sword (blue) and the silver arrow (brown) (`ganon-draw-collisions.c` asm:Ganon_CheckCollisions).
//! - Untouchable by both: the flying Ghini `$22` (`ghini-armos.c`), the Bubbles, the boulders, the standing fire:
//!   their updates test only their touch on Link.
//! - The boomerang fetches a dropped item (type `$60`, every taker slot of asm:Drop_UpdateItem, `bank4/drop-items.c`,
//!   a fairy too) but never the room item (slot `$13`, asm:Item_TryTakeRoomItem: Link's own position only).
//!
//! **Digdogger counts as hurtable by the bomb from the moment Link enters** (the owner, Dec 8: in 5:0x24 and 7:0x1c
//! the bomb is laid before the recorder, its blast meeting the small ones the recorder makes): the big one is the
//! bomb's monster while it lives, spawning or not.

use crate::enums::enemy;
use crate::game::{Enemy, GameView};
use crate::game_map::GameMap;

/// A bomb's blast hurts (or, a Dodongo's, stuns or is eaten by) a monster of type `id`; false only where the code
/// settles that it does nothing (module doc). The big Digdogger is true: the owner's exception.
pub fn bomb_affects(id: u8) -> bool {
    !matches!(
        id,
        enemy::POLS_VOICE
            | enemy::FLYING_GHINI
            | enemy::PATRA_CHILD1
            | enemy::PATRA_CHILD2
            | enemy::BUBBLE
            | enemy::BLUE_BUBBLE
            | enemy::RED_BUBBLE
            | enemy::BLUE_GOHMA
            | enemy::RED_GOHMA
            | enemy::GANON
            | enemy::GLEEOK
            | enemy::GLEEOK2
            | enemy::GLEEOK3
            | enemy::GLEEOK4
            | enemy::PATRA
            | enemy::PATRA2
            | crate::enums::object::BOULDER_SET
            | crate::enums::object::BOULDER
            | crate::enums::object::STANDING_FIRE
            | crate::enums::object::TRAP
            | crate::enums::object::TRAP2
    )
}

/// The boomerang hurts or stuns a monster of type `id`; false only where the code settles that it does nothing: a
/// parry (the monster's mask), no boomerang test (the Wizzrobes, Ganon), or no weapon test at all (module doc).
pub fn boomerang_affects(id: u8) -> bool {
    !matches!(
        id,
        enemy::RED_DARKNUT
            | enemy::BLUE_DARKNUT
            | enemy::POLS_VOICE
            | enemy::FLYING_GHINI
            | enemy::BLUE_WIZZROBE
            | enemy::RED_WIZZROBE
            | enemy::PATRA_CHILD1
            | enemy::PATRA_CHILD2
            | enemy::BUBBLE
            | enemy::BLUE_BUBBLE
            | enemy::RED_BUBBLE
            | enemy::DODONGO
            | enemy::DODONGO2
            | enemy::BLUE_GOHMA
            | enemy::RED_GOHMA
            | enemy::DIGDOGGER2
            | enemy::DIGDOGGER3
            | enemy::MANHANDLA
            | enemy::AQUAMENTUS
            | enemy::GANON
            | enemy::GLEEOK
            | enemy::GLEEOK2
            | enemy::GLEEOK3
            | enemy::GLEEOK4
            | enemy::PATRA
            | enemy::PATRA2
            | crate::enums::object::BOULDER_SET
            | crate::enums::object::BOULDER
            | crate::enums::object::STANDING_FIRE
            | crate::enums::object::TRAP
            | crate::enums::object::TRAP2
    )
}

/// The monsters in the room a weapon could meet now: active and not dying ([`GameView::active_enemies`]), and the
/// big Digdogger from the moment Link enters, spawning too (module doc).
fn live(state: &GameView) -> impl Iterator<Item = &Enemy> {
    state.enemies.iter().filter(|e| !e.is_dying() && (e.is_active() || e.is_big_digdogger()))
}

/// A live monster in the room a bomb can hurt ([`bomb_affects`]; the big Digdogger from Link's entry).
pub fn bomb_useful(state: &GameView) -> bool {
    live(state).any(|e| bomb_affects(e.id))
}

/// A live monster in the room the boomerang can hurt or stun ([`boomerang_affects`]), or a dropped item lying for it
/// to fetch (not the room item: index -1).
pub fn boomerang_useful(state: &GameView) -> bool {
    state.active_enemies().any(|e| boomerang_affects(e.id)) || state.items.iter().any(|i| i.index >= 0)
}

/// The room's bomb opens something still shut: a `requires_bombs` room whose bomb opens a wall or a rock wall
/// (`crate::cheats::bomb_opens`), an overworld rock wall closed or a dungeon room's bomb walls not all open.
pub fn wall_shut(map: &GameMap, state: &GameView) -> bool {
    let room = state.full_location();
    if !crate::cheats::bomb_opens(map, room) {
        return false;
    }
    if room.level == 0 { state.ow_bomb_secret_closed() } else { !state.bomb_walls().is_empty() }
}

/// The efficacy mask's BOMB: offered where a bomb can hurt a live monster ([`bomb_useful`]) or the room needs it
/// otherwise (the owner, Dec 8): its wall or rock wall while shut ([`wall_shut`]), a `bomb_weapon` boss room
/// (Dodongo's 2:0x0e, Manhandla's 3:0x4d), a bomb offered on demand (`on_demand`, a cheated wall bomb,
/// `crate::cheats`). The 10th kill's bomb holds only through the table: a bomb that hurts nothing makes no kill and
/// arms no drop (the lead, Dec 8).
pub fn bomb_offered(map: &GameMap, state: &GameView, on_demand: bool) -> bool {
    on_demand || map.bomb_weapon(state.full_location()) || wall_shut(map, state) || bomb_useful(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_by_type() {
        // Bomb-proof but the boomerang stuns: none. Boomerang-proof but the bomb hurts: the masked monsters.
        for id in [
            enemy::RED_DARKNUT,
            enemy::BLUE_DARKNUT,
            enemy::BLUE_WIZZROBE,
            enemy::RED_WIZZROBE,
            enemy::DODONGO,
            enemy::MANHANDLA,
            enemy::AQUAMENTUS,
            enemy::DIGDOGGER2,
            enemy::DIGDOGGER3,
        ] {
            assert!(bomb_affects(id) && !boomerang_affects(id), "{id:#04x}");
        }
        for id in [enemy::POLS_VOICE, enemy::GANON, enemy::PATRA, enemy::PATRA_CHILD1, enemy::BLUE_GOHMA, enemy::GLEEOK]
        {
            assert!(!bomb_affects(id) && !boomerang_affects(id), "{id:#04x}");
        }
        for id in [
            enemy::BLUE_KEESE,
            enemy::STALFOS,
            enemy::GIBDO,
            enemy::LIKE_LIKE,
            enemy::DIGDOGGER_CHILD,
            enemy::ZORA,
            enemy::MOLDORM,
            enemy::RED_LAMNOLA,
            enemy::GLEEOK_HEAD,
            enemy::ROPE,
            enemy::GHINI,
        ] {
            assert!(bomb_affects(id) && boomerang_affects(id), "{id:#04x}");
        }
        // A type the table doesn't name stays unmasked.
        assert!(bomb_affects(0x19) && boomerang_affects(0x19));
    }
}
