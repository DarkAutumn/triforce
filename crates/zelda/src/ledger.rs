//! Look-ahead predictions and their settlement (`Prediction`, `FutureCreditLedger`, `Settlement`), and who dealt each
//! monster's drop, frame by frame (`HitFrame`, `FrameLog`).
//!
//! A weapon's look-ahead (`crate::change::Change::predict`) credits its firing step with the hits it will land. The
//! ledger keeps what is still to land so the landing is not credited again, and settles each prediction when its
//! weapon ends. 2.0.3.0 (the owner, Dec 4, "Look-ahead settled when the weapon ends"; Bombs68,
//! `~/zelda/2.0.3.0-bomb-lookahead.md` §5):
//!
//! - **Own hits only.** A prediction is consumed only by drops its own weapon makes: on the frame of the drop, the
//!   weapon's hitting state overlapped the monster by the game's own test (asm:Collision_CheckMonsterVsWeaponsAndLink
//!   and the per-weapon tests it calls; [`HitFrame`]). The executor logs every real frame's drops
//!   (`crate::executor::Machine::step`), the look-ahead its own.
//! - **Settled when the weapon ends**, or the room is left, or Link dies, or [`PREDICTION_EXPIRY_FRAMES`] played frames
//!   on (the item sub-screen's left out: `Change::frames`; until 2.0.2.0 200 frames of the session's clock, sub-screen
//!   included, so a landing after two sub-screen trips was paid twice). A [`Settlement`] names what never landed; the
//!   critic takes back what the firing step was paid for it (`env::critic`).
//! - **A death into the dead dummy is a kill** ([`HitFrame::log`]): a monster whose slot turns into type `$5D` on a
//!   frame died on it, by the weapons that touched it (Audit79, Dec 5: until then read as a slot emptied by no weapon,
//!   so only the last Manhandla hand was ever credited).
//! - **Bombs** ([`is_bomb`]): another weapon's hit on a pending bomb's target is held ([`Prediction::held`]) until the
//!   blast resolves: paid on the step the bomb lands on that target, dropped if the bomb's hit there never lands (the
//!   swing spoiled it: its flash timer, `ObjInvincibilityTimer`, lets no weapon test the monster, asm:Shove_Begin). A
//!   target another weapon kills first is paid to that step, and the bomb's credit for it is taken back without the
//!   spoil penalty ([`Prediction::killed_first`]).
//! - **A monster a credited hit brought to 0 HP without killing it** (Manhandla's base, which takes hits but can't die,
//!   asm:Manhandla_CheckCollisions) is credited nothing when it dies (until 2.0.2.0 such a death counted 1, paid to the
//!   next bomb laid).

use crate::bombs::BombTarget;
use crate::drops::DEAD_DUMMY;
use crate::enums::enemy::{GANON, GLEEOK_NECK_HEAD};
use crate::enums::{AnimationKind, Direction, SwordKind};
use crate::game::GameView;
use crate::tables;
use crate::vars::Var;

/// A prediction its weapon's end has not settled is settled after this many played frames (`Change::frames`, the item
/// sub-screen's left out): no look-ahead sees further ([`crate::change::LOOK_AHEAD_MAX_FRAMES`]).
pub const PREDICTION_EXPIRY_FRAMES: u64 = crate::change::LOOK_AHEAD_MAX_FRAMES as u64;

/// Link's weapon object slots (asm:Collision_CheckMonsterVsWeaponsAndLink tests them boomerang, shot, bombs, sword,
/// arrow): the sword `$0D`, the sword or magic shot `$0E`, the boomerang `$0F`,
/// bombs or fires `$10` and `$11`, the arrow or the rod `$12`.
pub const SWORD: u8 = 0x0D;
pub const SHOT: u8 = 0x0E;
pub const BOOMERANG: u8 = 0x0F;
pub const BOMB_1: u8 = 0x10;
pub const BOMB_2: u8 = 0x11;
pub const ARROW: u8 = 0x12;
const WEAPON_SLOTS: usize = (ARROW - SWORD + 1) as usize;

/// The bit of weapon object slot `slot` in [`FrameHit::weapons`] and [`FrameLog::ended`].
pub const fn weapon_bit(slot: u8) -> u8 {
    1 << (slot - SWORD)
}

/// A swing: the sword, a shot, an arrow or the rod. Its hit on a pending bomb's target is held for the blast.
const SWING_BITS: u8 = weapon_bit(SWORD) | weapon_bit(SHOT) | weapon_bit(ARROW);
/// The slots a fire burns in.
const FIRE_SLOTS: u8 = weapon_bit(BOMB_1) | weapon_bit(BOMB_2);
/// What a bomb's blast takes (`$40`).
const BLAST_UNITS: i32 = 4;
/// A swing frame the blade is fully out on ([`crate::wand::rod_at`]).
const BLADE_OUT: u32 = 4;

/// The slot a look-ahead weapon lives in: its prediction ends when that slot does.
pub fn weapon_slot(kind: AnimationKind) -> u8 {
    match kind {
        AnimationKind::Beams | AnimationKind::Magic => SHOT,
        AnimationKind::Bomb1 | AnimationKind::Flame1 => BOMB_1,
        AnimationKind::Bomb2 | AnimationKind::Flame2 => BOMB_2,
        AnimationKind::Arrow => ARROW,
        AnimationKind::Boomerang | AnimationKind::Bait => BOOMERANG,
    }
}

/// The slots whose hits are a look-ahead weapon's own: its slot, and for the rod's magic shot the fire the book makes
/// of it in `$10` (asm:SwordShot_CheckMonsterCollision).
pub fn weapon_bits(kind: AnimationKind) -> u8 {
    match kind {
        AnimationKind::Magic => weapon_bit(SHOT) | weapon_bit(BOMB_1),
        kind => weapon_bit(weapon_slot(kind)),
    }
}

pub fn is_bomb(kind: AnimationKind) -> bool {
    matches!(kind, AnimationKind::Bomb1 | AnimationKind::Bomb2)
}

/// asm:ObjAttr: bit `$20` no weapon touches the object, bit `$40` half width for collisions (asm:Obj_GetMiddle).
const OBJ_ATTR: usize = 0x4BF;
const OBJ_STATE: usize = tables::OBJ_STATUS.0;
/// asm:ObjInvincibilityMask: the damage types that can't hurt the monster.
const OBJ_INVINCIBILITY_MASK: usize = 0x4B2;
/// Slots 1-11 are monsters, items and shots (0 is Link).
const OBJECT_SLOTS: usize = 0xC;
/// asm:CurLevel, 0 the overworld, and asm:RoomAttrsF, whose low bits are a dungeon room's secret trigger.
const LEVEL: usize = 0x10;
const ROOM_ATTRS_F: usize = 0x4CD;
/// The worms, whose tail dies for the segment that was hit: the Lanmolas and Moldorm.
const WORMS: [u8; 3] = [0x3A, 0x3B, crate::enums::enemy::MOLDORM];
/// The states the sword and the rod make their shots in.
const SWORD_SHOOTS: u8 = 3;
const ROD_SHOOTS: u8 = 0x33;
/// What the magic shot takes, and the rod.
const MAGIC_UNITS: i32 = 2;
/// Monsters other weapons hurt by boxes of their own: Dodongo swallows bombs, an arrow finds Gohma's eye.
const OWN_BOXES: [u8; 4] = [
    crate::enums::enemy::DODONGO,
    crate::enums::enemy::DODONGO2,
    crate::enums::enemy::BLUE_GOHMA,
    crate::enums::enemy::RED_GOHMA,
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Monster {
    kind: u8,
    metastate: u8,
    hp: u8,
    x: u8,
    y: u8,
    attr: u8,
    stun: u8,
    state: u8,
    mask: u8,
    direction: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Weapon {
    state: u8,
    x: u8,
    y: u8,
    direction: u8,
}

/// |a − b| as the game takes it: the 8-bit difference as a signed byte (asm:Collision_TestPointsWithThresholds).
fn distance(a: u8, b: u8) -> u8 {
    (a.wrapping_sub(b) as i8).unsigned_abs()
}

fn near(a: (u8, u8), b: (u8, u8), (dx, dy): (u8, u8)) -> bool {
    distance(a.0, b.0) < dx && distance(a.1, b.1) < dy
}

/// The blade, fully out, would reach a monster whose middle is `middle` from `link`, some way he can face.
pub fn in_blade_reach(link: (u8, u8), middle: (u8, u8)) -> bool {
    use crate::wand::{rod_at, rod_touches};
    Direction::CARDINALS.into_iter().map(Direction::value).any(|facing| {
        rod_at(link.0, link.1, facing, BLADE_OUT).is_some_and(|(x, y)| rod_touches(x, y, facing, middle))
    })
}

/// What one frame's collision tests read: each object slot's monster and each weapon slot, and Link's facing (the
/// thin weapons' hit point turns with it, asm:Collision_CheckThinWeaponVsMonster_Thresholds). Small and `Copy`: read
/// before and after every frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HitFrame {
    monsters: [Monster; OBJECT_SLOTS],
    weapons: [Weapon; WEAPON_SLOTS],
    link: (u8, u8),
    link_direction: u8,
    ringleader: bool,
    /// What one hit of the sword and of the arrow Link holds takes.
    blade: i32,
    arrow: i32,
}

impl HitFrame {
    /// Reads CPU RAM (`ram[..0x800]`).
    pub fn read(ram: &[u8]) -> HitFrame {
        let mut frame = HitFrame {
            link: (ram[tables::OBJ_POS_X.0], ram[tables::OBJ_POS_Y.0]),
            link_direction: ram[tables::OBJ_DIRECTION.0],
            ..HitFrame::default()
        };
        for (slot, m) in frame.monsters.iter_mut().enumerate().skip(1) {
            *m = Monster {
                kind: ram[tables::OBJ_ID.0 + slot],
                metastate: ram[tables::OBJ_SPAWN_STATE.0 + slot],
                hp: ram[tables::OBJ_HEALTH.0 + slot],
                x: ram[tables::OBJ_POS_X.0 + slot],
                y: ram[tables::OBJ_POS_Y.0 + slot],
                attr: ram[OBJ_ATTR + slot],
                stun: ram[tables::OBJ_STUN_TIMER.0 + slot],
                state: ram[OBJ_STATE + slot],
                mask: ram[OBJ_INVINCIBILITY_MASK + slot],
                direction: ram[tables::OBJ_DIRECTION.0 + slot],
            };
        }
        for (i, w) in frame.weapons.iter_mut().enumerate() {
            let slot = usize::from(SWORD) + i;
            *w = Weapon {
                state: ram[OBJ_STATE + slot],
                x: ram[tables::OBJ_POS_X.0 + slot],
                y: ram[tables::OBJ_POS_Y.0 + slot],
                direction: ram[tables::OBJ_DIRECTION.0 + slot],
            };
        }
        frame.ringleader = ram[ROOM_ATTRS_F] & 0x07 == 2 && ram[LEVEL] != 0;
        frame.blade = SwordKind::from_value(ram[usize::from(Var::Sword.addr())]).units();
        frame.arrow = if ram[usize::from(Var::Arrows.addr())] == 2 { 4 } else { 2 };
        frame
    }

    /// A ringleader's room whose ringleader, the monster in slot 1, is gone: the game kills every other one
    /// (asm:Secret_Trigger2Ringleader).
    fn leaderless(&self) -> bool {
        self.ringleader && (self.monsters[1].kind == 0 || self.monsters[1].kind >= 0x53)
    }

    /// Weapon slot `slot` in this frame's state overlaps `m` by its own test (asm:Collision_CheckMonsterVsWeaponsAndLink:
    /// the monster's middle, asm:Obj_GetMiddle, against the weapon's hit point): the sword fully out (state 2) and the
    /// rod by the stab box, `$0C` across Link's facing and `$10` along it; the shot `$0C` and the arrow `$0B` from the
    /// thin weapons' point; the boomerang `$0A` from (X+4, Y+8); a bomb only in its blast (state `$13`) `$18`, a fire
    /// `$0E` from (X+8, Y+8). No weapon touches an object with attribute `$20` (the big Digdogger).
    fn touches(&self, slot: u8, m: &Monster) -> bool {
        let w = self.weapons[usize::from(slot - SWORD)];
        if w.state == 0 || m.attr & 0x20 != 0 {
            return false;
        }
        let middle = (m.x.wrapping_add(if m.attr & 0x40 != 0 { 4 } else { 8 }), m.y.wrapping_add(8));
        let vertical = self.link_direction & 0x0C != 0;
        let thin = |reach: (u8, u8)| {
            let point = if vertical {
                (w.x.wrapping_add(6), w.y.wrapping_add(8))
            } else {
                (w.x.wrapping_add(8), w.y.wrapping_add(6))
            };
            near(middle, point, reach)
        };
        let stab = || thin(if vertical { (0x0C, 0x10) } else { (0x10, 0x0C) });
        let centre = (w.x.wrapping_add(8), w.y.wrapping_add(8));
        match slot {
            SWORD => w.state == 2 && stab(),
            SHOT => thin((0x0C, 0x0C)),
            BOOMERANG => w.state & 0x80 == 0 && near(middle, (w.x.wrapping_add(4), w.y.wrapping_add(8)), (0x0A, 0x0A)),
            BOMB_1 | BOMB_2 => match w.state {
                0x13 => near(middle, centre, (0x18, 0x18)),
                s if s >= 0x20 => near(middle, centre, (0x0E, 0x0E)),
                _ => false,
            },
            ARROW if w.state >= 0x30 => stab(),
            ARROW => thin((0x0B, 0x0B)),
            _ => false,
        }
    }

    /// Of the weapons `lands` near a monster that lost `damage` and lives, from this frame to `after`, those that dealt
    /// it: every weapon that touches lands, each with a damage of its own, so theirs add up to the loss. Where several
    /// choices do, the one with the fewest that don't touch it as the frame ends (not in `close`), then with the most
    /// that do, then with the weapon tested first (asm:Collision_CheckMonsterVsWeaponsAndLink). All of them where none
    /// does.
    fn dealt(&self, after: &HitFrame, lands: u8, close: u8, damage: i32) -> u8 {
        const TESTED: [u8; 6] = [BOOMERANG, SHOT, BOMB_1, BOMB_2, SWORD, ARROW];
        let units = |slot: u8| {
            let i = usize::from(slot - SWORD);
            let state = if after.weapons[i].state != 0 { after.weapons[i].state } else { self.weapons[i].state };
            match slot {
                SHOT if state == crate::wand::SHOT_STATE => MAGIC_UNITS,
                SWORD | SHOT => after.blade,
                BOMB_1 | BOMB_2 if state >= 0x20 => 1,
                BOMB_1 | BOMB_2 => BLAST_UNITS,
                ARROW if state >= 0x30 => MAGIC_UNITS,
                ARROW => after.arrow,
                _ => 0,
            }
        };
        let set = |choice: u8| TESTED.into_iter().enumerate().filter(move |(i, _)| choice & 1 << i != 0).map(|(_, slot)| slot);
        let bits = |choice: u8| set(choice).fold(0, |bits, slot| bits | weapon_bit(slot));
        (1u8..1 << TESTED.len())
            .filter(|&c| bits(c) & !lands == 0 && set(c).map(units).sum::<i32>() == damage)
            .min_by_key(|&c| {
                let bits = bits(c);
                ((bits & !close).count_ones(), 6 - (bits & close).count_ones(), c.trailing_zeros())
            })
            .map_or(lands, bits)
    }

    /// Weapon slot `slot` in this frame's state can hurt `m` (asm:Damage_HandleWeaponHit): the monster's invincibility
    /// mask holds the damage types that can't, and a Darknut blocks what comes at its shield.
    fn hurts(&self, slot: u8, m: &Monster) -> bool {
        let w = self.weapons[usize::from(slot - SWORD)];
        let kind = match slot {
            BOOMERANG => 0x02,
            SHOT if w.state == crate::wand::SHOT_STATE => 0x10,
            BOMB_1 | BOMB_2 if w.state >= 0x20 => 0x20,
            BOMB_1 | BOMB_2 => 0x08,
            ARROW if w.state < 0x30 => 0x04,
            _ => 0x01,
        };
        let darknut = matches!(m.kind, crate::enums::enemy::RED_DARKNUT | crate::enums::enemy::BLUE_DARKNUT);
        m.mask & kind == 0 && !(darknut && matches!(w.direction | m.direction, 0x0C | 0x03))
    }

    /// The shot or the arrow in `slot` was over before the frame that ends in `after`: a beam that spreads (bit 0 of
    /// its state, asm:SwordShot_CheckMonsterCollision) and an arrow's spark (`$2x`, asm:Arrow_CheckArrowOrRodVsMonster)
    /// hit nothing. One that hits is still flying as its frame begins.
    fn spent(&self, after: &HitFrame, slot: u8) -> bool {
        let i = usize::from(slot - SWORD);
        let over = |state: u8| match slot {
            SHOT => state & 1 != 0,
            ARROW => (0x20..0x30).contains(&state),
            _ => false,
        };
        let (b, a) = (self.weapons[i].state, after.weapons[i].state);
        over(b) && (a == 0 || over(a))
    }

    /// Logs the monsters' drops, deaths and boomerang stuns from this frame to `after` (one frame on, the `frame`th),
    /// each with the weapons that touched it on either frame, and the weapon slots that emptied.
    pub fn log(&self, after: &HitFrame, frame: u64, log: &mut FrameLog) {
        for (i, (b, a)) in self.weapons.iter().zip(&after.weapons).enumerate() {
            if b.state != 0 && a.state == 0 {
                log.ended |= 1 << i;
            }
        }
        // A magic shot that ended on this frame (`crate::wand`): its end and the book's fire, if it lit one. One that
        // ended on a monster stopped where `after` holds it (asm:SwordShot_HandleBlocked zeroes its state and keeps its
        // place): its hit is tested there. One stopped at the bound on the frame a swing makes the next (slot `$0E` is
        // updated before `$12`, asm:Mode5Play_UpdateWorld) reads `$80` on both frames, the new one `$10` ahead of Link:
        // an end too, at the place it stood.
        let mut landed = *after;
        let shot = usize::from(SHOT - SWORD);
        let (b, a) = (self.weapons[shot], after.weapons[shot]);
        let replaced = b.state == crate::wand::SHOT_STATE
            && a.state == crate::wand::SHOT_STATE
            && (distance(a.x, b.x) > 3 || distance(a.y, b.y) > 3);
        if b.state == crate::wand::SHOT_STATE && (a.state == 0 || replaced) {
            let place = if replaced { (b.x, b.y) } else { (a.x, a.y) };
            if replaced {
                log.ended |= weapon_bit(SHOT);
            } else {
                landed.weapons[shot].state = crate::wand::SHOT_STATE;
            }
            log.magic_ends.push(MagicEnd { frame, fire: BookFire::lit(self, after, place, frame) });
        }
        // A swing's own shot: the rod's as it comes fully out, over a beam in the slot but not over a magic shot, the
        // sword's into an empty slot (asm:Sword_UpdateSwordOrRod). A magic one blocked at once leaves the slot empty on
        // both frames, and its place in it.
        if log.by_damage {
            let enters = |slot: u8, state: u8| {
                let i = usize::from(slot - SWORD);
                self.weapons[i].state != state && after.weapons[i].state == state
            };
            let magic = enters(ARROW, ROD_SHOOTS) && (b.state != crate::wand::SHOT_STATE || replaced);
            if magic || (enters(SWORD, SWORD_SHOOTS) && b.state == 0 && a.state != 0) {
                log.made = Some(ShotMade { frame, from: after.link, magic, ends: log.magic_ends.len() });
            }
            if magic && b.state != crate::wand::SHOT_STATE && a.state == 0 {
                landed.weapons[shot].state = crate::wand::SHOT_STATE;
                log.magic_ends.push(MagicEnd { frame, fire: BookFire::lit(self, after, (a.x, a.y), frame) });
            }
        }
        let after = &landed;
        for slot in 1..OBJECT_SLOTS {
            let (b, a) = (&self.monsters[slot], &after.monsters[slot]);
            // A dead dummy died already: its death was logged on the frame its slot turned into one.
            if b.kind == 0 || b.metastate != 0 || b.kind == DEAD_DUMMY {
                continue;
            }
            let hp = |m: &Monster| i32::from(m.hp >> 4);
            // Only the sword finds blue Ganon (state 0), by a box of his own (asm:Ganon_CheckCollisions). Its last hit
            // fills his health again, turns him brown and takes the death back on the same frame.
            let blue = log.by_damage && b.kind == GANON && a.kind == GANON && b.state == 0;
            let brown = blue && a.state != 0;
            let splits = matches!(b.kind, crate::enums::enemy::VIRE | crate::enums::enemy::ZOL);
            let (damage, killed, stunned, by_weapon, split) = if a.kind == DEAD_DUMMY {
                // Died into the dead dummy (`$5D`: no kill counted, no drop) on this frame, by the weapons that touched
                // it: a Manhandla hand not the last (asm:Manhandla_CheckCollisions@MakeDeadDummy) and the base with the
                // last one, a Patra eye (asm:Patra_UpdateChild), an Armos (asm:Armos_DrawAndCheckCollisions), a guard
                // fire (asm:FirePrison_Update), the tail a Moldorm or Lanmola loses for the segment hit, moved onto it
                // while the hit one revives (asm:Moldorm_Update, asm:Lanmola_Update).
                // Counting by damage, the health is that segment's.
                let hit = (1..OBJECT_SLOTS).find(|&s| {
                    let (was, is) = (&self.monsters[s], &after.monsters[s]);
                    log.by_damage && WORMS.contains(&b.kind) && s != slot && was.kind == b.kind && (is.x, is.y) == (a.x, a.y)
                });
                (hp(&self.monsters[hit.unwrap_or(slot)]).max(1), true, false, true, false)
            } else if a.kind != b.kind {
                // Emptied or replaced, not killed by a weapon (a kill starts the death sparkle first): the split, a
                // dive, a despawn. Credited as `crate::change` credits it, to no weapon. A Vire or a Zol that goes so
                // split (asm:Vire_Update@SplitUp, asm:Zol_State2Split): its slot freed, its children made; no death.
                (hp(b).max(1), !splits, false, false, splits)
            } else {
                let lost = hp(b) - hp(a);
                let killed = a.metastate >= 0x10;
                // A kill leaves the health byte as it was before the killing hit: the byte's fall is what the frame's
                // other weapon did before it (blade and rod land on one frame).
                let damage = match killed {
                    true if lost <= 0 || log.by_damage => hp(b).max(1),
                    _ if brown => hp(b).max(1),
                    _ => lost.max(0),
                };
                (damage, killed, a.stun > b.stun, true, false)
            };
            if damage == 0 && !killed && !stunned {
                continue;
            }
            let mut weapons = 0;
            let mut followed = false;
            if by_weapon {
                let (mut lands, mut close) = (0, 0);
                for w in SWORD..=ARROW {
                    let touches = |f: &HitFrame| f.touches(w, b) || f.touches(w, a);
                    if (log.by_damage && self.spent(after, w)) || !(touches(self) || touches(after)) {
                        continue;
                    }
                    weapons |= weapon_bit(w);
                    if [self, after].into_iter().any(|f| touches(f) && f.hurts(w, b)) {
                        lands |= weapon_bit(w);
                        close |= if after.touches(w, a) { weapon_bit(w) } else { 0 };
                    }
                }
                // Counting by damage, a weapon that can't hurt it took none of it (a fire standing on Aquamentus), nor
                // one that only came near it.
                if log.by_damage && lands != 0 {
                    weapons = match killed {
                        true if close != 0 => close,
                        true => lands,
                        false => self.dealt(after, lands, close, damage),
                    };
                }
                if blue {
                    weapons = weapon_bit(SWORD);
                }
                followed = killed && weapons == 0 && (after.leaderless() || b.kind == crate::enums::enemy::MANHANDLA);
                // A box missed by a pixel where the monster or Link moves inside the frame (a Like-Like holding him):
                // with nothing else near it, the loss is the swing's that is out.
                if log.by_damage && weapons == 0 && !followed && !OWN_BOXES.contains(&b.kind) {
                    let state = |slot: u8| after.weapons[usize::from(slot - SWORD)].state;
                    if state(ARROW) >= 0x30 {
                        weapons = weapon_bit(ARROW);
                    } else if state(SWORD) != 0 {
                        weapons = weapon_bit(SWORD);
                    }
                }
            }
            // A stun is the boomerang's (asm:Boomerang_CheckMonsterCollision); a timer rising otherwise is no stun.
            let stunned = stunned && weapons & weapon_bit(BOOMERANG) != 0;
            if damage == 0 && !killed && !stunned {
                continue;
            }
            // A bomb's blast (state `$13`) rather than a fire in the same slots ($20 and up).
            let blast = [BOMB_1, BOMB_2].into_iter().any(|w| {
                let i = usize::from(w - SWORD);
                weapons & weapon_bit(w) != 0 && (self.weapons[i].state == 0x13 || after.weapons[i].state == 0x13)
            });
            if log.by_damage && !blast && weapons & FIRE_SLOTS != 0 {
                let middle = crate::wand::middle(a.x, a.y, a.attr);
                log.burns.push(BurnAt { frame, slot: slot as u8, middle });
            }
            let gone = (!by_weapon && !split) || followed;
            let (slot, kind) = (slot as u8, b.kind);
            log.hits.push(FrameHit { frame, slot, kind, damage, killed, stunned, weapons, blast, split, gone });
        }
    }
}

/// A magic shot's end (`crate::wand`): the frame and the fire the book lit where it stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MagicEnd {
    pub frame: u64,
    pub fire: Option<BookFire>,
}

impl MagicEnd {
    /// A drop by `weapons` on `frame` is this shot's or its fire's: the shot's slot up to its end, the fire's from its
    /// lighting.
    pub fn owns(end: Option<&MagicEnd>, weapons: u8, frame: u64) -> bool {
        let shot = end.is_none_or(|e| frame <= e.frame) && weapons & weapon_bit(SHOT) != 0;
        let fire = end.and_then(|e| e.fire).is_some_and(|f| frame >= f.frame && weapons & f.bit != 0);
        shot || fire
    }
}

/// The fire the book lit where a magic shot ended (asm:SwordShot_HandleBlocked): its slot's [`weapon_bit`], its
/// corner and the frame it was lit on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookFire {
    pub bit: u8,
    pub x: u8,
    pub y: u8,
    pub frame: u64,
}

impl BookFire {
    /// The fire lit on `frame` (from `before` to `after`) where a magic shot ended at `place`: a fire slot standing
    /// (`$22`) there that wasn't standing there before (asm:SwordShot_HandleBlocked: Candle_Wield's slot, `$10` first;
    /// a moving candle fire in `$11` moved there when both are busy). None without the book, or with both slots busy
    /// otherwise.
    fn lit(before: &HitFrame, after: &HitFrame, place: (u8, u8), frame: u64) -> Option<BookFire> {
        [BOMB_1, BOMB_2].into_iter().find_map(|slot| {
            let i = usize::from(slot - SWORD);
            let (b, a) = (before.weapons[i], after.weapons[i]);
            let here = a.state == crate::wand::FIRE_STATE && (a.x, a.y) == place;
            let stood = b.state == crate::wand::FIRE_STATE && (b.x, b.y) == (a.x, a.y);
            (here && !stood).then_some(BookFire { bit: weapon_bit(slot), x: a.x, y: a.y, frame })
        })
    }

    /// It still burns in CPU RAM `ram[..0x800]`: its slot stands at its place. A book fire lit later in the same slot ends it in the
    /// ledger ([`FutureCreditLedger::end_shot`]); the frame count is no bound (the fire's timer stops on the item
    /// sub-screen, asm:Nmi_Isr, while the session's frames go on).
    pub fn burns(&self, ram: &[u8]) -> bool {
        let slot = usize::from(self.bit.trailing_zeros() as u8 + SWORD);
        ram[OBJ_STATE + slot] == crate::wand::FIRE_STATE
            && (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) == (self.x, self.y)
    }
}

/// One monster's drop on one frame ([`HitFrame::log`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHit {
    pub frame: u64,
    pub slot: u8,
    /// The monster's type before the frame (a dead dummy's was the monster's).
    pub kind: u8,
    /// HP lost (a death: what it had left, 1 at 0 HP), as `crate::change` observes it.
    pub damage: i32,
    pub killed: bool,
    /// The boomerang stunned it.
    pub stunned: bool,
    /// The weapon slots that touched it ([`weapon_bit`]); 0: no weapon (a slot emptied).
    pub weapons: u8,
    /// A bomb's blast touched it (FableReward82 P3: a blast hit the look-ahead did not predict is still a bomb's, in
    /// the NSU Room's Keese and Manhandla's hands, `env::critic`).
    pub blast: bool,
    /// A Vire or a Zol split on this frame into its Red Keese or Gels (2.0.3.0, the owner, Dec 5: "the split pays
    /// nothing"): no kill, and no hit `crate::change` credits; `damage` is the HP it had left. What was still to land on
    /// it is dropped ([`FutureCreditLedger::discount`]).
    pub split: bool,
    /// No weapon's hit: the slot emptied or took another monster (a despawn, a dive), or it died with its ringleader
    /// ([`HitFrame::leaderless`]) or, Manhandla's base, with the last hand.
    pub gone: bool,
}

/// The drops of the frames of one step, in frame order, the weapon slots that emptied in them, and the magic shots that
/// ended in them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameLog {
    pub hits: Vec<FrameHit>,
    pub ended: u8,
    /// The magic shots that ended, each with the fire the book lit where it stopped ([`MagicEnd`]), in frame order.
    /// Empty but with the wand (`crate::wand`).
    pub magic_ends: Vec<MagicEnd>,
    /// The session counts by damage ([`crate::Session::set_count_by_damage`]): a kill's `damage` is all the health the
    /// monster had left, whichever weapons of the frame took it. Off, one two weapons killed on one frame counts the
    /// fall of its health byte, which misses the last of them. [`FrameLog::clear`] keeps it.
    pub by_damage: bool,
    /// The shot the step's swing made; kept only with `by_damage`.
    pub made: Option<ShotMade>,
    /// The fire hits, each with the monster's middle; kept only with `by_damage` ([`Burn::InReach`]).
    pub burns: Vec<BurnAt>,
}

/// A swing's shot made ([`FrameLog::made`]): on which frame, from where Link stood, and whether it is the magic one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShotMade {
    pub frame: u64,
    pub from: (u8, u8),
    pub magic: bool,
    /// The magic shots that had ended before it ([`FrameLog::magic_ends`]).
    pub ends: usize,
}

/// A fire hit the monster in `slot`, its middle at `middle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BurnAt {
    pub frame: u64,
    pub slot: u8,
    pub middle: (u8, u8),
}

impl FrameLog {
    pub fn clear(&mut self) {
        self.hits.clear();
        self.ended = 0;
        self.magic_ends.clear();
        self.made = None;
        self.burns.clear();
    }

    /// The Vires and Zols that split in these frames ([`FrameHit::split`]): (slot, the HP it had left).
    pub fn splits(&self) -> Vec<(u8, i32)> {
        self.hits.iter().filter(|h| h.split).map(|h| (h.slot, h.damage)).collect()
    }

    /// How the step's own magic shot ended, if it did.
    pub fn own_end(&self) -> Option<MagicEnd> {
        let made = self.made.filter(|m| m.magic)?;
        self.magic_ends.get(made.ends).copied()
    }

    /// The fire the step's own magic shot lit.
    fn own_fire(&self) -> Option<BookFire> {
        self.own_end()?.fire
    }

    /// `h`'s weapons as far as an earlier swing's shot goes: once the step made its own, slot `$0E` holds that one.
    fn earlier(&self, h: &FrameHit) -> u8 {
        if self.made.is_some_and(|m| h.frame >= m.frame) { h.weapons & !weapon_bit(SHOT) } else { h.weapons }
    }

    /// Which burn `h` is of a fire whose shot was made with Link at `from`.
    pub fn burn(&self, h: &FrameHit, from: (u8, u8)) -> Burn {
        match self.burns.iter().find(|b| (b.frame, b.slot) == (h.frame, h.slot)) {
            Some(b) if in_blade_reach(from, b.middle) => Burn::InReach,
            _ => Burn::Away,
        }
    }
}

/// Effects one look-ahead predicted, and how far they landed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prediction {
    /// Unique in the ledger, set when it is recorded ([`FutureCreditLedger::add_prediction`]): the critic's price of
    /// it is kept under this id until it is settled.
    pub id: u64,
    /// The ledger's played frames when it was recorded ([`FutureCreditLedger::played`]).
    pub frame: u64,
    /// (slot, damage) credited and not landed yet, in insertion order.
    pub enemy_hits: Vec<(u8, i32)>,
    pub enemy_stuns: Vec<u8>,
    pub items: Vec<i16>,
    /// The weapon whose look-ahead made it: it is settled when that weapon ends.
    pub weapon: Option<AnimationKind>,
    /// What the firing step was credited (fixed): hits, stuns, and the monsters the hits kill.
    pub credited: Vec<(u8, i32)>,
    pub credited_stuns: Vec<u8>,
    pub kills: Vec<u8>,
    /// Credited slots its own weapon landed on.
    pub landed: Vec<u8>,
    /// A bomb's: (slot, damage) of other weapons' swings on its pending targets, held for the blast.
    pub held: Vec<(u8, i32)>,
    /// A bomb's: targets another weapon killed before its blast reached them.
    pub killed_first: Vec<u8>,
    /// A bomb's: (target, weapon slots) of each pending target a swing (blade, shot, arrow or rod: `SWING_BITS`)
    /// touched before its blast, its hit not a kill (held, consumed by the swing's own prediction, or a split): the
    /// hit flashes the monster and the blast passes it (2.0.5.1, `docs/demo-rewrite.md` §1.2: which swing spoiled it).
    pub swung: Vec<(u8, u8)>,
    /// A bomb's: the shut bomb wall or rock wall it lay in reach of when laid (`crate::bombs::wall_in_reach`).
    pub wall: Option<BombTarget>,
    /// A bomb's: the targets a swing step judged spoiled and the critic charged on it (2.0.6.0,
    /// `docs/bomb-proximity.md` §8: [`FutureCreditLedger::charge`]); a set that only grows.
    pub charged: Vec<u8>,
    /// The wand's (`crate::wand`): a look-ahead of a real magic shot (slot `$0E` held `$80` when it began; the
    /// `AnimationKind::Magic` look-ahead also starts on a candle's standing fire in `$10`, which is no shot), or of the
    /// fire a shot that came and went inside its step lit (`end` is set from the start). Its own drops are the shot's
    /// until it ends and the book's fire's once lit ([`MagicEnd::owns`]); it is settled when the shot has ended and the
    /// fire is out.
    pub rod: bool,
    /// A rod prediction's: its shot's end ([`FrameLog::magic_ends`]), once logged.
    pub end: Option<MagicEnd>,
    /// A swing's own shot or fire, in a ledger that counts by damage: what it was seen to do and what it did.
    pub swing: Option<SwingAccount>,
    /// A bomb's: the part of `held` the step's own swing dealt, in a ledger that counts by damage.
    pub held_swings: Vec<(u8, i32)>,
}

/// Health a swing took from one monster (`units` of `$10`), as `reward.swing_damage` counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwingHit {
    pub slot: u8,
    /// The monster's type as it was hit.
    pub kind: u8,
    pub units: i32,
    pub burn: Burn,
}

/// Whether a [`SwingHit`] is the book's fire burning, and where: a burn flashes the monster, and one the blade could
/// have reached is then closed to the sword for two swings (docs/wand-swing-study.md 5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Burn {
    /// The blade, the rod or the shot.
    No,
    /// A burn on a monster out of the blade's reach.
    Away,
    /// A burn on a monster the blade could have reached, whichever way Link faced, from where he stood when he fired.
    InReach,
}

/// What a swing's shot, or the fire it lit, does after its step ([`Prediction::swing`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SwingAccount {
    /// What one hit of the shot takes: the blade's for a beam, 2 for the magic shot.
    pub unit: i32,
    /// Link's place on the frame the shot was made: the one its burns are judged from ([`Burn`]).
    pub from: (u8, u8),
    /// The played frames of the step that fired it.
    pub frames: u32,
    /// What the look-ahead saw it do, credited to that step.
    pub predicted: Vec<SwingHit>,
    /// What it did.
    pub landed: Vec<SwingHit>,
}

/// A swing's shot and fire over ([`Settlement::swing`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SettledSwing {
    /// Played frames between the pay of the step that fired it and this step's: what a discount runs over.
    pub frames: u64,
    pub predicted: Vec<SwingHit>,
    pub landed: Vec<SwingHit>,
}

/// What the step is to a ledger that counts by damage ([`FutureCreditLedger::count_step`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepSwing {
    /// It swings the sword or the wand.
    pub swings: bool,
    /// The wand swung in it.
    pub wand: bool,
    /// The slots whose monsters can die: what a weapon takes from another body (Gleeok's neck, a severed head) is no
    /// damage.
    pub monsters: Vec<u8>,
    /// Those of them the frame log can't see hit: Gleeok's attached heads, which are no objects.
    pub heads: Vec<u8>,
    /// What one hit of the blade takes.
    pub blade: i32,
}

/// One step's hits split by what pays them, in a ledger that counts by damage (docs/wand-swing-study.md 5.1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SwingCount {
    /// What the step's own swing did in its frames: blade, rod, and a shot or fire that came and went.
    pub landed: Vec<SwingHit>,
    /// Swings held for a bomb ([`Prediction::held`]) whose blast landed, paid now: (slot, units).
    pub released: Vec<(u8, i32)>,
    /// The step's credited hits ([`crate::Change::enemies_hit`]) that another weapon dealt.
    pub others: Vec<(u8, i32)>,
    /// (prediction id, slot) of the monsters an earlier swing's shot or fire killed in the step.
    pub kills: Vec<(u64, u8)>,
}

impl Prediction {
    pub fn is_empty(&self) -> bool {
        self.enemy_hits.is_empty() && self.enemy_stuns.is_empty() && self.items.is_empty()
    }

    pub fn is_bomb(&self) -> bool {
        self.weapon.is_some_and(is_bomb)
    }

    /// A drop by these weapon slots on `frame` is this prediction's own.
    fn owns(&self, weapons: u8, frame: u64) -> bool {
        if self.rod {
            return MagicEnd::owns(self.end.as_ref(), weapons, frame);
        }
        self.weapon.is_some_and(|w| weapon_bits(w) & weapons != 0)
    }

    /// What a drop by these weapon slots on `frame` holds of this swing's account: its shot's units, its fire's (one a
    /// burn), each None when it had no part (or this is no swing's).
    fn swing_parts(&self, weapons: u8, frame: u64) -> (Option<i32>, Option<i32>) {
        let Some(account) = &self.swing else { return (None, None) };
        let burns =
            self.end.and_then(|e| e.fire).is_some_and(|f| frame >= f.frame && weapons & FIRE_SLOTS & f.bit != 0);
        let flies = self.end.is_none_or(|e| frame <= e.frame) && self.weapon.is_some_and(|w| weapon_slot(w) == SHOT);
        let shot = flies && weapons & weapon_bit(SHOT) != 0;
        (shot.then_some(account.unit), burns.then_some(1))
    }

    /// The credit still to land on `slot`.
    pub fn pending(&self, slot: u8) -> i32 {
        self.enemy_hits.iter().find(|(s, _)| *s == slot).map_or(0, |(_, d)| *d)
    }

    /// A swing (`weapons`) touched the pending target `slot` ([`Prediction::swung`]).
    fn touch(&mut self, slot: u8, weapons: u8) {
        if !self.swung.contains(&(slot, weapons)) {
            self.swung.push((slot, weapons));
        }
    }

    fn drop_pending(&mut self, slot: u8) {
        self.enemy_hits.retain(|(s, _)| *s != slot);
    }

    fn take_held(&mut self, slot: u8) -> i32 {
        let held = self.pending_held(slot);
        self.held.retain(|(s, _)| *s != slot);
        held
    }

    fn pending_held(&self, slot: u8) -> i32 {
        self.held.iter().filter(|(s, _)| *s == slot).map(|(_, d)| d).sum()
    }
}

/// A prediction settled: its weapon ended, the room was left, Link died or it expired. What the critic takes back and
/// charges (`env::critic`, `penalty-unlanded-credit`, `penalty-bomb-spoiled`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Settlement {
    pub id: u64,
    pub weapon: Option<AnimationKind>,
    /// What its firing step was credited.
    pub credited: Vec<(u8, i32)>,
    pub credited_stuns: Vec<u8>,
    /// Credited slots its weapon never landed on, and predicted stuns that never happened.
    pub unlanded: Vec<u8>,
    pub unlanded_stuns: Vec<u8>,
    /// A bomb's targets another weapon killed first.
    pub killed_first: Vec<u8>,
    /// Settled because Link left the room (or a maze loop scrolled it in again) or died before its weapon ended:
    /// what it didn't land never will ([`FutureCreditLedger::cut_short`]).
    pub cut_short: bool,
    /// A bomb laid in reach of a shut wall that stands open now ([`Prediction::wall`]).
    pub opened_wall: bool,
    /// A bomb's targets a swing touched while they were pending, with the weapon slots ([`Prediction::swung`]).
    pub swung: Vec<(u8, u8)>,
    /// A bomb's targets swing steps charged as spoiled before it settled ([`Prediction::charged`]).
    pub charged: Vec<u8>,
    /// A swing's shot and fire, in a ledger that counts by damage ([`Prediction::swing`]).
    pub swing: Option<SettledSwing>,
}

/// A bomb's targets a swing step judged spoiled (2.0.6.0, `docs/bomb-proximity.md` §8.2): what the critic charges on
/// that step, ahead of the settlement ([`FutureCreditLedger::charge`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EarlySpoil {
    pub id: u64,
    /// Every target of the prediction charged so far, this step's included.
    pub charged: Vec<u8>,
    /// It lay in reach of a shut wall when laid ([`Prediction::wall`]): the wall's reduced spoil penalty.
    pub wall: bool,
}

impl Settlement {
    pub fn is_bomb(&self) -> bool {
        self.weapon.is_some_and(is_bomb)
    }

    /// Something credited didn't land.
    pub fn any_unlanded(&self) -> bool {
        !self.unlanded.is_empty() || !self.unlanded_stuns.is_empty()
    }

    /// Nothing credited landed.
    pub fn landed_nothing(&self) -> bool {
        self.unlanded.len() == self.credited.len() && self.unlanded_stuns.len() == self.credited_stuns.len()
    }

    /// A bomb whose own predicted hit didn't land on a target that lived through its blast (a swing's flash timer,
    /// a shove out of the blast, a target that went elsewhere): the owner's "bombs missing when they should hit should
    /// be a penalty overall". Not when another weapon killed that target first, nor when it was cut short.
    pub fn spoiled(&self) -> bool {
        self.is_bomb() && !self.cut_short && self.unlanded.iter().any(|s| !self.killed_first.contains(s))
    }

    /// [`Settlement::spoiled`] by a swing (2.0.5.1, `docs/demo-rewrite.md` §1.2): an unlanded target no other weapon
    /// killed first was touched by a swing while it was pending (its hit held, or its split).
    pub fn spoiled_by_swing(&self) -> bool {
        self.spoiled()
            && self.unlanded.iter().any(|s| !self.killed_first.contains(s) && self.swung.iter().any(|&(t, _)| t == *s))
    }
}

/// Subtracts up to `dmg` from `slot` of an insertion-ordered (slot, damage) map; returns what it took.
pub fn take_hit(hits: &mut Vec<(u8, i32)>, slot: u8, dmg: i32) -> i32 {
    let Some(i) = hits.iter().position(|(s, _)| *s == slot) else {
        return 0;
    };
    let taken = dmg.min(hits[i].1).max(0);
    hits[i].1 -= taken;
    if hits[i].1 <= 0 {
        hits.remove(i);
    }
    taken
}

/// Adds `dmg` to `slot` of an insertion-ordered (slot, damage) map.
pub fn add_hit(hits: &mut Vec<(u8, i32)>, slot: u8, dmg: i32) {
    if dmg <= 0 {
        return;
    }
    match hits.iter_mut().find(|(s, _)| *s == slot) {
        Some((_, d)) => *d += dmg,
        None => hits.push((slot, dmg)),
    }
}

fn remove_first<T: PartialEq>(v: &mut Vec<T>, x: &T) -> bool {
    match v.iter().position(|y| y == x) {
        Some(i) => {
            v.remove(i);
            true
        }
        None => false,
    }
}

/// Predicted effects not yet observed, so they aren't rewarded twice, and their settlement.
#[derive(Clone, Debug, Default)]
pub struct FutureCreditLedger {
    predictions: Vec<Prediction>,
    next_id: u64,
    /// Played frames (`Change::frames` of every step in a room): the expiry's clock.
    played: u64,
    /// (slot, type) of monsters a hit brought to 0 HP without killing them (Manhandla's base): their death is
    /// credited nothing.
    zeroed: Vec<(u8, u8)>,
    /// (prediction id, target, weapon slots) of every swing touch on a bomb's pending target in the last
    /// [`FutureCreditLedger::discount`], a repeated one too (`Prediction::swung` keeps each pair once): what
    /// `crate::change::Change::credit.swung` reports (2.0.5.1, FableDemoImpl P2).
    pub touched: Vec<(u64, u8, u8)>,
    /// The session counts by damage ([`FrameLog::by_damage`]): each swing's shot and fire has an account
    /// ([`Prediction::swing`]), and [`FutureCreditLedger::discount`] fills `count`.
    pub by_damage: bool,
    /// A step credits only the health the frame log saw a weapon take ([`crate::Session::set_weapon_hits_only`]).
    pub weapon_hits_only: bool,
    step: StepSwing,
    /// The played frames of the last discounted step.
    step_frames: u32,
    /// The last discounted step's split, with `by_damage`.
    pub count: SwingCount,
}

impl FutureCreditLedger {
    /// Forgets every prediction unsettled (a load: the critic starts over too). Ids keep counting.
    pub fn clear(&mut self) {
        self.predictions.clear();
        self.zeroed.clear();
    }

    pub fn predictions(&self) -> &[Prediction] {
        &self.predictions
    }

    pub fn played(&self) -> u64 {
        self.played
    }

    /// Records a non-empty prediction: its id and its frame are set here, its credit fixed. Returns it as recorded.
    pub fn add_prediction(&mut self, mut prediction: Prediction) -> Option<&Prediction> {
        if prediction.is_empty() && prediction.swing.is_none() {
            return None;
        }
        self.next_id += 1;
        prediction.id = self.next_id;
        prediction.frame = self.played;
        prediction.credited = prediction.enemy_hits.clone();
        prediction.credited_stuns = prediction.enemy_stuns.clone();
        self.predictions.push(prediction);
        self.predictions.last()
    }

    /// What the next [`FutureCreditLedger::discount`]ed step is, for a ledger that counts by damage.
    pub fn count_step(&mut self, step: StepSwing) {
        self.step = step;
    }

    /// `slot` holds the monster of type `kind` a hit brought to 0 HP without killing it.
    pub fn is_zeroed(&self, slot: u8, kind: u8) -> bool {
        self.zeroed.contains(&(slot, kind))
    }

    /// Fire weapon `weapon` ([`AnimationKind::Flame1`], `Flame2`) burns in the slot a magic shot followed here lit: its
    /// burns are that swing's.
    pub fn is_swing_fire(&self, weapon: AnimationKind) -> bool {
        let bit = weapon_bit(weapon_slot(weapon));
        matches!(weapon, AnimationKind::Flame1 | AnimationKind::Flame2)
            && self.predictions.iter().any(|p| p.swing.is_some() && p.end.and_then(|e| e.fire).is_some_and(|f| f.bit == bit))
    }

    /// Follows the monsters at 0 HP from `prev` to `curr` (one step in a room): a monster still alive at 0 HP that
    /// had more is zeroed until its slot holds another or it dies.
    pub fn follow_zeroed(&mut self, prev: &GameView, curr: &GameView) {
        self.zeroed.retain(|&(slot, kind)| curr.enemy_by_index(slot).is_some_and(|e| e.id == kind && !e.is_dying()));
        for e in curr.enemies.iter().filter(|e| e.health == 0 && !e.is_dying()) {
            let hit = prev.enemy_by_index(e.index).is_some_and(|p| p.id == e.id && p.health > 0);
            if hit && !self.is_zeroed(e.index, e.id) {
                self.zeroed.push((e.index, e.id));
            }
        }
    }

    /// One step in a room of `frames` played frames whose drops `log` logged frame by frame (empty: not logged, then
    /// every observed hit is anyone's, as before 2.0.3.0): takes what earlier predictions credited out of the step's
    /// credit (`enemies_hit`, `enemies_stunned`, `items_gained`, the step's observations on entry).
    ///
    /// A drop by a prediction's own weapon lands it (a kill lands it whole) and pays the swings held on that target;
    /// another swing's drop on a pending bomb's target is held off the step's credit; another weapon's kill of it is
    /// the step's, and the bomb's credit for it is left to be taken back. A Vire or a Zol that split ([`FrameHit::split`])
    /// is no target any more: what was still to land on it never will (the split one flies off untested,
    /// asm:Vire_CheckCollisions, and its slot may hold a child next), and the swings held for a bomb there are dropped:
    /// the swing spoiled the bomb. An observed hit the log doesn't account for (Gleeok's heads share one HP byte outside
    /// the object slots) lands any prediction on its slot.
    pub fn discount(
        &mut self,
        frames: u32,
        log: &FrameLog,
        enemies_hit: &mut Vec<(u8, i32)>,
        enemies_stunned: &mut Vec<u8>,
        items_gained: &mut Vec<i16>,
    ) {
        self.played += u64::from(frames);
        self.step_frames = frames;
        let by_damage = self.by_damage;
        let mut count = SwingCount::default();
        // Units of `enemies_hit` that are a swing's, not another weapon's.
        let mut swings: Vec<(u8, i32)> = Vec::new();
        let observed = enemies_hit.clone();
        let mut logged: Vec<(u8, i32)> = Vec::new();
        let mut touched = Vec::new();
        let mut ends = log.magic_ends.iter().peekable();
        for h in log.hits.iter().filter(|h| h.damage > 0 || h.killed) {
            // A magic shot that ended by this frame ended its prediction's shot and lit its fire.
            while let Some(end) = ends.next_if(|e| e.frame <= h.frame) {
                self.end_shot(*end);
            }
            if h.split {
                for p in &mut self.predictions {
                    if p.is_bomb() && !p.owns(h.weapons, h.frame) && h.weapons & SWING_BITS != 0 && p.pending(h.slot) > 0 {
                        p.touch(h.slot, h.weapons);
                        touched.push((p.id, h.slot, h.weapons));
                    }
                    p.drop_pending(h.slot);
                    p.take_held(h.slot);
                    p.held_swings.retain(|&(s, _)| s != h.slot);
                }
                continue;
            }
            add_hit(&mut logged, h.slot, h.damage);
            // A swing's hit on a bomb's pending target, whatever pays it: the monster flashes and the blast passes it.
            if h.weapons & SWING_BITS != 0 && !h.killed {
                for p in self.predictions.iter_mut().filter(|p| p.is_bomb() && !p.owns(h.weapons, h.frame)) {
                    if p.pending(h.slot) > 0 {
                        p.touch(h.slot, h.weapons);
                        touched.push((p.id, h.slot, h.weapons));
                    }
                }
            }
            let mut left = h.damage;
            let (mut own, shares) = if by_damage { self.tally(h, log, &mut count) } else { (0, Vec::new()) };
            let share = |id: u64| shares.iter().filter(|s| s.0 == id).map(|s| s.1).sum::<i32>();
            let mut spare: i32 = shares.iter().map(|s| s.1).sum();
            for p in self.predictions.iter_mut() {
                // A shot replaced by the step's own takes none of the new one's hits.
                let weapons = if p.swing.is_some() { log.earlier(h) } else { h.weapons };
                if !p.owns(weapons, h.frame) {
                    continue;
                }
                let pending = p.pending(h.slot);
                if pending == 0 {
                    continue;
                }
                // An account's weapon dealt its share of the hit; what another prediction's dealt of it is not known.
                let most = if p.swing.is_some() { share(p.id) } else { left };
                if p.swing.is_some() && most == 0 && !h.killed {
                    continue;
                }
                let credit = if h.killed { pending } else { pending.min(most) };
                let dealt = credit.min(most);
                take_hit(&mut p.enemy_hits, h.slot, credit);
                if !p.landed.contains(&h.slot) {
                    p.landed.push(h.slot);
                }
                // Paid at the firing step. The swings held on this target are paid now, less what the firing step
                // was credited beyond what the weapon dealt (the swing took that HP first).
                take_hit(enemies_hit, h.slot, dealt);
                left -= dealt;
                add_hit(enemies_hit, h.slot, p.take_held(h.slot) - (credit - dealt));
                if p.swing.is_some() {
                    spare -= dealt;
                }
                release(p, h.slot, &mut count.released);
            }
            // What an account's weapon did beyond what was still pending is paid at its settlement, not here.
            left -= spare;
            if left <= 0 && spare == 0 && !h.killed {
                add_hit(&mut swings, h.slot, own);
                continue;
            }
            let Some(p) =
                self.predictions.iter_mut().find(|p| p.is_bomb() && !p.owns(h.weapons, h.frame) && p.pending(h.slot) > 0)
            else {
                add_hit(&mut swings, h.slot, own + spare);
                continue;
            };
            if h.killed {
                p.drop_pending(h.slot);
                p.killed_first.push(h.slot);
                add_hit(enemies_hit, h.slot, p.take_held(h.slot));
                release(p, h.slot, &mut count.released);
            } else if h.weapons & SWING_BITS != 0 {
                let held = take_hit(enemies_hit, h.slot, left);
                add_hit(&mut p.held, h.slot, held);
                let ours = held.min(own);
                if ours > 0 {
                    own -= ours;
                    hold(&mut count.landed, h.slot, ours);
                    add_hit(&mut p.held_swings, h.slot, ours);
                }
                let theirs = take_hit(enemies_hit, h.slot, spare);
                if theirs > 0 {
                    add_hit(&mut p.held, h.slot, theirs);
                    add_hit(&mut p.held_swings, h.slot, theirs);
                    let accounts = self.predictions.iter_mut().filter_map(|p| p.swing.as_mut());
                    accounts.fold(theirs, |units, account| hold(&mut account.landed, h.slot, units));
                    spare -= theirs;
                }
            }
            add_hit(&mut swings, h.slot, own + spare);
        }
        self.touched = touched;
        for end in ends {
            self.end_shot(*end);
        }
        for (slot, dmg) in observed {
            let mut left = dmg - logged.iter().find(|(s, _)| *s == slot).map_or(0, |(_, d)| *d);
            let heads = self.step.heads.contains(&slot);
            for p in self.predictions.iter_mut().filter(|p| {
                !by_damage || (heads && (p.swing.is_none() || p.weapon == Some(AnimationKind::Beams)))
            }) {
                if left <= 0 {
                    break;
                }
                let taken = take_hit(&mut p.enemy_hits, slot, left);
                if taken > 0 {
                    take_hit(enemies_hit, slot, taken);
                    left -= taken;
                    if !p.landed.contains(&slot) {
                        p.landed.push(slot);
                    }
                    if let Some(account) = &mut p.swing {
                        account.landed.push(SwingHit { slot, kind: GLEEOK_NECK_HEAD, units: taken, burn: Burn::No });
                    }
                }
            }
            if !by_damage || left <= 0 {
                continue;
            }
            // Gleeok's heads: the blade's damage in its step, a beam's after it (no fire hurts them). Any other loss no
            // frame logged is no weapon's.
            if self.step.heads.contains(&slot) {
                let hit = SwingHit { slot, kind: GLEEOK_NECK_HEAD, units: left, burn: Burn::No };
                if self.step.swings {
                    count.landed.push(hit);
                } else if let Some(account) =
                    self.predictions.iter_mut().filter(|p| p.weapon == Some(AnimationKind::Beams)).find_map(|p| p.swing.as_mut())
                {
                    account.landed.push(hit);
                } else {
                    continue;
                }
            }
            add_hit(&mut swings, slot, left);
        }
        if by_damage {
            count.others.clone_from(enemies_hit);
            for &(slot, units) in swings.iter().chain(&count.released) {
                take_hit(&mut count.others, slot, units);
            }
            self.count = count;
        }
        for pred in &mut self.predictions {
            for slot in pred.enemy_stuns.clone() {
                if remove_first(enemies_stunned, &slot) {
                    remove_first(&mut pred.enemy_stuns, &slot);
                }
            }
            for item in pred.items.clone() {
                if remove_first(items_gained, &item) {
                    remove_first(&mut pred.items, &item);
                }
            }
        }
    }

    /// One logged hit split between the weapons that dealt it, in a ledger that counts by damage, in the order the game
    /// tests them (asm:Collision_CheckMonsterVsWeaponsAndLink): the shot, the fires and bombs, the blade and the rod. An
    /// earlier swing's shot and fire take theirs into its account ([`SwingAccount::landed`]), the step's own swing its
    /// (`count.landed`), a bomb's blast what it deals. Returns the units of the step's own (and of a monster gone by
    /// itself, nobody's), and each account's: (prediction id, units).
    fn tally(&mut self, h: &FrameHit, log: &FrameLog, count: &mut SwingCount) -> (i32, Vec<(u64, i32)>) {
        // A monster that went by itself is nobody's hit, whatever the step: nothing pays it.
        if h.gone {
            return (h.damage, Vec::new());
        }
        if !self.step.monsters.contains(&h.slot) {
            return (0, Vec::new());
        }
        let hit = |units: i32, burn: Burn| SwingHit { slot: h.slot, kind: h.kind, units, burn };
        let mut left = h.damage;
        let mut take = |units: i32| {
            let units = units.min(left);
            left -= units;
            units
        };
        let mut shares: Vec<(u64, i32)> = Vec::new();
        let mut own = 0;
        // The step's own shot flies from the frame it was made; its fire burns in the slot it was lit in.
        let made = log.made.filter(|m| h.frame >= m.frame);
        for fires in [false, true] {
            for p in &mut self.predictions {
                let (shot, fire) = p.swing_parts(log.earlier(h), h.frame);
                let Some(account) = &mut p.swing else { continue };
                let units = take(if fires { fire } else { shot }.unwrap_or(0));
                if units > 0 {
                    account.landed.push(hit(units, if fires { log.burn(h, account.from) } else { Burn::No }));
                    shares.push((p.id, units));
                }
            }
            let Some(made) = made else { continue };
            let touched = if fires {
                log.own_fire().is_some_and(|f| h.frame >= f.frame && h.weapons & f.bit != 0)
            } else {
                h.weapons & weapon_bit(SHOT) != 0
            };
            let units = match (touched, fires, made.magic) {
                (false, ..) => 0,
                (true, true, _) => take(1),
                (true, false, true) => take(MAGIC_UNITS),
                (true, false, false) => take(self.step.blade),
            };
            if units > 0 {
                own += units;
                count.landed.push(hit(units, if fires { log.burn(h, made.from) } else { Burn::No }));
            }
        }
        if h.blast {
            take(BLAST_UNITS);
        }
        let hand = weapon_bit(SWORD) | if self.step.wand { weapon_bit(ARROW) } else { 0 };
        if self.step.swings && (own > 0 || h.weapons & hand != 0) {
            let units = take(i32::MAX);
            if units > 0 {
                own += units;
                count.landed.push(hit(units, Burn::No));
            }
        }
        if h.killed {
            count.kills.extend(shares.iter().map(|&(id, _)| (id, h.slot)));
        }
        (own, shares)
    }

    /// A magic shot ended (`end`): it is the shot of the rod prediction whose shot hasn't ended (one magic shot flies at
    /// a time; a swing whose look-ahead credited nothing has none, but in a ledger that counts by damage), whose drops
    /// are now its fire's.
    fn end_shot(&mut self, end: MagicEnd) {
        // A fire lit in a slot ends the book fire an earlier shot left there: its drops from now on are the new one's.
        if let Some(bit) = end.fire.map(|f| f.bit) {
            for p in self.predictions.iter_mut().filter(|p| p.rod) {
                if let Some(e) = p.end.as_mut()
                    && e.fire.is_some_and(|f| f.bit == bit)
                {
                    e.fire = None;
                }
            }
        }
        if let Some(p) = self.predictions.iter_mut().find(|p| p.rod && p.end.is_none()) {
            p.end = Some(end);
        }
    }

    /// Settles every prediction whose weapon ended (`ended(weapon)`), that expired, or that has nothing left to land
    /// or hold, in `state`'s room. A rod prediction's weapon is its shot and the book's fire it lit
    /// ([`Prediction::rod`]): ended once the shot's end is logged and that fire no longer burns.
    pub fn settle(&mut self, ended: impl Fn(AnimationKind) -> bool, state: &GameView) -> Vec<Settlement> {
        let played = self.played;
        let done = |p: &Prediction| {
            // A rod prediction whose shot is gone with no end logged (frames outside an option are no step's) ended
            // without a fire.
            let weapon_ended = if p.rod {
                match p.end {
                    Some(e) => e.fire.is_none_or(|f| !f.burns(state.ram())),
                    None => state.peek(crate::wand::ADDR_SHOT) != crate::wand::SHOT_STATE,
                }
            } else {
                p.weapon.is_some_and(&ended)
            };
            weapon_ended
                || played.saturating_sub(p.frame) >= PREDICTION_EXPIRY_FRAMES
                || (p.is_empty() && p.held.is_empty() && p.swing.is_none())
        };
        let mut settled = Vec::new();
        let mut i = 0;
        while i < self.predictions.len() {
            if done(&self.predictions[i]) {
                let p = self.predictions.remove(i);
                settled.push(self.settlement(p, state, false));
            } else {
                i += 1;
            }
        }
        settled
    }

    /// Link left `state`'s room (or a maze loop scrolled it in again), or died in it (`state` the step's last, the
    /// episode ends: until Audit79, Dec 5, a credit pending at Link's death stood): every prediction is settled there,
    /// cut short.
    pub fn cut_short(&mut self, state: &GameView) -> Vec<Settlement> {
        self.zeroed.clear();
        let left = std::mem::take(&mut self.predictions);
        left.into_iter().map(|p| self.settlement(p, state, true)).collect()
    }

    /// A swing step judged `targets` of bomb prediction `id` spoiled (2.0.6.0, `docs/bomb-proximity.md` §8.2): they join
    /// its charged set ([`Prediction::charged`]; they stay pending, so a landing after all still lands). What the
    /// critic charges on the step, or None when no target is new (or the prediction is gone).
    pub fn charge(&mut self, id: u64, targets: &[u8]) -> Option<EarlySpoil> {
        let p = self.predictions.iter_mut().find(|p| p.id == id)?;
        let before = p.charged.len();
        for &t in targets {
            if !p.charged.contains(&t) {
                p.charged.push(t);
            }
        }
        (p.charged.len() > before).then(|| EarlySpoil { id, charged: p.charged.clone(), wall: p.wall.is_some() })
    }

    fn settlement(&self, p: Prediction, state: &GameView, cut_short: bool) -> Settlement {
        let unlanded = p.credited.iter().map(|&(s, _)| s).filter(|s| !p.landed.contains(s)).collect();
        // The step that fired it was paid before its own frames were discounted, this step's pay comes before its own.
        let frames = |fired: u32| (self.played - p.frame + u64::from(fired)).saturating_sub(u64::from(self.step_frames));
        Settlement {
            id: p.id,
            weapon: p.weapon,
            unlanded,
            unlanded_stuns: p.enemy_stuns,
            killed_first: p.killed_first,
            swung: p.swung,
            charged: p.charged,
            cut_short,
            opened_wall: p.wall.is_some_and(|w| w.opened(state)),
            credited: p.credited,
            credited_stuns: p.credited_stuns,
            swing: p.swing.map(|a| SettledSwing { frames: frames(a.frames), predicted: a.predicted, landed: a.landed }),
        }
    }
}

/// Bomb `p`'s blast landed on `slot`, or another weapon killed its monster: the swings held on it are paid.
fn release(p: &mut Prediction, slot: u8, released: &mut Vec<(u8, i32)>) {
    for &(_, units) in p.held_swings.iter().filter(|&&(s, _)| s == slot) {
        add_hit(released, slot, units);
    }
    p.held_swings.retain(|&(s, _)| s != slot);
}

/// `units` on `slot` leave a swing's landed hits, the last first: held for a bomb. Returns what was not there.
fn hold(landed: &mut Vec<SwingHit>, slot: u8, mut units: i32) -> i32 {
    for hit in landed.iter_mut().rev().filter(|h| h.slot == slot) {
        let taken = units.min(hit.units);
        hit.units -= taken;
        units -= taken;
    }
    landed.retain(|h| h.units > 0);
    units
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prediction(hits: &[(u8, i32)], stuns: &[u8], items: &[i16]) -> Prediction {
        Prediction {
            enemy_hits: hits.to_vec(),
            enemy_stuns: stuns.to_vec(),
            items: items.to_vec(),
            ..Default::default()
        }
    }

    fn bomb(hits: &[(u8, i32)]) -> Prediction {
        Prediction { weapon: Some(AnimationKind::Bomb1), ..prediction(hits, &[], &[]) }
    }

    fn beam(hits: &[(u8, i32)]) -> Prediction {
        Prediction { weapon: Some(AnimationKind::Beams), ..prediction(hits, &[], &[]) }
    }

    /// (hits, stuns, items) left after discounting the observations of a step of `frames` played frames, unlogged.
    fn discount(
        ledger: &mut FutureCreditLedger,
        frames: u32,
        hits: &[(u8, i32)],
        stuns: &[u8],
        items: &[i16],
    ) -> (Vec<(u8, i32)>, Vec<u8>, Vec<i16>) {
        let (mut h, mut s, mut i) = (hits.to_vec(), stuns.to_vec(), items.to_vec());
        ledger.discount(frames, &FrameLog::default(), &mut h, &mut s, &mut i);
        (h, s, i)
    }

    /// The step's credit after the frames `hits` logged: (slot, damage, killed, weapon slot) a frame each.
    fn logged(ledger: &mut FutureCreditLedger, hits: &[(u8, i32, bool, u8)]) -> Vec<(u8, i32)> {
        let mut log = FrameLog::default();
        let mut observed = Vec::new();
        for (frame, &(slot, damage, killed, weapon)) in hits.iter().enumerate() {
            let weapons = if weapon == 0 { 0 } else { weapon_bit(weapon) };
            let frame = frame as u64;
            let blast = matches!(weapon, BOMB_1 | BOMB_2);
            let (kind, stunned, split, gone) = (0, false, false, false);
            let hit = FrameHit { frame, slot, kind, damage, killed, stunned, weapons, blast, split, gone };
            log.hits.push(hit);
            add_hit(&mut observed, slot, damage);
        }
        ledger.discount(8, &log, &mut observed, &mut Vec::new(), &mut Vec::new());
        observed
    }

    fn settle_all(ledger: &mut FutureCreditLedger) -> Vec<Settlement> {
        let state = GameView::new(
            &[0; tables::RAM_SIZE],
            0,
            false,
            std::sync::Arc::new(crate::game_map::GameMap::builtin()),
        );
        ledger.settle(|_| true, &state)
    }

    #[test]
    fn add_hit_accumulates_per_slot_in_insertion_order() {
        let mut hits = Vec::new();
        add_hit(&mut hits, 3, 1);
        add_hit(&mut hits, 1, 2);
        add_hit(&mut hits, 3, 4);
        add_hit(&mut hits, 5, 0);
        assert_eq!(hits, vec![(3, 5), (1, 2)]);
        assert_eq!(take_hit(&mut hits, 3, 7), 5);
        assert_eq!(hits, vec![(1, 2)]);
    }

    #[test]
    fn empty_predictions_are_not_recorded_and_ids_are_unique() {
        let mut ledger = FutureCreditLedger::default();
        assert!(ledger.add_prediction(prediction(&[], &[], &[])).is_none());
        let a = ledger.add_prediction(prediction(&[], &[2], &[])).unwrap().id;
        ledger.clear();
        let b = ledger.add_prediction(prediction(&[(1, 1)], &[], &[])).unwrap();
        assert!(b.id > a, "a cleared ledger keeps counting");
        assert_eq!(b.credited, vec![(1, 1)]);
    }

    #[test]
    fn predicted_effects_are_not_credited_twice() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(prediction(&[(2, 3)], &[4], &[0x18]));
        // The beam lands later: the observed hit, stun and pickup were credited at the firing step.
        let left = discount(&mut ledger, 20, &[(2, 3), (5, 1)], &[4, 6], &[0x18, 0x22]);
        assert_eq!(left, (vec![(5, 1)], vec![6], vec![0x22]));
        let settled = settle_all(&mut ledger);
        assert!(!settled[0].any_unlanded(), "a fully observed prediction is settled landed");
        // Once settled, the same effects are new again.
        let left = discount(&mut ledger, 10, &[(2, 3)], &[4], &[0x18]);
        assert_eq!(left, (vec![(2, 3)], vec![4], vec![0x18]));
    }

    #[test]
    fn partial_hits_carry_the_remainder_either_way() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(prediction(&[(2, 3)], &[], &[]));
        // Observed less than predicted: nothing new, 2 damage still predicted.
        assert_eq!(discount(&mut ledger, 5, &[(2, 1)], &[], &[]).0, vec![]);
        assert_eq!(ledger.predictions()[0].enemy_hits, vec![(2, 2)]);
        // Observed more than what remains: only the excess is new.
        assert_eq!(discount(&mut ledger, 1, &[(2, 5)], &[], &[]).0, vec![(2, 3)]);
        assert!(ledger.predictions()[0].is_empty());
    }

    #[test]
    fn duplicate_ids_are_matched_one_for_one() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(prediction(&[], &[3], &[0x18]));
        let left = discount(&mut ledger, 1, &[], &[3, 3], &[0x18, 0x18]);
        assert_eq!((left.1, left.2), (vec![3], vec![0x18]));
    }

    #[test]
    fn each_prediction_discounts_its_own_share() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(prediction(&[(1, 1)], &[], &[]));
        ledger.add_prediction(prediction(&[(1, 2)], &[], &[]));
        assert_eq!(discount(&mut ledger, 8, &[(1, 4)], &[], &[]).0, vec![(1, 1)]);
        assert!(ledger.predictions().iter().all(Prediction::is_empty));
    }

    /// 2.0.3.0 (B): the expiry counts played frames only, so a prediction across item sub-screen trips (which no
    /// step's `frames` holds) is still pending when its landing comes, and is not paid twice; past
    /// `PREDICTION_EXPIRY_FRAMES` played frames it is settled, unlanded.
    #[test]
    fn predictions_expire_after_the_played_frames_of_a_look_ahead() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 4)]));
        let state = GameView::new(
            &[0; tables::RAM_SIZE],
            0,
            false,
            std::sync::Arc::new(crate::game_map::GameMap::builtin()),
        );
        // Three steps of 40 played frames, each behind a 124-frame sub-screen trip: 492 frames of the session's
        // clock, 120 played. The bomb is still burning.
        for _ in 0..3 {
            assert_eq!(discount(&mut ledger, 40, &[], &[], &[]).0, vec![]);
            assert!(ledger.settle(|_| false, &state).is_empty());
        }
        // Its blast lands: credited at the firing step, nothing new now.
        assert_eq!(logged(&mut ledger, &[(2, 4, false, BOMB_1)]), vec![]);

        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 4)]));
        discount(&mut ledger, (PREDICTION_EXPIRY_FRAMES - 1) as u32, &[], &[], &[]);
        assert!(ledger.settle(|_| false, &state).is_empty());
        discount(&mut ledger, 1, &[], &[], &[]);
        let settled = ledger.settle(|_| false, &state);
        assert_eq!((settled.len(), settled[0].unlanded.clone()), (1, vec![2]));
        assert!(ledger.predictions().is_empty());
    }

    #[test]
    fn a_finished_weapon_is_settled_with_what_never_landed() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(Prediction { weapon: Some(AnimationKind::Beams), ..prediction(&[(2, 1)], &[4], &[]) });
        assert_eq!(discount(&mut ledger, 10, &[(3, 1)], &[], &[]).0, vec![(3, 1)]);
        assert_eq!(ledger.predictions().len(), 1);
        let settled = settle_all(&mut ledger);
        assert_eq!((settled[0].unlanded.clone(), settled[0].unlanded_stuns.clone()), (vec![2], vec![4]));
        assert!(settled[0].landed_nothing() && !settled[0].spoiled(), "no bomb: no spoil");
        assert_eq!(discount(&mut ledger, 1, &[(2, 1)], &[], &[]).0, vec![(2, 1)]);
    }

    /// 2.0.3.0 (A): only the weapon's own drop lands its prediction; another weapon's hit is the step's own credit.
    #[test]
    fn only_the_own_weapons_drop_lands_a_prediction() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(beam(&[(2, 1)]));
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SWORD)]), vec![(2, 1)], "the sword's hit is paid");
        assert_eq!(ledger.predictions()[0].enemy_hits, vec![(2, 1)], "the shot's is still to land");
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SHOT)]), vec![]);
        assert!(!settle_all(&mut ledger)[0].any_unlanded());
    }

    /// 2.0.3.0 (D), Bombs68's 5x24 seed 574: a swing lands on the bomb's target 8 frames before the blast and its
    /// flash lets the blast pass: the swing is held, then dropped; the bomb is spoiled.
    #[test]
    fn a_swing_that_spoils_the_bomb_is_held_and_dropped() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 4)]));
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SWORD)]), vec![], "held for the blast");
        assert_eq!(ledger.predictions()[0].held, vec![(2, 1)]);
        let s = settle_all(&mut ledger).remove(0);
        assert!(s.spoiled() && s.landed_nothing() && s.killed_first.is_empty());
        assert!(s.spoiled_by_swing() && s.swung == vec![(2, weapon_bit(SWORD))], "{s:?}");
    }

    /// 2.0.5.1 (FableDemoDesign P1): a beam whose own prediction pays its hit on a bomb's target still touches it (the
    /// flash lets the blast pass): the bomb is spoiled by a swing, though nothing was held.
    #[test]
    fn a_beam_paid_by_its_own_prediction_still_spoils_the_bomb() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(5, 4)]));
        ledger.add_prediction(beam(&[(5, 1)]));
        logged(&mut ledger, &[(5, 1, false, SHOT)]);
        assert!(ledger.predictions()[0].held.is_empty(), "the beam's own prediction took the hit");
        assert_eq!(ledger.predictions()[0].swung, vec![(5, weapon_bit(SHOT))]);
        let s = settle_all(&mut ledger).into_iter().find(Settlement::is_bomb).unwrap();
        assert!(s.spoiled_by_swing(), "{s:?}");
    }

    /// Two bombs pending on one monster: one blade hit touches both.
    #[test]
    fn a_blade_hit_touches_every_bomb_pending_on_its_target() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(3, 4)]));
        ledger.add_prediction(Prediction { weapon: Some(AnimationKind::Bomb2), ..prediction(&[(3, 2)], &[], &[]) });
        logged(&mut ledger, &[(3, 1, false, SWORD)]);
        assert!(ledger.predictions().iter().all(|p| p.swung == vec![(3, weapon_bit(SWORD))]));
        let id = ledger.predictions()[0].id;
        assert!(ledger.touched.contains(&(id, 3, weapon_bit(SWORD))), "{:?}", ledger.touched);
        // A second hit of the same blade on the same target is a touch of its step too (FableDemoImpl P2).
        logged(&mut ledger, &[(3, 1, false, SWORD)]);
        assert!(ledger.touched.contains(&(id, 3, weapon_bit(SWORD))), "{:?}", ledger.touched);
        assert!(ledger.predictions().iter().all(|p| p.swung.len() == 1), "the pair kept once");
        // A bomb's own blast is no swing, and a kill is no touch (it is `killed_first`).
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(3, 4)]));
        logged(&mut ledger, &[(3, 4, true, SWORD)]);
        let s = settle_all(&mut ledger).remove(0);
        assert!(!s.spoiled() && !s.spoiled_by_swing() && s.killed_first == vec![3], "{s:?}");
    }

    /// The same swing early enough that the blast lands after the flash: the swing is paid when the bomb lands.
    #[test]
    fn a_swing_before_a_landed_blast_is_paid_when_it_lands() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 4)]));
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SWORD)]), vec![]);
        assert_eq!(logged(&mut ledger, &[(2, 4, false, BOMB_1)]), vec![(2, 1)], "the swing's own hit, paid now");
        let s = settle_all(&mut ledger).remove(0);
        assert!(!s.any_unlanded() && !s.spoiled());

        // The blast kills a target the swing had taken 1 of 2 HP from: the bomb was credited 2, dealt 1; the swing's
        // hit is inside what the bomb was paid.
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 2)]));
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SWORD)]), vec![]);
        assert_eq!(logged(&mut ledger, &[(2, 1, true, BOMB_1)]), vec![]);
    }

    /// A target the sword kills before the blast: the kill is the sword's step, the bomb's credit is unlanded but no
    /// spoil.
    #[test]
    fn a_target_killed_first_pays_the_killer_and_spares_the_bomb_the_penalty() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 2)]));
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SWORD)]), vec![]);
        assert_eq!(logged(&mut ledger, &[(2, 1, true, SWORD)]), vec![(2, 2)], "the kill and the held swing");
        let s = settle_all(&mut ledger).remove(0);
        assert_eq!((s.unlanded.clone(), s.killed_first.clone()), (vec![2], vec![2]));
        assert!(!s.spoiled());
    }

    /// 2.0.3.0 (the owner, Dec 5; Fix81's 4x31 replays: SWORD on a bombed Vire, its split before the blast): the swing
    /// that splits a pending bomb's Vire spoiled the bomb. The split is no kill: the swing held for the blast is
    /// dropped, the bomb's credit there can't land any more (not even on a Keese that takes the slot), and it is spoiled.
    #[test]
    fn a_swing_that_splits_the_bombs_vire_spoils_the_bomb() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 4)]));
        assert_eq!(logged(&mut ledger, &[(2, 1, false, SWORD)]), vec![], "held for the blast");
        let mut log = FrameLog::default();
        let split = FrameHit { slot: 2, weapons: 0, split: true, ..hit(9, 3, SWORD) };
        log.hits.push(split);
        let mut hits = Vec::new();
        ledger.discount(8, &log, &mut hits, &mut Vec::new(), &mut Vec::new());
        assert_eq!(hits, vec![], "the split pays nothing, the held swing is dropped");
        assert_eq!(logged(&mut ledger, &[(2, 1, true, BOMB_1)]), vec![(2, 1)], "a Keese in the slot is no landing");
        let s = settle_all(&mut ledger).remove(0);
        assert_eq!((s.unlanded.clone(), s.killed_first.clone()), (vec![2], vec![]));
        assert!(s.spoiled());
    }

    /// A drop no weapon made (the recorder's split clears the big Digdogger) lands nothing and is not held.
    #[test]
    fn a_drop_by_no_weapon_lands_nothing() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(1, 4)]));
        assert_eq!(logged(&mut ledger, &[(1, 15, true, 0)]), vec![(1, 15)]);
        assert_eq!(ledger.predictions()[0].killed_first, vec![1]);
    }

    #[test]
    fn leaving_the_room_settles_everything() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(bomb(&[(2, 4)]));
        let state = GameView::new(
            &[0; tables::RAM_SIZE],
            0,
            false,
            std::sync::Arc::new(crate::game_map::GameMap::builtin()),
        );
        let s = ledger.cut_short(&state).remove(0);
        assert!(s.cut_short && s.landed_nothing() && !s.spoiled());
        assert!(ledger.predictions().is_empty());
    }

    /// Audit79's 3x4d (route-po seed 5, visit 2, frame 10057): a blast kills hands 1, 2 and 4 in one frame; 2 and 4
    /// turn into the dead dummy (asm:Manhandla_CheckCollisions@MakeDeadDummy), 1 keeps `$3C` (the last living hand),
    /// the base at 0 HP turns into the dead dummy with it. Every death is the blast's (until then 2, 4 and the base
    /// were "emptied by no weapon"); a dead dummy's sparkle on the next frames is no second death, nor is a Moldorm
    /// tail's (asm:Moldorm_Update: `$5D` at metastate 0, then `$10`).
    #[test]
    fn a_death_into_the_dead_dummy_is_the_weapons_kill() {
        use crate::enums::enemy::MANHANDLA;
        let mut ram = [0u8; 0x800];
        for slot in 1..=5 {
            ram[tables::OBJ_ID.0 + slot] = MANHANDLA;
            ram[tables::OBJ_HEALTH.0 + slot] = if slot == 5 { 0 } else { 0x40 };
            (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (100, 100);
        }
        ram[tables::OBJ_ID.0 + 3] = 0; // hand 3 died earlier
        let bomb = usize::from(BOMB_1);
        (ram[OBJ_STATE + bomb], ram[tables::OBJ_POS_X.0 + bomb], ram[tables::OBJ_POS_Y.0 + bomb]) = (0x13, 100, 100);
        let mut blast = ram;
        for slot in [1, 2, 4] {
            blast[tables::OBJ_HEALTH.0 + slot] = 0;
            blast[tables::OBJ_SPAWN_STATE.0 + slot] = 0x10;
        }
        for slot in [2, 4, 5] {
            blast[tables::OBJ_ID.0 + slot] = DEAD_DUMMY;
        }
        blast[tables::OBJ_SPAWN_STATE.0 + 5] = 0x10;
        let mut log = FrameLog::default();
        HitFrame::read(&ram).log(&HitFrame::read(&blast), 9, &mut log);
        let kill = |slot: u8, kind: u8, damage: i32| FrameHit {
            frame: 9,
            slot,
            kind,
            damage,
            killed: true,
            stunned: false,
            blast: true,
            weapons: weapon_bit(BOMB_1),
            split: false,
            gone: false,
        };
        let hand = |slot: u8, damage: i32| kill(slot, MANHANDLA, damage);
        assert_eq!(log.hits, vec![hand(1, 4), hand(2, 4), hand(4, 4), hand(5, 1)]);
        let mut sparkle = blast;
        for slot in [1, 2, 4, 5] {
            sparkle[tables::OBJ_SPAWN_STATE.0 + slot] = 0x11;
        }
        let mut log = FrameLog::default();
        HitFrame::read(&blast).log(&HitFrame::read(&sparkle), 10, &mut log);
        assert_eq!(log.hits, vec![]);

        // A Moldorm's tail (slot 1) takes the death of the segment hit, at its place: one kill, the blast's.
        let mut worm = [0u8; 0x800];
        worm[tables::OBJ_ID.0 + 1] = 0x41;
        worm[tables::OBJ_HEALTH.0 + 1] = 0x20;
        (worm[OBJ_STATE + bomb], worm[tables::OBJ_POS_X.0 + bomb], worm[tables::OBJ_POS_Y.0 + bomb]) = (0x13, 100, 100);
        let mut tail = worm;
        tail[tables::OBJ_ID.0 + 1] = DEAD_DUMMY;
        (tail[tables::OBJ_POS_X.0 + 1], tail[tables::OBJ_POS_Y.0 + 1]) = (100, 100);
        let mut sparkle = tail;
        sparkle[tables::OBJ_SPAWN_STATE.0 + 1] = 0x10;
        let mut log = FrameLog::default();
        HitFrame::read(&worm).log(&HitFrame::read(&tail), 9, &mut log);
        HitFrame::read(&tail).log(&HitFrame::read(&sparkle), 10, &mut log);
        assert_eq!(log.hits, vec![kill(1, 0x41, 2)]);
    }

    /// The asm's tests: a blast `$18` from the bomb's middle only in state `$13`; a thin shot from Link's facing.
    #[test]
    fn frame_hits_name_the_weapons_that_touched_the_monster() {
        let mut ram = [0u8; 0x800];
        let slot = 3;
        ram[tables::OBJ_ID.0 + slot] = crate::enums::enemy::STALFOS;
        ram[tables::OBJ_HEALTH.0 + slot] = 0x40;
        (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (100, 100);
        // A bomb 0x17 px off on both axes, in its blast; a shot far away.
        let bomb = usize::from(BOMB_1);
        (ram[OBJ_STATE + bomb], ram[tables::OBJ_POS_X.0 + bomb], ram[tables::OBJ_POS_Y.0 + bomb]) = (0x13, 123, 77);
        let shot = usize::from(SHOT);
        (ram[OBJ_STATE + shot], ram[tables::OBJ_POS_X.0 + shot], ram[tables::OBJ_POS_Y.0 + shot]) = (0x10, 10, 10);
        let before = HitFrame::read(&ram);
        let mut hurt = ram;
        hurt[tables::OBJ_HEALTH.0 + slot] = 0;
        hurt[tables::OBJ_SPAWN_STATE.0 + slot] = 0x10;
        let mut log = FrameLog::default();
        before.log(&HitFrame::read(&hurt), 7, &mut log);
        assert_eq!(
            log.hits,
            vec![FrameHit {
                frame: 7,
                slot: slot as u8,
                kind: crate::enums::enemy::STALFOS,
                damage: 4,
                killed: true,
                stunned: false,
                weapons: weapon_bit(BOMB_1),
                blast: true,
                split: false,
                gone: false
            }]
        );
        // A fuse (state $12) or a bomb 0x18 off touches nothing.
        for (state, x) in [(0x12, 123), (0x13, 124)] {
            let mut r = ram;
            (r[OBJ_STATE + bomb], r[tables::OBJ_POS_X.0 + bomb]) = (state, x);
            let mut h = hurt;
            (h[OBJ_STATE + bomb], h[tables::OBJ_POS_X.0 + bomb]) = (state, x);
            let mut log = FrameLog::default();
            HitFrame::read(&r).log(&HitFrame::read(&h), 7, &mut log);
            assert_eq!(log.hits[0].weapons, 0, "state {state:#x} x {x}");
        }
        // The shot ends (its slot empties): logged as ended.
        let mut gone = hurt;
        gone[OBJ_STATE + shot] = 0;
        let mut log = FrameLog::default();
        before.log(&HitFrame::read(&gone), 7, &mut log);
        assert_eq!(log.ended, weapon_bit(SHOT));
    }

    /// A Stalfos in slot 3 at (100, 100), a magic shot flying beside it, the fire slots as given: (state, x, y).
    fn wand_ram(shot: (u8, u8, u8), fires: [(u8, u8, u8); 2]) -> [u8; 0x800] {
        let mut ram = [0u8; 0x800];
        ram[tables::OBJ_ID.0 + 3] = crate::enums::enemy::STALFOS;
        ram[tables::OBJ_HEALTH.0 + 3] = 0x20;
        (ram[tables::OBJ_POS_X.0 + 3], ram[tables::OBJ_POS_Y.0 + 3]) = (100, 100);
        for (slot, (state, x, y)) in [(SHOT, shot), (BOMB_1, fires[0]), (BOMB_2, fires[1])] {
            let slot = usize::from(slot);
            (ram[OBJ_STATE + slot], ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (state, x, y);
        }
        ram
    }

    /// asm:SwordShot_HandleBlocked: a magic shot's end is logged, with the fire standing at its place if the book lit
    /// one ($10 first, else $11); a fire standing there before, or a sword shot's end, is none. A shot stopped at the
    /// bound on the frame the next swing makes a new one (both frames `$80`, the place jumps) ends there too.
    #[test]
    fn a_magic_shots_end_and_the_book_fire_are_logged() {
        const NONE: (u8, u8, u8) = (0, 0, 0);
        let fire = |bit, x, y| Some(BookFire { bit: weapon_bit(bit), x, y, frame: 9 });
        let flying = wand_ram((0x80, 90, 98), [NONE, NONE]);
        let lit = wand_ram((0, 92, 98), [(0x22, 92, 98), NONE]);
        let mut log = FrameLog::default();
        HitFrame::read(&flying).log(&HitFrame::read(&lit), 9, &mut log);
        assert_eq!(log.magic_ends, vec![MagicEnd { frame: 9, fire: fire(BOMB_1, 92, 98) }]);
        assert_eq!(log.ended, weapon_bit(SHOT));
        // A bomb in $10: the fire takes $11.
        let bombed = wand_ram((0x80, 90, 98), [(0x12, 40, 40), NONE]);
        let lit = wand_ram((0, 92, 98), [(0x12, 40, 40), (0x22, 92, 98)]);
        let mut log = FrameLog::default();
        HitFrame::read(&bombed).log(&HitFrame::read(&lit), 9, &mut log);
        assert_eq!(log.magic_ends, vec![MagicEnd { frame: 9, fire: fire(BOMB_2, 92, 98) }]);
        // No book: the end, no fire.
        let mut log = FrameLog::default();
        HitFrame::read(&flying).log(&HitFrame::read(&wand_ram((0, 92, 98), [NONE, NONE])), 9, &mut log);
        assert_eq!(log.magic_ends, vec![MagicEnd { frame: 9, fire: None }]);
        // A sword shot that ends where a candle fire stands: no magic end.
        let beam = wand_ram((0x10, 90, 98), [(0x22, 92, 98), NONE]);
        let mut log = FrameLog::default();
        HitFrame::read(&beam).log(&HitFrame::read(&wand_ram((0x11, 92, 98), [(0x22, 92, 98), NONE])), 9, &mut log);
        assert!(log.magic_ends.is_empty());
        // Still flying (2-3 pixels on): nothing.
        let mut log = FrameLog::default();
        HitFrame::read(&flying).log(&HitFrame::read(&wand_ram((0x80, 93, 98), [NONE, NONE])), 9, &mut log);
        assert!(log.magic_ends.is_empty() && log.ended == 0);
        // Stopped at the bound (it stood at 90) as the next swing made a new one at 140: an end at 90, the slot ended.
        let mut log = FrameLog::default();
        let restarted = wand_ram((0x80, 140, 98), [(0x22, 90, 98), NONE]);
        HitFrame::read(&flying).log(&HitFrame::read(&restarted), 9, &mut log);
        assert_eq!(log.magic_ends, vec![MagicEnd { frame: 9, fire: fire(BOMB_1, 90, 98) }]);
        assert_eq!(log.ended, weapon_bit(SHOT));
    }

    /// The shot's hit on the frame it ends is tested where it stopped: the slot is zeroed, its place kept.
    #[test]
    fn a_magic_shot_that_ends_on_its_hit_is_the_hits_weapon() {
        // The shot's point (X + 8, Y + 6), Link facing right (0), 0x0B off the Stalfos's middle (108, 108) after it
        // moved, 0x0E before.
        let before = wand_ram((0x80, 86, 102), [(0, 0, 0); 2]);
        let mut after = wand_ram((0, 89, 102), [(0, 0, 0); 2]);
        after[tables::OBJ_HEALTH.0 + 3] = 0;
        after[tables::OBJ_SPAWN_STATE.0 + 3] = 0x10;
        let mut log = FrameLog::default();
        HitFrame::read(&before).log(&HitFrame::read(&after), 5, &mut log);
        assert_eq!(log.hits[0].weapons, weapon_bit(SHOT));
    }

    fn rod(hits: &[(u8, i32)]) -> Prediction {
        Prediction { weapon: Some(AnimationKind::Magic), rod: true, ..prediction(hits, &[], &[]) }
    }

    fn hit(frame: u64, damage: i32, weapon: u8) -> FrameHit {
        let weapons = weapon_bit(weapon);
        let (killed, stunned, blast, split, gone) = (false, false, false, false, false);
        FrameHit { frame, slot: 3, kind: 6, damage, killed, stunned, weapons, blast, split, gone }
    }

    /// A rod prediction owns its shot's drops up to the shot's end, then those of the fire the book lit, in whichever
    /// slot: a candle fire's drop in `$10` is not its own, nor a sword shot's after its end (the look-ahead of
    /// `AnimationKind::Magic` without a shot still owns `$0E` and `$10`, as before).
    #[test]
    fn a_rod_prediction_owns_its_shot_and_then_its_fire() {
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(rod(&[(3, 4)]));
        // A candle fire's drop in $10 before the book's fire is lit: not the rod's.
        assert_eq!(logged(&mut ledger, &[(3, 1, false, BOMB_1)]), vec![(3, 1)]);
        // The shot's hit on its end frame (5) is its own; the book's fire in $11 lit then lands the next; a sword
        // shot's drop after the end is not the rod's.
        let fire = BookFire { bit: weapon_bit(BOMB_2), x: 92, y: 98, frame: 5 };
        let mut log = FrameLog { magic_ends: vec![MagicEnd { frame: 5, fire: Some(fire) }], ..FrameLog::default() };
        log.hits.extend([hit(5, 2, SHOT), hit(30, 1, BOMB_2), hit(40, 1, SHOT)]);
        let mut observed = vec![(3, 4)];
        ledger.discount(8, &log, &mut observed, &mut Vec::new(), &mut Vec::new());
        assert_eq!(observed, vec![(3, 1)]);
        assert_eq!(ledger.predictions()[0].end, Some(MagicEnd { frame: 5, fire: Some(fire) }));
        assert_eq!(ledger.predictions()[0].enemy_hits, vec![(3, 1)]);
        // A Magic prediction of no shot (a candle's standing fire in $10) owns $10's drops, not $11's.
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(Prediction { weapon: Some(AnimationKind::Magic), ..prediction(&[(3, 2)], &[], &[]) });
        assert_eq!(logged(&mut ledger, &[(3, 1, false, BOMB_2)]), vec![(3, 1)]);
        assert_eq!(logged(&mut ledger, &[(3, 1, false, BOMB_1)]), vec![]);
    }

    /// A rod prediction is settled once its shot's end is logged and the book's fire, if lit, is out (its slot no
    /// longer stands there, or a later shot's fire was lit in that slot), not on the Magic slot's state; with its shot
    /// gone and no end logged, as ended without a fire.
    #[test]
    fn a_rod_prediction_is_settled_when_its_fire_is_out() {
        let map = std::sync::Arc::new(crate::game_map::GameMap::builtin());
        let view = |shot: u8, fire: (u8, u8, u8)| {
            let mut ram = [0u8; tables::RAM_SIZE];
            ram[..0x800].copy_from_slice(&wand_ram((shot, 92, 98), [(0, 0, 0), fire]));
            GameView::new(&ram, 0, false, map.clone())
        };
        let fire = BookFire { bit: weapon_bit(BOMB_2), x: 92, y: 98, frame: 4 };
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(rod(&[(3, 1)]));
        // The shot flies: Magic's end is no settlement.
        assert!(ledger.settle(|_| true, &view(0x80, (0, 0, 0))).is_empty());
        let log = FrameLog { magic_ends: vec![MagicEnd { frame: 4, fire: Some(fire) }], ..FrameLog::default() };
        ledger.discount(8, &log, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        // Ended, the fire burns: pending, however long (its timer stops on the item sub-screen).
        assert!(ledger.settle(|_| true, &view(0, (0x22, 92, 98))).is_empty());
        // Burnt out: settled, the fire's hit unlanded.
        let settled = ledger.settle(|_| false, &view(0, (0, 92, 98)));
        assert_eq!((settled.len(), settled[0].unlanded.clone()), (1, vec![3]));
        // A later shot's fire lit in the same slot (at the same place) ends the first's.
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(rod(&[(3, 1)]));
        ledger.discount(8, &log, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        ledger.add_prediction(rod(&[(3, 1)]));
        let relit = BookFire { frame: 200, ..fire };
        let log = FrameLog { magic_ends: vec![MagicEnd { frame: 200, fire: Some(relit) }], ..FrameLog::default() };
        ledger.discount(8, &log, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        let settled = ledger.settle(|_| false, &view(0, (0x22, 92, 98)));
        assert_eq!(settled.len(), 1, "the first, its fire out; the second's burns");
        assert_eq!(ledger.predictions()[0].end.and_then(|e| e.fire), Some(relit));
        // Ended without a fire: settled at once; gone with no end logged: the same.
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(rod(&[(3, 1)]));
        let log = FrameLog { magic_ends: vec![MagicEnd { frame: 4, fire: None }], ..FrameLog::default() };
        ledger.discount(8, &log, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        assert_eq!(ledger.settle(|_| false, &view(0, (0, 0, 0))).len(), 1);
        let mut ledger = FutureCreditLedger::default();
        ledger.add_prediction(rod(&[(3, 1)]));
        assert_eq!(ledger.settle(|_| false, &view(0, (0, 0, 0))).len(), 1);
    }

    fn on(slot: u8, h: FrameHit) -> FrameHit {
        FrameHit { slot, ..h }
    }

    /// One step of a ledger that counts by damage, slots 2 and 3 its monsters: the step's own hits, the released and
    /// the others'. `unlogged`: losses the step's end shows and no frame does.
    #[allow(clippy::type_complexity)]
    fn split_step(
        ledger: &mut FutureCreditLedger,
        step: StepSwing,
        hits: &[FrameHit],
        unlogged: &[(u8, i32)],
    ) -> (Vec<(u8, i32)>, Vec<(u8, i32)>, Vec<(u8, i32)>) {
        let mut credited: Vec<(u8, i32)> = unlogged.to_vec();
        for h in hits.iter().filter(|h| !h.split) {
            add_hit(&mut credited, h.slot, h.damage);
        }
        ledger.count_step(StepSwing { monsters: vec![2, 3], ..step });
        let log = FrameLog { hits: hits.to_vec(), by_damage: true, ..FrameLog::default() };
        ledger.discount(16, &log, &mut credited, &mut Vec::new(), &mut Vec::new());
        let count = std::mem::take(&mut ledger.count);
        (count.landed.iter().map(|h| (h.slot, h.units)).collect(), count.released, count.others)
    }

    fn by_damage(predictions: Vec<Prediction>) -> FutureCreditLedger {
        let mut ledger = FutureCreditLedger { by_damage: true, ..FutureCreditLedger::default() };
        for p in predictions {
            ledger.add_prediction(p);
        }
        ledger
    }

    /// A swing's shot out: a beam that takes 4, or a magic shot that takes 2.
    fn account(p: Prediction) -> Prediction {
        let unit = if p.rod { 2 } else { 4 };
        Prediction { swing: Some(SwingAccount { unit, ..SwingAccount::default() }), ..p }
    }

    fn account_landed(ledger: &FutureCreditLedger, i: usize) -> Vec<(u8, i32)> {
        ledger.predictions()[i].swing.as_ref().unwrap().landed.iter().map(|h| (h.slot, h.units)).collect()
    }

    /// Counting by damage, a monster that goes by itself is nobody's hit, on a swing's step and on any other, logged or
    /// only seen at the step's end: nothing is left for another weapon's pay. A bomb Dodongo swallowed touches nothing
    /// either, and is another weapon's.
    #[test]
    fn a_loss_by_no_weapon_is_nobodys_on_any_step() {
        let swallowed = FrameHit { weapons: 0, ..hit(12, 3, SWORD) };
        let gone = FrameHit { gone: true, killed: true, ..swallowed };
        for swings in [false, true] {
            let step = StepSwing { swings, ..StepSwing::default() };
            let none = (vec![], vec![], vec![]);
            assert_eq!(split_step(&mut by_damage(vec![]), step.clone(), &[gone], &[]), none, "logged, swings {swings}");
            assert_eq!(split_step(&mut by_damage(vec![]), step.clone(), &[], &[(3, 2)]), none, "unlogged, swings {swings}");
            assert_eq!(split_step(&mut by_damage(vec![]), step, &[swallowed], &[]), (vec![], vec![], vec![(3, 3)]));
        }
    }

    /// Damage to Gleeok's heads that no frame logs is a beam's on a step without a swing, never a magic shot's, which
    /// can't hurt them.
    #[test]
    fn gleeoks_heads_are_the_beams() {
        let magic = account(rod(&[]));
        let mut ledger = by_damage(vec![magic, account(beam(&[]))]);
        let step = StepSwing { heads: vec![3], ..StepSwing::default() };
        assert_eq!(split_step(&mut ledger, step, &[], &[(3, 4)]), (vec![], vec![], vec![]));
        assert_eq!((account_landed(&ledger, 0), account_landed(&ledger, 1)), (vec![], vec![(3, 4)]));
    }

    /// The weapons that touch a monster on one frame share its loss in the order the game tests them: a new shot's 2
    /// before the burn of the fire an older swing left standing there, the burn before the blade.
    #[test]
    fn an_older_fire_takes_nothing_of_a_shots_hit() {
        let burning = || {
            let fire = BookFire { bit: weapon_bit(BOMB_1), x: 0, y: 0, frame: 1 };
            Prediction { end: Some(MagicEnd { frame: 1, fire: Some(fire) }), ..account(rod(&[])) }
        };
        let both = |weapon: u8, damage: i32| {
            let h = hit(4, damage, weapon);
            FrameHit { weapons: h.weapons | weapon_bit(BOMB_1), ..h }
        };
        let mut ledger = by_damage(vec![burning(), account(rod(&[(3, 2)]))]);
        assert_eq!(split_step(&mut ledger, StepSwing::default(), &[both(SHOT, 2)], &[]), (vec![], vec![], vec![]));
        assert_eq!((account_landed(&ledger, 0), account_landed(&ledger, 1)), (vec![], vec![(3, 2)]));
        let mut ledger = by_damage(vec![burning()]);
        let step = StepSwing { swings: true, blade: 4, ..StepSwing::default() };
        assert_eq!(split_step(&mut ledger, step, &[both(SWORD, 5)], &[]), (vec![(3, 4)], vec![], vec![]));
        assert_eq!(account_landed(&ledger, 0), vec![(3, 1)]);
    }

    /// A shot's hit nobody foresaw on a live bomb's pending target is held for the blast as the blade's is, and handed
    /// back when it lands.
    #[test]
    fn a_shots_unforeseen_hit_on_a_bombs_target_is_held() {
        let mut ledger = by_damage(vec![bomb(&[(3, 4)]), account(beam(&[]))]);
        assert_eq!(split_step(&mut ledger, StepSwing::default(), &[hit(4, 4, SHOT)], &[]), (vec![], vec![], vec![]));
        assert_eq!(account_landed(&ledger, 1), vec![], "held");
        let blast = FrameHit { blast: true, ..hit(20, 4, BOMB_1) };
        assert_eq!(split_step(&mut ledger, StepSwing::default(), &[blast], &[]), (vec![], vec![(3, 4)], vec![]));
    }

    /// A Lanmola's or a Moldorm's tail dies for the segment that was hit and is moved onto it (asm:Lanmola_Update):
    /// counting by damage the kill takes the hit segment's health, not the tail's.
    #[test]
    fn a_worms_kill_takes_the_hit_segments_health() {
        for kind in [0x3A, crate::enums::enemy::MOLDORM] {
            let mut ram = [0u8; 0x800];
            for (slot, hp, x) in [(1, 0x20, 60), (3, 0x10, 100)] {
                ram[tables::OBJ_ID.0 + slot] = kind;
                ram[tables::OBJ_HEALTH.0 + slot] = hp;
                (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (x, 100);
            }
            let mut after = ram;
            (after[tables::OBJ_ID.0 + 1], after[tables::OBJ_POS_X.0 + 1]) = (DEAD_DUMMY, 100);
            after[tables::OBJ_HEALTH.0 + 3] = 0x20;
            for (by_damage, want) in [(false, 2), (true, 1)] {
                let mut log = FrameLog { by_damage, ..FrameLog::default() };
                HitFrame::read(&ram).log(&HitFrame::read(&after), 9, &mut log);
                let hits: Vec<(u8, i32)> = log.hits.iter().map(|h| (h.slot, h.damage)).collect();
                assert_eq!(hits, vec![(1, want)], "{kind:02x}, by damage {by_damage}");
            }
        }
    }

    /// A fire standing on a monster it can't hurt (Aquamentus by his mask, a Darknut with its shield to the fire) takes
    /// no part of the blade's hit there: counting by damage the frame is the blade's alone.
    #[test]
    fn a_fire_that_cannot_hurt_takes_no_part_of_a_hit() {
        use crate::enums::enemy::{AQUAMENTUS, BLUE_DARKNUT, STALFOS};
        for (kind, mask, facing, fire_too) in
            [(STALFOS, 0, 1, true), (AQUAMENTUS, 0xE2, 1, false), (BLUE_DARKNUT, 0, 1, false), (BLUE_DARKNUT, 0, 4, true)]
        {
            let mut ram = [0u8; 0x800];
            // Link faces right and stabs; the fire was thrown the other way.
            for (slot, state, x, direction) in [(0, 0x11, 80, 1), (3, 0, 96, facing), (0x0D, 2, 91, 1), (0x10, 0x22, 96, 2)] {
                ram[OBJ_STATE + slot] = state;
                (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (x, 100);
                ram[tables::OBJ_DIRECTION.0 + slot] = direction;
            }
            (ram[tables::OBJ_ID.0 + 3], ram[OBJ_INVINCIBILITY_MASK + 3], ram[tables::OBJ_HEALTH.0 + 3]) = (kind, mask, 0x60);
            ram[usize::from(Var::Sword.addr())] = 3;
            let mut after = ram;
            after[tables::OBJ_HEALTH.0 + 3] = if fire_too { 0x10 } else { 0x20 };
            for by_damage in [false, true] {
                let mut log = FrameLog { by_damage, ..FrameLog::default() };
                HitFrame::read(&ram).log(&HitFrame::read(&after), 9, &mut log);
                let fire = if fire_too || !by_damage { weapon_bit(BOMB_1) } else { 0 };
                assert_eq!(log.hits[0].weapons, weapon_bit(SWORD) | fire, "{kind:02x} facing {facing}, by damage {by_damage}");
                assert_eq!(log.burns.len(), usize::from(by_damage && fire_too));
            }
        }
    }

    /// Several weapons near a monster on one frame: those that dealt its loss are the ones whose damages add up to it,
    /// not a magic shot flying off nor a fire just burned out; and a beam that spreads hits nothing, but one that hits
    /// spreads from that frame on.
    #[test]
    fn the_weapons_that_landed_add_up_to_the_loss() {
        let (shot, fire, hands) = (weapon_bit(SHOT), weapon_bit(BOMB_1), weapon_bit(SWORD) | weapon_bit(ARROW));
        let (rod, magic) = (weapon_bit(ARROW), (0x80, 0x80));
        for (sword, beam, loss, want) in [
            (1, magic, 3, hands),
            (3, magic, 6, hands),
            (3, magic, 7, hands | fire),
            (3, magic, 8, hands | shot),
            (3, magic, 2, rod),
            (2, (0x11, 0x11), 4, hands),
            (2, (0x10, 0x11), 6, hands | shot),
        ] {
            let mut ram = [0u8; 0x800];
            for (slot, state, x) in [(0, 0x11, 80), (3, 0, 96), (0x0D, 2, 91), (0x12, 0x32, 91), (0x0E, beam.0, 107), (0x10, 0x22, 109)] {
                ram[OBJ_STATE + slot] = state;
                (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (x, 100);
                ram[tables::OBJ_DIRECTION.0 + slot] = 1;
            }
            ram[usize::from(Var::Sword.addr())] = sword;
            (ram[tables::OBJ_ID.0 + 3], ram[tables::OBJ_HEALTH.0 + 3]) = (crate::enums::enemy::LIKE_LIKE, 0x90);
            let mut after = ram;
            after[tables::OBJ_HEALTH.0 + 3] = 0x90 - loss * 0x10;
            after[tables::OBJ_POS_X.0 + 0x0E] = 110;
            (after[OBJ_STATE + 0x0E], after[OBJ_STATE + 0x10]) = (beam.1, 0);
            let mut log = FrameLog { by_damage: true, ..FrameLog::default() };
            HitFrame::read(&ram).log(&HitFrame::read(&after), 9, &mut log);
            assert_eq!(log.hits[0].weapons, want, "sword {sword}, shot {beam:02x?}, {loss} lost");
        }
    }

    /// A loss no weapon's box explains, a swing out: the swing's, where its box missed by a pixel; another weapon's on
    /// Dodongo, who swallows bombs; nobody's where the ringleader's death or the last hand's took the monster along.
    #[test]
    fn a_loss_no_box_explains_is_the_swings_that_is_out() {
        use crate::enums::enemy::{DODONGO, LIKE_LIKE, MANHANDLA};
        let read = |kind: u8, sword: u8, trigger: u8, dies: bool| {
            let mut ram = [0u8; 0x800];
            (ram[LEVEL], ram[ROOM_ATTRS_F]) = (6, trigger);
            // The blade out to the right, the monster one pixel past its reach; slot 1 is empty.
            for (slot, state, x) in [(0, 0x11, 80), (5, 0, 107), (0x0D, sword, 91)] {
                ram[OBJ_STATE + slot] = state;
                (ram[tables::OBJ_POS_X.0 + slot], ram[tables::OBJ_POS_Y.0 + slot]) = (x, 100);
                ram[tables::OBJ_DIRECTION.0 + slot] = 1;
            }
            (ram[tables::OBJ_ID.0 + 5], ram[tables::OBJ_HEALTH.0 + 5]) = (kind, 0x90);
            let mut after = ram;
            if dies {
                after[tables::OBJ_SPAWN_STATE.0 + 5] = 0x10;
            } else {
                after[tables::OBJ_HEALTH.0 + 5] = 0x70;
            }
            let mut log = FrameLog { by_damage: true, ..FrameLog::default() };
            HitFrame::read(&ram).log(&HitFrame::read(&after), 9, &mut log);
            (log.hits[0].weapons, log.hits[0].gone)
        };
        assert_eq!(read(LIKE_LIKE, 2, 0, false), (weapon_bit(SWORD), false));
        assert_eq!(read(LIKE_LIKE, 0, 0, false), (0, false), "no swing out");
        assert_eq!(read(DODONGO, 2, 0, false), (0, false));
        assert_eq!(read(LIKE_LIKE, 2, 2, true), (0, true), "with its ringleader");
        assert_eq!(read(LIKE_LIKE, 2, 1, true), (weapon_bit(SWORD), false), "no ringleader's room");
        assert_eq!(read(MANHANDLA, 2, 0, true), (0, true), "the base with the last hand");
    }

    /// Counting by damage, every hit of a step goes to who dealt it once: a swing on a pending bomb's target is held as
    /// ever and handed back as a swing's when the blast lands or another weapon kills the target, dropped when the
    /// target splits; a blast nobody predicted is no swing's though it lands on a swing's step, on the same frame too;
    /// an earlier swing's shot goes to its account on whatever step it lands.
    #[test]
    fn a_ledger_that_counts_by_damage_splits_a_steps_hits_once() {
        let blast = |frame| FrameHit { blast: true, ..hit(frame, 4, BOMB_1) };
        let both = |frame| FrameHit { weapons: weapon_bit(SWORD) | weapon_bit(BOMB_1), damage: 8, ..blast(frame) };
        let step = |ledger: &mut FutureCreditLedger, swings: bool, hits: &[FrameHit]| {
            split_step(ledger, StepSwing { swings, ..StepSwing::default() }, hits, &[])
        };
        let fresh = by_damage;
        // Held on the bomb's target, the other monster's hit paid; then the blast lands (its own credit was the laying
        // step's), or an arrow kills the target.
        for end in [blast(20), FrameHit { killed: true, ..hit(20, 4, ARROW) }] {
            let mut ledger = fresh(vec![bomb(&[(3, 4)])]);
            let swung = step(&mut ledger, true, &[hit(4, 4, SWORD), on(2, hit(4, 4, SWORD))]);
            assert_eq!(swung, (vec![(2, 4)], vec![], vec![]));
            let arrow = if end.blast { vec![] } else { vec![(3, 4)] };
            assert_eq!(step(&mut ledger, false, &[end]), (vec![], vec![(3, 4)], arrow));
        }
        let mut ledger = fresh(vec![bomb(&[(3, 4)])]);
        step(&mut ledger, true, &[hit(4, 4, SWORD)]);
        assert_eq!(step(&mut ledger, false, &[FrameHit { split: true, ..hit(5, 1, SWORD) }]), (vec![], vec![], vec![]));
        assert_eq!(step(&mut ledger, false, &[blast(20)]), (vec![], vec![], vec![(3, 4)]), "the swing's hold is gone");
        // Unpredicted blasts beside a swing.
        assert_eq!(step(&mut fresh(vec![]), true, &[blast(4), on(2, hit(5, 4, SWORD))]), (vec![(2, 4)], vec![], vec![(3, 4)]));
        assert_eq!(step(&mut fresh(vec![]), true, &[both(4)]), (vec![(3, 4)], vec![], vec![(3, 4)]));
        // An earlier beam, seen to take 4 of the one and hitting the other too.
        let mut ledger = fresh(vec![account(beam(&[(3, 4)]))]);
        assert_eq!(step(&mut ledger, true, &[hit(4, 4, SHOT), on(2, hit(9, 4, SHOT))]), (vec![], vec![], vec![]));
        assert_eq!(account_landed(&ledger, 0), vec![(3, 4), (2, 4)]);
    }
}
