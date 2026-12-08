//! A blue Wizzrobe's movement as a player could learn it (the observation's `entity_wizzrobe`, schema 11;
//! docs/observation-2.0.2.0.md "Blue Wizzrobe"). Its rule (zelda-asm enemies.md "Wizzrobe"):
//!
//! - **Walking phase** (asm:Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer): ObjTimer = `Random,X OR $70`
//!   (`$70-$7F` or `$F0-$FF`, 32 values alike), set when it lands from a teleport or gives one up; it steps a pixel
//!   on even frames while the timer reads `$10` or more (asm:Wizzrobe_Blue_WalkEveryOtherFrame), then stands 14
//!   frames (`$0F-$02`) and at 1 tries a teleport (asm:Wizzrobe_Blue_WalkOrTeleport). The draw is hidden; the phase's
//!   start is seen (it lands, or stands and walks on), and so are its frames since: [`Blue::stop_soon`] is the chance
//!   the stand begins within the horizon over the 32 lengths still possible, never the drawn one.
//! - **Teleport** (asm:Wizzrobe_Blue_ChooseTeleportTarget): one of the four diagonals `$20` pixels away on both axes,
//!   by `Random,X AND 3` (hidden, alike), taken only if the tile at the target is walkable (else another walking
//!   phase). Which of the four are walkable is seen on the room's tiles: [`Blue::landings`]. Once it moves (`$20`
//!   frames, a pixel a frame on each axis, flickering, asm:Wizzrobe_Blue_BeginTeleporting) where it lands is seen too:
//!   [`Blue::landing`]. Walking into a block or water tile it teleports `$20` pixels straight on
//!   (asm:Wizzrobe_Blue_MoveAndCheckTile), seen the same way.
//! - **Turn toward Link** (asm:Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded, asm:Wizzrobe_Blue_TurnTowardLink):
//!   each walking step counts `Wizzrobe_ObjBlueTurnCounter` (`$412`) up; at every multiple of `$40` (64 steps, 128
//!   walking frames) it faces Link on one axis, by bit 6 (0 horizontal, 1 vertical): the axes alternate, and each
//!   teleport flips bit 6. No random byte: a fixed period. A player who has seen one such turn (a turn mid-walk, away
//!   from any wall: the watch's `turn_seen`) and counts its steps from there knows when the next comes and on which
//!   axis; before that he does not, and neither does the input ([`Blue::turn_known`]).
//!
//! Nothing here reads the walking phase's drawn length, the teleport's drawn diagonal, or the turn counter before a
//! turn was seen. A wall met while teleporting (a reversal, asm:Wizzrobe_Blue_MoveAndCheckTile@HitWall) is not walked:
//! the landing is where the teleport would end without one.

use crate::tables::SRAM_OFFSET;
use crate::watch::{Memory, Slot};

/// asm:ObjType ($34F + slot), asm:ObjX / asm:ObjY ($70 / $84 + slot), asm:ObjDir ($98 + slot), asm:ObjTimer ($28 +
/// slot), asm:ObjMetastate ($405 + slot).
const OBJ_TYPE: usize = 0x34F;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
const OBJ_DIR: usize = 0x98;
const OBJ_TIMER: usize = 0x28;
const OBJ_METASTATE: usize = 0x405;
/// asm:ObjRemDistance ($394 + slot): teleport pixels left.
const OBJ_REM_DISTANCE: usize = 0x394;
/// asm:Wizzrobe_ObjBlueTurnCounter ($412 + slot).
const TURN_COUNTER: usize = 0x412;
/// asm:RoomFirstUnwalkableTile ($34A): tiles at or above it block.
const FIRST_UNWALKABLE: usize = 0x34A;
/// The play area's tiles (PRG-RAM `$6530`), 22 rows a column (asm:Tile_PlayAreaColumnAddrs).
const PLAY_AREA_TILES: usize = 0x6530;
const BLUE_WIZZROBE: u8 = 0x23;
/// The timer read on the walking phase's last walking frame; the stand's first reads `$0F`.
const WALKS_FROM: u8 = 0x10;
/// asm:InvClock ($66C): while it is held a Blue Wizzrobe neither walks, teleports nor shoots
/// (asm:Wizzrobe_Blue_Update: `LDA InvClock / BNE ...DrawAndCheckCollisions`), but its ObjTimer still counts down
/// (asm:Nmi_Isr@UpdateTimers).
const INV_CLOCK: usize = 0x66C;
/// The teleport's diagonals (asm:Wizzrobe_Blue_TeleportTargetOffsetsX/Y, asm:Wizzrobe_Blue_TeleportDirs): up-left,
/// up-right, down-left, down-right, with the target tile's test point (asm:Wizzrobe_TileTestOffsetsX/Y at the
/// direction's index).
pub const DIAGONALS: [(i8, i8, u8); 4] = [(-0x20, -0x20, 0x0A), (0x20, -0x20, 0x09), (-0x20, 0x20, 0x06), (0x20, 0x20, 0x05)];
const TEST_OFFSETS: [(u8, u8); 4] = [(0x00, 0x00), (0x08, 0x00), (0x00, 0x08), (0x08, 0x08)];

/// What a player could know of a blue Wizzrobe's next moves ([`blue`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Blue {
    /// It walks (ObjTimer `$10` or more): seen.
    pub walking: bool,
    /// Frames since its walking phase began (it landed, or stood and walked on; the watch's).
    pub walked: u32,
    /// While it walks: the chance its stand begins within `horizon` frames, over the phase lengths (`$70-$7F`,
    /// `$F0-$FF` alike) still possible after `walked`.
    pub stop_soon: f32,
    /// It stands before a teleport try (ObjTimer `$0F-$02`): seen (it stopped).
    pub standing: bool,
    /// While it stands: frames to the try (at ObjTimer 1), 14 at the stand's first frame.
    pub try_frames: u32,
    /// Each diagonal's target tile is walkable (the game's own test), up-left, up-right, down-left, down-right: where a
    /// teleport from where it stands could land (each drawn 1 in 4; an unwalkable draw walks on).
    pub landings: [bool; 4],
    /// It teleports (ObjTimer 0, distance left): seen (it flickers along a line).
    pub teleporting: bool,
    /// While it teleports: the corner it lands on (the distance walked on, then squared, asm:Wizzrobe_Blue_AlignWithNearestSquare).
    pub landing: Option<(u8, u8)>,
    /// A turn of its step counter has been seen (the watch's `turn_seen`).
    pub turn_known: bool,
    /// With `turn_known`: walking frames to its next turn toward Link (the counter's next multiple of `$40`), in
    /// 2-frame steps (it steps on every second frame; which of the two is the frame counter's lowest bit, which no
    /// player sees: schema 12, as the shot beat's columns).
    pub turn_frames: u32,
    /// With `turn_known`: that turn faces Link vertically (bit 6 of the counter there; a teleport first flips it).
    pub turn_vertical: bool,
}

/// The blue Wizzrobe in RAM `slot` (`None` for any other object or one not live): `image` the RAM image (CPU RAM,
/// then PRG-RAM from `$6000`: `crate::tables::RAM_SIZE`), `memory` the slot's watch, `horizon` the frames
/// [`Blue::stop_soon`] looks ahead.
pub fn blue(image: &[u8], slot: usize, memory: &Slot, horizon: u32) -> Option<Blue> {
    if image[OBJ_TYPE + slot] != BLUE_WIZZROBE || image[OBJ_METASTATE + slot] != 0 {
        return None;
    }
    let (walked, turn_seen) = match memory.memory {
        Memory::Wizzrobe(w) if memory.kind == BLUE_WIZZROBE => (w.walked, w.turn_seen),
        _ => (0, false),
    };
    let timer = image[OBJ_TIMER + slot];
    let rem = image[OBJ_REM_DISTANCE + slot];
    // 2.0.3.0 (the owner, Dec 4: "a frozen Wizzrobe's timer held"): under the clock it stands where it is, mid-walk or
    // mid-teleport, for the rest of the visit; its timer running on says nothing a player sees. Neither walking,
    // standing nor teleporting, no landing; `walked` is what the watch held when the clock came (it does not count on).
    let frozen = image[INV_CLOCK] != 0;
    let walking = !frozen && timer >= WALKS_FROM;
    let standing = !frozen && (2..WALKS_FROM).contains(&timer);
    let teleporting = !frozen && timer == 0 && rem != 0;
    let (x, y) = (image[OBJ_X + slot], image[OBJ_Y + slot]);
    let mut out = Blue {
        walking,
        walked,
        stop_soon: if walking { stop_chance(walked, horizon) } else { 0.0 },
        standing,
        try_frames: if standing { timer as u32 - 1 } else { 0 },
        teleporting,
        turn_known: turn_seen,
        ..Blue::default()
    };
    for (k, &(dx, dy, _)) in DIAGONALS.iter().enumerate() {
        let (tx, ty) = (x.wrapping_add(dx as u8), y.wrapping_add(dy as u8));
        let (ox, oy) = TEST_OFFSETS[k];
        out.landings[k] = tile_under(image, tx.wrapping_add(ox), ty.wrapping_add(oy)) < image[FIRST_UNWALKABLE];
    }
    if teleporting {
        let dir = image[OBJ_DIR + slot];
        let step = |plus: u8, minus: u8| -> u8 {
            if dir & plus != 0 { rem } else if dir & minus != 0 { rem.wrapping_neg() } else { 0 }
        };
        let (ex, ey) = (x.wrapping_add(step(1, 2)), y.wrapping_add(step(4, 8)));
        out.landing = Some((ex.wrapping_add(8) & 0xF0, (ey.wrapping_add(8) & 0xF0).wrapping_sub(3)));
    }
    if turn_seen {
        let counter = image[TURN_COUNTER + slot];
        let steps = 0x40 - (counter & 0x3F) as u32;
        let next = counter.wrapping_add(steps as u8);
        out.turn_frames = 2 * steps;
        out.turn_vertical = next & 0x40 != 0;
    }
    Some(out)
}

/// The chance a walking phase `walked` frames old stands within `horizon` frames: the stand begins `T − 15` frames
/// after the phase's start for its timer `T`, each of `$70-$7F` and `$F0-$FF` alike, those with `T − 15 > walked`
/// still possible.
pub fn stop_chance(walked: u32, horizon: u32) -> f32 {
    let starts = (0x70..=0x7Fu32).chain(0xF0..=0xFF).map(|t| t - 0x0F).filter(|&s| s > walked);
    let (mut left, mut soon) = (0u32, 0u32);
    for s in starts {
        left += 1;
        soon += u32::from(s <= walked + horizon);
    }
    if left == 0 { 1.0 } else { soon as f32 / left as f32 }
}

/// The play-area tile under a point (asm:Tile_GetUnderObj: the hotspot `y + $0B`, column `x / 8`, row
/// `(y + $0B − $40) / 8`, unchecked as the game reads it).
fn tile_under(image: &[u8], x: u8, y: u8) -> u8 {
    let column = (x >> 3) as usize;
    let row = (y.wrapping_add(0x0B).wrapping_sub(0x40) >> 3) as usize;
    image[PLAY_AREA_TILES - SRAM_OFFSET + column * 22 + row]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::RAM_SIZE;
    use crate::watch::Watch;

    /// asm:FrameCounter ($15).
    const FRAME_COUNTER: usize = 0x15;

    /// A blue Wizzrobe in slot 1 at a square (0x50, 0x8D) in an open room (every tile 0, the first unwalkable `$78`).
    fn room() -> Vec<u8> {
        let mut r = vec![0u8; RAM_SIZE];
        r[OBJ_TYPE + 1] = BLUE_WIZZROBE;
        (r[OBJ_X + 1], r[OBJ_Y + 1], r[OBJ_DIR + 1]) = (0x50, 0x8D, 1);
        r[FIRST_UNWALKABLE] = 0x78;
        r
    }

    fn set_tile(r: &mut [u8], x: u8, y: u8, tile: u8) {
        let column = (x >> 3) as usize;
        let row = (y.wrapping_add(0x0B).wrapping_sub(0x40) >> 3) as usize;
        r[PLAY_AREA_TILES - SRAM_OFFSET + column * 22 + row] = tile;
    }

    /// One frame the NMI ran: the frame counter moves (a lag frame runs nothing), then the watch sees `r`.
    fn frame(w: &mut Watch, r: &mut [u8]) {
        r[FRAME_COUNTER] = r[FRAME_COUNTER].wrapping_add(1);
        w.frame(r);
    }

    #[test]
    fn the_walking_phases_length_is_its_chances_not_its_draw() {
        // At the phase's start no stand within 16 frames; 90 frames in, the short lengths come into reach.
        assert_eq!(stop_chance(0, 16), 0.0);
        assert!((stop_chance(90, 16) - 10.0 / 32.0).abs() < 1e-6, "{}", stop_chance(90, 16));
        // Past every short length: only the long ones are left.
        assert_eq!(stop_chance(120, 16), 0.0);
        assert!((stop_chance(220, 16) - 12.0 / 16.0).abs() < 1e-6);
        assert_eq!(stop_chance(300, 16), 1.0);
        // The drawn timer itself is not read: two rooms differing only in it read alike.
        let mut a = room();
        let mut w = Watch::default();
        a[OBJ_TIMER + 1] = 0x75;
        frame(&mut w, &mut a);
        let mut b = a.clone();
        b[OBJ_TIMER + 1] = 0xF5;
        assert_eq!(blue(&a, 1, &w.slot(1), 16), blue(&b, 1, &w.slot(1), 16));
    }

    #[test]
    fn standing_teleporting_and_the_landings_are_what_is_seen() {
        let mut r = room();
        r[OBJ_TIMER + 1] = 0x0F;
        let b = blue(&r, 1, &Slot::default(), 16).unwrap();
        assert_eq!((b.walking, b.standing, b.try_frames, b.landings), (false, true, 14, [true; 4]));
        // A wall at the up-right target (its test point 8 px right of the target): that landing is out.
        set_tile(&mut r, 0x50 + 0x20 + 8, 0x8D - 0x20, 0x80);
        assert_eq!(blue(&r, 1, &Slot::default(), 16).unwrap().landings, [true, false, true, true]);
        // Teleporting down-left with 0x10 pixels left: it lands 16 px on each axis, on the square there.
        (r[OBJ_TIMER + 1], r[OBJ_REM_DISTANCE + 1], r[OBJ_DIR + 1]) = (0, 0x10, 0x06);
        let b = blue(&r, 1, &Slot::default(), 16).unwrap();
        assert!(b.teleporting && !b.standing);
        assert_eq!(b.landing, Some((0x40, 0x9D)));
        assert!(blue(&room(), 2, &Slot::default(), 16).is_none());
    }

    #[test]
    fn the_turn_is_known_only_once_one_was_seen() {
        let mut r = room();
        let mut w = Watch::default();
        (r[OBJ_TIMER + 1], r[TURN_COUNTER + 1]) = (0xF0, 0x3E);
        frame(&mut w, &mut r);
        assert!(!blue(&r, 1, &w.slot(1), 16).unwrap().turn_known);
        // A step onto $3F: no turn.
        (r[OBJ_TIMER + 1], r[TURN_COUNTER + 1]) = (0xEF, 0x3F);
        frame(&mut w, &mut r);
        // The step onto $40 turns it to face Link (down): seen.
        (r[OBJ_TIMER + 1], r[TURN_COUNTER + 1], r[OBJ_DIR + 1]) = (0xEE, 0x40, 4);
        frame(&mut w, &mut r);
        r[FRAME_COUNTER] = 0;
        let b = blue(&r, 1, &w.slot(1), 16).unwrap();
        assert!(b.turn_known);
        // 64 steps to $80: bit 6 clear there, horizontal; 128 frames, whichever frame of two the next step comes on
        // (the frame counter's lowest bit, no player's: schema 12).
        assert_eq!((b.turn_frames, b.turn_vertical), (128, false));
        r[FRAME_COUNTER] = 1;
        assert_eq!(blue(&r, 1, &w.slot(1), 16).unwrap().turn_frames, 128);
        // A step onto $80 that did not change its facing is not seen.
        let mut r = room();
        let mut w = Watch::default();
        (r[OBJ_TIMER + 1], r[TURN_COUNTER + 1]) = (0xF0, 0x7F);
        frame(&mut w, &mut r);
        r[TURN_COUNTER + 1] = 0x80;
        frame(&mut w, &mut r);
        assert!(!blue(&r, 1, &w.slot(1), 16).unwrap().turn_known);
        // One that appears after the watch's first frame spawned since the room was entered, its counter at 0
        // (asm:Room_EnterCommon zeroes $0300-$051F): known from its first frame.
        let mut r = room();
        r[OBJ_TYPE + 1] = 0;
        let mut w = Watch::default();
        frame(&mut w, &mut r);
        (r[OBJ_TYPE + 1], r[OBJ_TIMER + 1]) = (BLUE_WIZZROBE, 0xF0);
        frame(&mut w, &mut r);
        assert!(blue(&r, 1, &w.slot(1), 16).unwrap().turn_known);
    }

    /// 2.0.3.0 (the owner, Dec 4: "a frozen Wizzrobe's timer held"): under the clock its timer runs on, but it reads
    /// neither walking, standing nor teleporting, and the watch does not count `walked` on.
    #[test]
    fn under_the_clock_it_reads_frozen_and_walked_is_held() {
        let mut r = room();
        let mut w = Watch::default();
        for timer in (0xE0..=0xF0u8).rev() {
            r[OBJ_TIMER + 1] = timer;
            frame(&mut w, &mut r);
        }
        let walked = blue(&r, 1, &w.slot(1), 16).unwrap().walked;
        assert!(walked > 0);
        r[INV_CLOCK] = 1;
        for timer in (0x02..0xE0u8).rev() {
            r[OBJ_TIMER + 1] = timer;
            frame(&mut w, &mut r);
        }
        let b = blue(&r, 1, &w.slot(1), 16).unwrap();
        assert_eq!((b.walking, b.standing, b.teleporting, b.stop_soon, b.try_frames), (false, false, false, 0.0, 0));
        assert_eq!(b.walked, walked, "held under the clock");
        // Frozen mid-teleport: no landing; the same bytes without the clock teleport.
        (r[OBJ_TIMER + 1], r[OBJ_REM_DISTANCE + 1], r[OBJ_DIR + 1]) = (0, 0x10, 0x06);
        let b = blue(&r, 1, &w.slot(1), 16).unwrap();
        assert!(!b.teleporting && b.landing.is_none());
        r[INV_CLOCK] = 0;
        assert!(blue(&r, 1, &w.slot(1), 16).unwrap().teleporting);
    }
}
