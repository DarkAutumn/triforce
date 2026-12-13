//! What a player watching the room remembers that RAM does not hold (the 2.0.2.0 observation, schema 11;
//! docs/observation-2.0.2.0.md): per monster slot, the frames since the visible event that set the monster's hidden
//! timer (a Goriya's catch or spawn cloud, Aquamentus's volley, a blue Wizzrobe's walking phase, Gohma's eye), how
//! long a rolling shooter has been able to act without acting, a grid-point walker's turns and the chance its "wants to
//! shoot" is set, whether a blue Wizzrobe's periodic turn is known; the belief over the chase target
//! ([`crate::belief`]), updated by the monsters' decisions a player sees; and (schema 12, 2.0.3.0) the beat of the
//! Blue Wizzrobes' shots since one was seen in this visit of the room ([`Watch::beat`]), and whether the Stalfos or
//! Gibdo in slot 1 was seen carrying the room's treasure in this visit ([`Watch::treasure_carrier_seen`]).
//!
//! [`Watch::frame`] runs after every real frame (`executor::Machine::step`), on the RAM the frame left. The
//! observation reads the memory with the RAM through [`crate::shooter::throw`], [`crate::wizzrobe::blue`],
//! [`crate::threat::lane`] and `env::observation::chase_blocks`, so a hidden draw is replaced by what the frames
//! since its event say about it. A watch that starts mid-room with nothing saved counts from its first frame as if
//! each event had just been seen, holds the chase target's flag at its resting odds and takes its first look for the
//! room's entry (a treasure on the monster then is seen, one taken before is not).
//!
//! **Saved with the state** (the owner, Dec 3: "The observation's per-frame memory is saved in state files (a format
//! bump; every state is re-walked for the new route anyway)"). In-memory snapshots carry the watch
//! (`Session::snapshot`), and so does every state file a session writes: the watch is the [`SECTION`] section of a
//! `TFZSTATE` file (`zcore::state_file`, version 7), [`SECTION_VERSION`] and then the `postcard` encoding of
//! [`Watch`] as `serde` derives it ([`Watch::encode`], [`Watch::decode`]; `crate::state_file` writes and reads it
//! with the machine). It lies beside the machine, never in it: the machine is the emulated console, which replay
//! verification compares byte for byte and the emulator alone must reproduce; the watch is this crate's memory of the
//! frames a session saw, which the emulator knows nothing of. A file without the section (every version 6 file, and a
//! state the emulator alone wrote: a replay's cut, `tf`'s states) starts unwatched, as above; a section of a version
//! this build does not read is refused by name ([`Watch::decode`]), never loaded as no watch. What a load does with a
//! saved watch is `Session::load_watched`'s rule (kept mid-room, dropped at a door); a restore (`Session::restore`)
//! takes it as it is.
//!
//! **Adding a memory** (a field of [`Watch`] or of a struct in it): its type derives `serde`'s two traits; bump
//! [`SECTION_VERSION`] and the pin in `the_sections_layout_is_pinned`, which fails on any change of the bytes
//! (sections of the version before are then refused by name; a decoder for them in [`Watch::decode`] keeps them);
//! name in [`Watch::remembers`] any byte it stands for that a reset could write; and say in `Session::load_watched`
//! whether a door's load may keep it (today nothing is kept there).

use std::borrow::Cow;

use crate::belief::Belief;
use crate::chase::{self, Rule};
use crate::shooter;

/// asm:ObjType ($34F + slot), asm:ObjState ($AC + slot), asm:ObjTimer ($28 + slot), asm:ObjMetastate ($405 + slot),
/// asm:ObjDir ($98 + slot), asm:ObjX / asm:ObjY ($70 / $84 + slot; slot 0 is Link).
const OBJ_TYPE: usize = 0x34F;
const OBJ_STATE: usize = 0xAC;
const OBJ_TIMER: usize = 0x28;
const OBJ_METASTATE: usize = 0x405;
const OBJ_DIR: usize = 0x98;
const OBJ_X: usize = 0x70;
const OBJ_Y: usize = 0x84;
/// asm:ObjShootTimer ($451 + slot): a walking shooter's stand.
const OBJ_SHOOT_TIMER: usize = 0x451;
/// asm:ObjInputDir ($3F8 + slot): the direction a walker moves in (its facing, copied every update); 0 after its init,
/// when asm:Walker_CheckTileCollision's alternate direction search turns it whatever the tiles.
const OBJ_INPUT_DIR: usize = 0x3F8;
/// asm:Wizzrobe_ObjBlueTurnCounter ($412 + slot), the byte that is asm:Shooter_ObjWantsToShoot for the walkers (not
/// read for them: [`Slot::wish`]).
const WIZZROBE_TURN_COUNTER: usize = 0x412;
/// asm:ObjInvincibilityTimer ($4F0 + slot), asm:ObjStunTimer ($3D + slot), asm:ObjShoveDir ($C0 + slot).
const OBJ_INVINCIBILITY: usize = 0x4F0;
const OBJ_STUN: usize = 0x3D;
const OBJ_SHOVE_DIR: usize = 0xC0;
/// asm:InvClock ($66C).
const INV_CLOCK: usize = 0x66C;
/// asm:FrameCounter ($15): the NMI counts it on every frame it runs (a frame it loses, a lag frame, runs nothing).
const FRAME_COUNTER: usize = 0x15;
/// asm:PauseState ($E0), asm:SubmenuState ($E1): no frame timer ticks while either is set
/// (asm:Nmi_Isr@UpdateTimers), and no monster moves.
const PAUSE_STATE: usize = 0xE0;
const SUBMENU_STATE: usize = 0xE1;
/// asm:FluteTimer ($3C), asm:IsRoomBrightening ($51E): the room is frozen while either is set (asm:Mode5Play_Update).
const FLUTE_TIMER: usize = 0x3C;
const ROOM_BRIGHTENING: usize = 0x51E;
/// asm:GameMode ($12), asm:IsUpdatingMode ($11): the play update runs in modes 5, 9, $A, $B and $C
/// (asm:Mode_Update_JumpTable), and its world only while the mode is not being left.
pub(crate) const GAME_MODE: usize = 0x12;
pub(crate) const IS_UPDATING_MODE: usize = 0x11;
/// asm:LongTimerCycle ($26): the long timers tick on the frame it wraps.
const LONG_TIMER_CYCLE: usize = 0x26;
/// The monster slots `$01-$0B`.
pub const SLOTS: usize = 11;
/// asm:ObjQSpeedFrac ($3BC + slot), asm:ObjGridOffset ($394 + slot): a walker on a grid point decides there.
const OBJ_QSPEED: usize = 0x3BC;
const OBJ_GRID_OFFSET: usize = 0x394;
/// asm:Gohma_ObjEyeOpenTimer ($444 + slot): loaded when its eye begins to open.
const GOHMA_EYE_OPEN_TIMER: usize = 0x444;
/// asm:Wanderer_ObjTurnTimer ($478 + slot): the turn timer [`TurnMemory`] stands for (never read here).
const OBJ_TURN_TIMER: usize = 0x478;
const GOHMA_BLUE: u8 = 0x33;
const GOHMA_RED: u8 = 0x34;
/// The food slot ($0F: food while its state has bit 7) and asm:RoomObjTemplateType ($35F): the food is the chase
/// target when the room's first monster is a Moblin, Goriya or Octorok ($03-$0A), a Vire ($12) or a Keese ($1B/$1C)
/// (asm:Boomerang_UpdateOrFood@CheckMonsterType).
const FOOD_SLOT: usize = 0x0F;
const ROOM_TEMPLATE_TYPE: usize = 0x35F;

const GORIYA_BLUE: u8 = 0x05;
const GORIYA_RED: u8 = 0x06;
const BLUE_WIZZROBE: u8 = 0x23;
const AQUAMENTUS: u8 = 0x3D;
/// A Blue Wizzrobe's magic shot (asm:Wizzrobe_ShootMagicShot58, the one place the type is made).
const BLUE_MAGIC_SHOT: u8 = 0x58;
const BLUE_LEEVER: u8 = 0x0F;
/// A Blue Wizzrobe shoots only on a frame whose asm:FrameCounter is a multiple of this (asm:Wizzrobe_Blue_TryShooting).
pub const SHOT_BEAT: u8 = 32;
/// The walking shooters whose stand waits for `Random,X` `$F8` or more (asm:Shooter_RunShootTimer).
pub const RED_WALKERS: [u8; 4] = [0x02, 0x04, 0x07, 0x08];
/// The walking shooters' shoot timer when the shot leaves (asm:Shooter_RunShootTimer).
const SHOT_LEAVES: u8 = 0x10;
/// Ganon (asm:Ganon_Update) and his fireball (asm:Fireball_Shoot, `BossFireball`).
const GANON: u8 = 0x3E;
const BOSS_FIREBALL: u8 = 0x56;
/// asm:Ganon_ScenePhase ($445): 0 and 1 the entry scene, 2 the fight.
const GANON_SCENE_PHASE: usize = 0x445;
/// asm:Ganon_ObjDyingCount ($42C + slot): nonzero once the silver arrow hit.
const GANON_DYING_COUNT: usize = 0x42C;
/// Where he jumps to when a hit's show or his brown phase ends: X by the frame counter's parity
/// (asm:Ganon_StartXs: `$30` on an even frame, `$B0` on an odd one), Y `$A0` (asm:Ganon_RandomizeLocation).
pub const GANON_START_XS: [u8; 2] = [0x30, 0xB0];
pub const GANON_START_Y: u8 = 0xA0;
/// The fireball is born this far right of him, on his own row (asm:Fireball_Shoot).
const FIREBALL_OFFSET_X: u8 = 4;

/// The tag of the watch's section of a `TFZSTATE` file (`zcore::state_file`).
pub const SECTION: [u8; 4] = *b"WTCH";
/// The version of the section's bytes: a `u16` LE before the `postcard` encoding of [`Watch`]. Any change of what a
/// [`Watch`] serializes to bumps it (the module doc, "Adding a memory"). 2: [`Memory::Ganon`] (GanonScout, Dec 8),
/// appended to [`Memory`]'s variants, so a version 1 section is the same bytes as version 2 and is read as one.
pub const SECTION_VERSION: u16 = 2;
/// The versions [`Watch::decode`] reads: this one and those whose bytes are a subset of its encoding.
const SECTION_VERSIONS_READ: [u16; 2] = [1, SECTION_VERSION];

/// The memory of every monster slot, and the belief over the chase target.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Watch {
    slots: [Slot; SLOTS],
    /// The chase target as watched (meaningful once a frame was seen: [`Watch::belief`]).
    belief: Belief,
    /// The previous frame's end, for what this frame's NMI and updates saw (None before the first frame).
    last: Option<Last>,
    /// Frames since a Blue Wizzrobe's shot last left in this visit of the room, modulo [`SHOT_BEAT`]; None until one
    /// is seen ([`Watch::beat`]).
    beat: Option<u8>,
    /// The room's treasure was drawn on the Stalfos or Gibdo in slot 1 on a frame of this visit
    /// ([`treasure_on_monster`]; [`Watch::treasure_carrier_seen`] for the answer with the frame at hand).
    treasure_carrier: bool,
    /// The observation's memory of where each entity row's object was last drawn ([`LastSeen`]).
    last_seen: LastSeen,
}

/// The observation's entity rows: object slots 1-11 and the room's treasure (`env::observation::NUM_ENTITY_SLOTS`).
pub const ENTITY_ROWS: usize = 12;

/// The observation's per-decision memory of the objects whose position is hidden while they are not drawn (a Red
/// Wizzrobe between appearances, Ganon invisible, a Leever under ground, the Zora before its mound:
/// `object_rules::HIDDEN_POSITION_TYPES`), shown where they were last drawn (`obs.hidden_positions: last_seen`):
/// `env::observation::ObservationBuilder`'s, which the env hands the session after every observation
/// ([`Watch::set_last_seen`]) so that a state saved with the watch carries it (the owner, Dec 3, E1: "the
/// observation's per-frame memory is saved"), and which a builder's first observation after a load takes back
/// (`ObservationBuilder::reset`). [`Watch::frame`] never writes it; a load that forgets the watch forgets it.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LastSeen {
    /// The room of the observation it is of, `(level, in_cave, room)` (None: no observation yet).
    pub room: Option<(u8, bool, u8)>,
    /// Each row's entity type in that observation (0: empty).
    pub types: [i64; ENTITY_ROWS],
    /// Each row's object where it was last drawn in that room, if ever.
    pub at: [Option<[f32; 2]>; ENTITY_ROWS],
}

/// asm:RoomId ($EB) and the item-taken bit of the room's flags (asm:RoomFlags_GetItemTaken reads them by asm:CurLevel,
/// `CUR_LEVEL`: the flags of levels 1-6 start at `$6FF`, of levels 7-9 at `$77F`, asm:LevelInfo_WorldFlagsAddr of
/// their level blocks).
const ROOM_ID: usize = 0xEB;
const ITEM_TAKEN: u8 = 0x10;
/// The room item's object slot (asm:RoomItemId is its ObjDir, `$3F` none; its ObjState negative: hidden or absent).
const ROOM_ITEM_SLOT: usize = 0x13;
const NO_ROOM_ITEM: u8 = 0x3F;
const STALFOS: u8 = 0x2A;
const GIBDO: u8 = 0x30;
/// asm:GameMode 5: a room in play, the only mode that draws the room item (asm:Mode5Play_UpdateWorld).
const MODE_PLAY: u8 = 0x05;

/// The room's treasure is drawn on the Stalfos or Gibdo in object slot 1 on the frame that left `ram` (CPU RAM), so a
/// player sees that monster carry it: a dungeon room in play whose item is not taken (the room flags' `$10`), is
/// present (ObjState+$13 not negative: not hidden until the room's secret, asm:Room_SetUpItemAndPushBlock) and is an
/// item (RoomItemId not `$3F`), with a Stalfos (`$2A`) or Gibdo (`$30`) in slot 1 (asm:Item_MoveAndDrawRoomItem tests
/// that slot's type and nothing else). A Like-Like (`$17`) carries it too and is left out: it never drops
/// (asm:Drop_NoDropTypes), so nothing about it is hidden (the owner, Dec 3).
pub fn treasure_on_monster(ram: &[u8]) -> bool {
    let level = ram[CUR_LEVEL];
    let flags = usize::from(if level >= 7 { crate::room_entry::ROOM_FLAGS_UW_7_9 } else { crate::room_entry::ROOM_FLAGS_UW });
    level != 0
        && ram[GAME_MODE] == MODE_PLAY
        && matches!(ram[OBJ_TYPE + 1], STALFOS | GIBDO)
        && ram[flags + usize::from(ram[ROOM_ID] & 0x7F)] & ITEM_TAKEN == 0
        && ram[OBJ_STATE + ROOM_ITEM_SLOT] & 0x80 == 0
        && ram[OBJ_DIR + ROOM_ITEM_SLOT] != NO_ROOM_ITEM
}

/// What a frame's end leaves for the next frame's NMI and updates.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Last {
    counter: u8,
    pause: u8,
    submenu: u8,
    flute: u8,
    brightening: u8,
    /// A play mode the next frame's update can run the world in.
    play: bool,
    cycle: u8,
    /// A free monster slot and fewer than 4 counted shots.
    room: bool,
}

impl Last {
    fn read(ram: &[u8]) -> Last {
        Last {
            counter: ram[FRAME_COUNTER],
            pause: ram[PAUSE_STATE],
            submenu: ram[SUBMENU_STATE],
            flute: ram[FLUTE_TIMER],
            brightening: ram[ROOM_BRIGHTENING],
            play: matches!(ram[GAME_MODE], 0x05 | 0x09..=0x0C) && ram[IS_UPDATING_MODE] != 0,
            cycle: ram[LONG_TIMER_CYCLE],
            room: shooter::room_for_shot(ram, true),
        }
    }

    /// The NMI after this frame ticks the frame timers (no pause, no submenu).
    fn ticks(&self) -> bool {
        self.pause == 0 && self.submenu == 0
    }
}

/// What a frame ran, from its end and the one before.
#[derive(Clone, Copy, Debug)]
struct Tick {
    /// The NMI ticked the frame timers (ObjTimer counted down).
    timers: bool,
    /// The NMI ticked the long timers (LongTimerCycle wrapped).
    long: bool,
    /// The world update ran (the monsters' updates, the chase target): only then could one act. Per cause
    /// (asm:Mode5Play_Update): the flute timer read 0 after the NMI's tick (the frame the flute is played runs), the
    /// room was not brightening when the frame began (the frame a candle starts it runs), no pause when the update
    /// reads it (the unpause frame runs, the pause frame does not), the submenu closed before and after (Start opens
    /// it instead of the world), a play mode not being left.
    updates: bool,
    /// Room for a counted shot both before and after the frame's updates: a slot freed, or a shot ended, after a
    /// monster's own update does not count for it (asm:Shooter_ShootLimited reads them where its update runs).
    room: bool,
}

/// One slot's memory: the object type it is about, that type's memory, its turns and its wish to shoot.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Slot {
    /// ObjType when last watched (0: none).
    pub kind: u8,
    pub memory: Memory,
    pub turn: TurnMemory,
    /// The chance its "wants to shoot" (asm:Shooter_ObjWantsToShoot) is set, as its decisions seen tell: 1 after a
    /// turn seen at a grid point, 0 after its shot; after a grid point passed facing as before, the chance its rule
    /// set it there under the belief over the target (a Goriya's target within `$51`, a wanderer's homing turn onto
    /// its own facing). 0 from its spawn (room entry zeroes the byte, asm:Room_EnterCommon).
    pub wish: f32,
    prev: Prev,
}

impl Default for Slot {
    fn default() -> Self {
        // Nothing watched: the wish as likely set as not.
        Slot { kind: 0, memory: Memory::None, turn: TurnMemory::default(), wish: 0.5, prev: Prev::default() }
    }
}

/// A grid-point walker's turn timer as a watcher knows it (`crate::chase::timer_turn_chance`): a wanderer reloads
/// `Wanderer_ObjTurnTimer` with `Random,X` (0-255, alike) on every turn it takes at a grid point and counts it down
/// once an update of its own (asm:Wanderer_MoveAndTurn); a turn is seen as its facing changing on arriving at a grid
/// point (a blocked monster's turn, asm:Walker_CheckTileCollision, comes on a frame that starts there and is not one).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TurnMemory {
    /// Its updates that counted the timer down since its last turn (or since it was first watched).
    pub since: u32,
    /// `since` at the last grid point it passed without turning since then: its timer was not out there.
    pub quiet: Option<u32>,
    /// Its timer is known to be 0: it spawned since the room was entered (asm:Room_EnterCommon zeroes the byte) and
    /// has not turned yet.
    pub out: bool,
}

/// The bytes of the previous frame a memory compares.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct Prev {
    state: u8,
    timer: u8,
    metastate: u8,
    dir: u8,
    counter: u8,
    eye_open: u8,
    offset: u8,
    shoot_timer: u8,
    input_dir: u8,
}

impl Prev {
    fn read(ram: &[u8], slot: usize) -> Prev {
        Prev {
            state: ram[OBJ_STATE + slot],
            timer: ram[OBJ_TIMER + slot],
            metastate: ram[OBJ_METASTATE + slot],
            dir: ram[OBJ_DIR + slot],
            counter: ram[WIZZROBE_TURN_COUNTER + slot],
            eye_open: ram[GOHMA_EYE_OPEN_TIMER + slot],
            offset: ram[OBJ_GRID_OFFSET + slot],
            shoot_timer: ram[OBJ_SHOOT_TIMER + slot],
            input_dir: ram[OBJ_INPUT_DIR + slot],
        }
    }
}

/// A type's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Memory {
    #[default]
    None,
    Goriya(GoriyaMemory),
    /// A red walking shooter ([`RED_WALKERS`]): frames in a row on which it could have started a stand and did not.
    Roller { run: u32 },
    /// Aquamentus: frames since its last volley (or since its spawn cloud ended: `cloud`).
    Aquamentus { since: u32, cloud: bool },
    Wizzrobe(WizzrobeMemory),
    /// Gohma: updates since its eye last began to open (the counter to the next opening reloaded with `$C0 OR
    /// Random,X`, asm:Gohma_Update@DecNextOpenEyeCounter).
    Gohma { since: u32 },
    /// Ganon: where a player who watched the fight can know he is ([`GanonMemory`]). Appended last: a version 1
    /// section's bytes read the same ([`SECTION_VERSION`]).
    Ganon(GanonMemory),
}

/// Ganon as a player who watched his fight knows him (GanonScout, Dec 8; docs/experiments/backlog.md "Ganon's hidden
/// position and heading reach the network"): where he is, his heading and his turn counter, kept by his own rule
/// from what is seen. While he is drawn (the entry scene, the 64 frames a sword hit shows him, brown, dying) his
/// place is the place drawn. When a show or the brown phase ends he jumps to Y `$A0`, X by the frame counter's parity
/// ([`GANON_START_XS`], asm:Ganon_RandomizeLocation). While he is hidden he moves as asm:Ganon_MoveAndShoot moves him:
/// one step of his turn counter, a turn toward Link on its 64th step (the vertical axis while its bit 6 is set,
/// asm:Wizzrobe_Blue_TurnTowardLink, aligned to a square when the heading changed), a pixel along his heading
/// (asm:Wizzrobe_Blue_Move), reversed off a wall (asm:Wizzrobe_Blue_MoveAndCheckTile: blocks and water are passed);
/// and a fireball he makes (type `$56`, on a frame whose counter is a multiple of 64) shows where he is: 4 pixels
/// left of it (asm:Fireball_Shoot). His RAM position, heading and counter are read only while he is drawn, and once
/// when the watch first sees him (his spawn, drawn in the scene; or a watch that starts mid-room with nothing saved,
/// which counts from its first frame as if he had just been seen, as every memory of this module does).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GanonMemory {
    pub x: u8,
    pub y: u8,
    /// His heading (asm:ObjDir: 1 right, 2 left, 4 down, 8 up; 0 before his first turn: he stands).
    pub dir: u8,
    /// His turn counter (asm:Wizzrobe_ObjBlueTurnCounter): a step on every frame he moves hidden.
    pub counter: u8,
    /// Frames he has moved hidden since his place was last known for certain (drawn, a jump spot, a fireball).
    pub since: u32,
    /// The fireballs that showed him elsewhere than the rule had him (the rule's misses).
    pub corrections: u32,
    /// His fight had begun on the frame watched before (asm:Ganon_ScenePhase 2): the scene's last frame sets it at its
    /// end, and his first move comes on the frame after.
    pub fighting: bool,
    /// Frames he has moved hidden since his fight began (a watch that first sees him mid-fight starts it at his turn
    /// counter: its first look).
    pub walked: u32,
}

impl GanonMemory {
    /// The first look at the Ganon in object slot `slot`: his place, heading and counter as RAM holds them.
    fn seen(ram: &[u8], slot: usize) -> GanonMemory {
        GanonMemory {
            x: ram[OBJ_X + slot],
            y: ram[OBJ_Y + slot],
            dir: ram[OBJ_DIR + slot],
            counter: ram[WIZZROBE_TURN_COUNTER + slot],
            since: 0,
            corrections: 0,
            fighting: ram[GANON_SCENE_PHASE] >= 2,
            walked: if ram[GANON_SCENE_PHASE] >= 2 { u32::from(ram[WIZZROBE_TURN_COUNTER + slot]) } else { 0 },
        }
    }

    /// One step of his hidden walk (asm:Ganon_MoveAndShoot's call of asm:Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile
    /// with ObjRemDistance 1): `link` is Link's place that frame (his update runs before the monsters'), `tiles`
    /// PRG-RAM (the room's tiles; without them no wall is tested).
    fn walk(&mut self, ram: &[u8], tiles: Option<&[u8]>, link: (u8, u8)) {
        self.counter = self.counter.wrapping_add(1);
        if self.counter & 0x3F == 0 {
            let dir = if self.counter & 0x40 != 0 {
                if self.y >= link.1 { 8 } else { 4 }
            } else if self.x >= link.0 {
                2
            } else {
                1
            };
            if dir != self.dir {
                // asm:Wizzrobe_Blue_AlignWithNearestSquare.
                self.dir = dir;
                self.x = self.x.wrapping_add(8) & 0xF0;
                self.y = (self.y.wrapping_add(8) & 0xF0).wrapping_sub(3);
            }
        }
        self.step();
        if self.dir != 0 && wizzrobe_wall(ram, tiles, self.x, self.y, self.dir) {
            // Both axes reversed, and the step taken back.
            if self.dir & 0x0C != 0 {
                self.dir ^= 0x0C;
            }
            if self.dir & 0x03 != 0 {
                self.dir ^= 0x03;
            }
            self.step();
        }
        self.since += 1;
        self.walked += 1;
    }

    /// asm:Wizzrobe_Blue_Move for a cardinal heading.
    fn step(&mut self) {
        match self.dir {
            1 => self.x = self.x.wrapping_add(1),
            2 => self.x = self.x.wrapping_sub(1),
            4 => self.y = self.y.wrapping_add(1),
            8 => self.y = self.y.wrapping_sub(1),
            _ => {}
        }
    }
}

/// The tile a Wizzrobe (or Ganon) at (`x`, `y`) heading `dir` tests is a wall it reverses off
/// (asm:Wizzrobe_GetCollidableTileForDir: the point moved by asm:Wizzrobe_TileTestOffsetsX/Y, then
/// asm:Tile_GetUnderObj, one tile at that point's X and Y + `$0B`; asm:Wizzrobe_Blue_MoveAndCheckTile: at or above
/// RoomFirstUnwalkableTile and neither a block, `$B0-$B3`, nor water, `$F4` up, which he passes). False without the
/// tiles.
fn wizzrobe_wall(ram: &[u8], tiles: Option<&[u8]>, x: u8, y: u8, dir: u8) -> bool {
    let Some(tiles) = tiles else { return false };
    let (ox, oy): (u8, u8) = match dir {
        1 => (0x0F, 0x04),
        2 => (0x00, 0x04),
        4 => (0x04, 0x08),
        8 => (0x04, 0xF8),
        _ => return false,
    };
    let (tx, ty) = (x.wrapping_add(ox), y.wrapping_add(oy).wrapping_add(0x0B));
    let row = (ty.wrapping_sub(0x40) >> 3) as usize;
    let column = (tx >> 3) as usize;
    let tile = tiles.get(PLAY_AREA_TILES + column * 22 + row).copied().unwrap_or(0);
    tile >= ram[FIRST_UNWALKABLE] && tile & 0xFC != 0xB0 && tile < 0xF4
}

/// One watched frame of the Ganon in object slot `slot` ([`GanonMemory`]): `prev` the slot's bytes the frame before,
/// `fireball` the place of a fireball made on this frame.
fn ganon_frame(g: &mut GanonMemory, ram: &[u8], tiles: Option<&[u8]>, slot: usize, prev: &Prev, tick: Tick, fireball: Option<(u8, u8)>) {
    if !tick.updates {
        return;
    }
    let fight = ram[GANON_SCENE_PHASE] >= 2;
    let began = fight && !g.fighting;
    g.fighting = fight;
    let (state, timer) = (ram[OBJ_STATE + slot], ram[OBJ_TIMER + slot]);
    if !fight || began || ram[GANON_DYING_COUNT + slot] != 0 || state != 0 || timer >= 2 {
        // Drawn (the scene, dying, brown, shown after a hit): where he is is seen. The scene is his spawn, and his
        // fight starts from it with the heading and counter his init left (none, 0) on the frame after the one that
        // ended the scene.
        (g.x, g.y, g.since) = (ram[OBJ_X + slot], ram[OBJ_Y + slot], 0);
        if !fight || began {
            (g.dir, g.counter, g.walked) = (ram[OBJ_DIR + slot], ram[WIZZROBE_TURN_COUNTER + slot], 0);
        }
        return;
    }
    if timer == 1 || prev.state != 0 {
        // A hit's show ended (his timer's last frame) or the brown phase did: he jumped, and does not move this frame.
        (g.x, g.y, g.since) = (GANON_START_XS[usize::from(ram[FRAME_COUNTER] & 1)], GANON_START_Y, 0);
        return;
    }
    g.walk(ram, tiles, (ram[OBJ_X], ram[OBJ_Y]));
    if let Some((fx, fy)) = fireball {
        let at = (fx.wrapping_sub(FIREBALL_OFFSET_X), fy);
        if at != (g.x, g.y) {
            g.corrections += 1;
        }
        (g.x, g.y, g.since) = (at.0, at.1, 0);
    }
}

/// The event that set a Goriya's ObjTimer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GoriyaEvent {
    /// The catch of its boomerang: `$30`, `$50` or `$70` ([`shooter::CATCH_TIMERS`]), drawn by a random byte.
    #[default]
    Catch,
    /// The end of its spawn cloud: 6 (asm:Obj_AnimateMetastate).
    Cloud,
}

/// A Goriya's memory since the event that set its timer: for each timer the event could have drawn
/// ([`GoriyaMemory::hypotheses`]), the frames in a row on which it could have thrown with that timer (every other
/// condition of the throw held: [`goriya_able`]) and the chance it would have thrown in none of the earlier runs.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GoriyaMemory {
    pub event: GoriyaEvent,
    /// Frames since the event (1 the frame after it).
    pub since: u32,
    /// In its spawn cloud or waiting for its boomerang: no timer runs toward a throw yet.
    pub idle: bool,
    pub run: [u32; 3],
    pub survived: [f32; 3],
}

impl Default for GoriyaMemory {
    fn default() -> Self {
        GoriyaMemory { event: GoriyaEvent::Catch, since: 0, idle: false, run: [0; 3], survived: [1.0; 3] }
    }
}

impl GoriyaMemory {
    fn after(event: GoriyaEvent) -> GoriyaMemory {
        GoriyaMemory { event, ..GoriyaMemory::default() }
    }

    /// The timers the event could have set, with their chances.
    pub fn hypotheses(&self) -> &'static [(u8, f32)] {
        match self.event {
            GoriyaEvent::Catch => &shooter::CATCH_TIMERS,
            GoriyaEvent::Cloud => &[(shooter::CLOUD_TIMER, 1.0)],
        }
    }
}

/// A blue Wizzrobe's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WizzrobeMemory {
    /// Frames since its walking phase began (it landed, or stood and walked on: ObjTimer reloaded); held while the
    /// clock is (2.0.3.0: it walks no frame then, asm:Wizzrobe_Blue_Update).
    pub walked: u32,
    /// Its step counter is known: it spawned since the room was entered (asm:Room_EnterCommon zeroes it), or a turn of
    /// the counter that changed its facing has been seen; from then on a player who counts its steps knows when the
    /// next comes and on which axis (`crate::wizzrobe`).
    pub turn_seen: bool,
}

impl Slot {
    /// A slot watching an object of `kind` with `memory` (for tests and probes).
    pub fn new(kind: u8, memory: Memory) -> Slot {
        Slot { kind, memory, ..Slot::default() }
    }
}

/// The types asm:Wanderer_Update runs (Darknuts, Gibdo, Stalfos, Like-Like, Vire, Bubbles, Ghini): no update of
/// theirs counts the turn timer down or decides while shoved, stunned or under the clock. The others the rule
/// covers (Moblins, Octorocks, the blue Leever) enter asm:Wanderer_MoveAndTurn directly, which counts it every update.
fn wanderer_update(kind: u8) -> bool {
    matches!(kind, 0x0B | 0x0C | 0x30 | 0x2A | 0x17 | 0x12 | 0x2B..=0x2D | 0x21)
}

/// The chase target for flag 0 on the frame that left `ram`: the food when it attracts the room's monsters, else
/// Link's corner.
fn food(ram: &[u8]) -> Option<(u8, u8)> {
    let attracts = matches!(ram[ROOM_TEMPLATE_TYPE], 0x03..=0x0A | 0x12 | 0x1B | 0x1C);
    (attracts && ram[OBJ_STATE + FOOD_SLOT] & 0x80 != 0).then(|| (ram[OBJ_X + FOOD_SLOT], ram[OBJ_Y + FOOD_SLOT]))
}

impl Watch {
    /// Forgets everything (a load: the next frame starts every slot afresh).
    pub fn reset(&mut self) {
        *self = Watch::default();
    }

    /// The watch as its section of a state file ([`SECTION`]): [`SECTION_VERSION`], then every memory bit for bit.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = SECTION_VERSION.to_le_bytes().to_vec();
        out.extend(postcard::to_allocvec(self).expect("Watch serializes"));
        out
    }

    /// The version a [`SECTION`] section says it is, None for one too short to say.
    pub fn section_version(bytes: &[u8]) -> Option<u16> {
        bytes.first_chunk().map(|v| u16::from_le_bytes(*v))
    }

    /// The watch a [`SECTION`] section holds. A section of a version this build does not read is refused by name, not
    /// loaded as no watch (AGENTS.md: missing is an error, never "none"): a state whose memory would silently vanish
    /// is no state to start from. A section of this version that is not a whole watch is refused too: the file's
    /// checksum passed, so its writer was wrong.
    pub fn decode(bytes: &[u8]) -> Result<Watch, String> {
        let Some(version) = Watch::section_version(bytes) else {
            return Err("the watch's section is too short for its version".into());
        };
        if !SECTION_VERSIONS_READ.contains(&version) {
            return Err(format!(
                "the watch's section is version {version}, this build reads versions {SECTION_VERSIONS_READ:?} only"
            ));
        }
        let (watch, rest): (Watch, _) =
            postcard::take_from_bytes(&bytes[2..]).map_err(|e| format!("bad watch section: {e}"))?;
        if !rest.is_empty() {
            return Err("trailing bytes after the watch".into());
        }
        Ok(watch)
    }

    /// Whether a memory stands for the byte at CPU RAM `addr`: a monster slot's bytes the watch compares frame to
    /// frame or tracks the hidden value of (type, state, ObjTimer, metastate, facing, position, shoot timer, input
    /// direction, wish / step counter, grid offset, Gohma's eye, the turn timer), the chase state the belief is over,
    /// what the last frame's end told the next ([`Last`]; the frame counter is also what the shot beat counts on), and
    /// what the treasure carrier was seen by ([`treasure_on_monster`]: asm:CurLevel, asm:RoomId, the room item's
    /// ObjDir (asm:RoomItemId) and ObjState, the room flags of every level). A reset that writes one behind the
    /// watch's back (a load's override) leaves a memory of a room that is no longer there, so the watch is forgotten
    /// (`Session::load_watched`). Link's own bytes (slot 0), his hearts and bag, the kill and drop counters and the
    /// random register are none of them: no memory is about them.
    pub fn remembers(addr: u16) -> bool {
        const PER_SLOT: [usize; 13] = [
            OBJ_TYPE,
            OBJ_STATE,
            OBJ_TIMER,
            OBJ_METASTATE,
            OBJ_DIR,
            OBJ_X,
            OBJ_Y,
            OBJ_SHOOT_TIMER,
            OBJ_INPUT_DIR,
            WIZZROBE_TURN_COUNTER,
            OBJ_GRID_OFFSET,
            GOHMA_EYE_OPEN_TIMER,
            OBJ_TURN_TIMER,
        ];
        const GLOBAL: [usize; 16] = [
            FRAME_COUNTER,
            PAUSE_STATE,
            SUBMENU_STATE,
            FLUTE_TIMER,
            ROOM_BRIGHTENING,
            GAME_MODE,
            IS_UPDATING_MODE,
            LONG_TIMER_CYCLE,
            chase::IS_CHASING_OTHER,
            chase::CHASE_X,
            chase::CHASE_Y,
            chase::CHASE_LONG_TIMER,
            CUR_LEVEL,
            ROOM_ID,
            OBJ_DIR + ROOM_ITEM_SLOT,
            OBJ_STATE + ROOM_ITEM_SLOT,
        ];
        // The room flags of levels 1-6 (`$6FF + room`) and 7-9 (`$77F + room`), rooms `$00-$7F`.
        const ROOM_FLAGS: std::ops::Range<usize> =
            crate::room_entry::ROOM_FLAGS_UW as usize..crate::room_entry::ROOM_FLAGS_UW_7_9 as usize + 0x80;
        let addr = usize::from(addr);
        GLOBAL.contains(&addr)
            || ROOM_FLAGS.contains(&addr)
            || PER_SLOT.iter().any(|&table| (table + 1..=table + SLOTS).contains(&addr))
    }

    /// The memory of RAM object slot `slot` (1-11; any other slot has none).
    pub fn slot(&self, slot: usize) -> Slot {
        if (1..=SLOTS).contains(&slot) { self.slots[slot - 1] } else { Slot::default() }
    }

    /// **The slot-1 monster is known to carry the room's treasure** (schema 12; the owner, Nov 30: which Gibdo or
    /// Stalfos cannot drop is "hidden knowledge to the player and should be hidden knowledge to the agent"): a player
    /// saw the room's treasure on the Stalfos or Gibdo in object slot 1 in this visit ([`treasure_on_monster`]), on
    /// the frame that left `ram` or on an earlier frame watched. Seen once, it holds for the rest of the visit, after
    /// the treasure is taken too; the visit ends with the first frame outside game mode 5 (a scroll, the stairs,
    /// Link's death: the room is entered anew, and its entering state decides again). The game gives that monster
    /// no drop in every room, carried treasure or not (asm:Drop_SetUpItem tests the slot and the type); only where a
    /// player saw the treasure on it does he know which monster that is. A watch never fed (a state loaded mid-room,
    /// a view decoded from RAM alone) answers by `ram`, a player's first look.
    pub fn treasure_carrier_seen(&self, ram: &[u8]) -> bool {
        ram[GAME_MODE] == MODE_PLAY && (self.treasure_carrier || treasure_on_monster(ram))
    }

    /// The belief over the chase target on the frame that left `ram` (one never fed: a player's first look).
    pub fn belief(&self, ram: &[u8]) -> Cow<'_, Belief> {
        if self.last.is_some() {
            Cow::Borrowed(&self.belief)
        } else {
            Cow::Owned(Belief::start((ram[OBJ_X], ram[OBJ_Y])))
        }
    }

    /// The chase target for flag 0 on the frame that left `ram`: the food the monsters are sent to, else Link's corner.
    pub fn link_target(ram: &[u8]) -> (u8, u8) {
        food(ram).unwrap_or((ram[OBJ_X], ram[OBJ_Y]))
    }

    /// The chase target the belief favours on the frame that left `ram` and its weight
    /// ([`crate::belief::Belief::favoured`]).
    pub fn chase_target(&self, ram: &[u8]) -> ((u8, u8), f32) {
        self.belief(ram).favoured(Watch::link_target(ram))
    }

    /// The beat of the Blue Wizzrobes' shots as a player has it (schema 12; the observation's `room_state`
    /// `shot_beat_known`, `shot_beat_time`): the frames since a Blue Wizzrobe's magic shot last left in this visit of
    /// the room, modulo [`SHOT_BEAT`]; None until one is seen. A Blue Wizzrobe shoots only on a frame whose
    /// asm:FrameCounter is a multiple of 32 (asm:Wizzrobe_Blue_TryShooting), so every later shot leaves on a frame
    /// that reads 0 here: the counter's phase, which nothing shows before a shot, is a player's from the first shot he
    /// sees, by counting. The counter runs on every frame the NMI runs, paused or not, and so does this count. A shot
    /// is seen when its object (`$58`) appears in a monster slot (a shot refused for want of a slot only sounds, and
    /// is not counted). Leaving play in the room (any game mode but 5: the scroll out, a cellar, a death) forgets it.
    /// A state file a session wrote carries it with the watch (`TFZSTATE` 7, kept by a load inside the room); a watch
    /// that starts with nothing saved (a version 6 state loaded mid-room) knows none on its first frame.
    pub fn beat(&self) -> Option<u8> {
        self.beat
    }

    /// The observation's memory of hidden-position objects ([`LastSeen`]) as the env last handed it over.
    pub fn last_seen(&self) -> &LastSeen {
        &self.last_seen
    }

    /// Ganon as a player who watched his fight knows him ([`GanonMemory`]), None in a room without him.
    pub fn ganon(&self) -> Option<&GanonMemory> {
        self.slots.iter().find_map(|s| match &s.memory {
            Memory::Ganon(g) if s.kind == GANON => Some(g),
            _ => None,
        })
    }

    /// Takes the observation's memory after an observation ([`LastSeen`]): the env's, after every one it builds.
    pub fn set_last_seen(&mut self, last_seen: LastSeen) {
        self.last_seen = last_seen;
    }

    /// Sets slot `slot`'s wish (tests).
    #[cfg(test)]
    pub(crate) fn set_wish(&mut self, slot: usize, wish: f32) {
        self.slots[slot - 1].wish = wish;
    }

    /// Sets the shot beat's count (tests).
    #[cfg(test)]
    pub(crate) fn set_beat(&mut self, beat: Option<u8>) {
        self.beat = beat;
    }

    /// One real frame: `ram` is CPU RAM as the frame left it, or CPU RAM and PRG-RAM (`crate::tables::RAM_SIZE`: the
    /// room's tiles too, which tell a blocked monster's turn from a decision's). A lag frame (the frame counter
    /// unmoved: the NMI did not run) changes nothing.
    pub fn frame(&mut self, ram: &[u8]) {
        let tiles = (ram.len() >= crate::tables::RAM_SIZE).then(|| &ram[0x800..]);
        self.frame_with_tiles(&ram[..0x800], tiles);
    }

    /// [`Watch::frame`] with CPU RAM and PRG-RAM apart (`executor::Machine::step`).
    pub fn frame_with_tiles(&mut self, ram: &[u8], tiles: Option<&[u8]>) {
        // Before the lag-frame test: a frame the NMI lost left the RAM as it was.
        self.treasure_carrier = self.treasure_carrier_seen(ram);
        let now = Last::read(ram);
        let tick = match self.last {
            Some(last) if last.counter == now.counter => return,
            Some(last) => Tick {
                timers: last.ticks(),
                long: last.ticks() && last.cycle == 0,
                updates: last.play
                    && now.play
                    && last.submenu == 0
                    && now.submenu == 0
                    && now.pause == 0
                    && last.brightening == 0
                    && (last.flute == 0 || (last.flute == 1 && last.ticks())),
                room: last.room && now.room,
            },
            None => Tick {
                timers: true,
                long: false,
                updates: now.play && now.ticks() && now.flute == 0 && now.brightening == 0,
                room: now.room,
            },
        };
        let first = self.last.is_none();
        self.last = Some(now);
        let link = (ram[OBJ_X], ram[OBJ_Y]);
        let food = food(ram);
        if first {
            self.belief = Belief::start(link);
        } else {
            self.belief.frame(tick.long, tick.updates, link, food);
        }
        let flag0 = food.unwrap_or(link);
        // The shot beat: forgotten outside play in the room, counted on with the frame counter (a lag frame returned
        // above), started over by every Blue Wizzrobe's shot made on this frame (below).
        self.beat = match self.beat {
            Some(since) if ram[GAME_MODE] == 5 => Some((since + 1) % SHOT_BEAT),
            _ => None,
        };
        // A fireball made on this frame (a new object of type `$56`): where Ganon is, 4 pixels left of it.
        let fireball = (1..=SLOTS)
            .find(|&slot| ram[OBJ_TYPE + slot] == BOSS_FIREBALL && self.slots[slot - 1].kind != BOSS_FIREBALL)
            .map(|slot| (ram[OBJ_X + slot], ram[OBJ_Y + slot]));
        for slot in 1..=SLOTS {
            let s = &mut self.slots[slot - 1];
            let kind = ram[OBJ_TYPE + slot];
            // A new object, or a spawn cloud starting (asm:Obj_SetTypeAndClear: metastate 1; the same type in the next
            // room's slot, which the room's entry cleared): a monster spawned since the room was entered starts with
            // its turn timer, its wish and a blue Wizzrobe's step counter at 0; one first seen on the watch's first
            // frame, as nothing is known.
            let respawned = s.prev.metastate == 0 && (1..=3).contains(&ram[OBJ_METASTATE + slot]);
            if kind == BLUE_MAGIC_SHOT && kind != s.kind && !first && ram[GAME_MODE] == 5 {
                self.beat = Some(0);
            }
            if kind != s.kind || respawned {
                *s = Slot {
                    kind,
                    memory: Memory::new(kind, ram, slot, !first),
                    turn: TurnMemory { out: !first, ..TurnMemory::default() },
                    wish: if first { 0.5 } else { 0.0 },
                    prev: Prev::read(ram, slot),
                };
                continue;
            }
            if tick.updates {
                decide(s, &mut self.belief, ram, tiles, slot, flag0);
                shot(s, ram, slot, tick);
            }
            match &mut s.memory {
                Memory::Ganon(g) => ganon_frame(g, ram, tiles, slot, &s.prev, tick, fireball),
                // A Ganon watched before his memory existed (a version 1 section): a first look now.
                Memory::None if kind == GANON => s.memory = Memory::Ganon(GanonMemory::seen(ram, slot)),
                memory => memory.frame(kind, ram, slot, &s.prev, tick, &mut s.wish),
            }
            s.prev = Prev::read(ram, slot);
        }
    }
}

/// The wish after a shot: a Goriya waiting for its boomerang, a walking shooter whose shot left (its shoot timer
/// stepped onto `$10` with room for it) cleared it (asm:Shooter_ShootIfWanted).
fn shot(s: &mut Slot, ram: &[u8], slot: usize, tick: Tick) {
    let kind = ram[OBJ_TYPE + slot];
    let thrown = matches!(kind, GORIYA_BLUE | GORIYA_RED) && ram[OBJ_STATE + slot] & 0x80 != 0;
    let fired = matches!(kind, 0x01..=0x04 | 0x07..=0x0A)
        && s.prev.shoot_timer == SHOT_LEAVES + 1
        && ram[OBJ_SHOOT_TIMER + slot] == SHOT_LEAVES
        && tick.room;
    if thrown || fired {
        s.wish = 0.0;
    }
}

/// One world update of a grid-point walker ([`chase::rule`]): its turn timer counts down (a wanderer), and on a grid
/// point its decision is weighed: the belief over the target by the chance each target gives what it did, its wish
/// and its turn timer by what that shows. A decision counts on the frame it arrives at the point (facing changed or
/// kept) and on a later frame there; a facing changed on a later frame is a blocked monster's turn when the way it
/// faced was blocked (asm:Walker_CheckTileCollision runs on a frame that starts on a grid point: [`blocked`]), which
/// reloads nothing and tells nothing, and counts as nothing when the tiles are not known.
fn decide(s: &mut Slot, belief: &mut Belief, ram: &[u8], tiles: Option<&[u8]>, slot: usize, flag0: (u8, u8)) {
    let Some(rule) = chase::rule(ram, slot) else {
        return;
    };
    // Schema 12: a Blue Leever under ground (ObjState 0: nothing of it is drawn,
    // asm:Burrower_AnimateDrawAndCheckCollisions) walks and turns on (asm:Leever_UpdateBlue): what it decides there,
    // and on the frame its mound shows (from a facing not seen), is no decision a player sees. It weighs nothing, and
    // its turn timer and wish are as a monster's first seen: nothing known.
    if ram[OBJ_TYPE + slot] == BLUE_LEEVER && (crate::object_rules::unseen(ram, slot) || s.prev.state == 0) {
        (s.turn, s.wish) = (TurnMemory::default(), 0.5);
        return;
    }
    // Its own update runs only from the frame after the cloud ends (asm:Obj_AnimateMetastate runs instead until then).
    if ram[OBJ_METASTATE + slot] != 0 || s.prev.metastate != 0 {
        return;
    }
    let kind = ram[OBJ_TYPE + slot];
    let held = ram[OBJ_SHOVE_DIR + slot] != 0 || ram[OBJ_STUN + slot] != 0 || ram[INV_CLOCK] != 0;
    if wanderer_update(kind) && held {
        return;
    }
    if let Rule::Wanderer(_) = rule {
        s.turn.since += 1;
    }
    let on_point =
        ram[OBJ_QSPEED + slot] != 0 && ram[OBJ_GRID_OFFSET + slot] & 0x0F == 0 && ram[OBJ_SHOVE_DIR + slot] == 0;
    if !on_point {
        return;
    }
    let arrival = s.prev.offset & 0x0F != 0;
    let (dir, before) = (ram[OBJ_DIR + slot], s.prev.dir);
    let turned = dir != before;
    let (mx, my) = (ram[OBJ_X + slot], ram[OBJ_Y + slot]);
    let searched = s.prev.input_dir & 0x0F == 0;
    if turned && !arrival && (searched || blocked(ram, tiles, mx, my, before) != Some(false)) {
        // A blocked monster's turn (or one the watch cannot tell from it); its decision ran after it from a facing
        // not seen. A wanderer with its turn timer known out reloaded it whatever it chose (a timer turn or the
        // homing one). The Goriya rule faced the target if it was within `$51` (the wish set) and kept the facing
        // the tile test gave otherwise (cleared): the wish is the belief's chance of the first.
        match rule {
            Rule::Wanderer(_) if s.turn.out => (s.wish, s.turn) = (1.0, TurnMemory::default()),
            Rule::Wanderer(_) => {}
            Rule::Goriya => {
                let facing = |(tx, ty): (u8, u8)| chase::goriya_facing(tx, ty, mx, my);
                let set = belief.expect(flag0, |t| f32::from(facing(t) == Some(dir)));
                let any = belief.expect(flag0, |t| f32::from(facing(t).is_none_or(|d| d == dir)));
                s.wish = if any > 0.0 { (set / any).min(1.0) } else { 0.0 };
            }
        }
        return;
    }
    match rule {
        Rule::Wanderer(rate) => {
            let p = (rate as f32 + 1.0) / 256.0;
            let out = if s.turn.out { 1.0 } else { chase::timer_turn_chance(&s.turn, 0) };
            let like = |(tx, ty): (u8, u8)| {
                let home = chase::homing(tx, ty, mx, my);
                let ph = if home.is_some() { p } else { 0.0 };
                let timed = chase::timer_turn(before, tx, ty, mx, my);
                ph * f32::from(home == Some(dir))
                    + (1.0 - ph) * (out * f32::from(timed == dir) + (1.0 - out) * f32::from(dir == before))
            };
            if turned {
                s.wish = 1.0;
                s.turn = TurnMemory::default();
            } else {
                let kept = belief.expect(flag0, like);
                let same = belief.expect(flag0, |(tx, ty)| {
                    if chase::homing(tx, ty, mx, my) == Some(before) { p } else { 0.0 }
                });
                s.wish = if kept > 0.0 { (same / kept).min(1.0) } else { 0.0 };
                // Kept with the timer known out, the homing turn onto its facing reloaded it, unseen but certain; kept
                // where that homing turn is more likely than not (the target in line ahead), read as a reload too.
                s.turn = if s.turn.out || s.wish >= 0.5 {
                    TurnMemory::default()
                } else {
                    TurnMemory { quiet: Some(s.turn.since), ..s.turn }
                };
            }
            belief.weigh(flag0, like);
        }
        Rule::Goriya => {
            let like = |(tx, ty): (u8, u8)| match chase::goriya_facing(tx, ty, mx, my) {
                Some(d) => f32::from(d == dir),
                None => f32::from(dir == before),
            };
            s.wish = if turned {
                1.0
            } else {
                let kept = belief.expect(flag0, like);
                let near = belief.expect(flag0, |(tx, ty)| {
                    f32::from(chase::goriya_facing(tx, ty, mx, my) == Some(before))
                });
                if kept > 0.0 { (near / kept).min(1.0) } else { 0.0 }
            };
            belief.weigh(flag0, like);
        }
    }
}

/// asm:RoomBoundLeft/Right/Up/Down ($346-$349), asm:RoomFirstUnwalkableTile ($34A), asm:CurLevel ($10).
const ROOM_BOUNDS: usize = 0x346;
const FIRST_UNWALKABLE: usize = 0x34A;
const CUR_LEVEL: usize = 0x10;
/// The play area's tiles, 22 rows a column, at PRG-RAM `$6530` (asm:Tile_PlayAreaColumnAddrs): an offset into
/// PRG-RAM.
const PLAY_AREA_TILES: usize = 0x530;
/// The overworld tiles above the threshold that walk as `$26` (asm:Tile_WalkableTilesOW).
const OW_WALKABLE_TILES: [u8; 9] = [0x8D, 0x91, 0x9C, 0xAC, 0xAD, 0xCC, 0xD2, 0xD5, 0xDF];

/// A monster on a grid point at (`x`, `y`) moving `dir` is stopped there: the room's bound (asm:Room_BoundDir) or
/// the tile ahead (asm:Tile_GetAheadOfObj, asm:Tile_GetAtObjOffset: the hotspot (X, Y + $0B) moved $10 up or left, 8
/// down, $10 right, no move past the screen's edge; two columns read going up or down, the higher tile kept; a tile at
/// or above RoomFirstUnwalkableTile blocks). `None` without the tiles (`tiles`: PRG-RAM). Tile objects and persons,
/// which also stop a walker, are not tested.
fn blocked(ram: &[u8], tiles: Option<&[u8]>, x: u8, y: u8, dir: u8) -> Option<bool> {
    let tiles = tiles?;
    let b = &ram[ROOM_BOUNDS..ROOM_BOUNDS + 4];
    let bound = match dir {
        2 => x < b[0],
        1 => x >= b[1],
        8 => y < b[2],
        4 => y >= b[3],
        _ => false,
    };
    if bound {
        return Some(true);
    }
    let hot = y.wrapping_add(0x0B);
    let (tx, ty) = match dir {
        8 => (x, hot.wrapping_sub(0x10)),
        4 if hot < 0xDD => (x, hot.wrapping_add(8)),
        1 if x < 0xF0 => (x.wrapping_add(0x10), hot),
        2 if x >= 0x10 => (x.wrapping_sub(0x10), hot),
        _ => (x, hot),
    };
    let row = (ty.wrapping_sub(0x40) >> 3) as usize;
    let read = |column: usize| tiles.get(PLAY_AREA_TILES + column * 22 + row).copied().unwrap_or(0);
    let column = (tx >> 3) as usize;
    let mut tile = read(column);
    if dir & 0x0C != 0 {
        tile = tile.max(read(column + 1));
    }
    if ram[CUR_LEVEL] == 0 && OW_WALKABLE_TILES.contains(&tile) {
        tile = 0x26;
    }
    Some(tile >= ram[FIRST_UNWALKABLE])
}

impl Memory {
    /// The memory of an object first seen this frame (`spawned`: since the room was entered, not on the watch's first
    /// frame).
    fn new(kind: u8, ram: &[u8], slot: usize, spawned: bool) -> Memory {
        match kind {
            GORIYA_BLUE | GORIYA_RED => {
                let idle = ram[OBJ_METASTATE + slot] != 0 || ram[OBJ_STATE + slot] & 0x80 != 0;
                Memory::Goriya(GoriyaMemory { idle, ..GoriyaMemory::default() })
            }
            k if RED_WALKERS.contains(&k) => Memory::Roller { run: 0 },
            AQUAMENTUS => Memory::Aquamentus { since: 0, cloud: ram[OBJ_METASTATE + slot] != 0 },
            BLUE_WIZZROBE => Memory::Wizzrobe(WizzrobeMemory { walked: 0, turn_seen: spawned }),
            // A Gohma spawned since the room was entered has its counter at 0 (asm:Room_EnterCommon zeroes `$042C`):
            // its eye opens on its first update, so read it as past every reload.
            GOHMA_BLUE | GOHMA_RED => Memory::Gohma { since: if spawned { 2 * 0x100 } else { 0 } },
            GANON => Memory::Ganon(GanonMemory::seen(ram, slot)),
            _ => Memory::None,
        }
    }

    fn frame(&mut self, kind: u8, ram: &[u8], slot: usize, prev: &Prev, tick: Tick, wish: &mut f32) {
        match self {
            Memory::None => {}
            Memory::Goriya(g) => goriya_frame(g, kind, ram, slot, prev, tick, wish),
            Memory::Roller { run } => {
                // asm:Shooter_RunShootTimer: with the shoot timer at 0, the wish set and no invincibility a stand
                // starts on a frame whose `Random,X` passes; it did not start on this one. The wish as its decisions
                // show it (more likely set than not), not the byte. A frozen frame rolls nothing.
                if tick.updates {
                    let able = ram[OBJ_METASTATE + slot] == 0
                        && ram[OBJ_SHOOT_TIMER + slot] == 0
                        && *wish >= 0.5
                        && ram[OBJ_INVINCIBILITY + slot] == 0;
                    *run = if able { *run + 1 } else { 0 };
                }
            }
            Memory::Aquamentus { since, cloud } => {
                let timer = ram[OBJ_TIMER + slot];
                if ram[OBJ_METASTATE + slot] != 0 {
                    (*since, *cloud) = (0, true);
                } else if prev.metastate != 0 {
                    // The cloud's end leaves the timer at 6 (asm:Obj_AnimateMetastate).
                    (*since, *cloud) = (0, true);
                } else if timer > prev.timer {
                    // A volley reloads it (asm:Aquamentus_Shoot).
                    (*since, *cloud) = (0, false);
                } else if tick.timers {
                    *since += 1;
                }
            }
            Memory::Wizzrobe(w) => {
                let timer = ram[OBJ_TIMER + slot];
                if timer > prev.timer {
                    // A walking phase began (asm:Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer).
                    w.walked = 0;
                } else if tick.timers && ram[INV_CLOCK] == 0 {
                    // Under the clock its timer runs on but it does not walk (2.0.3.0, the owner, Dec 4: "a frozen
                    // Wizzrobe's timer held").
                    w.walked += 1;
                }
                let counter = ram[WIZZROBE_TURN_COUNTER + slot];
                // A step of the counter onto a multiple of $40 turned it toward Link
                // (asm:Wizzrobe_Blue_TurnTowardLink);
                // seen when the facing changed with it, while it walks (not the landing's turn).
                if counter != prev.counter && counter & 0x3F == 0 && timer >= 0x10 && ram[OBJ_DIR + slot] != prev.dir {
                    w.turn_seen = true;
                }
            }
            Memory::Gohma { since } => {
                // Its eye begins to open (the open timer loaded) when the counter reloads.
                if ram[GOHMA_EYE_OPEN_TIMER + slot] > prev.eye_open {
                    *since = 0;
                } else if tick.updates {
                    *since += 1;
                }
            }
            // Watched with the frame's fireballs and tiles (`ganon_frame`).
            Memory::Ganon(_) => {}
        }
    }
}

/// Every condition of a Goriya's throw but its ObjTimer, its wish and a red one's random byte held on the frame that
/// left `ram` (asm:Goriya_Update, asm:Walker_SetInputDirAndTryThrowBoomerang, asm:Shooter_ShootLimited): live, not
/// waiting for its boomerang, not shoved (its update returns while a shove runs), no clock, no stun, and `room` (a free
/// monster slot and fewer than 4 counted shots: [`Tick::room`]).
fn goriya_able(ram: &[u8], slot: usize, room: bool) -> bool {
    ram[OBJ_METASTATE + slot] == 0
        && ram[OBJ_STATE + slot] & 0x80 == 0
        && ram[OBJ_SHOVE_DIR + slot] == 0
        && ram[INV_CLOCK] == 0
        && ram[OBJ_STUN + slot] == 0
        && room
}

/// One frame of a Goriya's memory. A blue one throws on the first frame it may (no roll): each able frame it does not
/// throw ([`goriya_able`], every condition but the timer and the wish) weighs each timer the catch could have drawn by
/// the chance it would not have thrown under it (1 − the wish, [`Slot::wish`], when that timer is out) and the wish by
/// the chance of no throw (it was clear, or every timer still possible not out yet): a wish seen set rules a timer out
/// at once, one in doubt is shown clear as the frames pass. A red one counts the frames in a row it could have thrown
/// (the wish more likely set than not) for its gate's survival ([`shooter::Gate::survival`]).
fn goriya_frame(g: &mut GoriyaMemory, kind: u8, ram: &[u8], slot: usize, prev: &Prev, tick: Tick, wish: &mut f32) {
    let metastate = ram[OBJ_METASTATE + slot];
    let waiting = ram[OBJ_STATE + slot] & 0x80 != 0;
    if metastate != 0 {
        *g = GoriyaMemory { idle: true, ..GoriyaMemory::default() };
        return;
    }
    if (1..=3).contains(&prev.metastate) {
        *g = GoriyaMemory::after(GoriyaEvent::Cloud);
        return;
    }
    if waiting {
        // It threw (or still waits): the catch starts its next timer.
        g.idle = true;
        return;
    }
    if prev.state & 0x80 != 0 {
        *g = GoriyaMemory::after(GoriyaEvent::Catch);
        return;
    }
    g.idle = false;
    if tick.timers {
        g.since += 1;
    }
    if !tick.updates {
        return;
    }
    let gate = shooter::goriya_gate(kind);
    let able = goriya_able(ram, slot, tick.room);
    if gate == shooter::Gate::Always {
        if !able {
            return;
        }
        let (mut total, mut out) = (0f32, 0f32);
        for (k, &(timer, chance)) in g.hypotheses().iter().enumerate() {
            let w = chance * g.survived[k];
            total += w;
            if g.since >= timer as u32 {
                out += w;
                g.survived[k] *= 1.0 - *wish;
            }
        }
        // Every timer ruled out (the watch missed the event) reads as run out. A wish seen set that every timer
        // contradicts stays set: the watch missed something, not the turn it saw.
        let out = if total > 0.0 { out / total } else { 1.0 };
        let none = 1.0 - *wish * out;
        if none > 0.0 {
            *wish *= (1.0 - out) / none;
        }
        return;
    }
    let able = able && *wish >= 0.5;
    for (k, &(timer, _)) in g.hypotheses().iter().enumerate() {
        if able && g.since >= timer as u32 {
            g.run[k] += 1;
        } else {
            if g.run[k] > 0 {
                g.survived[k] *= gate.survival(g.run[k]);
            }
            g.run[k] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shooter::Gate;

    /// One frame the NMI ran: the frame counter moves, then the watch sees `r`.
    fn step(w: &mut Watch, r: &mut [u8]) {
        r[FRAME_COUNTER] = r[FRAME_COUNTER].wrapping_add(1);
        w.frame(r);
    }

    /// An empty room in play (mode 5).
    fn play() -> Vec<u8> {
        let mut r = vec![0u8; 0x800];
        (r[GAME_MODE], r[IS_UPDATING_MODE]) = (5, 1);
        r
    }

    /// A Goriya of `kind` in slot 1 just after its catch (ObjTimer `$30`), nothing else in the room.
    fn caught(kind: u8) -> (Watch, Vec<u8>) {
        let mut r = play();
        r[OBJ_TYPE + 1] = kind;
        r[OBJ_STATE + 1] = 0x80;
        let mut w = Watch::default();
        step(&mut w, &mut r);
        r[OBJ_STATE + 1] = 0;
        r[OBJ_TIMER + 1] = 0x30;
        step(&mut w, &mut r);
        (w, r)
    }

    fn goriya(w: &Watch) -> GoriyaMemory {
        match w.slot(1).memory {
            Memory::Goriya(g) => g,
            m => panic!("{m:?}"),
        }
    }

    #[test]
    fn a_catch_starts_the_goriyas_memory_and_able_frames_run_per_timer() {
        let (mut w, mut r) = caught(GORIYA_RED);
        assert_eq!(goriya(&w), GoriyaMemory::default());
        w.set_wish(1, 1.0);
        for _ in 0..100 {
            step(&mut w, &mut r);
        }
        let g = goriya(&w);
        // Able from frame 48 under the $30 timer, from 80 under $50, never yet under $70.
        assert_eq!((g.since, g.run), (100, [53, 21, 0]));
        // The wish cleared: each run ends, its no-throw chance kept.
        w.set_wish(1, 0.0);
        step(&mut w, &mut r);
        let g = goriya(&w);
        assert_eq!(g.run, [0, 0, 0]);
        assert!((g.survived[0] - Gate::RedGoriya.survival(53)).abs() < 1e-7 && g.survived[2] == 1.0);
        // A throw idles it and clears its wish; the next catch starts afresh.
        w.set_wish(1, 1.0);
        r[OBJ_STATE + 1] = 0x80;
        step(&mut w, &mut r);
        assert!(goriya(&w).idle);
        assert_eq!(w.slot(1).wish, 0.0);
        r[OBJ_STATE + 1] = 0;
        step(&mut w, &mut r);
        assert_eq!(goriya(&w), GoriyaMemory::default());
    }

    #[test]
    fn lag_frames_pauses_and_freezes_count_as_the_game_counts_them() {
        let (mut w, mut r) = caught(GORIYA_RED);
        w.set_wish(1, 1.0);
        for _ in 0..50 {
            step(&mut w, &mut r);
        }
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (50, 3));
        // A lag frame (the frame counter unmoved): nothing ran.
        w.frame(&r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (50, 3));
        // The flute is played: that frame's update ran (the run goes on); the next ones are frozen, the timers tick.
        r[FLUTE_TIMER] = 0x98;
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (51, 4));
        r[FLUTE_TIMER] = 0x97;
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (52, 4));
        // The flute timer at 1 when the frame begins: the NMI takes it to 0 and the world runs.
        r[FLUTE_TIMER] = 1;
        step(&mut w, &mut r);
        r[FLUTE_TIMER] = 0;
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (54, 5));
        // Paused: the pause frame runs no world; no timer ticks on the frame after (asm:Nmi_Isr@UpdateTimers reads the
        // state the frame before left); the unpause frame runs the world, its timers not ticked.
        r[PAUSE_STATE] = 1;
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (55, 5));
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (55, 5));
        r[PAUSE_STATE] = 0;
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (55, 6));
        // A candle starts brightening the room: that frame runs; the next does not.
        r[ROOM_BRIGHTENING] = 1;
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        assert_eq!((goriya(&w).since, goriya(&w).run[0]), (57, 7));
        r[ROOM_BRIGHTENING] = 0;
        // Four counted shots flying at the frame before: no room for it on this one, though one ended since.
        r[0x34C] = 4;
        step(&mut w, &mut r);
        r[0x34C] = 3;
        step(&mut w, &mut r);
        assert_eq!(goriya(&w).run[0], 0);
        step(&mut w, &mut r);
        assert_eq!(goriya(&w).run[0], 1);
    }

    #[test]
    fn a_new_object_in_the_slot_starts_a_new_memory_and_reset_forgets() {
        let (mut w, mut r) = caught(GORIYA_BLUE);
        r[OBJ_TYPE + 1] = 0x04;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Roller { run: 0 });
        assert_eq!(w.slot(1).wish, 0.0);
        w.set_wish(1, 1.0);
        r[OBJ_SHOOT_TIMER + 1] = 0;
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Roller { run: 2 });
        r[OBJ_SHOOT_TIMER + 1] = 0x11;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Roller { run: 0 });
        // Its shot leaves: the wish is cleared.
        r[OBJ_SHOOT_TIMER + 1] = 0x10;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).wish, 0.0);
        w.reset();
        assert_eq!(w, Watch::default());
    }

    /// Schema 12: the treasure seen on slot 1's Stalfos or Gibdo is remembered for the visit (after the pickup, over
    /// a lag frame and a pause), forgotten with the first frame outside game mode 5 and by a reset; a first look
    /// answers by the frame at hand. The item's own conditions are the game's (asm:Item_MoveAndDrawRoomItem).
    #[test]
    fn the_treasure_seen_on_the_slot_1_monster_is_remembered_for_the_visit() {
        // Level 5, room 0x66: a Gibdo in slot 1, the key (item $19) present and not taken.
        let mut r = play();
        (r[CUR_LEVEL], r[ROOM_ID], r[OBJ_TYPE + 1], r[OBJ_DIR + ROOM_ITEM_SLOT]) = (5, 0x66, GIBDO, 0x19);
        let flags = crate::room_entry::ROOM_FLAGS_UW as usize + 0x66;
        let mut w = Watch::default();
        assert!(treasure_on_monster(&r) && w.treasure_carrier_seen(&r), "a first look sees the key on it");
        let unseen: [(&str, &dyn Fn(&mut [u8])); 8] = [
            ("a Like-Like never drops: nothing to hide", &|r| r[OBJ_TYPE + 1] = 0x17),
            ("another type in slot 1", &|r| r[OBJ_TYPE + 1] = 0x0B),
            ("the Gibdo in slot 2", &|r| (r[OBJ_TYPE + 1], r[OBJ_TYPE + 2]) = (0, GIBDO)),
            ("hidden until the clear", &|r| r[OBJ_STATE + ROOM_ITEM_SLOT] = 0xFF),
            ("no item", &|r| r[OBJ_DIR + ROOM_ITEM_SLOT] = NO_ROOM_ITEM),
            ("taken", &|r| r[flags] = ITEM_TAKEN),
            ("the overworld", &|r| r[CUR_LEVEL] = 0),
            ("a scroll", &|r| r[GAME_MODE] = 7),
        ];
        for (what, write) in unseen {
            let mut other = r.clone();
            write(&mut other);
            assert!(!treasure_on_monster(&other) && !w.treasure_carrier_seen(&other), "{what}");
        }
        // A Stalfos carries it as a Gibdo does; levels 7-9 keep their flags at $77F.
        let mut late = r.clone();
        (late[CUR_LEVEL], late[OBJ_TYPE + 1], late[flags]) = (7, STALFOS, ITEM_TAKEN);
        assert!(treasure_on_monster(&late));
        late[crate::room_entry::ROOM_FLAGS_UW_7_9 as usize + 0x66] = ITEM_TAKEN;
        assert!(!treasure_on_monster(&late));

        step(&mut w, &mut r);
        // Link takes the key: the flag is set and nothing is drawn on the Gibdo any more.
        r[flags] = ITEM_TAKEN;
        assert!(!treasure_on_monster(&r) && !Watch::default().treasure_carrier_seen(&r));
        step(&mut w, &mut r);
        assert!(w.treasure_carrier_seen(&r), "seen before the pickup");
        w.frame(&r);
        r[PAUSE_STATE] = 1;
        step(&mut w, &mut r);
        r[PAUSE_STATE] = 0;
        step(&mut w, &mut r);
        assert!(w.treasure_carrier_seen(&r), "a lag frame and a pause change nothing");
        // The Gibdo dies: still known (its slot is what the carriers ask about).
        r[OBJ_TYPE + 1] = 0;
        step(&mut w, &mut r);
        assert!(w.treasure_carrier_seen(&r));
        let kept = w.clone();
        // Link leaves and comes back (the key taken, the Gibdos back): the entering state decides again.
        r[GAME_MODE] = 6;
        step(&mut w, &mut r);
        assert!(!w.treasure_carrier_seen(&r));
        (r[GAME_MODE], r[OBJ_TYPE + 1]) = (5, GIBDO);
        step(&mut w, &mut r);
        assert!(!w.treasure_carrier_seen(&r), "taken on an earlier visit: no Gibdo is known");
        assert!(kept.treasure_carrier_seen(&r), "a copy taken in the visit keeps what was seen");
        let mut reset = kept;
        reset.reset();
        assert!(!reset.treasure_carrier_seen(&r));
    }

    #[test]
    fn a_red_walkers_heat_does_not_read_its_wish_byte() {
        // Two games alike but for $412 after a grid point passed facing as before: the same memory.
        let mut a = play();
        a[OBJ_TYPE + 1] = 0x04;
        let mut w = Watch::default();
        step(&mut w, &mut a);
        a[OBJ_TYPE + 1] = 0x08;
        step(&mut w, &mut a);
        (a[OBJ_DIR + 1], a[OBJ_QSPEED + 1], a[OBJ_GRID_OFFSET + 1]) = (1, 0x20, 0x0F);
        (a[OBJ_X + 1], a[OBJ_Y + 1]) = (0x20, 0x5D);
        step(&mut w, &mut a);
        let mut b = a.clone();
        let mut wb = w.clone();
        a[OBJ_GRID_OFFSET + 1] = 0x10;
        b[OBJ_GRID_OFFSET + 1] = 0x10;
        b[0x412 + 1] = 1;
        for _ in 0..30 {
            step(&mut w, &mut a);
            step(&mut wb, &mut b);
            let (sa, sb) = (w.slot(1), wb.slot(1));
            assert_eq!((sa.memory, sa.turn, sa.wish), (sb.memory, sb.turn, sb.wish));
        }
    }

    #[test]
    fn a_walkers_turns_and_quiet_grid_points_are_kept() {
        let mut r = play();
        r[OBJ_TYPE + 2] = 0x0B; // a Darknut, walking up
        (r[OBJ_DIR + 2], r[OBJ_QSPEED + 2], r[OBJ_GRID_OFFSET + 2]) = (8, 0x20, 1);
        (r[OBJ_X], r[OBJ_Y], r[OBJ_X + 2], r[OBJ_Y + 2]) = (0x20, 0x5D, 0x80, 0x8D);
        let mut w = Watch::default();
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn, TurnMemory::default());
        for _ in 0..10 {
            step(&mut w, &mut r);
        }
        assert_eq!(w.slot(2).turn, TurnMemory { since: 10, quiet: None, out: false });
        // A grid point arrived at facing as before: its timer was not out there.
        r[OBJ_GRID_OFFSET + 2] = 0x10;
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn, TurnMemory { since: 11, quiet: Some(11), out: false });
        // A later frame there (half a pixel a frame) that turns: maybe a blocked monster's, not counted as a reload.
        r[OBJ_DIR + 2] = 2;
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn, TurnMemory { since: 12, quiet: Some(11), out: false });
        // The next one, arrived at turning: counting again from the turn, the wish set.
        r[OBJ_GRID_OFFSET + 2] = 0xF1;
        step(&mut w, &mut r);
        (r[OBJ_GRID_OFFSET + 2], r[OBJ_DIR + 2]) = (0xF0, 4);
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn, TurnMemory::default());
        assert_eq!(w.slot(2).wish, 1.0);
        // Stunned, shoved or under the clock its update does nothing: the timer does not count.
        r[OBJ_GRID_OFFSET + 2] = 0x01;
        r[OBJ_STUN + 2] = 0x10;
        step(&mut w, &mut r);
        r[OBJ_STUN + 2] = 0;
        r[OBJ_SHOVE_DIR + 2] = 2;
        step(&mut w, &mut r);
        r[OBJ_SHOVE_DIR + 2] = 0;
        r[INV_CLOCK] = 1;
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn.since, 0);
        r[INV_CLOCK] = 0;
        // Its spawn cloud counts nothing either.
        r[OBJ_METASTATE + 2] = 1;
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn.since, 0);
        // Paused: no update.
        r[OBJ_METASTATE + 2] = 0;
        r[PAUSE_STATE] = 1;
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        assert_eq!(w.slot(2).turn.since, 0);
    }

    #[test]
    fn with_the_tiles_a_turn_after_arriving_is_a_reload_unless_the_way_was_blocked() {
        use crate::tables::RAM_SIZE;
        // A dungeon room (bounds $21-$D0, $5E-$BD, tiles from $78 block); a Darknut walking up at half a pixel a frame
        // arrives at its grid point at (0x80, 0x8D) facing as before, then turns right on the next frame there.
        let room = |wall: bool| {
            let mut r = vec![0u8; RAM_SIZE];
            (r[GAME_MODE], r[IS_UPDATING_MODE], r[CUR_LEVEL]) = (5, 1, 1);
            r[ROOM_BOUNDS..ROOM_BOUNDS + 4].copy_from_slice(&[0x21, 0xD0, 0x5E, 0xBD]);
            r[FIRST_UNWALKABLE] = 0x78;
            if wall {
                // The tiles above it (row (0x8D + 0x0B - 0x10 - 0x40) / 8 = 9, columns 16 and 17).
                for column in [16, 17] {
                    r[0x800 + PLAY_AREA_TILES + column * 22 + 9] = 0x80;
                }
            }
            r[OBJ_TYPE + 1] = 0x0B;
            (r[OBJ_X + 1], r[OBJ_Y + 1], r[OBJ_DIR + 1], r[OBJ_QSPEED + 1], r[OBJ_GRID_OFFSET + 1]) =
                (0x80, 0x8D, 8, 0x20, 0x01);
            r[OBJ_INPUT_DIR + 1] = 8;
            let mut w = Watch::default();
            for _ in 0..5 {
                step(&mut w, &mut r);
            }
            r[OBJ_GRID_OFFSET + 1] = 0x10;
            step(&mut w, &mut r);
            assert_eq!(w.slot(1).turn, TurnMemory { since: 5, quiet: Some(5), out: false });
            r[OBJ_DIR + 1] = 1;
            step(&mut w, &mut r);
            w.slot(1).turn
        };
        // Open above: the turn was its decision's, a reload.
        assert_eq!(room(false), TurnMemory::default());
        // A wall above: the tile test turned it (asm:Walker_CheckTileCollision), no reload.
        assert_eq!(room(true), TurnMemory { since: 6, quiet: Some(5), out: false });
    }

    #[test]
    fn a_monster_spawned_in_the_room_starts_with_its_turn_timer_out() {
        let mut r = play();
        let mut w = Watch::default();
        step(&mut w, &mut r);
        r[OBJ_TYPE + 3] = 0x2A; // a Stalfos appears
        step(&mut w, &mut r);
        assert!(w.slot(3).turn.out && w.slot(3).wish == 0.0);
        // One seen on the watch's first frame: nothing known.
        let mut v = Watch::default();
        step(&mut v, &mut r);
        assert!(!v.slot(3).turn.out && v.slot(3).wish == 0.5);
    }

    #[test]
    fn the_chase_target_is_learned_from_the_decisions_seen() {
        // Link at the room's upper left, his mirror at the lower right. A Darknut arriving at a grid point on Link's
        // column, its timer known out, turns up toward him: only flag 0 explains it (the mirror is below and right).
        let mut r = play();
        (r[OBJ_X], r[OBJ_Y]) = (0x30, 0x5D);
        let mut w = Watch::default();
        step(&mut w, &mut r);
        assert!((w.belief(&r).other() - 0.5).abs() < 1e-6);
        r[OBJ_TYPE + 1] = 0x0B;
        (r[OBJ_X + 1], r[OBJ_Y + 1], r[OBJ_DIR + 1]) = (0x30, 0x9D, 1);
        (r[OBJ_QSPEED + 1], r[OBJ_GRID_OFFSET + 1]) = (0x20, 0x0F);
        step(&mut w, &mut r);
        step(&mut w, &mut r);
        (r[OBJ_GRID_OFFSET + 1], r[OBJ_DIR + 1]) = (0x10, 8);
        step(&mut w, &mut r);
        assert!(w.belief(&r).other() < 0.03, "{}", w.belief(&r).other());
        let (target, mass) = w.chase_target(&r);
        assert!(target == (0x30, 0x5D) && mass > 0.97, "{target:?} {mass}");
        // The flag's own bytes are never read.
        let mut s = r.clone();
        (s[0x60], s[0x61], s[0x62], s[0x4A]) = (1, 0xCF, 0xA2, 5);
        assert_eq!(w.chase_target(&s), w.chase_target(&r));
    }

    #[test]
    fn gohmas_memory_counts_from_the_last_opening_of_its_eye() {
        let mut r = play();
        r[OBJ_TYPE + 1] = GOHMA_BLUE;
        let mut w = Watch::default();
        for _ in 0..11 {
            step(&mut w, &mut r);
        }
        assert_eq!(w.slot(1).memory, Memory::Gohma { since: 10 });
        // The counter ran out: the open timer loaded ($80), the counter reloaded on this frame.
        r[GOHMA_EYE_OPEN_TIMER + 1] = 0x80;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Gohma { since: 0 });
        r[GOHMA_EYE_OPEN_TIMER + 1] = 0x7F;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).memory, Memory::Gohma { since: 1 });
    }

    /// Schema 12: the shot beat is a player's from the first Blue Wizzrobe's shot he sees leave in the room, counted on
    /// with the frame counter, and forgotten when he leaves.
    #[test]
    fn the_shot_beat_runs_from_a_shot_seen_and_is_forgotten_on_leaving_the_room() {
        let mut r = play();
        r[OBJ_TYPE + 1] = BLUE_WIZZROBE;
        // A shot already flying on the watch's first frame was not seen leaving.
        r[OBJ_TYPE + 5] = BLUE_MAGIC_SHOT;
        let mut w = Watch::default();
        for _ in 0..40 {
            step(&mut w, &mut r);
            assert_eq!(w.beat(), None);
        }
        // A Red Wizzrobe's shot ($59) is not on the beat (it leaves at its ObjState $B0).
        r[OBJ_TYPE + 6] = 0x59;
        step(&mut w, &mut r);
        assert_eq!(w.beat(), None);
        // A Blue one's leaves: the beat is known, 0 on that frame, and counts every frame the NMI runs.
        r[OBJ_TYPE + 11] = BLUE_MAGIC_SHOT;
        step(&mut w, &mut r);
        assert_eq!(w.beat(), Some(0));
        for k in 1..=70u8 {
            step(&mut w, &mut r);
            assert_eq!(w.beat(), Some(k % SHOT_BEAT));
        }
        // A lag frame (the frame counter unmoved) is no frame; a paused one is (asm:FrameCounter counts on).
        w.frame(&r);
        assert_eq!(w.beat(), Some(70 % SHOT_BEAT));
        r[PAUSE_STATE] = 1;
        step(&mut w, &mut r);
        assert_eq!(w.beat(), Some(71 % SHOT_BEAT));
        r[PAUSE_STATE] = 0;
        // The next shot seen starts the count over (it left on the beat: the count read 0 anyway in a real game).
        r[OBJ_TYPE + 10] = BLUE_MAGIC_SHOT;
        step(&mut w, &mut r);
        assert_eq!(w.beat(), Some(0));
        // Saved and read back (the watch's section of a state file) mid-count, it counts on alike.
        for _ in 0..5 {
            step(&mut w, &mut r);
        }
        let mut saved = Watch::decode(&w.encode()).unwrap();
        assert_eq!(saved.beat(), Some(5));
        for _ in 0..40 {
            step(&mut w, &mut r);
            saved.frame(&r);
            assert_eq!(saved.beat(), w.beat());
        }
        // Leaving play in the room (the scroll out, mode 7) forgets it; the next room starts unknown.
        r[GAME_MODE] = 7;
        step(&mut w, &mut r);
        assert_eq!(w.beat(), None);
        r[GAME_MODE] = 5;
        step(&mut w, &mut r);
        assert_eq!(w.beat(), None);
        w.reset();
        assert_eq!(w, Watch::default());
    }

    /// Schema 12: a Blue Leever's turn at a grid point is a decision a player sees only while it is drawn. Out of the
    /// ground the turn up at Link settles the chase flag (as a Darknut's,
    /// `the_chase_target_is_learned_from_the_decisions_seen`); under ground the same turn weighs nothing, and its turn
    /// timer and wish are as one first seen until the frame after its mound shows.
    #[test]
    fn a_blue_leever_under_ground_decides_unseen() {
        let turn = |leever: Option<u8>| {
            let mut r = play();
            (r[OBJ_X], r[OBJ_Y]) = (0x30, 0x5D);
            let mut w = Watch::default();
            step(&mut w, &mut r);
            if let Some(state) = leever {
                (r[OBJ_TYPE + 1], r[OBJ_STATE + 1]) = (BLUE_LEEVER, state);
                (r[OBJ_X + 1], r[OBJ_Y + 1], r[OBJ_DIR + 1]) = (0x30, 0x9D, 1);
                (r[OBJ_QSPEED + 1], r[OBJ_GRID_OFFSET + 1]) = (0x20, 0x0F);
            }
            step(&mut w, &mut r);
            step(&mut w, &mut r);
            if leever.is_some() {
                (r[OBJ_GRID_OFFSET + 1], r[OBJ_DIR + 1]) = (0x10, 8);
            }
            step(&mut w, &mut r);
            (w, r)
        };
        let (w, r) = turn(Some(3));
        assert!(w.belief(&r).other() < 0.03, "{}", w.belief(&r).other());
        assert_eq!((w.slot(1).turn, w.slot(1).wish), (TurnMemory::default(), 1.0));
        // Under ground: the belief is an empty room's, frame for frame.
        let (empty, e) = turn(None);
        let (mut w, mut r) = turn(Some(0));
        assert_eq!(*w.belief(&r), *empty.belief(&e));
        assert_eq!((w.slot(1).turn, w.slot(1).wish), (TurnMemory::default(), 0.5));
        // Its mound shows on a grid point with a facing turned since: not a turn seen (the facing before was not).
        (r[OBJ_STATE + 1], r[OBJ_DIR + 1]) = (1, 2);
        step(&mut w, &mut r);
        assert_eq!((w.slot(1).turn, w.slot(1).wish), (TurnMemory::default(), 0.5));
        // From the next frame it is watched as any wanderer: its updates count.
        r[OBJ_GRID_OFFSET + 1] = 0x11;
        step(&mut w, &mut r);
        assert_eq!(w.slot(1).turn.since, 1);
    }

    /// A watch that saw a room for a while: a red Goriya after its catch with runs under way, Aquamentus, a blue
    /// Wizzrobe, Gohma and a red walker, and the belief run on.
    fn watched() -> (Watch, Vec<u8>) {
        let (mut w, mut r) = caught(GORIYA_RED);
        w.set_wish(1, 1.0);
        (r[OBJ_TYPE + 2], r[OBJ_TYPE + 3], r[OBJ_TYPE + 4], r[OBJ_TYPE + 5]) =
            (AQUAMENTUS, BLUE_WIZZROBE, GOHMA_BLUE, RED_WALKERS[0]);
        for _ in 0..90 {
            step(&mut w, &mut r);
        }
        (w, r)
    }

    #[test]
    fn the_section_gives_the_watch_back_bit_for_bit_and_the_frames_go_on_alike() {
        let (mut w, mut r) = watched();
        assert!(matches!(w.slot(1).memory, Memory::Goriya(g) if g.run[0] > 0));
        assert!(matches!(w.slot(2).memory, Memory::Aquamentus { .. }) && matches!(w.slot(4).memory, Memory::Gohma { .. }));
        let bytes = w.encode();
        assert_eq!(Watch::section_version(&bytes), Some(SECTION_VERSION));
        let mut again = Watch::decode(&bytes).unwrap();
        assert_eq!(again, w);
        assert_eq!(again.encode(), bytes);
        for frame in 0..120 {
            if frame == 40 {
                r[OBJ_STATE + 1] = 0x80;
            }
            step(&mut w, &mut r);
            again.frame(&r);
            assert_eq!(again, w, "frame {frame}");
        }
        // One that never saw a frame comes back as that.
        assert_eq!(Watch::decode(&Watch::default().encode()).unwrap(), Watch::default());
    }

    #[test]
    fn a_section_of_another_version_or_a_damaged_one_is_refused() {
        let bytes = watched().0.encode();
        for version in [SECTION_VERSION + 1, 0] {
            let mut other = bytes.clone();
            other[..2].copy_from_slice(&version.to_le_bytes());
            assert_eq!(Watch::section_version(&other), Some(version));
            let refused = Watch::decode(&other).unwrap_err();
            assert!(refused.contains(&format!("version {version}, this build reads versions {SECTION_VERSIONS_READ:?}")));
        }
        assert_eq!(Watch::section_version(&bytes[..1]), None);
        assert!(Watch::decode(&bytes[..1]).unwrap_err().contains("too short"));
        assert!(Watch::decode(&bytes[..bytes.len() - 1]).unwrap_err().contains("bad watch section"));
        assert!(Watch::decode(&[&bytes[..], &[0]].concat()).unwrap_err().contains("trailing"));
    }

    /// Pins what a [`Watch`] with every kind of memory serializes to. A field added, removed, moved or retyped
    /// anywhere in it changes these bytes: bump [`SECTION_VERSION`] (a file of a version not in
    /// [`SECTION_VERSIONS_READ`] is then refused by name instead of being misread; keep the old one there only with a
    /// reader for it), then pin the new length and digest (the module doc, "Adding a memory").
    #[test]
    fn the_sections_layout_is_pinned() {
        let last = Last { counter: 7, pause: 0, submenu: 1, flute: 2, brightening: 0, play: true, cycle: 3, room: true };
        let mut types = [0; ENTITY_ROWS];
        let mut at = [None; ENTITY_ROWS];
        (types[0], types[3], at[0], at[3]) = (0x0F, 0x23, Some([112.0, 141.0]), Some([64.0, 93.0]));
        let last_seen = LastSeen { room: Some((0, false, 0x75)), types, at };
        let mut w = Watch {
            belief: Belief::start((0x70, 0x8D)),
            last: Some(last),
            beat: Some(13),
            treasure_carrier: true,
            last_seen,
            ..Watch::default()
        };
        let memories = [
            Memory::None,
            Memory::Goriya(GoriyaMemory {
                event: GoriyaEvent::Cloud,
                since: 300,
                idle: true,
                run: [1, 2, 3],
                survived: [0.5, 0.25, 1.0],
            }),
            Memory::Roller { run: 9 },
            Memory::Aquamentus { since: 70, cloud: true },
            Memory::Wizzrobe(WizzrobeMemory { walked: 40, turn_seen: true }),
            Memory::Gohma { since: 200 },
            Memory::Ganon(GanonMemory {
                x: 0x50,
                y: 0x5D,
                dir: 4,
                counter: 0x41,
                since: 17,
                corrections: 1,
                fighting: true,
                walked: 300,
            }),
        ];
        for (k, memory) in memories.into_iter().enumerate() {
            w.slots[k] = Slot {
                kind: k as u8 + 1,
                memory,
                turn: TurnMemory { since: 12, quiet: Some(5), out: k % 2 == 0 },
                wish: 0.75,
                prev: Prev {
                    state: 1,
                    timer: 2,
                    metastate: 3,
                    dir: 4,
                    counter: 5,
                    eye_open: 6,
                    offset: 7,
                    shoot_timer: 8,
                    input_dir: 9,
                },
            };
        }
        let bytes = w.encode();
        assert_eq!(Watch::decode(&bytes).unwrap(), w);
        // FNV-1a.
        let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        assert_eq!(
            (SECTION_VERSION, bytes.len(), digest),
            // Re-pinned once for 2.0.3.0's three fields (beat, treasure_carrier, last_seen) with SECTION_VERSION kept
            // at 1: no version 1 state was written before them (FableObs70). Version 2: `Memory::Ganon` (GanonScout).
            (2, 3377, 12_881_921_402_903_750_245),
            "what a Watch serializes to changed: bump SECTION_VERSION and pin the new bytes"
        );
        // A version 1 section (no Ganon memory) is version 1's bytes as pinned before, read as the same watch.
        w.slots[6] = Slot::default();
        let mut v1 = w.encode();
        v1[..2].copy_from_slice(&1u16.to_le_bytes());
        let digest = v1.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        assert_eq!((v1.len(), digest), (3367, 12_413_334_931_669_668_616), "version 1's bytes");
        assert_eq!(Watch::decode(&v1).unwrap(), w);
    }

    #[test]
    fn the_watch_remembers_the_monster_slots_and_the_chase_state_and_nothing_of_links() {
        use crate::Var;
        // What a training reset writes after a load (hearts, the bag, the keys, the kill and drop counters), the
        // random register and Link's own slot: no memory stands for them.
        for var in [
            Var::HeartsAndContainers,
            Var::PartialHearts,
            Var::Bombs,
            Var::Keys,
            Var::KillStreak,
            Var::HelpDropCount,
            Var::HelpDropValue,
            Var::WorldKillCycle,
            Var::Rng0,
            Var::Rng12,
            Var::Clock,
            Var::LinkObjTimer,
            Var::LinkX,
            Var::LinkY,
            Var::LinkStatus,
            Var::LinkDirection,
            Var::LinkInputDir,
            Var::LinkGridOffset,
        ] {
            assert!(!Watch::remembers(var.addr()), "{}", var.name());
        }
        for table in [OBJ_TYPE, OBJ_STATE, OBJ_TIMER, OBJ_METASTATE, OBJ_DIR, OBJ_X, OBJ_Y, OBJ_TURN_TIMER] {
            assert!((1..=SLOTS).all(|slot| Watch::remembers((table + slot) as u16)), "${table:03X}");
            assert!(!Watch::remembers(table as u16) && !Watch::remembers((table + SLOTS + 1) as u16), "${table:03X}");
        }
        // asm:ChaseLongTimer, asm:IsChasingOtherTarget and the stored target; the mode the next frame's tick reads;
        // the frame counter the shot beat counts on.
        for addr in [0x4A, 0x60, 0x61, 0x62, Var::Mode.addr(), FRAME_COUNTER as u16] {
            assert!(Watch::remembers(addr), "${addr:02X}");
        }
        // What the treasure carrier was seen by: asm:CurLevel, asm:RoomId, asm:RoomItemId (the item slot's ObjDir),
        // the item slot's ObjState and the room flags of levels 1-6 and 7-9, first and last room.
        for addr in [0x10, 0xEB, 0xAB, 0xBF, 0x6FF, 0x6FF + 0x7F, 0x77F, 0x77F + 0x7F] {
            assert!(Watch::remembers(addr), "${addr:03X}");
        }
        assert!(!Watch::remembers(0x6FE) && !Watch::remembers(0x7FF));
    }
}
