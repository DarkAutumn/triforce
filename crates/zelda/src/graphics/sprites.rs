//! Monster sprites: the sprite pattern table and palette of a level, each object type's draw (ported from the game's
//! draw routines) and its idle animation.
//!
//! [`draw_object`] works on an [`ObjView`], the RAM an object's draw routine reads after the game's update of that
//! frame, and returns the OAM records the routine writes. The ports follow the asm routine by routine: the generic
//! pair writer of bank 1 (`Anim_DrawObjectWithAnimAndSpecificSprites`, `Anim_WriteSpritePair`,
//! `Anim_WriteMirroredSpritePair`, `Anim_WriteHorizontallyFlippableSpritePair`, `Anim_WriteSprite`), and per type the
//! frame choice of its update. `tests/room_sprites.rs` proves them against the running game.
//!
//! Not ported (the draw is not a room's start; see the test's list): Link and his weapons, monster arrows ($5B),
//! sword and magic shots ($57-$59), the monster boomerang ($5C), dropped items ($60), tile objects ($5E-$69), Ganon's
//! ashes and death burst, the life-or-money person's two items and the bomb-offer person's rupee (room item slot
//! $13).

use super::chr::PatternTable;
use super::layout::ow_tile_object;
use super::levels::{grid_of, level_block, level_info};
use super::monsters::{Monster, slot_types};

/// One OAM record as the game writes it: the sprite's top row on screen is `y + 1`; sprites are 8x16, so `tile`
/// bit 0 picks the pattern table and the top and bottom 8x8 tiles are `tile & $FE` and `tile | 1`; `attr` bits 1-0
/// are the sprite palette row, bit 6 flips horizontally, bit 7 vertically (bit 5, behind the background, is kept as
/// the game writes it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sprite {
    pub x: u8,
    pub y: u8,
    pub tile: u8,
    pub attr: u8,
}

/// One frame of an animation: its sprites in OAM order (an earlier sprite is drawn over a later one) and how many
/// frames (1/60 s) it shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub duration: u16,
    pub sprites: Vec<Sprite>,
}

/// PRG offsets of the tables the sprite code reads (labels from `zelda-asm/`; bank 1's RAM code is stored at PRG
/// `$6500 + (run address - $6C90)`).
mod off {
    /// `Chr_CommonSpritePatterns` (bank 2): sprite patterns $0000-$06FF, loaded at power-on.
    pub const CHR_COMMON_SPRITES: usize = 0x0807F;
    pub const CHR_COMMON_SPRITES_LEN: usize = 0x700;
    /// `Chr_DemoSpritePatterns` (bank 1): sent to $0700-$0FFF before the title; its first $1E0 bytes ($0700-$08DF)
    /// are never overwritten by a level.
    pub const CHR_DEMO_SPRITES: usize = 0x04DB4;
    pub const CHR_DEMO_SPRITES_KEPT: usize = 0x1E0;
    /// `Chr_LevelMonsterPatternAddrs` (bank 3): 10 bank-3 addresses of the dungeon monster block ($220 bytes, PPU
    /// $09E0), by level.
    pub const CHR_LEVEL_MONSTER_ADDRS: usize = 0x0C000;
    /// `Chr_LevelBossPatternAddrs` (bank 3): 10 addresses of the boss block ($400 bytes, PPU $0C00), by level.
    pub const CHR_LEVEL_BOSS_ADDRS: usize = 0x0C014;
    /// `Chr_CommonPatternAddrsUW` (bank 3): background, then the dungeon sprite block ($100 bytes, PPU $08E0).
    pub const CHR_COMMON_ADDRS_UW: usize = 0x0C028;
    /// `Chr_LevelPatternAddrsOW` (bank 3): background, then the overworld sprite block ($720 bytes, PPU $08E0).
    pub const CHR_LEVEL_ADDRS_OW: usize = 0x0C02C;
    /// Sizes of the blocks (`Chr_LevelPatternSizesOW`, `Chr_LevelPatternSizesUW`, entries 1-3).
    pub const CHR_OW_SPRITES_LEN: usize = 0x720;
    pub const CHR_UW_SPRITES_LEN: usize = 0x100;
    pub const CHR_UW_MONSTERS_LEN: usize = 0x220;
    pub const CHR_UW_BOSS_LEN: usize = 0x400;

    /// Level info: `LevelInfo_PalettesTransferBuf` + 3 + 16, the four sprite palette rows.
    pub const INFO_SPRITE_PALETTES: usize = 0x13;
    /// `Transfer_MenuPalettesBuf` (bank 6) + 20: byte 1 of palette row 4 for save slot 0, Link's tunic colour
    /// without a ring (`Palette_PatchLinkColorAndCueLevelPalettes`).
    pub const MENU_TUNIC_COLOR: usize = 0x19CD8 + 20;
    /// `Palette_BossObjTypes` (bank 7, 9 bytes) and `Palette_BossTransferBufSelectors` (9 bytes).
    pub const BOSS_OBJ_TYPES: usize = 0x1EA62;
    pub const BOSS_BUF_SELECTORS: usize = 0x1EA59;
    /// `Transfer_BufAddrs` (bank 6): CPU address of each transfer buffer, by selector (an even offset).
    pub const TRANSFER_BUF_ADDRS: usize = 0x1A000;
    /// Overworld row-7 buffer selectors of `Mode5Play_Init` (operands of its `LDX #`): ghost, green, brown, default.
    pub const SEL_GHOST: u8 = 0x20;
    pub const SEL_GREEN: u8 = 0x22;
    pub const SEL_BROWN: u8 = 0x24;
    pub const SEL_DEFAULT_OW: u8 = 0x7A;

    /// `Anim_ObjFrameOffsets` (bank 1 RAM code, run $7594): first frame index by animation (object type + 1).
    pub const ANIM_FRAME_OFFSETS: usize = 0x06E04;
    /// `Anim_ObjFrameTiles` (run $7613): left tile of each frame.
    pub const ANIM_FRAME_TILES: usize = 0x06E83;
    /// `Anim_ObjFrameAttrs` (run $76DF): attributes of each frame.
    pub const ANIM_FRAME_ATTRS: usize = 0x06F4F;
    /// `Anim_ItemFrameOffsets` (run $78B7) and `Anim_ItemFrameTiles` (run $78DC).
    pub const ITEM_FRAME_OFFSETS: usize = 0x07127;
    pub const ITEM_FRAME_TILES: usize = 0x0714C;
    /// `Item_SlotToPaletteOffsetsOrValues` and `Item_IdToSlot` (bank 1): 32 and 36 bytes.
    pub const ITEM_SLOT_PALETTES: usize = 0x06B5C;
    pub const ITEM_ID_TO_SLOT: usize = 0x06B14;
    /// `Sprite_HalfOffsetsX` (bank 1 RAM code, run $6EF9): 2 bytes.
    pub const SPRITE_HALF_OFFSETS_X: usize = 0x06769;
    /// `Obj_TypeAttributes` (bank 7): `ObjAttr` of each object type $00-$5E.
    pub const OBJ_TYPE_ATTRS: usize = 0x1FAEF;
    pub const OBJ_TYPE_ATTRS_LEN: usize = 95;

    /// `Burrower_StateAnimTimes` and `Leever_RedStateAnimTimes` (bank 4): animation period by state.
    pub const BURROWER_ANIM_TIMES: usize = 0x10A5F;
    pub const RED_LEEVER_ANIM_TIMES: usize = 0x10B03;
    /// `Leever_RedStateTimes` (bank 4): `ObjTimer` a Red Leever's state starts with.
    pub const RED_LEEVER_STATE_TIMES: usize = 0x10AFD;
    /// `Wallmaster_StepsLeft` (bank 4): high nibble = sprite flips of each step.
    pub const WALLMASTER_STEPS: usize = 0x110A0;
    /// `Digdogger_SpriteOffsetsX`, `..Y`, `Digdogger_SpriteAttrs` (bank 4), 4 bytes each, back to back.
    pub const DIGDOGGER_OFFSETS_X: usize = 0x1173C;
    pub const DIGDOGGER_OFFSETS_Y: usize = 0x11740;
    pub const DIGDOGGER_ATTRS: usize = 0x11744;
    /// `Aquamentus_Tiles` (12), `Aquamentus_SpriteOffsetsY` (6), `Aquamentus_SpriteOffsetsX` (6).
    pub const AQUAMENTUS_TILES: usize = 0x11834;
    pub const AQUAMENTUS_OFFSETS_Y: usize = 0x11840;
    pub const AQUAMENTUS_OFFSETS_X: usize = 0x11846;
    /// `Dodongo_FrameImages` (10) and `Dodongo_FrameHFlips` (10); the bloated tables are read at + $14.
    pub const DODONGO_FRAME_IMAGES: usize = 0x11A5C;
    pub const DODONGO_FRAME_HFLIPS: usize = 0x11A66;
    /// `Gleeok_SegmentStartYs` (6), `Gleeok_BodyTiles0` (18 with Tiles1, Tiles2), `Gleeok_BodyTileOffsets` (4).
    pub const GLEEOK_SEGMENT_START_YS: usize = 0x12087;
    pub const GLEEOK_BODY_TILES: usize = 0x12809;
    pub const GLEEOK_BODY_TILE_OFFSETS: usize = 0x1281B;
    /// `Manhandla_BaseFrameImagesAndAttrs` (5): `Manhandla_ObjFrame` of slots 1-5 at init.
    pub const MANHANDLA_START_FRAMES: usize = 0x12100;
    /// `Gohma_LegOffsetsX` (2).
    pub const GOHMA_LEG_OFFSETS_X: usize = 0x123E1;
    /// `Ganon_FrameImages` (24), `Ganon_SpriteOffsetsX`, `..Y`, `Ganon_SpriteHFlips` (4 each), back to back.
    pub const GANON_FRAME_IMAGES: usize = 0x12E91;
    pub const GANON_OFFSETS_X: usize = 0x12EA9;
    pub const GANON_OFFSETS_Y: usize = 0x12EAD;
    pub const GANON_HFLIPS: usize = 0x12EB1;
}

fn addr_bank3(prg: &[u8], at: usize) -> usize {
    0x3 * 0x4000 + usize::from(u16::from_le_bytes([prg[at], prg[at + 1]]) - 0x8000)
}

/// The sprite pattern table ($0000-$0FFF) as the game has it in a level: the common patterns (tiles $00-$6F), what
/// is left of the demo block (tiles $70-$8D), then the overworld's sprite block, or a dungeon's common, monster and
/// boss blocks (`Chr_TransferLevelPatterns`).
pub fn sprite_chr(prg: &[u8], level: u8) -> Box<[u8; 0x1000]> {
    let mut chr = Box::new([0u8; 0x1000]);
    let mut put = |at: usize, src: usize, len: usize| chr[at..at + len].copy_from_slice(&prg[src..src + len]);
    put(0, off::CHR_COMMON_SPRITES, off::CHR_COMMON_SPRITES_LEN);
    put(0x700, off::CHR_DEMO_SPRITES, off::CHR_DEMO_SPRITES_KEPT);
    if level == 0 {
        put(0x8E0, addr_bank3(prg, off::CHR_LEVEL_ADDRS_OW + 2), off::CHR_OW_SPRITES_LEN);
    } else {
        let l = 2 * usize::from(level);
        put(0x8E0, addr_bank3(prg, off::CHR_COMMON_ADDRS_UW + 2), off::CHR_UW_SPRITES_LEN);
        put(0x9E0, addr_bank3(prg, off::CHR_LEVEL_MONSTER_ADDRS + l), off::CHR_UW_MONSTERS_LEN);
        put(0xC00, addr_bank3(prg, off::CHR_LEVEL_BOSS_ADDRS + l), off::CHR_UW_BOSS_LEN);
    }
    chr
}

/// [`sprite_chr`] decoded into tiles.
pub fn sprite_patterns(prg: &[u8], level: u8) -> PatternTable {
    PatternTable::decode(&sprite_chr(prg, level))
}

/// The four colours of a row-7 transfer buffer (`3F 1C 04` + 4 colours), by its `Transfer_BufAddrs` selector.
fn row7_buffer(prg: &[u8], selector: u8) -> [u8; 4] {
    let at = off::TRANSFER_BUF_ADDRS + usize::from(selector);
    let cpu = u16::from_le_bytes([prg[at], prg[at + 1]]);
    let buf = 6 * 0x4000 + usize::from(cpu - 0x8000);
    assert_eq!(&prg[buf..buf + 3], &[0x3F, 0x1C, 0x04], "row 7 buffer of selector ${selector:02X}");
    prg[buf + 3..buf + 7].try_into().expect("4 colours")
}

/// The room's four sprite palette rows as `Mode5Play_Init` leaves them: the level info's rows (row 0 colour 1 =
/// Link's tunic without a ring), row 3 by the boss in slot 1 (dungeon) or the room's tile object (overworld).
pub fn sprite_palette(prg: &[u8], level: u8, room: u8) -> [[u8; 4]; 4] {
    let info = level_info(prg, level);
    let mut rows: [[u8; 4]; 4] =
        std::array::from_fn(|r| info[off::INFO_SPRITE_PALETTES + 4 * r..][..4].try_into().expect("4 colours"));
    rows[0][1] = prg[off::MENU_TUNIC_COLOR];
    if level == 0 {
        let selector = match ow_tile_object(prg, room) {
            0x65 => off::SEL_GHOST,
            t @ (0x66 | 0x62) => {
                if level_block(prg, grid_of(0)).b[usize::from(room)] & 1 != 0 {
                    if t == 0x66 { off::SEL_GHOST } else { off::SEL_BROWN }
                } else {
                    off::SEL_GREEN
                }
            }
            _ => off::SEL_DEFAULT_OW,
        };
        rows[3] = row7_buffer(prg, selector);
    } else {
        let kind = slot_types(prg, level, room)[1];
        if let Some(i) = prg[off::BOSS_OBJ_TYPES..][..9].iter().position(|&t| t == kind) {
            rows[3] = row7_buffer(prg, prg[off::BOSS_BUF_SELECTORS + i]);
        }
    }
    rows
}

/// Gleeok's state outside its slot: the body animation and each neck's segments (`Gleeok_NeckXs0-3`,
/// `Gleeok_NeckYs0-3`: index 0 the base, 4 the head, 5 unused).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GleeokView {
    /// `GleeokBodyAnimationFrame` ($4E7), 0-3.
    pub body_frame: u8,
    /// `GleeokDeadNeckMask` ($511).
    pub dead_necks: u8,
    /// `ObjInvincibilityTimer+5`: the heads' shared timer, which flashes the body.
    pub head_invincibility: u8,
    pub neck_xs: [[u8; 6]; 4],
    pub neck_ys: [[u8; 6]; 4],
}

/// What an object's draw routine reads: the object slot's RAM after its update, and the few globals the routines
/// look at. Several per-slot bytes are shared by different types under different names; each field names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ObjView {
    /// Object slot 1-$0B.
    pub slot: u8,
    /// `ObjType` ($34F).
    pub kind: u8,
    /// `ObjX` ($70), `ObjY` ($84), `ObjDir` ($98).
    pub x: u8,
    pub y: u8,
    pub dir: u8,
    /// `ObjState` ($AC).
    pub state: u8,
    /// `ObjTimer` ($28).
    pub timer: u8,
    /// `ObjAnimCounter` ($3D0): read only to tell a Wallmaster's set-up frame; [`idle_views`] steps it.
    pub anim_counter: u8,
    /// `ObjAnimFrame` ($3E4).
    pub anim_frame: u8,
    /// `ObjAttr` ($4BF).
    pub attr: u8,
    /// `ObjInvincibilityTimer` ($4F0): nonzero flashes the palette.
    pub invincibility: u8,
    /// $380 `ObjAngleFrac` (Patra children).
    pub angle_frac: u8,
    /// $394 `ObjRemDistance` = `ObjAngleWhole` = the Wizzrobe fade counter.
    pub rem_distance: u8,
    /// $412 `Wizzrobe_ObjRedAnimCounter` = `Wallmaster_ObjStep`.
    pub step: u8,
    /// $42C `Dodongo_ObjBloatedSubstate` = `ObjCaptureTimer` = `Ganon_ObjDyingCount`.
    pub substate: u8,
    /// $437 `Flyer_ObjDistTraveled`.
    pub dist_traveled: u8,
    /// $46B `Digdogger_ObjIsChild` = `Gohma_ObjEyeState` = `Ganon_ObjAnimationFrame`.
    pub sub_image: u8,
    /// $478 `Manhandla_ObjFrame`.
    pub manhandla_frame: u8,
    /// `FrameCounter` ($15).
    pub frame_counter: u8,
    /// `InvClock` ($66C).
    pub inv_clock: u8,
    /// `Lanmola_Speed` ($4E6).
    pub lanmola_speed: u8,
    /// `Ganon_ScenePhase` ($445) and Link's `ObjTimer` ($28): Ganon's entry scene.
    pub ganon_scene_phase: u8,
    pub link_timer: u8,
    /// Gleeok's body and necks, for a Gleeok in slot 1.
    pub gleeok: Option<GleeokView>,
}

/// `GleeokNeckXs0-3` and `GleeokNeckYs0-3`.
const GLEEOK_NECK_XS: [usize; 4] = [0x438, 0x452, 0x46C, 0x395];
const GLEEOK_NECK_YS: [usize; 4] = [0x445, 0x45F, 0x479, 0x3BD];

/// Object slot `slot`'s view as RAM holds it after the frame's update (the bytes each field names).
pub fn obj_view(ram: &[u8; 0x800], slot: usize) -> ObjView {
    let kind = ram[0x34F + slot];
    let six = |a: usize| -> [u8; 6] { std::array::from_fn(|i| ram[a + i]) };
    let gleeok = (slot == 1 && (0x42..=0x45).contains(&kind)).then(|| GleeokView {
        body_frame: ram[0x4E7],
        dead_necks: ram[0x511],
        head_invincibility: ram[0x4F0 + 5],
        neck_xs: GLEEOK_NECK_XS.map(six),
        neck_ys: GLEEOK_NECK_YS.map(six),
    });
    ObjView {
        slot: slot as u8,
        kind,
        x: ram[0x70 + slot],
        y: ram[0x84 + slot],
        dir: ram[0x98 + slot],
        state: ram[0xAC + slot],
        timer: ram[0x28 + slot],
        anim_counter: ram[0x3D0 + slot],
        anim_frame: ram[0x3E4 + slot],
        attr: ram[0x4BF + slot],
        invincibility: ram[0x4F0 + slot],
        angle_frac: ram[0x380 + slot],
        rem_distance: ram[0x394 + slot],
        step: ram[0x412 + slot],
        substate: ram[0x42C + slot],
        dist_traveled: ram[0x437 + slot],
        sub_image: ram[0x46B + slot],
        manhandla_frame: ram[0x478 + slot],
        frame_counter: ram[0x15],
        inv_clock: ram[0x66C],
        lanmola_speed: ram[0x4E6],
        ganon_scene_phase: ram[0x445],
        link_timer: ram[0x28],
        gleeok,
    }
}

/// `ObjAttr` the game gives an object type (`Obj_TypeAttributes`; types $5F and up set theirs at init: $81).
pub fn type_attr(prg: &[u8], kind: u8) -> u8 {
    if usize::from(kind) < off::OBJ_TYPE_ATTRS_LEN { prg[off::OBJ_TYPE_ATTRS + usize::from(kind)] } else { 0x81 }
}

/// The OAM records being written for one object.
struct Draw<'a> {
    prg: &'a [u8],
    obj: &'a ObjView,
    out: Vec<Sprite>,
}

impl Draw<'_> {
    /// `Anim_WriteSpritePair`: one or two sprites, the second `step` pixels right; flashing replaces the palette
    /// bits with the invincibility timer's low bits.
    fn pair(&mut self, x: u8, y: u8, tiles: [u8; 2], mut attrs: [u8; 2], two: bool, step: u8) {
        if self.obj.invincibility != 0 {
            for a in &mut attrs {
                *a = *a & 0xFC | self.obj.invincibility & 3;
            }
        }
        self.out.push(Sprite { x, y, tile: tiles[0], attr: attrs[0] });
        if two {
            self.out.push(Sprite { x: x.wrapping_add(step), y, tile: tiles[1], attr: attrs[1] });
        }
    }

    /// `Anim_DrawObjectMirrored` / `Anim_DrawObjectNotMirrored` for animation `kind + 1`, frame `frame`, at
    /// (x, y), with the caller's attributes `[04]`/`[05]` and flip `[0F]`.
    #[allow(clippy::too_many_arguments)]
    fn anim(&mut self, kind: u8, frame: u8, x: u8, y: u8, mirrored: bool, flip: bool, caller: [u8; 2]) {
        let i = usize::from(self.prg[off::ANIM_FRAME_OFFSETS + usize::from(kind) + 1].wrapping_add(frame));
        let left = self.prg[off::ANIM_FRAME_TILES + i];
        let mut tiles = [left, left.wrapping_add(2)];
        let table = self.prg[off::ANIM_FRAME_ATTRS + i];
        if self.obj.attr & 0x02 != 0 {
            return self.pair(x, y, tiles, caller, false, 8);
        }
        let mut attrs = if self.obj.attr & 0x08 != 0 { caller } else { [table, table] };
        if mirrored {
            tiles[1] = tiles[0];
            attrs[1] ^= 0x40;
        } else if flip {
            tiles.swap(0, 1);
            attrs[0] ^= 0x40;
            attrs[1] ^= 0x40;
        }
        self.pair(x, y, tiles, attrs, true, 8)
    }

    /// The object's own animation at its position.
    fn own(&mut self, frame: u8, mirrored: bool, flip: bool, caller: [u8; 2]) {
        let o = self.obj;
        self.anim(o.kind, frame, o.x, o.y, mirrored, flip, caller)
    }

    /// `Anim_WriteSprite`: one sprite at (x, y); flashing replaces the whole attribute byte.
    fn single(&mut self, tile: u8, x: u8, y: u8, attr: u8) {
        let attr = if self.obj.invincibility != 0 { self.obj.frame_counter & 3 } else { attr };
        self.out.push(Sprite { x, y, tile, attr });
    }

    /// `Anim_WriteStaticItemSpritesWithAttributes` (frame 0, no flip) for item slot `item` at (x, y): the tile
    /// picks the shape (`Anim_WriteSpecificItemSprites`). The flash timer it reads is slot $0F's, a weapon's, taken
    /// as 0.
    fn item(&mut self, item: u8, x: u8, y: u8, attr: u8) {
        self.item_frame(item, 0, x, y, attr)
    }

    /// `Anim_WriteSpecificItemSprites` for frame image `frame` of item slot `item`, not flipped.
    fn item_frame(&mut self, item: u8, frame: u8, x: u8, y: u8, attr: u8) {
        let i = usize::from(self.prg[off::ITEM_FRAME_OFFSETS + usize::from(item)].wrapping_add(frame));
        let left = self.prg[off::ITEM_FRAME_TILES + i];
        if left == 0xF3 || (0x20..0x62).contains(&left) {
            self.out.push(Sprite { x: x.wrapping_add(4), y, tile: left, attr });
        } else if left < 0x6C {
            self.out.push(Sprite { x, y, tile: left, attr });
            self.out.push(Sprite { x: x.wrapping_add(7), y, tile: left, attr: attr ^ 0x40 });
        } else if left < 0x7C {
            self.out.push(Sprite { x, y, tile: left, attr });
            self.out.push(Sprite { x: x.wrapping_add(8), y, tile: left, attr: attr ^ 0x40 });
        } else {
            self.out.push(Sprite { x, y, tile: left, attr });
            self.out.push(Sprite { x: x.wrapping_add(8), y, tile: left.wrapping_add(2), attr });
        }
    }
}

/// The images of the spawn cloud, in order (`Obj_AnimateMetastate`: metastates 1-3 draw cloud images 1-3).
pub const SPAWN_CLOUD_IMAGES: [u8; 3] = [1, 2, 3];

/// `Anim_DrawCloud`: the spawn cloud's image `image` (1-3) for an object at (x, y), as `Obj_AnimateMetastate`
/// draws it: frame `image` of item slot 1 (the bomb's dust), sprite palette 1, not flipped.
pub fn spawn_cloud(prg: &[u8], x: u8, y: u8, image: u8) -> Vec<Sprite> {
    let obj = ObjView::default();
    let mut d = Draw { prg, obj: &obj, out: Vec::new() };
    d.item_frame(1, image, x, y, 1);
    d.out
}

/// The item slot of item id `id` (`Item_IdToSlot`, ids $00-$23).
pub fn item_slot(prg: &[u8], id: u8) -> u8 {
    prg[off::ITEM_ID_TO_SLOT + usize::from(id.min(0x23))]
}

/// `Item_DrawBySlot` for item slot `slot` (`InvItems` + slot: $00 sword, $01 bomb, ... $1D boomerang) worth `value`
/// (its grade: a sword's 1-3, a candle's 1-2) at (x, y), frame 0, with `FrameCounter` at `frame`: the sprites the
/// game writes for the item as Link owns it. The palette is the slot's (`Item_SlotToPaletteOffsetsOrValues`), the
/// grade's for the sword, arrow, candle, potion and ring, and for the items that flash (rupee, heart, Triforce
/// pieces) 1 or 2 by `frame`'s bit 3; the magic sword is drawn as pseudo slot $20.
pub fn item_sprites(prg: &[u8], slot: u8, value: u8, frame: u8, (x, y): (u8, u8)) -> Vec<Sprite> {
    let table = prg[off::ITEM_SLOT_PALETTES + usize::from(slot & 0x1F)];
    let (mut attr, mut image) = (table, slot);
    if matches!(slot, 0x16 | 0x19 | 0x1A | 0x1B) {
        attr = 1 + (frame >> 3 & 1);
    }
    if matches!(slot, 0x00 | 0x02 | 0x04 | 0x07 | 0x0B) {
        attr = table.wrapping_add(value);
        if slot == 0 && attr == 2 {
            image = 0x20;
        }
    }
    let obj = ObjView::default();
    let mut d = Draw { prg, obj: &obj, out: Vec::new() };
    d.item(image, x, y, attr & 3);
    d.out
}

/// The sprites the game writes for one object this frame, from its RAM after its update ([`ObjView`]); empty when
/// its update draws nothing this frame (not out yet, hidden, flickered off) or the type is not ported (see the module
/// doc). `level` is `CurLevel` (dungeon persons of levels 1, 2, 5, 7 flicker in state 4).
pub fn draw_object(prg: &[u8], level: u8, obj: &ObjView) -> Vec<Sprite> {
    let mut d = Draw { prg, obj, out: Vec::new() };
    let o = obj;
    let fc = o.frame_counter;
    let af = o.anim_frame;
    const NO: [u8; 2] = [0, 0];
    match o.kind {
        // Lynel, Moblin, Goriya: Anim_AnimateAndDrawObjectWalking from the play loop.
        0x01..=0x06 => {
            if o.attr & 0x05 == 0 {
                let (frame, flip) = walking_frame(o);
                d.own(frame, false, flip, NO);
            }
        }
        // Octorok_Update: image = direction offset (0 sideways, 1 up, 2 down) + set 0/3; sideways art faces left.
        0x07..=0x0A => {
            let vertical = o.dir & 0x0C != 0;
            let base = if !vertical { 0 } else if o.dir == 8 { 1 } else { 2 };
            d.own(base + af, vertical, !vertical && o.dir == 1, NO);
        }
        // Darknut_Update.
        0x0B | 0x0C => {
            let mut flip = o.dir == 2;
            let mut frame = o.dir >> 2;
            if af != 0 {
                frame += 3;
                if o.dir == 8 {
                    flip = !flip;
                }
            }
            d.own(frame, false, flip, NO);
        }
        // Jumper_AnimateAndCheckCollisions (Tektite).
        0x0D | 0x0E => {
            let frame = if o.state != 0 { o.state } else if o.timer < 0x21 { 0 } else { af };
            d.own(frame, true, false, NO);
        }
        // Burrower_AnimateDrawAndCheckCollisions (Leevers, Zora). A Red Leever is drawn twice, the same, on the
        // frame it comes up (`Leever_UpdateRed` cycles to state 1, drawing, then draws again): state 1 with its
        // state timer still full.
        0x0F..=0x11 => {
            if o.state != 0 {
                let frame = if o.kind == 0x11 && (2..5).contains(&o.state) && o.dir != 0 {
                    o.dir
                } else {
                    ((o.state - 1) << 1).wrapping_add(af)
                };
                d.own(frame, true, false, NO);
                if o.kind == 0x10 && o.state == 1 && o.timer == prg[off::RED_LEEVER_STATE_TIMES + 1] {
                    d.own(frame, true, false, NO);
                }
            }
        }
        // Vire_Update: drawn unless it split up this frame (then the slot is emptied).
        0x12 => d.own(((o.dir & 8) >> 2) + af, true, false, NO),
        // Zol_Update.
        0x13 => d.own(if fc & 8 != 0 { 0 } else { 1 }, true, false, NO),
        // Gel_Update: one sprite at X + 4 (ObjAttr $02), palette 3.
        0x14 | 0x15 => {
            let frame = if fc & 2 != 0 { 0 } else { 1 };
            d.anim(o.kind, frame, o.x.wrapping_add(4), o.y, false, false, [3, 3]);
        }
        // PolsVoice_DrawAndCheckCollisions.
        0x16 => d.own(af, true, false, NO),
        // LikeLike_Update. On the frame it catches Link (ObjCaptureTimer 1) it was drawn where it stood and then
        // moved onto Link: that draw is not in its RAM any more, so nothing is returned.
        0x17 => {
            if o.substate != 1 {
                d.own(af, true, false, NO);
            }
        }
        // Small Digdogger (Digdogger_Draw, child): palette 3, mirrored.
        0x18 => d.own(af, true, false, [3, 3]),
        // Peahat_Update.
        0x1A => d.own(o.dist_traveled & 1, true, false, NO),
        // Keese_Update.
        0x1B..=0x1D => d.own((o.dist_traveled & 2) >> 1, true, false, NO),
        // Armos_DrawAndCheckCollisions.
        0x1E => d.own(u8::from(o.dir == 8) + af, false, false, NO),
        // Boulder (Jumper tail); the spawner $1F draws nothing.
        0x20 => d.own(af, false, false, NO),
        // Ghini_DrawAndCheckLinkCollision.
        0x21 | 0x22 => {
            let (frame, flip) = if o.dir & 8 != 0 { (0, o.dir & 2 != 0) } else { (1, o.dir & 1 != 0) };
            d.own(frame, false, flip, NO);
        }
        // Wizzrobes.
        0x23 | 0x24 => {
            let drawn = if o.inv_clock != 0 {
                true
            } else if o.kind == 0x23 {
                o.rem_distance & 1 == 0
            } else {
                match o.state >> 6 {
                    0 => false,
                    2 => true,
                    3 if o.state == 0xFF => false,
                    _ => o.rem_distance & 1 == 0,
                }
            };
            if drawn {
                let frame = (o.step >> 2) & 1;
                if o.dir & 8 != 0 {
                    d.own(frame + 2, true, false, NO);
                } else {
                    d.own(frame, false, (o.dir >> 1) & 1 != 0, NO);
                }
            }
        }
        // Patra_DrawChild: orbiting children (state 1), not on the frame it appears (angle $18.00, placed above
        // Patra without a draw).
        0x25 | 0x26 => {
            if o.state == 1 && !(o.rem_distance == 0x18 && o.angle_frac == 0) {
                d.own(af, false, false, [2, 2]);
            }
        }
        // Wallmaster: inside the wall in state 0; not drawn on the frame that sets up its trip (state 1 with
        // ObjAnimCounter 8, ObjAnimFrame 0 and ObjGridOffset 0, as `Wallmaster_Update` leaves it; later frames
        // count the counter down from there, and by its next reload to frame 0 the hand has moved a pixel).
        0x27 => {
            let set_up_now = o.anim_counter == 8 && af == 0 && o.rem_distance == 0;
            if o.state != 0 && !set_up_now {
                let steps = prg[off::WALLMASTER_STEPS + usize::from(o.step)];
                let mut a = steps & 0xF0 | 1;
                let flip = a & 0x40 != 0;
                if flip {
                    a &= 0x8F;
                }
                d.own(af, false, flip, [a, a]);
                let half = [prg[off::SPRITE_HALF_OFFSETS_X], prg[off::SPRITE_HALF_OFFSETS_X + 1]];
                for s in &mut d.out {
                    for h in half {
                        let x = s.x.wrapping_add(h);
                        if !(0x18..0xE9).contains(&x) {
                            s.attr |= 0x20;
                        }
                    }
                }
                if af != 0 {
                    let i = if d.out[0].tile == 0x9C { 0 } else { 1 };
                    d.out[i].tile = 0xAC;
                }
            }
        }
        // Rope_Update@Animate (first quest: no flashing).
        0x28 => d.own(af, false, o.dir & 2 != 0, [2, 2]),
        // Obj_AnimateAndDrawCommon: Stalfos, Gibdo, guard fire, Patra.
        0x2A | 0x30 | 0x3F | 0x47 | 0x48 => d.own(0, false, af != 0, NO),
        // Bubble_Update.
        0x2B..=0x2D => {
            let a = if o.kind == 0x2B { fc & 3 } else { o.kind - 0x2B };
            d.own(0, false, af != 0, [a, a]);
        }
        // Whirlwind_Draw.
        0x2E => d.own(0, false, af != 0, [fc & 3, fc & 3]),
        0x31 | 0x32 => draw_dodongo(&mut d),
        // Gohma_AnimateAndDraw: the eye, then the right and the left legs.
        0x33 | 0x34 => {
            let a = o.kind - 0x32;
            d.own(o.sub_image, true, false, [a, a]);
            for side in [1u8, 0] {
                let x = o.x.wrapping_add(prg[off::GOHMA_LEG_OFFSETS_X + usize::from(side)]);
                d.anim(o.kind, 4 + ((side + af) & 1), x, o.y, false, af != 0, [a, a]);
            }
        }
        // RupeeStash_Update: the rupee item (slot $16), palette 1 or 2 by FrameCounter bit 3.
        0x35 => d.item(0x16, o.x, o.y, ((fc >> 3) & 1) + 1),
        // Grumble_Update: flickers in state 3.
        0x36 => {
            if !(o.state == 3 && fc & 1 != 0) {
                d.own(0, false, false, NO);
            }
        }
        // Zelda_Update (Person_Draw), traps (Person_DrawAndCheckCollisions_Common).
        0x37 | 0x49 | 0x4A => d.own(0, true, false, NO),
        0x38 | 0x39 => {
            if o.sub_image != 0 {
                d.own(af, true, false, [3, 3]);
            } else {
                for part in 0..4 {
                    let x = o.x.wrapping_add(prg[off::DIGDOGGER_OFFSETS_X + part]);
                    let y = o.y.wrapping_add(prg[off::DIGDOGGER_OFFSETS_Y + part]);
                    let a = prg[off::DIGDOGGER_ATTRS + part];
                    d.anim(o.kind, 0, x, y, false, part & 1 != 0, [a, a]);
                }
                // Digdogger_DrawAsLittle: the small one over the centre, as type $18.
                d.anim(0x18, af, o.x.wrapping_add(8), o.y.wrapping_add(8), true, false, [3, 3]);
            }
        }
        // Lanmola_Update: one sprite at X + 4; head $9E (slots 5 and $0A), body $A0.
        0x3A | 0x3B => {
            if o.dir != 0 {
                let tile = if o.slot == 5 || o.slot == 0x0A { 0x9E } else { 0xA0 };
                d.single(tile, o.x.wrapping_add(4), o.y, o.lanmola_speed ^ 3);
            }
        }
        // Manhandla_Draw.
        0x3C => {
            let m = o.manhandla_frame;
            let a = m & 0x80 | 1;
            let image = m & 0x0F;
            d.own(image, !(image == 2 || image == 3), m & 0x40 != 0, [a, a]);
        }
        0x3D => draw_aquamentus(&mut d),
        0x3E => draw_ganon(&mut d),
        // StandingFire_Update.
        0x40 => d.own(0, false, af != 0, [2, 2]),
        // Moldorm_Update: one sprite, tile $44, palette 2.
        0x41 => {
            if o.dir != 0 {
                d.single(0x44, o.x, o.y, 2);
            }
        }
        0x42..=0x45 => draw_gleeok(&mut d),
        // Gleeok_UpdateFlyingHead.
        0x46 => d.own(af, true, false, NO),
        // Dungeon persons: those of levels 1, 2, 5, 7 and the life-or-money person flicker in state 4.
        0x4B..=0x52 => {
            let flickers = o.kind == 0x51 || matches!(level, 1 | 2 | 5 | 7);
            if !(flickers && o.state == 4 && fc & 1 != 0) {
                d.own(0, true, false, NO);
            }
        }
        // MonsterShot_Draw: flying rocks at X + 4 in palette 0, while flying (state $1x).
        0x53 | 0x54 | 0x5A => {
            if o.state & 0xF0 == 0x10 {
                d.anim(o.kind, 0, o.x.wrapping_add(4), o.y, false, false, [0, 0]);
            }
        }
        // Fireball_Update: not drawn on the frame it is aimed (state 0 -> $10, timer set to $10).
        0x55 | 0x56 if o.state != 0 && o.timer != 0x10 => {
            d.anim(o.kind, 0, o.x, o.y, false, false, [fc & 3, fc & 3]);
        }
        _ => {}
    }
    d.out
}

/// `Anim_SetUpWalkingSprites`: frame 0/1 sideways (flipped unless facing right), 2 down, 3 up (flipped on
/// animation frame 1).
fn walking_frame(o: &ObjView) -> (u8, bool) {
    if o.dir & 0x0C == 0 {
        (u8::from(o.anim_frame != 0), o.dir & 1 == 0)
    } else {
        (if o.dir & 8 != 0 { 3 } else { 2 }, o.anim_frame != 0)
    }
}

/// `Dodongo_Draw`.
fn draw_dodongo(d: &mut Draw) {
    let (prg, o) = (d.prg, d.obj);
    let dir_index = o.dir >> 1;
    let fc = o.frame_counter;
    let index = match (o.state, o.substate) {
        (0, _) | (1, 0) => dir_index + if fc & 8 != 0 { 5 } else { 0 },
        (1, 2 | 3) => {
            if fc & 2 == 0 {
                return;
            }
            dir_index
        }
        (1, _) => dir_index + 0x14,
        _ => dir_index + if fc & 0x20 != 0 { 5 } else { 0 },
    };
    let i = usize::from(index);
    let flip = prg[off::DODONGO_FRAME_HFLIPS + i] != 0;
    let image = prg[off::DODONGO_FRAME_IMAGES + i];
    d.anim(o.kind, image, o.x, o.y, image == 7 || image == 9, flip, [3, 3]);
    if o.dir & 3 != 0 {
        d.anim(o.kind, image ^ 1, o.x.wrapping_add(0x10), o.y, false, flip, [3, 3]);
    }
}

/// `Aquamentus_Draw`: six sprites, written from the last to the first.
fn draw_aquamentus(d: &mut Draw) {
    let (prg, o) = (d.prg, d.obj);
    let first = if o.frame_counter & 0x10 != 0 { 0 } else { 6 };
    let face = prg[off::AQUAMENTUS_TILES];
    for s in (0..6).rev() {
        let x = o.x.wrapping_add(prg[off::AQUAMENTUS_OFFSETS_X + s]);
        let y = o.y.wrapping_add(prg[off::AQUAMENTUS_OFFSETS_Y + s]);
        let mut tile = prg[off::AQUAMENTUS_TILES + first + s];
        if tile == face && o.timer < 0x20 {
            tile = 0xC0;
        }
        d.out.push(Sprite { x, y, tile, attr: (o.invincibility & 3) ^ 3 });
    }
}

/// `Ganon_Update`: drawn in the entry scene (once Link's dark timer is out), while visible after a hit, while
/// brown (flickering below state $30), and while dying before the ashes (count < $50; the ashes and burst are not
/// ported).
fn draw_ganon(d: &mut Draw) {
    let o = *d.obj;
    let drawn = match o.ganon_scene_phase {
        0 => o.link_timer == 0,
        1 => true,
        _ if o.substate != 0 => o.substate < 0x50,
        _ if o.state == 0 => o.timer > 1,
        _ => o.state >= 0x30 || o.frame_counter & 1 != 0,
    };
    if !drawn {
        return;
    }
    let prg = d.prg;
    for q in (0..4).rev() {
        let image = prg[off::GANON_FRAME_IMAGES + usize::from(o.sub_image) * 4 + q];
        let x = o.x.wrapping_add(prg[off::GANON_OFFSETS_X + q]);
        let y = o.y.wrapping_add(prg[off::GANON_OFFSETS_Y + q]);
        d.anim(o.kind, image, x, y, false, prg[off::GANON_HFLIPS + q] != 0, [0, 0]);
    }
}

/// `Gleeok_Update` with slot 1's view: the body (`Gleeok_WriteBodySprites`), then every living neck from the last:
/// head and base in their fixed front records (first in OAM order), middle segments in rolling records.
fn draw_gleeok(d: &mut Draw) {
    let (prg, o) = (d.prg, d.obj);
    let Some(g) = o.gleeok else { return };
    let mut front = Vec::new();
    let first = usize::from(prg[off::GLEEOK_BODY_TILE_OFFSETS + usize::from(g.body_frame & 3)]);
    let attr = if g.head_invincibility != 0 { g.head_invincibility & 3 } else { 3 };
    for row in 0..2u8 {
        for col in 0..3u8 {
            let tile = prg[off::GLEEOK_BODY_TILES + first + usize::from(row * 3 + col)];
            d.out.push(Sprite { x: 0x74 + col * 8, y: 0x57 + row * 0x10, tile, attr });
        }
    }
    for neck in (0..usize::from(o.kind - 0x41)).rev() {
        if g.dead_necks & (1 << neck) != 0 {
            continue;
        }
        for seg in (0..5).rev() {
            let (x, y) = (g.neck_xs[neck][seg], g.neck_ys[neck][seg]);
            match seg {
                4 => front.push((neck * 2, Sprite { x, y, tile: 0xDC, attr: 3 })),
                0 => front.push((neck * 2 + 8, Sprite { x, y, tile: 0xDA, attr: 3 })),
                // Anim_WriteLevelPaletteSprite with slots 2-4, whose invincibility timers stay 0.
                _ => d.out.push(Sprite { x, y, tile: 0xDA, attr: 3 }),
            }
        }
    }
    front.sort_by_key(|&(record, _)| record);
    d.out.splice(0..0, front.into_iter().map(|(_, s)| s));
}

/// The views of a monster standing at its start, frame by frame over one loop of its animation, each with how many
/// frames it lasts: the counters the type's update steps (period per type, as the game's), position and facing
/// fixed. Empty for a monster the game does not show at the start (`visible` false).
pub fn idle_views(prg: &[u8], level: u8, monster: &Monster) -> Vec<(u16, ObjView)> {
    if !monster.visible {
        return Vec::new();
    }
    let kind = monster.kind;
    let mut v = ObjView {
        slot: monster.slot,
        kind,
        x: monster.x,
        y: monster.y,
        dir: monster.dir,
        attr: type_attr(prg, kind),
        anim_counter: 1,
        lanmola_speed: kind.wrapping_sub(0x39),
        ..ObjView::default()
    };
    // The loop length and how one frame steps the view.
    let (period, step): (u16, fn(&mut ObjView, &[u8])) = match kind {
        0x01..=0x06 | 0x1E | 0x1F | 0x20 | 0x3F | 0x40 => (12, |v, _| v.anim_frame = toggle(v, 6, 1)),
        0x07..=0x0A => (12, |v, _| v.anim_frame = toggle(v, 6, 3)),
        0x0B | 0x0C | 0x16 | 0x2A | 0x30 => (16, |v, _| v.anim_frame = toggle(v, 8, 1)),
        0x0D | 0x0E => {
            v.timer = 0xFF;
            (32, |v, _| v.anim_frame = toggle(v, 0x10, 1))
        }
        // Leevers shown out of the ground (state 3).
        0x0F | 0x10 => {
            v.state = 3;
            (10, |v, prg| {
                let table = if v.kind == 0x0F { off::BURROWER_ANIM_TIMES } else { off::RED_LEEVER_ANIM_TIMES };
                v.anim_frame = toggle(v, prg[table + 3], 1);
            })
        }
        // Zora out of the water: the front image (2) kept in ObjDir.
        0x11 => {
            v.state = 3;
            v.dir = 2;
            (1, |_, _| {})
        }
        0x12 | 0x28 => (20, |v, _| v.anim_frame = toggle(v, 0x0A, 1)),
        0x13 | 0x14 | 0x15 | 0x31 | 0x32 | 0x35 | 0x3D => (32, |_, _| {}),
        // Bubbles and the whirlwind flip every frame.
        0x2B..=0x2E => (4, |v, _| v.anim_frame = toggle(v, 1, 1)),
        0x17 => (32, |v, _| {
            v.anim_counter -= 1;
            if v.anim_counter == 0 {
                v.anim_counter = 8;
                v.anim_frame = (v.anim_frame + 1) & 3;
            }
        }),
        // Small Digdogger: 6 frames; the big one counts twice a frame.
        0x18 => (12, |v, _| v.anim_frame = toggle(v, 6, 1)),
        0x38 | 0x39 => (6, |v, _| {
            toggle(v, 6, 1);
            v.anim_frame = toggle(v, 6, 1);
        }),
        // Flyers at full speed: Keese q-speed $C0, Peahat $A0 (FlyerMaxSpeedFrac of their inits) a frame.
        0x1A => (8, |v, _| fly(v, 0xA0)),
        0x1B..=0x1D => (16, |v, _| fly(v, 0xC0)),
        // Blue Wizzrobe standing: its counter steps every 2 frames; red: every frame, solid (state $80-$BF).
        0x23 => (16, |v, _| {
            v.timer = v.timer.wrapping_add(1);
            if v.timer & 1 == 0 {
                v.step = v.step.wrapping_add(1);
            }
        }),
        0x24 => {
            v.state = 0xA0;
            (8, |v, _| v.step = v.step.wrapping_add(1))
        }
        0x25 | 0x26 => {
            v.state = 1;
            v.rem_distance = 0x17;
            (4, |v, _| v.anim_frame = toggle(v, 2, 1))
        }
        0x27 => {
            v.state = 1;
            (16, |v, _| v.anim_frame = toggle(v, 8, 1))
        }
        0x33 | 0x34 => (32, |v, _| v.anim_frame = toggle(v, 0x10, 1)),
        0x3C => {
            v.manhandla_frame = prg[off::MANHANDLA_START_FRAMES + usize::from(monster.slot.clamp(1, 5) - 1)];
            (1, |_, _| {})
        }
        0x3E => {
            v.ganon_scene_phase = 1;
            (1, |_, _| {})
        }
        0x42..=0x45 => {
            let ys: [u8; 6] = prg[off::GLEEOK_SEGMENT_START_YS..][..6].try_into().expect("6 Ys");
            v.gleeok = Some(GleeokView { neck_xs: [[monster.x; 6]; 4], neck_ys: [ys; 4], ..GleeokView::default() });
            v.timer = 0; // GleeokAnimationTimer
            (0x44, |v, _| {
                let g = v.gleeok.as_mut().expect("gleeok");
                if v.timer == 0 {
                    v.timer = 0x10;
                    g.body_frame = (g.body_frame + 1) & 3;
                } else {
                    v.timer -= 1;
                }
            })
        }
        0x46 => (2, |v, _| v.anim_frame = toggle(v, 1, 1)),
        0x47 | 0x48 => (4, |v, _| v.anim_frame = toggle(v, 2, 1)),
        _ => (1, |_, _| {}),
    };
    let mut views: Vec<(u16, ObjView)> = Vec::new();
    for f in 0..period {
        v.frame_counter = f as u8;
        step(&mut v, prg);
        let mut shown = v;
        shown.anim_counter = 0;
        shown.frame_counter = f as u8;
        let same = views.last().is_some_and(|(_, last)| draw_object(prg, level, last) == draw_object(prg, level, &shown));
        match views.last_mut() {
            Some((n, _)) if same => *n += 1,
            _ => views.push((1, shown)),
        }
    }
    views
}

/// `Anim_RollOverCounter` behind a count-down of `ObjAnimCounter`: returns the animation frame, toggled by `by`
/// when the counter runs out (reloaded with `period`).
fn toggle(v: &mut ObjView, period: u8, by: u8) -> u8 {
    v.anim_counter = v.anim_counter.saturating_sub(1);
    if v.anim_counter == 0 {
        v.anim_counter = period;
        v.anim_frame ^= by;
    }
    v.anim_frame
}

/// A flyer at a steady q-speed (1/256 pixel a frame): `Flyer_ObjDistTraveled` counts the pixels moved. The pixel
/// fraction is kept in `angle_frac`, which no flyer's draw reads.
fn fly(v: &mut ObjView, speed: u8) {
    let (frac, carry) = v.angle_frac.overflowing_add(speed);
    v.angle_frac = frac;
    if carry {
        v.dist_traveled = v.dist_traveled.wrapping_add(1);
    }
}

/// The monster standing still at its start position, animating as it does in the game: [`idle_views`] drawn with
/// [`draw_object`]. A multi-part boss is one monster per slot, each its own part (Gleeok's slot 1 is the body and
/// every neck). Empty when the game does not show it at the start.
pub fn idle_animation(prg: &[u8], level: u8, monster: &Monster) -> Vec<Frame> {
    idle_views(prg, level, monster)
        .into_iter()
        .map(|(duration, v)| Frame { duration, sprites: draw_object(prg, level, &v) })
        .collect()
}
