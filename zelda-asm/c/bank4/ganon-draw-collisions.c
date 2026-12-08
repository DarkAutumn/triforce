/* bank4/ganon-draw-collisions.c: asm/bank4/ganon-draw-collisions.asm as pseudo-C.
 *
 * Ganon (type $3E): his 32x32 body, the death burst (8 clouds closing in, 8 rays flying out), the ashes,
 * his palettes, his collision rules (the sword while blue and invisible, the silver arrow while brown) and
 * the room item (the Triforce of Power) appearing when he is dead.
 */
#include "../zelda.h"

/* The burst. */
#define FirstRay_Id          0x02   /* the 8 rays use slots 2-9, whatever is in them */
#define LastRay              7
#define RayEnd_Id            0x0A
#define RayStartOffset       0x04
#define CloudShrinkMask      0x07   /* the cloud distance drops 1 when FrameCounter AND this = 0 */
#define BigCloudImage        0x0C   /* at cloud distance >= BigCloudDistance */
#define SmallCloudImage      0x0D
#define BigCloudDistance     6
#define FirstDiagonalRay_Id  0x05   /* slots 2-4 and 7 hold the right, left, down and up rays */
#define UpRay_Id             0x07
#define DiagonalPauseMask    0x03   /* a diagonal ray skips its move when FrameCounter AND this = 0 */
#define FlashPaletteMask     0x03

/* The body. */
#define BodyLastQuarter      3      /* quarters 3 down to 0: top left, top right, bottom left, bottom right */
#define AshesImage           0x0B

/* Collisions. */
#define MiddleOffset         0x10   /* his midpoint is ($10, $10) from his position */
#define SilverArrow          2      /* InvArrow */
#define ArrowState_Flying    0x10
#define GanonStartHp         0xF0
#define HitShowTime          0x40   /* visible this long after a sword hit */
#define DyingFlashTime       0x28   /* his invincibility timer while dying: the body flashes */
#define CloudStartDistance   8

/* Palettes. */
#define PaletteRecordLength  8
#define PaletteColorCount    3
#define BrownSetLast         2      /* the last index of each set in Ganon_PaletteColorSets */
#define BlueSetLast          5
#define TriforceSetLast      8
#define FirstColorOffset     4      /* the colours go at DynTileBuf + 4..6 */
#define Tune1_ItemAppears    0x02

/* Scratch bytes. */
#define SpriteX          Tmp[0x00]
#define SpriteY          Tmp[0x01]
#define MiddleX          Tmp[0x02]
#define MiddleY          Tmp[0x03]
#define SpriteAttrs      Tmp[0x03]
#define Quarter          Tmp[0x07]
#define FlipHorizontally Tmp[0x0F]
/* Link_CheckMonsterTouch_NoReset's results, cleared by the caller of that entry. */
#define DefenderSlot     Tmp[0x00]
#define TouchedLink      Tmp[0x06]   /* also the arrow test's result */
#define TouchResult09    Tmp[0x09]
#define TouchResult0C    Tmp[0x0C]

/* ------------------------------------------------------------------------------------------------
 * Ganon_SetUpBurstRays  bank 4 $ADB1                                          asm:Ganon_SetUpBurstRays
 * Places the 8 death-burst rays at Ganon's ashes and gives each its direction.
 *
 * Only the position and direction of slots 2-9 are written. The carry of the X sum is not cleared before
 * the Y sum.
 */
void Ganon_SetUpBurstRays(u8 ganon_index /*X*/)
{
    for (s8 ray = LastRay; ray >= 0; ray--) {
        u16 x = ObjX[ganon_index] + RayStartOffset;
        ObjX[FirstRay_Id + ray] = (u8)x;
        bool carry = x > 0xFF;
        ObjY[FirstRay_Id + ray] = ObjY[ganon_index] + RayStartOffset + carry;
        ObjDir[FirstRay_Id + ray] = Ganon_BurstDirs[ray];
    }
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_DrawCloud  bank 4 $ADCC                                                    asm:Ganon_DrawCloud
 * Draws one death-burst cloud at ([00], [01]): frame image $0C at cloud distance >= 6, $0D below.
 *
 * SpriteX and SpriteY are kept for the next cloud.
 */
u8 Ganon_DrawCloud(u8 ganon_index /*X*/)  /* returns X */
{
    u8 x = SpriteX, y = SpriteY;
    u8 image = Ganon_ObjCloudDist[ganon_index] >= BigCloudDistance ? BigCloudImage : SmallCloudImage;
    FlipHorizontally = 0;
    ganon_index = Anim_DrawObjectMirrored(image, ganon_index);
    SpriteY = y;
    SpriteX = x;
    return ganon_index;
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_DrawBurst  bank 4 $ADEB                                                    asm:Ganon_DrawBurst
 * Draws the death burst: 8 clouds closing in on the ashes and 8 rays flying outward.
 *
 * The cloud distance (8 at the arrow hit) drops 1 every 8 frames, down to 0. The right, left, down and up
 * rays move 1 pixel every frame; the diagonal ones 1 pixel on each axis on 3 frames in 4. CurObjIndex is
 * each ray's slot while it moves, then put back.
 */
void Ganon_DrawBurst(u8 ganon_index /*X*/)  /* clobbers X */
{
    if (Ganon_ObjCloudDist[ganon_index] != 0 && (FrameCounter & CloudShrinkMask) == 0)
        Ganon_ObjCloudDist[ganon_index]--;

    /* The corners: top left, top right, bottom left, bottom right. */
    Ganon_GetCurCloudLeft(ganon_index);
    Ganon_GetCurCloudTop(ganon_index);
    ganon_index = Ganon_DrawCloud(ganon_index);
    Ganon_GetCurCloudRight(ganon_index);
    ganon_index = Ganon_DrawCloud(ganon_index);
    Ganon_GetCurCloudLeft(ganon_index);
    Ganon_GetCurCloudBottom(ganon_index);
    ganon_index = Ganon_DrawCloud(ganon_index);
    Ganon_GetCurCloudRight(ganon_index);
    ganon_index = Ganon_DrawCloud(ganon_index);

    /* Above and below the ashes. */
    SpriteX = ObjX[ganon_index];
    Ganon_GetCurCloudTop(ganon_index);
    ganon_index = Ganon_DrawCloud(ganon_index);
    Ganon_GetCurCloudBottom(ganon_index);
    ganon_index = Ganon_DrawCloud(ganon_index);

    /* Left and right of them. */
    Ganon_GetCurCloudLeft(ganon_index);
    SpriteY = ObjY[ganon_index];
    ganon_index = Ganon_DrawCloud(ganon_index);
    Ganon_GetCurCloudRight(ganon_index);
    Ganon_DrawCloud(ganon_index);

    /* The rays. */
    u8 saved_cur_obj = CurObjIndex;
    for (u8 ray_index = FirstRay_Id; ray_index < RayEnd_Id; ray_index++) {
        CurObjIndex = ray_index;
        bool straight = ray_index < FirstDiagonalRay_Id || ray_index == UpRay_Id;
        if (straight || (FrameCounter & DiagonalPauseMask) != 0)
            Wizzrobe_Blue_Move(ray_index);   /* 1 pixel along each axis of ObjDir */
        Anim_FetchObjPosForSpriteDescriptor(ray_index);
        /* The palette cycles every frame (flashing); the table adds the flips. */
        SpriteAttrs = (FrameCounter & FlashPaletteMask) | Ganon_BurstSpriteAttrs[ray_index];
        Anim_WriteSprite(Ganon_BurstTiles[ray_index], ray_index);
    }
    CurObjIndex = saved_cur_obj;
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_GetCurCloudLeft  bank 4 $AE6D                                        asm:Ganon_GetCurCloudLeft
 * Sets [00] to the X of the burst clouds left of the ashes (ObjX - cloud distance).
 */
void Ganon_GetCurCloudLeft(u8 ganon_index /*X*/)
{
    SpriteX = ObjX[ganon_index] - Ganon_ObjCloudDist[ganon_index];
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_GetCurCloudRight  bank 4 $AE76                                      asm:Ganon_GetCurCloudRight
 * Sets [00] to the X of the burst clouds right of the ashes (ObjX + cloud distance).
 */
void Ganon_GetCurCloudRight(u8 ganon_index /*X*/)
{
    SpriteX = ObjX[ganon_index] + Ganon_ObjCloudDist[ganon_index];
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_GetCurCloudTop  bank 4 $AE7F                                          asm:Ganon_GetCurCloudTop
 * Sets [01] to the Y of the burst clouds above the ashes (ObjY - cloud distance).
 */
void Ganon_GetCurCloudTop(u8 ganon_index /*X*/)
{
    SpriteY = ObjY[ganon_index] - Ganon_ObjCloudDist[ganon_index];
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_GetCurCloudBottom  bank 4 $AE88                                    asm:Ganon_GetCurCloudBottom
 * Sets [01] to the Y of the burst clouds below the ashes (ObjY + cloud distance).
 */
void Ganon_GetCurCloudBottom(u8 ganon_index /*X*/)
{
    SpriteY = ObjY[ganon_index] + Ganon_ObjCloudDist[ganon_index];
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_DrawBody  bank 4 $AEB5                                                      asm:Ganon_DrawBody
 * Draws Ganon's 32x32 body as four 16x16 quarters for the current animation frame.
 *
 * The image of a quarter is Ganon_FrameImages[frame * 4 + quarter]; the right column is flipped.
 */
void Ganon_DrawBody(u8 ganon_index /*X*/)  /* clobbers X */
{
    for (s8 quarter = BodyLastQuarter; quarter >= 0; quarter--) {
        SpriteX = ObjX[ganon_index] + Ganon_SpriteOffsetsX[quarter];
        SpriteY = ObjY[ganon_index] + Ganon_SpriteOffsetsY[quarter];
        FlipHorizontally = Ganon_SpriteHFlips[quarter];
        Quarter = quarter;
        /* frame * 4 + quarter: no CLC, the second shift's carry (bit 6 of the frame, 0 for frames 0-5) is
         * added in. */
        u8 frame = Ganon_ObjAnimationFrame[ganon_index];
        bool carry = frame & 0x40;
        u8 image_index = (u8)(frame << 2) + Quarter + carry;
        ganon_index = Anim_DrawObjectNotMirrored(Ganon_FrameImages[image_index], ganon_index);
    }
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_CheckCollisions  bank 4 $AEE4                                        asm:Ganon_CheckCollisions
 * Ganon's collision rules: hurts Link on contact, takes sword hits while invisible, arrow when brown.
 *
 * Link: tested at Ganon's midpoint every frame unless Link's invincibility timer runs (the entry used skips
 * the clock and stun tests; with the clock the play update keeps Link's timer running on nearly every
 * frame). Blue: only the sword, extended, while he is invisible (timer 0); a hit shows him for $40
 * frames, with no knockback; at HP 0 he does not die but turns brown with his HP back at $F0. Brown: only
 * the silver arrow in flight, which starts his death.
 */
u8 Ganon_CheckCollisions(u8 ganon_index /*X*/)  /* returns X */
{
    MiddleX = ObjX[ganon_index] + MiddleOffset;
    MiddleY = ObjY[ganon_index] + MiddleOffset;

    /* The checks Link_CheckMonsterTouch makes before this entry. */
    if (ObjInvincibilityTimer[Link_Id] == 0) {
        TouchedLink = 0;
        TouchResult09 = 0;
        TouchResult0C = 0;
        DefenderSlot = Link_Id;
        Link_CheckMonsterTouch_NoReset(ganon_index, Link_Id);    /* Y = the defender slot */
    }

    if (ObjState[ganon_index] != 0) {
        /* asm:Ganon_CheckCollisions@CheckArrowCollision: brown. */
        if (InvArrow != SilverArrow)
            return ganon_index;
        TouchedLink = 0;                     /* here: the arrow's hit */
        if (ObjState[Arrow_Id] != ArrowState_Flying)
            return ganon_index;
        Arrow_CheckArrowOrRodVsMonster(ganon_index, Arrow_Id);
        if (TouchedLink == 0)
            return ganon_index;
        Ganon_ObjDyingCount[ganon_index]++;  /* Ganon_UpdateDying takes over next frame */
        ObjInvincibilityTimer[ganon_index] = DyingFlashTime;
        Ganon_ObjCloudDist[ganon_index] = CloudStartDistance;
        return ganon_index;
    }

    /* Blue. Visible after a hit: nothing hurts him. */
    if (ObjTimer[ganon_index] != 0)
        return ganon_index;
    Sword_CheckMonsterCollision(ganon_index, Sword_Id);
    if (ObjMetastate[ganon_index] != Metastate_Normal) {
        /* HP used up: instead of dying he turns brown (his "death" was still counted as a kill). */
        ObjHP[ganon_index] = GanonStartHp;
        ObjState[ganon_index]--;             /* $FF */
        ganon_index = Ganon_AppendPaletteRowTransferRecord_Brown();
    }
    if (ObjInvincibilityTimer[ganon_index] != 0) {
        Sample_PlayBossHitCryIfHit(ganon_index);
        ObjTimer[ganon_index] = HitShowTime;
    }
    /* No death this way, no knockback and no flashing from sword hits. */
    u8 metastate = Obj_ResetMetastate(ganon_index);
    Shove_ResetAndClearInvincibility(metastate, ganon_index);
    return ganon_index;
}

/* The three palette entries: the 8-byte record template at the end of DynTileBuf, then the 3 colours of
 * the set ending at last_color over fixed offsets 4-6 of the buffer: they land in the new record only
 * when the buffer was empty. Hands back CurObjIndex (X). */
static u8 AppendPaletteRowRecord(u8 last_color)
{
    u8 end = DynTileBufLen;
    for (u8 k = 0; k != PaletteRecordLength; k++)
        DynTileBuf[end++] = Ganon_PaletteTransferRecord[k];
    DynTileBufLen = end;
    for (s8 k = PaletteColorCount - 1; k >= 0; k--)
        DynTileBuf[FirstColorOffset + k] = Ganon_PaletteColorSets[last_color--];
    return CurObjIndex;
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_AppendPaletteRowTransferRecord_Brown  bank 4 $AF6D asm:Ganon_AppendPaletteRowTransferRecord_Brown
 * Queues Ganon's brown palette ($07, $17, $30), used while he is vulnerable to the silver arrow.
 */
u8 Ganon_AppendPaletteRowTransferRecord_Brown(void)  /* returns X */
{
    return AppendPaletteRowRecord(BrownSetLast);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_AppendPaletteRowTransferRecord_Blue  bank 4 $AF71   asm:Ganon_AppendPaletteRowTransferRecord_Blue
 * Queues Ganon's blue palette ($16, $2C, $3C), used when the brown state ends.
 */
void Ganon_AppendPaletteRowTransferRecord_Blue(void)  /* clobbers X */
{
    AppendPaletteRowRecord(BlueSetLast);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_AppendPaletteRowTransferRecord_Triforce  bank 4 $AF75
 *                                                      asm:Ganon_AppendPaletteRowTransferRecord_Triforce
 * Queues the palette for the ashes and the Triforce of Power ($27, $06, $16) when Ganon bursts.
 *
 * Returns true: the carry its copy loop's last compare (equal) leaves set; Ganon_UpdateDying adds it in.
 */
bool Ganon_AppendPaletteRowTransferRecord_Triforce(u8 *x_out /*X*/)
{
    *x_out = AppendPaletteRowRecord(TriforceSetLast);
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_DrawAshes  bank 4 $AF9F                                                    asm:Ganon_DrawAshes
 * Draws Ganon's pile of ashes (frame image $0B) at his position.
 */
u8 Ganon_DrawAshes(u8 ganon_index /*X*/)  /* returns X */
{
    Anim_FetchObjPosForSpriteDescriptor(ganon_index);
    ganon_index = Anim_DrawObjectNotMirrored(AshesImage, ganon_index);
    return ganon_index;
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_ActivateRoomItem  bank 4 $AFA7                                      asm:Ganon_ActivateRoomItem
 * Makes the room item (the Triforce of Power in Ganon's room) appear, unless active or already taken.
 *
 * The caller then moves it to the ashes.
 */
void Ganon_ActivateRoomItem(void)
{
    if (ObjState[RoomItem_Id] == 0)
        return;                              /* already active */
    u8 y_out;
    bool not_taken = RoomFlags_GetItemTaken(&y_out);
    if (!not_taken)
        return;
    ObjState[RoomItem_Id] = 0;
    Tune1Request = Tune1_ItemAppears;
}
