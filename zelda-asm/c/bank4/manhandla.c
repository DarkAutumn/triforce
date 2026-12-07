/* bank4/manhandla.c: src/bank4/manhandla.asm as pseudo-C.
 *
 * Manhandla: five objects of type Manhandla, the four hands in slots 1-4 (up, down, left, right of the base)
 * and the base in slot 5. The base, updated first each frame, speeds up and steers all five; each segment
 * moves by its 16-bit speed, collides and draws; a hand shoots fireballs. Only the hands can be killed; the
 * base dies with the last hand.
 */
#include "../zelda.h"

#define ManhandlaBase_Id        0x05    /* the base's slot; the hands are slots 1-4 */
#define ManhandlaHandCount      4
#define ManhandlaSegmentCount   5
#define ManhandlaTurnPeriod     0x10    /* frames between two turns of the base */
#define ManhandlaSpeedStep      0x80    /* +$0080 (half a pixel a frame) after a frame a hand died */
#define TurnTowardTargetRoll    0x80    /* Random >= this: turn toward the chase target, else at random */
#define HandShootRoll           0xE0    /* a hand shoots when Random+1 >= this (1 in 8) */
#define FireballCapSlot         0x07    /* no new fireball while this slot is in use */
#define BaseDeathSparkleTime    0x10

/* Manhandla_ObjSpeedFrac: only the top three bits count. */
#define SpeedFracMask           0xE0

/* Manhandla_ObjFrame, the "frame image and sprite attributes" byte. */
#define Frame_AnimBit           0x01    /* animation frame 0 or 1 */
#define Frame_ImageMask         0x0F    /* 0/1 vertical hand, 2/3 horizontal hand, 4/5 base */
#define Frame_FlipH             0x40
#define Frame_FlipV             0x80    /* also the sprite attribute bit for a vertical flip */
#define Image_HorizontalHand0   0x02
#define Image_HorizontalHand1   0x03
#define ManhandlaPaletteRow     0x01    /* sprite palette row 1 */

/* Manhandla_ObjFrameAccum: bit 4 is the animation frame. */
#define FrameAccum_AnimShift    4       /* bit 4 is the animation frame */
#define RandomAnimMask          0x03    /* 0-3 extra added to the accumulator each frame */

/* Scratch bytes. */
#define AnimFrame       Tmp[0x00]   /* Manhandla_Update: the animation frame, 0 or 1 */
#define HandsLeft       Tmp[0x00]   /* Manhandla_CheckCollisions: hands of type Manhandla, minus the dying one */
#define AxisMask        Tmp[0x02]   /* Manhandla_Move: the asm's direction mask, left behind */
#define PixelsMoved     Tmp[0x03]   /* Manhandla_Move: pixels moved this frame on each axis */
#define FlipHorizontally Tmp[0x0F]  /* Manhandla_Draw: 1 = draw flipped horizontally */

/* The mask Manhandla_Move's last test leaves in [02] ($A1 shifted left three times). */
#define AxisMask_AfterUp        0x08

/* ------------------------------------------------------------------------------------------------
 * Manhandla_Update  bank 4 $A187                                                 asm:Manhandla_Update
 * Updates one Manhandla segment: the base steers and speeds up all, each moves, collides, draws.
 *
 * segment_index = object slot: 1-4 a hand, 5 the base. The base runs before the hands in a frame, so the
 * direction it sets is the one every hand moves in. Speed-up: one step per frame in which
 * Manhandla_SegmentJustDied is nonzero, however many hands died. Turns every ManhandlaTurnPeriod frames.
 */
void Manhandla_Update(u8 segment_index /*X*/)  /* clobbers X */
{
    if (segment_index == ManhandlaBase_Id) {
        if (Manhandla_SegmentJustDied != 0) {
            /* Every segment's speed (slots 5 down to 1) goes up by half a pixel a frame. */
            for (int segment = ManhandlaBase_Id; segment >= 1; segment--) {
                u16 frac = Manhandla_ObjSpeedFrac[segment] + ManhandlaSpeedStep;
                Manhandla_ObjSpeedFrac[segment] = (u8)frac;
                Manhandla_ObjSpeedWhole[segment] += frac >> 8;     /* the carry */
            }
            Manhandla_SegmentJustDied = 0;   /* it may have counted more than one hand */
        }

        /* A segment the room boundary turned around left its direction here: all take it. It is 0 only
         * until the first turn or reversal. */
        if (Manhandla_BounceDir != Dir_None)
            Manhandla_SetAllSegmentsDirection(Manhandla_BounceDir);

        if (ObjTimer[segment_index] == 0) {
            ObjTimer[segment_index] = ManhandlaTurnPeriod;
            if (Random[segment_index] >= TurnTowardTargetRoll)
                Dir_TurnObjTowardTarget8(segment_index);
            else
                Dir_TurnObjRandomly8(segment_index);
            Manhandla_BounceDir = ObjDir[ManhandlaBase_Id];
            Manhandla_SetAllSegmentsDirection(ObjDir[ManhandlaBase_Id]);
        }
    }

    /* Every segment: the hands, updated later in the frame, compare with the base's direction saved here. */
    if (segment_index == ManhandlaBase_Id)
        Manhandla_BaseDirBeforeMove = ObjDir[segment_index];
    Manhandla_Move(segment_index);
    segment_index = Manhandla_CheckCollisions(segment_index);

    /* A direction that differs from the base's before the move was reversed by the room boundary. */
    if (ObjDir[segment_index] != Manhandla_BaseDirBeforeMove)
        Manhandla_BounceDir = ObjDir[segment_index];

    /* The animation frame (bit 4 of the accumulator) goes into bit 0 of the frame byte. */
    AnimFrame = (Manhandla_ObjFrameAccum[segment_index] >> FrameAccum_AnimShift) & Frame_AnimBit;
    u8 frame = (Manhandla_ObjFrame[segment_index] & ~Frame_AnimBit) | AnimFrame;
    Manhandla_ObjFrame[segment_index] = frame;

    /* A hand shoots on the frame its frame byte changes to animation frame 0, 1 time in 8, and only while
     * slot FireballCapSlot is empty: new objects take the highest free slot from $0B down, so at most five
     * fireballs. Manhandla_ObjPrevFrame starts at 0 (room data is reset on entry). */
    if (segment_index != ManhandlaBase_Id && frame != Manhandla_ObjPrevFrame[segment_index]) {
        Manhandla_ObjPrevFrame[segment_index] = frame;
        bool anim_frame_0 = (frame & Frame_AnimBit) == 0;
        if (anim_frame_0 && Random[segment_index + 1] >= HandShootRoll && ObjType[FireballCapSlot] == 0) {
            u8 fireball_index;
            Fireball_Shoot(BossFireball, &segment_index, &fireball_index);
        }
    }

    Manhandla_Draw(segment_index);
}

/* ------------------------------------------------------------------------------------------------
 * Manhandla_CheckCollisions  bank 4 $A225                               asm:Manhandla_CheckCollisions
 * Checks one segment against Link and his weapons; handles the death of a hand and of the base.
 *
 * segment_index = object slot (1-4 a hand, 5 the base); the slot is handed back as the collision code
 * leaves it. The collisions never change the direction or the timer. The base cannot die by itself: its
 * dying metastate is reset at once, and its invincibility timer is cleared every frame, so a weapon on it
 * hits every frame (and once its HP is gone, each hit runs Damage_KillMonster again). A dying hand while
 * other hands remain becomes a DeadDummy (no kill counted, no drop); the last one keeps its type and turns
 * the base into a dying DeadDummy.
 */
u8 Manhandla_CheckCollisions(u8 segment_index /*X*/)  /* returns X */
{
    u8 dir = ObjDir[segment_index];
    u8 timer = ObjTimer[segment_index];
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&segment_index, &unused_y);
    ObjTimer[segment_index] = timer;
    ObjDir[segment_index] = dir;

    bool is_base = segment_index == ManhandlaBase_Id;
    if (is_base)
        ObjInvincibilityTimer[segment_index] = 0;   /* never temporarily invincible */

    Sample_PlayBossHitCryIfHit(segment_index);      /* never cries for the base: its timer was just cleared */

    if (ObjMetastate[segment_index] == Metastate_Normal)
        return segment_index;                        /* still alive */
    u8 zero = Shove_Reset(segment_index);

    if (is_base) {
        ObjMetastate[segment_index] = zero;          /* Metastate_Normal: the base dies only with the last hand */
        return segment_index;
    }

    /* A hand just died. Count the hands still of type Manhandla (this one included; those dead before are
     * DeadDummy or gone), then leave this one out. */
    u8 hands = 0;
    for (int hand = FirstMonster_Id; hand <= ManhandlaHandCount; hand++) {
        if (ObjType[hand] == Manhandla)
            hands++;
    }
    HandsLeft = hands - 1;

    if ((s8)HandsLeft > 0) {
        ObjType[segment_index] = DeadDummy;
    } else {
        /* The last hand: the base becomes a DeadDummy already in its first death sparkle step (no wait for
         * the DeadDummy's own update); this hand keeps its type while it dies. */
        Sample_PlayBossDeathCry();
        ObjType[ManhandlaBase_Id] = DeadDummy;
        ObjMetastate[ManhandlaBase_Id] = Metastate_FirstDeathSparkle;
        ObjTimer[ManhandlaBase_Id] = BaseDeathSparkleTime;
    }
    Manhandla_SegmentJustDied++;                     /* the base speeds up on its next update */
    return segment_index;
}

/* ------------------------------------------------------------------------------------------------
 * Manhandla_SetAllSegmentsDirection  bank 4 $A285               asm:Manhandla_SetAllSegmentsDirection
 * Sets the facing direction of all five segments (object slots 1-5).
 */
void Manhandla_SetAllSegmentsDirection(u8 direction /*A*/)
{
    for (int segment = ManhandlaSegmentCount; segment >= 1; segment--)
        ObjDir[segment] = direction;
}

/* ------------------------------------------------------------------------------------------------
 * Manhandla_Move  bank 4 $A28E                                                     asm:Manhandla_Move
 * Moves a segment by its 16-bit speed along its direction and turns it around at the room boundary.
 *
 * segment_index = object slot. The speed is pixels.fraction a frame; the fraction carries into one more
 * pixel. A diagonal moves the full amount on both axes. No tile collision and no knockback: only the room
 * boundary stops a segment (Flyer_BoundByRoom reverses ObjDir). Leaves PixelsMoved behind.
 */
void Manhandla_Move(u8 segment_index /*X*/)
{
    /* The speed's low byte is only ever $00 or $80: the mask changes nothing. */
    u16 frac = (Manhandla_ObjSpeedFrac[segment_index] & SpeedFracMask) + Manhandla_ObjPosFrac[segment_index];
    Manhandla_ObjPosFrac[segment_index] = (u8)frac;
    bool carry = frac > 0xFF;
    u8 pixels = Manhandla_ObjSpeedWhole[segment_index] + carry;
    PixelsMoved = pixels;

    /* asm: one mask, shifted left per direction bit, selects the bit to test and supplies the carry each
     * ADC / SBC needs; the C adds and subtracts plainly. */
    u8 dir = ObjDir[segment_index];
    if (dir & Dir_Right)
        ObjX[segment_index] += pixels;
    if (dir & Dir_Left)
        ObjX[segment_index] -= pixels;
    if (dir & Dir_Down)
        ObjY[segment_index] += pixels;
    if (dir & Dir_Up)
        ObjY[segment_index] -= pixels;
    AxisMask = AxisMask_AfterUp;              /* left behind as the asm leaves it */

    /* Bit 4 of the accumulator is the animation frame: a faster segment animates faster. */
    /* asm: the carry of the first addition goes into the second (no CLC between). */
    u16 step = (Random[segment_index + 1] & RandomAnimMask) + pixels;
    Manhandla_ObjFrameAccum[segment_index] += (u8)step + (step > 0xFF);

    Flyer_BoundByRoom(segment_index);

    /* Not needed (an RTS would do): no caller uses what it leaves, and Manhandla_Draw fetches the
     * position again. */
    Anim_FetchObjPosForSpriteDescriptor(segment_index);
}

/* ------------------------------------------------------------------------------------------------
 * Manhandla_Draw  bank 4 $A2EF                                                     asm:Manhandla_Draw
 * Draws one segment from its "frame image and sprite attributes" byte (Manhandla_ObjFrame).
 *
 * The horizontal hands' two images are drawn as two different halves; the base and the vertical hands
 * as mirrored pairs. All segments use sprite palette row 1.
 */
void Manhandla_Draw(u8 segment_index /*X*/)  /* clobbers X */
{
    Anim_FetchObjPosForSpriteDescriptor(segment_index);     /* also clears FlipHorizontally */

    u8 frame = Manhandla_ObjFrame[segment_index];
    Anim_SetSpriteDescriptorAttributes((frame & Frame_FlipV) | ManhandlaPaletteRow);
    if (frame & Frame_FlipH)
        FlipHorizontally++;

    u8 image = frame & Frame_ImageMask;
    u8 unused_x, unused_y;
    if (image == Image_HorizontalHand0 || image == Image_HorizontalHand1)
        Anim_DrawObjectNotMirrored(image, segment_index, &unused_x, &unused_y);
    else
        Anim_DrawObjectMirrored(image, segment_index, &unused_x, &unused_y);
}
