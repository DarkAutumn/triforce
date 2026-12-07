/* bank7/fire.c: src/bank7/fire.asm as pseudo-C.
 *
 * Link's fires (candle or book) in slots $10 and $11: state $21 moves half a pixel a frame for $10 pixels,
 * state $22 stands $3F frames (the book's starts standing, with $4F), then the slot is freed. A standing
 * fire lights a dark dungeon room; a fire in either state hurts Link (knockback and half a heart).
 *
 * The shared RTS Fire_Update_Return is each early "return" of Fire_Update:
 * inlined here: asm:Fire_Update_Return
 */
#include "../zelda.h"

/* Scratch bytes. */
#define FireIndex      Tmp[0x00]    /* the fire's slot, kept across the midpoint calls */
#define DefenderIndex  Tmp[0x00]    /* Shove_Begin: the object shoved (Link) */
#define MovingDir      Tmp[0x0F]    /* Obj_MoveByQSpeed's direction */
#define FrameMirror    Tmp[0x0C]    /* 0: not mirrored */
#define HarmHearts     Tmp[0x0D]    /* Link_BeHarmed: whole hearts lost ... */
#define HarmFraction   Tmp[0x0E]    /* ... and the fraction ($80 = half a heart) */

#define FireState_Moving   0x21
#define FireTravel         0x10     /* a moving fire stops this far from where it started */
#define SignBit            0x80     /* the N flag Math_Abs tests: the sign of the sum */
#define FireStandFrames    0x3F
#define FireFlipFrames     4        /* the image flips horizontally every 4 frames */
#define LinkMiddle         2        /* Obj_GetWideMiddle: Link's midpoint at [04], [05] */
#define FireMiddle         0        /* ... the fire's at [02], [03] */
#define FireContactRange   0x0E     /* the midpoints less than this apart on both axes touch */
#define HalfHeart          0x80
#define WideHalf           8        /* half of a 16-pixel-wide object */

/* ------------------------------------------------------------------------------------------------
 * Fire_Update  bank 7 $F886                                                               asm:Fire_Update
 * Updates one fire of Link's (candle or book): moves it, burns it out, lights the room, hurts Link.
 *
 * fire_index = $10 or $11, state $21 (moving) or $22 (standing). The dark room lights only from the
 * standing state.
 * Quirk kept: Link_BeHarmed gets the fire's slot as the attacker, so its whirlwind test (no hurt sound for
 * type $2E) reads ObjType past that array's 13 entries: RoomObjTemplateType ($35F) for slot $10, $360 for
 * $11. Shove_Begin takes the axis, at grid offset 0, from [0B], here Collision_TestPoints' vertical distance.
 */
void Fire_Update(u8 fire_index /*X*/)
{
    bool standing = true;
    if (ObjState[fire_index] == FireState_Moving) {
        /* Move with the grid offset at 0, so Obj_MoveByQSpeed's limit never stops it; the offset then
         * counts the signed distance gone. Q-speed $20 (Candle_Wield): a pixel every second frame. */
        u8 distance = ObjGridOffset[fire_index];
        ObjGridOffset[fire_index] = 0;
        MovingDir = ObjDir[fire_index];
        Obj_MoveByQSpeed(fire_index);
        distance += ObjGridOffset[fire_index];
        ObjGridOffset[fire_index] = distance;
        if (Math_Abs(distance, distance & SignBit) == FireTravel) {
            ObjTimer[fire_index] = FireStandFrames;
            ObjState[fire_index]++;     /* standing */
        } else {
            standing = false;
        }
    }

    if (standing) {
        if (ObjTimer[fire_index] == 0) {
            Obj_ResetState(fire_index);     /* burnt out: the slot is free */
            return;
        }
        /* A dark dungeon room not lit yet starts its fade to light (and goes on over the next frames). */
        if (CurLevel != Level_Overworld)
            Candle_UpdateRoomLight();
    }

    /* Draw, sprite palette row 6. */
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(FireFlipFrames, fire_index);
    Anim_SetObjHFlipForSpriteDescriptor(fire_index);
    Anim_SetSpriteDescriptorRedPaletteRow();
    FrameMirror = 0;
    u8 unused_y;
    Anim_DrawObjectWithType(0, fire_index, StandingFire, &fire_index, &unused_y);

    /* Link: not while he is invincible (as the clock keeps him). */
    if (ObjInvincibilityTimer[Link_Id] != 0)
        return;
    FireIndex = fire_index;
    Obj_GetWideMiddle(Link_Id, LinkMiddle);
    Obj_GetWideMiddle(FireIndex, FireMiddle);
    if (Collision_TestPoints(FireContactRange, &unused_y))
        return;     /* not touching */

    /* Knock Link back ($20 pixels, $18 invincibility) and take half a heart, less with a ring. */
    fire_index = FireIndex;
    DefenderIndex = Link_Id;
    Shove_Begin(fire_index);
    HarmHearts = 0;
    HarmFraction = HalfHeart;
    Link_BeHarmed(fire_index);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_GetWideMiddle  bank 7 $F90D                                                   asm:Obj_GetWideMiddle
 * Stores the midpoint of a 16-pixel-wide object: X + 8, Y + 8.
 *
 * result_offset = 0 or 2: the midpoint goes to [02 + offset] (X) and [03 + offset] (Y).
 */
void Obj_GetWideMiddle(u8 obj_index /*X*/, u8 result_offset /*Y*/)
{
    Tmp[0x02 + result_offset] = ObjX[obj_index] + WideHalf;
    Tmp[0x03 + result_offset] = ObjY[obj_index] + WideHalf;
}
