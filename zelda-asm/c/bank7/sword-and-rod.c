/* bank7/sword-and-rod.c: src/bank7/sword-and-rod.asm as pseudo-C.
 *
 * The swing of the sword (slot $0D, states 1-5) and of the rod (slot $12, states $31-$35): a timer per
 * state, the weapon placed beside Link and drawn, and on state 3 the sword shot or the magic shot in slot
 * $0E.
 *
 * Frames from the button press (frame 0): state 1 on frames 0-3 (not drawn), state 2 on frames 4-11,
 * state 3 on frame 12 (the shot), state 4 on frame 13, state 5 on frame 14 (not drawn), free on frame 15.
 * Each state change also sets Link's animation counter, which times his own item-use state.
 *
 * The shared RTS Sword_UpdateSwordOrRod_Return is each early "return" below:
 * inlined here: asm:Sword_UpdateSwordOrRod_Return
 */
#include "../zelda.h"

/* Scratch bytes. [00] holds the start of the state's offsets, then the weapon's X for drawing. */
#define StateOffsets     Tmp[0x00]
#define DrawX            Tmp[0x00]
#define DrawY            Tmp[0x01]
#define FullHearts       Tmp[0x00]    /* SwordShot_Make: the low nibble of HeartValues */
#define WeaponFrame      Tmp[0x0C]    /* 0 vertical, 1 horizontal */
#define DrawFlipped      Tmp[0x0F]    /* nonzero: the image is flipped horizontally */

#define WeaponKindMask       0xF0     /* the high nibble: $30 a rod; $10, $20 (or 0) an arrow */
#define RodStates            0x30     /* the rod's states are $31-$35; the arrow's (same slot) are below */
#define WeaponStepMask       0x0F     /* the step 1-5 in the low nibble */
#define WeaponStep_Wield     1        /* positioned but not drawn; lasts until the counter set by the wield runs out */
#define WeaponStep_Shoot     3        /* the frame the shot is made */
#define WeaponStep_Last      5        /* not drawn */
#define WeaponSteps          6        /* past the last step: the slot is freed */
#define WieldStepFrames      8        /* frames of the step after the wield step */
#define OtherStepFrames      1
#define OffsetsPerStep       4        /* the offset tables have one entry per direction index in each step */
#define ItemSlot_Sword       0        /* the images Anim_WriteItemSprites draws */
#define ItemSlot_Rod         8
#define RodPaletteBit        0x01     /* the rod: palette row 5 */
#define Tune0_MagicShot      0x04
#define ShotDistance         0x10     /* the shot starts this far ahead of Link */
#define ShotMinX             0x14     /* a sideways shot starting outside $14-$EB is dropped */
#define ShotMaxX             0xEC
#define SwordShotQSpeed      0xC0     /* 3 pixels a frame */
#define MagicShotQSpeed      0xA0     /* 2.5 pixels a frame */
#define HeartContainersShift 4        /* high nibble of HeartValues: heart containers - 1 */
#define FullHeartsMask       0x0F
#define HalfHeart            0x80     /* HeartPartial from here up is drawn full */
#define Sample_SwordShot     1

/* ------------------------------------------------------------------------------------------------
 * Rod_UpdateRodOrArrow  bank 7 $F73E                                             asm:Rod_UpdateRodOrArrow
 * Updates object slot $12: a rod (state $3x) goes to the sword routine, an arrow to the arrow one.
 *
 * The rod and the arrow share this slot, so neither can be used while the other is active. State 0 also
 * goes to the arrow routine, which returns.
 */
void Rod_UpdateRodOrArrow(u8 weapon_index /*X*/)
{
    if ((ObjState[weapon_index] & WeaponKindMask) >= RodStates)
        Sword_UpdateSwordOrRod(weapon_index);
    else
        Boomerang_UpdateOrArrow(weapon_index);
}

/* ------------------------------------------------------------------------------------------------
 * Sword_UpdateSwordOrRod  bank 7 $F769                                         asm:Sword_UpdateSwordOrRod
 * Runs the swing of the sword (slot $0D) or rod (slot $12): states 1 to 5, drawing, and the shot.
 *
 * ObjAnimCounter[weapon_index] = frames left in the step (5 when wielded; this runs later in the same
 * frame as the wield and already counts one off).
 */
void Sword_UpdateSwordOrRod(u8 weapon_index /*X*/)
{
    u8 step = ObjState[weapon_index] & WeaponStepMask;
    if (step == 0)
        return;     /* the slot is empty */

    if (--ObjAnimCounter[weapon_index] == 0) {
        /* The step is over: the next one lasts 8 frames after the wield step, else 1. Link's animation
         * counter gets the same, which times his state ($11, then $31 for a frame, then 0). */
        u8 frames = step == WeaponStep_Wield ? WieldStepFrames : OtherStepFrames;
        ObjAnimCounter[Link_Id] = frames;
        ObjAnimCounter[weapon_index] = frames;
        ObjState[weapon_index]++;
        if ((ObjState[weapon_index] & WeaponStepMask) >= WeaponSteps) {
            Obj_ResetState(weapon_index);
            return;
        }
    }

    DrawFlipped = 0;
    step = ObjState[weapon_index] & WeaponStepMask;
    if (step == WeaponStep_Last)
        return;

    /* The weapon takes Link's direction every frame (he may have turned), and its place beside him from
     * the tables: entry (step - 1) * 4 + the direction index. */
    StateOffsets = (u8)((step - 1) * OffsetsPerStep);
    ObjDir[weapon_index] = ObjDir[Link_Id];
    u8 dir_index;
    Dir_GetOpposite(ObjDir[Link_Id], &dir_index);
    u8 entry = StateOffsets + dir_index;
    ObjX[weapon_index] = ObjX[Link_Id] + Sword_LinkToWeaponOffsetsX[entry];
    DrawX = ObjX[weapon_index];
    ObjY[weapon_index] = ObjY[Link_Id] + Sword_LinkToWeaponOffsetsY[entry];
    DrawY = ObjY[weapon_index];

    /* The image: up in the wield step (never drawn), else the weapon's direction. */
    u8 image_dir = step == WeaponStep_Wield ? Dir_Up : ObjDir[weapon_index];
    Dir_GetOpposite(image_dir, &dir_index);
    WeaponFrame = Anim_WeaponFramesByRDir[dir_index];

    /* Attributes: the base flips the image vertically for down. The rod is palette row 5; the sword
     * row 4, 5 or 6 for the wooden, white and magic sword. */
    u8 attributes = Anim_WeaponBaseAttrsByRDir[dir_index];
    if (weapon_index != Sword_Id)
        attributes |= RodPaletteBit;
    else
        attributes = attributes + InvSword - 1;
    Anim_SetSpriteDescriptorAttributes(attributes);
    if (dir_index == DirIndex_Left)
        DrawFlipped = 1;

    if ((ObjState[weapon_index] & WeaponStepMask) == WeaponStep_Wield)
        return;     /* positioned, not shown */
    u8 unused_y;
    Anim_WriteItemSprites(weapon_index, weapon_index == Sword_Id ? ItemSlot_Sword : ItemSlot_Rod,
                          &weapon_index, &unused_y);    /* hands X back */

    /* Step 3 lasts one frame (frame 12): one shot per swing. */
    if ((ObjState[weapon_index] & WeaponStepMask) != WeaponStep_Shoot)
        return;
    if (weapon_index != Arrow_Id) {
        SwordShot_Make();       /* asm: a branch to it */
        return;
    }

    /* The rod: a magic shot, one at a time. An empty slot or a sword shot ($10, $11) is overwritten. */
    u8 shot = ObjState[SwordShot_Id];
    if (shot & MagicShotState_Flying)  /* asm: tests 0 first, then bit 7 */
        return;
    Tune0Request = Tune0_MagicShot;
    SwordShot_SetUpWithState(MagicShotState_Flying, SwordShot_Id);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_SetUpWithState  bank 7 $F82A                                     asm:SwordShot_SetUpWithState
 * Starts the shot in slot $0E: state from A, $10 pixels ahead of Link, speed by kind of shot.
 *
 * state = SwordShotState_Flying or MagicShotState_Flying. A sideways shot too near the left or right edge
 * is dropped at once (state 0), its sound already requested.
 */
void SwordShot_SetUpWithState(u8 state /*A*/, u8 shot_index /*X*/)
{
    ObjState[shot_index] = state;
    Link_PlaceWeaponAhead(ShotDistance, shot_index);     /* and Link's direction */

    if (ObjDir[shot_index] & Dir_Horizontal) {
        if (ObjX[shot_index] < ShotMinX || ObjX[shot_index] >= ShotMaxX) {
            Obj_ResetState(shot_index);
            return;
        }
    }
    ObjQSpeedFrac[shot_index] = (ObjState[shot_index] & MagicShotState_Flying) ? MagicShotQSpeed : SwordShotQSpeed;
    ObjGridOffset[shot_index] = ObjGridOffset[Link_Id];  /* the shot starts with Link's grid offset */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_ResetState  bank 7 $F855                                                         asm:Obj_ResetState
 * Sets ObjState,X to 0, which frees a weapon slot or puts a monster back in its state 0.
 *
 * Returns 0.
 */
u8 Obj_ResetState(u8 obj_index /*X*/)
{
    ObjState[obj_index] = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * SwordShot_Make  bank 7 $F85A                                                         asm:SwordShot_Make
 * Makes a sword shot in slot $0E if the slot is empty and Link's health is full.
 *
 * "Full": full hearts = heart containers - 1 and HeartPartial >= $80, so Link may be short by less than
 * half a heart. Any shot in slot $0E blocks a new one. IsSwordShotForced is only ever cleared, so the
 * health test always applies.
 */
void SwordShot_Make(void)
{
    if (ObjState[SwordShot_Id] != 0)
        return;
    if (!IsSwordShotForced) {
        FullHearts = HeartValues & FullHeartsMask;
        if ((HeartValues >> HeartContainersShift) != FullHearts)
            return;     /* a whole heart or more is missing */
        if (HeartPartial < HalfHeart)
            return;
    }
    Sample_Play(Sample_SwordShot);
    SwordShot_SetUpWithState(SwordShotState_Flying, SwordShot_Id);   /* a branch always taken */
}
