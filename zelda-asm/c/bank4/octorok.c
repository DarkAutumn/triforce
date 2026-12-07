/* bank4/octorok.c: src/bank4/octorok.asm as pseudo-C.
 *
 * The Octorok (RedOctorok, RedFastOctorok, BlueOctorok, BlueFastOctorok): walk and turn toward the chase
 * target, spit flying rocks, pick the sprite frame for the facing; and the shared tail "draw mirrored,
 * then check collisions".
 */
#include "../zelda.h"

#define BlueOctorokTurnRate   0xA0    /* the blue ones face a target in line more often */
#define RedOctorokTurnRate    0x70
#define SlowOctorokQSpeed     0x20    /* half a pixel a frame; the fast ones twice that */
#define OctorokAnimTime       6       /* frames per animation frame */
#define OctorokAnimSetToggle  3       /* 6 frame images, 2 sets of 3 (left, up, down): set base 0 or 3 */

/* Frame image offset within a set, by facing. */
#define Image_Horizontal      0       /* the left-facing image, flipped when facing right */
#define Image_Up              1
#define Image_Down            2
#define Dir_Vertical          (Dir_Down | Dir_Up)

#define FlipHorizontally      Tmp[0x0F]   /* cleared by Anim_FetchObjPosForSpriteDescriptor */

/* ------------------------------------------------------------------------------------------------
 * Octorok_Update  bank 4 $8BFF                                                     asm:Octorok_Update
 * Updates an Octorok: walks and turns toward Link, tries to spit a rock, animates, draws, checks hits.
 *
 * The walking q-speed is stored only when Shooter_RunShootTimer passes its random gate (every frame for
 * the blue ones); until then the init's speed stays. While the shoot timer runs the Octorok stands still
 * and does not turn. No clock or stun test here: Walker_Move and Shooter_RunShootTimer have their own.
 */
void Octorok_Update(u8 octorok_index /*X*/)  /* clobbers X */
{
    Wanderer_ObjTurnRate[octorok_index] = ObjType[octorok_index] >= BlueOctorok ? BlueOctorokTurnRate
                                                                                : RedOctorokTurnRate;
    octorok_index = Wanderer_MoveAndTurn(octorok_index);   /* sets or clears "wants to shoot" */

    u8 type = ObjType[octorok_index];
    bool slow = type == RedOctorok || type == BlueOctorok;
    u8 walk_qspeed = slow ? SlowOctorokQSpeed : SlowOctorokQSpeed * 2;
    Shooter_RunShootTimer(walk_qspeed, octorok_index, FlyingRock);
    Anim_FetchObjPosForSpriteDescriptor(octorok_index);

    u8 dir = ObjDir[octorok_index];
    u8 image;
    if (dir & Dir_Vertical) {
        image = dir == Dir_Up ? Image_Up : Image_Down;
    } else {
        if (dir == Dir_Right)
            FlipHorizontally++;
        image = Image_Horizontal;
    }

    if (--ObjAnimCounter[octorok_index] == 0) {
        ObjAnimCounter[octorok_index] = OctorokAnimTime;
        ObjAnimFrame[octorok_index] ^= OctorokAnimSetToggle;
    }
    image += ObjAnimFrame[octorok_index];

    if (ObjDir[octorok_index] & Dir_Vertical) {
        Obj_DrawMirroredAndCheckCollisions(image, octorok_index);   /* falls in */
        return;
    }
    u8 unused_y;
    Anim_DrawObjectNotMirrored(image, octorok_index, &octorok_index, &unused_y);
    Collision_CheckMonsterVsWeaponsAndLink(&octorok_index, &unused_y);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DrawMirroredAndCheckCollisions  bank 4 $8C65                  asm:Obj_DrawMirroredAndCheckCollisions
 * Draws the object mirrored, then checks it against Link's weapons and Link (shared tail).
 *
 * Also the draw tail of the Tektite. The sprite position is the one Anim_FetchObjPosForSpriteDescriptor
 * left in [00] and [01].
 */
void Obj_DrawMirroredAndCheckCollisions(u8 frame_image /*A*/, u8 obj_index /*X*/)  /* clobbers X */
{
    u8 unused_y;
    Anim_DrawObjectMirrored(frame_image, obj_index, &obj_index, &unused_y);
    Collision_CheckMonsterVsWeaponsAndLink(&obj_index, &unused_y);
}
