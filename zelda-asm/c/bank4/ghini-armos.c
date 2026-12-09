/* bank4/ghini-armos.c: asm/bank4/ghini-armos.asm as pseudo-C.
 *
 * The Ghini (type $21) and its sprite; the fade-in shared by the Armos (type $1E) and the flying Ghini
 * (type $22), with the secrets under seven Armos statues; the Armos's update and sprite. A Ghini's death
 * kills every flying Ghini; nothing else does, as no weapon touches a flying Ghini.
 */
#include "../zelda.h"

#define GhiniTurnRate         0xFF   /* never below Random+1: it always tests for the target in line */
#define FlyingGhiniDying      0x11   /* the metastate a Ghini's death gives every flying Ghini */

/* The Armos's wake-up. */
#define StairsTile            0x70
#define FloorTile             0x26
#define SecretCount           7      /* Armos_SecretRoomIds and Armos_SecretXs */
#define SecretArmosY          0x80
#define BraceletSecret        0      /* index 0, room $24: the power bracelet; the others hide stairs */
#define Item_PowerBracelet    0x14
#define ArmosGridOffset       0x03   /* its Y is a multiple of $10, a walker's grid point has $D in the low nibble */
#define ArmosSlowQSpeed       0x20   /* 0.5 pixel a frame when Random+1 < $80 */
#define ArmosFastQSpeed       0x60   /* 1.5 */

#define ArmosFramesPerImage   6
#define ArmosImageSetBit      0x02   /* images 0, 1 the first frame (front, back); 2, 3 the second */
#define ArmosBackImage        1

/* Scratch bytes. */
#define GhiniImage        Tmp[0x0D]
#define FlipHorizontally  Tmp[0x0F]
#define NewTile           Tmp[0x00]   /* the tile that replaces the statue */

/* ------------------------------------------------------------------------------------------------
 * Ghini_Update  bank 4 $8C6B                                                          asm:Ghini_Update
 * Updates a Ghini ($21): wanders toward Link, draws, checks hits; its death kills all flying Ghinis.
 *
 * 9 HP. With turn rate $FF it turns toward the chase target at every grid point where the target is in
 * line. The draw tests Link's touch; the collision test adds the weapons (and tests Link again).
 */
void Ghini_Update(u8 ghini_index /*X*/)  /* clobbers X */
{
    ghini_index = Wanderer_Update(GhiniTurnRate, ghini_index);
    ghini_index = Ghini_DrawAndCheckLinkCollision(ghini_index);
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&ghini_index, &unused_y);
    if (ObjMetastate[ghini_index] == Metastate_Normal)
        return;

    /* Dying: every flying Ghini in slots $0B down to 1 dies with it. */
    for (u8 slot = LastMonster_Id; slot != 0; slot--)
        if (ObjType[slot] == FlyingGhini)
            ObjMetastate[slot] = FlyingGhiniDying;
}

/* ------------------------------------------------------------------------------------------------
 * Ghini_DrawAndCheckLinkCollision  bank 4 $8C8D                    asm:Ghini_DrawAndCheckLinkCollision
 * Draws a Ghini or flying Ghini facing its direction, then checks its collision with Link only.
 *
 * Its back when the direction has up in it, else its front; flipped when moving right seen from the
 * front, or left seen from the back.
 */
u8 Ghini_DrawAndCheckLinkCollision(u8 ghini_index /*X*/)  /* returns X */
{
    GhiniImage = Anim_FetchObjPosForSpriteDescriptor(ghini_index);    /* 0: its back */
    u8 dir = ObjDir[ghini_index];
    if (dir & Dir_Up) {
        if (dir & Dir_Left)
            FlipHorizontally++;
    } else {
        GhiniImage++;                        /* the front */
        if (dir & Dir_Right)
            FlipHorizontally++;
    }
    return Obj_DrawNotMirroredAndCheckLinkCollision(GhiniImage, ghini_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DrawNotMirroredAndCheckLinkCollision  bank 4 $8CAC   asm:Obj_DrawNotMirroredAndCheckLinkCollision
 * Draws the object not mirrored, then checks its collision with Link only (no weapon tests).
 *
 * Also the draw tail of the Boulder.
 */
u8 Obj_DrawNotMirroredAndCheckLinkCollision(u8 frame_image /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    obj_index = Anim_DrawObjectNotMirrored(frame_image, obj_index);
    Link_CheckMonsterTouch(obj_index);
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Armos_InitOrFlyingGhiniFadeIn  bank 4 $8CC0                        asm:Armos_InitOrFlyingGhiniFadeIn
 * Fades in an Armos ($1E) or flying Ghini ($22) over ObjTimer frames, then finishes waking it.
 *
 * It runs again every frame while the timer is nonzero (the object is flagged uninitialized again) and
 * draws on even timer values: the fading object already hurts Link where drawn. On the frame the timer
 * is 0 an Armos reveals its secret (stairs, or the power bracelet in room $24), turns its statue square
 * into floor or stairs, and picks its speed. The stairs are not kept in the room flags and have no quest
 * test: they come back each time that Armos wakes.
 */
void Armos_InitOrFlyingGhiniFadeIn(u8 statue_index /*X*/)  /* clobbers X */
{
    u8 timer = ObjTimer[statue_index];
    ObjUninitialized[statue_index] = timer;  /* still fading: run the init again next frame */

    if (timer == 0 && ObjType[statue_index] != FlyingGhini) {
        /* An Armos wakes. */
        NewTile = StairsTile;
        bool hides_stairs = false;
        for (s8 secret = SecretCount - 1; secret >= 0; secret--) {
            if (RoomId != Armos_SecretRoomIds[secret] || ObjX[statue_index] != Armos_SecretXs[secret]
                || ObjY[statue_index] != SecretArmosY)
                continue;
            if (secret != BraceletSecret) {
                hides_stairs = true;
                break;
            }
            /* The power bracelet: the room item (activated) where the Armos stood. Already taken, it
             * stays active, but the room item's code tests the same flag and ignores it. */
            ObjY[RoomItem_Id] = SecretArmosY;
            ObjX[RoomItem_Id] = ObjX[statue_index];
            ObjState[RoomItem_Id] = 0;
            RoomItemId = Item_PowerBracelet;
            u8 y_out;
            bool not_taken = RoomFlags_GetItemTaken(&y_out);
            if (not_taken)
                Sfx_PlaySecretFoundTune();
            break;
        }
        if (!hides_stairs)
            NewTile = FloorTile;

        /* asm:Armos_InitOrFlyingGhiniFadeIn@UseChosenTile */
        u8 tile = NewTile;
        if (tile == StairsTile)
            Sfx_PlaySecretFoundTune();
        ReturnToBank4++;
        statue_index = Tile_ChangeTileObjTiles(tile, statue_index);   /* the statue's 2x2 tiles */
        ObjGridOffset[statue_index] = ArmosGridOffset;
        /* Random+1 below $80 (bit 7 clear): 0.5 pixel a frame; else 1.5. */
        bool fast = (s8)Random[statue_index + 1] < 0;
        ObjQSpeedFrac[statue_index] = fast ? ArmosFastQSpeed : ArmosSlowQSpeed;
    }

    /* asm:Armos_InitOrFlyingGhiniFadeIn@FinishInit */
    ObjInputDir[statue_index] = Dir_Down;
    ObjDir[statue_index] = Dir_Down;
    if (ObjTimer[statue_index] & 1)
        return;                              /* odd timer: not drawn (the object flickers) */
    if (ObjType[statue_index] == FlyingGhini) {
        Ghini_FinishFlyingFadeIn(statue_index);
        return;
    }
    Armos_DrawAndCheckCollisions(statue_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ghini_FinishFlyingFadeIn  bank 4 $8D42                                  asm:Ghini_FinishFlyingFadeIn
 * Flying Ghini tail of the fade-in above: draws it and, once the timer is 0, starts it as a flyer.
 */
void Ghini_FinishFlyingFadeIn(u8 ghini_index /*X*/)  /* clobbers X */
{
    ghini_index = Ghini_DrawAndCheckLinkCollision(ghini_index);
    if (ObjUninitialized[ghini_index] != 0)
        return;                              /* still fading in */
    Obj_ResetMetastateAndTimer(ghini_index);
    Flyer_FinishInit(ghini_index);           /* flight state SpeedUp, top speed $A0, speed $1F */
}

/* ------------------------------------------------------------------------------------------------
 * Armos_Update  bank 4 $8D50                                                          asm:Armos_Update
 * Updates a woken Armos ($1E): walks like a Goriya (never shoots), animates, draws, checks hits.
 *
 * 3 HP. On a grid point it faces the chase target along the longer axis when nearer than $51 pixels.
 * Shoved, it is not animated.
 */
void Armos_Update(u8 armos_index /*X*/)  /* clobbers X */
{
    Goriya_Update(armos_index);
    if (ObjShoveDir[armos_index] == Dir_None && --ObjAnimCounter[armos_index] == 0) {
        ObjAnimCounter[armos_index] = ArmosFramesPerImage;
        ObjAnimFrame[armos_index] ^= ArmosImageSetBit;    /* the other image set */
    }
    Armos_DrawAndCheckCollisions(armos_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Armos_DrawAndCheckCollisions  bank 4 $8D69                          asm:Armos_DrawAndCheckCollisions
 * Draws an Armos and checks collisions: with Link only while it fades in, with weapons too afterwards.
 *
 * A dying Armos becomes a DeadDummy: no drop, and no kill counted.
 */
void Armos_DrawAndCheckCollisions(u8 armos_index /*X*/)  /* clobbers X */
{
    u8 image = Anim_FetchObjPosForSpriteDescriptor(armos_index);     /* 0: the front */
    if (ObjDir[armos_index] == Dir_Up)
        image = ArmosBackImage;
    image += ObjAnimFrame[armos_index];
    armos_index = Anim_DrawObjectNotMirrored(image, armos_index);

    if (ObjTimer[armos_index] != 0) {
        Link_CheckMonsterTouch(armos_index); /* still fading in: no weapon touches it */
        return;
    }
    u8 unused_y = Unused;
    Collision_CheckMonsterVsWeaponsAndLink(&armos_index, &unused_y);
    if (ObjMetastate[armos_index] != Metastate_Normal)
        ObjType[armos_index] = DeadDummy;
}
