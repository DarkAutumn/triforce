/* bank7/bomb.c: src/bank7/bomb.asm as pseudo-C.
 *
 * Link's bombs in slots $10 and $11 (shared with the candle's fires): $11 placed, $12 the fuse ($30 frames),
 * $13 the blast ($18 frames, the only state that hurts; monsters and rock walls test it themselves), $14 the
 * fading clouds ($0C frames), then the slot is free. A dungeon's bombable wall near the bomb opens on the
 * frame the blast ends. Nothing in this file damages anything.
 *
 * The shared RTS Bomb_Update_Return is each early "return" below: inlined here: asm:Bomb_Update_Return
 */
#include "../zelda.h"

/* Scratch bytes. */
#define DrawX          Tmp[0x00]    /* where Anim_WriteItemSprites draws */
#define DrawY          Tmp[0x01]
#define WallDir        Tmp[0x02]    /* the direction bit of the wall in reach (Door_FindTypeByDirBit reads it) */
#define LeftAttr       Tmp[0x04]    /* sprite attributes of the two halves */
#define RightAttr      Tmp[0x05]
#define CloudFrame     Tmp[0x0C]    /* the frame image */
#define DrawFlipped    Tmp[0x0F]

#define KindMask           0xF0     /* ObjState's high nibble: $10 a bomb, $20 a fire */
#define BombStates         0x10
#define BombStepMask       0x0F
#define BombStep_Fuse      2        /* the bomb itself is drawn */
#define BombStep_Blast     3        /* the only damaging step */
#define BombStep_Fade      4
#define BombStep_Done      5        /* frees the slot at once */
#define Sfx_BombBlast      0x10
#define WallReach          0x18     /* the bomb within this many pixels of a hotspot on both axes */
#define SignBit            0x80     /* the N flag Math_Abs tests: the sign of the difference */
#define DoorType_Bombable  4
#define DoorCmd_Open       6
#define Walls              4        /* entries of Bomb_WallHotspotsX and Y: 0 up, 1 down, 2 left, 3 right */
#define ItemSlot_Bomb      1        /* the bomb's images: 0 the bomb, 1-3 the clouds */
#define CloudPalette       1
#define OuterClouds        3
#define OddFrameOffsets    6        /* odd frames: the second set of offsets, 6 bytes on */

/* ------------------------------------------------------------------------------------------------
 * Bomb_UpdateBombOrFire  bank 7 $F92A                                           asm:Bomb_UpdateBombOrFire
 * Updates one bomb-or-fire slot: nothing if empty, Bomb_Update for state $1x, else Fire_Update.
 *
 * Called for slots $10 and $11 every frame of play.
 */
void Bomb_UpdateBombOrFire(u8 obj_index /*X*/)
{
    u8 state = ObjState[obj_index];
    if (state == 0)
        return;
    if ((state & KindMask) == BombStates)
        Bomb_Update(obj_index);
    else
        Fire_Update(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_Update  bank 7 $F937                                                               asm:Bomb_Update
 * Steps a bomb through fuse, blast and fade when its timer runs out, then draws it.
 *
 * $11 -> $12 on the first update (Bomb_Wield leaves the timer 0). The explosion sound is requested once,
 * when the blast begins.
 */
void Bomb_Update(u8 bomb_index /*X*/)
{
    if (ObjTimer[bomb_index] != 0) {
        Bomb_Draw(bomb_index);
        return;
    }

    /* The time of the next step, by the step being left. */
    u8 step = ObjState[bomb_index] & BombStepMask;
    ObjTimer[bomb_index] = Bomb_StateTimes[step - 1];
    ObjState[bomb_index]++;

    step = ObjState[bomb_index] & BombStepMask;
    if (step == BombStep_Blast)
        Sfx_Play(Sfx_BombBlast);
    if (step == BombStep_Done) {
        ObjTimer[bomb_index] = Obj_ResetState(bomb_index);   /* state 0, timer 0, not drawn */
        return;
    }
    Bomb_TryOpenWall(step, bomb_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_TryOpenWall  bank 7 $F960                                                     asm:Bomb_TryOpenWall
 * On the frame a bomb's blast ends (state becomes $14), opens a bombable dungeon wall near it.
 *
 * step = the bomb's new step. Not in the OW (rock walls test the bomb themselves) nor in a cellar. Only
 * the first hotspot in reach (searched right, left, down, up) counts; no wall opens if that door is open
 * already or while another door command runs. Leaves WallDir once a hotspot is in reach.
 */
void Bomb_TryOpenWall(u8 step /*A*/, u8 bomb_index /*X*/)
{
    if (step == BombStep_Fade && CurLevel != Level_Overworld && GameMode != Mode_Cellar) {
        for (int wall = Walls - 1; wall >= 0; wall--) {
            u8 dx = Bomb_WallHotspotsX[wall] - ObjX[bomb_index];
            if (Math_Abs(dx, dx & SignBit) >= WallReach)
                continue;
            u8 dy = Bomb_WallHotspotsY[wall] - ObjY[bomb_index];
            if (Math_Abs(dy, dy & SignBit) >= WallReach)
                continue;

            WallDir = Dir_ReverseIndexToDir[wall];
            if (!(WallDir & CurOpenedDoors) && TriggeredDoorCmd == 0
                && Door_FindTypeByDirBit() == DoorType_Bombable) {
                TriggeredDoorCmd = DoorCmd_Open;
                TriggeredDoorDir = WallDir;
            }
            break;
        }
    }
    Bomb_Draw(bomb_index);      /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_Draw  bank 7 $F9AE                                                                   asm:Bomb_Draw
 * Draws the bomb (state $12) or its dust clouds (states $13, $14) at the bomb's position.
 */
void Bomb_Draw(u8 bomb_index /*X*/)
{
    Anim_FetchObjPosForSpriteDescriptor(bomb_index);
    bomb_index = Bomb_DrawBombOrCloudAt(bomb_index);
    if ((ObjState[bomb_index] & BombStepMask) == BombStep_Fuse)
        return;     /* that was the bomb itself */
    Bomb_DrawOuterClouds(bomb_index);   /* that was the middle cloud */
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_DrawBombOrCloudAt  bank 7 $F9BF                                         asm:Bomb_DrawBombOrCloudAt
 * Runs the blast's screen flash, then draws the bomb or one cloud at ([00], [01]).
 *
 * Bomb_UpdateFlashEffect acts only in the blast (it toggles the grayscale bit at fixed timer values).
 */
u8 Bomb_DrawBombOrCloudAt(u8 bomb_index /*X*/)  /* returns X */
{
    Bomb_UpdateFlashEffect(bomb_index);
    return Bomb_DrawBombOrCloudNoFlash(bomb_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_DrawBombOrCloudNoFlash  bank 7 $F9C2                               asm:Bomb_DrawBombOrCloudNoFlash
 * Draws the bomb or one cloud at ([00], [01]) with frame image = low nibble of the state - 2.
 *
 * Image 0 the bomb (step 2), 1 the blast's cloud, 2 the fading cloud.
 */
u8 Bomb_DrawBombOrCloudNoFlash(u8 bomb_index /*X*/)  /* returns X */
{
    return Anim_DrawCloud((ObjState[bomb_index] & BombStepMask) - BombStep_Fuse, bomb_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Anim_DrawCloud  bank 7 $F9C9                                                         asm:Anim_DrawCloud
 * Writes the sprites of one frame image of the bomb item slot (0 bomb, 1-3 dust cloud).
 *
 * Also draws the monster spawn cloud (Obj_AnimateMetastate passes metastate 1-3). Unflipped, sprite
 * palette 1.
 */
u8 Anim_DrawCloud(u8 frame_image /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    CloudFrame = frame_image;
    DrawFlipped = 0;
    LeftAttr = CloudPalette;
    RightAttr = CloudPalette;
    u8 unused_y;
    Anim_WriteItemSprites(obj_index, ItemSlot_Bomb, &obj_index, &unused_y);
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Bomb_DrawOuterClouds  bank 7 $F9E5                                             asm:Bomb_DrawOuterClouds
 * Draws the three outer dust clouds of a blast, using a different set of positions on odd frames.
 *
 * Even frames (-7,-13), (+14,0), (+7,+14) from the bomb; odd frames (+7,-13), (-13,0), (-7,+14).
 */
void Bomb_DrawOuterClouds(u8 bomb_index /*X*/)
{
    for (int cloud = OuterClouds - 1; cloud >= 0; cloud--) {
        u8 entry = cloud;
        if (FrameCounter & 1)
            entry += OddFrameOffsets;   /* the four 3-byte tables follow each other */
        DrawY = ObjY[bomb_index] + Bomb_CloudOffsetsY1[entry];
        DrawX = ObjX[bomb_index] + Bomb_CloudOffsetsX1[entry];
        bomb_index = Bomb_DrawBombOrCloudNoFlash(bomb_index);   /* no flash for the outer clouds */
    }
}
