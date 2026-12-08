/* bank4/zelda-guard-fire.c: src/bank4/zelda-guard-fire.asm as pseudo-C.
 *
 * Zelda (type $37): waits for Link to stand in front of her, then starts the ending (Mode_WinGame). The
 * fire prison around her: four fires (type $3F), which can be killed. And the helper that turns a dying
 * object into a DeadDummy.
 */
#include "../zelda.h"

/* Where Link must stand: X $70-$80, Y exactly $95 (Zelda is at ($78, $88)). */
#define FrontMinX             0x70
#define FrontEndX             0x81
#define FrontY                0x95
#define LinkBesideZelda       0x88    /* Link is put at ($88, $88) */
#define ZeldaWaitTime         0x80
#define Song_Zelda            0x06    /* one song of its own, not the bits $02 and $04 */
#define FirePrisonAnimTime    6

/* Mode_WinGame's closing curtain: its two moving columns are kept in ObjX of slots $0C and $0D. */
#define CurtainLeftSlot       0x0C
#define CurtainRightSlot      0x0D
#define CurtainLeftStart      0x20    /* decreasing */
#define CurtainRightStart     0x01    /* increasing */

#define FillTile        Tmp[0x0A]   /* Tile_FillTileMap: the tile to fill with */

/* ------------------------------------------------------------------------------------------------
 * Zelda_Update  bank 4 $A987                                                         asm:Zelda_Update
 * Draws Zelda and, once Link stands in front of her, halts him and starts the fanfare.
 *
 * zelda_index = her slot (1). The prison fires are not tested: Link only has to reach her. She has no
 * collision check of her own.
 */
void Zelda_Update(u8 zelda_index /*X*/)  /* clobbers X */
{
    zelda_index = Person_Draw(zelda_index);
    if (ObjState[zelda_index] != 0) {
        Zelda_State1WaitForEnding(zelda_index);
        return;
    }

    u8 link_x = ObjX[Link_Id];
    if (link_x < FrontMinX || link_x >= FrontEndX || ObjY[Link_Id] != FrontY)
        return;                                 /* inlined here: asm:Zelda_Update_Return */

    ObjState[zelda_index]++;
    ObjState[Link_Id] = LinkState_Halted;
    ObjX[Link_Id] = LinkBesideZelda;
    ObjY[Link_Id] = LinkBesideZelda;
    ObjDir[Link_Id] = Dir_Left;
    SongRequest = Song_Zelda;
    ObjTimer[zelda_index] = ZeldaWaitTime;      /* never waited for: see Zelda_State1WaitForEnding */
}

/* ------------------------------------------------------------------------------------------------
 * Zelda_State1WaitForEnding  bank 4 $A9B8                               asm:Zelda_State1WaitForEnding
 * Zelda state 1: draws Link once, then switches the game to mode $13.
 *
 * Quirk kept: the timer is read with the slot the call that draws Link hands back (0, 1 or 5), not
 * Zelda's; it reads 0, so the ending starts one frame after the trigger, with her own timer at $7F.
 * The tile map is filled with the blank tile behind the ending's curtain.
 */
void Zelda_State1WaitForEnding(u8 zelda_index /*X*/)  /* clobbers X */
{
    u8 slot = Link_EndMoveAndDraw_ReturnToBank4(zelda_index);   /* Link is halted: drawn from here */
    if (ObjTimer[slot] != 0)
        return;                                       /* inlined here: asm:Zelda_Update_Return */

    IsUpdatingMode = false;                           /* Mode_WinGame's init, from submode 0 */
    GameSubmode = 0;
    ObjState[Link_Id] = 0;                            /* no longer halted */
    GameMode = Mode_WinGame;
    ObjX[CurtainLeftSlot] = CurtainLeftStart;
    ObjX[CurtainRightSlot] = CurtainRightStart;
    FillTile = Tile_Black;
    Tile_FillTileMap();
}

/* ------------------------------------------------------------------------------------------------
 * FirePrison_Update  bank 4 $A9D8                                                 asm:FirePrison_Update
 * Animates a prison fire and checks it against Link and his weapons; a killed fire becomes type $5D.
 *
 * It does not move. Its death counts as a DeadDummy's: no kill cycle step, no room kill.
 */
void FirePrison_Update(u8 fire_index /*X*/)  /* clobbers X */
{
    fire_index = Obj_AnimateAndDrawCommon(FirePrisonAnimTime, fire_index);
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&fire_index, &unused_y);
    if (ObjMetastate[fire_index] == Metastate_Normal)
        return;                                 /* inlined here: asm:FirePrison_Update_Return */
    DeadDummy_SetObjType(fire_index);           /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * DeadDummy_SetObjType  bank 4 $A9E5                                         asm:DeadDummy_SetObjType
 * Changes the object in slot X to type $5D (dead dummy); its dying metastate carries on.
 */
void DeadDummy_SetObjType(u8 obj_index /*X*/)
{
    ObjType[obj_index] = DeadDummy;
}
