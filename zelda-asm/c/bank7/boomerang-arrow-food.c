/* bank7/boomerang-arrow-food.c: asm/bank7/boomerang-arrow-food.asm as pseudo-C.
 *
 * Slot $0F: Link's boomerang, or the food he put down (state bit 7). The flight of an arrow or boomerang,
 * Link's or a monster's: out ($1x, stopped only by the room bounds, not by tiles), the spark ($2x, 3
 * frames), and a boomerang's way back ($3x-$5x, boomerang-return-draw). The low 3 bits of a boomerang's
 * state are its spin step.
 *
 * The shared RTS SwordShot_Return is the first "return" of Boomerang_UpdateOrFood and
 * Boomerang_UpdateOrArrow: inlined here: asm:SwordShot_Return
 */
#include "../zelda.h"

/* Scratch bytes. */
#define AxesNear       Tmp[0x00]    /* axes on which a returning boomerang is within 8 pixels of its thrower */
#define LeftAttr       Tmp[0x04]    /* sprite attributes of the two halves */
#define RightAttr      Tmp[0x05]
#define WeaponFrame    Tmp[0x0C]    /* 0 vertical, 1 horizontal, 2 the arrow's spark */
#define MoveFlags      Tmp[0x0E]    /* Obj_MoveShot: in, 0 = count the grid offset; out, bit 7 = blocked */
#define DrawFlipped    Tmp[0x0F]

#define FoodStates         0x80     /* ObjState bit 7: food */
#define FoodPeriods        3        /* $80, $81, $82, then gone */
#define FoodPeriodFrames   0xFF
#define FirstFoodEater     0x03     /* RoomObjTemplateType $03-$0A: the Moblins, Goriyas and Octoroks */
#define LastFoodEater      0x0A
#define FoodPalette        2        /* sprite palette row 6 */
#define ItemSlot_Food      6
#define FlightStepMask     0x0F
#define MoveBlocked        0x80     /* MoveFlags */
#define SignBit            0x80     /* the grid offset is signed */
#define SlowingFrames      0x10     /* ObjMovingLimit becomes the timer of the slowing state */
#define SparkFrames        3        /* also the first spin step of a boomerang's next state */
#define NextFlightState    0x10
#define MonsterArrowPalette 2       /* palette row 6; Link's is 4 wooden, 5 silver (InvArrow - 1 added) */
#define ArrowSparkFrame    2

/* An arrow, a monster's (in a monster slot) or Link's ($12); anything else is a boomerang. */
static bool IsArrow(u8 obj_index)
{
    return (obj_index < Sword_Id && ObjType[obj_index] == MonsterArrow) || obj_index == Arrow_Id;
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_UpdateOrFood  bank 7 $F4A0                                         asm:Boomerang_UpdateOrFood
 * Updates object slot $0F each frame: the boomerang, or food lying on the ground.
 *
 * Food lies 3 x $FF = 765 frames. While the room's first monster type (not each monster's) is a Moblin,
 * Goriya, Octorok, Vire or Keese, the chase target is the food every frame; this runs after the play
 * update copied Link's position there, so the food wins whatever IsChasingOtherTarget says. Food does not
 * touch monsters.
 */
void Boomerang_UpdateOrFood(u8 obj_index /*X*/)
{
    u8 state = ObjState[obj_index];
    if (state == 0)
        return;
    if (!(state & FoodStates)) {
        Boomerang_UpdateOrArrow(obj_index);
        return;
    }

    if (ObjTimer[obj_index] == 0) {
        ObjState[obj_index]++;
        if ((ObjState[obj_index] & FlightStepMask) == FoodPeriods) {
            Obj_ResetState(obj_index);
            return;
        }
        ObjTimer[obj_index] = FoodPeriodFrames;
    }

    u8 type = RoomObjTemplateType;
    if ((type >= FirstFoodEater && type <= LastFoodEater) || type == Vire || type == BlueKeese || type == RedKeese) {
        ChaseTargetX = ObjX[obj_index];
        ChaseTargetY = ObjY[obj_index];
    }
    Anim_FetchObjPosForSpriteDescriptor(obj_index);
    Anim_WriteStaticItemSpritesWithAttributes(FoodPalette, obj_index, ItemSlot_Food);
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_UpdateOrArrow  bank 7 $F519                                       asm:Boomerang_UpdateOrArrow
 * Updates a flying arrow or boomerang, Link's or a monster's: flight out, spark, boomerang return.
 *
 * obj_index = $0F Link's boomerang, $12 Link's arrow, or a monster slot holding MonsterArrow or
 * MonsterBoomerang. Flying out moves ObjQSpeedFrac on each axis of ObjDir (a diagonal boomerang that far
 * on both). Blocked: the spark. An arrow has no range; a boomerang turns back when its pixels flown (the
 * absolute grid offset, only the horizontal part on a diagonal) reach ObjMovingLimit: $31 wooden, $51 a
 * Goriya's; the magic boomerang's $FF is never reached (the absolute value is at most $80).
 */
u8 Boomerang_UpdateOrArrow(u8 obj_index /*X*/)  /* returns X */
{
    if (ObjState[obj_index] == 0)
        return obj_index;
    AxesNear = 0;
    u8 major_state = ObjState[obj_index] & Flight_StateMask;
    if (major_state != Flight_Out)
        return Boomerang_UpdateOrArrow_State2Spark(major_state, obj_index);

    /* The horizontal move counts the grid offset; the vertical one (MoveFlags 1) does not. */
    MoveFlags = 0;
    if (ObjDir[obj_index] & Dir_Horizontal) {
        Obj_MoveShot(ObjDir[obj_index] & Dir_Horizontal, obj_index);
        MoveFlags++;
    }
    if (MoveFlags & MoveBlocked)
        return Boomerang_HandleBlockedOrArrow(obj_index);
    if (ObjDir[obj_index] & Dir_Vertical)
        Obj_MoveShot(ObjDir[obj_index] & Dir_Vertical, obj_index);
    if (MoveFlags & MoveBlocked)
        return Boomerang_HandleBlockedOrArrow(obj_index);

    if (IsArrow(obj_index))
        return Arrow_Draw(obj_index);

    u8 flown = ObjGridOffset[obj_index];
    if (flown & SignBit)
        flown = -flown;
    if (flown < ObjMovingLimit[obj_index])
        return Boomerang_AnimateAndCheckCollision(obj_index);

    /* At the limit: state $20 as if blocked, which the next step makes $30 (slowing), not a spark; the
     * limit is now the slowing state's timer. */
    ObjMovingLimit[obj_index] = SlowingFrames;
    ObjState[obj_index] = Flight_Spark;
    return Boomerang_HandleBlockedOrArrow(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Arrow_Draw  bank 7 $F57B                                                                 asm:Arrow_Draw
 * Draws a flying arrow (Link's or a monster's) pointing in its direction.
 *
 * Also called by MonsterArrow_Update while the monster's arrow is held back, and for MonsterArrow by the
 * monster shot draw code.
 */
u8 Arrow_Draw(u8 arrow_index /*X*/)  /* returns X */
{
    DrawFlipped = 0;
    if (ObjDir[arrow_index] == Dir_Left)
        DrawFlipped++;
    u8 dir_index;
    Dir_GetOpposite(ObjDir[arrow_index], &dir_index);
    WeaponFrame = Anim_WeaponFramesByRDir[dir_index];
    return Arrow_SetAttrAndDraw(Anim_WeaponBaseAttrsByRDir[dir_index], arrow_index, dir_index);  /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Arrow_SetAttrAndDraw  bank 7 $F592                                             asm:Arrow_SetAttrAndDraw
 * Second entry of Arrow_Draw: A = base sprite attribute, Y = reverse direction index, [0C], [0F] set.
 *
 * A monster's arrow takes palette row 6; Link's row 4 (wooden) or 5 (silver). Quirk kept: a monster slot
 * of another type would add InvArrow - 1 to its object type instead of to the attribute; no caller sends
 * one.
 */
u8 Arrow_SetAttrAndDraw(u8 base_attr /*A*/, u8 arrow_index /*X*/, u8 dir_index /*Y*/)  /* returns X */
{
    LeftAttr = base_attr;
    u8 attributes;
    if (arrow_index >= Sword_Id)
        attributes = base_attr + InvArrow - 1;
    else if (ObjType[arrow_index] == MonsterArrow)
        attributes = LeftAttr + MonsterArrowPalette;    /* asm: then a BNE taken for every table value */
    else
        attributes = ObjType[arrow_index] + InvArrow - 1;
    LeftAttr = attributes;
    RightAttr = attributes;
    return Arrow_OffsetAndDraw(arrow_index, dir_index);
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_UpdateOrArrow_State2Spark  bank 7 $F5B6               asm:Boomerang_UpdateOrArrow_State2Spark
 * Handles the spark state ($2x) of an arrow or boomerang; passes other states to Boomerang_UpdateSlowAndReturn.
 *
 * The spark lasts 3 frames: the frame of the block (ObjAnimCounter set to 3) and two here. Then an arrow
 * is removed (a monster's is destroyed and counted off), and a boomerang returns fast ($50). The state is
 * $28 so step 8 picks the boomerang's spark image; on the first frame a boomerang still shows its spin
 * image, in the spark's palette.
 */
u8 Boomerang_UpdateOrArrow_State2Spark(u8 major_state /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    if (major_state != Flight_Spark)
        return Boomerang_UpdateSlowAndReturn(major_state, obj_index);

    ObjState[obj_index] = Flight_SparkImage;
    if (--ObjAnimCounter[obj_index] != 0)
        return Boomerang_DrawOrArrowAndCollide(obj_index);

    ObjState[obj_index] = Flight_ReturnSlow;   /* a boomerang: $50 in the next step */
    if (!IsArrow(obj_index))
        return Boomerang_HandleBlockedOrArrow(obj_index);
    Obj_ResetState(obj_index);
    if (obj_index < Sword_Id)
        MonsterShot_DestroyCounted(obj_index);
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_HandleBlockedOrArrow  bank 7 $F5E1                         asm:Boomerang_HandleBlockedOrArrow
 * Moves a blocked arrow or boomerang to its next major state (adds $10) and draws it.
 *
 * $1x blocked becomes $2x (spark); $20 (a boomerang at its range) $30 (slowing); $40 (spark over) $50 (fast
 * return). ObjAnimCounter = 3: the spark's length, or the boomerang's next spin step.
 */
u8 Boomerang_HandleBlockedOrArrow(u8 obj_index /*X*/)  /* returns X */
{
    ObjAnimCounter[obj_index] = SparkFrames;
    ObjState[obj_index] += NextFlightState;
    return Boomerang_DrawOrArrowAndCollide(obj_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_DrawOrArrowAndCollide  bank 7 $F5ED                       asm:Boomerang_DrawOrArrowAndCollide
 * Draws an arrow's spark, or draws a boomerang and (for a monster's) tests it against Link.
 *
 * An arrow gets here only in the spark state.
 */
u8 Boomerang_DrawOrArrowAndCollide(u8 obj_index /*X*/)  /* returns X */
{
    if (!IsArrow(obj_index))
        return Boomerang_DrawAndCheckCollision(obj_index);

    WeaponFrame = ArrowSparkFrame;
    DrawFlipped = 0;
    u8 dir_index;
    Dir_GetOpposite(ObjDir[obj_index], &dir_index);
    return Arrow_SetAttrAndDraw(0, obj_index, dir_index);
}
