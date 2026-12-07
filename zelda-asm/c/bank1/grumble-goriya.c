/* bank1/grumble-goriya.c: src/bank1/grumble-goriya.asm as pseudo-C (code bank 1).
 *
 * The hungry Goriya of a dungeon (GrumbleGoriya, always in slot 1): it types its text, waits for the food
 * anywhere in the room, halts Link, flickers for $40 frames, then takes the food (InvFood = 0 for good) and
 * vanishes; the room's item-taken flag keeps it from coming back. It gives nothing and opens nothing.
 */
#include "../zelda.h"

#define GrumbleState_Text       0
#define GrumbleState_WaitFood   1
#define GrumbleState_BlankRows  2
#define GrumbleState_TakeFood   3    /* flickers: drawn on even frames only */
#define FoodState_Bit           0x80 /* slot Boomerang_Id holds food */
#define Tune1_Secret            0x04 /* Tune1Request */
#define TakenTime               0x40 /* ObjTimer of slot 1 */
#define TileBuf_BlankTextLines12 0x1E /* TileBufSelector */

/* ------------------------------------------------------------------------------------------------
 * Grumble_Update_Full  bank 1 $8C5A                                             asm:Grumble_Update_Full
 * Updates the Grumble Goriya (type $36): checks collisions, draws it, then runs its state.
 *
 * A weapon hit does not kill it; like any person it turns the fireballs on.
 */
void Grumble_Update_Full(u8 obj_index /*X*/)  /* clobbers X */
{
    if (ObjState[Person_Id] != GrumbleState_TakeFood || !(FrameCounter & 1)) {
        Person_CheckCollisions(obj_index);
        u8 frame = Anim_FetchObjPosForSpriteDescriptor(obj_index);
        u8 sprites;
        Anim_DrawObjectNotMirrored(frame, obj_index, &obj_index, &sprites);
    }
    switch (ObjState[Person_Id]) {
    case GrumbleState_Text:      Person_UpdateState_Textbox();       break;  /* then Link is unhalted */
    case GrumbleState_WaitFood:  Grumble_State1WaitForFood();        break;
    case GrumbleState_BlankRows: Person_UpdateState_BlankPriceRow(); break;  /* one frame */
    case GrumbleState_TakeFood:  Grumble_State3TakeFood();           break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Grumble_State1WaitForFood  bank 1 $8C7C                                 asm:Grumble_State1WaitForFood
 * Grumble state 1: waits until the food is out (slot $0F active with bit 7), then halts Link.
 *
 * Where the food and Link are does not matter.
 */
void Grumble_State1WaitForFood(void)
{
    if (!(ObjState[Boomerang_Id] & FoodState_Bit))
        return;                                 /* inlined here: asm:Person_InitUnderworld_Return */
    ObjState[Link_Id] = LinkState_Halted;
    Tune1Request = Tune1_Secret;
    Person_FlagTakenAndBlankText();             /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Person_FlagTakenAndBlankText  bank 1 $8C8D                            asm:Person_FlagTakenAndBlankText
 * Marks the room's offer taken: sets the item-taken room flag, starts a $40-frame timer, blanks text.
 *
 * The timer is for the state after the next one. Also the tail of the bomb capacity purchase and of the
 * life-or-money payment.
 */
void Person_FlagTakenAndBlankText(void)
{
    RoomFlags_SetItemTaken();
    ObjTimer[Person_Id] = TakenTime;
    Person_CueTransferBufAndAdvanceState(TileBuf_BlankTextLines12);
}

/* ------------------------------------------------------------------------------------------------
 * Grumble_State3TakeFood  bank 1 $8C99                                       asm:Grumble_State3TakeFood
 * Grumble state 3: when the timer ends, removes the food and the Goriya and releases Link.
 */
void Grumble_State3TakeFood(void)  /* clobbers X */
{
    Link_EndMoveAndAnimate_ReturnToBank1();
    if (ObjTimer[Person_Id] != 0)
        return;
    ObjState[Boomerang_Id] = 0;
    InvFood = 0;
    ObjState[Link_Id] = 0;
    ObjType[Person_Id] = 0;                     /* nothing blocks the way up any more */
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitUnderworld_Return  bank 1 $8CAD                            asm:Person_InitUnderworld_Return
 * Shared return; also the level 0 entry of the dungeon person init table (does nothing).
 */
void Person_InitUnderworld_Return(void)
{
}
