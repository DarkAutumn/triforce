/* bank1/underworld-person-update.c: src/bank1/underworld-person-update.asm as pseudo-C (code bank 1).
 *
 * The update of a dungeon person (always in slot 1). In levels 3, 4, 6, 8 and 9 persons only talk; in
 * levels 1, 2, 5 and 7 they run a 5-state machine, in which type $4F sells 4 more bomb capacity for 100
 * rupees. A weapon hit does not kill a person: it turns the room's fireballs on instead.
 */
#include "../zelda.h"

#define BombCapacitySeller      0x4F
#define TalkerState_ResetText   0
#define TalkerState_Text        1
#define TalkerState_Stay        2
#define ComplexState_Begin      0
#define ComplexState_Text       1
#define ComplexState_Sell       2
#define ComplexState_BlankRows  3
#define ComplexState_Quit       4    /* flickers: drawn on even frames only */

/* The bomb capacity offer: a rupee at (OfferX, OfferY), drawn in the room item's slot. */
#define RoomItem_Id             0x13
#define Item_Rupee              0x18
#define OfferX                  0x78
#define OfferY                  0x98
#define OfferReachY             6    /* Link's Y nearer than this to OfferY; his X exactly OfferX */
#define OfferPrice              100
#define OfferBombs              4
#define TileBuf_Minus100        0x6C /* TileBufSelector: the "-100" price */
#define TextDelay               0x0A
#define Tune0_KeyTaken          0x08 /* Tune0Request */
#define SignBit                 0x80 /* the sign of a byte taken as signed (the N flag) */

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateUnderworld_Full  bank 1 $8AD9                            asm:Person_UpdateUnderworld_Full
 * Updates a dungeon person (types $4B-$50, $52): talk-only in levels 3, 4, 6, 8, 9, else complex.
 */
void Person_UpdateUnderworld_Full(u8 obj_index /*X*/)  /* clobbers X */
{
    /* Levels 1, 2, 5 and 7. */
    if (CurLevel < 3 || CurLevel == 5 || CurLevel == 7) {
        Person_UpdateUnderworldComplex(obj_index);
        return;
    }
    Person_DrawAndCheckCollisions(obj_index);
    switch (TableJump(ObjState[Person_Id], Person_UpdateUnderworldTalker_JumpTable)) {
    case TalkerState_ResetText: Person_TalkerState0ResetText(); break;
    case TalkerState_Text:      Person_UpdateState_Textbox();   break;  /* then Link is unhalted */
    case TalkerState_Stay:      Person_TalkerState2DoNothing(); break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Person_TalkerState0ResetText  bank 1 $8AF8                            asm:Person_TalkerState0ResetText
 * Talk-only person state 0: restarts the text at its first character and goes to state 1.
 */
void Person_TalkerState0ResetText(void)
{
    PersonTextIndex = 0;
    ObjState[Person_Id]++;
}

/* ------------------------------------------------------------------------------------------------
 * Person_TalkerState2DoNothing  bank 1 $8AFF                            asm:Person_TalkerState2DoNothing
 * Talk-only person state 2: does nothing (the person stays); also the return of the routine above.
 */
void Person_TalkerState2DoNothing(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Person_CheckCollisions  bank 1 $8B00                                        asm:Person_CheckCollisions
 * Runs weapon and Link collisions for the person; a hit enables fireballs instead of killing him.
 *
 * Slot 1's dying metastate is cleared again and its value turns IsPersonFireballsEnabled on until the
 * room is left (room entry zeroes it with $0300-$051F).
 */
u8 Person_CheckCollisions(u8 obj_index /*X*/)  /* returns X */
{
    u8 y = Unused;                              /* Y: no caller reads it */
    Collision_CheckMonsterVsWeaponsAndLink(&obj_index, &y);
    if (ObjMetastate[Person_Id] != Metastate_Normal) {
        IsPersonFireballsEnabled = ObjMetastate[Person_Id];
        ObjMetastate[Person_Id] = Metastate_Normal;
    }
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Person_UpdateUnderworldComplex  bank 1 $8B11                        asm:Person_UpdateUnderworldComplex
 * Updates a dungeon person of levels 1, 2, 5, 7: draws him (and type $4F's rupee), runs his state.
 */
void Person_UpdateUnderworldComplex(u8 obj_index /*X*/)  /* clobbers X */
{
    if (ObjState[Person_Id] != ComplexState_Quit || !(FrameCounter & 1)) {
        Person_DrawAndCheckCollisions(obj_index);
        if (ObjType[Person_Id] == BombCapacitySeller) {
            ObjX[RoomItem_Id] = OfferX;
            ObjY[RoomItem_Id] = OfferY;
            Item_DrawObject(Item_Rupee, RoomItem_Id);
        }
    }
    switch (TableJump(ObjState[Person_Id], Person_UpdateUnderworldComplex_JumpTable)) {
    case ComplexState_Begin:     Person_ComplexState0Begin();            break;
    case ComplexState_Text:      Person_UpdateState_Textbox();           break;
    case ComplexState_Sell:      Person_ComplexState2SellBombCapacity(); break;
    case ComplexState_BlankRows: Person_UpdateState_BlankPriceRow();     break;
    case ComplexState_Quit:      Person_State4DelayAndQuit();            break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Person_ComplexState0Begin  bank 1 $8B45                                  asm:Person_ComplexState0Begin
 * Complex person state 0: type $4F shows its "-100" price; waits $0A frames before the text starts.
 */
void Person_ComplexState0Begin(void)
{
    if (ObjType[Person_Id] == BombCapacitySeller)
        TileBufSelector = TileBuf_Minus100;
    ObjTimer[Person_Id] = TextDelay;
    ObjState[Person_Id]++;
}

/* ------------------------------------------------------------------------------------------------
 * Person_ComplexState2SellBombCapacity  bank 1 $8B57            asm:Person_ComplexState2SellBombCapacity
 * Complex person state 2: type $4F sells 4 more bomb capacity for 100 rupees at its rupee.
 *
 * Any other type stays here for good. Only InvRupees is tested, which pending debits have not lowered
 * yet. InvMaxBombs is not capped (the room flag allows one purchase). The purchase refills the bombs.
 */
void Person_ComplexState2SellBombCapacity(void)
{
    if (ObjType[Person_Id] != BombCapacitySeller || ObjX[Link_Id] != OfferX)
        return;
    u8 dy = ObjY[Link_Id] - OfferY;
    if (Math_Abs(dy, dy & SignBit) >= OfferReachY)
        return;
    if (InvRupees < OfferPrice)
        return;
    InvRupeesToSubtract += OfferPrice;
    Tune0Request = Tune0_KeyTaken;
    InvMaxBombs += OfferBombs;
    InvBombs = InvMaxBombs;
    Person_FlagTakenAndBlankText();
}

/* ------------------------------------------------------------------------------------------------
 * Person_State4DelayAndQuit  bank 1 $8B95                                  asm:Person_State4DelayAndQuit
 * Person state 4 (complex persons, life-or-money): frees the person's slot once ObjTimer+1 reaches 0.
 *
 * The life-or-money room's fires in slots 2 and 3 stay.
 */
void Person_State4DelayAndQuit(void)
{
    if (ObjTimer[Person_Id] == 0)
        ObjType[Person_Id] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Person_DrawAndCheckCollisions  bank 1 $8B9D                          asm:Person_DrawAndCheckCollisions
 * Checks the person's collisions (see Person_CheckCollisions), then draws him mirrored.
 */
void Person_DrawAndCheckCollisions(u8 obj_index /*X*/)  /* clobbers X */
{
    obj_index = Person_CheckCollisions(obj_index);
    u8 frame = Anim_FetchObjPosForSpriteDescriptor(obj_index);
    Anim_DrawObjectMirrored(frame, obj_index);
}
