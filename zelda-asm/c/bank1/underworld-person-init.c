/* bank1/underworld-person-init.c: asm/bank1/underworld-person-init.asm as pseudo-C (code bank 1).
 *
 * The init of a dungeon person, the life-or-money man and the hungry Goriya, all in slot 1: placed at
 * (PersonX, PersonY) between two fires (slots 2 and 3), Link halted while the text is typed. The text
 * depends on the level and on the type. The bomb capacity seller, the life-or-money man and the hungry
 * Goriya do not come back once the room's item-taken flag is set.
 */
#include "../zelda.h"

#define PersonX                 0x78
#define PersonY                 0x80
#define LineStartIndex          2    /* Person_TextboxLineAddrsLo[2]: the front of textbox line 1 */
#define BombCapacitySeller      0x4F
#define TriforceMan             0x4B /* level 9: the man at the entrance */
#define AllTriforcePieces       0xFF /* InvTriforce */
#define Text_LifeOrMoney        0x36 /* PersonTextSelector */
#define Text_Grumble            0x24
#define Tune1_Character         0x08 /* Tune1Request */

/* ------------------------------------------------------------------------------------------------
 * Person_InitUnderworld_Full  bank 1 $89FC                                 asm:Person_InitUnderworld_Full
 * Inits a dungeon person (types $4B-$50, $52): dispatches by level to pick the text selector table.
 */
void Person_InitUnderworld_Full(u8 obj_index /*X*/)
{
    PersonTextVramLo = Person_TextboxLineAddrsLo[LineStartIndex];
    switch (TableJump(CurLevel, Person_InitUnderworld_JumpTable)) {
    case Level_Overworld: Person_InitUnderworld_Return(); break;
    case 1: case 2: case 5: case 7:
        Person_InitUnderworldLevels1257(obj_index);
        break;
    case 3: case 4: case 6: case 8:
        Person_InitUnderworldLevels3468(obj_index);
        break;
    case 9:
        Person_InitUnderworldLevel9(obj_index);
        break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitUnderworldLevels1257  bank 1 $8A23                       asm:Person_InitUnderworldLevels1257
 * Inits a dungeon person of levels 1, 2, 5, 7: places him and sets his text by type.
 */
void Person_InitUnderworldLevels1257(u8 obj_index /*X*/)
{
    Person_SetUpWithFires(PersonX, obj_index, PersonY);
    PersonTextSelector = Person_TextSelectorsLevels1257[(u8)(ObjType[obj_index] - FirstDungeonPerson)];
    if (ObjType[Person_Id] == BombCapacitySeller)
        Person_DestroyIfTaken(obj_index);
    else
        Person_GoPlayCharacterSfx();
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitLifeOrMoney_Full  bank 1 $8A40                               asm:Person_InitLifeOrMoney_Full
 * Inits the life-or-money man (type $51): places him, sets text $36, removes him if already paid.
 */
void Person_InitLifeOrMoney_Full(u8 obj_index /*X*/)
{
    Person_SetUpWithFires(PersonX, obj_index, PersonY);
    PersonTextSelector = Text_LifeOrMoney;
    PersonTextVramLo = Person_TextboxLineAddrsLo[LineStartIndex];
    Person_DestroyIfTaken(obj_index);           /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Person_DestroyIfTaken  bank 1 $8A52                                           asm:Person_DestroyIfTaken
 * Removes the person in slot X and unhalts Link if the room's item-taken flag is set.
 *
 * Otherwise only plays the sound of a person appearing. The two fires stay.
 */
void Person_DestroyIfTaken(u8 obj_index /*X*/)
{
    u8 room_id;
    if (RoomFlags_GetItemTaken(&room_id)) {
        Person_GoPlayCharacterSfx();
        return;
    }
    ObjState[Link_Id] = 0;
    Obj_DestroyMonster(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Person_GoPlayCharacterSfx  bank 1 $8A5E                                   asm:Person_GoPlayCharacterSfx
 * Branch island: jumps to Person_PlayCharacterSfx.
 */
void Person_GoPlayCharacterSfx(void)
{
    Person_PlayCharacterSfx();
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitUnderworldLevels3468  bank 1 $8A69                       asm:Person_InitUnderworldLevels3468
 * Inits a dungeon person of levels 3, 4, 6, 8: places him and sets his text. These only talk.
 */
void Person_InitUnderworldLevels3468(u8 obj_index /*X*/)
{
    Person_SetUpWithFires(PersonX, obj_index, PersonY);
    PersonTextSelector = Person_TextSelectorsLevels3468[(u8)(ObjType[obj_index] - FirstDungeonPerson)];
    Person_PlayCharacterSfx();
}

/* ------------------------------------------------------------------------------------------------
 * Person_InitUnderworldLevel9  bank 1 $8A84                               asm:Person_InitUnderworldLevel9
 * Inits a level 9 person; type $4B opens the shutters and vanishes if Link has all Triforce pieces.
 *
 * With a piece missing the man stays, and a person in slot 1 stops Link from walking up past him.
 */
void Person_InitUnderworldLevel9(u8 obj_index /*X*/)
{
    Person_SetUpWithFires(PersonX, obj_index, PersonY);
    Person_PlayCharacterSfx();
    u8 type = ObjType[obj_index];
    PersonTextSelector = Person_TextSelectorsLevel9[(u8)(type - FirstDungeonPerson)];
    if (type != TriforceMan || InvTriforce != AllTriforcePieces)
        return;
    ShutterTrigger = 1;
    ObjState[Link_Id] = 0;
    Obj_DestroyMonster(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Grumble_Init_Full  bank 1 $8AB4                                                 asm:Grumble_Init_Full
 * Inits the Grumble Goriya (type $36): places it, sets text $24, removes it if it was already fed.
 */
void Grumble_Init_Full(u8 obj_index /*X*/)
{
    Person_SetUpWithFires(PersonX, obj_index, PersonY);
    PersonTextSelector = Text_Grumble;
    PersonTextVramLo = Person_TextboxLineAddrsLo[LineStartIndex];
    u8 room_id;
    if (RoomFlags_GetItemTaken(&room_id)) {
        Person_PlayCharacterSfx();
        return;
    }
    ObjState[Link_Id] = 0;
    ObjType[Person_Id] = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Person_PlayCharacterSfx  bank 1 $8AD3                                       asm:Person_PlayCharacterSfx
 * Requests the sound played when a person appears (Tune1Request = $08).
 */
void Person_PlayCharacterSfx(void)
{
    Tune1Request = Tune1_Character;
}
