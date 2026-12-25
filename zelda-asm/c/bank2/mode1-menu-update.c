/* bank2/mode1-menu-update.c: asm/bank2/mode1-menu-update.asm as pseudo-C.
 *
 * The file menu's update. CurSaveSlot is the choice: 0-2 the save slots, 3 Register, 4 Eliminate. Select
 * moves the cursor to the next choice that is enabled (an empty slot is passed over); Start loads the
 * slot's file into the game, or enters the register or eliminate mode. Also the three Links down the
 * menu, with a sword beside each slot that is in the second quest.
 */
#include "../zelda.h"

/* Scratch bytes: the address set of the slot's file A (Save_FetchFileAAddressSet), and the sprite
 * descriptor of Anim_WriteSpritePairNotFlashing. */
#define ItemsPtr            0x00         /* [00:01] */
#define FileWorldFlagsPtr   0x02         /* [02:03] */
#define WorldFlagsPtr       0x0E         /* [0E:0F]: WorldFlags, the game's working copy */
#define LinkX               Tmp[0x00]    /* Mode1Menu_WriteLinkSprites: X of the Links */
#define LinkY               Tmp[0x01]    /* ... Y of the next one */
#define LeftTile            Tmp[0x02]
#define RightTile           Tmp[0x03]
#define SlotAndPalette      Tmp[0x04]    /* the slot 0-2; as sprite attributes, palette 4-6 */
#define RightAttrs          Tmp[0x05]
#define LastSide            Tmp[0x07]    /* sides less one */
#define SideSpacing         Tmp[0x0A]

#define Choice_Count        5
#define Choice_Register     3
#define Tune1_Select        0x01         /* Tune1Request: the selection moved (the rupee's tune) */
#define MenuLinksX          0x30
#define MenuLinksY          0x58
#define ModeOfChoiceOffset  0x0B         /* Register (3) is Mode_Register ($E), Eliminate (4) Mode_Eliminate ($F) */

#define FileItemsSize       0x28
#define WorldFlagsEnd       0x07FF       /* the address after WorldFlags' last byte */

#define Tile_LinkLeft       0x08
#define Tile_LinkRight      0x0A
#define FirstLinkSprite     0x10         /* offset in Sprites; two sprites a Link */
#define LinkSpritesSize     8
#define LinkRowStep         0x18
#define SaveSlotCount       3
#define SwordSprites        (Sprites + 128)  /* a slot's sword is $80 past its Link's left sprite */
#define SwordRaise          3
#define SwordRight          0x0C
#define Tile_Sword          0x20
#define SpriteAttr_Palette7 0x03

/* asm:Mode1Menu_Update_Sub0Choose@ChangeSelection: the cursor moves on by one choice, around the end. */
static void ChangeSelection(void)
{
    Tune1Request = Tune1_Select;
    CurSaveSlot++;
    if (CurSaveSlot == Choice_Count)
        CurSaveSlot = 0;
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Update  bank 2 $A591                                                   asm:Mode1Menu_Update
 * Mode 1 (file select) update: runs the handler selected by GameSubmode.
 */
void Mode1Menu_Update(void)  /* clobbers X */
{
    switch (TableJump(GameSubmode, Mode1Menu_Update_JumpTable)) {
    case 0: Mode1Menu_Update_Sub0Choose();  break;
    case 1: Mode1Menu_Update_Sub1Load();    break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Update_Sub0Choose  bank 2 $A59A                             asm:Mode1Menu_Update_Sub0Choose
 * Mode 1 submode 0: Select moves the cursor to the next enabled choice; Start goes to submode 1.
 *
 * IsSaveSlotActive has five entries here: the three slots, then Register and Eliminate, always enabled.
 * A cursor found on a choice that is not enabled moves on without Select.
 */
void Mode1Menu_Update_Sub0Choose(void)  /* clobbers X */
{
    if (ButtonsPressed[Controller_1] & Button_Start) {
        GameSubmode++;
        return;
    }
    if (ButtonsPressed[Controller_1] & Button_Select)
        ChangeSelection();
    while (IsSaveSlotActive[CurSaveSlot] == 0)
        ChangeSelection();

    for (s8 i = 2; i >= 0; i--)
        Sprites[1 + i] = Mode1Menu_CursorSpriteTriplet[i];    /* tile, attributes, X */
    Sprites[Sprite_Y] = Mode1Menu_CursorSpriteYs[CurSaveSlot];
    LinkY = MenuLinksY;
    LinkX = MenuLinksX;
    Mode1Menu_WriteLinkSprites();
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_Update_Sub1Load  bank 2 $A5DF                                 asm:Mode1Menu_Update_Sub1Load
 * Mode 1 submode 1: loads the chosen save slot into the profile, or enters mode $E or $F.
 *
 * A slot: file A's items block becomes InvItems and its world flags WorldFlags; the clock, Link's state
 * and the sword's block are cleared. The game starts on the overworld with item slot 0 chosen.
 */
void Mode1Menu_Update_Sub1Load(void)  /* clobbers X */
{
    CurTune1 = 0;
    CurLevel = Level_Overworld;
    SelectedItemSlot = 0;
    Ppu_TurnOffAllVideo();
    if (CurSaveSlot >= Choice_Register) {
        GameMode = CurSaveSlot + ModeOfChoiceOffset;
        Mode_End();
        return;
    }

    Ppu_TurnOffAllVideo();
    Save_FetchFileAAddressSet();
    for (s8 i = FileItemsSize - 1; i >= 0; i--)
        InvItems[i] = MEM[(u16)(W16(ItemsPtr) + i)];
    IsSwordBlocked = 0;
    ObjState[Link_Id] = 0;
    InvClock = 0;
    do {
        MEM[W16(WorldFlagsPtr)] = MEM[W16(FileWorldFlagsPtr)];
        SetW16(FileWorldFlagsPtr, W16(FileWorldFlagsPtr) + 1);
        SetW16(WorldFlagsPtr, W16(WorldFlagsPtr) + 1);
    } while (W16(WorldFlagsPtr) != WorldFlagsEnd);
    Mode_GoToNext();
}

/* ------------------------------------------------------------------------------------------------
 * Mode1Menu_WriteLinkSprites  bank 2 $A638                               asm:Mode1Menu_WriteLinkSprites
 * Draws one Link per save slot down the menu, and a sword beside each slot that is in Q2.
 *
 * [00] = X and [01] = Y of the first Link. The slot's number is also its sprite palette (4-6, the rows
 * Mode1Menu_Init_Sub1Palettes coloured). The Links take sprite records $10, $18 and $20.
 */
void Mode1Menu_WriteLinkSprites(void)  /* clobbers X */
{
    LeftTile = Tile_LinkLeft;
    RightTile = Tile_LinkRight;
    Anim_SetSpriteDescriptorAttributes(0);      /* slot 0, palette 4 */
    LeftSpriteOffset = FirstLinkSprite - LinkSpritesSize;
    do {
        LeftSpriteOffset += LinkSpritesSize;
        RightSpriteOffset = LeftSpriteOffset + SpriteRecordSize;
        LastSide = 1;
        SideSpacing = 8;
        u8 x = LinkX;
        u8 drawn_slot;
        Anim_WriteSpritePairNotFlashing(&drawn_slot);   /* moves [00] on by the spacing */
        LinkX = x;

        if (QuestNumbers[SlotAndPalette] != 0) {
            u8 sword = LeftSpriteOffset;
            SwordSprites[sword + Sprite_Y] = LinkY - SwordRaise;
            SwordSprites[sword + Sprite_Tile] = Tile_Sword;
            SwordSprites[sword + Sprite_Attr] = SpriteAttr_Palette7;
            SwordSprites[sword + Sprite_X] = LinkX + SwordRight;
        }
        LinkY += LinkRowStep;
        SlotAndPalette++;
        RightAttrs++;
    } while (SlotAndPalette != SaveSlotCount);
}
