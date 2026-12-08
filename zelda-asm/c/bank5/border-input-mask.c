/* bank5/border-input-mask.c: asm/bank5/border-input-mask.asm as pseudo-C.
 *
 * Bands near the screen edges where Link's newly pressed buttons are discarded and, in a dungeon, his
 * sideways input is removed. Only the coordinate on his facing axis is looked at. Link_BorderBounds holds
 * three sets of four bounds (down, up, right, left): outer OW, outer dungeon, inner (both worlds). The inner
 * band on the side Link faces keeps only A (the sword works, the B item does not); the outer band, on the
 * side he faces or behind him, clears every press and in a dungeon keeps only his facing axis of the input.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define TestDir         Tmp[0x00]   /* left or up: the bound is reached at coordinate >= bound; else below it */
#define ButtonsMask     Tmp[0x01]   /* the AND mask; left $FF when the bound was not reached */
#define Coord           Tmp[0x02]   /* Link's coordinate on his facing axis */

/* Link_BorderBounds: offsets of its sets, and the side index of a direction in a set. */
#define OuterOWBounds   0
#define OuterUWBounds   4
#define InnerBounds     8
#define FirstHorizontalSide 2       /* sides 0 down, 1 up, 2 right, 3 left */

#define KeepOnlyA       Button_A    /* the inner band's mask */
#define KeepNone        Buttons_None /* the outer band's mask */
#define NotReached      0xFF        /* ButtonsMask when the bound was not reached */

#define Dir_Horizontal  (Dir_Right | Dir_Left)
#define Dir_Vertical    (Dir_Down | Dir_Up)
#define Dir_Backward    (Dir_Left | Dir_Up)

/* ------------------------------------------------------------------------------------------------
 * Link_FilterInput  bank 5 $8D8C                                                 asm:Link_FilterInput
 * Discards Link's newly pressed buttons (and, in dungeons, sideways input) near the screen edges.
 *
 * Test 1: the inner band on the side Link faces. Test 2: the outer band, on the side he faces when test 1
 * hit, else on the side behind him. Called by Link_HandleInput while Link's state is 0.
 * Every outer bound is inside its inner band but the dungeon's up bound ($55 against $54): facing up in a
 * dungeon at Y = $54 nothing on the facing side is masked.
 */
void Link_FilterInput(void)
{
    /* Dir_GetOpposite's index of the opposite direction is the side Link faces, in the order of the
     * bounds (right 2, left 3, down 0, up 1). TestDir = the opposite selects the test of that side. */
    u8 index;
    u8 opposite = Dir_GetOpposite(ObjDir[Link_Id], &index);
    TestDir = opposite;
    u8 side;
    Dir_GetOpposite(opposite, &side);
    Coord = side >= FirstHorizontalSide ? ObjX[Link_Id] : ObjY[Link_Id];

    Link_MaskInputInBorder(KeepOnlyA, side + InnerBounds);

    /* Not in the inner band: the outer band behind Link. His facing's index is the opposite side. */
    if (ButtonsMask == NotReached) {
        TestDir = ObjDir[Link_Id];
        Dir_GetOpposite(ObjDir[Link_Id], &side);
    }
    if (CurLevel != Level_Overworld)
        side += OuterUWBounds;
    Link_MaskInputInBorder(KeepNone, side + OuterOWBounds);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Link_MaskInputInBorder  bank 5 $8DC5                                     asm:Link_MaskInputInBorder
 * Tests one coordinate of Link against one border bound and masks ButtonsPressed when it is reached.
 *
 * mask = the AND mask for ButtonsPressed; bound_index = offset into Link_BorderBounds; TestDir and Coord
 * as above. Reached: ButtonsPressed &= mask, and in a dungeon with mask 0 ObjInputDir keeps only Link's
 * facing axis; ButtonsMask = mask. Not reached: ButtonsMask = $FF.
 */
void Link_MaskInputInBorder(u8 mask /*A*/, u8 bound_index /*Y*/)
{
    ButtonsMask = mask;
    u8 bound = Link_BorderBounds[bound_index];
    bool reached = (TestDir & Dir_Backward) ? Coord >= bound : Coord < bound;
    if (!reached) {
        ButtonsMask = NotReached;
        return;
    }

    ButtonsPressed[Controller_1] &= ButtonsMask;
    if (CurLevel == Level_Overworld || ButtonsMask != KeepNone)
        return;
    u8 axis = (ObjDir[Link_Id] & Dir_Vertical) ? Dir_Vertical : Dir_Horizontal;
    ObjInputDir[Link_Id] &= axis;
}

/* ------------------------------------------------------------------------------------------------
 * Link_MaskInputInBorder_Return  bank 5 $8DFF                       asm:Link_MaskInputInBorder_Return
 * Shared exit: the RTS of Link_MaskInputInBorder, also branched to by Sword_Wield.
 */
void Link_MaskInputInBorder_Return(void)
{
}
