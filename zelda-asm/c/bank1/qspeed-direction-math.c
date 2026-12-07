/* bank1/qspeed-direction-math.c: src/bank1/qspeed-direction-math.asm as pseudo-C (code bank 1, run from RAM).
 *
 * The q-speed steps of a moving object (a fraction that carries into whole pixels, held at the limits of the
 * grid offset), the direction index and opposite, and the absolute value and negation of a byte.
 * Phase 0 mini-pilot: carries saved and restored on the stack (PHP / PLP), an ADC whose carry comes from
 * earlier, a routine that reads the caller's N flag.
 */
#include "../zelda.h"

/* ------------------------------------------------------------------------------------------------
 * Obj_AddQSpeedToPosFrac  bank 1 (RAM) $6FC1                               asm:Obj_AddQSpeedToPosFrac
 * Adds the q-speed to the position fraction for a step right or down; a carry is one pixel.
 *
 * Returns true (carry) when the object moves one pixel; the grid offset then counts it. At either limit of
 * the grid offset (PositiveGridCellSize, NegativeGridCellSize) the pixel is withheld, though the fraction
 * still advances. asm: the carry is kept on the stack (PHP / PLP) across the limit test and fed into the
 * ADC #$00 that counts the offset.
 */
bool Obj_AddQSpeedToPosFrac(u8 obj_index /*X*/)
{
    u16 sum = ObjPosFrac[obj_index] + ObjQSpeedFrac[obj_index];
    ObjPosFrac[obj_index] = (u8)sum;
    bool pixel = sum > 0xFF;                     /* the carry out of the fraction */

    u8 offset = ObjGridOffset[obj_index];
    if (offset == PositiveGridCellSize || offset == NegativeGridCellSize)
        pixel = false;
    ObjGridOffset[obj_index] = offset + pixel;
    return pixel;
}

/* ------------------------------------------------------------------------------------------------
 * Obj_SubQSpeedFromPosFrac  bank 1 (RAM) $6FE8                           asm:Obj_SubQSpeedFromPosFrac
 * Subtracts the q-speed from the position fraction for a step left or up; a borrow is one pixel.
 *
 * Returns the carry: false (a borrow) when the object moves one pixel back; the grid offset then counts it.
 * At either limit of the grid offset the pixel is withheld (true), though the fraction still changes.
 */
bool Obj_SubQSpeedFromPosFrac(u8 obj_index /*X*/)
{
    u8 frac = ObjPosFrac[obj_index], speed = ObjQSpeedFrac[obj_index];
    ObjPosFrac[obj_index] = frac - speed;
    bool no_borrow = frac >= speed;              /* the carry after SBC */

    u8 offset = ObjGridOffset[obj_index];
    if (offset == PositiveGridCellSize || offset == NegativeGridCellSize)
        no_borrow = true;
    ObjGridOffset[obj_index] = offset - !no_borrow;
    return no_borrow;
}

/* ------------------------------------------------------------------------------------------------
 * Dir_GetOpposite  bank 1 (RAM) $7013                                             asm:Dir_GetOpposite
 * Gives the opposite of a direction in A and the direction's index (0 up .. 3 right) in Y.
 *
 * With several bits set the lowest wins: right, then left, then down, then up. Quirk kept: with none of
 * the four set the index is DirIndex_None and the opposite is read from the byte $FF past Dir_Opposites.
 */
u8 Dir_GetOpposite(u8 dir /*A*/, u8 *dir_index /*Y*/)
{
    /* Shift the bits out lowest first, counting the index down from right. */
    u8 index = DirIndex_Right;
    for (;;) {
        bool bit = dir & Dir_Right;
        dir >>= 1;
        if (bit)
            break;
        index--;
        if (index == DirIndex_None)
            break;
    }
    *dir_index = index;
    return Dir_Opposites[index];
}

/* ------------------------------------------------------------------------------------------------
 * Math_Abs  bank 1 (RAM) $701F                                                          asm:Math_Abs
 * Takes the absolute value of a signed byte (falls into Math_Negate when A is negative).
 *
 * asm: BPL tests the N flag the caller's last instruction left, which is the sign of A only when that
 * instruction set A: so the sign is a parameter of its own. $80 stays $80.
 */
u8 Math_Abs(u8 value /*A*/, bool negative /*N*/)
{
    if (!negative)
        return value;                            /* a branch to Math_Negate's RTS */
    return Math_Negate(value);                   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Math_Negate  bank 1 (RAM) $7021                                                    asm:Math_Negate
 * Negates a byte (two's complement): 0 stays 0, $80 stays $80.
 */
u8 Math_Negate(u8 value /*A*/)
{
    return (u8)(~value + 1);
}
