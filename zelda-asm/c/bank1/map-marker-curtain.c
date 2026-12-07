/* bank1/map-marker-curtain.c: MINI-PILOT, the 16-bit adders of src/bank1/map-marker-curtain.asm.
 * They show an ADC/INC pair on a low and a high byte as one 16-bit addition (W16 / SetW16 in zelda.h).
 */
#include "../zelda.h"

#define Int16At0  0x00   /* [00:01]: a 16-bit value, low byte first */

/* ------------------------------------------------------------------------------------------------
 * Math_Add1ToInt16At0  bank 1 (RAM) $7274                                     asm:Math_Add1ToInt16At0
 * Adds 1 to the 16-bit value at [00:01].
 */
u8 Math_Add1ToInt16At0(void)
{
    return Math_AddToInt16At0(1);              /* falls in with A = 1 */
}

/* ------------------------------------------------------------------------------------------------
 * Math_AddToInt16At0  bank 1 (RAM) $7276                                       asm:Math_AddToInt16At0
 * Adds A (unsigned) to the 16-bit value at [00:01]; returns the low byte of the sum.
 */
u8 Math_AddToInt16At0(u8 amount /*A*/)
{
    u16 sum = W16(Int16At0) + amount;
    SetW16(Int16At0, sum);
    return (u8)sum;
}
