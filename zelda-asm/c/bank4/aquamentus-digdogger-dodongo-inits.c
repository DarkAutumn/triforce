/* bank4/aquamentus-digdogger-dodongo-inits.c: asm/bank4/aquamentus-digdogger-dodongo-inits.asm as pseudo-C.
 *
 * The init routines of Aquamentus, the big Digdogger (also run for each small one) and the Dodongo: each
 * requests its roar, then sets a start position or direction, immunities, or Digdogger's speed and child
 * count.
 */
#include "../zelda.h"

#define AquamentusInvincibility  0xE2  /* boomerang ($02) and fire ($20) cannot hurt it; bits $40, $80 have no
                                         * known damage type */
#define AquamentusStartX         0xB0  /* whatever spot the room gave it */
#define AquamentusStartY         0x80

#define EightWayIndexMask        0x07
#define DigdoggerStartSpeedFrac  0x3F  /* 1/256 pixel a frame; the high bytes are not written here */
#define DigdoggerTargetSpeedFrac 0x80
#define DigdoggerChildren3       3     /* type $38 splits into 3 small ones */
#define DigdoggerChildren1       1     /* type $39 into 1 */

/* ------------------------------------------------------------------------------------------------
 * Aquamentus_Init  bank 4 $9447                                                    asm:Aquamentus_Init
 * Initializes Aquamentus: immunity to boomerang and fire, roar, fixed start position ($B0, $80).
 *
 * The metastate is left alone, so the spawn cloud plays first.
 */
void Aquamentus_Init(u8 aquamentus_index /*X*/)
{
    ObjInvincibilityMask[aquamentus_index] = AquamentusInvincibility;
    SampleRequest = Sample_Roar;
    ObjX[aquamentus_index] = AquamentusStartX;
    ObjY[aquamentus_index] = AquamentusStartY;
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_InitWith3Children  bank 4 $945A                            asm:Digdogger_InitWith3Children
 * Initializes a Digdogger that splits into 3 (type $38); also the common init of every small one.
 *
 * The speed high bytes are not written: the room reset zeroes them, and the split, which calls this for
 * each child, then adds 1 to the child's target high byte. So each child roars too, and sets the child
 * count to 3 again.
 */
void Digdogger_InitWith3Children(u8 digdogger_index /*X*/)
{
    SampleRequest = Sample_BigRoar;
    ObjDir[digdogger_index] = Dir_EightWayDirs[Random[digdogger_index] & EightWayIndexMask];
    Digdogger_ObjSpeedFrac[digdogger_index] = DigdoggerStartSpeedFrac;
    Digdogger_ObjTargetSpeedFrac[digdogger_index] = DigdoggerTargetSpeedFrac;
    ChildDigdoggerCount = DigdoggerChildren3;
}

/* ------------------------------------------------------------------------------------------------
 * Digdogger_InitWith1Child  bank 4 $9479                                  asm:Digdogger_InitWith1Child
 * Initializes a Digdogger that splits into 1 (type $39), then turns it into type $38.
 *
 * The type change has no effect: no instruction tells $38 from $39. Only the child count differs.
 */
void Digdogger_InitWith1Child(u8 digdogger_index /*X*/)
{
    Digdogger_InitWith3Children(digdogger_index);
    ObjType[digdogger_index] = Digdogger;
    ChildDigdoggerCount = DigdoggerChildren1;
}

/* ------------------------------------------------------------------------------------------------
 * Dodongo_Init  bank 4 $9487                                                          asm:Dodongo_Init
 * Initializes a Dodongo (type $31 or $32): roar, and a random facing direction, right or left.
 *
 * Position and metastate are left alone: it appears from a spawn cloud where the room put it.
 */
void Dodongo_Init(u8 dodongo_index /*X*/)
{
    SampleRequest = Sample_DodongoRoar;
    /* Random below $80 (bit 7 clear): right; else left. */
    ObjDir[dodongo_index] = (s8)Random[dodongo_index] < 0 ? Dir_Left : Dir_Right;
}
