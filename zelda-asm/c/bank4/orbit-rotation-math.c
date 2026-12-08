/* bank4/orbit-rotation-math.c: asm/bank4/orbit-rotation-math.asm as pseudo-C.
 *
 * Orbit movement for Patra's children and the pond fairy's hearts: a step along a circle from the angle
 * (32 steps a circle, ObjAngleWhole $00-$1F, plus a fraction byte), the shift multiply it uses, and the
 * angle's decrease. The object is not placed on a circle around a centre: each frame it moves by +sin and
 * -cos of its angle scaled by its q-speed, so the radius follows from speed and angle rate. (The reset
 * handler copy and vectors at the end of the bank are data.)
 */
#include "../zelda.h"

#define SineIndexMask       0x0F    /* Math_OrbitSines holds half a wave, 16 steps */
#define QuarterCircle       0x08    /* angle steps in 90 degrees: the cosine is the sine 8 steps ahead */
#define HalfCircleBit       0x10    /* set: the second half of the circle, where the sine is negative */
#define AngleMask           0x1F    /* 32 steps a circle */
#define TopBit              0x80

/* Scratch bytes. */
#define Multiplier      Tmp[0x00]   /* Math_ShiftMultiply: shifted out, top bit first */
#define Multiplicand    Tmp[0x01]
#define Product         0x02        /* [02] low, [03] high: Math_ShiftMultiply's result (W16) */
#define SineBits        Tmp[0x05]   /* Obj_MoveAlongOrbit: bits of the sine for the X step */
#define CosineBits      Tmp[0x06]   /* Obj_MoveAlongOrbit: bits of the cosine for the Y step */
#define AngleStepLo     Tmp[0x0A]   /* Obj_DecreaseOrbitAngle: the amount's low byte */
#define AngleStepHi     Tmp[0x0B]   /* Obj_DecreaseOrbitAngle: the amount's high byte, from the caller */

/* ------------------------------------------------------------------------------------------------
 * Obj_MoveAlongOrbit  bank 4 $B3BD                                             asm:Obj_MoveAlongOrbit
 * Moves an orbiting object one frame along its circle, from its angle and q-speed.
 *
 * sine_bits, cosine_bits = how many high bits of the table value to use for the X and Y steps (5 or 6;
 * 6 gives twice the step). X step = +sin(angle), Y step = -cos(angle), each q-speed * (value >> (8 -
 * bits)) / 256 pixels, with the fractions in ObjOrbitFracX and ObjOrbitFracY. Angle $18 moves left, $00
 * up, $08 right, $10 down. Stores the new X; returns the new Y, which the caller stores.
 */
u8 Obj_MoveAlongOrbit(u8 cosine_bits /*A*/, u8 orbiter_index /*X*/, u8 sine_bits /*Y*/)
{
    CosineBits = cosine_bits;
    SineBits = sine_bits;
    u8 angle = ObjAngleWhole[orbiter_index];

    /* X step: |sin|, then the sign from the half of the circle: the second half moves left. */
    Multiplier = Math_OrbitSines[angle & SineIndexMask];
    Math_ShiftMultiply(ObjQSpeedFrac[orbiter_index], SineBits);    /* the q-speed is the slot's own */
    u16 x = ObjX[orbiter_index] << 8 | ObjOrbitFracX[orbiter_index];
    if (angle & HalfCircleBit)
        x -= W16(Product);
    else
        x += W16(Product);
    ObjOrbitFracX[orbiter_index] = (u8)x;
    ObjX[orbiter_index] = (u8)(x >> 8);

    /* Y step: |cos|, the sine a quarter circle ahead; the cosine is positive (moves up) for angles
     * $18-$1F and $00-$07. */
    Multiplier = Math_OrbitSines[(u8)(angle + QuarterCircle) & SineIndexMask];
    Math_ShiftMultiply(ObjQSpeedFrac[orbiter_index], CosineBits);
    u16 y = ObjY[orbiter_index] << 8 | ObjOrbitFracY[orbiter_index];
    if ((u8)(angle - QuarterCircle) & HalfCircleBit)
        y -= W16(Product);
    else
        y += W16(Product);
    ObjOrbitFracY[orbiter_index] = (u8)y;
    return (u8)(y >> 8);
}

/* ------------------------------------------------------------------------------------------------
 * Math_ShiftMultiply  bank 4 $B43A                                             asm:Math_ShiftMultiply
 * Multiplies A by the top Y bits of [00], giving a 16-bit product in [02] (low) and [03] (high).
 *
 * Product = multiplicand * (Multiplier >> (8 - bits)); Multiplier is shifted away. bits = 0 runs the loop
 * 256 times (no caller does).
 */
void Math_ShiftMultiply(u8 multiplicand /*A*/, u8 bits /*Y*/)
{
    Multiplicand = multiplicand;
    SetW16(Product, 0);
    u8 count = bits;
    do {
        SetW16(Product, W16(Product) << 1);
        bool top_bit = Multiplier & TopBit;
        Multiplier <<= 1;
        if (top_bit)
            SetW16(Product, W16(Product) + Multiplicand);
    } while (--count != 0);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DecreaseOrbitAngle  bank 4 $B459                                     asm:Obj_DecreaseOrbitAngle
 * Subtracts a 16-bit amount from an orbiting object's angle and wraps it to $00-$1F.
 *
 * step_lo = the amount's low byte (1/256 of an angle step); AngleStepHi = its high byte (callers: 0). With
 * $70 or $60 a circle takes 73.1 or 85.3 frames.
 */
void Obj_DecreaseOrbitAngle(u8 step_lo /*A*/, u8 orbiter_index /*X*/)
{
    AngleStepLo = step_lo;
    u16 angle = ObjAngleWhole[orbiter_index] << 8 | ObjAngleFrac[orbiter_index];
    angle -= AngleStepHi << 8 | AngleStepLo;
    ObjAngleFrac[orbiter_index] = (u8)angle;
    ObjAngleWhole[orbiter_index] = (u8)(angle >> 8) & AngleMask;
}
