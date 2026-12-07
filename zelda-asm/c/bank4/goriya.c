/* bank4/goriya.c: src/bank4/goriya.asm as pseudo-C.
 *
 * The Goriya (types $05 blue, $06 red), whose update is also the movement step of the Lynel and the Armos:
 * walk the grid, and on each grid point face the chase target along the longer axis when it is near. Then
 * the shared tail of all walking monsters: copy the facing to the input direction; a Goriya may throw its
 * boomerang there and waits (state $80) until it comes back.
 */
#include "../zelda.h"

/* ------------------------------------------------------------------------------------------------
 * Goriya_Update  bank 4 $8119                                                     asm:Goriya_Update
 * Moves a Goriya (also Lynel, Armos) and on a grid point turns it toward a near chase target.
 *
 * x = object slot. Uses [00]-[03] and [0E] (left as the asm leaves them: callees read [00]).
 * On a grid point with q-speed <> 0: the longer of |dy| and |dx| to the chase target (dy on a tie);
 * under $51 pixels the monster faces the target along that axis and "wants to shoot".
 */
void Goriya_Update(u8 x)
{
    /* Waiting for its boomerang (state bit 7): nothing happens, no move, no turn. The exemption reads the
     * type of the NEXT slot (asm: ObjType+1, X): an Armos ($1E) there skips the test. */
    if (ObjType[x + 1] != 0x1E && (ObjState[x] & 0x80))
        return;

    Walker_Move(x);
    if (ObjShoveDir[x] != 0)
        return;              /* being knocked back */

    /* Moving and on a grid point (offset 0, $10 or $F0): set the offset back to 0, then look for the target. */
    if (ObjQSpeedFrac[x] != 0 && (ObjGridOffset[x] & 0x0F) == 0) {
        ObjGridOffset[x] = 0;

        /* Never true in play: no code gives Link the state $FF. */
        if (ObjState[0] == 0xFF) {
            Walker_SetInputDirAndTryThrowBoomerang(x);
            return;
        }

        /* [00] = |dy| to the chase target, [02] = its direction: down (4) at the same Y or below, else up. */
        if (ChaseTargetY >= ObjY[x]) {
            Tmp[0x02] = 0x04;
            Tmp[0x0E] = ObjY[x];             /* the smaller coordinate, kept in [0E] by the subtraction */
            Tmp[0x00] = ChaseTargetY - ObjY[x];
        } else {
            Tmp[0x02] = 0x08;
            Tmp[0x0E] = ChaseTargetY;
            Tmp[0x00] = ObjY[x] - ChaseTargetY;
        }
        /* [01] = |dx|, [03] = right (1) at the same X or to the right, else left (2). */
        if (ChaseTargetX >= ObjX[x]) {
            Tmp[0x03] = 0x01;
            Tmp[0x0E] = ObjX[x];
            Tmp[0x01] = ChaseTargetX - ObjX[x];
        } else {
            Tmp[0x03] = 0x02;
            Tmp[0x0E] = ChaseTargetX;
            Tmp[0x01] = ObjX[x] - ChaseTargetX;
        }

        /* Pick the longer axis: 0 vertical ([00], [02]) on a tie, 1 horizontal ([01], [03]). */
        u8 axis = (Tmp[0x00] >= Tmp[0x01]) ? 0 : 1;
        Shooter_ObjWantsToShoot[x] = 0;
        if (Tmp[0x00 + axis] < 0x51) {
            Shooter_ObjWantsToShoot[x] = 1;
            ObjDir[x] = Tmp[0x02 + axis];
        }
    }

    Walker_SetInputDirAndTryThrowBoomerang(x);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Walker_SetInputDirAndTryThrowBoomerang  bank 4 $8190     asm:Walker_SetInputDirAndTryThrowBoomerang
 * Sets a walking monster's input direction to its facing; a Goriya may then throw its boomerang.
 *
 * x = object slot. Every wanderer ends here (Wanderer_MoveAndTurn jumps in); any type other than $05
 * and $06 returns after setting the input direction. A throw needs: blue ($05), or red ($06) with
 * Random[x] = $23 or $77; ObjTimer[x] = 0; no clock, not stunned; "wants to shoot"; a free monster
 * slot; fewer than 4 counted monster shots (Shooter_ShootIfWanted). The catch (boomerang code) later
 * sets the thrower's state back to 0 and its timer to $30, $50 or $70.
 */
void Walker_SetInputDirAndTryThrowBoomerang(u8 x)
{
    ObjInputDir[x] = ObjDir[x];

    if (ObjType[x] == 0x05) {
        /* Blue Goriya: no random roll. */
    } else if (ObjType[x] == 0x06) {
        /* Red Goriya: only on the frames Random[x] is $23 or $77 (2 in 256). */
        if (Random[x] != 0x23 && Random[x] != 0x77)
            return;
    } else {
        return;
    }

    if (ObjTimer[x] != 0)
        return;
    Tmp[0x00] = 0x5C;                        /* the type to throw: the monster boomerang */
    if ((InvClock | ObjStunTimer[x]) != 0)
        return;

    u8 y;                                    /* the boomerang's slot */
    if (!Shooter_ShootIfWanted(0x5C, x, &y))
        return;

    ObjState[x] = 0x80;                      /* waiting for the boomerang */
    Shooter_ObjWantsToShoot[x] = 0;
    ObjRefId[y] = x;                         /* thrower and boomerang know each other's slot */
    ObjRefId[x] = y;
    ObjState[y] = 0x10;                      /* flying out */
    ObjQSpeedFrac[y] = 0xA0;                 /* 2.5 pixels a frame */
    ObjMovingLimit[y] = 0x51;                /* up to $51 pixels */
    ObjMetastate[y] = 0;                     /* no spawn cloud: it moves at once */
    ObjAnimCounter[y] = 3;                   /* first animation frame: 3 frames */
    ObjTimer[x] = Random[x] & 0x3F;          /* 0-$3F frames */
}
