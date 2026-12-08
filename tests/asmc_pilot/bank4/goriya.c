/* bank4/goriya.c: src/bank4/goriya.asm as pseudo-C.
 *
 * The Goriya (BlueGoriya, RedGoriya), whose update is also the movement step of the Lynel and the Armos:
 * walk the grid, and on each grid point face the chase target along the longer axis when it is near. Then
 * the shared tail of all walking monsters: copy the facing to the input direction; a Goriya may throw its
 * boomerang there and waits until it comes back.
 */
#include "../zelda.h"

/* Goriya states and timing. */
#define GoriyaState_WaitingForBoomerang 0x80  /* set by the throw; the boomerang's catch clears it */
#define GoriyaSightRange          0x51        /* the target must be nearer than this on the longer axis */
#define GoriyaThrowDelayMask      0x3F        /* after a throw, ObjTimer = Random AND this: 0-$3F frames */
#define RedGoriyaThrowRoll1       0x23        /* a red Goriya throws only on frames its Random byte is one */
#define RedGoriyaThrowRoll2       0x77        /*   of these two (2 chances in 256) */
#define ImpossibleLinkState       0xFF        /* tested by the asm, but no code gives Link this state */

/* The monster boomerang at the throw. */
#define BoomerangQSpeed           0xA0        /* 2.5 pixels a frame */
#define BoomerangRange            0x51        /* flies out up to $51 pixels */
#define BoomerangFirstFrameTime   3           /* frames of its first animation frame */

/* On a grid point a walker's offset is 0, $10 or $F0: its low four bits are 0. */
#define GridOffsetFineMask        0x0F

/* Scratch bytes Goriya_Update leaves behind (the asm works in them; callees may read them). */
#define DistanceY      Tmp[0x00]
#define DistanceX      Tmp[0x01]
#define DirTowardY     Tmp[0x02]
#define DirTowardX     Tmp[0x03]
#define Subtrahend     Tmp[0x0E]      /* the smaller coordinate of the last subtraction */
#define ThrowType      Tmp[0x00]      /* the throw reuses [00]: the type of object to throw */

/* ------------------------------------------------------------------------------------------------
 * Goriya_Update  bank 4 $8119                                                     asm:Goriya_Update
 * Moves a Goriya (also Lynel, Armos) and on a grid point turns it toward a near chase target.
 *
 * goriya_index = object slot. On a grid point, while it moves: the longer of the vertical and horizontal
 * distances to the chase target (vertical on a tie); nearer than GoriyaSightRange, the monster faces the
 * target along that axis and "wants to shoot".
 */
void Goriya_Update(u8 goriya_index /*X*/)
{
    /* Waiting for its boomerang: nothing happens, no move, no turn. The exemption reads the type of the
     * NEXT slot (asm: ObjType+1, X): an Armos there skips the test. */
    bool next_is_armos = ObjType[goriya_index + 1] == Armos;
    bool waiting = ObjState[goriya_index] & GoriyaState_WaitingForBoomerang;
    if (!next_is_armos && waiting)
        return;

    Walker_Move(goriya_index);
    if (ObjShoveDir[goriya_index] != Dir_None)
        return;              /* being knocked back */

    bool moving = ObjQSpeedFrac[goriya_index] != 0;
    bool on_grid_point = (ObjGridOffset[goriya_index] & GridOffsetFineMask) == 0;
    if (moving && on_grid_point) {
        ObjGridOffset[goriya_index] = 0;

        if (ObjState[Link_Id] == ImpossibleLinkState) {
            Walker_SetInputDirAndTryThrowBoomerang(goriya_index);
            return;
        }

        /* Distance and direction to the chase target on each axis: down / right when it is at the same
         * coordinate or beyond, else up / left. */
        u8 goriya_y = ObjY[goriya_index], goriya_x = ObjX[goriya_index];
        bool target_below = ChaseTargetY >= goriya_y;
        bool target_right = ChaseTargetX >= goriya_x;
        u8 dy = target_below ? ChaseTargetY - goriya_y : goriya_y - ChaseTargetY;
        u8 dx = target_right ? ChaseTargetX - goriya_x : goriya_x - ChaseTargetX;
        u8 dir_y = target_below ? Dir_Down : Dir_Up;
        u8 dir_x = target_right ? Dir_Right : Dir_Left;

        /* Left behind as the asm leaves them. */
        DistanceY = dy;
        DistanceX = dx;
        DirTowardY = dir_y;
        DirTowardX = dir_x;
        Subtrahend = target_right ? goriya_x : ChaseTargetX;

        /* The longer axis decides; vertical on a tie. */
        bool use_vertical = dy >= dx;
        u8 distance = use_vertical ? dy : dx;
        u8 dir_toward_target = use_vertical ? dir_y : dir_x;

        Shooter_ObjWantsToShoot[goriya_index] = false;
        if (distance < GoriyaSightRange) {
            Shooter_ObjWantsToShoot[goriya_index] = true;
            ObjDir[goriya_index] = dir_toward_target;
        }
    }

    Walker_SetInputDirAndTryThrowBoomerang(goriya_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Walker_SetInputDirAndTryThrowBoomerang  bank 4 $8190     asm:Walker_SetInputDirAndTryThrowBoomerang
 * Sets a walking monster's input direction to its facing; a Goriya may then throw its boomerang.
 *
 * walker_index = object slot. Every wanderer ends here (Wanderer_MoveAndTurn jumps in); any type but the
 * two Goriyas returns after setting the input direction. A throw needs: a blue Goriya, or a red one on a
 * lucky roll; ObjTimer = 0; no clock, not stunned; "wants to shoot"; a free monster slot; fewer than 4
 * counted monster shots (Shooter_ShootIfWanted). The catch (boomerang code) later sets the thrower's state
 * back to 0 and its timer to $30, $50 or $70.
 */
void Walker_SetInputDirAndTryThrowBoomerang(u8 walker_index /*X*/)
{
    ObjInputDir[walker_index] = ObjDir[walker_index];

    u8 type = ObjType[walker_index];
    if (type == BlueGoriya) {
        /* no random roll */
    } else if (type == RedGoriya) {
        u8 roll = Random[walker_index];
        if (roll != RedGoriyaThrowRoll1 && roll != RedGoriyaThrowRoll2)
            return;
    } else {
        return;
    }
    u8 goriya_index = walker_index;

    if (ObjTimer[goriya_index] != 0)
        return;
    ThrowType = MonsterBoomerang;            /* stored before the next test, as the asm does */
    bool frozen = InvClock != 0 || ObjStunTimer[goriya_index] != 0;
    if (frozen)
        return;

    u8 boomerang_index;
    if (!Shooter_ShootIfWanted(MonsterBoomerang, goriya_index, &boomerang_index))
        return;

    ObjState[goriya_index] = GoriyaState_WaitingForBoomerang;
    Shooter_ObjWantsToShoot[goriya_index] = false;
    ObjRefId[boomerang_index] = goriya_index;          /* thrower and boomerang know each other's slot */
    ObjRefId[goriya_index] = boomerang_index;
    ObjState[boomerang_index] = ShotState_Flying;
    ObjQSpeedFrac[boomerang_index] = BoomerangQSpeed;
    ObjMovingLimit[boomerang_index] = BoomerangRange;
    ObjMetastate[boomerang_index] = Metastate_Normal;   /* no spawn cloud: it moves at once */
    ObjAnimCounter[boomerang_index] = BoomerangFirstFrameTime;
    ObjTimer[goriya_index] = Random[goriya_index] & GoriyaThrowDelayMask;
}
