/* bank4/patra-ganon-inits.c: src/bank4/patra-ganon-inits.asm as pseudo-C.
 *
 * Two init routines: Patra, which turns slots 2-9 into its eight children; and Ganon, whose init halts
 * Link for the opening scene of the fight.
 */
#include "../zelda.h"

/* Patra. */
#define PatraStartX            0x80
#define PatraStartY            0x70
#define PatraStartSpeed        0x1F    /* Flyer_ObjSpeed */
#define PatraMaxSpeed          0x40    /* FlyerMaxSpeedFrac, the room's flyer top speed */
#define PatraManeuverTime      0xFF    /* zeroed again by the init of the child in slot 2 */
#define PatraFirstChild_Id     0x02
#define PatraChildrenEnd_Id    0x0A    /* children in slots 2-9 */

/* Ganon. */
#define SwordAndArrowMask      0xFA    /* ObjInvincibilityMask: damage types 1 (sword class) and 4 (arrow) */
#define GanonSceneDarkTime     0x40    /* Link's timer: the first, dark part of the opening scene */

/* DMC samples (SampleRequest bits). */
#define Sample_BossHitCry      0x02
#define Sample_BossRoar        0x10    /* the roar of Aquamentus, Gleeok and Ganon */
#define Sample_BossRoar2       0x40    /* the roar of Patra, Digdogger and Manhandla */

#define PatraChildType  Tmp[0x00]

/* ------------------------------------------------------------------------------------------------
 * Patra_Init  bank 4 $A92E                                                             asm:Patra_Init
 * Sets up Patra and turns object slots $02-$09 into its eight children.
 *
 * patra_index = Patra's slot; the child type is read from slot 1, where Patra always is. The maneuver
 * timer is ObjTimer of the next slot: slot 2, whose child's init zeroes it on the next frame. The
 * children are initialized on a later update (no spawn cloud).
 */
void Patra_Init(u8 patra_index /*X*/)
{
    ObjInvincibilityMask[patra_index] = SwordOnlyMask;
    ObjX[patra_index] = PatraStartX;
    ObjY[patra_index] = PatraStartY;
    ObjDir[patra_index] = Dir_Up;
    Flyer_ObjSpeed[patra_index] = PatraStartSpeed;
    FlyerMaxSpeedFrac = PatraMaxSpeed;
    SampleRequest = Sample_BossRoar2;
    ObjTimer[patra_index + 1] = PatraManeuverTime;

    PatraChildType = ObjType[FirstMonster_Id] == Patra1 ? PatraChild1 : PatraChild2;
    for (u8 child = PatraFirstChild_Id; child != PatraChildrenEnd_Id; child++) {
        ObjType[child] = PatraChildType;
        ObjInvincibilityMask[child] = SwordOnlyMask;   /* the children, too */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_Init  bank 4 $A96F                                                             asm:Ganon_Init
 * Sets up Ganon and starts the opening scene of his room by halting Link.
 *
 * Link stays halted until Ganon_ScenePhase1_LiftInLight ends. What a sword or arrow does to Ganon is
 * decided in Ganon_CheckCollisions. No spawn cloud.
 */
void Ganon_Init(u8 ganon_index /*X*/)
{
    ObjInvincibilityMask[ganon_index] = SwordAndArrowMask;
    ObjState[Link_Id] = LinkState_Halted;
    ObjTimer[Link_Id] = GanonSceneDarkTime;
    SampleRequest = Sample_BossHitCry;           /* used here as a shout */
    Sample_Play(Sample_BossRoar);
    Obj_ResetMetastateAndTimer(ganon_index);
}
