/* bank4/walker-wanderer-common.c: src/bank4/walker-wanderer-common.asm as pseudo-C.
 *
 * Boss cries, the inits of monster shots and of walking monsters, the standing fire, and the wanderer: the
 * walking AI most monsters share. A wanderer walks one grid square at a time in ObjDir and decides only on
 * a grid point: it homes on the chase target when it is lined up with it (within 8 pixels on one axis, on
 * a lucky roll against its turn rate), else turns perpendicular toward the target when its turn timer has
 * run out. It ends in Walker_SetInputDirAndTryThrowBoomerang (goriya.c), where a Goriya may throw.
 */
#include "../zelda.h"

#define BossHitInvincibility  0x10   /* the invincibility timer a hit sets: the cry starts on that frame */

#define MonsterShotQSpeed     0xC0   /* 3 pixels a frame */
#define Type54ShotQSpeed      0xE0   /* 3.5 pixels a frame */
#define UnusedWalkerTimer     0x80

#define FlameAttributes       0x02   /* sprite palette 2, no flipping */
#define FlameFrame            0      /* the flame's only image */

#define LinedUpRange          9      /* the target is lined up on an axis when nearer than this */
#define UnusedBlueGoriyaTurnRate  0x70
#define UnusedOtherTurnRate       0xA0

/* Scratch bytes Walker_Init leaves behind. */
#define DiffToTargetX  Tmp[0x00]     /* chase target X - monster X, as an unsigned byte */
#define DirAwayX       Tmp[0x01]     /* the horizontal direction away from the target */
/* StandingFire_Update clears it for a type that is not the standing fire. */
#define FlipHorizontally Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Sample_PlayBossHitCryIfHit  bank 4 $8000                                  asm:Sample_PlayBossHitCryIfHit
 * Starts the boss cry sample on the frame a boss has just been hit.
 *
 * boss_index = object slot. A hit sets the invincibility timer to BossHitInvincibility and it then drops
 * by 1 every second frame: the test is for exactly that value.
 */
void Sample_PlayBossHitCryIfHit(u8 boss_index /*X*/)
{
    if (ObjInvincibilityTimer[boss_index] == BossHitInvincibility)
        SampleRequest = Sample_BossCry;
}

/* ------------------------------------------------------------------------------------------------
 * Sample_PlayBossDeathCryIfDying  bank 4 $800D                          asm:Sample_PlayBossDeathCryIfDying
 * Plays the boss death cry when the object is dying (ObjMetastate <> 0).
 */
void Sample_PlayBossDeathCryIfDying(u8 boss_index /*X*/)
{
    if (ObjMetastate[boss_index] == Metastate_Normal)
        return;              /* through the RTS of the routine above */
    Sample_PlayBossDeathCry();
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_Init  bank 4 $8015                                                  asm:MonsterShot_Init
 * Init for monster shot types $53 and $55-$5A: q-speed $C0, and the shot updates at once.
 *
 * Fireballs replace this q-speed with their own per-axis speeds when they move (Fireball_MoveOneAxis).
 */
void MonsterShot_Init(u8 shot_index /*X*/)
{
    ObjQSpeedFrac[shot_index] = MonsterShotQSpeed;
    Obj_ResetMetastate(shot_index);          /* no spawn cloud */
}

/* ------------------------------------------------------------------------------------------------
 * MonsterShot_InitType54  bank 4 $8019                                      asm:MonsterShot_InitType54
 * Init for shot type $54: as MonsterShot_Init, but q-speed $E0 (3.5 pixels a frame).
 *
 * Only Obj_Init_JumpTable refers to it, and nothing ever creates a type $54 object.
 */
void MonsterShot_InitType54(u8 shot_index /*X*/)
{
    ObjQSpeedFrac[shot_index] = Type54ShotQSpeed;
    Obj_ResetMetastate(shot_index);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_Walker_InitWithTimer80  bank 4 $8021                        asm:Unused_Walker_InitWithTimer80
 * Dead code (nothing refers to it): sets the object timer to $80 frames, then falls into Walker_Init.
 */
void Unused_Walker_InitWithTimer80(u8 walker_index /*X*/)
{
    ObjTimer[walker_index] = UnusedWalkerTimer;
    Walker_Init(walker_index);               /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Walker_Init  bank 4 $8025                                                            asm:Walker_Init
 * Init for walking monsters: chooses the first facing direction, unless one is already set.
 *
 * walker_index = object slot. Faces vertically toward the chase target when the vertical difference is
 * smaller than the horizontal one, else horizontally AWAY from it. The differences are target - monster
 * as unsigned bytes, not distances: a target up or left counts as a large difference.
 */
void Walker_Init(u8 walker_index /*X*/)
{
    if (ObjDir[walker_index] != Dir_None)
        return;

    bool target_right = ChaseTargetX >= ObjX[walker_index];
    bool target_below = ChaseTargetY >= ObjY[walker_index];
    u8 diff_x = ChaseTargetX - ObjX[walker_index];
    u8 diff_y = ChaseTargetY - ObjY[walker_index];
    u8 dir_away_x = target_right ? Dir_Left : Dir_Right;
    u8 dir_toward_y = target_below ? Dir_Down : Dir_Up;

    /* Left behind as the asm leaves them. */
    DiffToTargetX = diff_x;
    DirAwayX = dir_away_x;

    ObjDir[walker_index] = diff_y < diff_x ? dir_toward_y : dir_away_x;
}

/* ------------------------------------------------------------------------------------------------
 * StandingFire_Update  bank 4 $804F                                            asm:StandingFire_Update
 * Standing fire (type $40): hurts Link on contact, animates and draws the flame.
 *
 * Only contact with Link is tested: Link's weapons never touch it.
 */
void StandingFire_Update(u8 fire_index /*X*/)
{
    Link_CheckMonsterTouch(fire_index);
    Anim_SetSpriteDescriptorAttributes(FlameAttributes);
    ObjDir[fire_index] = Dir_Up;             /* facing up, the walking animation flips the image each 6 frames */
    Anim_AnimateObjWalking(fire_index);

    /* Only the standing fire has this update, so the flip is always kept. */
    if (ObjType[fire_index] != StandingFire)
        FlipHorizontally = 0;

    u8 x_out, y_out;
    Anim_DrawObjectNotMirrored(FlameFrame, fire_index, &x_out, &y_out);
}

/* ------------------------------------------------------------------------------------------------
 * Wanderer_Update  bank 4 $806E                                                    asm:Wanderer_Update
 * Wanderer update: knockback if shoved; nothing with the clock or while stunned; else move and turn.
 *
 * turn_rate: higher homes on the chase target more often. Callers pass $40 (Bubble), $80 (Stalfos, Gibdo,
 * Darknut, Like-Like, Vire), $FF (Ghini). With the clock or stunned, the turn timer does not run either.
 */
u8 Wanderer_Update(u8 turn_rate /*A*/, u8 wanderer_index /*X*/)  /* returns X */
{
    Wanderer_ObjTurnRate[wanderer_index] = turn_rate;
    if (ObjShoveDir[wanderer_index] != Dir_None) {
        Shove_Update(wanderer_index);
        return wanderer_index;
    }
    bool frozen = InvClock != 0 || ObjStunTimer[wanderer_index] != 0;
    if (frozen)
        return wanderer_index;               /* inlined here: asm:Wanderer_Return */
    return Wanderer_MoveAndTurn(wanderer_index);
}

/* ------------------------------------------------------------------------------------------------
 * Unused_Wanderer_SetTurnRateByType  bank 4 $8082                asm:Unused_Wanderer_SetTurnRateByType
 * Dead code (nothing refers to it): a wanderer entry with turn rate $70 for type $05, else $A0.
 *
 * Returns if ObjState bit 7 is set, else falls into Wanderer_MoveAndTurn.
 */
void Unused_Wanderer_SetTurnRateByType(u8 wanderer_index /*X*/)
{
    bool blue_goriya = ObjType[wanderer_index] == BlueGoriya;
    Wanderer_ObjTurnRate[wanderer_index] = blue_goriya ? UnusedBlueGoriyaTurnRate : UnusedOtherTurnRate;
    if ((s8)ObjState[wanderer_index] < 0)   /* ObjState bit 7 set: nothing */
        return;
    Wanderer_MoveAndTurn(wanderer_index);    /* falls in */
}

/* asm:Wanderer_Return@SetDirTowardTarget: face dir, reload the turn timer, want to shoot. */
static void SetDirTowardTarget(u8 wanderer_index, u8 dir)
{
    ObjDir[wanderer_index] = dir;
    Wanderer_ObjTurnTimer[wanderer_index] = Random[wanderer_index];    /* 0-$FF frames */
    Shooter_ObjWantsToShoot[wanderer_index] = true;
    Walker_SetInputDirAndTryThrowBoomerang(wanderer_index);
}

/* asm:Wanderer_Return@TurnVertically: up if the target is above, else down. */
static void TurnVertically(u8 wanderer_index)
{
    bool target_above = ChaseTargetY < ObjY[wanderer_index];
    SetDirTowardTarget(wanderer_index, target_above ? Dir_Up : Dir_Down);
}

/* asm:Wanderer_Return@TurnHorizontally: right if the target is at the same X or right, else left. */
static void TurnHorizontally(u8 wanderer_index)
{
    bool target_right = ChaseTargetX >= ObjX[wanderer_index];
    SetDirTowardTarget(wanderer_index, target_right ? Dir_Right : Dir_Left);
}

/* The distance between two coordinates from their difference taken as a signed byte: a difference of
 * $80 stays $80. */
static u8 SignedDistance(u8 difference)
{
    return (difference & 0x80) ? (u8)-difference : difference;
}

/* ------------------------------------------------------------------------------------------------
 * Wanderer_MoveAndTurn  bank 4 $8094                                          asm:Wanderer_MoveAndTurn
 * Moves a wanderer one frame and, on a grid point, chooses its next facing direction.
 *
 * Entry of the monsters that set their own turn rate (Octorok, Moblin, Leever, Zol, Dodongo). It does
 * not test the clock or the stun timer itself; Walker_Move does, for moving. On a grid point (offset a
 * multiple of $10, q-speed not 0):
 * 1. on a roll (turn rate >= Random[i + 1]): the target lined up in X, face it vertically; else lined
 *    up in Y, face it horizontally;
 * 2. otherwise, when the turn timer is 0, turn perpendicular to the facing, toward the target.
 * A turn reloads the timer and sets "wants to shoot"; a grid point without a turn clears it.
 */
u8 Wanderer_MoveAndTurn(u8 wanderer_index /*X*/)  /* returns X */
{
    if (Wanderer_ObjTurnTimer[wanderer_index] != 0)
        Wanderer_ObjTurnTimer[wanderer_index]--;

    wanderer_index = Walker_Move(wanderer_index);
    if (ObjShoveDir[wanderer_index] != Dir_None)
        return wanderer_index;               /* inlined here: asm:Wanderer_Return */

    bool moving = ObjQSpeedFrac[wanderer_index] != 0;
    bool on_grid_point = (ObjGridOffset[wanderer_index] & GridOffsetFineMask) == 0;
    if (!moving || !on_grid_point) {
        Walker_SetInputDirAndTryThrowBoomerang(wanderer_index);
        return wanderer_index;
    }
    ObjGridOffset[wanderer_index] = 0;

    /* The Link state test is never true: no code gives Link state $FF (see Goriya_Update). */
    bool homing = Wanderer_ObjTurnRate[wanderer_index] >= Random[wanderer_index + 1]
                  && ObjState[Link_Id] != LinkState_Impossible;
    if (homing) {
        if (SignedDistance(ChaseTargetX - ObjX[wanderer_index]) < LinedUpRange) {
            TurnVertically(wanderer_index);
            return wanderer_index;
        }
        if (SignedDistance(ChaseTargetY - ObjY[wanderer_index]) < LinedUpRange) {
            TurnHorizontally(wanderer_index);
            return wanderer_index;
        }
    }

    /* asm:Wanderer_Return@TurnIfTime */
    Shooter_ObjWantsToShoot[wanderer_index] = false;
    if (Wanderer_ObjTurnTimer[wanderer_index] != 0) {
        Walker_SetInputDirAndTryThrowBoomerang(wanderer_index);
        return wanderer_index;
    }
    if (ObjDir[wanderer_index] & (Dir_Down | Dir_Up))
        TurnHorizontally(wanderer_index);
    else
        TurnVertically(wanderer_index);
    return wanderer_index;
}

/* ------------------------------------------------------------------------------------------------
 * Wanderer_Return  bank 4 $80A3                                                    asm:Wanderer_Return
 * Shared exit of the wanderer routines above and below: an RTS inside Wanderer_MoveAndTurn.
 */
void Wanderer_Return(void)
{
}
