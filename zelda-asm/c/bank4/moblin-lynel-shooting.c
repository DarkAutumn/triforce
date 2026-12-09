/* bank4/moblin-lynel-shooting.c: asm/bank4/moblin-lynel-shooting.asm as pseudo-C.
 *
 * The Moblin and the Lynel; the shoot timer every walking shooter (Moblin, Lynel, Octorok) runs: it stops
 * for ShootSequenceTime frames and the shot leaves halfway through; and the monster arrow's update.
 * Neither the Moblin nor the Lynel draws or tests collisions itself: the object loop does both.
 */
#include "../zelda.h"

#define MoblinTurnRate        0xA0    /* given to Wanderer_MoveAndTurn */
#define ShooterWalkQSpeed     0x20    /* Moblin and Lynel: half a pixel a frame */
#define ShootSequenceTime     0x30    /* frames the shooter stands still for a shot */
#define ShootTime             0x10    /* the shot leaves when the timer reaches this (32 frames in) */
#define LuckyShootRoll        0xF8    /* the rarer shooters start only when Random >= this (8 in 256) */
#define ShooterTimerAfterShot 0x80    /* ObjTimer after a shot; nothing reads it */
#define ArrowQSpeed           0x80    /* 2 pixels a frame */

/* Scratch bytes. */
#define ShotType      Tmp[0x00]   /* Shooter_RunShootTimer: the type of the shot, for Shooter_ShootIfWanted */
#define WalkQSpeed    Tmp[0x01]   /* Shooter_RunShootTimer: the q-speed while walking */
#define LinkHarmed    Tmp[0x06]   /* MonsterShot_CheckLinkCollision: nonzero = the shot harmed Link */
#define ShotMoveDir   Tmp[0x0F]   /* the direction a moving shot is given */

/* ------------------------------------------------------------------------------------------------
 * Moblin_Update  bank 4 $87BF                                                       asm:Moblin_Update
 * Updates a Moblin (types $03, $04): wanders toward Link with turn rate $A0 and shoots arrows.
 */
void Moblin_Update(u8 moblin_index /*X*/)  /* clobbers X */
{
    Wanderer_ObjTurnRate[moblin_index] = MoblinTurnRate;
    moblin_index = Wanderer_MoveAndTurn(moblin_index);   /* sets or clears "wants to shoot" */
    Shooter_RunShootTimer(ShooterWalkQSpeed, moblin_index, MonsterArrow);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Lynel_Update  bank 4 $87CC                                                         asm:Lynel_Update
 * Updates a Lynel (types $01, $02): moves and aims with the Goriya routine and shoots sword shots.
 *
 * Goriya_Update throws no boomerang for a Lynel; it sets "wants to shoot" when the chase target is less
 * than $51 pixels away on the longer axis.
 */
void Lynel_Update(u8 lynel_index /*X*/)
{
    Goriya_Update(lynel_index);
    Shooter_RunShootTimer(ShooterWalkQSpeed, lynel_index, MonsterSwordShot);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Shooter_RunShootTimer  bank 4 $87D3                                       asm:Shooter_RunShootTimer
 * Runs a walking shooter's shoot timer: stop for $30 frames, fire at $10, and set its q-speed.
 *
 * walk_qspeed = the q-speed while walking; shot_type = the object to shoot. The sequence starts at timer 0
 * when the shooter wants to shoot, counts down one a frame, and the shooter stands still (q-speed 0) until
 * it ends; the shot leaves at ShootTime. Being hit (invincibility timer running) cancels it. With the
 * clock or while stunned, the shot at ShootTime is skipped; so is a shot that cannot be made.
 * The blue Lynel, the blue Moblin and the blue Octoroks run this every frame; the other types only while
 * their timer runs or on a lucky roll, and on the other frames their q-speed is not written.
 */
void Shooter_RunShootTimer(u8 walk_qspeed /*A*/, u8 shooter_index /*X*/, u8 shot_type /*Y*/)
{
    WalkQSpeed = walk_qspeed;

    u8 type = ObjType[shooter_index];
    bool every_frame = type == BlueMoblin || type == BlueLynel || type == BlueOctorok || type == BlueFastOctorok;
    if (!every_frame && ObjShootTimer[shooter_index] == 0 && Random[shooter_index] < LuckyShootRoll)
        return;

    ShotType = shot_type;
    u8 timer;
    if (ObjInvincibilityTimer[shooter_index] != 0) {
        timer = 0;                                      /* just hit: the shot is cancelled */
    } else if (ObjShootTimer[shooter_index] != 0) {
        timer = ObjShootTimer[shooter_index] - 1;
    } else if (Shooter_ObjWantsToShoot[shooter_index]) {
        timer = ShootSequenceTime;
    } else {
        ObjQSpeedFrac[shooter_index] = WalkQSpeed;      /* the timer stays 0 */
        return;
    }
    ObjShootTimer[shooter_index] = timer;

    u8 qspeed = 0;                                      /* standing still while the timer runs */
    if (timer == 0) {
        qspeed = WalkQSpeed;
    } else if (timer == ShootTime) {
        bool frozen = InvClock != 0 || ObjStunTimer[shooter_index] != 0;
        if (!frozen) {
            if (Shooter_ShootAndSetTimer(ShotType, shooter_index))
                Shooter_ObjWantsToShoot[shooter_index] = false;
            else
                qspeed = WalkQSpeed;                    /* for this frame; the timer keeps running */
        }
    }
    ObjQSpeedFrac[shooter_index] = qspeed;
}

/* ------------------------------------------------------------------------------------------------
 * Shooter_ShootAndSetTimer  bank 4 $8832                                 asm:Shooter_ShootAndSetTimer
 * Shoots through Shooter_ShootIfWanted and, on success, sets the shooter's object timer to $80.
 *
 * shooter_index must equal CurObjIndex. Returns true when the shot was made. Neither the timer nor the
 * shot counter has a reader for these monsters.
 */
bool Shooter_ShootAndSetTimer(u8 shot_type /*A*/, u8 shooter_index /*X*/)
{
    u8 shot_index;
    if (!Shooter_ShootIfWanted(shot_type, shooter_index, &shot_index))
        return false;                     /* inlined here: asm:Shooter_ShootAndSetTimer_Return */
    ObjTimer[shooter_index] = ShooterTimerAfterShot;
    Shooter_ObjShotCounter[shooter_index]--;
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * MonsterArrow_Update  bank 4 $883F                                           asm:MonsterArrow_Update
 * Updates a monster's arrow (type $5B): flies at 2 pixels a frame, sparks out, or bounces off the shield.
 *
 * States: ShotState_Flying; ShotState_Spark at the room bounds (3 frames, then destroyed); ShotState_Bounce
 * off Link's shield (16 frames, then destroyed). Tiles do not stop it. An arrow that harms Link is destroyed
 * at once.
 */
void MonsterArrow_Update(u8 arrow_index /*X*/)  /* clobbers X */
{
    ObjQSpeedFrac[arrow_index] = ArrowQSpeed;

    /* Not reached in play: the arrow is made with timer 0 and nothing sets it. While it runs the arrow
     * only draws, and flies on the next frame once its shooter's slot is empty. */
    if (ObjTimer[arrow_index] != 0) {
        if (ObjType[ObjRefId[arrow_index]] == 0)
            ObjTimer[arrow_index] = 0;
        Arrow_Draw(arrow_index);
        return;
    }

    u8 state = ObjState[arrow_index] & ShotState_Mask;
    if (state != ShotState_Spark) {
        if (state != ShotState_Flying) {
            if (state == ShotState_Bounce)
                MonsterShot_Bounce(arrow_index);
            return;                             /* inlined here: asm:Shooter_ShootAndSetTimer_Return */
        }
        ShotMoveDir = ObjDir[arrow_index];      /* no effect: Obj_MoveShot stores it again */
    }

    /* Move (flying) or count down the spark; draw. */
    arrow_index = Boomerang_UpdateOrArrow(arrow_index);

    state = ObjState[arrow_index] & ShotState_Mask;
    if (state != ShotState_Flying) {
        if (state == ShotState_Bounce)
            MonsterShot_Bounce(arrow_index);
        return;
    }
    MonsterShot_CheckLinkCollision(arrow_index);       /* an arrow the shield blocks gets ShotState_Bounce */
    if (LinkHarmed == 0)
        return;                                         /* missed, or blocked by the shield */
    MonsterShot_DestroyCounted(arrow_index);
}
