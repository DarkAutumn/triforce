/* bank4/stalfos.c: src/bank4/stalfos.asm as pseudo-C.
 *
 * The Stalfos (type $2A): a common wanderer that, in the second quest only, stops and fires a sword shot
 * in its facing direction, with the same shoot timer as the Moblin's (Shooter_RunShootTimer).
 */
#include "../zelda.h"

#define StalfosTurnRate       0x80
#define StalfosAnimTime       8
#define StalfosWalkQSpeed     0x20    /* the room-entry default; Q1 never writes it */
#define ShootSequenceTime     0x30    /* frames it stands still for a shot */
#define ShootTime             0x10    /* the shot leaves when the timer reaches this */
#define LuckyShootRoll        0xF8    /* a sequence starts only when Random >= this (8 in 256) */
#define ShooterTimerAfterShot 0x80    /* ObjTimer after a shot; nothing reads it */

#define ShotType      Tmp[0x00]
#define WalkQSpeed    Tmp[0x01]

/* ------------------------------------------------------------------------------------------------
 * Stalfos_Update  bank 4 $9377                                                     asm:Stalfos_Update
 * Updates a Stalfos: wanders, checks collisions, draws; in Q2 also runs its sword-shot timer.
 *
 * stalfos_index = object slot. Q2: a sequence starts (timer 0) on a lucky roll when it wants to shoot
 * (it turned toward the chase target); it stands still while the timer runs; the shot leaves at
 * ShootTime unless the clock is held or it is stunned; a hit cancels the sequence. A shot that cannot be
 * made (no free slot, 4 in flight) lets it walk that one frame; the timer runs out anyway.
 */
void Stalfos_Update(u8 stalfos_index /*X*/)  /* clobbers X */
{
    stalfos_index = Wanderer_Update(StalfosTurnRate, stalfos_index);
    u8 unused_y;
    Collision_CheckMonsterVsWeaponsAndLink(&stalfos_index, &unused_y);
    stalfos_index = Obj_AnimateAndDrawCommon(StalfosAnimTime, stalfos_index);
    WalkQSpeed = StalfosWalkQSpeed;

    if (QuestNumbers[CurSaveSlot] == 0)
        return;                                         /* Q1: it never shoots */
    if (ObjShootTimer[stalfos_index] == 0 && Random[stalfos_index] < LuckyShootRoll)
        return;

    u8 timer;
    if (ObjInvincibilityTimer[stalfos_index] != 0) {
        timer = 0;                                      /* just hit: the sequence is cancelled */
    } else if (ObjShootTimer[stalfos_index] != 0) {
        timer = ObjShootTimer[stalfos_index] - 1;
    } else if (Shooter_ObjWantsToShoot[stalfos_index]) {
        timer = ShootSequenceTime;
    } else {
        ObjQSpeedFrac[stalfos_index] = WalkQSpeed;
        return;
    }
    ObjShootTimer[stalfos_index] = timer;

    u8 qspeed = 0;                                      /* standing still while the timer runs */
    if (timer == 0) {
        qspeed = WalkQSpeed;
    } else if (timer == ShootTime) {
        bool frozen = InvClock != 0 || ObjStunTimer[stalfos_index] != 0;
        if (!frozen) {
            ShotType = MonsterSwordShot;
            u8 shot_index;
            if (Shooter_ShootIfWanted(MonsterSwordShot, stalfos_index, &shot_index)) {
                /* Neither has an effect for a Stalfos (as in Shooter_ShootAndSetTimer). */
                ObjTimer[stalfos_index] = ShooterTimerAfterShot;
                Shooter_ObjShotCounter[stalfos_index]--;
                Shooter_ObjWantsToShoot[stalfos_index] = false;
            } else {
                qspeed = WalkQSpeed;
            }
        }
    }
    ObjQSpeedFrac[stalfos_index] = qspeed;
}
