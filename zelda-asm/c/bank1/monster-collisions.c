/* bank1/monster-collisions.c: src/bank1/monster-collisions.asm as pseudo-C (code bank 1, run from RAM).
 *
 * A monster's collision pass for one frame: Link's six weapon slots in a fixed order, then the monster's
 * touch on Link; the capture of Link by a Wallmaster or Like-Like; the object's middle point. The weapon
 * routines test neither the invincibility timer nor the metastate: two weapons that overlap the monster in
 * the same frame both deal damage, and a monster killed by the first can be killed again by the second.
 */
#include "../zelda.h"

/* Scratch bytes: the middle point every test below compares with, and the touch's answer. */
#define MiddleX         Tmp[0x02]
#define MiddleY         Tmp[0x03]
#define LinkHarmed      Tmp[0x0C]    /* nonzero when the touch harmed Link (Link_CheckMonsterTouch) */


/* Set by the throw; the boomerang's catch clears it (bank4/goriya.c). */
#define GoriyaState_WaitingForBoomerang 0x80

/* ------------------------------------------------------------------------------------------------
 * Person_DrawAndCheckCollisions_Common  bank 1 (RAM) $79BA        asm:Person_DrawAndCheckCollisions_Common
 * Runs the collision pass for object X, turns a "kill" of the slot-1 person into fireballs, and draws.
 *
 * Only the blade trap's update jumps here. Slot 1's metastate is read whatever obj_index is: nonzero, it
 * becomes IsPersonFireballsEnabled and is cleared, so the object in slot 1 does not die. In a trap room
 * this never happens (see the asm's NOTE): slot 1 holds a trap, which Link's weapons cannot touch.
 */
void Person_DrawAndCheckCollisions_Common(u8 obj_index /*X*/)  /* clobbers X */
{
    u8 y = Unused;                              /* Y: no caller reads it */
    Collision_CheckMonsterVsWeaponsAndLink(&obj_index, &y);

    if (ObjMetastate[Person_Id] != Metastate_Normal) {
        IsPersonFireballsEnabled = ObjMetastate[Person_Id];
        ObjMetastate[Person_Id] = Metastate_Normal;
    }
    Person_Draw(obj_index);                     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Person_Draw  bank 1 (RAM) $79CA                                                      asm:Person_Draw
 * Draws object X at its position with frame 0 as a mirrored pair. IN: X = object slot.
 */
u8 Person_Draw(u8 obj_index /*X*/)  /* returns X */
{
    u8 frame = Anim_FetchObjPosForSpriteDescriptor(obj_index);   /* hands back frame 0 */
    return Anim_DrawObjectMirrored(frame, obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckMonsterVsWeaponsAndLink  bank 1 (RAM) $79D0      asm:Collision_CheckMonsterVsWeaponsAndLink
 * Tests the monster in slot X against Link's six weapon slots, then against Link himself.
 *
 * Order: boomerang (food never hits), sword shot or magic shot, the two bomb or fire slots, sword, arrow or
 * rod, then the touch on Link. ObjAttr_Untouchable skips the weapons and the timer test; otherwise a
 * nonzero ObjInvincibilityTimer skips everything, the touch on Link included. A monster killed here still
 * gets its touch test. Leaves MiddleX, MiddleY and LinkHarmed. *monster_io: X, handed back as it came (the
 * sword shot's test keeps it on the stack). *y_io: Y as the asm leaves it, the caller's on the early exit.
 */
void Collision_CheckMonsterVsWeaponsAndLink(u8 *monster_io /*X in-out*/, u8 *y_io /*Y in-out*/)
{
    u8 monster_index = *monster_io;
    Obj_GetMiddle(monster_index);

    if (!(ObjAttr[monster_index] & ObjAttr_Untouchable)) {
        /* Still flashing from an earlier hit: no test at all this frame. */
        if (ObjInvincibilityTimer[monster_index] != 0) {
            return;
        }
        Boomerang_CheckMonsterCollision(monster_index, Boomerang_Id);
        monster_index = SwordShot_CheckMonsterCollision(monster_index, SwordShot_Id);
        Bomb_CheckBombOrFireVsMonster(monster_index, FirstBomb_Id);
        Bomb_CheckBombOrFireVsMonster(monster_index, FirstBomb_Id + 1);
        Sword_CheckMonsterCollision(monster_index, Sword_Id);
        Arrow_CheckArrowOrRodVsMonster(monster_index, Arrow_Id);
    }

    *monster_io = monster_index;
    u8 y = Link_CheckMonsterTouch(monster_index);

    u8 type = ObjType[monster_index];
    y = ObjMetastate[monster_index];
    if (ObjMetastate[monster_index] == Metastate_Normal) {
        /* Alive: a Wallmaster or Like-Like whose touch harmed Link starts the capture. */
        if ((type == Wallmaster || type == LikeLike) && LinkHarmed != 0)
            ObjCaptureTimer[monster_index]++;
        *y_io = y;
        return;
    }

    /* Dying (a weapon above killed it): a Goriya waiting for its boomerang empties the boomerang's slot. */
    if ((type == BlueGoriya || type == RedGoriya) && (ObjState[monster_index] & GoriyaState_WaitingForBoomerang)) {
        y = ObjRefId[monster_index];
        ObjType[y] = 0;
    }
    *y_io = y;
}

/* ------------------------------------------------------------------------------------------------
 * Obj_GetMiddle  bank 1 (RAM) $7A2D                                                  asm:Obj_GetMiddle
 * Computes the middle point of object X for the collision tests.
 *
 * MiddleX = ObjX + 8 (+ 4 with ObjAttr_HalfWidthHit), MiddleY = ObjY + 8. asm: there is no RTS; the code
 * runs into the first byte of Damage_ObjTypeDamageToLink, $60, the RTS opcode.
 */
void Obj_GetMiddle(u8 obj_index /*X*/)
{
    u8 half_width = ObjHalfSize;
    if (ObjAttr[obj_index] & ObjAttr_HalfWidthHit)
        half_width /= 2;
    MiddleX = ObjX[obj_index] + half_width;
    MiddleY = ObjY[obj_index] + ObjHalfSize;
}
