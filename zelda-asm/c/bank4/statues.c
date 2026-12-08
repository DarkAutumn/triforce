/* bank4/statues.c: asm/bank4/statues.asm as pseudo-C.
 *
 * Dungeon statues that shoot fireballs at Link. They are not objects: Statue_Update runs once a frame in
 * any dungeon room, and only two room layouts have shooting statues; the same code makes the two fires
 * beside a person who was attacked. Each statue has its own timer.
 */
#include "../zelda.h"

#define Pattern_PersonFires     2       /* used in any dungeon room once the person was attacked */
#define LastLayoutPattern       1       /* patterns 0 and 1 come from Statue_RoomLayoutIds */
#define LowestShooterSlot       0x06    /* nothing happens unless a slot from here to $0B is free */
#define NoShotRoll              0xF0    /* Random >= this: no shot, and a $100-frame wait */
#define StartTimeMask           0x03
#define NearDistance            0x18    /* Link nearer than this on both axes: no shot */
#define BothAxesFar             0x03    /* NearMask, shifted right once per near axis */

/* Scratch bytes. */
#define LinkPosX        Tmp[0x00]   /* Anim_FetchObjPosForSpriteDescriptor on Link */
#define LinkPosY        Tmp[0x01]
#define StartX          Tmp[0x02]   /* the statue's start point */
#define StartY          Tmp[0x03]
#define NearMask        Tmp[0x04]
#define ShooterSlot     Tmp[0x0A]   /* the free slot that plays the shooter */
#define Pattern         Tmp[0x0B]

static bool IsNear(u8 difference)
{
    return (s8)difference >= -NearDistance && (s8)difference < NearDistance;
}

/* ------------------------------------------------------------------------------------------------
 * Statue_Update  bank 4 $8650                                                       asm:Statue_Update
 * Counts down each statue's timer and shoots a fireball (type $55) at Link from statues that are due.
 *
 * Called once a frame from the play update whenever CurLevel <> 0 (cellars too). Pattern 2 (the
 * person's two fires) wins over the layout test. Nothing happens (the timers do not even count) unless
 * the highest free slot is LowestShooterSlot or above. When a statue's timer runs out: on a roll of
 * NoShotRoll or more nothing happens for $100 frames; else the timer is reloaded (81, 129, 241 or 97
 * frames to the next chance) and the statue shoots unless Link is near its start point.
 * Quirk kept: the free slot plays the shooter (Fireball_Shoot makes the fireball at the shooter + 4), and
 * the frame's first fireball is made in that very slot; a second statue in the same frame moves it to
 * its own start point before shooting.
 */
void Statue_Update(void)  /* clobbers X */
{
    u8 pattern = Pattern_PersonFires;
    if (!IsPersonFireballsEnabled) {
        u8 layout = Room_GetUniqueRoomId();
        for (pattern = LastLayoutPattern; ; pattern--) {
            if (layout == Statue_RoomLayoutIds[pattern])
                break;
            if (pattern == 0)
                return;
        }
    }

    u8 type_seen, slot;
    Obj_FindEmptyMonsterSlot(&type_seen, &slot);
    if (type_seen != 0)
        return;                     /* no free slot: the search answers the type in slot 1 */
    if (slot < LowestShooterSlot)
        return;
    ShooterSlot = slot;
    Pattern = pattern;

    for (s8 statue = Statue_FireballCountsMinus1[pattern]; statue >= 0; statue--) {
        u8 timer = Statue_FireballTimers[statue];
        Statue_FireballTimers[statue] = timer - 1;
        if (timer != 0)
            continue;
        u8 roll = Random[statue];
        if (roll >= NoShotRoll)
            continue;                                   /* the timer wrapped: $100 frames */
        Statue_FireballTimers[statue] = Statue_FireballStartTimes[roll & StartTimeMask];

        u8 position = statue + Statue_PatternBasePositionIndexes[Pattern];
        Anim_FetchObjPosForSpriteDescriptor(Link_Id);
        u8 shooter = ShooterSlot;
        StartX = ObjX[shooter] = Statue_FireballXs[position];
        StartY = ObjY[shooter] = Statue_FireballYs[position];

        NearMask = BothAxesFar;
        if (IsNear(LinkPosY - StartY))
            NearMask >>= 1;
        if (IsNear(LinkPosX - StartX))
            NearMask >>= 1;
        if (NearMask != 0) {
            u8 fireball_index;
            Fireball_Shoot(Fireball, &shooter, &fireball_index);   /* fails when no slot is free */
        }
    }
}
