/* bank5/touch-door.c: asm/bank5/touch-door.asm as pseudo-C.
 *
 * What happens when Link pushes into a dungeon doorway: one handler per door type that lets him pass
 * (returns) or blocks him (DoorwayResult = $FF). A block has an effect only while DoorwayDir = 0
 * (Doorway_CheckLink, bank5/doorway.c).
 */
#include "../zelda.h"

/* Scratch bytes Door_Touch reads and writes (set by Doorway_CheckLink). */
#define TouchDoorDir    Tmp[0x0C]   /* the door's direction bit */
#define DoorwayResult   Tmp[0x0E]   /* the doorway's reverse direction index; $FF = blocked */

/* Link's ObjTimer as the doors use it. */
#define FalseWallPushTime   0x18    /* frames Link pushes into a false wall */
#define FalseWallPassTime   1       /* he passes on the frame the timer reads this */
#define KeyUnlockTime       0x20    /* frames a key unlock holds him while the door opens */

/* ------------------------------------------------------------------------------------------------
 * Door_Touch  bank 5 $9220                                                             asm:Door_Touch
 * Runs the handler of the door type Link is pushing against in a dungeon doorway.
 *
 * door_type = the door's type (low 3 bits used); TouchDoorDir = the door's direction bit. Called by
 * Doorway_CheckLink on every frame Link pushes into the doorway, also while he walks through it.
 */
void Door_Touch(u8 door_type /*A*/)
{
    switch (TableJump(door_type & DoorType_Mask, Door_Touch_JumpTable)) {
    case DoorType_Open:       Door_TouchOpen(); break;
    case DoorType_Wall:       Door_TouchWall(); break;
    case DoorType_FalseWall:
    case DoorType_FalseWall2: Door_TouchFalseWall(); break;
    case DoorType_Bombable:   Door_TouchBombable(); break;
    case DoorType_Locked:
    case DoorType_Locked2:    Door_TouchKey(); break;
    case DoorType_Shutter:    Door_TouchShutter(); break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Door_TouchWall  bank 5 $9235                                                     asm:Door_TouchWall
 * Door type 1 (wall), and the shared "blocked" exit of the other handlers: sets [0E] = $FF.
 */
void Door_TouchWall(void)
{
    DoorwayResult = DoorwayBlocked;
    Door_TouchOpen();       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Door_TouchOpen  bank 5 $9239                                                     asm:Door_TouchOpen
 * Door type 0 (open doorway): lets Link pass. Also the RTS of Door_TouchWall.
 */
void Door_TouchOpen(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Door_TouchFalseWall  bank 5 $923A                                           asm:Door_TouchFalseWall
 * Door types 2 and 3 (false wall): makes Link push for the length of a $18-frame timer, then pass.
 *
 * Link's ObjTimer: 0, set it to $18 and block; 1, pass; anything else, block. Link must push on the frame
 * it reads 1; if it runs out to 0 unseen, the next touch starts over. A timer already running for another
 * reason is used as it is.
 */
void Door_TouchFalseWall(void)
{
    u8 timer = ObjTimer[Link_Id];
    if (timer == FalseWallPassTime)
        return;
    if (timer == 0)
        ObjTimer[Link_Id] = FalseWallPushTime;
    Door_TouchWall();
}

/* ------------------------------------------------------------------------------------------------
 * Door_TouchBombable  bank 5 $924A                                             asm:Door_TouchBombable
 * Door type 4 (bombable wall): lets Link pass only when the wall has been opened.
 */
void Door_TouchBombable(void)
{
    if ((TouchDoorDir & CurOpenedDoors) == 0)
        Door_TouchWall();
}

/* ------------------------------------------------------------------------------------------------
 * Door_TouchShutter  bank 5 $9251                                               asm:Door_TouchShutter
 * Door type 7 (shutter): lets Link pass only when it is open and no door is opening or closing.
 *
 * The first touch of an open shutter in this room passes and records its bit in ShutterTouchedDirs
 * (zeroed on entering the room); every later touch passes only while Link's ObjTimer is 0. That can hold
 * him only once he has left the doorway span (a block does nothing while DoorwayDir <> 0).
 */
void Door_TouchShutter(void)
{
    if (TriggeredDoorCmd != 0 || (TouchDoorDir & CurOpenedDoors) == 0) {
        Door_TouchWall();
        return;
    }
    if (TouchDoorDir & CurOpenedDoors & ShutterTouchedDirs) {
        Door_Touch_BlockWhileTimer();
        return;
    }
    ShutterTouchedDirs |= TouchDoorDir;
}

/* ------------------------------------------------------------------------------------------------
 * Door_TouchKey  bank 5 $926B                                                       asm:Door_TouchKey
 * Door types 5 and 6 (locked door): passes if open; else spends a key (or uses the magic key) to open.
 *
 * In order: (1) open: pass. (2) a door command running (any door's): blocked while Link's ObjTimer <> 0,
 * else pass, with no key spent and the door still closed: a way through a locked door when the command
 * did not set his timer (a shutter or a bombed wall opening). (3) the magic key: open, no key spent.
 * (4) no key: wall. (5) spend a key and open. Opening sets the open command and Link's timer to $20, and
 * blocks; (2) then holds him until (1) applies or the timer runs out.
 */
void Door_TouchKey(void)
{
    if (TouchDoorDir & CurOpenedDoors) {
        Door_Touch_Return();
        return;
    }
    if (TriggeredDoorCmd != 0) {
        Door_Touch_BlockWhileTimer();
        return;
    }
    if (InvMagicKey == 0) {
        if (InvKeys == 0) {
            Door_Touch_BlockAtWall();
            return;
        }
        InvKeys--;
    }
    Door_TriggerOpen(TouchDoorDir);
    ObjTimer[Link_Id] = KeyUnlockTime;
    Door_Touch_BlockAtWall();       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Door_Touch_BlockAtWall  bank 5 $928B                                     asm:Door_Touch_BlockAtWall
 * Blocks Link: jumps to Door_TouchWall. Shared by Door_TouchKey and Door_Touch_BlockWhileTimer.
 */
void Door_Touch_BlockAtWall(void)
{
    Door_TouchWall();
}

/* ------------------------------------------------------------------------------------------------
 * Door_Touch_BlockWhileTimer  bank 5 $928E                             asm:Door_Touch_BlockWhileTimer
 * Blocks Link while his ObjTimer (slot 0) is not 0; lets him pass when it is 0.
 */
void Door_Touch_BlockWhileTimer(void)
{
    if (ObjTimer[Link_Id] != 0) {
        Door_Touch_BlockAtWall();
        return;
    }
    Door_Touch_Return();        /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Door_Touch_Return  bank 5 $9292                                               asm:Door_Touch_Return
 * Shared RTS of Door_TouchKey and Door_Touch_BlockWhileTimer: Link passes.
 */
void Door_Touch_Return(void)
{
}
