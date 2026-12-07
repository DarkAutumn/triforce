/* zelda.h: what the C files call or read that they do not define, and the few helpers of the notation.
 * Read c/README.md first: it explains each convention with a small before/after example.
 *
 * Each routine is declared with its asm label, its bank and address and the summary of its header. Its
 * parameters are named after the register that carries them (a, x, y; x is usually the object slot); a
 * pointer parameter (u8 *y) is a register the routine hands back. The return value is A for u8 and the
 * carry flag for bool, unless the line ends with "returns <flag or register>" (!Z: the zero flag is clear).
 */
#ifndef ZELDA_H
#define ZELDA_H

#include <stdbool.h>
#include "ram.h"

/* Zero page $00-$0F: scratch bytes and parameters, named only by their address in the source ([0F]). */
#define Tmp (&RAM[0x0000])

/* Hardware registers (the enum HwReg at the end of ram.h). Each call is one bus access, in program order. */
u8   hw_read(u16 reg);
void hw_write(u16 reg, u8 value);

/* ---- Routines the translated files call (not translated) ---- */

/* asm:Shove_Update  bank 7 $EEB8. Moves a knocked-back object (ObjShoveDir) instead of its own walk. */
void Shove_Update(u8 x);
/* asm:Dir_GetOpposite  bank 1 (RAM) $7013. Gives the opposite of a direction in A and the direction's
 * index (0 up .. 3 right) in Y; with several bits set the lowest wins: right, then left, then down, then up. */
u8   Dir_GetOpposite(u8 a, u8 *y);
/* asm:Link_CheckSlidingTileObjBlocking  bank 1 $A13E. Cancels Link's move ([0F] = 0) while a sliding push
 * block, rock or gravestone is within $10 pixels of him. */
void Link_CheckSlidingTileObjBlocking(void);
/* asm:Person_BlockLinkMovingUp  bank 1 (RAM) $6E46. Stops Link from moving up while his Y is less than $8E. */
void Person_BlockLinkMovingUp(void);
/* asm:Warp_CheckSubroomExit  bank 5 $8ED7. Tests whether Link is leaving the cellar or cave he is in, and
 * starts mode $A if so. */
void Warp_CheckSubroomExit(void);
/* asm:Room_BoundDir  bank 1 (RAM) $6FB8. Zeroes the moving direction in [0F] if it leads past any of the
 * room's four bounds; returns [0F]. */
u8   Room_BoundDir(u8 x);
/* asm:Doorway_CheckLink  bank 5 $917C. Finds the doorway Link is in or at, touches its door, sets
 * DoorwayDir, [0E], and [0F] / ObjDir when he may pass. */
void Doorway_CheckLink(void);
/* asm:Walker_CheckTileCollision  bank 7 $F0E3. On a grid point, tests the tile ahead: Link stops or gets
 * the screen edge test; a monster turns. */
void Walker_CheckTileCollision(u8 x);
/* asm:Ladder_CheckAndDraw  bank 5 $8F7B. Maintains the laid-down ladder: puts it away, or draws it and
 * decides Link's moving direction on it. Returns X = 0, or the ladder's slot on the frame it is put away. */
u8   Ladder_CheckAndDraw(void);  /* returns X */
/* asm:Obj_AddQSpeedToPosFrac  bank 1 (RAM) $6FC1. Adds the q-speed to the position fraction for a step
 * right or down; true (carry) = move one pixel. Blocked (false) while the grid offset is at a limit. */
bool Obj_AddQSpeedToPosFrac(u8 x);
/* asm:Obj_SubQSpeedFromPosFrac  bank 1 (RAM) $6FE8. Subtracts the q-speed from the position fraction for a
 * step left or up; false (borrow) = move one pixel. Blocked (true) while the grid offset is at a limit. */
bool Obj_SubQSpeedFromPosFrac(u8 x);
/* asm:Obj_FindEmptyMonsterSlot  bank 7 $FEBB. Finds the highest free object slot among $0B down to $01;
 * true and *y = EmptyMonsterSlot = that slot when one is free. */
bool Obj_FindEmptyMonsterSlot(u8 *y);  /* returns !Z */
/* asm:Obj_SetTypeAndClear  bank 7 $FEB3. Puts object type A in slot X and resets the slot, so a new
 * object starts there (uninitialized, metastate 1). */
void Obj_SetTypeAndClear(u8 a, u8 x);

/* The update routine of each game mode (Mode_Update_JumpTable). */
void Mode0Demo_Update(void);               /* asm:Mode0Demo_Update  bank 2 $9020 */
void Mode1Menu_Update(void);               /* asm:Mode1Menu_Update  bank 2 $A591 */
void Mode2Load_Update(void);               /* asm:Mode2Load_Update  bank 7 $EB96 */
void Mode3Unfurl_Update(void);             /* asm:Mode3Unfurl_Update  bank 7 $EBAA */
void Mode4Enter_UpdateEnterOrLeave(void);  /* asm:Mode4Enter_UpdateEnterOrLeave  bank 7 $EBC0 */
void Mode5Play_Update(void);               /* asm:Mode5Play_Update  bank 7 $EC1B */
void Mode7Scroll_Update(void);             /* asm:Mode7Scroll_Update  bank 7 $EB62 */
void Mode8Continue_Update(void);           /* asm:Mode8Continue_Update  bank 7 $EB76 */
void ModeDSave_Update(void);               /* asm:ModeDSave_Update  bank 2 $A6AD */
void ModeERegister_Update(void);           /* asm:ModeERegister_Update  bank 2 $9EF0 */
void ModeFEliminate_Update(void);          /* asm:ModeFEliminate_Update  bank 2 $9FC5 */
void Mode10Stairs_Update(void);            /* asm:Mode10Stairs_Update  bank 7 $EB7E */
void Mode11Death_Update(void);             /* asm:Mode11Death_Update  bank 7 $EB86 */
void Mode12EndLevel_Update(void);          /* asm:Mode12EndLevel_Update  bank 7 $EB8E */
void Mode13WinGame_Update(void);           /* asm:Mode13WinGame_Update  bank 2 $AA10 */

/* ---- Tables the translated files read ---- */

/* asm:Dir_ReverseIndexToDir  bank 1 (RAM) $6DC3. Direction bit of each direction index: 8 up, 4 down,
 * 2 left, 1 right. */
extern const u8 Dir_ReverseIndexToDir[];

/* ---- Routines translated in this folder (one file per topic file) ---- */

/* bank7/walker-move.c */
void Walker_Move(u8 x);
void Obj_MoveByQSpeed(u8 x);
/* bank4/goriya.c */
void Goriya_Update(u8 x);
void Walker_SetInputDirAndTryThrowBoomerang(u8 x);
/* bank7/update-mode-dispatch.c (review only) */
void Mode_Update(void);
/* bank7/ppu-tablejump-input.c (review only) */
void Input_ReadControllers(void);
u8   Input_ReadOneController(u8 a, u8 x);
/* bank4/shoot-helpers-candle.c (review only) */
bool Shooter_ShootIfWanted(u8 a, u8 x, u8 *y);
bool Shooter_ShootLimited(u8 *y);
bool Shooter_Shoot(u8 *y);

#endif
