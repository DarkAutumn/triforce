/* bank1/modeb-cave-save-sprites.c: src/bank1/modeb-cave-save-sprites.asm as pseudo-C (code bank 1, run from
 * RAM).
 *
 * Small helpers of the common code: sound requests (sample, effect, the boomerang's whirr), the cave entry
 * step of modes $B and $C, the save file A pointer sets, the rolling sprite index, and the line Link cannot
 * cross in front of a person. Sample_Play and Sfx_Play OR their bit in, so requests made in one frame merge.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define MovingDir       Tmp[0x0F]    /* Link's moving direction (Person_BlockLinkMovingUp) */
#define WorldFlagsPtr   0x0E         /* [0E:0F]: Save_FetchFileAAddressSet's last pointer */

/* Link at the cave entrance: he walks in until his grid offset comes back to 0 (8 pixels, see the asm). */
#define CaveEntranceX       0x70
#define CaveEntranceY       0xDD
#define CaveWalkInOffset    0x30
#define UndergroundExit_Cave 1       /* UndergroundExitType: leaving a cave or cellar */


#define AddressSetSize      0x0E     /* 7 addresses per save slot */
#define BoomerangSfxTimer   ObjTimer[0x13]  /* the room item slot's timer */
#define BoomerangSfxInterval 0x0A

#define FirstObjectSprite   0x60     /* offset in Sprites of record $18; records $00-$17 are left alone */
#define HiddenSpriteY       0xF8
#define RollingSprites      0x28     /* RollingSpriteIndex runs 0-$27 */

#define PersonLineY         0x8E     /* Link cannot move up while above this */

/* ------------------------------------------------------------------------------------------------
 * Sample_Play  bank 1 (RAM) $6D7C                                                        asm:Sample_Play
 * Requests a DMC sample by ORing its bit into SampleRequest.
 *
 * asm: LDY #1 (SampleRequest = SongRequest + 1) / BNE into Sfx_Play's ORA SongRequest, Y.
 */
void Sample_Play(u8 sample_bit /*A*/)
{
    SampleRequest |= sample_bit;
}

/* ------------------------------------------------------------------------------------------------
 * Sfx_Play  bank 1 (RAM) $6D80                                                              asm:Sfx_Play
 * Requests a noise-channel sound effect by ORing its bit into EffectRequest.
 */
void Sfx_Play(u8 effect_bit /*A*/)
{
    EffectRequest |= effect_bit;
}

/* ------------------------------------------------------------------------------------------------
 * ModeBCave_Init_Sub7_EnterCave  bank 1 (RAM) $6D89                      asm:ModeBCave_Init_Sub7_EnterCave
 * Init submode 7 of modes $B and $C: sets up the cave room and puts Link at its entrance.
 *
 * Needs bank 5 (Room_EnterCommon, Obj_ResetWeaponSlotsAndLadder). Room_EnterCommon and the entry tasks
 * end in Mode_BeginUpdate; this routine keeps the submode on the stack and undoes both, so the init goes on
 * with submode 8, the walk-in. UndergroundExitType stays 1 for the whole stay.
 */
void ModeBCave_Init_Sub7_EnterCave(void)  /* clobbers X */
{
    u8 submode = GameSubmode;
    Room_EnterCommon();
    Obj_ResetWeaponSlotsAndLadder();

    ObjX[Link_Id] = CaveEntranceX;
    ObjY[Link_Id] = CaveEntranceY;
    /* Save_FileBChecksums: the next six code bytes are also save file B's checksums (see below). */
    ObjDir[Link_Id] = Dir_Up;
    Link_EndMoveAndAnimate(Unused);
    Room_RunEntryTasks_SetBounds();

    GameSubmode = submode;
    IsUpdatingMode = false;
    GameSubmode++;
    ObjGridOffset[Link_Id] = CaveWalkInOffset;
    UndergroundExitType = UndergroundExit_Cave;
}

/* ------------------------------------------------------------------------------------------------
 * Save_FileBChecksums  bank 1 (RAM) $6D9C                                         asm:Save_FileBChecksums
 * RAM $6D9C-$6DA1 (6 bytes): save file B's checksums, 2 bytes per save slot; not an entry point.
 *
 * The label sits inside ModeBCave_Init_Sub7_EnterCave (STA ObjDir onward): the save code of bank 2 writes
 * file B's checksums over these code bytes, and the code copy at every level load puts them back. No code
 * jumps here (its PLA would take the caller's return address): its code is part of the function above.
 */
void Save_FileBChecksums(void)  /* part of ModeBCave_Init_Sub7_EnterCave: never called */
{
}

/* ------------------------------------------------------------------------------------------------
 * Room_ResetTileObjInfo  bank 1 (RAM) $6DB7                                     asm:Room_ResetTileObjInfo
 * Forgets the tile object found while laying out the room (type, X, Y = 0).
 *
 * Returns 0 (callers store it).
 */
u8 Room_ResetTileObjInfo(void)
{
    RoomTileObjType = 0;
    RoomTileObjX = 0;
    RoomTileObjY = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Save_FetchFileAAddressSet  bank 1 (RAM) $6DF1                             asm:Save_FetchFileAAddressSet
 * Copies the save file A pointer set of the current save slot to [00]-[0D].
 *
 * [00:01] items block, [02:03] world flags, [04:05] name, [06:07] slot-in-use byte, [08:09] a byte with
 * no use, [0A:0B] death count, [0C:0D] quest number; [0E:0F] = WorldFlags, the profile's working copy.
 * No range check: a CurSaveSlot above 2 reads past the three sets.
 */
void Save_FetchFileAAddressSet(void)  /* clobbers X */
{
    u8 set = AddressSetSize * CurSaveSlot;      /* asm: adds $0E per slot, from $FF + $0E */
    for (s8 i = AddressSetSize - 1; i >= 0; i--)
        Tmp[i] = Save_FileAAddressSets[(u8)(set + i)];
    SetW16(WorldFlagsPtr, (u16)(WorldFlags - MEM));
}

/* ------------------------------------------------------------------------------------------------
 * Boomerang_PlaySfx  bank 1 (RAM) $6E10                                             asm:Boomerang_PlaySfx
 * Requests a sound effect, but at most once every 10 frames (the boomerang's repeating whirr).
 */
void Boomerang_PlaySfx(u8 effect_bit /*Y*/)
{
    if (BoomerangSfxTimer != 0)
        return;
    Sfx_Play(effect_bit);
    BoomerangSfxTimer = BoomerangSfxInterval;
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_HideObjectSprites  bank 1 (RAM) $6E1D                               asm:Sprite_HideObjectSprites
 * Hides sprite records $18-$3F and advances the frame's starting sprite index.
 *
 * Called once per unpaused play frame, so objects take their sprite records from a starting point that
 * moves by one every frame.
 */
void Sprite_HideObjectSprites(void)  /* clobbers X */
{
    u8 offset = FirstObjectSprite;
    do {
        Sprites[offset] = HiddenSpriteY;    /* a record's first byte is its Y */
        offset += SpriteRecordSize;
    } while (offset != 0);
    FirstSpriteIndex = Sprite_CycleIndexInA(FirstSpriteIndex);
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_CycleCurIndex  bank 1 (RAM) $6E36                                       asm:Sprite_CycleCurIndex
 * Advances RollingSpriteIndex by 1, wrapping from $27 to 0.
 */
u8 Sprite_CycleCurIndex(void)
{
    return Sprite_CycleIndexInA(RollingSpriteIndex);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_CycleIndexInA  bank 1 (RAM) $6E39                                       asm:Sprite_CycleIndexInA
 * Second entry: A = a sprite index; stores (A + 1) wrapped at $28 in RollingSpriteIndex and A.
 */
u8 Sprite_CycleIndexInA(u8 sprite_index /*A*/)
{
    sprite_index++;
    if (sprite_index == RollingSprites)
        return Sprite_ResetCurIndex();          /* falls in */
    RollingSpriteIndex = sprite_index;
    return sprite_index;
}

/* ------------------------------------------------------------------------------------------------
 * Sprite_ResetCurIndex  bank 1 (RAM) $6E40                                       asm:Sprite_ResetCurIndex
 * Third entry (also the wrap case above): RollingSpriteIndex = 0; A = 0.
 */
u8 Sprite_ResetCurIndex(void)
{
    RollingSpriteIndex = 0;
    return 0;
}

/* ------------------------------------------------------------------------------------------------
 * Person_BlockLinkMovingUp  bank 1 (RAM) $6E46                               asm:Person_BlockLinkMovingUp
 * Stops Link from moving up while his Y is less than $8E: the line in front of a person.
 *
 * Does not look for a person: in caves it always runs; elsewhere Walker_Move calls it while slot 1 holds a
 * dungeon person or the hungry Goriya. Left, right and down are never stopped.
 */
void Person_BlockLinkMovingUp(void)
{
    if (ObjY[Link_Id] >= PersonLineY)
        return;                                 /* inlined here: Sprite_ResetCurIndex's RTS */
    if (!(MovingDir & Dir_Up))
        return;
    Obj_ResetMovingDir();                       /* MovingDir = 0 */
}
