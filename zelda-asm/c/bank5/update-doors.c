/* bank5/update-doors.c: asm/bank5/update-doors.asm as pseudo-C.
 *
 * Carrying out a door command in a dungeon room (TriggeredDoorCmd, TriggeredDoorDir): two steps 8 frames
 * apart (DoorTimer), each sending the door's 2x2 passage tiles to the screen; after the second the saved
 * door flags, CurOpenedDoors and the tile map (Door_LayOut). Opening shows the open face only at its
 * second step. A key door or bombable wall that opens is saved open in this room and, on the opposite
 * side, in the room behind it; a shutter only enters CurOpenedDoors. A close command (Link entering by an
 * open door) sets Link's timer to $30, then closes only a shutter; for any other door it is dropped.
 */
#include "../zelda.h"

/* Scratch bytes. */
#define PassageAddrHi   Tmp[0x00]   /* name table address of the passage block: high byte */
#define PassageAddrLo   Tmp[0x01]   /*   low byte */
#define RoomFlagsPtr    0x00        /* [00:01] after RoomFlags_SetDoorOpened: the level's room flags */
#define FindDoorDir     Tmp[0x02]   /* Door_FindTypeByDirBit's argument: a direction bit */
#define OddCmdMask      Tmp[0x02]   /*   before that, the mask of a BIT on the command */
#define ReverseIndex    Tmp[0x03]   /* Door_FindTypeByDirBit leaves the side's reverse direction index */
#define TilesLeft       Tmp[0x04]   /* tiles left in this record (Door_WriteFaceTileHorizontally counts it) */
#define RecordsLeft     Tmp[0x05]
#define TilesPerRecord  Tmp[0x06]
#define PassageTile     Tmp[0x07]   /* index of the next passage tile, 0-3 */
#define OpenFace        Tmp[0x08]   /* 2: show the open face; 0: the closed one */
#define DoorDirIndex    Tmp[0x09]   /* the door's direction index */

#define DoorCmdMask      0x07       /* commands are 2, 3, 6, 7 */
#define OddCmdBit        1          /* the second step of a command is odd */
#define CmdStepMask      0x03       /* low bits 0: the command is done */
#define OpenFaceBit      0x02       /* ((command / 2 if odd) & 3) - 1, this bit: only 7 gives it */
#define DoorStepTime     8          /* frames between the two steps */
#define CloseLinkTime    0x30       /* Link's ObjTimer at the first step of a close */
#define SampleBit_Door   0x04       /* the door sound */
#define PassageRecords   2          /* two records of two tiles */
#define PassageRecordTiles 2
#define NextTileRow      0x20       /* the second record is one tile row lower (bit 5 is clear in all four) */
#define TransferEnd      0xFF       /* the end marker of DynTileBuf */
#define OppositeDoorIndexBit 1      /* right <-> left, down <-> up */

/* ------------------------------------------------------------------------------------------------
 * Door_Update  bank 5 $A5F3                                                           asm:Door_Update
 * Runs one step of the pending door command: opens or closes the triggered dungeon door.
 *
 * Nothing in the end-of-level mode, while DoorTimer runs, or with no command. Called every frame of the
 * dungeon play update, right after Shutter_OpenTriggered: a command set on a frame gets its first step on
 * that frame. Quirk kept: the room behind an opened door is not range-checked, and its side's door type
 * is not looked at.
 */
void Door_Update(void)
{
    if (GameMode == Mode_EndLevel || DoorTimer != 0 || TriggeredDoorCmd == DoorCmd_None)
        return;     /* a branch to Door_Return */

    /* OpenFace: 2 only at the second step of opening (7 -> 3 -> 2), else 0 (2, 3 -> 1, 6). */
    u8 cmd = TriggeredDoorCmd & DoorCmdMask;
    OddCmdMask = OddCmdBit;
    if (cmd & OddCmdMask)
        cmd >>= 1;
    if (cmd == DoorCmd_Close)
        ObjTimer[Link_Id] = CloseLinkTime;
    OpenFace = ((cmd & CmdStepMask) - 1) & OpenFaceBit;

    /* A close only acts on a shutter. */
    if (TriggeredDoorCmd < DoorCmd_FirstOpen) {
        FindDoorDir = TriggeredDoorDir;
        if (Door_FindTypeByDirBit() != DoorType_Shutter) {
            Door_Update_ResetCmdAndLayOut();
            return;
        }
    }

    /* The passage tiles of the face, as two records of two tiles in DynTileBuf. */
    u8 buf_offset = Door_PrepareTransferRecords();
    do {
        TilesLeft = TilesPerRecord;
        DynTileBuf[buf_offset++] = PassageAddrHi;
        DynTileBuf[buf_offset++] = PassageAddrLo;
        DynTileBuf[buf_offset++] = TilesPerRecord;
        while (!Door_WriteFaceTileHorizontally(buf_offset, &buf_offset))
            ;
        PassageAddrLo |= NextTileRow;
    } while (--RecordsLeft != 0);
    DynTileBuf[buf_offset] = TransferEnd;
    DynTileBufLen = buf_offset;

    /* The next step: 2 -> 3, 6 -> 7 wait 8 frames; 3 -> 4, 7 -> 8 are done. */
    TriggeredDoorCmd++;
    if (TriggeredDoorCmd & CmdStepMask) {
        DoorTimer = DoorStepTime;
        return;
    }

    if (TriggeredDoorCmd == DoorCmd_Closed) {
        /* A shutter has closed: its saved flag cleared (the neighbour write below can set one) and out of
         * CurOpenedDoors. */
        RoomFlags_ClearDoorOpened(DoorDirIndex);
        Door_Update_SetOpenedMaskAndFinish((TriggeredDoorDir ^ Dir_Mask) & CurOpenedDoors);
        return;
    }

    /* A door has opened. A key door or bombable wall is saved open here, and on the opposite side in the
     * room behind it (RoomId +1, -1, +$10 or -$10). */
    FindDoorDir = TriggeredDoorDir;
    if (Door_FindTypeByDirBit() != DoorType_Shutter) {
        u8 door_index = DoorDirIndex;
        u8 room_id = RoomFlags_SetDoorOpened(door_index);
        u8 next_room_id = room_id + Door_NextRoomIdOffsets[door_index];
        u8 opposite_index = door_index ^ OppositeDoorIndexBit;
        MEM[(u16)(W16(RoomFlagsPtr) + next_room_id)] |= Util_BitMasks[opposite_index];
    }
    Door_Update_SetOpenedMaskAndFinish(TriggeredDoorDir | CurOpenedDoors);
}

/* ------------------------------------------------------------------------------------------------
 * Door_Update_SetOpenedMaskAndFinish  bank 5 $A680             asm:Door_Update_SetOpenedMaskAndFinish
 * Door_Update, end of a command: stores A as CurOpenedDoors, then falls into the reset below.
 */
void Door_Update_SetOpenedMaskAndFinish(u8 opened_doors /*A*/)
{
    CurOpenedDoors = opened_doors;
    Door_Update_ResetCmdAndLayOut();    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Door_Update_ResetCmdAndLayOut  bank 5 $A682                       asm:Door_Update_ResetCmdAndLayOut
 * Door_Update, end of a command: clears TriggeredDoorCmd and redraws the doors in the tile map.
 */
void Door_Update_ResetCmdAndLayOut(void)
{
    TriggeredDoorCmd = DoorCmd_None;
    Door_LayOut();
}

/* ------------------------------------------------------------------------------------------------
 * Door_PrepareTransferRecords  bank 5 $A6B1                           asm:Door_PrepareTransferRecords
 * Picks the face to show for the triggered door and sets up its two 2-tile transfer records.
 *
 * Plays the door sound for a locked door or shutter (at both steps). The face, closed: locked door,
 * shutter, or plain-wall tiles for a bombable wall; open: the hole for a bombable wall, else the open
 * doorway. Only meaningful for types 4-7, the only ones a command is started for. Sets up PassageAddrHi/Lo,
 * DoorDirIndex, PassageTile = 0, TilesPerRecord = RecordsLeft = 2; hands back X = DynTileBufLen.
 */
u8 Door_PrepareTransferRecords(void)  /* returns X */
{
    FindDoorDir = TriggeredDoorDir;
    u8 type = Door_FindTypeByDirBit();
    if (type >= DoorType_Locked)
        Sample_Play(SampleBit_Door);

    /* The provisional face, as in Door_LayOut (a wall would be the open doorway's). */
    u8 face = type;
    if (face == DoorType_Bombable)
        face = DoorPF_Bombable;
    if (face == DoorType_Wall)
        face = DoorPF_Open;
    face -= DoorPF_FaceBase;            /* 2, 3, 4 for types 5, 6, 7; 5 for a bombable wall */

    if (OpenFace != 0 && face != DoorFace_Hole)
        face = DoorFace_Open;
    else if (OpenFace == 0 && face >= DoorFace_Shutter)
        face--;

    u8 door_index = Door_FetchFaceTilesAndPlayAreaAddrs(DoorIndex_Up - ReverseIndex, face);
    PassageAddrHi = Door_PassageVramAddrsHi[door_index];    /* over the tile map address left there */
    PassageAddrLo = Door_PassageVramAddrsLo[door_index];
    DoorDirIndex = door_index;
    PassageTile = 0;
    TilesPerRecord = PassageRecordTiles;
    RecordsLeft = PassageRecords;
    return DynTileBufLen;
}
