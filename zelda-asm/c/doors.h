/* doors.h: door types and door states, shared by the doorway, door-touching, door-update and room-layout files. */
#ifndef ZELDA_DOORS_H
#define ZELDA_DOORS_H

/* ---- Door types (low 3 bits; the index of Door_Touch_JumpTable), one per side of a dungeon room ---- */
#define DoorType_Open       0x00
#define DoorType_Wall       0x01
#define DoorType_FalseWall  0x02    /* Link pushes into it for a while, then walks through */
#define DoorType_FalseWall2 0x03
#define DoorType_Bombable   0x04
#define DoorType_Locked     0x05
#define DoorType_Locked2    0x06
#define DoorType_Shutter    0x07
#define DoorType_Mask       0x07

/* ---- Door direction index (the door tables, the saved door flags): direction bit = 1 << index ---- */
#define DoorIndex_Right     0
#define DoorIndex_Left      1
#define DoorIndex_Down      2
#define DoorIndex_Up        3

/* ---- Door commands (TriggeredDoorCmd): two steps 8 frames apart, then done ---- */
#define DoorCmd_None        0x00
#define DoorCmd_Close       0x02
#define DoorCmd_Close2      0x03
#define DoorCmd_Closed      0x04    /* stepped past the close: done */
#define DoorCmd_FirstOpen   0x05    /* commands from here up open */
#define DoorCmd_Open        0x06
#define DoorCmd_Open2       0x07
#define DoorCmd_Opened      0x08    /* stepped past the open: done */

/* ---- Door faces: the provisional face (PF) worked out from the type, then the face drawn ---- */
/* PF: types 1-7 keep their number (1-3 draw nothing), an open doorway is 4, a bombable wall 8, its hole 9.
 * Face index = PF - 3, less 1 more from 3 up. */
#define DoorPF_Open         0x04    /* also the first PF that is drawn */
#define DoorPF_Bombable     0x08
#define DoorPF_Hole         0x09
#define DoorPF_FaceBase     0x03    /* face index = PF - this */
#define DoorFace_Open       0x01
#define DoorFace_Locked     0x02
#define DoorFace_Shutter    0x03
#define DoorFace_Wall       0x04    /* plain-wall tiles: an intact bombable wall */
#define DoorFace_Hole       0x05

/* ---- Door touch ---- */
#define DoorwayBlocked      0xFF    /* [0E] after Door_Touch when the door blocks Link */

#endif
