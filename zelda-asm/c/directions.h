/* directions.h: direction bits as the game encodes them (ObjDir, ObjInputDir, [0F], door and doorway bits).
 * One bit each; several can be set at once in an input direction (a diagonal). */
#ifndef ZELDA_DIRECTIONS_H
#define ZELDA_DIRECTIONS_H

#define Dir_None   0x00
#define Dir_Right  0x01
#define Dir_Left   0x02
#define Dir_Down   0x04
#define Dir_Up     0x08
#define Dir_Horizontal 0x03  /* right or left */
#define Dir_Vertical   0x0C  /* down or up */
#define Dir_Mask   0x0F    /* the four direction bits of a byte */

/* Direction indexes (Dir_GetOpposite's Y, the index of the Dir_ tables): one per direction bit. */
#define DirIndex_Up     0
#define DirIndex_Down   1
#define DirIndex_Left   2
#define DirIndex_Right  3
#define DirIndex_None   0xFF  /* no direction bit set */

#endif
