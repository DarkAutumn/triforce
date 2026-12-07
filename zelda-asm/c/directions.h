/* directions.h: direction bits as the game encodes them (ObjDir, ObjInputDir, [0F], door and doorway bits).
 * One bit each; several can be set at once in an input direction (a diagonal). */
#ifndef ZELDA_DIRECTIONS_H
#define ZELDA_DIRECTIONS_H

#define Dir_None   0x00
#define Dir_Right  0x01
#define Dir_Left   0x02
#define Dir_Down   0x04
#define Dir_Up     0x08
#define Dir_Mask   0x0F    /* the four direction bits of a byte */

#endif
