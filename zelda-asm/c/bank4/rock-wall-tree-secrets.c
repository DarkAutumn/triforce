/* bank4/rock-wall-tree-secrets.c: asm/bank4/rock-wall-tree-secrets.asm as pseudo-C.
 *
 * Overworld tile objects that hide a secret: the rock and the gravestone Link pushes, the rock wall a bomb
 * opens, the tree a fire burns; revealing the secret and flagging the room; whose quest a room's secret
 * belongs to (in the other quest the tile object does nothing).
 */
#include "../zelda.h"

#define LinkFeetOffsetY       3       /* Link's Y + 3 lines up with a square's Y */
#define PushReach             0x11    /* Link must be nearer than this */
#define SquareSize            0x10    /* the slide: one square */
#define FireAboutToGoOut      2       /* a tree burns when the fire's timer is below this */
#define TouchDistance         0x10    /* midpoints nearer than this on both axes */
#define MiddleOffset          8       /* a weapon's midpoint: its position + 8 */
#define RoomFlag_SecretFound  0x80
#define SecretOwnerShift      6       /* bits 7-6 of RoomAttrsF: 0 both quests, 1 Q1 only, 2 Q2 only */

/* The two slots that hold Link's bombs or fires. */
#define WeaponSlotA           0x10
#define WeaponSlotB           0x11

#define Dir_Vertical          (Dir_Down | Dir_Up)

/* Scratch bytes. */
#define SecretTile      Tmp[0x00]   /* Rock_Update: the tile to reveal */
#define WeaponSlot      Tmp[0x00]   /* RockWall_Update, Tree_Update: the bomb's or fire's slot */
#define SpriteY         Tmp[0x01]   /* Anim_FetchObjPosForSpriteDescriptor's sprite Y */
#define FlagsPtr        0x00        /* [00:01]: RoomFlags_Get's pointer to the room's flags */
#define WeaponMiddleX   Tmp[0x04]   /* Collision_TestPoints' first point */
#define WeaponMiddleY   Tmp[0x05]
#define MovingDir       Tmp[0x0F]   /* Obj_MoveByQSpeed's direction */

/* ------------------------------------------------------------------------------------------------
 * Rock_Update  bank 4 $8E44                                                           asm:Rock_Update
 * Updates a pushable rock ($62) or gravestone ($65): waits for Link's push, slides, reveals stairs.
 *
 * tile_obj_index = object slot. State 0 waits: the rock needs the power bracelet, a gravestone nothing.
 * Link pushes only vertically: same X, his Y + 3 nearer than PushReach, and the vertical bits of his
 * input exactly up (from below) or down (from above). State 1 slides one square (32 frames at the q-speed
 * $20 every slot gets on room entry), then sets room flag $20 of the room where the push began and puts
 * stairs at the room's shortcut position, not where the object stood. Type $66 (no layout makes it)
 * leaves Armos tile $C0.
 */
void Rock_Update(u8 tile_obj_index /*X*/)  /* clobbers X */
{
    if (ObjState[tile_obj_index] == 0) {
        if (ObjType[tile_obj_index] != Gravestone && InvBracelet == 0)
            return;
        if (Secret_IsForOtherQuest())
            return;
        if (ObjX[Link_Id] != ObjX[tile_obj_index])
            return;

        u8 side = 0;                                       /* Link below it */
        u8 diff = ObjY[Link_Id] + LinkFeetOffsetY - ObjY[tile_obj_index];
        if ((s8)diff < 0) {
            side = 1;                                      /* Link above it */
            diff = (u8)-diff;
        }
        if (diff >= PushReach)
            return;                                        /* against it is $10 */
        u8 push_dir = ObjInputDir[Link_Id] & Dir_Vertical;
        if (push_dir == Dir_None || push_dir != Rock_PushDirs[side])
            return;

        ObjDir[tile_obj_index] = push_dir;
        ObjState[tile_obj_index]++;
        Rock_ObjRoomId[tile_obj_index] = RoomId;
        /* The square becomes floor; the moving object is drawn as sprites from now on. */
        ReturnToBank4++;
        Tile_ChangeTileObjTiles(Tile_OWFloor, tile_obj_index);
        return;
    }

    /* Sliding: Obj_MoveByQSpeed stops it after one square. Drawn one line above its position. */
    MovingDir = ObjDir[tile_obj_index];
    Obj_MoveByQSpeed(tile_obj_index);
    u8 frame = Anim_FetchObjPosForSpriteDescriptor(tile_obj_index);    /* 0 */
    SpriteY--;
    tile_obj_index = Anim_DrawObjectNotMirrored(frame, tile_obj_index);

    u8 offset = ObjGridOffset[tile_obj_index];
    if (offset != SquareSize && offset != (u8)-SquareSize)
        return;

    /* Room flag $20 of the room where the push began (RoomId swapped in for the call). */
    u8 room_id = RoomId;
    RoomId = Rock_ObjRoomId[tile_obj_index];
    RoomFlags_MarkVisited();
    RoomId = room_id;

    u8 type = ObjType[tile_obj_index];
    u8 resting_tile = type == Rock ? Tile_Rock : type == Gravestone ? Tile_Gravestone : Tile_Armos;
    ReturnToBank4++;
    tile_obj_index = Tile_ChangeTileObjTiles(resting_tile, tile_obj_index);

    /* The stairs appear at the room's shortcut position (bits 5-4 of its attribute byte F). */
    SecretTile = Tile_Stairs;
    u8 stairs_y;
    ObjX[tile_obj_index] = Room_GetShortcutOrItemXYForRoomId(Rock_ObjRoomId[tile_obj_index], &stairs_y);
    ObjY[tile_obj_index] = stairs_y;
    Secret_RevealTileObj(SecretTile, tile_obj_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Secret_RevealTileObj  bank 4 $8EE0                                         asm:Secret_RevealTileObj
 * Puts a secret's tiles at the tile object's position, removes the object and plays the secret tune.
 *
 * first_tile = Tile_Stairs or Tile_Black. The room flags are not touched (Secret_RevealAndFlagTileObj).
 */
void Secret_RevealTileObj(u8 first_tile /*A*/, u8 tile_obj_index /*X*/)  /* clobbers X */
{
    ReturnToBank4++;
    tile_obj_index = Tile_ChangeTileObjTiles(first_tile, tile_obj_index);
    Obj_DestroyMonster_Bank4(tile_obj_index);
    Sfx_PlaySecretFoundTune();
}

/* ------------------------------------------------------------------------------------------------
 * RockWall_Update  bank 4 $8EEB                                                   asm:RockWall_Update
 * Updates a bombable rock wall ($63): opens a cave mouth when a bomb blast touches it.
 *
 * A bomb in WeaponSlotA or WeaponSlotB in its blast ($18 frames) whose midpoint is nearer than
 * TouchDistance on both axes.
 */
void RockWall_Update(u8 tile_obj_index /*X*/)  /* clobbers X */
{
    if (Secret_IsForOtherQuest())
        return;

    u8 bomb;
    if (ObjState[WeaponSlotA] == BombState_Blast)
        bomb = WeaponSlotA;
    else if (ObjState[WeaponSlotB] == BombState_Blast)
        bomb = WeaponSlotB;
    else
        return;
    WeaponSlot = bomb;

    bool apart = Collision_CheckTileObjWeapon(tile_obj_index, bomb);   /* Z: no touch */
    if (apart)
        return;
    Secret_RevealAndFlagTileObj(Tile_Black, tile_obj_index);          /* the cave mouth */
}

/* ------------------------------------------------------------------------------------------------
 * Tree_Update  bank 4 $8F0E                                                           asm:Tree_Update
 * Updates a burnable tree ($64): turns into stairs when one of Link's fires burns out on it.
 *
 * A standing fire in WeaponSlotA or WeaponSlotB about to go out (timer below FireAboutToGoOut), within
 * TouchDistance; candle and book fire alike.
 */
void Tree_Update(u8 tile_obj_index /*X*/)  /* clobbers X */
{
    if (Secret_IsForOtherQuest())
        return;                     /* inlined here: asm:Secret_RevealAndFlag_Return */

    u8 fire;
    if (ObjState[WeaponSlotA] == FireState_Standing)
        fire = WeaponSlotA;
    else if (ObjState[WeaponSlotB] == FireState_Standing)
        fire = WeaponSlotB;
    else
        return;
    WeaponSlot = fire;

    if (ObjTimer[fire] >= FireAboutToGoOut)
        return;
    bool apart = Collision_CheckTileObjWeapon(tile_obj_index, fire);   /* Z: no touch */
    if (apart)
        return;
    Secret_RevealAndFlagStairsObj(tile_obj_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Secret_RevealAndFlagStairsObj  bank 4 $8F32                       asm:Secret_RevealAndFlagStairsObj
 * Reveals stairs (tile $70) at the tile object's position and flags the room's secret found.
 *
 * Also the stairs the flute reveals in a pond.
 */
void Secret_RevealAndFlagStairsObj(u8 tile_obj_index /*X*/)  /* clobbers X */
{
    Secret_RevealAndFlagTileObj(Tile_Stairs, tile_obj_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Secret_RevealAndFlagTileObj  bank 4 $8F34                           asm:Secret_RevealAndFlagTileObj
 * Second entry: reveals the square starting with tile A, then sets room flag $80 (secret found).
 */
void Secret_RevealAndFlagTileObj(u8 first_tile /*A*/, u8 tile_obj_index /*X*/)  /* clobbers X */
{
    Secret_RevealTileObj(first_tile, tile_obj_index);
    u8 flags_offset;
    u8 flags = RoomFlags_Get(&flags_offset);
    MEM[(u16)(W16(FlagsPtr) + flags_offset)] = flags | RoomFlag_SecretFound;
}

/* ------------------------------------------------------------------------------------------------
 * Collision_CheckTileObjWeapon  bank 4 $8F3F                         asm:Collision_CheckTileObjWeapon
 * Tests whether a weapon object (bomb or fire) touches a tile object.
 *
 * Returns Z: true when the midpoints are TouchDistance or more apart on an axis (no touch).
 */
bool Collision_CheckTileObjWeapon(u8 tile_obj_index /*X*/, u8 weapon_index /*Y*/)  /* returns Z */
{
    WeaponMiddleX = ObjX[weapon_index] + MiddleOffset;
    WeaponMiddleY = ObjY[weapon_index] + MiddleOffset;
    Obj_GetMiddle(tile_obj_index);                  /* the tile object's midpoint in [02], [03] */
    u8 unused_y;
    return !Collision_TestPoints(TouchDistance, &unused_y);   /* it returns "touching" */
}

/* ------------------------------------------------------------------------------------------------
 * Secret_IsForOtherQuest  bank 4 $8F5A                                     asm:Secret_IsForOtherQuest
 * Tests whether the room's secret belongs to the quest that is not being played.
 *
 * Returns true (carry) when it does: the caller then does nothing. Owner 3 would read past
 * Secret_QuestNumbers.
 */
bool Secret_IsForOtherQuest(void)
{
    u8 owner = RoomAttrsF >> SecretOwnerShift;
    if (owner == 0)
        return false;                               /* both quests */
    return Secret_QuestNumbers[owner] != QuestNumbers[CurSaveSlot];
}
