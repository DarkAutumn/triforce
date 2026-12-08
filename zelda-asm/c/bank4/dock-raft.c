/* bank4/dock-raft.c: src/bank4/dock-raft.asm as pseudo-C.
 *
 * The dock (tile object type $61) of overworld rooms $3F and $55: with the raft, Link standing exactly on
 * the dock rides up to the top screen edge and into the room above; standing exactly at the top edge
 * above it, he rides down to the dock. Both move 1 pixel a frame; Link is halted for the whole ride.
 */
#include "../zelda.h"

#define DockState_Idle        0
#define DockState_RidingDown  1
#define DockState_RidingUp    2

#define DockRoom55            0x55    /* its dock is at X $80; the other dock room ($3F) at $60 */
#define DockXRoom55           0x80
#define DockXOtherRoom        0x60
#define TopEdgeY              0x3D    /* Link's Y at the top screen edge: ride down, or the end of the ride up */
#define DockY                 0x7D    /* Link's Y on the dock: ride up */
#define RideDownEndY          0x7F    /* 2 pixels past DockY, so the ride up does not start again */
#define RideDownEndGridOffset 0x02    /* $7F - $7D */
#define RaftBelowLink         0x06
#define RaftAttributes        0x00    /* in front of the background, sprite palette 0 */
#define RaftItemSlot          0x09    /* the raft's item sprites */

/* ------------------------------------------------------------------------------------------------
 * Dock_Update  bank 4 $8F76                                                            asm:Dock_Update
 * Updates the dock (type $61): starts a raft ride when Link stands on it, then carries him 1 px/frame.
 *
 * Without the raft nothing happens. The start test is exact on both coordinates. Up takes 64 frames and
 * ends by leaving the room through the top; down takes 66 frames and ends at Y $7F. The raft is drawn
 * only during a ride, 6 pixels below Link.
 */
void Dock_Update(u8 dock_index /*X*/)  /* clobbers X */
{
    if (InvRaft == 0)
        return;

    u8 state = ObjState[dock_index];
    if (state == DockState_Idle) {
        u8 dock_x = RoomId == DockRoom55 ? DockXRoom55 : DockXOtherRoom;
        if (ObjX[Link_Id] != dock_x)
            return;
        ObjX[dock_index] = dock_x;           /* the raft's X */

        u8 link_y = ObjY[Link_Id];
        if (link_y == TopEdgeY)
            state = DockState_RidingDown;
        else if (link_y == DockY)
            state = DockState_RidingUp;
        else
            return;
        ObjState[dock_index] = state;
        ObjY[dock_index] = link_y + RaftBelowLink;

        Sfx_PlaySecretFoundTune();
        ObjState[Link_Id] = LinkState_Halted;
        ObjDir[Link_Id] = Dock_RaftLinkDirs[state - 1];    /* down, or up */
        return;
    }

    /* asm:Dock_Update@HandleOtherStates */
    bool ride_ends = false;
    if (state == DockState_RidingDown) {
        ObjY[dock_index]++;
        ObjY[Link_Id]++;
        if (ObjY[Link_Id] == RideDownEndY) {
            ObjGridOffset[Link_Id] = RideDownEndGridOffset;
            ride_ends = true;
        }
    } else {                                 /* riding up */
        ObjY[dock_index]--;
        ObjY[Link_Id]--;
        if (ObjY[Link_Id] == TopEdgeY) {
            /* Leave the room through the top (mode 6, Link's state cleared); Link still faces up. */
            Mode5Play_GoToNextMode();
            ride_ends = true;
        }
    }
    if (ride_ends) {
        ObjState[Link_Id] = 0;               /* released */
        ObjState[dock_index] = DockState_Idle;
    }

    /* asm:Dock_Update@Draw */
    Link_EndMoveAndAnimate_ReturnToBank4();  /* Link at his new position */
    /* For its outputs [00], [01] = the raft's place (it also counts the dock's ObjAnimCounter down). */
    Anim_AnimateObjWalking(dock_index);
    Anim_WriteStaticItemSpritesWithAttributes(RaftAttributes, dock_index, RaftItemSlot);
}
