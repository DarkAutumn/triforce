/* bank4/leever.c: asm/bank4/leever.asm as pseudo-C.
 *
 * The Blue Leever (type $0F) and the Red Leever (type $10), and the six-state burrower cycle the Blue
 * Leever shares with the Zora (type $11): 0 under ground (not drawn), 1 and 5 a mound, 2 and 4 half out,
 * 3 fully out. A Leever hurts and can be hit only in state 3; a Zora in states 2-4.
 */
#include "../zelda.h"

#define BlueLeeverTurnRate    0xA0
#define BurrowerStates        6      /* states 0-5, then 0 again */
#define Burrower_Underground  0
#define Burrower_Mound        1
#define Burrower_HalfOut      2
#define Burrower_Out          3
#define Burrower_Sinking      4
#define Burrower_LastMound    5
#define ZoraBackImage         3      /* kept in ObjDir: the Zora's body image, its back when below Link */
#define ZoraFrontImage        2

/* The Red Leever's surfacing. */
#define MaxRedLeeversOut      2
#define BehindLinkRoll        0xC0   /* Random+1 >= this: it surfaces behind Link (1 in 4) */
#define SurfaceDistance       0x28   /* pixels from Link, ahead or behind */
#define SurfaceDistanceBack   0xD8   /* -$28 */
#define SquareRowMask         0xF0   /* Y aligned to a square row: (Y AND $F0) OR $0D */
#define SquareRowY            0x0D
#define TileColumnMask        0xF8
#define TopSurfaceY           0x5D   /* no surfacing above this */
#define WrapDistance          0x30   /* a horizontal distance this big means X wrapped around */
#define FirstAnimTick         1      /* rolls over this frame to the state's reload */
#define SurfaceWaitTime       2      /* RedLeeverLongTimer, 10-frame units: 11-20 frames */
#define RunningTimer          0xFF   /* reloaded every frame it moves: state 3 ends only when blocked */

/* Scratch bytes. */
#define SurfaceOffset   Tmp[0x00]
#define LinkX           Tmp[0x01]   /* then the larger of the two X */
#define LeeverX         Tmp[0x02]   /* then the smaller */
#define MovingDir       Tmp[0x0F]

/* ------------------------------------------------------------------------------------------------
 * Leever_UpdateBlue  bank 4 $8A65                                                asm:Leever_UpdateBlue
 * Updates a Blue Leever (type $0F): walks toward the chase target, then runs the burrower cycle.
 *
 * It moves in all six states, under ground too, at the state's q-speed (0.125 to 0.5 pixel a frame).
 * The clock and a stun stop its walk (Walker_Move) but not its state timers: it still sinks and surfaces.
 */
void Leever_UpdateBlue(u8 leever_index /*X*/)  /* clobbers X */
{
    Wanderer_ObjTurnRate[leever_index] = BlueLeeverTurnRate;
    leever_index = Wanderer_MoveAndTurn(leever_index);
    Burrower_Update(leever_index);           /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Burrower_Update  bank 4 $8A6D                                                    asm:Burrower_Update
 * Runs the six-state burrower cycle of a Blue Leever or Zora, then draws it and checks collisions.
 *
 * When ObjTimer runs out the next state begins, with its q-speed and length from the tables. A new Zora
 * (state 0, timer 0) is a mound on its first update. A Zora leaving its mound keeps its body image in
 * ObjDir (which it does not use as a direction): its back when it is at or below Link's Y, else its front.
 */
u8 Burrower_Update(u8 burrower_index /*X*/)  /* returns X */
{
    if (ObjTimer[burrower_index] == 0) {
        if (ObjType[burrower_index] == Zora && ObjState[burrower_index] == Burrower_Mound)
            ObjDir[burrower_index] = ObjY[burrower_index] >= ObjY[Link_Id] ? ZoraBackImage : ZoraFrontImage;

        /* asm:Burrower_Update@CycleState */
        u8 state = ObjState[burrower_index] + 1;
        if (state >= BurrowerStates)
            state = Burrower_Underground;
        ObjState[burrower_index] = state;
        ObjQSpeedFrac[burrower_index] = Burrower_StateQSpeeds[state];
        ObjTimer[burrower_index] = Burrower_StateTimes[state];
    }
    return Burrower_AnimateDrawAndCheckCollisions(Burrower_StateAnimTimes[ObjState[burrower_index]],
                                                  burrower_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Burrower_AnimateDrawAndCheckCollisions  bank 4 $8AA6        asm:Burrower_AnimateDrawAndCheckCollisions
 * Animates and draws a burrower (Leever or Zora) and checks its collisions in the states where it is out.
 *
 * frame_time = the animation counter's reload. Under ground nothing is drawn. A Leever's image is
 * (state - 1) * 2 + its animation frame; a Zora's the mound images in states 1 and 5 and the body image
 * kept in ObjDir in states 2-4. A Red Leever that starts dying here is no longer counted out.
 */
u8 Burrower_AnimateDrawAndCheckCollisions(u8 frame_time /*A*/, u8 burrower_index /*X*/)  /* returns X */
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(frame_time, burrower_index);
    u8 state = ObjState[burrower_index];
    if (state == Burrower_Underground)
        return burrower_index;

    bool zora = ObjType[burrower_index] == Zora;
    bool zora_body = zora && state >= Burrower_HalfOut && state < Burrower_LastMound;
    /* A Zora's body image is never 0; if it were, the image would be computed from it as from a state. */
    u8 base = zora_body ? ObjDir[burrower_index] : state;
    u8 image = (zora_body && base != 0) ? base : (u8)((u8)(base - 1) << 1) + ObjAnimFrame[burrower_index];
    burrower_index = Anim_DrawObjectMirrored(image, burrower_index);

    state = ObjState[burrower_index];
    bool can_collide = state == Burrower_Out
                       || (ObjType[burrower_index] == Zora && (state == Burrower_HalfOut || state == Burrower_Sinking));
    if (!can_collide)
        return burrower_index;
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&burrower_index, &unused_y);
    if (ObjMetastate[burrower_index] != Metastate_Normal && ObjType[burrower_index] == RedLeever)
        ActiveRedLeeverCount--;
    return burrower_index;
}

/* asm:Leever_UpdateRed, state 0: surfaces SurfaceDistance from Link along his facing (reversed on 1 roll in
 * 4), if the place is low enough, on a walkable tile, and the X did not wrap around. Returns whether it
 * surfaced; *leever_index as the cycle hands it back. */
static bool TrySurface(u8 *leever_index)
{
    u8 leever = *leever_index;
    if (RedLeeverLongTimer != 0 || ActiveRedLeeverCount >= MaxRedLeeversOut)
        return false;

    ObjDir[leever] = ObjDir[Link_Id];        /* ahead of him */
    if (Random[leever + 1] >= BehindLinkRoll)
        Obj_ReverseDirAndMovingDir(leever);  /* behind him */

    if (ObjDir[leever] & (Dir_Down | Dir_Up)) {
        ObjX[leever] = ObjX[Link_Id];
        SurfaceOffset = (ObjDir[leever] & Dir_Up) ? SurfaceDistanceBack : SurfaceDistance;
        u8 y = ((u8)(ObjY[Link_Id] + SurfaceOffset) & SquareRowMask) | SquareRowY;
        ObjY[leever] = y;
        if (y < TopSurfaceY)
            return false;
    } else {
        /* asm:Leever_UpdateRed@PlaceHorizontally: Link's Y, not aligned. */
        ObjY[leever] = ObjY[Link_Id];
        if (ObjY[Link_Id] < TopSurfaceY)
            return false;
        SurfaceOffset = (ObjDir[leever] & Dir_Left) ? SurfaceDistanceBack : SurfaceDistance;
        LinkX = ObjX[Link_Id];
        u8 x = (u8)(LinkX + SurfaceOffset) & TileColumnMask;
        ObjX[leever] = x;
        LeeverX = x;
        if (x >= LinkX) {                    /* order them: LinkX the larger */
            LeeverX = LinkX;
            LinkX = x;
        }
        if ((u8)(LinkX - LeeverX) >= WrapDistance)
            return false;
    }

    /* asm:Leever_UpdateRed@CheckSafeToSpawn */
    if (Tile_GetUnderObj(leever) >= RoomFirstUnwalkableTile)
        return false;
    ActiveRedLeeverCount++;
    ObjAnimCounter[leever] = FirstAnimTick;
    RedLeeverLongTimer = SurfaceWaitTime;
    /* State 1, drawn once here and once more below this frame. */
    leever = Leever_CycleRedStateAndDraw(leever);
    Obj_ReverseDirAndMovingDir(leever);      /* it faces back toward where Link is */
    *leever_index = leever;
    return true;
}

/* ------------------------------------------------------------------------------------------------
 * Leever_UpdateRed  bank 4 $8B09                                                  asm:Leever_UpdateRed
 * Updates a Red Leever (type $10): surfaces near Link, runs in a straight line, sinks when blocked.
 *
 * State 0 (under ground): waits for RedLeeverLongTimer 0 and fewer than 2 out, then surfaces (TrySurface),
 * retrying every frame. States 1, 2: emerging, $10 + 8 frames. State 3: runs at 0.5 pixel a frame until an
 * unwalkable tile or the room bound is ahead; shoving, a stun and the clock hold it there. States 4, 5:
 * sinking, 8 + $10 frames. Only state 3 tests the clock and the stun.
 */
void Leever_UpdateRed(u8 leever_index /*X*/)  /* clobbers X */
{
    if (ObjState[leever_index] == Burrower_Underground && !TrySurface(&leever_index))
        return;

    /* asm:Leever_UpdateRed@CheckOtherStates */
    if (ObjState[leever_index] == Burrower_Out) {
        if (ObjShoveDir[leever_index] != Dir_None) {
            Shove_Update(leever_index);
            Leever_AnimateRedAndCheckCollisions(leever_index);
            return;
        }
        bool frozen = InvClock != 0 || ObjStunTimer[leever_index] != 0;
        if (frozen) {
            Leever_AnimateRedAndCheckCollisions(leever_index);   /* the state does not advance */
            return;
        }
        MovingDir = ObjDir[leever_index];
        if (Tile_GetAheadOfObj(leever_index) >= RoomFirstUnwalkableTile
            || Room_BoundDir(leever_index) == Dir_None) {
            Leever_CycleRedStateAndDraw(leever_index);        /* blocked: sinking */
            return;
        }
        Obj_MoveByQSpeed(leever_index);
        if ((ObjGridOffset[leever_index] & GridOffsetFineMask) == 0)
            ObjGridOffset[leever_index] = 0;  /* a whole square crossed */
        ObjTimer[leever_index] = RunningTimer;
    }

    /* asm:Leever_UpdateRed@AnimateIfTime */
    if (ObjTimer[leever_index] != 0) {
        Leever_AnimateRedAndCheckCollisions(leever_index);
        return;
    }
    Leever_CycleRedStateAndDraw(leever_index);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Leever_CycleRedStateAndDraw  bank 4 $8BDA                            asm:Leever_CycleRedStateAndDraw
 * Advances a Red Leever to its next state (5 wraps to 0 and frees its place), then draws it.
 */
u8 Leever_CycleRedStateAndDraw(u8 leever_index /*X*/)  /* returns X */
{
    u8 state = ObjState[leever_index] + 1;
    if (state >= BurrowerStates) {
        ActiveRedLeeverCount--;
        state = Burrower_Underground;
    }
    ObjState[leever_index] = state;
    ObjQSpeedFrac[leever_index] = Leever_RedStateQSpeeds[state];
    ObjTimer[leever_index] = Leever_RedStateTimes[state];
    return Leever_AnimateRedAndCheckCollisions(leever_index);     /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Leever_AnimateRedAndCheckCollisions  bank 4 $8BF6              asm:Leever_AnimateRedAndCheckCollisions
 * Animates and draws a Red Leever with its state's animation time; collisions only in state 3.
 *
 * An RTS follows the jump, unreachable.
 */
u8 Leever_AnimateRedAndCheckCollisions(u8 leever_index /*X*/)  /* returns X */
{
    return Burrower_AnimateDrawAndCheckCollisions(Leever_RedStateAnimTimes[ObjState[leever_index]], leever_index);
}
