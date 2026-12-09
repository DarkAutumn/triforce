/* bank4/ganon.c: asm/bank4/ganon.asm as pseudo-C.
 *
 * Ganon (type $3E). The entry scene: Link, halted, holds up a Triforce piece in the dark, then the room
 * fades to light and he holds it there for $C0 frames. The fight: blue (ObjState 0) Ganon is invisible
 * and moves like a teleporting Blue Wizzrobe, shooting; a sword hit shows him for $40 frames; when his
 * HP runs out he turns brown (ObjState counts $FF down) and only the silver arrow kills him. The death:
 * the body flashes, then ashes and a burst, then the room item appears at the ashes.
 *
 * Ganon_ScenePhase is one byte for the room. Collisions are tested every fight frame, also while Ganon
 * is not drawn.
 */
#include "../zelda.h"

#define ScenePhase_LiftInDark   0
#define ScenePhase_LiftInLight  1
#define ScenePhase_Fight        2

#define Item_TriforcePiece      0x1B   /* held up by Link during the scene */
#define Song_Ganon              0x02   /* SongRequest */
#define Song_LastLevel          0x20
#define FadeCycle_DarkToLight   0xC0   /* the fade's first value */
#define FadeStepMask            0x0F
#define FadeStepDone            4
#define LightSceneTime          0xC0   /* Link's ObjTimer for the scene in the light */

#define GanonState_Blue         0      /* nonzero: brown, counting down */
#define GanonHitShowTime        1      /* the timer's last value: he jumps to a start spot */
#define GanonStartY             0xA0
#define GanonAnimFrames         6      /* body frames 0-5, stepped every frame while unseen */
#define WizzrobePassThrough     1      /* ObjRemDistance nonzero: the wizzrobe code passes through blocks */
#define ShootIntervalMask       0x3F   /* a fireball when FrameCounter AND this = 0 */
#define BrownSteadyState        0x30   /* below this the brown body is drawn on odd frames only */

/* The death count, +1 a frame from 1. */
#define DyingCountMax           0xFF   /* it stops there */
#define DyingAshesCount         0x50   /* the body until this, then ashes and burst */
#define DyingItemCount          0xA0   /* the burst until this; then the room item */
#define AshesOffsetX            0x07   /* + the carry the palette routine leaves set: 8 */
#define AshesOffsetY            0x08

/* ------------------------------------------------------------------------------------------------
 * Ganon_Update  bank 4 $AC7D                                                          asm:Ganon_Update
 * Updates Ganon: runs the handler of the current scene phase (Ganon_ScenePhase).
 */
void Ganon_Update(u8 ganon_index /*X*/)  /* clobbers X */
{
    switch (TableJump(Ganon_ScenePhase, Ganon_Update_JumpTable)) {
    case ScenePhase_LiftInDark:  Ganon_ScenePhase0_LiftInDark(ganon_index);  break;
    case ScenePhase_LiftInLight: Ganon_ScenePhase1_LiftInLight(ganon_index); break;
    case ScenePhase_Fight:       Ganon_ScenePhase2_Fight(ganon_index);       break;
    /* No default: the phase is 0-2. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_ScenePhase0_LiftInDark  bank 4 $AC89                          asm:Ganon_ScenePhase0_LiftInDark
 * Scene phase 0: Link holds up a Triforce piece in the dark; then the room fades to light.
 *
 * Link's timer ($40 from Ganon_Init) runs first, with Ganon not drawn; then the candle code fades the room
 * (its brightening flag cleared: the fade is driven from here) and Ganon is drawn in pose 0.
 */
void Ganon_ScenePhase0_LiftInDark(u8 ganon_index /*X*/)  /* clobbers X */
{
    ItemTypeToLift = Item_TriforcePiece;

    u8 link_timer = ObjTimer[Link_Id];
    if (link_timer != 0) {
        if (link_timer == 1)
            SampleRequest = Sample_BossCry;  /* the cry on the dark's last frame */
        return;
    }

    Candle_UpdateRoomLight();                /* X saved around it */
    IsRoomBrightening = 0;
    if (FadeCycle == FadeCycle_DarkToLight)
        SongRequest = Song_Ganon;            /* while the fade is at its first value */
    if ((FadeCycle & FadeStepMask) == FadeStepDone) {
        ObjTimer[Link_Id] = LightSceneTime;
        Ganon_ScenePhase++;
    }
    Ganon_DrawBodyFrame0(ganon_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_ScenePhase1_LiftInLight  bank 4 $ACC6                        asm:Ganon_ScenePhase1_LiftInLight
 * Scene phase 1: Link holds up the Triforce piece in the lit room until his timer ($C0) runs out.
 *
 * Then Link has control back, the lift ends, the level 9 song starts, and the fight begins.
 */
void Ganon_ScenePhase1_LiftInLight(u8 ganon_index /*X*/)  /* clobbers X */
{
    ItemTypeToLift = Item_TriforcePiece;
    if (ObjTimer[Link_Id] == 0) {
        ObjState[Link_Id] = 0;
        ItemTypeToLift = 0;
        SongRequest = Song_LastLevel;
        Ganon_ScenePhase++;
    }
    Ganon_DrawBodyFrame0(ganon_index);       /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_DrawBodyFrame0  bank 4 $ACDC                                          asm:Ganon_DrawBodyFrame0
 * Draws Ganon with animation frame 0 (the pose used during the entry scene).
 */
void Ganon_DrawBodyFrame0(u8 ganon_index /*X*/)  /* clobbers X */
{
    Ganon_ObjAnimationFrame[ganon_index] = 0;
    Ganon_DrawBody(ganon_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_ScenePhase2_Fight  bank 4 $ACE4                                    asm:Ganon_ScenePhase2_Fight
 * Scene phase 2, the fight: collisions, then the blue (state 0) or brown state, or the death.
 *
 * Blue: timer 0, unseen, moving and shooting; timer above 1, drawn, standing still (a sword hit set it to
 * $40); timer 1, put at a start spot and not drawn.
 */
void Ganon_ScenePhase2_Fight(u8 ganon_index /*X*/)  /* clobbers X */
{
    if (Ganon_ObjDyingCount[ganon_index] != 0) {
        Ganon_UpdateDying(ganon_index);
        return;
    }
    ganon_index = Ganon_CheckCollisions(ganon_index);
    Sample_PlayBossHitCryIfHit(ganon_index);

    if (ObjState[ganon_index] != GanonState_Blue) {
        Ganon_UpdateBrownState(ganon_index);
        return;
    }
    u8 timer = ObjTimer[ganon_index];
    if (timer == 0) {
        Ganon_MoveAndShoot(ganon_index);
        return;
    }
    if (timer != GanonHitShowTime) {
        Ganon_DrawBodyAndReturn(ganon_index);
        return;
    }
    Ganon_RandomizeLocation(ganon_index);    /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_RandomizeLocation  bank 4 $ACFB                                    asm:Ganon_RandomizeLocation
 * Puts Ganon at Y = $A0 and X = $30 (FrameCounter even) or $B0 (FrameCounter odd).
 */
void Ganon_RandomizeLocation(u8 ganon_index /*X*/)
{
    ObjY[ganon_index] = GanonStartY;
    ObjX[ganon_index] = Ganon_StartXs[FrameCounter & 1];
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_MoveAndShoot  bank 4 $AD0A                                              asm:Ganon_MoveAndShoot
 * Blue Ganon, not visible: steps his animation frame, moves 1 pixel, shoots every $40 frames.
 *
 * The frame steps every frame, so the pose shown when he is hit varies. He moves as a teleporting Blue
 * Wizzrobe: through blocks and water, turning toward Link every $40 calls, 1 pixel a call. The fireball
 * needs a free monster slot.
 */
void Ganon_MoveAndShoot(u8 ganon_index /*X*/)  /* clobbers X */
{
    if (++Ganon_ObjAnimationFrame[ganon_index] == GanonAnimFrames)
        Ganon_ObjAnimationFrame[ganon_index] = 0;

    ObjRemDistance[ganon_index] = WizzrobePassThrough;
    Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile(ganon_index);

    if ((FrameCounter & ShootIntervalMask) != 0)
        return;
    u8 fireball_index;
    Fireball_Shoot(BossFireball, &ganon_index, &fireball_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_UpdateBrownState  bank 4 $AD2F                                      asm:Ganon_UpdateBrownState
 * Brown Ganon: counts ObjState down every other frame; at 0 he turns blue at a new start spot.
 *
 * About 510 frames from $FF to 0; he neither moves nor shoots, and flickers before turning blue. His HP
 * is back at $F0 from the moment he turned brown: a missed silver arrow means the whole sword phase again.
 */
void Ganon_UpdateBrownState(u8 ganon_index /*X*/)  /* clobbers X */
{
    bool odd_frame = FrameCounter & 1;
    if (odd_frame && --ObjState[ganon_index] == GanonState_Blue) {
        Ganon_RandomizeLocation(ganon_index);
        Ganon_AppendPaletteRowTransferRecord_Blue();     /* not drawn this frame */
        return;
    }
    if (ObjState[ganon_index] >= BrownSteadyState || odd_frame)
        Ganon_DrawBodyAndReturn(ganon_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_DrawBodyAndReturn  bank 4 $AD49                                    asm:Ganon_DrawBodyAndReturn
 * Draws Ganon's body and returns; shared by the blue, brown and dying code.
 */
void Ganon_DrawBodyAndReturn(u8 ganon_index /*X*/)  /* clobbers X */
{
    Ganon_DrawBody(ganon_index);
}

/* ------------------------------------------------------------------------------------------------
 * Ganon_UpdateDying  bank 4 $AD4D                                                asm:Ganon_UpdateDying
 * Ganon's death: counts Ganon_ObjDyingCount up each frame; body, then ashes and burst, then the item.
 *
 * The count starts at 1 (the silver arrow). Below $50 the body flashes: the arrow set his invincibility
 * timer to $28, so it runs through all those frames and the sprite writer puts its low bits in the
 * palette. $50-$9F ashes and burst; from $A0 the ashes alone. Ganon's object is never destroyed.
 */
void Ganon_UpdateDying(u8 ganon_index /*X*/)  /* clobbers X */
{
    u8 count = ++Ganon_ObjDyingCount[ganon_index];
    if (count == 0)
        Ganon_ObjDyingCount[ganon_index] = count = DyingCountMax;

    if (count < DyingAshesCount) {
        Ganon_DrawBodyAndReturn(ganon_index);
        return;
    }
    if (count == DyingAshesCount) {
        /* The ashes' and the room item's palette. The object moves to the ashes: there is no CLC, the
         * palette routine leaves the carry set, so X gains 8; that sum's carry (clear unless X wraps)
         * goes into Y's. */
        bool carry = Ganon_AppendPaletteRowTransferRecord_Triforce(&ganon_index);
        u16 x = ObjX[ganon_index] + AshesOffsetX + carry;
        ObjX[ganon_index] = (u8)x;
        carry = x > 0xFF;
        ObjY[ganon_index] += AshesOffsetY + carry;
        Ganon_SetUpBurstRays(ganon_index);
        Sample_PlayBossDeathCry();
        SongRequest = Song_Ganon;
    }

    /* asm:Ganon_UpdateDying@HandleAshes */
    ganon_index = Ganon_DrawAshes(ganon_index);
    count = Ganon_ObjDyingCount[ganon_index];
    if (count < DyingItemCount) {
        Ganon_DrawBurst(ganon_index);        /* the clouds and rays */
        return;
    }
    if (count != DyingItemCount)
        return;

    /* The room item appears (unless taken before) at the ashes, and Ganon counts as one kill. */
    Ganon_ActivateRoomItem();
    ObjX[RoomItem_Id] = ObjX[ganon_index];
    ObjY[RoomItem_Id] = ObjY[ganon_index];
    RoomKillCount++;
}
