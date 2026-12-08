/* bank4/bubble-keese.c: src/bank4/bubble-keese.asm as pseudo-C.
 *
 * The Bubble (types $2B flashing, $2C, $2D): a wanderer no weapon touches, which blocks or unblocks Link's
 * sword when it touches him. The Keese (types $1B blue, $1C red, $1D black): init, update and the flight
 * states (the states themselves are fairy-flyer-common's). Also a two-frame animate-and-draw helper.
 */
#include "../zelda.h"

/* Bubble types and what their touch does. */
#define FlashingBubble        0x2B   /* blocks the sword for a while */
#define BlueBubble            0x2C   /* gives the sword back (IsSwordBlocked = type - BlueBubble = 0); the red
                                      * one, $2D, blocks it until cured (IsSwordBlocked = 1) */
#define BubbleQSpeed          0x40   /* 1 pixel a frame */
#define BubbleTurnRate        0x40
#define FlashPaletteMask      0x03   /* the flashing Bubble takes palette FrameCounter AND 3 */
#define BubbleFramesPerImage  1      /* the image flips every frame */
#define SwordBlockedTime      0x10   /* 10-frame units: 151 to 160 frames */

/* Keese. */
#define EightWayIndexMask     0x07
#define KeeseMaxSpeedFrac     0xC0   /* 0.75 pixel a frame on each axis */
#define BlueKeeseStartSpeed   0x1F   /* top speed $A1 frames later */
#define RedKeeseStartSpeed    0x7F   /* top speed $41 frames later */
#define WingFrameBit          0x02   /* the wing image changes every 2 pixels flown */

#define ChaseRoll             0xA0   /* Random+1 >= this: chase (96 in 256) */
#define WanderRoll            0x20   /* >= this: wander (128 in 256); below: slow down (32 in 256) */
#define FlightTurns           6      /* the chase and wander states decrement first: 5 turns */

#define TouchedLink   Tmp[0x06]      /* Link_CheckMonsterTouch: nonzero when the monster touched Link */

/* ------------------------------------------------------------------------------------------------
 * Bubble_Init  bank 4 $8415                                                            asm:Bubble_Init
 * Initializes a Bubble (types $2B-$2D): q-speed $40 (1 px/frame), then the walker init.
 */
void Bubble_Init(u8 bubble_index /*X*/)
{
    ObjQSpeedFrac[bubble_index] = BubbleQSpeed;
    Walker_Init(bubble_index);
}

/* ------------------------------------------------------------------------------------------------
 * Keese_InitBlue  bank 4 $841D                                                      asm:Keese_InitBlue
 * Initializes a Blue Keese (type $1B): random 8-way direction, speed $1F, top speed $C0.
 *
 * Also the first step of the red and black Keese's init and of the flying Gleeok head's. FlyerMaxSpeedFrac
 * is one byte for all the flyers of the room.
 */
void Keese_InitBlue(u8 keese_index /*X*/)
{
    ObjDir[keese_index] = Dir_EightWayDirs[Random[keese_index] & EightWayIndexMask];
    Flyer_ResetState(keese_index);           /* state SpeedUp; also clears the invincibility timer */
    FlyerMaxSpeedFrac = KeeseMaxSpeedFrac;
    Flyer_ObjSpeed[keese_index] = BlueKeeseStartSpeed;   /* the speed-up adds 1 a frame */
}

/* ------------------------------------------------------------------------------------------------
 * Keese_InitRedOrBlack  bank 4 $8435                                          asm:Keese_InitRedOrBlack
 * Initializes a Red or Black Keese (types $1C, $1D): as the blue one, but start speed $7F.
 *
 * After a slow-down every Keese restarts below $20, so the colours then fly alike.
 */
void Keese_InitRedOrBlack(u8 keese_index /*X*/)
{
    Keese_InitBlue(keese_index);
    Flyer_ObjSpeed[keese_index] = RedKeeseStartSpeed;
}

/* ------------------------------------------------------------------------------------------------
 * Bubble_Update  bank 4 $843E                                                        asm:Bubble_Update
 * Updates a Bubble: wanders, draws itself, and blocks or unblocks Link's sword when it touches him.
 *
 * No weapon test at all: nothing harms, stuns or shoves it. Its touch harms Link with damage 0 (hurt sound,
 * knockback, invincibility). No touch registers while Link is invincible, stunned or holds the clock.
 */
void Bubble_Update(u8 bubble_index /*X*/)  /* clobbers X */
{
    bubble_index = Wanderer_Update(BubbleTurnRate, bubble_index);

    /* Palette: the flashing one cycles all four, one a frame; the others take 1 ($2C) or 2 ($2D). */
    u8 type = ObjType[bubble_index];
    u8 attributes = type == FlashingBubble ? (FrameCounter & FlashPaletteMask) : type - FlashingBubble;
    Anim_SetSpriteDescriptorAttributes(attributes);
    bubble_index = Obj_AnimateAndDrawCommon(BubbleFramesPerImage, bubble_index);

    Link_CheckMonsterTouch(bubble_index);
    if (TouchedLink == 0)
        return;
    type = ObjType[bubble_index];
    if (type == FlashingBubble)
        SwordBlockedLongTimer = SwordBlockedTime;     /* a new touch reloads it */
    else
        IsSwordBlocked = type - BlueBubble;           /* 0: the sword back; 1: blocked */
}

/* ------------------------------------------------------------------------------------------------
 * Obj_AnimateAndDrawCommon  bank 4 $8476                                  asm:Obj_AnimateAndDrawCommon
 * Advances the object's two-frame animation and draws frame image 0, flipped on its second frame.
 *
 * The caller has set the sprite attributes. Shared by Bubble, Stalfos, Patra and the prison fire.
 */
u8 Obj_AnimateAndDrawCommon(u8 frames_per_image /*A*/, u8 obj_index /*X*/)  /* returns X */
{
    Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor(frames_per_image, obj_index);
    Anim_SetObjHFlipForSpriteDescriptor(obj_index);
    obj_index = Anim_DrawObjectNotMirrored(0, obj_index);     /* frame image 0 */
    return obj_index;
}

/* ------------------------------------------------------------------------------------------------
 * Keese_Update  bank 4 $8481                                                          asm:Keese_Update
 * Updates a Keese (types $1B-$1D): flight state, movement, wing animation, collisions.
 *
 * Frozen in place while the clock is held or an item is being lifted; the collisions still run. The
 * knockback is cancelled every frame, so a Keese is never shoved.
 */
void Keese_Update(u8 keese_index /*X*/)  /* clobbers X */
{
    bool frozen = InvClock != 0 || ItemLiftTimer != 0;
    if (!frozen) {
        Keese_ControlFlight(keese_index);
        Flyer_Move(keese_index);
    }
    Anim_FetchObjPosForSpriteDescriptor(keese_index);
    u8 wing_image = (Flyer_ObjDistTraveled[keese_index] & WingFrameBit) >> 1;
    keese_index = Anim_DrawObjectMirrored(wing_image, keese_index);
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&keese_index, &unused_y);
    Shove_Reset(keese_index);
}

/* ------------------------------------------------------------------------------------------------
 * Keese_ControlFlight  bank 4 $84A1                                            asm:Keese_ControlFlight
 * Runs the Keese's current flight state handler.
 */
void Keese_ControlFlight(u8 keese_index /*X*/)
{
    switch (TableJump(Flyer_ObjFlyingState[keese_index], Keese_ControlFlight_JumpTable)) {
    case FlyerState_SpeedUp:  Flyer_State0SpeedUp(keese_index);    break;  /* +1 a frame to top speed, then Decide */
    case FlyerState_Decide:   Flyer_KeeseDecideState(keese_index); break;
    case FlyerState_Chase:    Flyer_State2Chase(keese_index);      break;  /* toward the chase target every $10 frames */
    case FlyerState_Wander:   Flyer_State3Wander(keese_index);     break;  /* at random every $10 frames */
    case FlyerState_SlowDown: Flyer_State4SlowDown(keese_index);   break;  /* -1 a frame to below $20, then Delay */
    case FlyerState_Delay:    Flyer_State5Delay(keese_index);      break;  /* ObjTimer ($40-$7F frames), then SpeedUp */
    /* No default: a Keese's state is never above FlyerState_Delay. */
    }
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_KeeseDecideState  bank 4 $84B3                                      asm:Flyer_KeeseDecideState
 * Keese flight state 1: picks the next state from Random+1,X and loads 6 turns.
 */
void Flyer_KeeseDecideState(u8 keese_index /*X*/)
{
    u8 roll = Random[keese_index + 1];
    u8 state = roll >= ChaseRoll ? FlyerState_Chase : roll >= WanderRoll ? FlyerState_Wander : FlyerState_SlowDown;
    Flyer_SetStateAndTurns(keese_index, state);   /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_SetStateAndTurns  bank 4 $84C1                                      asm:Flyer_SetStateAndTurns
 * Sets the flying state from Y and the turn counter to 6 (also used by the flying Gleeok head).
 */
void Flyer_SetStateAndTurns(u8 flyer_index /*X*/, u8 flying_state /*Y*/)
{
    Flyer_ObjFlyingState[flyer_index] = flying_state;
    Flyer_ObjTurns[flyer_index] = FlightTurns;
}
