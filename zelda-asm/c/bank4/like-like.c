/* bank4/like-like.c: src/bank4/like-like.asm as pseudo-C.
 *
 * The Like-Like (type $17): wanders toward Link; the frame its touch harms him, the collision code starts
 * its capture timer, and it then holds him (his direction input is discarded) and eats the magic shield.
 * Nothing pauses the hold: neither the stun timer nor the clock is tested while holding.
 */
#include "../zelda.h"

#define WandererTurnRate      0x80
#define LikeLikeAnimFrameMask 0x03   /* 4 animation frames while walking, 0-3 */
#define WalkFramesPerImage    8
#define CaptureFramesPerImage 4      /* while holding: every 4 frames up to the last image */
#define CaptureLastImageBefore 2     /* the image advances while ObjAnimFrame <= this */
#define CaptureTimeToEatShield 0x60  /* 95 frames after the capture frame (the timer is 1 then) */
#define CaptureTimeShieldEaten 0xC0  /* held there: the shield is zeroed again every frame */

/* ------------------------------------------------------------------------------------------------
 * LikeLike_Update  bank 4 $9CC9                                                    asm:LikeLike_Update
 * Updates a Like-Like: wanders toward Link; once it touches him, holds him and eats the magic shield.
 *
 * IsLinkParalyzed is incremented, not set, but only goes 0 -> 1: a held Link cannot be touched again.
 * It is cleared when the holding Like-Like dies. No shield refund.
 */
void LikeLike_Update(u8 likelike_index /*X*/)  /* clobbers X */
{
    if (ObjCaptureTimer[likelike_index] == 0) {
        likelike_index = Wanderer_Update(WandererTurnRate, likelike_index);

        /* 4 animation frames, 8 frames each. */
        if (--ObjAnimCounter[likelike_index] == 0) {
            ObjAnimCounter[likelike_index] = WalkFramesPerImage;
            ObjAnimFrame[likelike_index] = (ObjAnimFrame[likelike_index] + 1) & LikeLikeAnimFrameMask;
        }
        Anim_FetchObjPosForSpriteDescriptor(likelike_index);
        likelike_index = Anim_DrawObjectMirrored(ObjAnimFrame[likelike_index], likelike_index);

        /* The collision code starts the capture timer of a Like-Like whose touch harmed Link. */
        u8 unused_y = Unused;                /* Y is only handed back */
        Collision_CheckMonsterVsWeaponsAndLink(&likelike_index, &unused_y);
        if (ObjCaptureTimer[likelike_index] == 0)
            return;

        /* Link was just captured: onto him exactly; cancel his knockback, clear his timer and metastate
         * (his invincibility timer from the touch keeps running). */
        ObjX[likelike_index] = ObjX[Link_Id];
        ObjY[likelike_index] = ObjY[Link_Id];
        ObjTimer[Link_Id] = 0;
        ObjMetastate[Link_Id] = Metastate_Normal;
        ObjShoveDir[Link_Id] = Dir_None;
        ObjShoveDistance[Link_Id] = 0;
        ObjAnimFrame[likelike_index] = 0;
        ObjAnimCounter[likelike_index] = CaptureFramesPerImage;
        IsLinkParalyzed++;                   /* Link's direction input is discarded while nonzero */
        return;
    }

    /* asm:LikeLike_Update@HandleCaptured: holding Link. The image advances every 4 frames up to 3. */
    if (ObjAnimFrame[likelike_index] <= CaptureLastImageBefore) {
        if (--ObjAnimCounter[likelike_index] == 0) {
            ObjAnimCounter[likelike_index] = CaptureFramesPerImage;
            ObjAnimFrame[likelike_index]++;
        }
    }

    ObjCaptureTimer[likelike_index]++;
    if (ObjCaptureTimer[likelike_index] >= CaptureTimeToEatShield) {
        InvMagicShield = 0;                  /* the small shield remains */
        ObjCaptureTimer[likelike_index] = CaptureTimeShieldEaten;
    }

    /* Drawn in the two sprites kept for drawing over Link. */
    Anim_FetchObjPosForSpriteDescriptor(likelike_index);
    likelike_index = Sprite_DrawObjMirroredOverLink(ObjAnimFrame[likelike_index], likelike_index);

    /* Link's weapons can hit it; Link himself cannot be touched while held. */
    u8 unused_y = Unused;
    Collision_CheckMonsterVsWeaponsAndLink(&likelike_index, &unused_y);
    if (ObjMetastate[likelike_index] == Metastate_Normal)
        return;

    /* Dying: free Link and hide the two sprites that covered him. */
    IsLinkParalyzed = 0;
    Sprite_HideOverLink();
}
