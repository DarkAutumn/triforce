/* bank4/zora-ow-inits.c: asm/bank4/zora-ow-inits.asm as pseudo-C.
 *
 * The Zora: made on a random water square of an overworld room that has one, it surfaces, shoots one
 * fireball, dives and is made again elsewhere. Then the init routines of the Tektite, the Boulder and its
 * spawner, the Leever, the Octorok, the Ghini, the Peahat (and the flyers' common tail) and the pond fairy.
 */
#include "../zelda.h"

/* Zora_TrySpawn. */
#define RoomAttrA_Zora        0x08    /* LevelBlockAttrsA: a Zora lives in this overworld room */
#define ZoraCandidates        0x0D    /* random bytes tried per frame, from Random+$0D down to Random+1 */
#define CandidateXMask        0xF0    /* the high nibble is the X */
#define CandidateYShift       4       /* the low nibble * $10 is the Y */
#define ZoraMaxX              0xF0    /* the outer columns, 0 and $F0, are refused */
#define ZoraMinY              0x50
#define ZoraEndY              0xE0
#define SquareRowY            0x0D    /* a monster's Y on a square row */
#define Tile_FirstWater       0x8D    /* water tiles $8D-$98 under the square's lower left */
#define Tile_EndWater         0x99

/* Zora_Update: the fireball on the third frame of state 3, which starts with timer $FF. */
#define ZoraState_Surfaced    3
#define ZoraShootTimer        0xFD
#define ZoraAfterShotTime     0x20
#define ZoraState_Dived       0

/* The inits. */
#define TektiteStartDirMask   0x03
#define TektiteDelayShift     2       /* first delay: the direction * 4 */
#define SlowQSpeed            0x20    /* 0.5 pixels a frame */
#define FastOctorokQSpeed     0x30    /* 0.75; its update later stores $40 */
#define SpawnCloudTimeShift   4       /* timer: (slot + 1) * $10 */
#define WalkerAnimTime        6
#define LeeverLongWait        5       /* RedLeeverLongTimer: 41-50 frames */
#define FlyerTopSpeed         0xA0
#define FlyerStartSpeed       0x1F
#define PondFairyX            0x78
#define PondFairyY            0x7D
#define Tune_PersonAppears    0x08    /* Tune1Request */

#define CandidatesLeft  Tmp[0x0D]

/* ------------------------------------------------------------------------------------------------
 * Zora_TrySpawn  bank 4 $86E0                                                       asm:Zora_TrySpawn
 * Creates the room's Zora (type $11) on a random water tile when the room allows one and none exists.
 *
 * Called once a frame in the overworld (modes $B and $C too). One Zora at a time, in the highest free
 * slot. Up to 13 candidate squares a frame, one random byte each: high nibble X ($10-$E0), low nibble
 * * $10 the row ($50-$D0); its lower left tile must be water as Tile_GetUnderObj reports it ($8D and $91
 * are reported as $26 and never qualify). The first byte read lies one past the Random array and is 0.
 * Its init gives it full HP on the next frame.
 */
void Zora_TrySpawn(void)  /* clobbers X */
{
    if ((LevelBlockAttrsA[RoomId] & RoomAttrA_Zora) == 0)
        return;
    if (IsZoraActive)
        return;                 /* also once one was killed here, until the room is entered again */
    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return;

    CandidatesLeft = ZoraCandidates;
    u8 zora_index = EmptyMonsterSlot;
    do {
        u8 roll = Random[CandidatesLeft];
        u8 x = roll & CandidateXMask;
        ObjX[zora_index] = x;
        if (x == 0 || x == ZoraMaxX)
            continue;
        u8 y = (u8)(roll << CandidateYShift);
        if (y < ZoraMinY || y >= ZoraEndY)
            continue;
        ObjY[zora_index] = y | SquareRowY;
        u8 tile = Tile_GetUnderObj(zora_index);
        if (tile < Tile_FirstWater || tile >= Tile_EndWater)
            continue;

        IsZoraActive++;
        Obj_SetTypeAndClear(Zora, zora_index);      /* state 0, timer 0, uninitialized */
        return;
    } while (--CandidatesLeft != 0);                /* Random+0 is never used */
}

/* ------------------------------------------------------------------------------------------------
 * Boulder_InitSpawner  bank 4 $8737                                           asm:Boulder_InitSpawner
 * Init of the boulder spawner (type $1F): zeroes the boulder count, then inits like a Boulder.
 */
void Boulder_InitSpawner(u8 obj_index /*X*/)
{
    ActiveBoulderCount = 0;
    Boulder_Init(obj_index);                /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Boulder_Init  bank 4 $873C                                                         asm:Boulder_Init
 * Init of a Boulder (type $20): no spawn cloud, then a random direction and delay as for a Tektite.
 */
void Boulder_Init(u8 obj_index /*X*/)
{
    Obj_ResetMetastateAndTimer(obj_index);  /* no spawn cloud */
    Tektite_Init(obj_index);                /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Tektite_Init  bank 4 $873F                                                         asm:Tektite_Init
 * Init of a Tektite (types $0D, $0E): random starting direction and a first delay of 4-$28 frames.
 *
 * The metastate is left alone: a Tektite keeps its spawn cloud and the delay is the cloud's first step.
 */
void Tektite_Init(u8 obj_index /*X*/)
{
    u8 dir = Tektite_StartDirs[Random[obj_index + 1] & TektiteStartDirMask];
    ObjDir[obj_index] = dir;
    ObjTimer[obj_index] = dir << TektiteDelayShift;
}

/* ------------------------------------------------------------------------------------------------
 * Leever_Init  bank 4 $874E                                                           asm:Leever_Init
 * Init of a Leever (types $0F blue, $10 red): no spawn cloud; then as a slow Octorok.
 *
 * Every Leever sets RedLeeverLongTimer, blue ones too; red Leevers do not surface before it runs out.
 */
void Leever_Init(u8 obj_index /*X*/)  /* clobbers X */
{
    RedLeeverLongTimer = LeeverLongWait;
    Obj_ResetMetastateAndTimer(obj_index);
    Octorok_InitSlowOrGhini(obj_index);     /* falls in */
}

/* The common body of the walker inits, asm:Octorok_InitFast at its unnamed label: the q-speed; a timer
 * of (slot + 1) * $10 frames, the spawn cloud's first step ($20 in slot 1 up to $C0 in slot $0B), or a
 * Leever's wait; state 0; the first animation frame; a facing chosen by Walker_Init. */
static void InitWalker(u8 obj_index, u8 qspeed)
{
    ObjQSpeedFrac[obj_index] = qspeed;
    ObjTimer[obj_index] = (u8)((obj_index + 1) << SpawnCloudTimeShift);
    ObjAnimFrame[obj_index] = Obj_ResetState(obj_index);    /* returns 0 */
    ObjAnimCounter[obj_index] = WalkerAnimTime;
    Walker_Init(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Octorok_InitSlowOrGhini  bank 4 $8755                                   asm:Octorok_InitSlowOrGhini
 * Init of a slow Octorok (types $07, $09) or a Ghini (type $21): q-speed $20 (0.5 pixels a frame).
 */
void Octorok_InitSlowOrGhini(u8 obj_index /*X*/)  /* clobbers X */
{
    InitWalker(obj_index, SlowQSpeed);
}

/* ------------------------------------------------------------------------------------------------
 * Octorok_InitFast  bank 4 $8759                                                 asm:Octorok_InitFast
 * Init of a fast Octorok (types $08, $0A): q-speed $30; its tail sets timer, state and facing.
 */
void Octorok_InitFast(u8 obj_index /*X*/)  /* clobbers X */
{
    InitWalker(obj_index, FastOctorokQSpeed);
}

/* ------------------------------------------------------------------------------------------------
 * Peahat_Init  bank 4 $8775                                                           asm:Peahat_Init
 * Init of a Peahat (type $1A): no spawn cloud, facing up, flyer state reset, slow start.
 */
void Peahat_Init(u8 obj_index /*X*/)
{
    Obj_ResetMetastateAndTimer(obj_index);
    ObjDir[obj_index] = Dir_Up;
    Flyer_FinishInit(obj_index);            /* falls in */
}

/* ------------------------------------------------------------------------------------------------
 * Flyer_FinishInit  bank 4 $877C                                                 asm:Flyer_FinishInit
 * Finishes a flyer's init: clears its flight fields, top speed $A0, starting speed $1F.
 *
 * FlyerMaxSpeedFrac is one byte for the whole room. Also the end of the flying Ghini's init.
 */
void Flyer_FinishInit(u8 obj_index /*X*/)
{
    Flyer_ResetState(obj_index);
    FlyerMaxSpeedFrac = FlyerTopSpeed;
    Flyer_ObjSpeed[obj_index] = FlyerStartSpeed;
}

/* ------------------------------------------------------------------------------------------------
 * PondFairy_Init  bank 4 $878A                                                     asm:PondFairy_Init
 * Init of the pond fairy (type $2F): requests square-1 tune $08 and places it at ($78, $7D).
 *
 * The metastate is not reset: the fairy appears from a spawn cloud.
 */
void PondFairy_Init(u8 obj_index /*X*/)
{
    Tune1Request = Tune_PersonAppears;
    ObjX[obj_index] = PondFairyX;
    ObjY[obj_index] = PondFairyY;
}

/* ------------------------------------------------------------------------------------------------
 * Zora_Update  bank 4 $8798                                                           asm:Zora_Update
 * Updates the Zora: runs the burrower state cycle, shoots one fireball per surfacing, removes it on dive.
 *
 * zora_index = object slot. With the clock nothing runs at all. The cycle is the blue Leever's
 * (Burrower_Update): mound, surfaced (hittable and harmful), mound; 193 frames. One fireball on the
 * third frame of state 3, which is then cut to ZoraAfterShotTime frames. Back in state 0 it has dived:
 * the object goes and Zora_TrySpawn makes a new one (with full HP) later in the same frame. A killed Zora
 * never comes back here, so IsZoraActive stays set until the room is entered again.
 */
void Zora_Update(u8 zora_index /*X*/)  /* clobbers X */
{
    if (InvClock != 0)
        return;                             /* inlined here: asm:PondFairy_Init_Return */
    zora_index = Burrower_Update(zora_index);

    if (ObjState[zora_index] == ZoraState_Surfaced && ObjTimer[zora_index] == ZoraShootTimer) {
        u8 fireball_index;
        Fireball_Shoot(Fireball, &zora_index, &fireball_index);
        ObjTimer[zora_index] = ZoraAfterShotTime;
    }

    if (ObjState[zora_index] != ZoraState_Dived)
        return;
    IsZoraActive--;
    Obj_DestroyMonster(zora_index);
}
