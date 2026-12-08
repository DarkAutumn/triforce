/* bank7/object-init-table.c: src/bank7/object-init-table.asm as pseudo-C.
 *
 * The first update of an object: in the OW rooms that have it, a monster walks in from the screen edge
 * (one at a time, never near Link, without a spawn cloud); then its start timer, attributes and HP, and
 * its type's init routine (Obj_Init_JumpTable, a switch here).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define InitType            Tmp[0x00]   /* the object type; Obj_ExtractStartHp reads it */

#define RoomAttrF_FromEdges 0x08        /* RoomAttrsF: monsters enter from the screen edges */
#define EdgeCellColumnShift 4           /* the edge cell: column in the low nibble ... */
#define EdgeCellRowMask     0xF0        /* ... row in the high nibble; X = column * $10, Y = row * $10 - 3 */
#define EdgeCellYOffset     3
#define EdgeWaitMask        0x03        /* the next edge entry in 2-5 units of 10 frames */
#define EdgeWaitMin         2

/* ------------------------------------------------------------------------------------------------
 * Obj_Init  bank 7 $FCDA                                                                     asm:Obj_Init
 * Initializes the object in slot CurObjIndex: edge entry, start timer, attributes, HP, type's init.
 *
 * Called by Obj_Update on a slot's first update (it has cleared ObjUninitialized). Edge entry only in the
 * OW, in rooms with RoomAttrsF bit 3, for types below the monster shots but the Zora, the standing fire,
 * Armos and the whirlwind. While MonstersFromEdgesLongTimer runs, or when the edge cell is within $22
 * pixels of Link on both axes, the slot is flagged uninitialized again and tried on a later frame; each
 * attempt reloads the timer, also a refused one. The start timer is the slot number, so objects in
 * different slots leave the cloud's first step on different frames.
 */
void Obj_Init(void)
{
    u8 obj_index = CurObjIndex;
    u8 type = ObjType[obj_index];
    if (CurLevel == Level_Overworld && (RoomAttrsF & RoomAttrF_FromEdges)
        && type != Zora && type != StandingFire && type != Armos && type != Whirlwind && type < FlyingRock) {
        if (MonstersFromEdgesLongTimer != 0) {
            ObjUninitialized[obj_index] = MonstersFromEdgesLongTimer;   /* nonzero: again later */
            return;
        }
        EdgeSpawn_FindNextCell();       /* the next usable edge cell */
        u8 cell = CurEdgeSpawnCell;
        ObjX[obj_index] = cell << EdgeCellColumnShift;
        ObjY[obj_index] = (cell & EdgeCellRowMask) - EdgeCellYOffset;
        MonstersFromEdgesLongTimer = (Random[1 + obj_index] & EdgeWaitMask) + EdgeWaitMin;
        if (Spawn_IsFarFromLink(obj_index)) {   /* carry set: the cell is near Link */
            ObjUninitialized[obj_index] = MonstersFromEdgesLongTimer;
            return;
        }
        ObjMetastate[obj_index] = Metastate_Normal;    /* no spawn cloud */
    }

    obj_index = CurObjIndex;
    type = ObjType[obj_index];
    if (type != Armos && type != FlyingGhini && type < FlyingRock)
        ObjTimer[obj_index] = obj_index;    /* replaces the 7 Obj_Update stored */
    ObjAttr[obj_index] = Obj_TypeAttributes[type];
    InitType = type;
    /* Two types per byte: the even type's HP in the high nibble, the odd type's in the low one. */
    ObjHP[obj_index] = Obj_ExtractStartHp(Obj_TypeHpPairs[type >> 1]);

    type = InitType;
    if (type >= FirstCavePerson) {
        Cave_Init(obj_index);
        return;
    }
    if (type >= Ladder) {
        Obj_InitTileObjOrItem(obj_index);  /* the ladder, the dropped item and the tile objects */
        return;
    }

    switch (TableJump(type, Obj_Init_JumpTable)) {
    case 0:                  Obj_DoNothing();                           break;   /* no object */
    case BlueLynel:
    case RedLynel:
    case BlueMoblin:
    case RedMoblin:
    case BlueGoriya:
    case RedGoriya:          Walker_Init(obj_index);                    break;
    case RedOctorok:
    case BlueOctorok:        Octorok_InitSlowOrGhini(obj_index);        break;
    case RedFastOctorok:
    case BlueFastOctorok:    Octorok_InitFast(obj_index);               break;
    case RedDarknut:
    case BlueDarknut:        Darknut_Init(obj_index);                   break;
    case BlueTektite:
    case RedTektite:         Tektite_Init(obj_index);                   break;
    case BlueLeever:
    case RedLeever:          Leever_Init(obj_index);                    break;
    case Zora:               Obj_ResetMetastateAndTimer(obj_index);     break;   /* no cloud, timer 0 */
    case Vire:
    case Zol:
    case ChildGel:           Walker_Init(obj_index);                    break;
    case Gel:                Gel_Init(obj_index);                       break;
    case PolsVoice:
    case LikeLike:           Walker_Init(obj_index);                    break;
    case SmallDigdogger:
    case UnusedType19:       Obj_DoNothing();                           break;
    case Peahat:             Peahat_Init(obj_index);                    break;
    case BlueKeese:          Keese_InitBlue(obj_index);                 break;
    case RedKeese:
    case BlackKeese:         Keese_InitRedOrBlack(obj_index);           break;
    case Armos:              Armos_InitOrFlyingGhiniFadeIn(obj_index);  break;
    case BoulderSpawner:     Boulder_InitSpawner(obj_index);            break;
    case Boulder:            Boulder_Init(obj_index);                   break;
    case Ghini:              Octorok_InitSlowOrGhini(obj_index);        break;
    case FlyingGhini:        Armos_InitOrFlyingGhiniFadeIn(obj_index);  break;
    case BlueWizzrobe:
    case RedWizzrobe:
    case PatraChild1:
    case PatraChild2:
    case Wallmaster:         Obj_ResetMetastateAndTimer(obj_index);     break;   /* no cloud, timer 0 */
    case Rope:               Rope_Init(obj_index);                      break;
    case UnusedType29:       Obj_DoNothing();                           break;
    case Stalfos:            Walker_Init(obj_index);                    break;
    case FlashingBubble:
    case BlueBubble:
    case RedBubble:          Bubble_Init(obj_index);                    break;
    case Whirlwind:          Obj_DoNothing();                           break;
    case PondFairy:          PondFairy_Init(obj_index);                 break;
    case Gibdo:              Walker_Init(obj_index);                    break;
    case Dodongo:
    case SingleDodongo:      Dodongo_Init(obj_index);                   break;
    case BlueGohma:
    case RedGohma:           Gohma_Init(obj_index);                     break;
    case RupeeStash:         RupeeStash_Init(obj_index);                break;
    case GrumbleGoriya:      Grumble_Init(obj_index);                   break;
    case Zelda:              Zelda_Init();                              break;
    case Digdogger:          Digdogger_InitWith3Children(obj_index);    break;
    case DigdoggerOneChild:  Digdogger_InitWith1Child(obj_index);       break;
    case RedLanmola:
    case BlueLanmola:        Lanmola_Init();                            break;
    case Manhandla:          Manhandla_Init(obj_index);                 break;
    case Aquamentus:         Aquamentus_Init(obj_index);                break;
    case Ganon:              Ganon_Init(obj_index);                     break;
    case FirePrison:
    case StandingFire:       Obj_DoNothing();                           break;
    case Moldorm:            Moldorm_Init();                            break;
    case Gleeok1:
    case Gleeok2:
    case Gleeok3:
    case Gleeok4:            Gleeok_Init();                             break;
    case FlyingGleeokHead:   Gleeok_InitFlyingHead(obj_index);          break;
    case Patra1:
    case Patra2:             Patra_Init(obj_index);                     break;
    case Trap1:
    case Trap2:              Trap_Init(obj_index);                      break;
    case LifeOrMoneyMan:     Person_InitLifeOrMoney(obj_index);         break;
    case FirstDungeonPerson:
    case FirstDungeonPerson + 1:
    case FirstDungeonPerson + 2:
    case FirstDungeonPerson + 3:
    case FirstDungeonPerson + 4:
    case FirstDungeonPerson + 5:
    case LastDungeonPerson:  Person_InitUnderworld(obj_index);          break;
    case MonsterShot54:      MonsterShot_InitType54(obj_index);         break;
    case FlyingRock:
    case Fireball:
    case BossFireball:
    case MonsterSwordShot:
    case MonsterMagicShot:
    case MonsterMagicShot2:
    case MonsterShot5A:      MonsterShot_Init(obj_index);               break;
    case MonsterArrow:
    case MonsterBoomerang:   Obj_ResetMetastate(obj_index);             break;   /* metastate 0 only */
    case DeadDummy:          DeadDummy_StartDeathSparkle(obj_index);    break;
    case FluteSecret:        FluteSecret_Init(obj_index);               break;
    }
}
