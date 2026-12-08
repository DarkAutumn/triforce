/* bank7/object-update-table.c: src/bank7/object-update-table.asm as pseudo-C.
 *
 * One object slot's frame: its init (the frame it appears), its spawn cloud or death sparkle (the type's
 * own update does not run then), or its update by type; and the end of the cloud or the death, where a
 * dead monster's slot becomes a dropped item. The tables of attributes and HP are data (zelda.h).
 */
#include "../zelda.h"

/* Scratch bytes. */
#define WasUninitialized  Tmp[0x0F]   /* ObjUninitialized as it was on entry */

#define FirstCloudFrames  7           /* the first step of the spawn cloud; Obj_Init replaces it with the slot number */
#define MetastateStepMask 0x0F
#define Metastate_End     4           /* 4 or $14: the cloud or the sparkle is over */
#define KillCycleLength   10          /* WorldKillCycle counts 0-9 */
#define TileObjAttr       (ObjAttr_KeepsDirOnHit | ObjAttr_SelfChecked)

/* The Y Util_TableJump leaves: the offset of the entry's second byte. */
#define TableJumpY(index) ((u8)((index) * 2 + 2))

/* ------------------------------------------------------------------------------------------------
 * Obj_Update  bank 7 $FB74                                                                 asm:Obj_Update
 * Runs one object slot for this frame: its init, its spawn cloud or death sparkle, or its update.
 *
 * object_type = ObjType[obj_index] (nonzero); obj_index = $01-$0B (CurObjIndex). An uninitialized slot
 * only runs Obj_Init this frame. Types from FirstCavePerson up are the cave persons (bank 1); the rest go
 * through Obj_Update_JumpTable, a switch here (each case is the last thing Obj_Update does).
 */
void Obj_Update(u8 object_type /*A*/, u8 obj_index /*X*/)
{
    WasUninitialized = ObjUninitialized[obj_index];
    if (ObjUninitialized[obj_index]) {
        /* Types with a spawn cloud (below the monster shots, but Armos and the flying Ghini) get timer 7;
         * Obj_Init, when it goes through with the init, replaces it with the slot number. */
        u8 type = ObjType[obj_index];
        if (type != Armos && type != FlyingGhini && type < FlyingRock)
            ObjTimer[obj_index] = FirstCloudFrames;
        ObjUninitialized[obj_index] = 0;
        Obj_Init();
        return;
    }

    /* The spawn cloud or the death sparkle: only that. */
    if (ObjMetastate[obj_index] != Metastate_Normal) {
        Obj_UpdateMetastate(obj_index);
        return;
    }

    if (object_type >= FirstCavePerson) {
        Cave_UpdatePerson(obj_index);
        return;
    }

    switch (TableJump(object_type, Obj_Update_JumpTable)) {
    case 0:                  Obj_DoNothing();                      break;   /* no object */
    case BlueLynel:
    case RedLynel:           Lynel_Update(obj_index);              break;
    case BlueMoblin:
    case RedMoblin:          Moblin_Update(obj_index);             break;
    case BlueGoriya:
    case RedGoriya:          Goriya_Update(obj_index);             break;
    case RedOctorok:
    case RedFastOctorok:
    case BlueOctorok:
    case BlueFastOctorok:    Octorok_Update(obj_index);            break;
    case RedDarknut:
    case BlueDarknut:        Darknut_Update(obj_index);            break;
    case BlueTektite:
    case RedTektite:         Jumper_Update(obj_index);             break;
    case BlueLeever:         Leever_UpdateBlue(obj_index);         break;
    case RedLeever:          Leever_UpdateRed(obj_index);          break;
    case Zora:               Zora_Update(obj_index);               break;
    case Vire:               Vire_Update(obj_index);               break;
    case Zol:                Zol_Update(obj_index);                break;
    case ChildGel:
    case Gel:                Gel_Update(obj_index);                break;
    case PolsVoice:          PolsVoice_Update(obj_index);          break;
    case LikeLike:           LikeLike_Update(obj_index);           break;
    case SmallDigdogger:     Digdogger_Update(obj_index);          break;
    case UnusedType19:       Obj_DoNothing();                      break;
    case Peahat:             Peahat_Update(obj_index);             break;
    case BlueKeese:
    case RedKeese:
    case BlackKeese:         Keese_Update(obj_index);              break;
    case Armos:              Armos_Update(obj_index);              break;
    case BoulderSpawner:     Boulder_UpdateSpawner(obj_index);     break;
    case Boulder:            Jumper_Update(obj_index);             break;   /* the Tektites' jumper */
    case Ghini:              Ghini_Update(obj_index);              break;
    case FlyingGhini:        Ghini_UpdateFlying(obj_index);        break;
    case BlueWizzrobe:       Wizzrobe_Blue_Update(obj_index);      break;
    case RedWizzrobe:        Wizzrobe_Red_Update(obj_index);       break;
    case PatraChild1:
    case PatraChild2:        Patra_UpdateChild(obj_index);         break;
    case Wallmaster:         Wallmaster_Update(obj_index);         break;
    case Rope:               Rope_Update(obj_index);               break;
    case UnusedType29:       Obj_DoNothing();                      break;
    case Stalfos:            Stalfos_Update(obj_index);            break;
    case FlashingBubble:
    case BlueBubble:
    case RedBubble:          Bubble_Update(obj_index);             break;
    case Whirlwind:          Whirlwind_Update(obj_index);          break;
    case PondFairy:          PondFairy_Update(obj_index);          break;
    case Gibdo:              Gibdo_Update(obj_index);              break;
    case Dodongo:
    case SingleDodongo:      Dodongo_Update(obj_index);            break;
    case BlueGohma:
    case RedGohma:           Gohma_Update(obj_index);              break;
    case RupeeStash:         RupeeStash_Update(obj_index);         break;
    case GrumbleGoriya:      Grumble_Update(obj_index);            break;
    case Zelda:              Zelda_Update(obj_index);              break;
    case Digdogger:
    case DigdoggerOneChild:  Digdogger_Update(obj_index);          break;
    case RedLanmola:
    case BlueLanmola:        Lanmola_Update(obj_index);            break;
    case Manhandla:          Manhandla_Update(obj_index);          break;
    case Aquamentus:         Aquamentus_Update(obj_index);         break;
    case Ganon:              Ganon_Update(obj_index);              break;
    case GuardFire:          GuardFire_Update(obj_index);          break;
    case StandingFire:       StandingFire_Update(obj_index);       break;
    case Moldorm:            Moldorm_Update(obj_index);            break;
    case Gleeok1:
    case Gleeok2:
    case Gleeok3:
    case Gleeok4:            Gleeok_Update();                      break;
    case FlyingGleeokHead:   Gleeok_UpdateFlyingHead(obj_index);   break;
    case Patra1:
    case Patra2:             Patra_Update(obj_index);              break;
    case Trap1:
    case Trap2:              Trap_Update(obj_index);               break;
    case LifeOrMoneyMan:     Person_UpdateLifeOrMoney(obj_index);  break;
    case FirstDungeonPerson:
    case FirstDungeonPerson + 1:
    case FirstDungeonPerson + 2:
    case FirstDungeonPerson + 3:
    case FirstDungeonPerson + 4:
    case FirstDungeonPerson + 5:
    case LastDungeonPerson:  Person_UpdateUnderworld(obj_index);   break;
    case FlyingRock:
    case MonsterShot54:
    case MonsterSwordShot:
    case MonsterMagicShot:
    case MonsterMagicShot2:
    case MonsterShot5A:      MonsterShot_Update(obj_index);        break;
    case Fireball:
    case BossFireball:       Fireball_Update(obj_index);           break;
    case MonsterArrow:       MonsterArrow_Update(obj_index);       break;
    case MonsterBoomerang:   Boomerang_UpdateOrArrow(obj_index);   break;
    case DeadDummy:          DeadDummy_StartDeathSparkle(obj_index); break;
    case FluteSecret:        FluteSecret_Update(obj_index);        break;
    case Ladder:             Obj_DoNothing();                      break;   /* Ladder_CheckAndDraw runs it */
    case DroppedItem:        Drop_UpdateItem(obj_index, TableJumpY(DroppedItem)); break;
    case Dock:               Dock_Update(obj_index);               break;
    case Rock:
    case Gravestone:
    case ArmosStatue:        Rock_Update(obj_index);               break;
    case RockWall:
    case RockWall2:          RockWall_Update(obj_index);           break;
    case Tree:               Tree_Update(obj_index);               break;
    case PushBlock:          PushBlock_Update(obj_index);          break;
    case UnusedType69:       Obj_DoNothing();                      break;
    }
}

/* ------------------------------------------------------------------------------------------------
 * Obj_UpdateMetastate  bank 7 $FC88                                               asm:Obj_UpdateMetastate
 * Draws and times an object's spawn cloud or death sparkle; hands the last step to the end routine.
 */
void Obj_UpdateMetastate(u8 obj_index /*X*/)
{
    obj_index = Obj_AnimateMetastate(obj_index);
    if ((ObjMetastate[obj_index] & MetastateStepMask) >= Metastate_End)
        Obj_EndMetastate(obj_index);
}

/* ------------------------------------------------------------------------------------------------
 * Obj_DoNothing  bank 7 $FC94                                                           asm:Obj_DoNothing
 * Does nothing (RTS): the update or init routine of object types that have none of their own.
 */
void Obj_DoNothing(void)
{
}

/* ------------------------------------------------------------------------------------------------
 * Obj_EndMetastate  bank 7 $FC95                                                     asm:Obj_EndMetastate
 * Ends a spawn cloud (object starts acting) or a death (kill counters, slot becomes a dropped item).
 *
 * WorldKillCycle counts 0..9; the dead dummy, the child Gel and the red Keese advance neither it nor
 * RoomKillCount; a Zora advances the cycle only. Every death goes through Drop_SetUpItem, which decides
 * whether an item appears.
 */
void Obj_EndMetastate(u8 obj_index /*X*/)
{
    if (ObjMetastate[obj_index] & Metastate_Dying) {
        u8 type = ObjType[obj_index];
        Item_ObjMonsterType[obj_index] = type;      /* the drop is chosen by it */
        if (type != DeadDummy && type != ChildGel && type != RedKeese) {
            u8 cycle = WorldKillCycle + 1;
            if (cycle == KillCycleLength)
                cycle = 0;
            WorldKillCycle = cycle;
            if (ObjType[obj_index] != Zora)
                RoomKillCount++;
        }
        /* The slot becomes a dropped item, initialized on its next update. */
        ObjType[obj_index] = DroppedItem;
        ObjUninitialized[obj_index] = DroppedItem;  /* any nonzero value */
        ObjAttr[obj_index] = TileObjAttr;
        Drop_SetUpItem(obj_index);
    }
    Obj_ResetMetastate(obj_index);      /* the cloud is over: the object's own update runs from the next frame */
}
