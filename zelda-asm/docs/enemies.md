# Enemies: monsters, bosses, hazards and other objects

Everything the code says about each object that can hurt Link, be hurt, or stand in a room: one section per
entity, variants in the heading, so a search for `# Zora` or `# Dodongo` lands on it. Order: drop tables;
overworld monsters; dungeon monsters; bosses; hazards and projectiles; other objects. Every bullet ends with
the label that proves it. `(trace)` marks a result observed in the running game; `(unverified)` a statement not
confirmed in the code. In a trace, `in play` means from a room entry a game reached by playing (most from a
first-quest walk: one game played from power-on through the first quest), then controller input only; a trace
set up by writing RAM names the write. `recorded games` (also `real games`): whole games played from power-on,
read back frame by frame. Items and weapons are in [items.md](items.md), shared rules (combat, spawning, room
history) in [mechanics.md](mechanics.md), room contents in [docs/](rom-data.md).

Contents (generated; `L` = line in this file):

<!-- toc -->
- L69 How to read this
- L91 Drop tables
- L136 Octorok (red, blue; slow, fast)
- L179 Tektite (blue, red)
- L217 Leever (blue, red)
- L255 Peahat
- L293 Moblin (blue, red)
- L328 Lynel (blue, red)
- L364 Zora
- L409 Armos
- L444 Ghini (and flying Ghini)
- L481 Boulder
- L515 Keese (blue, red, black)
- L567 Gel
- L608 Zol
- L655 Rope
- L696 Stalfos
- L741 Goriya (blue, red)
- L791 Wallmaster
- L838 Bubble (flashing, red, blue)
- L882 Darknut (red, blue)
- L926 Gibdo
- L962 Pols Voice
- L1005 Like-Like
- L1048 Vire
- L1093 Wizzrobe (blue, red)
- L1150 Lanmola (red, blue)
- L1200 Aquamentus
- L1258 Dodongo
- L1327 Manhandla
- L1385 Gleeok
- L1445 Digdogger
- L1502 Gohma (blue, red)
- L1549 Moldorm
- L1594 Patra
- L1643 Ganon
- L1697 Trap
- L1728 Statue fireballs
- L1765 Fireball
- L1796 Monster shots (rock, sword shot, magic shot)
- L1832 Monster arrow
- L1857 Monster boomerang
- L1883 Standing fire
- L1908 Fire prison
- L1931 Zelda
- L1952 Old men and shopkeepers (cave and dungeon persons)
- L2011 Grumble Goriya
- L2036 Rupee stash
- L2055 Pond fairy
- L2078 Item fairy
- L2101 Dropped items
<!-- /toc -->

# How to read this

Every monster section has the same eight labelled lines in the same order. Numbers are raw values from the tables and routines linked at the end of each bullet; object type ids are hex.

- **Types**: the object type id in `ObjType` of the monster's object slot (`$01`-`$0B`); it indexes the update and init tables, whose rows name every type. [`Obj_Update_JumpTable`](../asm/bank7/object-update-table.asm#L174), [`Obj_Init_JumpTable`](../asm/bank7/object-init-table.asm#L177)
- **HP**: one nibble per type in the HP table (even type = high nibble, odd = low); `ObjHP` starts as nibble x `$10`. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107), `Obj_ExtractStartHp` [[asm](../asm/bank4/drop-items.asm#L62) · [c](../c/bank4/drop-items.c#L51)]
- Weapon damage uses the same units: sword and sword beam `$10` wooden, `$20` white, `$40` magic; rod swing `$20`; magic shot `$20`; arrow `$20` wooden, `$40` silver; bomb `$40`; fire `$10`; boomerang 0. A monster dies when HP < damage or HP - damage = 0. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)], [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)
- **Damage to Link**: one byte per type, low nibble = whole hearts, `$80` = half a heart; written here as the 16-bit amount (`$0100` = one heart, `$0080` = half). Each ring grade halves it: blue ring 1/2, red ring 1/4. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- **Weapons**: damage type bits are 1 sword, rod swing and sword beam; 2 boomerang; 4 arrow; 8 bomb; `$10` magic shot; `$20` fire. A bit set in the monster's invincibility mask makes that weapon harmless. The mask is `$00` unless a type's code stores one (room entry zeroes it; no monster of this part writes it). `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)], [`ObjInvincibilityMask`](../asm/Variables.inc#L343), `Util_ClearRam0300UpTo` [[asm](../asm/bank7/ppu-tablejump-input.asm#L162) · [c](../c/bank7/ppu-tablejump-input.c#L105)]
- Attribute byte bits used below: `$01` the type's update draws it and tests its collisions (it chooses the states in which it can be hit; without the bit the object loop does both every frame); `$80` it does not turn around after hitting Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70), [`Mode5Play_UpdateWorld@LoopObject`](../asm/bank7/mode5-play-update.asm#L198)
- A hit that does not kill pushes the monster `$40` pixels the way the weapon faces and sets its invincibility timer to `$10` (about 32 frames), during which no weapon is tested against it and its touch does not hurt. [`Shove_Begin@SetShoveDir`](../asm/bank1/shove-knockback.asm#L215), `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Exceptions: the Ghini, the Wizzrobes and the Peahat test their touch on Link themselves without reading their own invincibility timer, so after a hit they hurt Link on contact while they flash (a Peahat once it takes off again still flashing). The Bubble, the flying Ghini, an Armos fading in, traps and the big Digdogger also test their own touch, but no weapon ever hits them, so they never flash. Patra tests its own touch only while children remain, when its body is not hit-tested at all; once they are dead it uses the shared pass, which skips the touch while it flashes. The timer test also skips each shot's handling, so a sword beam or an arrow passes through a flashing monster to the one behind (trace in play: in level 2 room `$1E` Link walked into a Goriya after stabbing it, and in the 5 of 16 runs where he got inside it he stayed there 7-18 frames unhurt; the Ghini of overworld room `$21` hurt him with its timer at 6-12 in 11 of 12 runs; in recorded games, 17,929 frames of Link overlapping a flashing monster brought harm only from Blue Wizzrobes, on the timer's last frame, or from a shot). `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)], `Ghini_DrawAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L91) · [c](../c/bank4/ghini-armos.c#L61)], [`Wizzrobe_DrawAndCheckCollisions@CheckLink`](../asm/bank4/wizzrobe.asm#L697), [`Patra_Update@LoopChildren`](../asm/bank4/patra.asm#L77)
- The boomerang does 0 damage and sets the stun timer to `$10` (10-frame units: 151-160 frames); a stunned monster's touch does not hurt Link. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)], `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- **Behaviour**: speeds are q-speeds, pixels per frame = q-speed / 64 (`$20` = 0.5); `ObjTimer` counts down 1 per frame, the "long" timers 1 per 10 frames. `Obj_MoveByQSpeed` [[asm](../asm/bank7/walker-move.asm#L244) · [c](../c/bank7/walker-move.c#L142)], `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](../c/bank7/run-game-nmi.c#L99)]
- "Chase target" is `ChaseTargetX/Y`: Link's position, or for random spells of up to 70 frames the fixed point (255 - X, 255 - Y) mirrored from Link's position, or food on the ground. [`Mode5Play_UpdateWorld@CheckChaseTarget`](../asm/bank7/mode5-play-update.asm#L145), [`ChaseTargetX`](../asm/Variables.inc#L144)
- Which monsters steer by the chase target, which by Link's real position and which by neither, with what that means for following one on its line, walking beside it and the point (128, 128) where Link and his mirror coincide: [mechanics.md](mechanics.md) "Who chases what". `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)], `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- "Clock" is `InvClock` = 1, from a dropped clock until Link leaves the room: no touch or shot is tested against Link; what each monster still does is in its section. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)], `Link_ResetStateAndClock` [[asm](../asm/bank7/init-mode-dispatch.asm#L354) · [c](../c/bank7/init-mode-dispatch.c#L266)]
- **Spawn**: room entry writes the room's monster types to slots 1..count; positions come from fixed spot lists, or in rooms with the edge attribute monsters walk in from the screen edge one at a time. Rooms per type: `docs/levelblock-ow.md`, `docs/objlists.md`. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)], `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)], [`Obj_Init@InitMonsterFromEdge`](../asm/bank7/object-init-table.asm#L79)
- During the spawn cloud (metastate 1-3) a monster's update does not run and nothing is tested against it: it cannot hurt or be hurt. `Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](../c/bank7/object-update-table.c#L26)], `Obj_AnimateMetastate` [[asm](../asm/bank7/object-animation.asm#L54) · [c](../c/bank7/object-animation.c#L33)]
- First facing of a walker: its init, on the slot's first frame and before the spawn cloud, faces it vertically toward the chase target when (target Y - Y) < (target X - X), both taken as unsigned bytes (a target up or to the left counts as far), else horizontally away from it. The init sets no input direction, so on its first frame out of the cloud the move code finds none and starts the blocked-walker search, whose first step is a random turn perpendicular to that facing: if the walker moves a pixel on that frame it is off the grid point and walks that way for a whole square; only if no pixel moves does its grid decision run (a wanderer's turn timer is 0 then, so it turns toward the chase target; a Goriya or Lynel faces the target along the longer axis when that distance is under `$51` pixels). There is no spawn grace, but the first square can be a sidestep (trace, from the room entries of a first-quest walk: 1222 of 1222 cloud facings matched the unsigned rule; 1432 of 1664 wanderers faced the chase target after their first frame out, and 223 of the other 232 had moved a pixel on it; Goriyas and Lynels 176 toward, 28 kept, 70 turned elsewhere). `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)], `Walker_CheckTileCollision` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L89) · [c](../c/bank7/walker-collision-screen-edge.c#L33)], `Walker_AltDir_GetRandomObjPerpendicularDir` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L335) · [c](../c/bank7/walker-collision-screen-edge.c#L276)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)], `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- **Drops** names the drop group explained in `# Drop tables`. To reach the code: every label starts with its subject, so `grep -P "^Zora_" tools/index/symbols.tsv` lists a monster's routines; shared movement is under `Wanderer_`, `Walker_`, `Shooter_`, `Jumper_`, `Burrower_`, `Flyer_`. `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]

# Drop tables

When a monster's death sparkle ends, its object slot becomes a dropped item object (type `$60`) and one routine decides what appears there, if anything.

- Order of the decision: a no-drop type drops nothing; a Stalfos (`$2A`) or Gibdo (`$30`) in object slot 1 drops nothing; `WorldKillCount` = `$10` gives a fairy; `HelpDropCount` >= `$0A` gives a forced bomb or 5 rupees; otherwise the table item, if the random test passes. `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]

| Group | Rate: drop when random byte is below | Object types |
|---|---|---|
| 0 | `$50` = 80/256 (31%) | `$07` `$08` red Octorok, `$0E` red Tektite, `$04` red Moblin, `$0F` Blue Leever, `$23` Blue Wizzrobe |
| 1 | `$98` = 152/256 (59%) | `$21` Ghini, `$22` flying Ghini, `$0D` blue Tektite, `$10` Red Leever, `$13` Zol, `$28` Rope, `$2A` Stalfos, `$27` Wallmaster, `$16` Pols Voice |
| 2 | `$68` = 104/256 (41%) | `$09` `$0A` blue Octorok, `$03` blue Moblin, `$01` blue Lynel, `$12` Vire, `$06` red Goriya, `$0B` red Darknut, `$24` Red Wizzrobe, `$30` Gibdo |
| 3 | `$68` = 104/256 (41%) | every type in no list: `$02` red Lynel, `$05` blue Goriya, `$0C` blue Darknut, `$11` Zora, `$1A` Peahat, the bosses, ... |
| none | never | `$5D` dead dummy (what a killed Armos becomes), `$14` child Gel, `$15` Gel, `$1B`-`$1D` Keese, `$17` Like-Like |

- The dead monster's type is searched in the no-drop list, then the lists of groups 0, 1, 2; a type found nowhere is group 3. [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96), [`Drop_Group0Types`](../asm/bank4/drop-items.asm#L100), [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105), [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111), [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)

| Group / kill cycle | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | heart | rupee | heart | rupee | fairy | rupee | heart | heart | rupee | rupee |
| 1 | 5 rupees | rupee | heart | rupee | 5 rupees | heart | clock | rupee | rupee | rupee |
| 2 | heart | bomb | rupee | clock | rupee | heart | bomb | rupee | bomb | heart |
| 3 | heart | heart | fairy | rupee | heart | fairy | heart | heart | heart | rupee |

- The table item is entry group x 10 + `WorldKillCycle`; item ids `$22` heart, `$18` rupee, `$0F` 5 rupees, `$23` fairy, `$21` clock, `$00` bomb. [`Drop_ItemTable`](../asm/bank4/drop-items.asm#L132), [`Drop_GroupRowOffsets`](../asm/bank4/drop-items.asm#L117)
- Bombs come only from group 2 (columns 1, 6, 8); clocks from group 1 column 6 and group 2 column 3. [`Drop_ItemTable`](../asm/bank4/drop-items.asm#L132)
- `WorldKillCycle` counts 0-9 and wraps. It advances by 1 when a death sparkle ends, just before the lookup: a death that ends with the cycle reading N uses column N + 1 (9 uses 0). `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)], `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)]
- Types `$5D` (dead dummy), `$14` (child Gel) and `$1C` (red Keese) do not advance the cycle; the other no-drop types (Gel `$15`, Keese `$1B` and `$1D`, Like-Like) do. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- The cycle survives room changes, damage, death and saving; only a console reset zeroes it. [`WorldKillCycle`](../asm/Variables.inc#L468), `Reset_ClearRam` [[asm](../asm/bank5/save-ram-clear-ram.asm#L81) · [c](../c/bank5/save-ram-clear-ram.c#L55)]
- The sparkle runs metastates `$10`-`$14`, three steps of 6 frames: the drop is decided about 19 frames after the killing hit. `Obj_AnimateMetastate` [[asm](../asm/bank7/object-animation.asm#L54) · [c](../c/bank7/object-animation.c#L33)], `Obj_UpdateMetastate` [[asm](../asm/bank7/object-update-table.asm#L287) · [c](../c/bank7/object-update-table.c#L165)]
- Random test: an unforced item appears only when `Random,X` (X = the dead monster's object slot) is below the group's rate; otherwise the slot is freed. [`Drop_SetUpItem@RandomlyCancel`](../asm/bank4/drop-items.asm#L253), [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- Fairy at 16 kills: `WorldKillCount` goes up by 1 the moment any killing hit lands (every type, no cap); a death that ends while it reads exactly `$10` drops a fairy with no random test, whatever the group. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)], `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)]
- The count is read when the sparkle ends, not at the hit: a 17th kill landed before the 16th's sparkle ends loses the fairy, and every death that ends while it reads `$10` gives one. `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)]
- Help drop: `HelpDropCount` goes up by 1 per kill and stops at `$0A`; a death that ends while it is `$0A` drops 5 rupees, or a bomb when `IsHelpDropBomb` is nonzero, with no random test and ignoring the table. [`Drop_SetUpItem@SetHelpItem`](../asm/bank4/drop-items.asm#L244), [`HelpDropCount`](../asm/Variables.inc#L72)
- Bomb case: `IsHelpDropBomb` is set only when the kill that brings `HelpDropCount` to exactly `$0A` is made by a bomb blast (damage type 8). `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)], [`IsHelpDropBomb`](../asm/Variables.inc#L76)
- A stunned Dodongo killed with the sword sets both bytes to `$0A`, so the next drop decided is a forced bomb. `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)]
- The fairy and both help drops zero `HelpDropCount` and `IsHelpDropBomb` and leave `WorldKillCount` alone: without damage, and with each death ending before the next kill, the forced drops fall on kills 10, 16 (fairy), 26, 36, ... [`Drop_SetUpItem@SetHelpItem`](../asm/bank4/drop-items.asm#L244)
- A no-drop type frees its slot before the counters are read: a forced help drop stays pending for the next death, but a 16th kill of a no-drop type gives no fairy. `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)], [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)
- Resets: every harm to Link (a monster's touch or shot, his own candle fire, the whirlwind with 0 damage) zeroes `WorldKillCount`, `HelpDropCount` and `IsHelpDropBomb`; a touch that is not tested (Link invincible, clock) resets nothing. [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210), `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- The item uses the dead monster's slot. Its lifetime starts at `$FF` and drops 1 on odd frames: gone after about 510 frames; while it is >= `$F0` (about 32 frames) the item flashes and cannot be taken. `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](../c/bank4/drop-items.c#L151)], `Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](../c/bank1/take-item.c#L126)]
- Takers, tested in this order: slot `$12` (arrow or rod), `$0D` (sword), `$0F` (boomerang; food never), then Link. A weapon slot counts while its state is nonzero with bit 7 clear. [`Drop_ItemTakerObjSlots`](../asm/bank4/drop-items.asm#L280), [`Drop_UpdateItem@LoopItemTaker`](../asm/bank4/drop-items.asm#L331)
- Pickup range: taker X within 8 pixels of the item's X, and taker Y + 3 within 8 pixels of the item's Y. `Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](../c/bank1/take-item.c#L126)]
- Nothing is taken while Link is halted (state AND `$C0` = `$40`), but the item keeps aging. `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](../c/bank4/drop-items.c#L151)]
- A dropped fairy flies (0.5, then 0.625 px/frame, random turns every `$10` frames) instead of lying still. `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](../c/bank4/fairy-flyer-common.c#L45)], `Fairy_DecideFlightState` [[asm](../asm/bank4/fairy-flyer-common.asm#L165) · [c](../c/bank4/fairy-flyer-common.c#L116)]
- Effects: heart +1 full heart, fairy +3, rupee +1, 5 rupees +5, bomb +4 up to the bomb maximum, clock sets `InvClock`. `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](../c/bank1/take-item.c#L152)], `Item_TakeHeartsNoSound` [[asm](../asm/bank1/take-item.asm#L475) · [c](../c/bank1/take-item.c#L300)], `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)]

# Octorok (red, blue; slow, fast)

**Types**
- `$07` red slow, `$08` red fast, `$09` blue slow, `$0A` blue fast; one update routine for all four. `Octorok_Update` [[asm](../asm/bank4/octorok.asm#L48) · [c](../c/bank4/octorok.c#L30)], [`Obj_Update_JumpTable`](../asm/bank7/object-update-table.asm#L174)
- Attribute `$05`: draws itself and tests its own collisions every frame; turns around after hitting Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- Red `$10`: one hit of any sword, beam, arrow, bomb, fire or rod. Blue `$20`: 2 wooden sword hits, 1 white or magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107), [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)

**Damage to Link**
- Touch `$0080` (half a heart) for all four types. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Rock (object type `$53`) `$0080`. Any shield parries it when Link's state is `$00`-`$0F` (not swinging or using an item) and he faces against it. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)

**Weapons**
- Mask `$00`: every weapon hurts; the boomerang stuns. Tested every frame once the spawn cloud is over. `Octorok_Update` [[asm](../asm/bank4/octorok.asm#L48) · [c](../c/bank4/octorok.c#L30)], `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Being hit (invincibility timer nonzero) zeroes the shoot timer: a rock about to be spat is cancelled. [`Shooter_RunShootTimer@TryShootingNow`](../asm/bank4/moblin-lynel-shooting.asm#L118)

**Behaviour**
- Walks the 16-pixel grid as a wanderer with turn rate `$70` (red) or `$A0` (blue). `Octorok_Update` [[asm](../asm/bank4/octorok.asm#L48) · [c](../c/bank4/octorok.c#L30)]
- On a grid point: if turn rate >= `Random+1,X` (113 or 161 of 256 values) and the chase target is less than 9 pixels off on one axis, it faces the target along the other axis; otherwise, when its turn timer is 0, it turns perpendicular to its facing, toward the target. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- Every turn reloads the turn timer with `Random,X` frames and sets "wants to shoot"; a grid point without a turn clears the flag. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- Speed: slow types q-speed `$20` (0.5 px/frame), fast types `$40` (1 px/frame). Type `$08` starts at `$30` (0.75) and gets `$40` only when its shoot gate first passes. `Octorok_Update` [[asm](../asm/bank4/octorok.asm#L48) · [c](../c/bank4/octorok.c#L30)], `Octorok_InitFast` [[asm](../asm/bank4/zora-ow-inits.asm#L219) · [c](../c/bank4/zora-ow-inits.c#L156)]
- Shoot sequence: with the flag set the shoot timer starts at `$30`; the Octorok stands still (and cannot turn) for 48 frames; the rock leaves when the timer reaches `$10`, 32 frames after it stopped. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)]
- Blue types test the flag every frame, so they stop to shoot at the grid point where they turned; red types only on frames where `Random,X` >= `$F8` (8 of 256), and only while the flag is still up. How long it stays up depends on the decision. Right and down moves add to the position fraction and left and up moves subtract from the same byte, so at q-speed `$20` a walker that turns between right and down or between left and up, or keeps its direction, moves no pixel on the next frame, decides again on the same grid point and there usually clears the flag; after the other eight turns it walks on and the flag stays up for the whole 32-frame square. `Random,X` shares 7 bits from one frame to the next, so the lucky frames come in clusters: counted over the 32767-frame cycle of the random generator, a 32-frame window holds one in 43.7% of cases and a 16-frame window (a fast Octorok at q-speed `$40`, one decision per grid point) in 25.0%. Traced (227 entries of overworld rooms with red Octoroks or Moblins, 3000 frames each from room entry, Link standing at his entry spot): a red slow Octorok shot after 32-42% of the grid decisions that set its flag for the eight walking-on turns, 7-9% for the four same-fraction turns (the flag survived the second frame about 1 time in 5) and 18-23% when it kept its direction; 28.7% overall, and 43.5% of the flags still up when it left the grid point. A red fast Octorok gets almost no second frame and shot after 19-26% of its flag-setting decisions for each kind of turn, 24.7% overall. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)], `Obj_AddQSpeedToPosFrac` [[asm](../asm/bank1/qspeed-direction-math.asm#L52) · [c](../c/bank1/qspeed-direction-math.c#L19)], [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279)
- Rock: starts at the Octorok's position, flies in its facing direction at q-speed `$C0` (3 px/frame); destroyed by an unwalkable tile ahead, the room bound, or on harming Link. `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](../c/bank4/monster-shots-fireballs.c#L57)], `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)]
- A parried rock drifts 2 pixels per frame the way Link faced for `$10` frames, harmless, then vanishes. `MonsterShot_Bounce` [[asm](../asm/bank4/monster-shots-fireballs.asm#L209) · [c](../c/bank4/monster-shots-fireballs.c#L148)]
- No rock when no object slot `$01`-`$0B` is free or 4 counted monster shots are already in flight. `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)]
- Clock or stun: it does not move and the rock at `$10` is skipped, but the shoot timer still counts. [`Walker_Move@CheckStunned`](../asm/bank7/walker-move.asm#L87), [`Shooter_RunShootTimer@SetShootTimer`](../asm/bank4/moblin-lynel-shooting.asm#L161)
- Blocked by a tile or room bound it tries a random perpendicular direction, the opposite of that, then reverse. [`Walker_GetNextAltDir_JumpTable`](../asm/bank7/walker-collision-screen-edge.asm#L322)

**Spawn**
- Rooms use a single type (`$07`-`$0A`) or the mixed lists `$68`-`$6C` (list `$6C` mixes blue fast Octoroks with Moblins). [`Spawn_ObjLists`](../asm/bank5/mode-inits-obj-lists.asm#L185), [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)
- Spawn cloud: first step (slot + 1) x `$10` frames (`$20` in slot 1 to `$C0` in slot `$0B`), then 6 + 6 frames. `Octorok_InitFast` [[asm](../asm/bank4/zora-ow-inits.asm#L219) · [c](../c/bank4/zora-ow-inits.c#L156)], `Obj_AnimateMetastate` [[asm](../asm/bank7/object-animation.asm#L54) · [c](../c/bank7/object-animation.c#L33)]
- In a room with the edge attribute it walks in from a screen edge without a cloud. [`Obj_Init@InitMonsterFromEdge`](../asm/bank7/object-init-table.asm#L79)
- First facing: the walker rule (`# How to read this`): through the spawn cloud vertically toward the chase target or horizontally away from it; on its first frame out a random perpendicular step, or, if it moves no pixel then, a turn toward the target. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]

**Drops**
- Red `$07`, `$08`: group 0 (31%). Blue `$09`, `$0A`: group 2 (41%), the row with the bombs. [`Drop_Group0Types`](../asm/bank4/drop-items.asm#L100), [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111)

**Notes**
- The cloud delay grows with the slot: an Octorok in slot 1 starts acting about 44 frames after its first update, one in slot 6 about 124 frames. `Octorok_InitFast` [[asm](../asm/bank4/zora-ow-inits.asm#L219) · [c](../c/bank4/zora-ow-inits.c#L156)]
- While the shoot timer runs the Octorok stands in place for 48 frames, 32 before the rock and 16 after: a fixed target, and a hit in the first 32 frames also cancels the rock and sends it walking at once. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)], [`Shooter_RunShootTimer@TryShootingNow`](../asm/bank4/moblin-lynel-shooting.asm#L118)

# Tektite (blue, red)

**Types**
- `$0D` blue, `$0E` red; both run the jumper routine shared with the Boulder. Attribute `$81`. `Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](../c/bank4/tektite-boulder.c#L105)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- `$10` for both: any damaging weapon kills in one hit. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch `$0080` (half a heart) for both. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Weapons**
- Mask `$00`. Link and all weapons are tested every frame, on the ground and in the air. `Jumper_AnimateAndCheckCollisions` [[asm](../asm/bank4/tektite-boulder.asm#L390) · [c](../c/bank4/tektite-boulder.c#L183)], `Obj_DrawMirroredAndCheckCollisions` [[asm](../asm/bank4/octorok.asm#L139) · [c](../c/bank4/octorok.c#L74)]
- The boomerang (or the clock) freezes a Tektite where it is, in mid-air too; it is still drawn and still tested. [`Jumper_Update@CheckStunned`](../asm/bank4/tektite-boulder.asm#L179)

**Behaviour**
- Two states: 0 on the ground until `ObjTimer` is 0; 1 in the air. `Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](../c/bank4/tektite-boulder.c#L105)]
- At take-off it turns at most 45 degrees (toward the chase target when the turn rule allows) and, if the direction has no horizontal part, adds left or right toward the target's X: every jump is sideways or diagonal. `Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](../c/bank4/tektite-boulder.c#L105)], `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)]
- In the air X changes exactly 1 pixel per frame; tiles are ignored. [`Jumper_Update@MoveX`](../asm/bank4/tektite-boulder.asm#L308)
- Vertical start speed: blue -3 px/frame, red -4; falling speed capped at 2 px/frame. [`Jumper_StartSpeedsWholeY`](../asm/bank4/tektite-boulder.asm#L143), `Jumper_MoveY` [[asm](../asm/bank4/tektite-boulder.asm#L483) · [c](../c/bank4/tektite-boulder.c#L237)]
- Gravity in 1/256 px/frame per frame: blue `$40` (`$30` on up-diagonals), red `$80` (`$50` on up-diagonals). [`Jumper_YAccelerations`](../asm/bank4/tektite-boulder.asm#L131)
- A jump aims 0 (sideways), `$20` pixels lower (down-diagonal) or `$20` higher (up-diagonal) than it began and ends on the first frame the Tektite is not rising and is within 3 pixels of that height. [`Jumper_TargetYOffsets`](../asm/bank4/tektite-boulder.asm#L122), [`Jumper_Update@MoveX`](../asm/bank4/tektite-boulder.asm#L308)
- Jump length computed from the tables: blue 29 frames sideways (rising 24 pixels), 45 down-diagonal, 16 up-diagonal; red 20 (rising 20 pixels), 36, 13. [`Jumper_YAccelerations`](../asm/bank4/tektite-boulder.asm#L131), `Jumper_MoveY` [[asm](../asm/bank4/tektite-boulder.asm#L483) · [c](../c/bank4/tektite-boulder.c#L237)]
- Wait after landing: blue `$20`-`$FF` frames; red `$00`-`$7F` frames, or `$00`-`$0F` when `Random+1,X` >= `$A0` (3 in 8). [`Jumper_Update@Landed`](../asm/bank4/tektite-boulder.asm#L340)
- At a room bound the direction is reversed and a new jump starts from where it is; a bound hit on two frames in a row flips left and right instead. `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)], `Jumper_Update@SetUpJump` [[asm](../asm/bank4/tektite-boulder.asm#L221) · [c](../c/bank4/tektite-boulder.c#L80)]

**Spawn**
- First quest rooms: blue `$4A`, `$79`, `$7A`; red `$0C`, `$0D`, `$1A`, `$1E`, `$2C`, `$74`, `$76`. [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)
- Init: random direction right, left, down-right or up-left; the spawn cloud's first step lasts 4, 8, `$14` or `$28` frames (direction x 4), then 6 + 6. `Tektite_Init` [[asm](../asm/bank4/zora-ow-inits.asm#L174) · [c](../c/bank4/zora-ow-inits.c#L111)], [`Tektite_StartDirs`](../asm/bank4/zora-ow-inits.asm#L149)

**Drops**
- Blue `$0D`: group 1 (59%). Red `$0E`: group 0 (31%). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105), [`Drop_Group0Types`](../asm/bank4/drop-items.asm#L100)

**Notes**
- The landing height is not snapped: computed from the tables a sideways jump ends 2 pixels higher than it began, so a Tektite drifts up (trace, 48 room entries of red-Tektite screens, 9164 hops: every sideways hop landed 2 pixels higher, every hop aimed `$20` lower landed 30 lower, every hop aimed `$20` higher landed 34 higher; blue Tektites of overworld room `$7A`, with Link placed by RAM writes: up-hops 33 higher). [`Jumper_Update@MoveX`](../asm/bank4/tektite-boulder.asm#L308)
- The last `$20` frames before a jump show frame image 0 without the leg animation: a visible tell. `Jumper_AnimateAndCheckCollisions` [[asm](../asm/bank4/tektite-boulder.asm#L390) · [c](../c/bank4/tektite-boulder.c#L183)]
- Steering uses the chase target, so Tektites periodically jump toward the mirrored point instead of Link. `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)]

# Leever (blue, red)

**Types**
- `$0F` Blue Leever, `$10` Red Leever; separate update routines, shared burrower drawing. Attribute `$01`. `Leever_UpdateBlue` [[asm](../asm/bank4/leever.asm#L79) · [c](../c/bank4/leever.c#L47)], `Leever_UpdateRed` [[asm](../asm/bank4/leever.asm#L252) · [c](../c/bank4/leever.c#L174)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- Blue `$40`: 4 wooden sword hits, 2 white, 1 magic. Red `$20`: 2 wooden, 1 white or magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: blue `$0100` (one heart), red `$0080` (half a heart). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Weapons**
- Mask `$00`, but Link and weapons are tested only in state 3 (fully out): in every other state a Leever cannot be hit and cannot hurt. `Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](../c/bank4/leever.c#L88)]

**Behaviour**
- Six states for both: 0 under ground (not drawn), 1 mound, 2 half out, 3 out, 4 half out, 5 mound. `Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](../c/bank4/leever.c#L88)]
- Blue state lengths: `$80`, `$20`, `$0F`, `$FF`, `$10`, `$60` frames: a 542-frame cycle with 255 frames out. [`Burrower_StateTimes`](../asm/bank4/leever.asm#L63), `Burrower_Update@CycleState` [[asm](../asm/bank4/leever.asm#L121) · [c](../c/bank4/leever.c#L68)]
- Blue moves in every state, under ground too, as a wanderer with turn rate `$A0`; q-speed per state `$08`, `$0A`, `$10`, `$20`, `$10`, `$0A` (0.125 to 0.5 px/frame). `Leever_UpdateBlue` [[asm](../asm/bank4/leever.asm#L79) · [c](../c/bank4/leever.c#L47)], [`Burrower_StateQSpeeds`](../asm/bank4/leever.asm#L57)
- Clock or stun stops a Blue Leever's movement but not its state timers: it still sinks and comes back. `Leever_UpdateBlue` [[asm](../asm/bank4/leever.asm#L79) · [c](../c/bank4/leever.c#L47)], [`Walker_Move@CheckStunned`](../asm/bank7/walker-move.asm#L87)
- Red state 0: waits until `RedLeeverLongTimer` is 0 and fewer than 2 Red Leevers are out. `Leever_UpdateRed` [[asm](../asm/bank4/leever.asm#L252) · [c](../c/bank4/leever.c#L174)], [`ActiveRedLeeverCount`](../asm/Variables.inc#L425)
- Red surfaces `$28` pixels from Link: ahead of him in the direction he faces, or behind him when `Random+1,X` >= `$C0` (1 in 4). `Leever_UpdateRed` [[asm](../asm/bank4/leever.asm#L252) · [c](../c/bank4/leever.c#L174)]
- No surfacing at Y below `$5D`, on an unwalkable tile, or when the X wrapped around the screen; the attempt repeats every frame with Link's position then. A sideways surfacing takes Link's own Y, so with Link in the top two rows (Y below `$5D`) facing left or right no Red Leever surfaces at all, and facing up only the one behind him (below) can (trace, overworld rooms `$48` and `$0B`, 8 entries, Link standing: in the top two rows facing sideways none in 11,563 frames, facing up 64, all below him; at (`$78`,`$8D`) facing sideways 109 of 149 ahead, all on his Y). `Leever_UpdateRed@CheckSafeToSpawn` [[asm](../asm/bank4/leever.asm#L374) · [c](../c/bank4/leever.c#L152)], `Leever_UpdateRed@PlaceHorizontally` [[asm](../asm/bank4/leever.asm#L318) · [c](../c/bank4/leever.c#L135)]
- Red states 1 and 2: `$10` + 8 frames emerging. State 3: runs straight at q-speed `$20` (0.5 px/frame) toward where Link stood, until an unwalkable tile or the room bound is ahead. States 4 and 5: 8 + `$10` frames sinking. [`Leever_RedStateTimes`](../asm/bank4/leever.asm#L227), [`Leever_UpdateRed@CheckStunned`](../asm/bank4/leever.asm#L409)
- Each surfacing sets `RedLeeverLongTimer` to 2: the next Red Leever surfaces 11-20 frames later at the earliest. `Leever_UpdateRed@CheckSafeToSpawn` [[asm](../asm/bank4/leever.asm#L374) · [c](../c/bank4/leever.c#L152)]
- Knockback, stun and the clock hold a Red Leever in state 3 (out, hittable); the other states run on with the clock, so Red Leevers still surface. `Leever_UpdateRed@CheckOtherStates` [[asm](../asm/bank4/leever.asm#L395) · [c](../c/bank4/leever.c#L179)], [`Leever_UpdateRed@CheckStunned`](../asm/bank4/leever.asm#L409)

**Spawn**
- No spawn cloud. Every Leever init sets `RedLeeverLongTimer` to 5 (41-50 frames before the first Red Leever can surface). `Leever_Init` [[asm](../asm/bank4/zora-ow-inits.asm#L194) · [c](../c/bank4/zora-ow-inits.c#L124)]
- A Blue Leever stays under ground (state 0) for (slot + 1) x `$10` frames before its first cycle; it starts from the room's spawn spot. `Octorok_InitFast` [[asm](../asm/bank4/zora-ow-inits.asm#L219) · [c](../c/bank4/zora-ow-inits.c#L156)], `Burrower_Update` [[asm](../asm/bank4/leever.asm#L94) · [c](../c/bank4/leever.c#L62)]
- First quest rooms: single-type rooms and the mixed lists `$66` (with Lynels) and `$67` (with Peahats). [`Spawn_ObjLists`](../asm/bank5/mode-inits-obj-lists.asm#L185), [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)

**Drops**
- Blue `$0F`: group 0 (31%). Red `$10`: group 1 (59%). [`Drop_Group0Types`](../asm/bank4/drop-items.asm#L100), [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105)

**Notes**
- The Red Leever count drops when one finishes sinking or starts dying, which lets the next one surface. `Leever_CycleRedStateAndDraw` [[asm](../asm/bank4/leever.asm#L447) · [c](../c/bank4/leever.c#L215)], `Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](../c/bank4/leever.c#L88)]
- A Red Leever never turns toward Link after surfacing: stepping off its line avoids it. [`Leever_UpdateRed@CheckStunned`](../asm/bank4/leever.asm#L409)

# Peahat

**Types**
- `$1A`. Attribute `$01`: its update draws it and chooses which collisions to test. `Peahat_Update` [[asm](../asm/bank4/flying-ghini-peahat.asm#L101) · [c](../c/bank4/flying-ghini-peahat.c#L71)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- `$20`: 2 wooden sword hits, 1 white or magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch `$0080` (half a heart), tested in every flight state. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Peahat_Update` [[asm](../asm/bank4/flying-ghini-peahat.asm#L101) · [c](../c/bank4/flying-ghini-peahat.c#L71)]
- After its touch it reverses through the opposite-direction routine, which keeps only the lowest set bit: a diagonal Peahat flies off along the opposite of its horizontal part, down-right becoming left (trace: 8 Peahats of overworld room `$1D`). `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)], `Dir_GetOpposite` [[asm](../asm/bank1/qspeed-direction-math.asm#L137) · [c](../c/bank1/qspeed-direction-math.c#L59)]

**Weapons**
- Link's weapons are tested only in flight state 5 (stopped). In states 0-4 only its touch on Link is tested: nothing can hurt, stun or push it while it flies. `Peahat_Update@DrawAndCheckCollisions` [[asm](../asm/bank4/flying-ghini-peahat.asm#L120) · [c](../c/bank4/flying-ghini-peahat.c#L80)]
- Mask `$00`: when stopped, every weapon works. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]

**Behaviour**
- Flight states: 0 speed up, 1 decide, 2 chase, 3 wander, 4 slow down, 5 stopped. [`Peahat_ControlFlight_JumpTable`](../asm/bank4/flying-ghini-peahat.asm#L147)
- Movement: speed AND `$E0` is added to a fraction each frame, 1 pixel per carry in one of 8 directions; top speed `$A0` = 0.625 px/frame; below `$20` it does not move. Tiles are ignored; a room bound reverses it. `Flyer_Move` [[asm](../asm/bank4/fairy-flyer-common.asm#L250) · [c](../c/bank4/fairy-flyer-common.c#L208)], `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)]
- State 0: speed +1 per frame from `$1F` until it reaches `$A0` (129 frames), then state 1. `Flyer_State0SpeedUp` [[asm](../asm/bank4/fairy-flyer-common.asm#L210) · [c](../c/bank4/fairy-flyer-common.c#L173)], `Flyer_FinishInit` [[asm](../asm/bank4/zora-ow-inits.asm#L256) · [c](../c/bank4/zora-ow-inits.c#L178)]
- State 1: `Random,X` >= `$B0` chase (80/256); >= `$20` wander (144/256); else slow down (32/256). `Peahat_DecideFlightState` [[asm](../asm/bank4/flying-ghini-peahat.asm#L162) · [c](../c/bank4/flying-ghini-peahat.c#L116)]
- Chase and wander: 5 turns of at most 45 degrees, `$10` frames apart (toward the chase target, or at random), then state 1 again. `Flyer_State2Chase` [[asm](../asm/bank4/fairy-flyer-common.asm#L377) · [c](../c/bank4/fairy-flyer-common.c#L310)], `Flyer_State3Wander` [[asm](../asm/bank4/fairy-flyer-common.asm#L507) · [c](../c/bank4/fairy-flyer-common.c#L446)], `Flyer_SetFlyingStateAnd6Turns` [[asm](../asm/bank4/flying-ghini-peahat.asm#L179) · [c](../c/bank4/flying-ghini-peahat.c#L128)]
- Slow down: speed -1 per frame until below `$20` (129 frames from top speed), then state 5 for `$40`-`$7F` frames, then state 0. `Flyer_State4SlowDown` [[asm](../asm/bank4/fairy-flyer-common.asm#L200) · [c](../c/bank4/fairy-flyer-common.c#L161)], `Flyer_State5Delay` [[asm](../asm/bank4/fairy-flyer-common.asm#L186) · [c](../c/bank4/fairy-flyer-common.c#L136)]
- Clock or stun: the flight code is skipped, so it hangs where it is in the state it had. `Peahat_Update` [[asm](../asm/bank4/flying-ghini-peahat.asm#L101) · [c](../c/bank4/flying-ghini-peahat.c#L71)]

**Spawn**
- No spawn cloud; starts facing up at speed `$1F`. `Peahat_Init` [[asm](../asm/bank4/zora-ow-inits.asm#L243) · [c](../c/bank4/zora-ow-inits.c#L165)]
- Its init sets the room's one top-speed byte `FlyerMaxSpeedFrac` to `$A0`. `Flyer_FinishInit` [[asm](../asm/bank4/zora-ow-inits.asm#L256) · [c](../c/bank4/zora-ow-inits.c#L178)], [`FlyerMaxSpeedFrac`](../asm/Variables.inc#L395)
- First quest rooms: single-type rooms and the mixed lists `$64` (with Lynels) and `$67` (with Leevers). [`Spawn_ObjLists`](../asm/bank5/mode-inits-obj-lists.asm#L185), [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)

**Drops**
- In no group list: group 3 (41%). `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]

**Notes**
- The only vulnerable window is the 64-127 frame stop, reached on 1 decision in 8. `Peahat_DecideFlightState` [[asm](../asm/bank4/flying-ghini-peahat.asm#L162) · [c](../c/bank4/flying-ghini-peahat.c#L116)], `Flyer_State4SlowDown` [[asm](../asm/bank4/fairy-flyer-common.asm#L200) · [c](../c/bank4/fairy-flyer-common.c#L161)]
- A boomerang hit during the stop keeps it in state 5, still vulnerable, for the whole stun: the handler that ends the stop does not run while stunned. `Peahat_Update` [[asm](../asm/bank4/flying-ghini-peahat.asm#L101) · [c](../c/bank4/flying-ghini-peahat.c#L71)], `Flyer_State5Delay` [[asm](../asm/bank4/fairy-flyer-common.asm#L186) · [c](../c/bank4/fairy-flyer-common.c#L136)]
- A clock picked up while it flies leaves it untouchable until the room is left. `Peahat_Update@DrawAndCheckCollisions` [[asm](../asm/bank4/flying-ghini-peahat.asm#L120) · [c](../c/bank4/flying-ghini-peahat.c#L80)]

# Moblin (blue, red)

**Types**
- `$03` blue, `$04` red. Attribute `$00`: the object loop draws it and tests its collisions every frame; it turns around after hitting Link. `Moblin_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L55) · [c](../c/bank4/moblin-lynel-shooting.c#L27)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- Blue `$30`: 3 wooden sword hits, 2 white, 1 magic. Red `$20`: 2 wooden, 1 white or magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch `$0080` (half a heart) for both. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Arrow (object type `$5B`) `$0080`. Any shield parries it when Link's state is `$00`-`$0F` and he faces against it. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)

**Weapons**
- Mask `$00`: every weapon hurts; the boomerang stuns. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Being hit cancels an arrow about to be shot (shoot timer forced to 0). [`Shooter_RunShootTimer@TryShootingNow`](../asm/bank4/moblin-lynel-shooting.asm#L118)

**Behaviour**
- Wanderer with turn rate `$A0` (homes on the chase target when in line on 161 of 256 random values), q-speed `$20` (0.5 px/frame). `Moblin_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L55) · [c](../c/bank4/moblin-lynel-shooting.c#L27)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- A turn sets "wants to shoot"; then the shoot timer runs `$30` frames with the Moblin standing still, and the arrow leaves at `$10` (32 frames in). `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)]
- Blue tests the flag every frame; red only on frames where `Random,X` >= `$F8` (8 of 256) while the flag is up, which depends on the turn as for the Octorok: a red Moblin shot after 31% of its flag-setting grid decisions overall, 35-45% after the walking-on turns, 9-12% after a turn between right and down or left and up, 17-25% when it kept its direction (trace, same rooms as for the Octorok). `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- Arrow: from the Moblin's position in its facing direction, q-speed `$80` (2 px/frame); tiles do not stop it; it sparks for 3 frames at the room bound and is destroyed when it harms Link. `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](../c/bank4/moblin-lynel-shooting.c#L121)]
- A parried arrow bounces for `$10` frames, harmless, then is destroyed. `MonsterShot_Bounce` [[asm](../asm/bank4/monster-shots-fireballs.asm#L209) · [c](../c/bank4/monster-shots-fireballs.c#L148)]
- Arrows count toward the limit of 4 monster shots; none is made without a free object slot. `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)]
- Clock or stun: no movement, and the arrow at `$10` is skipped. [`Walker_Move@CheckStunned`](../asm/bank7/walker-move.asm#L87), [`Shooter_RunShootTimer@SetShootTimer`](../asm/bank4/moblin-lynel-shooting.asm#L161)

**Spawn**
- Single-type rooms and the lists `$62`, `$63` (blue and red mixed) and `$6C` (with blue fast Octoroks). [`Spawn_ObjLists`](../asm/bank5/mode-inits-obj-lists.asm#L185), [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)
- Spawn cloud: first step as many frames as the slot number, then 6 + 6; in rooms with the edge attribute it walks in from a screen edge with no cloud. [`Obj_Init@NormalSpawn`](../asm/bank7/object-init-table.asm#L122), [`Obj_Init@InitMonsterFromEdge`](../asm/bank7/object-init-table.asm#L79)

**Drops**
- Blue `$03`: group 2 (41%, the row with bombs). Red `$04`: group 0 (31%). [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111), [`Drop_Group0Types`](../asm/bank4/drop-items.asm#L100)

**Notes**
- A Moblin shoots only after a turn, along the direction it then faces. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)], `Shooter_Shoot` [[asm](../asm/bank4/shoot-helpers-candle.asm#L94) · [c](../c/bank4/shoot-helpers-candle.c#L66)]

# Lynel (blue, red)

**Types**
- `$01` blue, `$02` red. Attribute `$00`: drawn and collision-tested by the object loop every frame; turns around after hitting Link. `Lynel_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L69) · [c](../c/bank4/moblin-lynel-shooting.c#L41)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- Blue `$60`: 6 wooden sword hits, 3 white, 2 magic. Red `$40`: 4 wooden, 2 white, 1 magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: blue `$0200` (2 hearts), red `$0100` (1 heart). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Sword shot (object type `$57`) `$0200` from either colour. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Only the magic shield parries the sword shot, and only when Link's state is `$00`-`$0F` and he faces against it. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)

**Weapons**
- Mask `$00`: every weapon hurts; the boomerang stuns. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Being hit cancels a sword shot about to be fired. [`Shooter_RunShootTimer@TryShootingNow`](../asm/bank4/moblin-lynel-shooting.asm#L118)

**Behaviour**
- Walks the grid at q-speed `$20` (0.5 px/frame) using the Goriya's movement routine. `Lynel_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L69) · [c](../c/bank4/moblin-lynel-shooting.c#L41)], `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- On every grid point it takes the longer of the horizontal and vertical distances to the chase target; if that is under `$51` pixels it faces the target along that axis and sets "wants to shoot", else it keeps its direction and clears the flag. `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- Shoot sequence as for the Octorok: `$30` frames standing still, the shot leaves at `$10`. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)]
- Blue tests the flag every frame; red only on frames where `Random,X` >= `$F8` (8 of 256): a 32-frame square holds such a frame in 43.7% of cases (see `# Octorok`). The flag is re-armed at every grid point within `$51` pixels of the chase target, so a red Lynel near the target (Link outside the mirror spells) gets a new 32-frame window on every square, not only after a turn. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)], `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- Sword shot: from the Lynel's position in its facing direction at q-speed `$C0` (3 px/frame); tiles do not stop it; destroyed at the room bound or on harming Link; a parried one bounces for `$10` frames. `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](../c/bank4/monster-shots-fireballs.c#L57)], `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)]
- Sword shots count toward the limit of 4 monster shots. `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)]
- Clock or stun: no movement, and the shot at `$10` is skipped. [`Walker_Move@CheckStunned`](../asm/bank7/walker-move.asm#L87), [`Shooter_RunShootTimer@SetShootTimer`](../asm/bank4/moblin-lynel-shooting.asm#L161)

**Spawn**
- Single-type rooms and the lists `$64` (with Peahats), `$65` (both colours) and `$66` (with Leevers). [`Spawn_ObjLists`](../asm/bank5/mode-inits-obj-lists.asm#L185), [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)
- Spawn cloud: first step as many frames as the slot number, then 6 + 6. [`Obj_Init@NormalSpawn`](../asm/bank7/object-init-table.asm#L122), `Obj_AnimateMetastate` [[asm](../asm/bank7/object-animation.asm#L54) · [c](../c/bank7/object-animation.c#L33)]

**Drops**
- Blue `$01`: group 2 (41%, the row with bombs). Red `$02`: in no list, group 3 (41%). [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111), `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]

**Notes**
- A blue Lynel within `$51` pixels re-arms the flag at each grid point, so it can shoot again after every square walked. `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)], `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)]

# Zora

**Types**
- `$11`. Attribute `$81`: draws itself and tests its own collisions; does not turn after hitting Link. `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- `$20`: 2 wooden sword hits, 1 white or magic; one arrow, bomb, rod hit or magic shot. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)
- HP is not kept across a dive: the object is destroyed when it submerges and a new one with `$20` is created. [`Zora_Update@DestroyIfDived`](../asm/bank4/zora-ow-inits.asm#L324), `Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](../c/bank4/zora-ow-inits.c#L53)]

**Damage to Link**
- Touch `$0080` (half a heart), only while surfaced (states 2-4). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](../c/bank4/leever.c#L88)]
- Fireball (object type `$55`) `$0080`. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Only the magic shield blocks the fireball: Link's state must be `$00`-`$0F` and he must face against its horizontal or its vertical component. The small shield never blocks it. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- The fireball is destroyed on any touch of Link, blocked or not. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]

**Weapons**
- Mask `$00`, but Link and weapons are tested only in states 2, 3 and 4 (65 frames per surfacing); the mounds of states 1 and 5 cannot be hit. `Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](../c/bank4/leever.c#L88)]
- A hit that does not kill makes it invincible for about 32 frames; knockback never moves it (its update calls no movement routine). [`Shove_Begin@SetShoveDir`](../asm/bank1/shove-knockback.asm#L215), `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)]

**Behaviour**
- It never moves. It runs the Blue Leever's state cycle: state 1 mound `$20` (32) frames; state 2 surfaced `$0F` (15); state 3 surfaced 34; state 4 surfaced `$10` (16); state 5 mound `$60` (96): 193 frames, 65 of them surfaced (trace). [`Burrower_StateTimes`](../asm/bank4/leever.asm#L63), `Burrower_Update` [[asm](../asm/bank4/leever.asm#L94) · [c](../c/bank4/leever.c#L62)]
- State 3 starts with timer `$FF`; on its third frame the Zora shoots and the timer is cut to `$20`. `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)]
- One fireball per surfacing, 17 frames after it surfaces (trace). `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)], `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)]
- The fireball appears 4 pixels right of the Zora, aims once at Link's position, holds still for `$0F` frames (already harmful), then flies straight to the room bound: 1.75 px/frame along one axis, down to 1.25 on both axes for a diagonal. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)], [`Fireball_QSpeedsX`](../asm/bank4/monster-shots-fireballs.asm#L268), [`Fireball_QSpeedsY`](../asm/bank4/monster-shots-fireballs.asm#L272)
- Fireballs are not counted in the 4-shot limit; none is made when no object slot is free. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)], `MonsterShot_Destroy` [[asm](../asm/bank4/monster-shots-fireballs.asm#L189) · [c](../c/bank4/monster-shots-fireballs.c#L120)]
- When the cycle wraps to state 0 the object is destroyed and `IsZoraActive` cleared; a new Zora is made in the same frame on another random water square. Mound to mound: 195 frames, 196 when the first search finds no water (trace). [`Zora_Update@DestroyIfDived`](../asm/bank4/zora-ow-inits.asm#L324), `Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](../c/bank4/zora-ow-inits.c#L53)]
- Damage that did not kill is lost at the dive: HP lowered to `$10` during a surfacing read `$20` on the next (trace, HP set by a RAM write). `Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](../c/bank4/zora-ow-inits.c#L53)], [`Obj_Init@FetchAttrs`](../asm/bank7/object-init-table.asm#L141)
- It shows its back for the whole surfacing when its Y >= Link's Y at the end of state 1, else its front. `Burrower_Update` [[asm](../asm/bank4/leever.asm#L94) · [c](../c/bank4/leever.c#L62)]
- Clock: its update returns at once: not drawn, cannot be hit, cannot shoot, state frozen. `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)]
- It has no stun test: a boomerang hit while surfaced does not stop the cycle or the fireball. `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)], `Burrower_Update` [[asm](../asm/bank4/leever.asm#L94) · [c](../c/bank4/leever.c#L62)]

**Spawn**
- Only in overworld rooms with bit 3 of attribute byte A; one Zora at a time; needs a free object slot (the highest free one is used). `Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](../c/bank4/zora-ow-inits.c#L53)], [`LevelBlockAttrsA`](../asm/Variables.inc#L695)
- First quest Zora rooms: `$0A` `$17` `$18` `$19` `$1A` `$1E` `$26` `$27` `$28` `$2D` `$2E` `$35` `$36` `$38` `$3E` `$3F` `$44` `$46` `$47` `$48` `$4F` `$54` `$55` `$56` `$59` `$5A` `$5F` `$65` `$69` `$6A` `$6F` `$75` `$7B` `$7C` `$7D` `$7E` `$7F`. [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)
- Position: up to 13 bytes per frame, `Random+$0D` down to `Random+1`; the first, address `$25`, lies past the 13-byte register, read 0 on every frame observed (trace) and so never qualifies: 12 random candidates. High nibble = X (`$10`-`$E0`), low nibble x `$10` = Y (`$50`-`$D0`, stored as `$5D`-`$DD`); the lower left tile of the square must be water (`$8E`-`$90`, `$92`-`$98`). [`Zora_TrySpawn@TryCandidate`](../asm/bank4/zora-ow-inits.asm#L99), [`Tile_WalkableTilesOW`](../asm/bank7/tile-collision.asm#L43)
- No spawn cloud, and never from the screen edge. [`Obj_Init_JumpTable`](../asm/bank7/object-init-table.asm#L177), `Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](../c/bank7/object-init-table.c#L30)]

**Drops**
- In no list: group 3 (41%). `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]
- A killed Zora advances `WorldKillCycle` but is not added to `RoomKillCount`. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]

**Notes**
- A killed Zora leaves `IsZoraActive` set: no Zora appears again until the room is re-entered (trace, 6 Zora screens entered on a first-quest walk, one sword-beam kill each: no Zora in the 1500 frames after any kill, against one every ~195 frames before). `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)], [`IsZoraActive`](../asm/Variables.inc#L430)
- Two wooden sword hits fit in one surfacing only if the first lands in its first half: 65 frames surfaced against about 32 frames of invincibility. [`Burrower_StateTimes`](../asm/bank4/leever.asm#L63), [`Shove_Begin@SetShoveDir`](../asm/bank1/shove-knockback.asm#L215)

# Armos

**Types**
- `$1E`. Attribute `$01`: draws itself and tests its own collisions; turns around after hitting Link. `Armos_Update` [[asm](../asm/bank4/ghini-armos.asm#L304) · [c](../c/bank4/ghini-armos.c#L175)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- `$30`: 3 wooden sword hits, 2 white, 1 magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch `$0100` (one heart), also while it fades in (on the frames it is drawn). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](../c/bank4/ghini-armos.c#L191)]

**Weapons**
- While it fades in (timer nonzero) only its touch on Link is tested: no weapon can hit it. Afterwards mask `$00`: every weapon hurts. `Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](../c/bank4/ghini-armos.c#L191)]

**Behaviour**
- Fade-in: `$3F` frames after the statue is touched, drawn on even timer values, facing down. `Armos_InitOrFlyingGhiniFadeIn` [[asm](../asm/bank4/ghini-armos.asm#L154) · [c](../c/bank4/ghini-armos.c#L99)]
- When the fade ends the statue's square becomes floor tile `$26` (or stairs) and the walking speed is picked once: q-speed `$20` (0.5 px/frame) if `Random+1,X` < `$80`, else `$60` (1.5 px/frame). `Armos_InitOrFlyingGhiniFadeIn@UseChosenTile` [[asm](../asm/bank4/ghini-armos.asm#L237) · [c](../c/bank4/ghini-armos.c#L131)]
- It walks with the Goriya's routine: on every grid point, if the longer axis distance to the chase target is under `$51` pixels it faces the target along that axis, else it keeps its direction. It never shoots. `Armos_Update` [[asm](../asm/bank4/ghini-armos.asm#L304) · [c](../c/bank4/ghini-armos.c#L175)], `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- Clock or stun: it does not move. [`Walker_Move@CheckStunned`](../asm/bank7/walker-move.asm#L87)

**Spawn**
- Made when Link, on a grid point with a direction held, is blocked by an armos statue square (tiles `$C0`-`$C3`); it appears on that square. `Spawn_CheckTouchedArmosOrGravestone` [[asm](../asm/bank1/armos-ghini-spawn.asm#L54) · [c](../c/bank1/armos-ghini-spawn.c#L35)]
- It takes the highest free object slot `$0B`-`$01`; with none free nothing happens; a square with an Armos still fading in makes no second one. The slot must also be clean, as for the gravestone (`# Ghini`). [`Spawn_CheckTouchedArmosOrGravestone@FindObjAtLocation`](../asm/bank1/armos-ghini-spawn.asm#L158), [`ObjUninitialized`](../asm/Variables.inc#L339)
- No spawn cloud and no screen-edge entry. `Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](../c/bank7/object-init-table.c#L30)]
- Secrets under an Armos at Y = `$80`: stairs in rooms `$0B` (X `$B0`), `$1C` (`$B0`), `$22` (`$30`), `$34` (`$40`), `$3D` (`$90`), `$4E` (`$A0`); the power bracelet in room `$24` (X `$E0`). [`Armos_SecretRoomIds`](../asm/bank4/ghini-armos.asm#L138), [`Armos_SecretXs`](../asm/bank4/ghini-armos.asm#L143)
- The stairs are not saved in the room flags and have no quest test: they appear each time that Armos is woken. `Armos_InitOrFlyingGhiniFadeIn` [[asm](../asm/bank4/ghini-armos.asm#L154) · [c](../c/bank4/ghini-armos.c#L99)]

**Drops**
- None: a dying Armos is changed to type `$5D` (dead dummy), a no-drop type. `Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](../c/bank4/ghini-armos.c#L191)], [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)
- Its death advances neither `WorldKillCycle` nor `RoomKillCount`. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]

**Notes**
- The kill still counts at the hit in `WorldKillCount` and `HelpDropCount`: Armos kills move the fairy and help-drop counters without moving the drop column. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)], `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- The fast Armos (q-speed `$60`, 1.5 px/frame) moves at Link's walking speed; which speed it gets is decided once, by one random byte at wake-up. `Armos_InitOrFlyingGhiniFadeIn@UseChosenTile` [[asm](../asm/bank4/ghini-armos.asm#L237) · [c](../c/bank4/ghini-armos.c#L131)], `Obj_MoveByQSpeed` [[asm](../asm/bank7/walker-move.asm#L244) · [c](../c/bank7/walker-move.c#L142)]

# Ghini (and flying Ghini)

**Types**
- `$21` Ghini, `$22` flying Ghini (released from a gravestone). Attribute `$81` for both. `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](../c/bank4/ghini-armos.c#L39)], `Ghini_UpdateFlying` [[asm](../asm/bank4/flying-ghini-peahat.asm#L45) · [c](../c/bank4/flying-ghini-peahat.c#L24)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- Ghini `$90`: 9 wooden sword hits, 5 white, 3 magic. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)
- Flying Ghini: its HP nibble (`$F`) is never used, because no weapon is tested against it. `Ghini_DrawAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L91) · [c](../c/bank4/ghini-armos.c#L61)]

**Damage to Link**
- Touch `$0100` (one heart) for both; a flying Ghini also on the drawn frames of its fade-in. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Ghini_FinishFlyingFadeIn` [[asm](../asm/bank4/ghini-armos.asm#L286) · [c](../c/bank4/ghini-armos.c#L159)]

**Weapons**
- Ghini: mask `$00`, every weapon hurts, the boomerang stuns. `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](../c/bank4/ghini-armos.c#L39)]
- Flying Ghini: immune to everything; it cannot be hurt, stunned or pushed. It dies only when a Ghini dies. `Ghini_UpdateFlying` [[asm](../asm/bank4/flying-ghini-peahat.asm#L45) · [c](../c/bank4/flying-ghini-peahat.c#L24)], `Ghini_DrawAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L91) · [c](../c/bank4/ghini-armos.c#L61)]

**Behaviour**
- Ghini: wanderer with turn rate `$FF` at q-speed `$20` (0.5 px/frame): on every grid point it faces the chase target if that is less than 9 pixels off on one axis; otherwise it turns perpendicular toward the target when its turn timer is 0. `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](../c/bank4/ghini-armos.c#L39)], `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- Ghini with the clock or stunned: it does not move. `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)]
- When a Ghini starts dying, every flying Ghini in slots `$0B`-`$01` is set dying (metastate `$11`) in the same frame. `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](../c/bank4/ghini-armos.c#L39)]
- Flying Ghini: fades in for `$3F` frames, then flies like a Peahat: speed up from `$1F` to top speed `$A0` (0.625 px/frame), 8 directions, tiles ignored. `Armos_InitOrFlyingGhiniFadeIn` [[asm](../asm/bank4/ghini-armos.asm#L154) · [c](../c/bank4/ghini-armos.c#L99)], `Flyer_FinishInit` [[asm](../asm/bank4/zora-ow-inits.asm#L256) · [c](../c/bank4/zora-ow-inits.c#L178)]
- Flying decide state: `Random,X` >= `$A0` chase (96/256); >= `$08` wander (152/256); else slow down and stop `$40`-`$7F` frames (8/256). `Ghini_DecideFlightState` [[asm](../asm/bank4/flying-ghini-peahat.asm#L83) · [c](../c/bank4/flying-ghini-peahat.c#L56)]
- Flying Ghini with the clock: frozen in place; the stun timer is not tested. `Ghini_UpdateFlying` [[asm](../asm/bank4/flying-ghini-peahat.asm#L45) · [c](../c/bank4/flying-ghini-peahat.c#L24)]

**Spawn**
- Ghini: one per room in first quest rooms `$20`, `$21`, `$30`, `$31`, `$40`, `$41`; spawn cloud first step (slot + 1) x `$10` frames. [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66), `Octorok_InitSlowOrGhini` [[asm](../asm/bank4/zora-ow-inits.asm#L204) · [c](../c/bank4/zora-ow-inits.c#L147)]
- Flying Ghini: made when Link, on a grid point with a direction held, is blocked by a gravestone square (tiles `$BC`-`$BF`), in the highest free slot. It appears on the touched square: the offsets added to Link's position by his facing (right X + `$10`, down Y + `$13`, left X - `$10`, up Y - 5, with X snapped to the square's column for vertical pushes) undo exactly where he stops against it. Pushing up, Link stops with his upper body inside the square (his Y 5 below its top), so the ghost overlaps him by 11 pixels and hurts him on the same frame; pushing left it appears 16 pixels from him, clear of him (trace in play, overworld room `$21`, left and up pushes; right and down from the code). Wake the ghosts from the side. [`Spawn_CheckTouchedArmosOrGravestone@ChooseObjType`](../asm/bank1/armos-ghini-spawn.asm#L177), [`Spawn_TouchedSquareOffsetsX`](../asm/bank1/armos-ghini-spawn.asm#L36), [`Spawn_TouchedSquareOffsetsY`](../asm/bank1/armos-ghini-spawn.asm#L40)
- A blocked push against a gravestone gives a flying Ghini every time, with no counter and no roll, as long as the highest free slot is clean (`ObjUninitialized` set) and nothing stands exactly on that square. A slot freed by zeroing only its type (the whirlwind's drop-off, a dying Goriya's boomerang) is not clean and refuses the spawn; the same rule holds for the Armos. `Spawn_CheckTouchedArmosOrGravestone` [[asm](../asm/bank1/armos-ghini-spawn.asm#L54) · [c](../c/bank1/armos-ghini-spawn.c#L35)], [`ObjUninitialized`](../asm/Variables.inc#L339), `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](../c/bank1/whirlwind.c#L65)]

**Drops**
- Both types: group 1 (59%). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105)
- Flying Ghinis killed by the Ghini's death each go through the drop code (kill cycle +1, `RoomKillCount` +1, own random test) but are not counted in `WorldKillCount` or `HelpDropCount`. So with `WorldKillCount` at 15, the Ghini's kill makes it `$10` and every death that ends meanwhile, its own and each flying Ghini's, drops a fairy (trace, overworld room `$21`, `WorldKillCount` set to 15 by a RAM write: five flying Ghinis and the Ghini, six fairies). The 15 kills must come from other rooms, since flying Ghinis cannot be hurt (trace in play: the Ghini killed with 3-4 ghosts out raised the count by 1 only, and each death rolled its own drop at that count). `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)], `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

**Notes**
- A flying Ghini still fading in when the Ghini dies survives: its init keeps running until the fade ends and then resets the metastate. `Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](../c/bank7/object-update-table.c#L26)], `Ghini_FinishFlyingFadeIn` [[asm](../asm/bank4/ghini-armos.asm#L286) · [c](../c/bank4/ghini-armos.c#L159)]
- Killing the room's one Ghini removes every released flying Ghini at once; with it dead, later ones cannot be killed at all. `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](../c/bank4/ghini-armos.c#L39)]

# Boulder

**Types**
- `$1F` boulder spawner (invisible, no collisions), `$20` Boulder. Attribute `$81`. `Boulder_UpdateSpawner` [[asm](../asm/bank4/tektite-boulder.asm#L62) · [c](../c/bank4/tektite-boulder.c#L56)], `Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](../c/bank4/tektite-boulder.c#L105)], [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- HP nibble `$F` for both, never used: no weapon is tested against either. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107), [`Jumper_AnimateAndCheckCollisions@DrawBoulder`](../asm/bank4/tektite-boulder.asm#L423)

**Damage to Link**
- Boulder touch `$0080` (half a heart). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200), `Obj_DrawNotMirroredAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L132) · [c](../c/bank4/ghini-armos.c#L82)]

**Weapons**
- None works: a Boulder only tests its touch on Link, so it cannot be hurt, stunned or pushed. [`Jumper_AnimateAndCheckCollisions@DrawBoulder`](../asm/bank4/tektite-boulder.asm#L423)

**Behaviour**
- Spawner: when its timer is 0, fewer than 3 Boulders are alive and an object slot is free, it makes a Boulder at Y = `$40` with a random X in the half of the screen that holds the chase target, then waits 0-`$1F` frames. `Boulder_UpdateSpawner` [[asm](../asm/bank4/tektite-boulder.asm#L62) · [c](../c/bank4/tektite-boulder.c#L56)]
- With 3 Boulders alive the spawner waits a random 0-`$FF` frames; with no free slot it retries every frame. [`Boulder_UpdateSpawner@RandomizeTimer`](../asm/bank4/tektite-boulder.asm#L111)
- A new Boulder sits at the top for 4, 8, `$14` or `$28` frames, then bounces without pause. `Boulder_Init` [[asm](../asm/bank4/zora-ow-inits.asm#L164) · [c](../c/bank4/zora-ow-inits.c#L99)], [`Jumper_Update@Landed`](../asm/bank4/tektite-boulder.asm#L340)
- Each bounce: start speed -2 px/frame, gravity `$60`/256 px/frame per frame, falling speed capped at 2, X 1 pixel per frame, aimed `$20` pixels lower; computed from the tables it lasts 29 frames and rises 9 pixels first. [`Jumper_StartSpeedsWholeY`](../asm/bank4/tektite-boulder.asm#L143), [`Jumper_YAccelerations`](../asm/bank4/tektite-boulder.asm#L131), [`Jumper_TargetYOffsets`](../asm/bank4/tektite-boulder.asm#L122)
- Before each bounce it turns at most 45 degrees toward the chase target; its direction always keeps the down bit, so it only chooses left or right. `Jumper_PointBoulderDownward` [[asm](../asm/bank4/tektite-boulder.asm#L461) · [c](../c/bank4/tektite-boulder.c#L223)], `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)]
- Only the left and right room bounds reverse it; it is destroyed at Y >= `$F0`, which frees its place in the count of 3. `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)], [`Jumper_AnimateAndCheckCollisions@DrawBoulder`](../asm/bank4/tektite-boulder.asm#L423)
- Clock: Boulders hang in the air; the spawner is not stopped by the clock. [`Jumper_Update@CheckStunned`](../asm/bank4/tektite-boulder.asm#L179), `Boulder_UpdateSpawner` [[asm](../asm/bank4/tektite-boulder.asm#L62) · [c](../c/bank4/tektite-boulder.c#L56)]

**Spawn**
- First quest rooms with a spawner: `$03`, `$08`, `$16`, `$17`, `$18`, `$19`. [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)
- The spawner's init zeroes the Boulder count; neither type has a spawn cloud. `Boulder_InitSpawner` [[asm](../asm/bank4/zora-ow-inits.asm#L156) · [c](../c/bank4/zora-ow-inits.c#L89)], `Boulder_Init` [[asm](../asm/bank4/zora-ow-inits.asm#L164) · [c](../c/bank4/zora-ow-inits.c#L99)]

**Drops**
- None: neither type can die. [`Jumper_AnimateAndCheckCollisions@DrawBoulder`](../asm/bank4/tektite-boulder.asm#L423)

**Notes**
- Boulders fall on the side of the screen the chase target is on: X < `$80` or X >= `$80`. `Boulder_UpdateSpawner` [[asm](../asm/bank4/tektite-boulder.asm#L62) · [c](../c/bank4/tektite-boulder.c#L56)]
- Each Boulder takes one of the object slots `$01`-`$0B`, the pool the Zora and monster shots also need (rooms `$17`-`$19` have both a spawner and a Zora). `Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](../c/bank7/object-stubs-destroy-monster.c#L168)], `Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](../c/bank4/zora-ow-inits.c#L53)]

# Keese (blue, red, black)

An 8-way flyer with no tile collision. All three colours run the same update; only the start speed differs.

**Types**
- `$1B` blue, `$1C` red, `$1D` black; one update routine for all three. `Keese_Update` [[asm](../asm/bank4/bubble-keese.asm#L163) · [c](../c/bank4/bubble-keese.c#L117)] [`Obj_Update_JumpTable`](../asm/bank7/object-update-table.asm#L174)
- Blue uses its own init; red and black call the blue init and then raise the start speed. `Keese_InitBlue` [[asm](../asm/bank4/bubble-keese.asm#L57) · [c](../c/bank4/bubble-keese.c#L49)] `Keese_InitRedOrBlack` [[asm](../asm/bank4/bubble-keese.asm#L77) · [c](../c/bank4/bubble-keese.c#L63)]

**HP**
- HP nibble 0 for all three: `ObjHP` starts at `$00`. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: table byte `$80` = half a heart (`$0080`) with no ring; each ring grade halves it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- Attribute byte `$81` (bit `$80`): a Keese does not reverse direction after touching Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Weapons**
- Any weapon hit that reaches the damage routine kills: the death test is "HP < damage or HP - damage = 0", true for HP 0 even with damage 0. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- The boomerang therefore kills a Keese (damage 0), on its way out or back. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Sword, sword beam, bomb blast, arrow, fire, rod and magic shot all kill in one hit. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Invincibility mask `$00`: the mask array is zeroed on room entry and no Keese code writes it. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)
- Knockback is cancelled at the end of every update: a Keese is never shoved. `Keese_Update` [[asm](../asm/bank4/bubble-keese.asm#L163) · [c](../c/bank4/bubble-keese.c#L117)]

**Behaviour**
- Flight states (`Flyer_ObjFlyingState`): 0 speed up, 1 decide, 2 chase, 3 wander, 4 slow down, 5 wait. [`Keese_ControlFlight_JumpTable`](../asm/bank4/bubble-keese.asm#L191)
- Init: one of 8 directions by `Random,X AND 7`; flight state 0; start speed `$1F` (blue) or `$7F` (red, black). `Keese_InitBlue` [[asm](../asm/bank4/bubble-keese.asm#L57) · [c](../c/bank4/bubble-keese.c#L49)] `Keese_InitRedOrBlack` [[asm](../asm/bank4/bubble-keese.asm#L77) · [c](../c/bank4/bubble-keese.c#L63)]
- Top speed byte `$C0` = 0.75 px/frame (a diagonal moves 1 pixel on both axes per step); it is one byte shared by every flyer in the room. [`FlyerMaxSpeedFrac`](../asm/Variables.inc#L395) `Flyer_Move` [[asm](../asm/bank4/fairy-flyer-common.asm#L250) · [c](../c/bank4/fairy-flyer-common.c#L208)]
- State 0: speed +1 per frame until `(speed AND $E0)` reaches the top speed: `$A1` frames for blue, `$41` for red and black, on the first acceleration. `Flyer_State0SpeedUp` [[asm](../asm/bank4/fairy-flyer-common.asm#L210) · [c](../c/bank4/fairy-flyer-common.c#L173)]
- State 1 reads `Random+1,X`: `>= $A0` (96/256) chase, `$20`-`$9F` (128/256) wander, `< $20` (32/256) slow down; it loads a turn counter of 6. `Flyer_KeeseDecideState` [[asm](../asm/bank4/bubble-keese.asm#L205) · [c](../c/bank4/bubble-keese.c#L153)]
- State 2 (chase): 5 turns of at most 45 degrees toward the chase target (`ChaseTargetX/Y`, not always Link), `$10` frames apart, then state 1. `Flyer_State2Chase` [[asm](../asm/bank4/fairy-flyer-common.asm#L377) · [c](../c/bank4/fairy-flyer-common.c#L310)] `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)]
- State 3 (wander): 5 random turns `$10` frames apart (80/256 counter-clockwise, 80/256 clockwise, 96/256 none), then state 1. `Flyer_State3Wander` [[asm](../asm/bank4/fairy-flyer-common.asm#L507) · [c](../c/bank4/fairy-flyer-common.c#L446)] `Dir_TurnObjRandomly8` [[asm](../asm/bank4/fairy-flyer-common.asm#L527) · [c](../c/bank4/fairy-flyer-common.c#L464)]
- State 4: speed -1 per frame until below `$20` (`$A1` frames from `$C0`); then `ObjTimer` = random `$40`-`$7F` frames and state 5. `Flyer_State4SlowDown` [[asm](../asm/bank4/fairy-flyer-common.asm#L200) · [c](../c/bank4/fairy-flyer-common.c#L161)]
- State 5: the Keese rests (below speed `$20` nothing moves) until `ObjTimer` is 0, then state 0. `Flyer_State5Delay` [[asm](../asm/bank4/fairy-flyer-common.asm#L186) · [c](../c/bank4/fairy-flyer-common.c#L136)]
- After the first slow-down every Keese restarts from speed `$1F`, so red and black are faster only on their first acceleration. `Flyer_State4SlowDown` [[asm](../asm/bank4/fairy-flyer-common.asm#L200) · [c](../c/bank4/fairy-flyer-common.c#L161)]
- Only the room bounds stop it: crossing one reverses its direction (180 degrees). `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)]
- While `InvClock` or `ItemLiftTimer` is nonzero the Keese neither runs its flight state nor moves; collisions are still tested. `Keese_Update` [[asm](../asm/bank4/bubble-keese.asm#L163) · [c](../c/bank4/bubble-keese.c#L117)]

**Spawn**
- Made on room entry from the room's monster list, with a spawn cloud. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- Every cellar (mode 9) gets four blue Keese in object slots `$01`-`$04`, whatever the room data says. All four start on Y `$9D`, at X `$20`, `$60`, `$90`, `$D0`: the Y table is indexed by `RoomObjCount`, which is 0 in a cellar, instead of the slot (trace: all 72 cellar entries of a first-quest walk, levels 1-9). `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)] [`Mode9Cellar_KeeseXs`](../asm/bank5/spawn-positions.asm#L44) [`Mode9Cellar_KeeseYs`](../asm/bank5/spawn-positions.asm#L49)
- Red Keese are made by a Vire that splits (up to two, type `$1C`); no level block in `docs/` lists type `$1C`. `Vire_Update` [[asm](../asm/bank4/vire.asm#L51) · [c](../c/bank4/vire.c#L27)]
- Black Keese (`$1D`) appear only in the Q2 level blocks (`docs/levelblock-uw-*-q2.md`). `Keese_InitRedOrBlack` [[asm](../asm/bank4/bubble-keese.asm#L77) · [c](../c/bank4/bubble-keese.c#L63)]

**Drops**
- Never drop anything: `$1B`, `$1C` and `$1D` are in the no-drop list. [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)

**Notes**
- Kills: every Keese death adds 1 to `WorldKillCount` and `HelpDropCount` when the killing hit lands. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- A blue or black Keese death advances `WorldKillCycle` (the drop table column) and `RoomKillCount`; a red Keese (`$1C`) death advances neither. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- The flying Gleeok head is initialized through the blue Keese init. `Keese_InitBlue` [[asm](../asm/bank4/bubble-keese.asm#L57) · [c](../c/bank4/bubble-keese.c#L49)]
- A turn toward the chase target tries counter-clockwise, straight and clockwise, and falls back to one step clockwise: of the 40 pairs of facing and target direction that need a turn, 36 turn clockwise, 12 of them the long way round, and every turn toward a target above the flyer is clockwise (trace, 35 room entries with Keese or Peahats, Link walking: 1037 of 1042 turn chances matched, the 5 others on lag frames; 558 clockwise and 42 counter-clockwise turns, none counter-clockwise toward a target above). Peahats and flying Ghinis chase with the same routine. `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)] `Flyer_State2Chase` [[asm](../asm/bank4/fairy-flyer-common.asm#L377) · [c](../c/bank4/fairy-flyer-common.c#L310)]
- After a dropped fairy sets `FlyerMaxSpeedFrac` to `$A0`, a Keese already cruising at `$C0` can no longer slow down: the slow-down state compares the speed with the same byte and returns to state 1 after one step while the speed AND `$E0` is still `$A0` or more, so the Keese flies on at `$A0`-`$BF` and practically never rests again during the visit (trace, level 5 room `$27`, the fairy forced by RAM writes (`WorldKillCount` set to `$0F`, a Pols Voice moved onto Link's row) before an arrow kill: with the fairy the Keese never landed in 4000 frames; without it they rested 635 frames; not reached on a first-quest walk). The fairy accelerates only in its first 32 frames, so a later `$C0` written by a Keese init does not speed it up. `Flyer_State4SlowDown` [[asm](../asm/bank4/fairy-flyer-common.asm#L200) · [c](../c/bank4/fairy-flyer-common.c#L161)] `Flyer_CompareMaxSpeed` [[asm](../asm/bank4/fairy-flyer-common.asm#L234) · [c](../c/bank4/fairy-flyer-common.c#L193)] `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](../c/bank4/fairy-flyer-common.c#L45)]

# Gel

The small blob. Type `$15` is placed by rooms; type `$14` is the child a Zol splits into.

**Types**
- `$14` child Gel (from a Zol), `$15` Gel; one update routine. `Gel_Update` [[asm](../asm/bank4/zol-gel.asm#L244) · [c](../c/bank4/zol-gel.c#L182)]
- Attribute byte `$43`: drawn and collided at half width (middle point X + 4, Y + 8). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](../c/bank1/monster-collisions.c#L105)]

**HP**
- HP nibble 0 for both: `ObjHP` starts at `$00`. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: table byte `$80` = half a heart (`$0080`) with no ring; each ring grade halves it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- After touching Link a Gel reverses its direction (attribute bit `$80` clear). `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Weapons**
- Any weapon hit kills, including the boomerang's damage 0 (HP 0 meets "HP - damage = 0"). `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Invincibility mask `$00`: zeroed on room entry, never written by Gel or Zol code. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)
- A Gel tests collisions in every state, the start-up dash of a child included. `Gel_Update` [[asm](../asm/bank4/zol-gel.asm#L244) · [c](../c/bank4/zol-gel.c#L182)] `Gel_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L446) · [c](../c/bank4/zol-gel.c#L279)]

**Behaviour**
- State 2 (wander): q-speed `$40` (1 px/frame), one grid square at a time as a wanderer with turn rate `$20`. `Gel_Move` [[asm](../asm/bank4/zol-gel.asm#L281) · [c](../c/bank4/zol-gel.c#L203)] `Zol_WalkAndPause` [[asm](../asm/bank4/zol-gel.asm#L350) · [c](../c/bank4/zol-gel.c#L235)]
- At each grid point it pauses `$08`, `$18`, `$28` or `$38` frames (`Random,X AND 3`); it moves again when 4 frames of the pause are left. [`Zol_PauseTimes`](../asm/bank4/zol-gel.asm#L393) `Zol_WalkAndPause` [[asm](../asm/bank4/zol-gel.asm#L350) · [c](../c/bank4/zol-gel.c#L235)]
- Child state 0 (1 frame): `ObjTimer` = 5, then state 1. `Gel_Move` [[asm](../asm/bank4/zol-gel.asm#L281) · [c](../c/bank4/zol-gel.c#L203)]
- Child state 1 (dash): q-speed `$FF` (about 4 px/frame) in its facing direction on the 4 frames the timer reads 4 to 1, unless a tile or the room boundary blocks it. `Gel_Move` [[asm](../asm/bank4/zol-gel.asm#L281) · [c](../c/bank4/zol-gel.c#L203)] `Gel_MoveSplitting` [[asm](../asm/bank4/zol-gel.asm#L403) · [c](../c/bank4/zol-gel.c#L259)]
- When the dash ends or is blocked the Gel snaps to the grid (X = (X + 8) AND `$F0`; Y = ((Y + 8) AND `$F0`) OR `$0D`) and enters state 2. `Gel_Move` [[asm](../asm/bank4/zol-gel.asm#L281) · [c](../c/bank4/zol-gel.c#L203)]
- The clock and a stun stop its walking. `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](../c/bank7/walker-move.c#L34)]

**Spawn**
- Type `$15` comes from the room's monster list with a spawn cloud and starts in state 2, skipping the dash. `Gel_Init` [[asm](../asm/bank4/zol-gel.asm#L235) · [c](../c/bank4/zol-gel.c#L169)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- Type `$14` is created in pairs by a splitting Zol, at the Zol's position, in state 0. `Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](../c/bank4/zol-gel.c#L126)] `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)]
- A child Gel first shows the spawn cloud; its update and collisions do not run until the cloud ends. `Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](../c/bank7/object-update-table.c#L26)] `Obj_AnimateMetastate` [[asm](../asm/bank7/object-animation.asm#L54) · [c](../c/bank7/object-animation.c#L33)]

**Drops**
- Never drop anything: `$14` and `$15` are in the no-drop list. [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)

**Notes**
- Every Gel death adds 1 to `WorldKillCount` and `HelpDropCount` when the hit lands. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- A child Gel (`$14`) death advances neither `WorldKillCycle` nor `RoomKillCount`; a type `$15` death advances both. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Drawn 4 pixels right of its X, sprite palette 3, image changing every 2 frames. `Gel_Update` [[asm](../asm/bank4/zol-gel.asm#L244) · [c](../c/bank4/zol-gel.c#L182)]

# Zol

The large blob. A hit that does not kill it turns it into two child Gels.

**Types**
- `$13`. `Zol_Update` [[asm](../asm/bank4/zol-gel.asm#L57) · [c](../c/bank4/zol-gel.c#L53)]

**HP**
- HP nibble 2: `ObjHP` starts at `$20`. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: table byte `$01` = one heart (`$0100`) with no ring; each ring grade halves it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- A Zol reverses its direction after touching Link (attribute byte `$01`, bit `$80` clear). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- A sliding or splitting Zol (states 1 and 2) tests no collisions: it cannot hurt Link or be hit. `Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](../c/bank4/zol-gel.c#L145)]

**Weapons**
- Damage `$20` or more kills it outright with no split: white sword `$20`, magic sword `$40` and their beams, rod swing `$20`, magic shot `$20`, arrow `$20`/`$40`, bomb `$40`. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- Damage `$10` splits it: the wooden sword, the wooden sword's beam and candle fire. [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182) `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](../c/bank1/sword-bomb-arrow-collision.c#L92)] `Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](../c/bank4/zol-gel.c#L145)]
- The split test: after the collision pass the Zol is alive (metastate 0) and its invincibility timer is nonzero, which only a damaging hit's knockback sets. `Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](../c/bank4/zol-gel.c#L145)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- The boomerang stuns it (stun timer `$10`, in 10-frame units) and does not split it: a boomerang hit starts no knockback and sets no invincibility timer. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Any weapon hit except the boomerang copies the weapon's direction into the Zol's direction before the damage. [`Damage_HandleWeaponHit@CheckZolVire`](../asm/bank1/weapon-damage-death.asm#L143)
- Invincibility mask `$00`: zeroed on room entry, never written by Zol code. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)

**Behaviour**
- State 0 (wander): q-speed `$18` (0.375 px/frame), one grid square at a time as a wanderer with turn rate `$20`. `Zol_State0Wander` [[asm](../asm/bank4/zol-gel.asm#L87) · [c](../c/bank4/zol-gel.c#L80)] `Zol_WalkAndPause` [[asm](../asm/bank4/zol-gel.asm#L350) · [c](../c/bank4/zol-gel.c#L235)]
- At each grid point it pauses `$18`, `$28`, `$38` or `$48` frames (`Random,X AND 3`); it moves again when 4 frames of the pause are left. [`Zol_PauseTimes`](../asm/bank4/zol-gel.asm#L393)
- After a splitting hit: if Link faces left or right and the Zol's (Y AND `$0F`) = `$0D`, or Link faces up or down and its (X AND `$0F`) = 0, it goes to state 1 (slide); otherwise to state 2 (split at once). `Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](../c/bank4/zol-gel.c#L145)]
- State 1 (slide): q-speed `$FF` (about 4 px/frame) in the weapon's direction until an unwalkable tile (tested at grid offset 0) or the room boundary blocks it; then state 2. `Zol_State1Slide` [[asm](../asm/bank4/zol-gel.asm#L98) · [c](../c/bank4/zol-gel.c#L92)] `Gel_MoveSplitting` [[asm](../asm/bank4/zol-gel.asm#L403) · [c](../c/bank4/zol-gel.c#L259)]
- State 2 (split): the Zol's slot is freed and two child Gels (type `$14`) are created at its position. `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)]
- The Gels face left and right when the Zol faced up or down, up and down when it faced left or right: they leave across the line of the hit. `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)]
- Each Gel first shows its spawn cloud, then dashes about 4 px/frame for up to 4 frames in its facing direction, snaps to the grid and wanders. `Gel_Move` [[asm](../asm/bank4/zol-gel.asm#L281) · [c](../c/bank4/zol-gel.c#L203)] `Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](../c/bank4/zol-gel.c#L126)]
- The clock and a stun stop its walking. `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](../c/bank7/walker-move.c#L34)]

**Spawn**
- Made on room entry from the room's monster list, with a spawn cloud; init is the common walker init. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- A split raises `RoomObjCount` by 1 (one Zol becomes two Gels). `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)]

**Drops**
- Killed outright: drop group 1 (rate `$98` = 152/256). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- Split: no drop from the Zol (its slot is freed without a death) and none from the child Gels. `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)] [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)

**Notes**
- A split Zol is not a kill: no counter moves for it, and its child Gels advance neither `WorldKillCycle` nor `RoomKillCount`. `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)] `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- A Zol killed outright advances `WorldKillCycle` and `RoomKillCount` once. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- The first Gel reuses the Zol's freed slot. If no slot in `$01`-`$0B` is free for the second, the unchecked result leaves Y = 0 and Link's `ObjState`, `ObjGridOffset` and `ObjDir` are overwritten: Link faces the second Gel's direction (right or down) and a swing in progress ends. Only a `$10` weapon (wooden sword, its beam, fire) splits Zols, so this needs one (trace, level 3 room `$7B`, 4 room entries with the wooden sword: 2 filled the table, and on the split that found no slot Link's facing changed from left to down on the split frame). `Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](../c/bank4/zol-gel.c#L126)] `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](../c/bank4/zol-gel.c#L106)]
- The Vire's state 1 is the same slide routine. `Zol_State1Slide` [[asm](../asm/bank4/zol-gel.asm#L98) · [c](../c/bank4/zol-gel.c#L92)]

# Rope

The dungeon snake: slow random walk, then a straight rush when Link lines up with it.

**Types**
- `$28`. `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)]

**HP**
- Q1: `ObjHP` = `$10`. Q2 (`QuestNumbers[CurSaveSlot]` nonzero): `$40`. The init writes it over the table value. `Rope_Init` [[asm](../asm/bank4/rope.asm#L32) · [c](../c/bank4/rope.c#L26)]

**Damage to Link**
- Touch: table byte `$80` = half a heart (`$0080`) with no ring; each ring grade halves it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- Attribute byte `$89` (bit `$80`): it does not reverse direction after touching Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Weapons**
- Q1: every damaging weapon kills in one hit (lowest damage is `$10`: wooden sword, its beam, fire). `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] `Rope_Init` [[asm](../asm/bank4/rope.asm#L32) · [c](../c/bank4/rope.c#L26)]
- Q2 (HP `$40`): one hit of the magic sword, a bomb or a silver arrow (`$40`); two of the white sword, rod, magic shot or wooden arrow (`$20`); four of the wooden sword or fire (`$10`). `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] `Rope_Init` [[asm](../asm/bank4/rope.asm#L32) · [c](../c/bank4/rope.c#L26)]
- The boomerang stuns it: stun timer `$10` (10-frame units), damage 0. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Invincibility mask `$00`: zeroed on room entry, never written by Rope code. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)
- Tested against all of Link's weapons and Link every frame, in every state. `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]

**Behaviour**
- Walks in its facing direction at q-speed `$20` (0.5 px/frame). `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)]
- While walking, each time `ObjTimer` reaches 0 it is reloaded with `Random,X AND $3F` (0-63 frames) and the Rope turns to an unblocked direction (only on a grid point). `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)] `Walker_FaceUnblockedDir` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L403) · [c](../c/bank7/walker-collision-screen-edge.c#L332)]
- Rush test, every frame at q-speed `$20` and grid offset 0: if |Link X - Rope X| < 8 it faces up (Link's Y < Rope's Y) or down; else if |Link Y - Rope Y| < 8 it faces right (Link's X >= Rope's X) or left. [`Rope_Update@CheckVertical`](../asm/bank4/rope.asm#L152)
- The rush sets q-speed `$60` (1.5 px/frame), three times the walk. [`Rope_Update@Rush`](../asm/bank4/rope.asm#L120)
- The rush test uses Link's real position (`ObjX`, `ObjY` of slot 0), not the chase target. `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)]
- A rush has no timer: it ends when the facing direction changes during a move (a blocked Rope is turned by the tile collision code); q-speed returns to `$20`. [`Rope_Update@CheckSpeed`](../asm/bank4/rope.asm#L82) `Walker_CheckTileCollision` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L89) · [c](../c/bank7/walker-collision-screen-edge.c#L33)]
- While rushing it makes no random turns. `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)]
- With the clock or while stunned it neither moves nor turns at random, but the rush test still sets its direction and q-speed. `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)]

**Spawn**
- Made on room entry from the room's monster list, with a spawn cloud; the init sets HP by quest and then runs the walker init. `Rope_Init` [[asm](../asm/bank4/rope.asm#L32) · [c](../c/bank4/rope.c#L26)] `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)]

**Drops**
- Drop group 1 (rate `$98` = 152/256). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)

**Notes**
- Q2 Ropes flash: sprite attributes = `FrameCounter AND 3`, a new palette every frame; Q1 Ropes use attributes 2. [`Rope_Update@Animate`](../asm/bank4/rope.asm#L125)
- Staying 8 or more pixels off both its row and its column never triggers a rush; the test runs only at q-speed `$20` and grid offset 0. `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](../c/bank4/rope.c#L43)]

# Stalfos

The skeleton: a plain wanderer in Q1; in Q2 it also fires sword shots.

**Types**
- `$2A`. `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](../c/bank4/stalfos.c#L28)]

**HP**
- HP nibble 2: `ObjHP` starts at `$20`, in both quests. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: table byte `$80` = half a heart (`$0080`) with no ring; each ring grade halves it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- Q2 sword shot (type `$57`): table byte `$02` = two hearts (`$0200`) with no ring. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- The sword shot is parried only by the magic shield, with Link facing against it and his state below `$10` (not swinging or using an item). [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)

**Weapons**
- One hit of damage `$20` or more kills (white or magic sword and beam, rod, magic shot, arrow, bomb); the wooden sword, its beam and fire (`$10`) need two. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- The boomerang stuns it: stun timer `$10` (10-frame units), damage 0. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Invincibility mask `$00`: zeroed on room entry, never written by Stalfos code. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)
- A weapon hit knocks it back and makes it untouchable (and harmless) for invincibility timer `$10`, about 32 frames. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]

**Behaviour**
- Wanderer with turn rate `$80` at the room-entry default q-speed `$20` (0.5 px/frame); Q1 code never writes its speed. `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](../c/bank4/stalfos.c#L28)] [`Room_EnterCommon@ResetObjLoop`](../asm/bank5/enter-room.asm#L265)
- On a grid point, with chance about 129/256, it turns toward the chase target if that is within 8 pixels on one axis; otherwise it turns only when its turn timer is 0, perpendicular to its facing, toward the target. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- With the clock or while stunned it does not move; collisions are still tested. `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)] `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](../c/bank4/stalfos.c#L28)]
- Q1: never shoots; the update returns after drawing. `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](../c/bank4/stalfos.c#L28)]
- Q2: with the shoot timer at 0, a shot sequence starts only on a frame where `Random,X >= $F8` (8/256), its invincibility timer is 0 and "wants to shoot" is set (it turned on its last grid point; how long the flag stays up after each kind of turn: see `# Octorok`). [`Stalfos_Update@PrepareToShoot`](../asm/bank4/stalfos.asm#L65) `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- Q2 sequence: `ObjShootTimer` = `$30`, -1 per frame; the Stalfos stands still (q-speed 0) while it runs; the shot leaves when the timer reads `$10`, `$20` frames after the start. [`Stalfos_Update@SetShootTimer`](../asm/bank4/stalfos.asm#L88)
- The shot is a sword shot (type `$57`) from the Stalfos's position in its facing direction at q-speed `$C0` (3 px/frame). `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](../c/bank4/stalfos.c#L28)] `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)]
- No shot if the clock is held or the Stalfos is stunned on the frame the timer reads `$10`; the timer still runs out. [`Stalfos_Update@SetShootTimer`](../asm/bank4/stalfos.asm#L88)
- A weapon hit (invincibility timer nonzero) zeroes the shoot timer and cancels the sequence. [`Stalfos_Update@PrepareToShoot`](../asm/bank4/stalfos.asm#L65)
- The shot fails with no free slot in `$01`-`$0B` or with 4 counted monster shots already in flight. `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)] [`Stalfos_Update@CheckResult`](../asm/bank4/stalfos.asm#L120)
- The sword shot ends at the room boundary or when it harms Link; tiles do not stop it. `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](../c/bank4/monster-shots-fireballs.c#L57)]

**Spawn**
- Made on room entry from the room's monster list, with a spawn cloud; init is the common walker init. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- A Stalfos in object slot 1 carries the room item: the item is drawn on it and moves with it. `Item_MoveAndDrawRoomItem` [[asm](../asm/bank7/room-item-draw.asm#L65) · [c](../c/bank7/room-item-draw.c#L68)]

**Drops**
- Drop group 1 (rate `$98` = 152/256). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- A Stalfos in object slot 1 never drops anything: its slot is freed before the counters are read, so a pending help drop waits for the next death, but a 16th kill made on it loses the fairy (trace, level 1 room `$33`: the slot-1 Stalfos killed as kill 16 dropped nothing). `Drop_SetUpItem@Found` [[asm](../asm/bank4/drop-items.asm#L206) · [c](../c/bank4/drop-items.c#L109)]

**Notes**
- A Q2 Stalfos standing still is in a shot sequence: hitting it before the timer reads `$10` cancels the shot. [`Stalfos_Update@PrepareToShoot`](../asm/bank4/stalfos.asm#L65)

# Goriya (blue, red)

A walker that throws a boomerang and stands still until it comes back. Lynel and Armos reuse its movement routine.

**Types**
- `$05` blue (sprite palette 1), `$06` red (sprite palette 2); one update routine. `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)] [`Obj_Update_JumpTable`](../asm/bank7/object-update-table.asm#L174)
- The hungry Grumble Goriya is a different object (type `$36`) with its own code. `Grumble_Update` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L106) · [c](../c/bank7/object-stubs-destroy-monster.c#L105)]

**HP**
- Blue: nibble 5, `ObjHP` `$50`. Red: nibble 3, `ObjHP` `$30`. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: blue `$01` = one heart (`$0100`); red `$80` = half a heart (`$0080`), with no ring; each ring grade halves it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- The boomerang (type `$5C`), from either colour: `$01` = one heart with no ring. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Any shield (small or magic) parries the boomerang when Link faces against its direction and his state is below `$10` (not swinging or using an item). [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- The boomerang can touch Link only while flying out (state `$1x`), and is tested against him only every other frame. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)] `Boomerang_AnimateAndCheckCollision` [[asm](../asm/bank7/boomerang-return-draw.asm#L199) · [c](../c/bank7/boomerang-return-draw.c#L109)]
- A Goriya reverses its direction after touching Link (attribute byte `$00`, bit `$80` clear). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Weapons**
- Every weapon damages it; hits to kill blue / red: wooden sword or fire (`$10`) 5 / 3; white sword, rod, magic shot, wooden arrow (`$20`) 3 / 2; magic sword, bomb, silver arrow (`$40`) 2 / 1. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)
- Link's boomerang stuns it: stun timer `$10` (10-frame units), damage 0; a stunned Goriya neither moves nor throws, and its touch does not hurt. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Invincibility mask `$00`: zeroed on room entry, never written by Goriya code. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)
- Attribute `$00`: the play-mode object loop, not the Goriya's update, draws it and runs its collision pass, so it can be hit while waiting for its boomerang. [`Mode5Play_UpdateWorld@LoopObject`](../asm/bank7/mode5-play-update.asm#L198)
- While it waits for its boomerang its update returns before the walker routine, which is what plays a knockback: a hit's shove is held until the catch and then played as any shove (one across its facing, caught between grid points, is dropped). Meanwhile it stands still, a fixed target once its invincibility ends (trace, level 2 room `$1E`, 4 room entries: 29 hits on waiting Goriyas that lived all held still to the catch; the 24 along its facing slid 60-68 pixels, less into blocks; the 5 across its facing between grid points lost the knockback). `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)] `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](../c/bank7/walker-move.c#L34)] `Shove_Update` [[asm](../asm/bank7/shove.asm#L55) · [c](../c/bank7/shove.c#L28)]

**Behaviour**
- Walks the grid at the room-entry default q-speed `$20` (0.5 px/frame). `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)] [`Room_EnterCommon@ResetObjLoop`](../asm/bank5/enter-room.asm#L265)
- On every grid point it takes |dx| and |dy| to the chase target; if the longer one (dy on a tie) is below `$51` pixels it faces the target along that axis and sets "wants to shoot"; otherwise it clears the flag and keeps its facing. `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- Blue throws on the first frame its `ObjTimer` is 0 while it wants to shoot. The test runs every frame, not only on grid points, so a throw can come mid-square, the moment the cool-down after the last catch (48, 80 or 112 frames) ends while the flag is still up from the last grid point. Red in addition needs `Random,X` to be `$23` or `$77` on that frame: over the random generator's period every byte value but `$00` comes 128 times in 32767 frames, so 256/32767 per frame, and a 32-frame window holds such a frame in 22.3% of cases (trace, 59 room entries of every Goriya room, Link standing: red Goriyas threw on 0.68% of their ready frames, 19% over a 31-frame square; blue gaps from catch to throw, 2438 of them, never under 48 frames and bunched at 48-63, 80-95 and 112-127, 60% of the throws between grid points). `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)] [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279)
- No throw with the clock, while stunned, without a free slot in `$01`-`$0B`, or with 4 counted monster shots in flight. `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)] `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)]
- The boomerang starts at the Goriya's position and facing: state `$10`, q-speed `$A0` (2.5 px/frame), range `$51` pixels, no spawn cloud. `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)]
- After a throw the Goriya's state is `$80` and its update returns at once every frame: it stands still until the boomerang is caught. `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- Boomerang flight: out to the range (only the room bounds block it, not tiles), then `$10` frames at 1 px/frame, `$10` frames returning at half speed, then full speed (2 px/frame on an axis) back to the thrower. `Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](../c/bank7/boomerang-arrow-food.c#L90)] `Boomerang_UpdateSlowAndReturn` [[asm](../asm/bank7/boomerang-return-draw.asm#L52) · [c](../c/bank7/boomerang-return-draw.c#L47)]
- A boomerang that touches Link (harmed or parried) or a room bound becomes a spark for 3 frames, then returns at full speed. `Boomerang_DrawAndCheckCollision` [[asm](../asm/bank7/boomerang-return-draw.asm#L217) · [c](../c/bank7/boomerang-return-draw.c#L129)] `Boomerang_HandleBlockedOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L404) · [c](../c/bank7/boomerang-arrow-food.c#L203)]
- Caught when within 8 pixels of the thrower on both axes: thrower's state = 0 and its `ObjTimer` = `$30`, `$50` or `$70` frames (boomerang slot's `Random,X` < `$30`, < `$70`, else) before the next throw. [`Boomerang_UpdateSlowAndReturn@MonsterCatches`](../asm/bank7/boomerang-return-draw.asm#L141)

**Spawn**
- Made on room entry from the room's monster list, with a spawn cloud; init is the common walker init. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]

**Drops**
- Red (`$06`): drop group 2 (rate `$68` = 104/256; the group with bombs). [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- Blue (`$05`): in no list, so drop group 3 (rate `$68`). `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)

**Notes**
- A Goriya killed while its boomerang is out has the boomerang's slot emptied in the same call. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- That removal does not decrement `MonsterShotCount`, while a caught boomerang does: each such kill uses up one of the room's 4 counted shots until the next room entry zeroes the count. A kill on the frame of the catch costs nothing, since the catch has already given the shot back (trace, level 2 room `$1E` entered on a first-quest walk, wooden sword: after four Goriyas were killed while waiting the count stayed at 4 with no boomerang out, and the fifth threw nothing in 2400 frames; in another entry one kill fell on the catch frame, the count ended at 3 and the survivor threw). `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `MonsterShot_DestroyCounted` [[asm](../asm/bank4/monster-shots-fireballs.asm#L198) · [c](../c/bank4/monster-shots-fireballs.c#L134)] [`MonsterShotCount`](../asm/Variables.inc#L295)
- The "waiting for the boomerang" test is skipped when the object in the next slot (X + 1) is an Armos: the code reads `ObjType+1,X`. `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](../c/bank4/goriya.c#L38)]
- Lynel and Armos call the same routine for movement and aiming; only types `$05` and `$06` throw. `Lynel_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L69) · [c](../c/bank4/moblin-lynel-shooting.c#L41)] `Armos_Update` [[asm](../asm/bank4/ghini-armos.asm#L304) · [c](../c/bank4/ghini-armos.c#L175)] `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)]
- Byte n + 1 of the random register holds what byte n held 8 register steps earlier (one step per frame, except on a lag frame, about 0.1% of play frames, which skips the step), so a red Goriya's lucky roll comes to the Goriya in the next slot 8 frames later, and to the one after 16 frames later, whenever those are ready (flag up, timer 0); a slot that is not ready is skipped (trace, level 2 room `$1E`, 4 room entries, Link standing: first throws 30 to 271 frames after entry; 10 of 29 throws followed by the next slot's 8 frames later, twice through three slots). [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279) `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)]

# Wallmaster

The hand that comes out of a dungeon wall when Link stands against it, and carries him to the level's start room.

**Types**
- `$27`. `Wallmaster_Update` [[asm](../asm/bank4/wallmaster.asm#L91) · [c](../c/bank4/wallmaster.c#L77)]

**HP**
- HP nibble 2: `ObjHP` starts at `$20`. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: table byte `$80` = half a heart (`$0080`) with no ring; each ring grade halves it. The capturing touch does this damage. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](../c/bank1/link-collision-harm.c#L113)]

**Weapons**
- State 0 (inside the wall): not drawn, no collision test, cannot be hit. `Wallmaster_Update` [[asm](../asm/bank4/wallmaster.asm#L91) · [c](../c/bank4/wallmaster.c#L77)]
- During a trip without Link: all weapons are tested; damage `$20` or more kills in one hit, `$10` (wooden sword, its beam, fire) in two. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- The boomerang stuns it (stun timer `$10`, 10-frame units); a stun or the clock freezes the trip, and a stunned Wallmaster cannot touch Link. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- While carrying Link it runs no collision test: Link's weapons cannot hit it. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)]
- Invincibility mask `$00`: zeroed on room entry, never written by Wallmaster code. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)

**Behaviour**
- State 0 ends only when all hold: `ObjTimer+1` (slot 1's timer, shared by all Wallmasters) is 0; Link's state is not `$40`; Link's X = `$20` or `$D0` with `$6D` <= Y < `$B5`, or Link's Y = `$5D` or `$BD` with `$29` <= X < `$C8`. `Wallmaster_Update` [[asm](../asm/bank4/wallmaster.asm#L91) · [c](../c/bank4/wallmaster.c#L77)]
- Those coordinates are Link standing exactly against the left, right, top or bottom wall, outside the corner regions. [`Wallmaster_Update@CheckLinkAtWall`](../asm/bank4/wallmaster.asm#L111)
- Emerging sets `ObjTimer+1` to `$60`: at most one Wallmaster emerges per `$60` frames. [`Wallmaster_Update@SetUpToEmerge`](../asm/bank4/wallmaster.asm#L192)
- It starts inside the wall Link touches: X `$00` (left) or `$F0` (right), or Y `$3D` (top) or `$DD` (bottom). [`Wallmaster_StartXs`](../asm/bank4/wallmaster.asm#L75) [`Wallmaster_StartYs`](../asm/bank4/wallmaster.asm#L79)
- Along the wall it starts `$24` pixels from Link if he holds no direction, `$32` if he does; on the up side (side walls) or left side (top and bottom walls) if Link faces that way, otherwise on the down or right side. `Wallmaster_CalcStartPosition` [[asm](../asm/bank4/wallmaster.asm#L434) · [c](../c/bank4/wallmaster.c#L234)]
- Trip (state 1): 7 squares of `$10` pixels at q-speed `$18` (0.375 px/frame, about 299 frames): 2 squares out of the wall onto the line Link stands on, 3 along it toward where Link was, 2 back into the wall. [`Wallmaster_StepsLeft`](../asm/bank4/wallmaster.asm#L55) `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)]
- Started `$24` away, the 3 squares along the wall end `$0C` pixels past Link's position at the time it emerged; started `$32` away, 2 pixels short of it. `Wallmaster_CalcStartPosition` [[asm](../asm/bank4/wallmaster.asm#L434) · [c](../c/bank4/wallmaster.c#L234)] [`Wallmaster_StepsLeft`](../asm/bank4/wallmaster.asm#L55)
- The path is fixed when it emerges; it does not follow Link afterwards. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)]
- Capture: a touch that harms Link during the trip sets `ObjCaptureTimer`; Link's state becomes `$40` (halted), his knockback is cancelled, and each frame he is moved to the hand's position. [`Collision_CheckMonsterVsWeaponsAndLink@CheckCaptors`](../asm/bank1/monster-collisions.asm#L151) `Wallmaster_State1Trip@CheckCaptureAndDraw` [[asm](../asm/bank4/wallmaster.asm#L302) · [c](../c/bank4/wallmaster.c#L133)]
- No capture while Link is invincible or stunned, the clock is held, the Wallmaster is stunned, or its own invincibility timer runs (just hit by a weapon). `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- End of a trip with Link captured: `GameMode` = 3, `GameSubmode` = 0, Link's state 0. Mode 3 in a dungeon sets `RoomId` to `LevelInfo_StartRoomId`: Link restarts at the level's start room. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)] `Mode3Unfurl_Init_Sub1` [[asm](../asm/bank7/init-mode-dispatch.asm#L294) · [c](../c/bank7/init-mode-dispatch.c#L216)]
- End of a trip without a capture: back to state 0, ready to emerge again. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)]
- A knockback from a weapon hit replaces that frame's step of the trip. `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](../c/bank4/wallmaster.c#L174)]

**Spawn**
- Made on room entry from the room's monster list, without a spawn cloud; it stays hidden in state 0 and its position is set only when it emerges. `Obj_ResetMetastateAndTimer` [[asm](../asm/bank7/flute-secret-pond.asm#L69) · [c](../c/bank7/flute-secret-pond.c#L56)] `Wallmaster_Update` [[asm](../asm/bank4/wallmaster.asm#L91) · [c](../c/bank4/wallmaster.c#L77)]

**Drops**
- Drop group 1 (rate `$98` = 152/256). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)

**Notes**
- The capturing touch goes through the normal harm path, so it also zeroes `WorldKillCount`, `HelpDropCount` and `IsHelpDropBomb`. `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- Mode 3's first init step also clears the room history. `Mode3Unfurl_Init_Sub0` [[asm](../asm/bank7/init-mode-dispatch.asm#L258) · [c](../c/bank7/init-mode-dispatch.c#L186)] `RoomHistory_Clear` [[asm](../asm/bank7/init-mode-dispatch.asm#L271) · [c](../c/bank7/init-mode-dispatch.c#L201)]
- Not standing at exactly X `$20`/`$D0` or Y `$5D`/`$BD` keeps every Wallmaster in its wall. Walking in by a side door crosses the flush column on the door row, so one hand comes out on entry (trace, level 1 room `$45`, 4 entries by the W door: one hand on entry each time; then 13,340 frames standing half a square off each wall with none; flush with the bottom wall one came out at once). [`Wallmaster_Update@CheckLeftAndRight`](../asm/bank4/wallmaster.asm#L127) [`Wallmaster_Update@CheckTopAndBottom`](../asm/bank4/wallmaster.asm#L160)
- Its sprites go behind the background when X or X + 8 is below `$18` or at least `$E9`, which hides it inside the side walls. `Wallmaster_PutSpriteBehindBgIfNeeded` [[asm](../asm/bank4/wallmaster.asm#L500) · [c](../c/bank4/wallmaster.c#L268)]

# Bubble (flashing, red, blue)

An indestructible wanderer whose touch does no damage but takes away, or gives back, the use of the sword.

**Types**
- `$2B` flashing: cycles through the four sprite palettes, one per frame. [`Bubble_Update@Flash`](../asm/bank4/bubble-keese.asm#L106)
- `$2C` (sprite palette 1, the blue Goriya's palette): restores the sword. `$2D` (sprite palette 2, the red Goriya's palette): blocks the sword until cured. [`Bubble_Update@BlockOrUnblock`](../asm/bank4/bubble-keese.asm#L137)
- In the level data `$2C` and `$2D` appear only in the Q2 level blocks; `$2B` appears in both quests (`docs/levelblock-uw-*.md`). `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)]

**HP**
- HP nibble `$F` (`ObjHP` `$F0`) for all three; it is never used, because no weapon test runs. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)]

**Damage to Link**
- Touch: table byte `$00` = no hearts lost. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- The touch still runs the whole harm path: hurt sound, knockback of `$20` pixels, Link's invincibility timer `$18` (about 48 frames). `Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](../c/bank1/link-collision-harm.c#L113)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- The touch zeroes `WorldKillCount`, `HelpDropCount` and `IsHelpDropBomb`: the 16-kill fairy and the 10-kill help drop start over (trace, level 3 room `$49`: counters 9, 9 and 1 read 0 after one touch, with no heart lost and Link knocked back 32 pixels). [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210)

**Weapons**
- Nothing harms, stuns or shoves it: its update calls only the touch test on Link, never the weapon tests. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Sword, beam, boomerang, bomb, arrow, fire, rod and magic shot all pass through it; its invincibility mask (`$00`) is never consulted. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)] [`ObjInvincibilityMask`](../asm/Variables.inc#L343)

**Behaviour**
- Wanderer at q-speed `$40` (1 px/frame) with turn rate `$40`. `Bubble_Init` [[asm](../asm/bank4/bubble-keese.asm#L46) · [c](../c/bank4/bubble-keese.c#L36)] `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)]
- On a grid point, with chance about 65/256, it turns toward the chase target if that is within 8 pixels on one axis; otherwise it turns only when its turn timer is 0, perpendicular to its facing, toward the target. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- The clock stops its movement. `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)]
- Touching `$2B`: `SwordBlockedLongTimer` = `$10`. The timer loses 1 every 10 frames, so the sword is gone for 151 to 160 frames; each new touch reloads it. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)] [`Nmi_Isr@UpdateTimers`](../asm/bank7/run-game-nmi.asm#L239)
- Touching `$2D`: `IsSwordBlocked` = 1, no timer: the sword stays blocked until something clears the flag. [`Bubble_Update@BlockOrUnblock`](../asm/bank4/bubble-keese.asm#L137)
- Touching `$2C`: `IsSwordBlocked` = 0. It does not clear `SwordBlockedLongTimer`. [`Bubble_Update@BlockOrUnblock`](../asm/bank4/bubble-keese.asm#L137)
- While either `SwordBlockedLongTimer` or `IsSwordBlocked` is nonzero the A button does nothing; the B item still works. `Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](../c/bank5/link-handle-input.c#L52)]
- No touch registers while Link's invincibility timer runs, the clock is held or Link is stunned, so a Bubble cannot re-trigger during the 48 frames after any hit on Link. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Attribute byte `$89` (bit `$80`): it does not reverse direction after touching Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Spawn**
- Made on room entry from the room's monster list, with a spawn cloud; the init sets the q-speed and runs the walker init. `Bubble_Init` [[asm](../asm/bank4/bubble-keese.asm#L46) · [c](../c/bank4/bubble-keese.c#L36)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]

**Drops**
- None: a Bubble cannot die. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)]

**Notes**
- Besides Bubble `$2C`, `IsSwordBlocked` is cleared when a heart refill completes and when a save slot is loaded from the file menu. `World_FillHearts` [[asm](../asm/bank5/cave-cellar-enter.asm#L343) · [c](../c/bank5/cave-cellar-enter.c#L354)] `Mode1Menu_Update_Sub1Load` [[asm](../asm/bank2/mode1-menu-update.asm#L104) · [c](../c/bank2/mode1-menu-update.c#L100)]
- Heart refills are started by a potion, the pond fairy, the end-of-level triforce sequence and the Triforce of Power fanfare. `Potion_Wield` [[asm](../asm/bank5/wield-items.asm#L269) · [c](../c/bank5/wield-items.c#L185)] `PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](../c/bank4/pond-fairy.c#L40)] `Mode12EndLevel_StartFillingHearts` [[asm](../asm/bank5/mode12-lay-out-room.asm#L118) · [c](../c/bank5/mode12-lay-out-room.c#L137)] `Item_UpdatePowerTriforceFanfare` [[asm](../asm/bank1/tile-block-power-triforce.asm#L99) · [c](../c/bank1/tile-block-power-triforce.c#L72)]
- `IsSwordBlocked` (`$52E`) lies outside the `$0300`-`$051F` range zeroed on room entry, so the block survives room changes. [`IsSwordBlocked`](../asm/Variables.inc#L474) `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- A Bubble never dies, so it never adds to `WorldKillCount`, `WorldKillCycle` or `RoomKillCount`. `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](../c/bank4/bubble-keese.c#L76)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

# Darknut (red, blue)

Armoured dungeon walker. Its shield is not in its own code: the shared weapon-hit code refuses any hit whose direction is exactly opposite to the way the Darknut faces.

**Types**
- `$0B` red, `$0C` blue; both use the same init and update routines. `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](../c/bank4/darknut-gibdo.c#L29)] `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](../c/bank4/darknut-gibdo.c#L61)]
- Attribute byte `$81`: updates, draws and collision-tests itself; does not turn around after touching Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**HP**
- Red `$40`, blue `$80` (HP nibbles 4 and 8, stored times `$10`). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)
- Unblocked hits to kill, red / blue: wooden sword (`$10`) 4 / 8, white (`$20`) 2 / 4, magic (`$40`) 1 / 2, rod swing (`$20`) 2 / 4, bomb (`$40`) 1 / 2. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182) `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)]

**Damage to Link**
- Touch only: red 1 heart, blue 2 hearts, before rings (blue ring halves, red ring quarters). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]

**Weapons**
- Invincibility mask `$F6`: only damage type `$01` (sword, sword beam, rod swing) and `$08` (bomb blast) can hurt it. `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](../c/bank4/darknut-gibdo.c#L29)]
- Boomerang, arrow, Link's magic shot and fire are refused by the mask; boomerang, arrow and magic shot play the parry tune, fire is silent. `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)] `Damage_PlayParryTuneUnlessBombOrFire` [[asm](../asm/bank1/weapon-damage-death.asm#L199) · [c](../c/bank1/weapon-damage-death.c#L145)]
- Shield: a sword-class or bomb hit does no damage when (weapon direction OR Darknut direction) is exactly `$0C` (up + down) or `$03` (left + right), i.e. the weapon points straight at the Darknut's front. [`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157)
- A hit from the side or from behind (weapon direction perpendicular to, or the same as, the Darknut's) goes through. [`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157)
- The direction compared is the weapon object's: the sword's and bomb's are Link's facing when swung or placed, the beam's is its flight direction. `Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](../c/bank1/bomb-candle-wield.c#L109)] [`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157)
- A parried sword, beam or rod hit gives the parry tune, no knockback and no invincibility timer. `Damage_ParryOrShove` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L318) · [c](../c/bank1/sword-bomb-arrow-collision.c#L223)]
- Bomb: `$40` damage unless parried by the same direction rule: the bomb's direction is Link's facing when he placed it, and only directions are compared, so a Darknut that has walked past the bomb toward Link and faces away from it still parries. Parried or not, the blast knocks the Darknut back and starts its invincibility timer (`$10`, about 32 frames); a parried bomb plays no parry tune (trace, 30 room entries of level 3 rooms `$59`, `$5B`, `$5C`, `$69`, bombs placed two squares from a Darknut: 145 parried blasts, no damage, all shoved, no tune, 82 of them on Darknuts facing away from the bomb; 59 others all killed; of 132 bombs placed head-on, 99 were still head-on at the blast). `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](../c/bank1/sword-bomb-arrow-collision.c#L92)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] [`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157) `Damage_PlayParryTuneUnlessBombOrFire` [[asm](../asm/bank1/weapon-damage-death.asm#L199) · [c](../c/bank1/weapon-damage-death.c#L145)]
- A sword beam or magic shot ends on overlap even when it is parried or masked; an arrow turns into a spark. `SwordShot_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L64) · [c](../c/bank1/sword-bomb-arrow-collision.c#L61)] `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)]
- Never stunned: the boomerang is masked, and the stun timer is zeroed every frame anyway. `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](../c/bank4/darknut-gibdo.c#L61)]

**Behaviour**
- Wanderer with turn rate `$80`: at each 16-pixel grid point it turns toward the chase target when `Random+1,X` <= `$80` (129 in 256) and the target is within 8 pixels on one axis; otherwise it turns perpendicular when its turn timer (random 0-`$FF` frames) has run out. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)] `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](../c/bank4/darknut-gibdo.c#L61)]
- Speed: red q-speed `$20` (0.5 pixel per frame), blue `$28` (0.625). `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](../c/bank4/darknut-gibdo.c#L29)] `Obj_MoveByQSpeed` [[asm](../asm/bank7/walker-move.asm#L244) · [c](../c/bank7/walker-move.c#L142)]
- With the clock it does not move, but it is still drawn and collision-tested. `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)]
- An unparried sword hit knocks it back `$40` pixels in the weapon's direction and makes it untouchable (no weapon test, no touch on Link) for about 32 frames. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- It never shoots. `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](../c/bank4/darknut-gibdo.c#L61)]

**Spawn**
- Placed by the room's monster list; starts with the spawn cloud, then the walker rule (`# How to read this`): a random perpendicular step on its first frame out, or, if it moves no pixel then, a turn toward the chase target. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)] `Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](../c/bank7/object-update-table.c#L26)]

**Drops**
- Red (`$0B`) is in drop group 2 (rate `$68`, 41%); blue (`$0C`) is in no list, so group 3 (rate `$68`, 41%). [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)

**Notes**
- The Darknut keeps facing the way it walks after hurting Link (attribute bit `$80`), so its shield side does not flip on contact. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- A bomb placed while Link faces the Darknut head-on does no damage; place it facing any other way relative to the Darknut's facing at the moment of the blast. [`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157)
- A red Darknut moves 1 pixel every second frame: when its first homing roll on a grid point fails and it keeps its direction, it is still on that grid point the next frame and rolls again. So with the chase target within 8 pixels of its lane it turns to face it at about 3 grid points in 4 (two rolls of 129/256); the target is Link outside the mirror spells ([mechanics.md](mechanics.md) "Who chases what"). Following one along its row or column turns its shield on Link; walking beside the lane does not. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)] `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](../c/bank4/darknut-gibdo.c#L29)]

# Gibdo

Mummy; a plain wanderer with no immunities. In object slot 1 it carries the room item.

**Types**
- `$30`; attribute byte `$81`; init is the common walker init. `Gibdo_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L69) · [c](../c/bank4/darknut-gibdo.c#L45)] [`Obj_Init_JumpTable`](../asm/bank7/object-init-table.asm#L177)

**HP**
- `$70` (nibble 7): wooden sword 7 hits, white 4, magic 2, bomb 2. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]

**Damage to Link**
- Touch: 2 hearts before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Weapons**
- Invincibility mask is never set (0): sword, beam, rod, magic shot (`$20`), arrow (`$20` wooden, `$40` silver), bomb (`$40`) and fire (`$10`) all hurt. `Gibdo_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L69) · [c](../c/bank4/darknut-gibdo.c#L45)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- Boomerang: no damage, stun timer `$10` (counted in 10-frame units, about 160 frames); while stunned it does not move and its touch does not hurt Link. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Every damaging hit knocks it back `$40` pixels in the weapon's direction and gives about 32 frames in which nothing is tested against it. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Behaviour**
- Wanderer, turn rate `$80`, q-speed `$20` (0.5 pixel per frame, the room-entry default). `Gibdo_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L69) · [c](../c/bank4/darknut-gibdo.c#L45)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- With the clock or while stunned the walk is skipped; it is still drawn and collision-tested. `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)]
- It never shoots. `Gibdo_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L69) · [c](../c/bank4/darknut-gibdo.c#L45)]

**Spawn**
- Placed by the room's monster list with a spawn cloud; first facing from the walker rule. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)]

**Drops**
- Drop group 2 (rate `$68`, 41%). [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111)
- A Gibdo in object slot 1 never drops anything (it is the room-item carrier); as for the Stalfos, a pending help drop waits for the next death, but a 16th kill made on it loses the fairy. `Drop_SetUpItem@Found` [[asm](../asm/bank4/drop-items.asm#L206) · [c](../c/bank4/drop-items.c#L109)]

**Notes**
- Room item: when slot 1 holds a Gibdo (also Stalfos `$2A`, Like-Like `$17`), the room item's position is overwritten with the monster's every frame and the item is drawn on it; only slot 1 and only the type are tested. `Item_MoveAndDrawRoomItem` [[asm](../asm/bank7/room-item-draw.asm#L65) · [c](../c/bank7/room-item-draw.c#L68)] `Item_DrawRoomItemOnMonster` [[asm](../asm/bank7/room-item-draw.asm#L46) · [c](../c/bank7/room-item-draw.c#L46)]
- The carried item is still the ordinary room item in slot `$13`: Link takes it by coming within pickup range of it (under 9 pixels in X and in Y+3), carrier alive or not, unless the room item is inactive or already taken. `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](../c/bank1/take-item.c#L105)] `Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](../c/bank1/take-item.c#L126)]
- After the carrier dies the item stays at the carrier's last position. `Item_DrawRoomItemOnMonster` [[asm](../asm/bank7/room-item-draw.asm#L46) · [c](../c/bank7/room-item-draw.c#L46)]
- The slot-1 Gibdo's death still advances the kill cycle and the room kill count; only the drop is suppressed. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]

# Pols Voice

Hopping dungeon monster with high HP that any arrow kills outright.

**Types**
- `$16`; attribute byte `$81`; init is the common walker init. `PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](../c/bank4/pols-voice.c#L39)] [`Obj_Init_JumpTable`](../asm/bank7/object-init-table.asm#L177)

**HP**
- `$A0` (nibble `$A`): wooden sword 10 hits, white 5, magic 3. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: 2 hearts before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Weapons**
- Invincibility mask `$FE`, rewritten every frame: only damage type `$01` (sword, sword beam, rod swing) passes the normal test. `PolsVoice_DrawAndCheckCollisions` [[asm](../asm/bank4/pols-voice.asm#L197) · [c](../c/bank4/pols-voice.c#L110)]
- Boomerang (no stun), bomb, fire and Link's magic shot do nothing. `PolsVoice_DrawAndCheckCollisions` [[asm](../asm/bank4/pols-voice.asm#L197) · [c](../c/bank4/pols-voice.c#L110)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- Arrow: on overlap the code sets `ObjHP` to 0 and deals the damage directly, past the mask, so a wooden or silver arrow kills it whatever HP it has. `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)]
- The arrow is not turned into a spark: it flies on and can kill further Pols Voices in its path (trace, room entries of level 8 room `$4C` and level 5 room `$25`, 24 arrows at lined-up Pols Voices: 11 killed 2 to 4, and the arrow was still flying after every first kill). `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)]
- A sword hit starts its invincibility timer (`$10`, about 32 frames); during it no weapon is tested, so an arrow passes through without killing it. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- No knockback: its update never runs the knockback mover. `PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](../c/bank4/pols-voice.c#L39)]

**Behaviour**
- Moves only on frames where `FrameCounter` is even, 1 pixel per moving frame (0.5 pixel per frame); not at all with the clock or while stunned. `PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](../c/bank4/pols-voice.c#L39)] [`PolsVoice_WalkSpeedsX`](../asm/bank4/pols-voice.asm#L48)
- State 0 (walking): walks `$31` or `$71` moving frames (98 or 226 frames) in one direction, then starts a jump. `PolsVoice_State1Jumping` [[asm](../asm/bank4/pols-voice.asm#L220) · [c](../c/bank4/pols-voice.c#L127)] [`PolsVoice_Update@Walk`](../asm/bank4/pols-voice.asm#L107)
- State 1 (jumping): start speed -3 pixels per moving frame when facing left or right, -1 facing down, -4 facing up; gravity `$38`/256 per moving frame. [`PolsVoice_JumpStartSpeeds`](../asm/bank4/pols-voice.asm#L60) `PolsVoice_State1Jumping` [[asm](../asm/bank4/pols-voice.asm#L220) · [c](../c/bank4/pols-voice.c#L127)]
- A sideways jump lands level, a downward jump `$20` pixels lower, an upward jump `$20` pixels higher; it keeps moving horizontally during the jump. [`PolsVoice_JumpTargetYOffsets`](../asm/bank4/pols-voice.asm#L65) `PolsVoice_MoveX` [[asm](../asm/bank4/pols-voice.asm#L353) · [c](../c/bank4/pols-voice.c#L192)]
- Above Y `$78` it always jumps down; at Y `$A8` or below always up. `PolsVoice_Update@StartJump` [[asm](../asm/bank4/pols-voice.asm#L159) · [c](../c/bank4/pols-voice.c#L85)]
- Jump length from the table speeds: 31 moving frames (62 frames) sideways or up, 25 (50 frames) down (derived from the arithmetic, not traced). `PolsVoice_State1Jumping` [[asm](../asm/bank4/pols-voice.asm#L220) · [c](../c/bank4/pols-voice.c#L127)]
- On landing: direction = `Random,X` AND 3 (right, left, down, up), walk distance from bit 6 of the same byte, position snapped to the nearest square. [`PolsVoice_LandingDirs`](../asm/bank4/pols-voice.asm#L69) `PolsVoice_State1Jumping` [[asm](../asm/bank4/pols-voice.asm#L220) · [c](../c/bank4/pols-voice.c#L127)]
- Tiles: tested at (X, Y+`$0B`) and (X+`$0E`, Y+`$11`); a block tile (`$B0`-`$B3`) or a tile >= `$F4` starts a jump (ignored if already jumping); any other unwalkable tile reverses its direction, in mid-air too. [`PolsVoice_Update@CheckWalkability`](../asm/bank4/pols-voice.asm#L121) `PolsVoice_IsSquareWalkable` [[asm](../asm/bank4/pols-voice.asm#L296) · [c](../c/bank4/pols-voice.c#L158)]
- It does not chase Link and never shoots. `PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](../c/bank4/pols-voice.c#L39)]

**Spawn**
- Placed by the room's monster list with a spawn cloud. Its walk distance is 0 at room entry, so its first moving frame starts a jump. [`PolsVoice_Update@Walk`](../asm/bank4/pols-voice.asm#L107) `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]

**Drops**
- Drop group 1 (rate `$98`, 59%). [`Drop_Group1Types`](../asm/bank4/drop-items.asm#L105) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)

**Notes**
- The arrow kill counts as an ordinary kill (kill counters, kill cycle, drop). `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- Nothing in its code or in the weapon code tests the flute or any sound: only the arrow is special-cased. The controller read keeps only bits 0 and 1 of `$4016`, so the Famicom microphone bit is never read. `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)] `Input_ReadOneController` [[asm](../asm/bank7/ppu-tablejump-input.asm#L223) · [c](../c/bank7/ppu-tablejump-input.c#L155)]
- `PolsVoice_Update` opens with a leftover test of slot 1 whose two outcomes are the same. `PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](../c/bank4/pols-voice.c#L39)]

# Like-Like

Slow wanderer that holds Link on contact and removes the magic shield.

**Types**
- `$17`; attribute byte `$81`; init is the common walker init. `LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](../c/bank4/like-like.c#L24)] [`Obj_Init_JumpTable`](../asm/bank7/object-init-table.asm#L177)

**HP**
- `$90` (nibble 9): wooden sword 9 hits, white 5, magic 3, bomb 3. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- The capturing touch costs 1 heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- While held (`IsLinkParalyzed` nonzero) no monster and no shot can touch Link, so he takes no further damage. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Weapons**
- Invincibility mask is never set (0): every weapon hurts; the boomerang stuns (about 160 frames). `LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](../c/bank4/like-like.c#L24)] `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Before a capture a damaging hit knocks it back like any wanderer. `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)]

**Behaviour**
- Free: wanderer, turn rate `$80`, q-speed `$20` (0.5 pixel per frame); stops with the clock or while stunned. `LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](../c/bank4/like-like.c#L24)] `Wanderer_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L185) · [c](../c/bank4/walker-wanderer-common.c#L142)]
- Capture starts on the frame its touch harms Link: the shared collision pass increments `ObjCaptureTimer` for type `$17`. [`Collision_CheckMonsterVsWeaponsAndLink@CheckCaptors`](../asm/bank1/monster-collisions.asm#L151)
- On that frame the Like-Like jumps onto Link's exact position, Link's knockback, object timer and metastate are cleared, and `IsLinkParalyzed` becomes 1. `LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](../c/bank4/like-like.c#L24)]
- A touch that does not harm Link (Link invincible, clock, Like-Like stunned) does not capture. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- While holding, the Like-Like does not move; the capture timer counts 1 per frame. `LikeLike_Update@HandleCaptured` [[asm](../asm/bank4/like-like.asm#L100) · [c](../c/bank4/like-like.c#L57)]
- Magic shield: when the capture timer reaches `$60`, 95 frames after the capture frame, `InvMagicShield` is set to 0; the timer is then held at `$C0` and the shield is zeroed again every frame. [`LikeLike_Update@IncCaptureTime`](../asm/bank4/like-like.asm#L111)
- Neither the stun timer nor the clock pauses the capture timer. `LikeLike_Update@HandleCaptured` [[asm](../asm/bank4/like-like.asm#L100) · [c](../c/bank4/like-like.c#L57)]
- Held Link: his direction input is discarded (he cannot walk or turn), but A and B still reach the input handler, so sword and items still work. `Link_Update` [[asm](../asm/bank7/mode5-play-update.asm#L330) · [c](../c/bank7/mode5-play-update.c#L191)]
- Release: when this Like-Like's metastate becomes nonzero (it is dying) `IsLinkParalyzed` is cleared. [`LikeLike_Update@DrawAfterCapture`](../asm/bank4/like-like.asm#L126)
- Release also happens when the per-frame dungeon check finds no counting monster left in the room. `Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](../c/bank5/underworld-secrets.c#L108)]

**Spawn**
- Placed by the room's monster list with a spawn cloud; first facing from the walker rule. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)]

**Drops**
- Never drops an item (type `$17` is in the no-drop list). [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)
- Its death still advances the kill cycle and the kill counters. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

**Notes**
- The lost shield is not given back; the small shield remains. [`LikeLike_Update@IncCaptureTime`](../asm/bank4/like-like.asm#L111)
- Killing the Like-Like within 95 frames of the capture keeps the magic shield. [`LikeLike_Update@IncCaptureTime`](../asm/bank4/like-like.asm#L111)
- A Like-Like in object slot 1 carries the room item, as Gibdo and Stalfos do. `Item_MoveAndDrawRoomItem` [[asm](../asm/bank7/room-item-draw.asm#L65) · [c](../c/bank7/room-item-draw.c#L68)]
- While holding Link it is drawn in the two sprites reserved for drawing over Link. `Sprite_DrawObjMirroredOverLink` [[asm](../asm/bank4/push-block.asm#L218) · [c](../c/bank4/push-block.c#L196)]

# Vire

Hopping wanderer that turns into two red Keese when a hit fails to kill it.

**Types**
- `$12`; attribute byte `$01`; init is the common walker init. `Vire_Update` [[asm](../asm/bank4/vire.asm#L51) · [c](../c/bank4/vire.c#L27)] [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- `$40` (nibble 4). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: 1 heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- After hurting Link it keeps its direction (special-cased by type). `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Weapons**
- Invincibility mask is never set (0): every weapon type reaches it. `Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](../c/bank4/vire.c#L97)]
- Killed outright by a hit of `$40` or more: magic sword or its beam, bomb, silver arrow. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- Split by any weaker hit that harms it: wooden or white sword and their beams, rod swing, Link's magic shot, wooden arrow, fire. `Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](../c/bank4/vire.c#L97)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- The split is triggered by the invincibility timer that the knockback code starts on a hit, tested on the same frame; so the first surviving hit always splits it and HP damage never accumulates (trace, level 4 rooms `$20` and `$12`, white sword: 30 of 30 hits split the Vire). `Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](../c/bank4/vire.c#L97)]
- Boomerang: stun only (about 160 frames), no invincibility timer, so no split. `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)] `Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](../c/bank4/vire.c#L97)]

**Behaviour**
- State 0: wanderer, turn rate `$80`, q-speed `$20` (0.5 pixel per frame). `Vire_State0Wander` [[asm](../asm/bank4/vire.asm#L116) · [c](../c/bank4/vire.c#L75)]
- Hop: while facing left or right, `Vire_HopYOffsets[abs(grid offset)]` is added to Y every frame; the 16 entries sum to 0, so it rises and falls once per square walked. [`Vire_HopYOffsets`](../asm/bank4/vire.asm#L102) `Vire_State0Wander` [[asm](../asm/bank4/vire.asm#L116) · [c](../c/bank4/vire.c#L75)]
- No hop while facing up or down, with the clock, or while stunned. `Vire_State0Wander` [[asm](../asm/bank4/vire.asm#L116) · [c](../c/bank4/vire.c#L75)]
- State 1 (after a surviving hit): the hit has turned it to the weapon's direction; it flies that way at q-speed `$FF` (about 4 pixels per frame) until a tile or the room bound blocks it, then state 2. [`Damage_HandleWeaponHit@CheckZolVire`](../asm/bank1/weapon-damage-death.asm#L143) `Zol_State1Slide` [[asm](../asm/bank4/zol-gel.asm#L98) · [c](../c/bank4/zol-gel.c#L92)]
- In state 1 no collisions are checked: it cannot be hit and cannot hurt Link. `Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](../c/bank4/vire.c#L97)]
- State 2: on the same frame the Vire is destroyed and up to two red Keese (`$1C`) are made at its position with its direction. [`Vire_Update@SplitUp`](../asm/bank4/vire.asm#L61) `Shooter_Shoot` [[asm](../asm/bank4/shoot-helpers-candle.asm#L94) · [c](../c/bank4/shoot-helpers-candle.c#L66)]
- Food: when the room's first monster type is `$12`, food on the ground becomes the chase target, so Vires walk to it. [`Boomerang_UpdateOrFood@AttractMonsters`](../asm/bank7/boomerang-arrow-food.asm#L107)

**Spawn**
- Placed by the room's monster list with a spawn cloud; first facing from the walker rule. `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](../c/bank4/walker-wanderer-common.c#L96)]
- Each Keese of a split needs a free slot in `$01`-`$0B`; the Vire's own slot was just freed, so the first always fits, the second only if another slot is free. [`Vire_Update@LoopMakeKeese`](../asm/bank4/vire.asm#L70) `Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](../c/bank7/object-stubs-destroy-monster.c#L168)]
- `RoomObjCount` is raised by 1 at the split whether one or two Keese appear. [`Vire_Update@SplitUp`](../asm/bank4/vire.asm#L61)

**Drops**
- Killed outright: drop group 2 (rate `$68`, 41%), and the death counts as a normal kill. [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111)
- Split: the Vire's slot is simply freed; no kill counter moves and nothing drops. [`Vire_Update@SplitUp`](../asm/bank4/vire.asm#L61) `Obj_DestroyMonster` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L153) · [c](../c/bank7/object-stubs-destroy-monster.c#L143)]
- The red Keese never drop (no-drop list), and a red Keese's death advances neither the kill cycle nor the room kill count. [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96) `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Killing a red Keese still adds 1 to `WorldKillCount` and `HelpDropCount` (every weapon kill does). `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

**Notes**
- Because red Keese add nothing to `RoomKillCount` while the split raises `RoomObjCount`, a room cleared by splitting its Vires is not saved as fully killed by the count comparison. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)] `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Keese have HP 0, so any hit (even the boomerang) kills them. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

# Wizzrobe (blue, red)

Two different monsters sharing collision and drawing code: the blue one walks, teleports and shoots along rows and columns; the red one appears near Link, shoots once and vanishes.

**Types**
- `$23` blue, `$24` red; attribute byte `$81`; both initialized without a spawn cloud. `Wizzrobe_Blue_Update` [[asm](../asm/bank4/wizzrobe.asm#L95) · [c](../c/bank4/wizzrobe.c#L69)] `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](../c/bank4/wizzrobe.c#L433)] `Obj_ResetMetastateAndTimer` [[asm](../asm/bank7/flute-secret-pond.asm#L69) · [c](../c/bank7/flute-secret-pond.c#L56)]
- Their shots are monster magic shots: type `$58` (blue), `$59` (red). `Wizzrobe_ShootMagicShot` [[asm](../asm/bank4/wizzrobe.asm#L534) · [c](../c/bank4/wizzrobe.c#L416)]

**HP**
- Blue `$A0` (wooden sword 10 hits, white 5, magic 3, bomb 3); red `$40` (4, 2, 1, bomb 1). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)

**Damage to Link**
- Touch: blue 2 hearts, red 1 heart, before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Magic shot `$58` 2 hearts, `$59` 4 hearts, before rings (trace, level 6 rooms `$1A` and `$09`, Link placed by RAM writes, no ring: every `$59` hit cost 4 hearts, every `$58` hit 2, a Blue Wizzrobe's touch 2 and a Red one's 1; in recorded games, `$59` cost 4 hearts 11 times without a ring and 1 heart 44 times with the red ring, `$58` 2 hearts 29 times). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Both shots are blocked only with the magic shield, with Link facing against the shot and not swinging or using an item (state `$00`-`$0F`). [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)

**Weapons**
- Wizzrobes do not use the shared collision pass: their own routine tests only weapon slots `$0E` (sword beam or magic shot), `$10` and `$11` (bomb or fire) and `$0D` (sword). `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](../c/bank4/wizzrobe.c#L524)]
- Slots `$0F` (boomerang, food) and `$12` (arrow, rod swing) are never tested: boomerang, arrows and the rod itself pass through, no stun, no damage. `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](../c/bank4/wizzrobe.c#L524)]
- Invincibility mask `$F6`: of the tested weapons only the sword, the sword beam and the bomb blast hurt. `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](../c/bank4/wizzrobe.c#L524)]
- Fire and Link's magic shot are tested but masked; the magic shot still ends on the overlap. `SwordShot_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L64) · [c](../c/bank1/sword-bomb-arrow-collision.c#L61)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- A hit starts the invincibility timer (about 32 frames): weapon tests are skipped during it, but the touch on Link is still tested. [`Wizzrobe_DrawAndCheckCollisions@CheckLink`](../asm/bank4/wizzrobe.asm#L697)
- No knockback: neither update runs the knockback mover. `Wizzrobe_Blue_Update` [[asm](../asm/bank4/wizzrobe.asm#L95) · [c](../c/bank4/wizzrobe.c#L69)]
- Their magic shots cannot be hit by Link's weapons (attribute bit `$20`). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**Behaviour**
- Blue walking phase: `ObjTimer` = `Random,X` OR `$70` (`$70`-`$7F` or `$F0`-`$FF` frames); while the timer is >= `$10` it steps 1 pixel on every even frame (0.5 pixel per frame). `Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer` [[asm](../asm/bank4/wizzrobe.asm#L375) · [c](../c/bank4/wizzrobe.c#L292)] `Wizzrobe_Blue_WalkEveryOtherFrame` [[asm](../asm/bank4/wizzrobe.asm#L154) · [c](../c/bank4/wizzrobe.c#L137)]
- Blue: timer `$0F`-`$02` it stands still (14 frames); at 1 it picks a random diagonal spot `$20` pixels away on both axes and teleports there if that tile is walkable, else starts another walking phase. `Wizzrobe_Blue_WalkOrTeleport` [[asm](../asm/bank4/wizzrobe.asm#L123) · [c](../c/bank4/wizzrobe.c#L112)] `Wizzrobe_Blue_ChooseTeleportTarget` [[asm](../asm/bank4/wizzrobe.asm#L320) · [c](../c/bank4/wizzrobe.c#L252)]
- Blue teleport: `$20` frames at 1 pixel per frame per axis. Every frame still runs the walking tile test: a block tile or a tile >= `$F4` is crossed, any other unwalkable tile reverses both components and steps it back, so a wall on the way turns the teleport back. On frames with odd distance left it is neither drawn nor collision-tested (cannot be hit, cannot hurt). `Wizzrobe_Blue_BeginTeleporting` [[asm](../asm/bank4/wizzrobe.asm#L363) · [c](../c/bank4/wizzrobe.c#L279)] `Wizzrobe_Blue_WalkOrTeleport` [[asm](../asm/bank4/wizzrobe.asm#L123) · [c](../c/bank4/wizzrobe.c#L112)] `Wizzrobe_Blue_MoveAndCheckTile` [[asm](../asm/bank4/wizzrobe.asm#L174) · [c](../c/bank4/wizzrobe.c#L167)] `Wizzrobe_DrawAndCheckCollisionsIntermittently` [[asm](../asm/bank4/wizzrobe.asm#L103) · [c](../c/bank4/wizzrobe.c#L88)]
- Blue walking into a block tile (`$B0`-`$B3`) or a tile >= `$F4` starts a `$20`-pixel teleport straight through it; any other unwalkable tile reverses it. `Wizzrobe_Blue_MoveAndCheckTile` [[asm](../asm/bank4/wizzrobe.asm#L174) · [c](../c/bank4/wizzrobe.c#L167)]
- Blue turns toward Link every `$40` steps (128 frames), alternating the horizontal and vertical axis; each teleport flips which axis is next. `Wizzrobe_Blue_TurnTowardLink` [[asm](../asm/bank4/wizzrobe.asm#L241) · [c](../c/bank4/wizzrobe.c#L220)] `Wizzrobe_Blue_TurnTowardLinkIfNeeded` [[asm](../asm/bank4/wizzrobe.asm#L230) · [c](../c/bank4/wizzrobe.c#L206)]
- Blue shoots only when not teleporting and `FrameCounter` AND `$1F` = 0 (once per 32 frames), and only if it already faces Link: along a shared 16-pixel row (Y high nibbles equal). `Wizzrobe_Blue_TryShooting` [[asm](../asm/bank4/wizzrobe.asm#L469) · [c](../c/bank4/wizzrobe.c#L367)]
- Blue column shot: Link's X must equal the Wizzrobe's X rounded down to a multiple of `$10` exactly, and it must face him vertically. `Wizzrobe_Blue_TryShooting_CheckColumn` [[asm](../asm/bank4/wizzrobe.asm#L503) · [c](../c/bank4/wizzrobe.c#L389)]
- Red cycle, 208 frames, `ObjState` counting down from `$FF`: 1 frame choosing a place, 63 fading in (`$FE`-`$C0`), 64 solid (`$BF`-`$80`), 16 fading out (`$7F` jumps to `$4F`, then to `$40`), 64 hidden (`$3F`-`$00`). `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](../c/bank4/wizzrobe.c#L433)] `Wizzrobe_Red_State1FadeOut` [[asm](../asm/bank4/wizzrobe.asm#L597) · [c](../c/bank4/wizzrobe.c#L456)]
- Red appears 2, 3, 4 or 5 squares from Link in a cardinal direction (one random byte), facing Link, square-aligned. [`Wizzrobe_Red_AppearOffsetsX`](../asm/bank4/wizzrobe.asm#L577) [`Wizzrobe_Red_AppearDirs`](../asm/bank4/wizzrobe.asm#L588)
- Red: the spot is accepted only with Y in `$5D`-`$C3` and a walkable tile; a rejected spot is retried every frame until one fits. `Wizzrobe_Red_State3Appear` [[asm](../asm/bank4/wizzrobe.asm#L615) · [c](../c/bank4/wizzrobe.c#L473)]
- Red shoots one magic shot `$59` per cycle at state `$B0`, the 16th solid frame, in the direction it faces. `Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](../c/bank4/wizzrobe.c#L507)]
- Red while fading in or out is drawn and collision-tested only on frames where its fade counter is even after the increment, and on those frames its touch hurts Link too (1 heart); while hidden it is not tested at all (trace, level 6 room `$78`, 8 runs, Link standing on fading Red Wizzrobes: 179 hurts, every one on an even-counter frame). `Wizzrobe_DrawAndCheckCollisionsIntermittently` [[asm](../asm/bank4/wizzrobe.asm#L103) · [c](../c/bank4/wizzrobe.c#L88)] `Wizzrobe_Red_State1FadeOut` [[asm](../asm/bank4/wizzrobe.asm#L597) · [c](../c/bank4/wizzrobe.c#L456)] `Wizzrobe_Red_State0Hidden` [[asm](../asm/bank4/wizzrobe.asm#L659) · [c](../c/bank4/wizzrobe.c#L499)]
- Shots: each needs a free monster slot and fewer than 4 counted monster shots in flight; the sound plays even when the shot is refused. `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)] `Wizzrobe_ShootMagicShot` [[asm](../asm/bank4/wizzrobe.asm#L534) · [c](../c/bank4/wizzrobe.c#L416)]
- A magic shot flies at q-speed `$C0` (3 pixels per frame), passes over tiles, and ends at the room bound or when it harms Link. `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)] `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](../c/bank4/monster-shots-fireballs.c#L57)]

**Spawn**
- Placed by the room's monster list, no spawn cloud. Blue starts a walking phase on its first update. [`Wizzrobe_Blue_WalkOrTeleport@WalkAgain`](../asm/bank4/wizzrobe.asm#L133)
- Red starts with state 0, so its first update already chooses a place near Link: its list position is not used. `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](../c/bank4/wizzrobe.c#L433)]

**Drops**
- Blue: drop group 0 (rate `$50`, 31%). Red: drop group 2 (rate `$68`, 41%). [`Drop_Group0Types`](../asm/bank4/drop-items.asm#L100) [`Drop_Group2Types`](../asm/bank4/drop-items.asm#L111)

**Notes**
- Clock: both types skip all movement, state counting and shooting, and are drawn and weapon-tested every frame; a Red Wizzrobe frozen while hidden or fading is fully visible and hittable where it last stood. `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](../c/bank4/wizzrobe.c#L433)] `Wizzrobe_Blue_Update` [[asm](../asm/bank4/wizzrobe.asm#L95) · [c](../c/bank4/wizzrobe.c#L69)]
- With the clock neither the Wizzrobe nor a shot can touch Link. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- A Red Wizzrobe is vulnerable on 64 solid frames plus every other frame of the 79 fading ones per 208-frame cycle. [`Wizzrobe_Red_Update_JumpTable`](../asm/bank4/wizzrobe.asm#L569)
- A Blue Wizzrobe walking sideways stands at Y = 16n - 3, so its row test (high nibbles of the two Y equal) takes Link from 13 pixels above to 2 pixels below its Y: half a square above its row it shoots, half a square below it never does. The column test wants Link's X exactly equal to its X rounded down, so half a square to either side it never shoots. Link can stab it from those spots (trace, level 9 room `$15`, 4 room entries, Link walking between grid points: sideways Wizzrobes cast on 186 of 194 chances with Link 8 pixels above, 156 of 169 on its Y, 0 of 8 with him 8 below; vertical ones 37 of 42 on the column, 0 of 10 half a square off; stabs from those spots landed 23 times in 24). `Wizzrobe_SetYAlignedToSquare` [[asm](../asm/bank4/wizzrobe.asm#L397) · [c](../c/bank4/wizzrobe.c#L312)] `Wizzrobe_Blue_TryShooting` [[asm](../asm/bank4/wizzrobe.asm#L469) · [c](../c/bank4/wizzrobe.c#L367)] `Wizzrobe_Blue_TryShooting_CheckColumn` [[asm](../asm/bank4/wizzrobe.asm#L503) · [c](../c/bank4/wizzrobe.c#L389)]
- All Red Wizzrobes of a room start the cycle together (state 0 from room entry) and drift apart only by one frame per rejected spot, so they appear, cast and vanish as a wave every ~208 frames that frays over the visit. With five or six, the 4-shot limit refuses some casts, which play the sound with no spell (trace, level 6 room `$78`, 4 room entries: all five appeared within frames 5-10, volleys about 209 frames apart, 0 to 2 of the 5 casts blank, never more than 4 spells; after about 2000 frames one could lag 17-25 frames and cast alone; level 6 room `$1A`, Link held by RAM writes: 0 to 3 of 6 blank). `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](../c/bank4/wizzrobe.c#L433)] `Wizzrobe_ShootMagicShot` [[asm](../asm/bank4/wizzrobe.asm#L534) · [c](../c/bank4/wizzrobe.c#L416)]
- The appear spot's X is Link's X plus the offset, an 8-bit sum that wraps, and only Y and the tile are tested: with Link against a side wall (X `$20`-`$2F` or `$D0`-`$DF`) a "beside him" offset can land on the far side, facing away from him, and an open doorway on Link's row on the far side (floor at X `$E0`) takes such spots too (trace, level 6 room `$78`, 4 room entries: at the east wall 12-18% of appearances were at X `$20` facing left; at the west wall 26-40%, about half at X `$D0` and half in the open E doorway at X `$E0`). `Wizzrobe_Red_State3Appear` [[asm](../asm/bank4/wizzrobe.asm#L615) · [c](../c/bank4/wizzrobe.c#L473)] [`Wizzrobe_Red_AppearOffsetsX`](../asm/bank4/wizzrobe.asm#L577)
- Ganon reuses the Blue Wizzrobe's step routine. `Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile` [[asm](../asm/bank4/wizzrobe.asm#L164) · [c](../c/bank4/wizzrobe.c#L153)]

# Lanmola (red, blue)

Two five-segment worms. Each segment is its own object; kills shorten the worm from the tail.

**Types**
- `$3A` red (speed 1), `$3B` blue (speed 2); attribute byte `$41` (self-updating, half width for collisions). `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)] [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)
- One Lanmola entry in a room makes ten segments in slots `$01`-`$0A`: worm 1 in `$01`-`$05`, worm 2 in `$06`-`$0A`; heads in `$05` and `$0A`, tails in `$01` and `$06`. `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)] `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)]

**HP**
- `$20` per segment for both types (wooden sword 2 hits, white sword 1). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)]
- A killed segment is revived with HP `$20`; each worm therefore takes 5 segment kills. `Lanmola_Update@FindTail` [[asm](../asm/bank4/lanmola.asm#L116) · [c](../c/bank4/lanmola.c#L84)]

**Damage to Link**
- Touch of any segment: 2 hearts before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Weapons**
- Invincibility mask is never set (0): sword, beam, rod, magic shot, arrow, bomb and fire all hurt any segment. `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Boomerang: sets the segment's stun timer; the segment keeps moving (only the clock stops movement), but a stunned segment's touch does not hurt Link. `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- No knockback: any shove a hit sets is never played, and a kill clears it; a damaging hit still gives the segment about 32 untouchable frames. `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- The segment's direction is saved around the collision test, so a hit never turns the chain. `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)]

**Behaviour**
- Speed: (object type - `$39`) pixels per frame, 1 for `$3A`, 2 for `$3B`; no position fraction. [`Lanmola_Speed`](../asm/ObjVars.inc#L192) `Lanmola_Move` [[asm](../asm/bank4/lanmola.asm#L340) · [c](../c/bank4/lanmola.c#L192)]
- Only the heads steer. Every 8 pixels the head's routine passes each segment's direction to the one behind it, so segments trail 8 pixels apart. `Lanmola_UpdateHead@PropagateDirs` [[asm](../asm/bank4/lanmola.asm#L190) · [c](../c/bank4/lanmola.c#L128)]
- Every 16 pixels the head chooses: `Random,X` < `$80` turn toward Link; else `Random+1,X` >= `$80` straight on; else a perpendicular turn. `Lanmola_UpdateHead` [[asm](../asm/bank4/lanmola.asm#L167) · [c](../c/bank4/lanmola.c#L123)]
- Toward Link: the horizontal direction is used only if it is not the reverse of the head's and equals the direction Link faces; otherwise the vertical direction toward Link, even when that reverses the head. So facing the worm, a head steering toward Link comes at him vertically; the random straight-on and perpendicular moves can still bring it along his row (trace, level 9 room `$55`, 1313 head decisions each run twice from the same state: wherever Link's facing changed the choice, facing the worm gave the vertical way; facing it, the head still came horizontally toward him in 159 decisions, 12%). `Lanmola_UpdateHead@TurnTowardLink` [[asm](../asm/bank4/lanmola.asm#L297) · [c](../c/bank4/lanmola.c#L147)]
- A chosen direction blocked by the room bounds or an unwalkable tile is replaced by the next allowed one (rotating 8, 4, 2, 1), never the reverse. `Lanmola_UpdateHead@FindNonOpposite` [[asm](../asm/bank4/lanmola.asm#L266) · [c](../c/bank4/lanmola.c#L176)]
- Body segments test no tiles and no bounds; they follow the directions handed down. `Lanmola_Move` [[asm](../asm/bank4/lanmola.asm#L340) · [c](../c/bank4/lanmola.c#L192)]
- With the clock the segments stop but are still drawn and can be hit. `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)]
- It never shoots. `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)]

**Spawn**
- All ten segments start at (`$40`, `$8D`) with no spawn cloud; only the heads start with a direction (up), and a segment with direction 0 is neither moved, drawn nor tested. `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)] `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](../c/bank4/lanmola.c#L54)]
- The segments emerge one by one as directions are passed down the chain. `Lanmola_UpdateHead@PropagateDirs` [[asm](../asm/bank4/lanmola.asm#L190) · [c](../c/bank4/lanmola.c#L128)]
- `RoomObjCount` is set to 8, not 10. The count is read again only when the room is left, against a `RoomKillCount` of at most 2, so the room is never banked as all dead. `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)] `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]

**Drops**
- Segment kill while the worm has more than its head: the hit segment lives on; the worm's lowest live slot (the tail) is moved to the hit segment's position and becomes a dead dummy (`$5D`) that plays the death sparkle. `Lanmola_Update@FindTail` [[asm](../asm/bank4/lanmola.asm#L116) · [c](../c/bank4/lanmola.c#L84)]
- A dead dummy drops nothing and advances neither the kill cycle nor the room kill count. [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96) `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- When the head is the worm's last segment, the kill is left to run as an ordinary death of type `$3A`/`$3B`: kill cycle +1, `RoomKillCount` +1, drop group 3 (rate `$68`, 41%). `Lanmola_Update@FindTail` [[asm](../asm/bank4/lanmola.asm#L116) · [c](../c/bank4/lanmola.c#L84)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- So a room of Lanmolas gives at most 2 drops and 2 room kills for 10 segment kills. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Every one of the 10 segment kills adds 1 to `WorldKillCount` and `HelpDropCount` (counted when the killing hit lands). `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

**Notes**
- Hitting any segment has the same effect: the worm always loses its tail end, and the head is always the last to go. `Lanmola_Update@FindTail` [[asm](../asm/bank4/lanmola.asm#L116) · [c](../c/bank4/lanmola.c#L84)]
- Starting from `HelpDropCount` 0 and taking no damage, the tenth segment kill (the second head) brings the count to `$0A`, so that head's death gives a forced help drop (or a fairy if `WorldKillCount` reads `$10`); the first head's death gets only the ordinary 41% roll. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)] `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]
- With `RoomKillCount` at most 2 against `RoomObjCount` 8, the count comparison on leaving never marks the room fully killed. `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](../c/bank4/zelda-lanmola-inits.c#L46)] `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]
- The room still comes back empty: a Lanmola room's list count is 1 (ids `$32`-`$61`), each head's death is banked as one kill in `LevelKillCounts` when Link leaves, and a room not flagged all dead makes its count minus the banked kills on every entry, in or out of the room history. So once one head has died the room makes no Lanmola again while the level stays loaded. (trace, level 9 room `$55`, 20 trials each: three segments killed, out by the south wall and back: ten segments; one worm killed, the other alive: none, `IsRoomAllDead` set; both killed, also with the room written out of the history: none) `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`RoomHistory_ModifyObjCountUW@CalcObjCount`](../asm/bank5/room-history-uw.asm#L86)
- The direction search in the head routine has no exit if all three allowed directions are blocked, but no Lanmola room lets that happen: in their layouts (`$25`, `$26`, `$1A`, `$0A`, `$24`, `$1D`) the only squares with a single open neighbour lie inside the ring of blocks of layout `$1A`, which opens only by its push block, and that moves only when every Lanmola is dead. `Lanmola_UpdateHead@FindNonOpposite` [[asm](../asm/bank4/lanmola.asm#L266) · [c](../c/bank4/lanmola.c#L176)] `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](../c/bank4/push-block.c#L61)]

# Aquamentus

The dragon that stands at the right of its room and breathes three fireballs at a time. Q1 rooms: level 1
`$35` and level 7 `$2A` (both hold a heart container as room item); Q2 rooms are in `docs/levelblock-uw-*-q2.md`.

**Types**
- Object type `$3D`, one routine, no variants. `Aquamentus_Update` [[asm](../asm/bank4/aquamentus.asm#L54) · [c](../c/bank4/aquamentus.c#L49)] [`Obj_Update_JumpTable`](../asm/bank7/object-update-table.asm#L174)
- Attribute byte `$89`: its own update draws it and checks its collisions; it does not turn around after hitting Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- `$60` (HP nibble 6). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)
- Hits to kill: wooden sword 6, white sword 3, magic sword 2 (the sword beam counts as the sword held); rod swing or magic shot 3; wooden arrow 3, silver arrow 2; bomb blast 2. [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182) `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)] `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](../c/bank1/sword-bomb-arrow-collision.c#L92)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]

**Damage to Link**
- Touch: `$0100` = 1 heart (table byte `$01`); blue ring halves it, red ring quarters it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]
- Fireball (type `$55`): `$0080` = half a heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- The magic shield parries a type `$55` fireball when Link's state is `$00`-`$0F` (not swinging or using an item) and he faces against one of the fireball's direction bits; the small shield never does. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- Only the 16x16 box at the top left of the drawn 24x32 body (its head) touches Link: the test is Link's middle within 9 pixels of (X+8, Y+8) on both axes. `Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](../c/bank1/monster-collisions.c#L105)] `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)] `Aquamentus_Draw` [[asm](../asm/bank4/aquamentus.asm#L258) · [c](../c/bank4/aquamentus.c#L165)]

**Weapons**
- Invincibility mask `$E2`: the boomerang (damage type `$02`) and fire (`$20`) do nothing; the boomerang does not stun it and turns back with the parry tune. `Aquamentus_Init` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L40) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L26)] `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Hurt by sword, sword beam and rod swing (type `$01`), arrow (`$04`), bomb blast (`$08`) and magic shot (`$10`). `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- Every weapon is tested against the same point (X+8, Y+8), the head, not the whole drawn body. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](../c/bank1/monster-collisions.c#L105)]
- A hit that hurts sets `ObjInvincibilityTimer` to `$10` (minus 1 every second frame, about 32 frames): meanwhile no weapon is tested, its touch does not hurt Link and the body flashes. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `Obj_DecInvincibilityTimer` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L119) · [c](../c/bank7/object-stubs-destroy-monster.c#L117)]
- Never knocked back: the shove bytes are cleared every frame. `Obj_PlayBossDeathCryAndResetShove` [[asm](../asm/bank4/aquamentus.asm#L70) · [c](../c/bank4/aquamentus.c#L68)]
- The boss cry (sample `$02`) plays on the frame of a hit; the death cry when it dies. `Sample_PlayBossHitCryIfHit` [[asm](../asm/bank4/walker-wanderer-common.asm#L57) · [c](../c/bank4/walker-wanderer-common.c#L37)] `Sample_PlayBossDeathCryIfDying` [[asm](../asm/bank4/walker-wanderer-common.asm#L70) · [c](../c/bank4/walker-wanderer-common.c#L47)]

**Behaviour**
- Each frame: move, shoot, draw, collisions; with the clock (`InvClock`) it neither moves nor shoots. `Aquamentus_Update` [[asm](../asm/bank4/aquamentus.asm#L54) · [c](../c/bank4/aquamentus.c#L49)]
- Moves only horizontally, 1 pixel on every 8th frame (`FrameCounter AND 7` = 0): 0.125 pixels per frame. Y stays `$80`. `Aquamentus_Move` [[asm](../asm/bank4/aquamentus.asm#L86) · [c](../c/bank4/aquamentus.c#L82)] [`Aquamentus_StepsX`](../asm/bank4/aquamentus.asm#L75)
- It paces in legs of 7 or `$F` pixels; one `Random,X` byte per leg gives the length (bit 3) and the direction (bit 0: 0 right, 1 left). `Aquamentus_Move` [[asm](../asm/bank4/aquamentus.asm#L86) · [c](../c/bank4/aquamentus.c#L82)]
- Range: found at X < `$88` it is put at `$88` facing right, at X >= `$C8` at `$C7` facing left, each with a new 7-pixel leg; X stays within `$87`-`$C8`. [`Aquamentus_Move@CheckRightLimit`](../asm/bank4/aquamentus.asm#L125)
- Volley: when `ObjTimer` reads 0, three type `$55` fireballs are created at (X+4, Y) and the timer is set to `Random,X OR $70`: `$70`-`$7F` or `$F0`-`$FF` frames to the next volley. `Aquamentus_Shoot` [[asm](../asm/bank4/aquamentus.asm#L166) · [c](../c/bank4/aquamentus.c#L120)] `Fireball_ShootType55` [[asm](../asm/bank4/aquamentus.asm#L232) · [c](../c/bank4/aquamentus.c#L152)]
- The spawn cloud leaves `ObjTimer` at 6, so the first volley comes 6 frames after Aquamentus starts acting. `Obj_AnimateMetastate` [[asm](../asm/bank7/object-animation.asm#L54) · [c](../c/bank7/object-animation.c#L33)] `Aquamentus_Shoot` [[asm](../asm/bank4/aquamentus.asm#L166) · [c](../c/bank4/aquamentus.c#L120)]
- Each fireball takes the highest free object slot of `$0B`-`$01`; with no free slot it is not made. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)] `Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](../c/bank7/object-stubs-destroy-monster.c#L168)]
- Each fireball aims once at Link's position on its first update, stays in place for `$0F` more frames (it can already hit Link), then flies straight; it is destroyed at the room boundary or on touching Link. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- Fireball speed: one of 9 (X, Y) q-speed pairs, from `$70`/`$00` (1.75 pixels per frame along one axis) to `$50`/`$50` (1.25 on both). [`Fireball_QSpeedsX`](../asm/bank4/monster-shots-fireballs.asm#L268) [`Fireball_QSpeedsY`](../asm/bank4/monster-shots-fireballs.asm#L272)
- Spread: on even frames while Aquamentus's timer runs, the second fireball of a volley moves 1 pixel down and the third 1 pixel up, from creation on; the first is not shifted. `Aquamentus_Shoot@SpreadOutFireballs` [[asm](../asm/bank4/aquamentus.asm#L195) · [c](../c/bank4/aquamentus.c#L123)] [`Aquamentus_ObjFireballOffset`](../asm/ObjVars.inc#L64)
- The mouth is drawn open while `ObjTimer` < `$20`: the `$20` frames before a volley. `Aquamentus_Draw` [[asm](../asm/bank4/aquamentus.asm#L258) · [c](../c/bank4/aquamentus.c#L165)]

**Spawn**
- Made in object slot 1 from monster list id `$3D` (ids `$32`-`$61` always make one object). `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- The init moves it to (`$B0`, `$80`) whatever spawn spot the room gave it, sets the mask and requests roar sample `$10`; it then appears from a spawn cloud. `Aquamentus_Init` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L40) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L26)]
- Non-recurring: one kill saves the room as all dead, and such a room makes nothing again. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)] `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]

**Drops**
- Drop group 3 (type `$3D` is in no group list): an item only when `Random,X` < `$68` (104 in 256). `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- Group 3 items by `WorldKillCycle` (advanced for this kill first), columns 0-9: heart, heart, fairy, rupee, heart, fairy, heart, heart, heart, rupee. [`Drop_ItemTable`](../asm/bank4/drop-items.asm#L132) `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Forced instead: a fairy when `WorldKillCount` = `$10`, else a bomb or 5 rupees when `HelpDropCount` >= `$0A`. `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)]
- The heart container is the room's item, not a drop: secret trigger 7 shows it when no monster is left. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)] [`Secret_RunTrigger_JumpTable`](../asm/bank5/underworld-secrets.asm#L105)

**Notes**
- The spread loop shifts every type `$55` object in the room by its own offset byte, not only this volley's. [`Aquamentus_Shoot@LoopObject`](../asm/bank4/aquamentus.asm#L201)
- Fireballs are not counted in the monster shot limit; only free object slots limit them. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)]
- While Link's invincibility timer, the clock or Link's stun timer is nonzero, fireballs pass through him without being destroyed. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Measured (trace, level 1 room `$35`, Link placed by RAM writes): of 1833 Link positions overlapping the drawn body, exactly the 289 with Link's middle within 9 pixels of (X+8, Y+8) hurt, and Link at Y + 9 or lower was never touched, even overlapping the body. The sword hit it from Link's offsets dx -28..+2, dy -12..+10 facing right; dx -6..+24, dy -12..+10 facing left; dx -10..+12, dy -4..+24 facing up; never from the leg row. A Link facing left or right always stands on a row Y = 8k + 5 (off it only for the frames of a vertical knockback), so the rows 9-10 below its Y never hold a sideways swing; in play (32 fights walked from real entries of level 1 room `$35` and level 7 room `$2A`) these killed it with no touch: row `$75` facing right 11-18 pixels left of its X, rows `$7D`/`$85` at least 9 pixels left, row `$8D` facing up on column `$B0`. `Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](../c/bank1/monster-collisions.c#L105)] `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- The spread runs only in Aquamentus's update: killing it while a volley flies stops the spread, and the outer fireballs fly straight on from where they are (trace in play, level 1 room `$35` and level 7 room `$2A`: the gap between them stopped growing on the frame of the killing hit). [`Aquamentus_Shoot@LoopObject`](../asm/bank4/aquamentus.asm#L201)

# Dodongo

Ordinary damage never hurts a Dodongo. It dies from the second bomb it swallows, or from one sword hit while
a bomb's blast or cloud has it stunned. Only the bomb in object slot `$10` counts for either.

**Types**
- Object types `$31` and `$32` share init, update, HP, attribute and damage values; no Dodongo code tests the type. [`Obj_Update_JumpTable`](../asm/bank7/object-update-table.asm#L174) `Dodongo_Init` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L118) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L70)] `Dodongo_Update` [[asm](../asm/bank4/dodongo.asm#L83) · [c](../c/bank4/dodongo.c#L80)]
- Single Dodongo = monster list id `$32`: ids `$32`-`$61` always make one object, in slot 1. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- Triple Dodongo = list id `$31`: made as often as the room's count field says (slots 1, 2, 3 for a count of 3). `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`LevelInfo_FoeCounts`](../asm/Variables.inc#L716)
- Q1 rooms: single in level 2 `$0E` (the boss room); triple in level 5 `$56` and level 7 `$0C`, `$58`. [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70) [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)
- Facing left or right the body is 32 pixels wide with `ObjX` its left end; facing up or down it is one 16-pixel box at `ObjX`. `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)] `Dodongo_Draw` [[asm](../asm/bank4/dodongo.asm#L611) · [c](../c/bank4/dodongo.c#L394)]

**HP**
- `ObjHP` is `$F0` (nibble `$F`) and decides nothing: the bomb death never reads it, and the sword death comes with HP left. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)]
- Swallowed bombs are counted per object slot in `Dodongo_ObjBombHits`; 2 kill. The count is never reset by Dodongo code (room entry zeroes it). [`Dodongo_ObjBombHits`](../asm/ObjVars.inc#L135) `Dodongo_State1Bloated_Wait` [[asm](../asm/bank4/dodongo.asm#L211) · [c](../c/bank4/dodongo.c#L171)]

**Damage to Link**
- Touch: `$0100` = 1 heart before rings, from either 16-pixel half of the body. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)]
- A bloated Dodongo still hurts on touch; a stunned one does not (no touch is tested while the monster's stun timer is nonzero). `Dodongo_CheckCollisionsStandardSize` [[asm](../asm/bank4/dodongo.asm#L347) · [c](../c/bank4/dodongo.c#L269)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- It shoots nothing. `Dodongo_Update` [[asm](../asm/bank4/dodongo.asm#L83) · [c](../c/bank4/dodongo.c#L80)]

**Weapons**
- General pass: invincibility mask `$FF`. Sword, sword beam, rod, magic shot, arrow and boomerang do no damage, stun or knockback and play the parry tune; bomb blast and fire do nothing at all. `Dodongo_CheckCollisionsStandardSize` [[asm](../asm/bank4/dodongo.asm#L347) · [c](../c/bank4/dodongo.c#L269)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- Shots that overlap it still end: the beam spreads, the arrow sparks, the boomerang turns back. `SwordShot_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L64) · [c](../c/bank1/sword-bomb-arrow-collision.c#L61)] `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)] `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- Stunned (state 2) only: the mask becomes `$FE` for one extra test of slot `$0D`, and that test acts only in sword state 2 (the extended step of a swing). `Dodongo_CheckCollisionsStandardSize` [[asm](../asm/bank4/dodongo.asm#L347) · [c](../c/bank4/dodongo.c#L269)] `Sword_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L192) · [c](../c/bank1/sword-bomb-arrow-collision.c#L132)]
- The rod (slot `$12`), the sword beam (slot `$0E`) and every other weapon are never given that test: only the sword itself kills a stunned Dodongo. `Dodongo_CheckCollisionsStandardSize` [[asm](../asm/bank4/dodongo.asm#L347) · [c](../c/bank4/dodongo.c#L269)]
- One sword hit of any grade kills: it subtracts `$10`/`$20`/`$40` from HP `$F0` and starts knockback, whose `ObjInvincibilityTimer` = `$10` the Dodongo code takes as the kill. `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]
- Only slot `$10` is examined for a bomb; a bomb in slot `$11` is neither eaten nor stuns (trace, the Dodongo held still by the clock set in RAM, its bomb test still running: with the first bomb exploding elsewhere, a second bomb, in slot `$11`, placed in the mouth or at the stun spot did nothing to it). `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)]
- A bomb goes to slot `$11` when slot `$10` still holds a bomb, which is allowed once that bomb is in its blast or cloud (states `$13`, `$14`: `$18` + `$0C` frames). `Bomb_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L63) · [c](../c/bank1/bomb-candle-wield.c#L48)] [`Bomb_StateTimes`](../asm/bank7/bomb.asm#L55)

**Behaviour**
- Each frame: state handler, collisions, bomb test, draw. `ObjState`: 0 walking, 1 bloated, 2 stunned. `Dodongo_Update` [[asm](../asm/bank4/dodongo.asm#L83) · [c](../c/bank4/dodongo.c#L80)] [`Dodongo_UpdateState_JumpTable`](../asm/bank4/dodongo.asm#L108)
- State 0: walks at q-speed `$20` (0.5 pixel per frame, the room-entry default) as a wanderer with turn rate `$20`. `Dodongo_State0Move` [[asm](../asm/bank4/dodongo.asm#L125) · [c](../c/bank4/dodongo.c#L111)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- Turning, at grid points only: when `Random+1,X` <= `$20` (33 in 256) and the chase target is within 8 pixels on one axis, it faces the target along the other axis; otherwise, once its turn timer (a random 0-`$FF` frames, set at each turn) is 0, it turns perpendicular, toward the chase target. `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](../c/bank4/walker-wanderer-common.c#L212)]
- Facing right, down or up it adds `$10` to `ObjX` around the wanderer step and takes it off after, so its tile tests look 16 pixels right of `ObjX`: walking up or down, its 16-pixel body is stopped by obstacles in the next column and walks over those in its own (trace, level 7 room `$0C`, a Dodongo put facing up at Y `$AD` by RAM writes: at X `$60` it walked over the statue in 38 of 40 trials; at X `$50` it never got past Y `$95`). `Dodongo_State0Move` [[asm](../asm/bank4/dodongo.asm#L125) · [c](../c/bank4/dodongo.c#L111)]
- Swallowing needs all of: Dodongo in state 0; the bomb in slot `$10` with its fuse burning (bomb state `$12`, `$30` frames); the bomb's centre in the mouth box. `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)] `Dodongo_TryEatBomb` [[asm](../asm/bank4/dodongo.asm#L469) · [c](../c/bank4/dodongo.c#L338)] [`Bomb_StateTimes`](../asm/bank7/bomb.asm#L55)
- Mouth box, d = Dodongo centre minus bomb centre (bomb centre = bomb X+8, Y+8; Dodongo centre = (`ObjX`+`$10`, `ObjY`+8) facing left or right, (`ObjX`+8, `ObjY`+9) facing up or down): right dx -16..-1, dy -4..+3; left dx 0..+15, dy -4..+3; down dy -16..-1, dx -8..+7; up dy 0..+15, dx -8..+7. `Dodongo_TryEatBomb` [[asm](../asm/bank4/dodongo.asm#L469) · [c](../c/bank4/dodongo.c#L338)] [`Dodongo_MouthNegativeLimitsX`](../asm/bank4/dodongo.asm#L366) [`Dodongo_MouthPositiveLimitsX`](../asm/bank4/dodongo.asm#L371) [`Dodongo_MouthNegativeLimitsY`](../asm/bank4/dodongo.asm#L376) [`Dodongo_MouthPositiveLimitsY`](../asm/bank4/dodongo.asm#L381)
- In words: the bomb must lie in the front half of the body, on the Dodongo's own row (or column): a bomb dropped where the head will walk over it while the fuse burns is eaten. `Dodongo_TryEatBomb` [[asm](../asm/bank4/dodongo.asm#L469) · [c](../c/bank4/dodongo.c#L338)]
- A swallowed bomb leaves slot `$10` at once and never explodes; the Dodongo goes to state 1, substate 0. `Dodongo_TryEatBomb` [[asm](../asm/bank4/dodongo.asm#L469) · [c](../c/bank4/dodongo.c#L338)]
- Stun needs all of: Dodongo in state 0; the bomb in slot `$10` in its blast (state `$13`, `$18` frames) or cloud (state `$14`, `$0C` frames); the two centres within -12..+11 pixels on both axes. `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)] `Dodongo_IsBombInRange` [[asm](../asm/bank4/dodongo.asm#L538) · [c](../c/bank4/dodongo.c#L368)] [`Dodongo_BombNegativeLimits`](../asm/bank4/dodongo.asm#L527)
- So a bomb stuns instead of being eaten when it is outside the mouth box for the whole fuse but within 12 pixels of the centre during the following `$24` frames: placed too far ahead, off the row, or beside the body. `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)]
- Bloated, first bomb: substate 0 `$20` frames (the bomb is counted on its first frame), substate 1 `$40` frames (drawn bloated), substate 4 one frame, then state 0: 97 frames standing still. `Dodongo_State1Bloated_Wait` [[asm](../asm/bank4/dodongo.asm#L211) · [c](../c/bank4/dodongo.c#L171)] [`Dodongo_BloatedWaitTimes`](../asm/bank4/dodongo.asm#L96) `Dodongo_State1Bloated_End` [[asm](../asm/bank4/dodongo.asm#L276) · [c](../c/bank4/dodongo.c#L219)]
- Bloated, second bomb (count >= 2): substates 0 and 1 as above, substate 2 another `$40` frames (drawn flickering), then substate 3: the death starts on the 161st frame after the bomb was swallowed. `Dodongo_State1Bloated_Wait` [[asm](../asm/bank4/dodongo.asm#L211) · [c](../c/bank4/dodongo.c#L171)] `Dodongo_State1Bloated_Die` [[asm](../asm/bank4/dodongo.asm#L271) · [c](../c/bank4/dodongo.c#L208)]
- Stunned: `ObjStunTimer` is set to `$20` and drops 1 every 10 frames; the state ends when it reads 1: 301-310 frames. The Dodongo stands still, eats no bomb, and can be killed by the sword from the first frame. `Dodongo_State2Stunned` [[asm](../asm/bank4/dodongo.asm#L171) · [c](../c/bank4/dodongo.c#L136)] [`ObjStunTimer`](../asm/Variables.inc#L52)
- After the stun it stays in place until the timer reaches 0 (up to 10 more frames). `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](../c/bank7/walker-move.c#L34)]
- With the clock (`InvClock`) it does not walk, but the bomb test still runs. `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](../c/bank7/walker-move.c#L34)] `Dodongo_Update` [[asm](../asm/bank4/dodongo.asm#L83) · [c](../c/bank4/dodongo.c#L80)]

**Spawn**
- Appears from a spawn cloud at the spot the room gave its slot; the init requests roar sample `$20` and faces it right when `Random,X` < `$80`, else left. `Dodongo_Init` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L118) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L70)] `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)]
- Type `$32` is non-recurring: once killed, its room makes nothing again. Type `$31` is below that range: a triple room counts its kills like an ordinary room and refills once it has left the six-room history. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)] `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]

**Drops**
- Both deaths start the death sparkle directly, not through the shared kill routine: `WorldKillCount` and `HelpDropCount` do not go up. When the sparkle ends, `WorldKillCycle` and `RoomKillCount` step and the drop is chosen. `Dodongo_State1Bloated_Die` [[asm](../asm/bank4/dodongo.asm#L271) · [c](../c/bank4/dodongo.c#L208)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)] `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Sword death: the kill sets `HelpDropCount` = `IsHelpDropBomb` = `$0A`, which forces the next drop set up (normally this Dodongo's) to be a bomb (item `$00`) with no random roll, and then zeroes both bytes. `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)] [`Drop_SetUpItem@SetHelpItem`](../asm/bank4/drop-items.asm#L244)
- Exceptions to the forced bomb: `WorldKillCount` = `$10` gives a fairy instead; Link harmed before the sparkle ends zeroes both bytes and the drop becomes the ordinary one. `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)] [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210)
- Bomb death: the ordinary drop of group 3 (types `$31`/`$32` are in no group list): only when `Random,X` < `$68`, item by kill cycle column 0-9: heart, heart, fairy, rupee, heart, fairy, heart, heart, heart, rupee. [`Drop_SetUpItem@RandomlyCancel`](../asm/bank4/drop-items.asm#L253) [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122) [`Drop_ItemTable`](../asm/bank4/drop-items.asm#L132)
- Bomb death with the help counters already at their cap from earlier kills gives the forced bomb or 5 rupees like any monster. `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)]
- The room item (heart container in level 2 `$0E`, bombs or 5 rupees in the triple rooms) is separate: secret trigger 7 shows it when no monster is left. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)] [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70)

**Notes**
- (trace) Level 2 room `$0E`, two bombs placed 16 pixels in front of the walking Dodongo's nose: each was swallowed on the frame the bomb's X was 24 pixels right of `ObjX` (dx = -16); it stood 97 frames after the first, the death began 161 frames after the second, and 19 frames later the slot held a fairy (group 3, kill cycle 4 -> 5, roll passed). Two bombs used; `WorldKillCount` and `HelpDropCount` unchanged. `Dodongo_TryEatBomb` [[asm](../asm/bank4/dodongo.asm#L469) · [c](../c/bank4/dodongo.c#L338)] `Dodongo_State1Bloated_Wait` [[asm](../asm/bank4/dodongo.asm#L211) · [c](../c/bank4/dodongo.c#L171)] [`Drop_ItemTable`](../asm/bank4/drop-items.asm#L132)
- (trace) Same room, one bomb placed 52 pixels ahead of the Dodongo's centre: not eaten; the Dodongo was stunned in the cloud (bomb state `$14`) on the frame the centres were 12 pixels apart. One wooden sword stab: HP `$F0` -> `$E0`, death at once, both help bytes `$0A`; 19 frames later the slot held a bomb (item `$00`) and both bytes read 0. One bomb used. `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)] `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)] [`Drop_SetUpItem@SetHelpItem`](../asm/bank4/drop-items.asm#L244)
- (trace) Left alone, that stun lasted 311 frames and Link standing on the stunned Dodongo lost no health. `Dodongo_State2Stunned` [[asm](../asm/bank4/dodongo.asm#L171) · [c](../c/bank4/dodongo.c#L136)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Bomb economy: eating costs 2 bombs per Dodongo and gives a random drop; smoke and sword costs 1 and returns a bomb drop. `Dodongo_State1Bloated_Wait` [[asm](../asm/bank4/dodongo.asm#L211) · [c](../c/bank4/dodongo.c#L171)] `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)]
- One ticking bomb feeds one Dodongo (the first to test it removes it), but one blast or cloud can stun every Dodongo within range, each testing slot `$10` itself. `Dodongo_TryEatBomb` [[asm](../asm/bank4/dodongo.asm#L469) · [c](../c/bank4/dodongo.c#L338)] `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)]
- The first frame of the bloat empties slot `$10` a second time: a bomb or candle fire put there on that frame is lost. `Dodongo_State1Bloated_Wait` [[asm](../asm/bank4/dodongo.asm#L211) · [c](../c/bank4/dodongo.c#L171)]
- The bomb test still runs on the death frame (state is back to 0): a ticking bomb in the mouth box is removed with no effect. `Dodongo_Update` [[asm](../asm/bank4/dodongo.asm#L83) · [c](../c/bank4/dodongo.c#L80)]
- The stun timer is not cleared by the sword death, and a bloated Dodongo cannot be stunned or fed (both need state 0). `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](../c/bank4/dodongo.c#L232)] `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](../c/bank4/dodongo.c#L290)]

# Manhandla

Five objects: four hands around a base that cannot die. Killing the last hand kills the whole thing; every
dead hand makes the rest faster.

**Types**
- Object type `$3C` for all five segments: hands in object slots 1-4 (up, down, left, right of the base, 16 pixels away), base in slot 5. `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)] [`Manhandla_SegmentOffsetsX`](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L139) [`Manhandla_SegmentOffsetsY`](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L143)
- Attribute byte `$89` (copied from slot 1 to all five). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)]
- Q1 rooms: level 3 `$4D` (boss room), level 4 `$10`, level 8 `$2E`, `$6E`, `$7D`. [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70) [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)

**HP**
- `$40` per segment (nibble 4, copied from slot 1). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)]
- Hits to kill one hand: wooden sword 4, white sword 2, magic sword 1; rod swing or magic shot 2; wooden arrow 2, silver arrow 1; bomb blast 1. [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182) `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)] `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](../c/bank1/sword-bomb-arrow-collision.c#L92)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]

**Damage to Link**
- Touch of any segment: `$0100` = 1 heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Fireball (type `$56`): `$0100` = 1 heart before rings; no shield parries type `$56`. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- A hand that was just hit is not tested against Link while its invincibility timer runs (`$10`, about 32 frames); the base always is. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)]

**Weapons**
- Invincibility mask `$E2` on all five: boomerang (no stun) and fire do nothing. `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)]
- Hurt by sword, sword beam, rod swing, arrow, bomb blast, magic shot. `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- A bomb blast (state `$13`) hits every segment whose middle is under `$18` pixels from the bomb's middle on both axes, and its damage `$40` equals a hand's HP: with the hands at their start spacing, a bomb less than 8 pixels from the base's position on both axes kills all four hands in one frame (trace, the segments held in place by RAM writes every frame: one bomb on the base killed all four on the same frame). `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](../c/bank1/sword-bomb-arrow-collision.c#L92)] `Collision_TestPointsWithThresholds` [[asm](../asm/bank1/object-overlap-test.asm#L98) · [c](../c/bank1/object-overlap-test.c#L83)] [`Manhandla_SegmentOffsetsY`](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L143)
- No knockback: the Manhandla code never runs the knockback move, and resets the shove bytes when a segment dies. `Manhandla_Move` [[asm](../asm/bank4/manhandla.asm#L316) · [c](../c/bank4/manhandla.c#L189)] `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)]
- The base takes hits but cannot die: its dying metastate is reset in the same frame and its invincibility timer is cleared every frame, so a weapon overlapping it hits on every frame. `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)]
- Once the base's HP is used up, each further hit on it runs the kill counting again (`WorldKillCount` + 1, `HelpDropCount` + 1 up to `$0A`). `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- The boss cry plays when a hand is hit, the death cry when the last hand dies. `Sample_PlayBossHitCryIfHit` [[asm](../asm/bank4/walker-wanderer-common.asm#L57) · [c](../c/bank4/walker-wanderer-common.c#L37)] `Sample_PlayBossDeathCry` [[asm](../asm/bank4/drop-items.asm#L88) · [c](../c/bank4/drop-items.c#L62)]

**Behaviour**
- The update runs once per segment per frame, the base (slot 5) before the hands (slots 4 to 1); only the base steers and changes speed, for all five. `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)]
- Speed is 16-bit (pixels.fraction per frame) and starts at `$0080` = 0.5 pixel per frame. It applies to each axis of the 8-way direction, so a diagonal moves the full amount on both. `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)] `Manhandla_Move` [[asm](../asm/bank4/manhandla.asm#L316) · [c](../c/bank4/manhandla.c#L189)]
- Speed-up: in each frame in which the base finds that a hand died, every segment gains `$0080`: 1.0, 1.5, 2.0 pixels per frame with 3, 2, 1 hands left. [`Manhandla_Update@LoopSegment`](../asm/bank4/manhandla.asm#L72) [`Manhandla_SegmentJustDied`](../asm/ObjVars.inc#L168)
- Hands that die in the same frame give only one step, so killing several at once leaves the rest slower. `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)] [`Manhandla_CheckCollisions@FlagHandDied`](../asm/bank4/manhandla.asm#L283)
- Direction: one random 8-way direction at init. Every `$10` frames the base turns: `Random,X` >= `$80` at most one 45-degree step toward the chase target, else at random (`Random+1,X` >= `$A0` none, >= `$50` clockwise, else counterclockwise); all segments copy it. [`Manhandla_Update@TurnIfNeeded`](../asm/bank4/manhandla.asm#L95) `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)] `Dir_TurnObjRandomly8` [[asm](../asm/bank4/fairy-flyer-common.asm#L527) · [c](../c/bank4/fairy-flyer-common.c#L464)]
- No tile collision. A segment that crosses a room bound is reversed, and the base hands that direction to all segments on its next update. `Manhandla_Move` [[asm](../asm/bank4/manhandla.asm#L316) · [c](../c/bank4/manhandla.c#L189)] `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)] [`Manhandla_BounceDir`](../asm/ObjVars.inc#L170)
- Fireballs: a hand may shoot only on the frame its animation frame changes to 0, and then only if `Random+1,X` >= `$E0` (1 in 8) and object slot 7 is empty. `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)]
- The animation accumulator grows by the pixels moved plus a random 0-3 each frame, so faster hands reach that frame, and shoot, more often. [`Manhandla_Move@IncFrameAccum`](../asm/bank4/manhandla.asm#L385)
- Fireball limit: a fireball takes the highest free slot, so at most slots `$0B`-`$07` (5) hold fireballs. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)] `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)]
- Each fireball (type `$56`) aims once at Link, waits `$0F` frames, then flies straight at 1.25-1.75 pixels per frame. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)] [`Fireball_QSpeedsX`](../asm/bank4/monster-shots-fireballs.asm#L268)
- The base does not shoot. `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)]
- No Manhandla code reads `InvClock`: the clock does not stop it; it only keeps its touch and its fireballs from hurting Link (trace: it kept moving with the clock set). `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]

**Spawn**
- The room makes one type `$3C` object in slot 1; its init turns slots 1-5 into the five segments, with no spawn cloud, and requests roar sample `$40`. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)]
- The base stays on the spawn spot the room gave slot 5 (every slot `$01`-`$09` gets one); the hands are placed around it. `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L106)] `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)]
- Non-recurring: once killed the room makes nothing again. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)] `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]

**Drops**
- A hand that dies while another hand remains becomes a dead dummy (type `$5D`): no `RoomKillCount` or `WorldKillCycle` step and no drop. [`Manhandla_CheckCollisions@MakeDeadDummy`](../asm/bank4/manhandla.asm#L290) `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)] [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96)
- The last hand keeps type `$3C` through its death sparkle: it is Manhandla's one counted kill and its one drop, group 3 (item only when `Random,X` < `$68`). The base becomes a dying dead dummy. `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)] `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- Every hand's death adds 1 to `WorldKillCount` and to `HelpDropCount` when the killing hit lands. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- The room item (heart container in level 3 `$4D`) is shown by the room's secret trigger when no monster is left. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)]

**Notes**
- What counts as the kill: the death of the last of slots 1-4 still holding type `$3C`. Nothing done to the base ends the fight. [`Manhandla_CheckCollisions@CountHands`](../asm/bank4/manhandla.asm#L242)
- Hits on the base inflate `WorldKillCount` and `HelpDropCount`: a bomb blast overlapping it scores on every one of its `$18` frames (the first uses up the base's HP `$40`), and a bomb hit that brings `HelpDropCount` to `$0A` makes the next forced drop a bomb (trace, level 3 room `$4D`, Link invincible: the first stab on the base took both counters from 0 to 8, the next to 19 and `$0A`; the last hand then dropped 5 rupees). `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- The collision check restores each segment's direction and timer afterwards, so hitting Link never turns Manhandla. `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](../c/bank4/manhandla.c#L124)]

# Gleeok

A fixed body with one to four necks. Each neck's head must be cut off with the sword; cut-off heads fly around
and cannot be destroyed. The boss dies when every neck has lost its head.

**Types**
- Object types `$42`-`$45`: number of necks = type - `$41` (1 to 4). The Gleeok object is slot 1. `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](../c/bank4/gleeok.c#L120)] `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]
- Type `$46`: a cut-off flying head. `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)]
- Q1 rooms: level 4 `$13` type `$43` (2 heads), level 6 `$18` type `$44` (3), level 8 `$3C` type `$45` (4). No room of either quest uses type `$42`. [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70) [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)
- The body is not an object: 6 sprites at fixed X `$74`-`$84`, Y `$57` and `$67`; it cannot be hit and does not hurt. `Gleeok_WriteBodySprites` [[asm](../asm/bank4/gleeok-head-body.asm#L412) · [c](../c/bank4/gleeok-head-body.c#L267)] `Gleeok_DrawBody` [[asm](../asm/bank4/gleeok-head-body.asm#L391) · [c](../c/bank4/gleeok-head-body.c#L243)]

**HP**
- Slots 1-6 get HP `$A0` at init. Only slot 5 (the head of the neck being processed) and slot 1 (its base) are ever hit-tested. `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)] `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]
- All necks are worked on in the same slots and `ObjHP` is not part of the per-neck data: every attached head shares the one HP byte of slot 5, whichever head is hit. `Gleeok_Update@LoadNeckBytes` [[asm](../asm/bank4/gleeok.asm#L195) · [c](../c/bank4/gleeok.c#L129)] `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)]
- The first head falls after `$A0` damage in total; cutting a head sets the byte to `$60` for the next. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]
- Sword hits: first head 10 wooden, 5 white, 3 magic; each later head 6, 3, 2. Rod swing (`$20`): 5, then 3. [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182) `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- Flying head: HP `$F0` from the table, but it cannot die. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)]

**Damage to Link**
- Neck base (slot 1, types `$42`-`$45`) and flying head (`$46`): `$0100` = 1 heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Attached head: slot 5 has object type 0, so the damage byte is entry 0 of the table, `$60`: `$0060` = 3/8 of a heart. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)] `Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](../c/bank1/link-collision-harm.c#L113)] [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Fireball (type `$56`): `$0100` = 1 heart; no shield parries it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- The middle neck segments (slots 2-4) are drawn only: they neither hurt Link nor take hits. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]

**Weapons**
- Invincibility mask `$FE` on slots 1-6: only damage type `$01` hurts (sword, sword beam, rod swing). Boomerang, arrow, bomb, fire and magic shot do nothing. `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- A hit that hurts sets the invincibility timer of slot 5 (or 1) to `$10`, about 32 frames; the timer is shared like the HP, so meanwhile no head (or no base) can be hit or hurts Link. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `Gleeok_Update@LoadNeckBytes` [[asm](../asm/bank4/gleeok.asm#L195) · [c](../c/bank4/gleeok.c#L129)]
- No knockback: the shove bytes are cleared after every collision check. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]
- The neck base can be hit (the body writhes: its animation runs at 7 frames per step instead of `$11` for 6 steps) but its death is cancelled every time. `Gleeok_CheckSegmentCollisions@ResetMetastate` [[asm](../asm/bank4/gleeok-head-body.asm#L240) · [c](../c/bank4/gleeok-head-body.c#L117)] `Gleeok_DrawBody` [[asm](../asm/bank4/gleeok-head-body.asm#L391) · [c](../c/bank4/gleeok-head-body.c#L243)]
- The flying head is hit-tested (its slot has no mask), but its metastate, shove bytes and invincibility timer are zeroed every frame: it is never killed or shoved. `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)]

**Behaviour**
- Each frame the body is drawn, then every living neck is loaded into slots 1-6, drawn and hit-tested; a neck moves, and its head may shoot, only when `FrameCounter AND 3` equals its index: once every 4 frames. `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](../c/bank4/gleeok.c#L120)]
- Attached head: 1 pixel in X and 1 in Y per move; the X step reverses every `$30` moves and the Y step every `$18` moves (first reversal after half that). No random numbers. `Gleeok_MoveHead` [[asm](../asm/bank4/gleeok-head-body.asm#L285) · [c](../c/bank4/gleeok-head-body.c#L177)]
- Necks start at X `$7C`, Y `$6F` (base) to `$83` (head); heads of necks 0-3 start moving after 0, `$0C`, `$18`, `$24` of their moves (0, 48, 96, 144 frames). `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)] [`Gleeok_SegmentStartYs`](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L48) `Gleeok_DecHeadDelay` [[asm](../asm/bank4/gleeok-head-body.asm#L340) · [c](../c/bank4/gleeok-head-body.c#L211)]
- Reach: a segment (head included) at or beyond its limit from the one below is pulled 2 pixels back; the limit per axis is at most `$0B` pixels. The base never moves. `Gleeok_MoveNeck` [[asm](../asm/bank4/gleeok.asm#L290) · [c](../c/bank4/gleeok.c#L192)] `Gleeok_CalcSegmentLimits` [[asm](../asm/bank4/gleeok.asm#L456) · [c](../c/bank4/gleeok.c#L264)]
- Attached head fireball: on its move frame, type `$56` when `Random+5` < `$20` (1 in 8) and object slot `$0B` is empty. `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](../c/bank4/gleeok.c#L120)]
- Flying head fireball: on a frame where its distance counter is even, `Random+1,X` < `$20` and slot `$0B` is empty. `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)]
- Fireball limit: the new fireball takes the highest free slot, which is `$0B`, so one Gleeok fireball exists at a time, attached and flying heads together. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)] `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](../c/bank4/gleeok.c#L120)]
- Cutting a head (slot 5 killed): shared HP = `$60`, a flying head (type `$46`) appears at the head's position in slot 7 + neck index (`$07`-`$0A`), the neck's bit is set in `GleeokDeadNeckMask` and the neck is skipped from then on. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)] [`GleeokDeadNeckMask`](../asm/Variables.inc#L405)
- Flying head: a blue-Keese-style flyer with start speed `$BF` and top speed `$E0`; flight states 0 speed up, 1 decide, 2 chase Link, 3 wander; it never slows or rests. `Gleeok_InitFlyingHead` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L240) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L151)] [`Gleeok_FlyingHeadFlight_JumpTable`](../asm/bank4/gleeok.asm#L118)
- Its decide state picks chase when `Random+1,X` < `$D0` (208 in 256), else wander; 5 turns `$10` frames apart, then it decides again. `Flyer_GleeokHeadDecideState` [[asm](../asm/bank4/gleeok.asm#L130) · [c](../c/bank4/gleeok.c#L107)] `Flyer_SetStateAndTurns` [[asm](../asm/bank4/bubble-keese.asm#L216) · [c](../c/bank4/bubble-keese.c#L164)]
- Death: when the set bits of `GleeokDeadNeckMask` equal the neck count, slot 1 starts its death sparkle (metastate `$11`), the death cry plays and slots `$02`-`$0A` are emptied, which removes the flying heads. Slot `$0B` (a fireball) is left. `Gleeok_CheckSegmentCollisions@BossDied` [[asm](../asm/bank4/gleeok-head-body.asm#L250) · [c](../c/bank4/gleeok-head-body.c#L151)]

**Spawn**
- The room makes one object in slot 1; the init sets up all four necks whatever the type, without a spawn cloud, and requests roar sample `$10`. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] `Gleeok_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L59) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L47)]
- Non-recurring: once killed the room makes nothing again. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)] `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]

**Drops**
- The dying slot 1 is one counted kill (`WorldKillCycle`, `RoomKillCount`) with one drop of group 3: item only when `Random,X` < `$68`. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)] `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- Every cut-off head, and every cancelled "death" of a neck base, adds 1 to `WorldKillCount` and (up to `$0A`) to `HelpDropCount`. Once the base's HP is used up, each frame of a stab's overlap can count, so a single stab adds several kills (trace, level 4 room `$13`, Link invincible: +4 and +10 within single stabs). Any harm to Link zeroes both counters, also in the middle of such a swing, so the pump reaches `$0A` only while Link is not hurt (trace in play, level 8 room `$3C`: an 8-kill swing reset by a head's bite). `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)] [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210)
- The heart container of the level 4 and level 8 rooms is the room item, shown by the secret trigger when no monster is left. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)] [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70)

**Notes**
- Total sword hits on heads for a kill: 2 heads `$A0` + `$60`; 3 heads `$A0` + 2 x `$60`; 4 heads `$A0` + 3 x `$60`. Hits on any head count toward the head that falls next. `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](../c/bank4/gleeok-head-body.c#L105)]
- Heads and neck bases are drawn in the first sprite records, in front of Link, and do not flash when hit; the body flashes instead while slot 5's timer runs. `Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L65) · [c](../c/bank4/gleeok-head-body.c#L57)] `Gleeok_WriteBodySprites` [[asm](../asm/bank4/gleeok-head-body.asm#L412) · [c](../c/bank4/gleeok-head-body.c#L267)]
- The flying head's hits still subtract from its HP `$F0`; once that is used up, each further hit runs the kill counting (`WorldKillCount`, `HelpDropCount`) although the death is cancelled. `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- The Gleeok sprite palette row is chosen for types `$43`-`$45` only; type `$42` would get the level's own row. [`Palette_BossObjTypes`](../asm/bank7/init-mode5-play.asm#L49)
- The horizontal distance in the neck stretch code is a value minus itself (always 0), so its horizontal contraction handlers never run. `Gleeok_StretchNeck` [[asm](../asm/bank4/gleeok.asm#L493) · [c](../c/bank4/gleeok.c#L287)] `Gleeok_ContractSegmentX` [[asm](../asm/bank4/gleeok.asm#L612) · [c](../c/bank4/gleeok.c#L398)]

# Digdogger

A large body that no weapon can touch. Playing the recorder in its room makes it shrink and split into small
Digdoggers, which are ordinary monsters.

**Types**
- `$38`: big Digdogger that splits into 3; `$39`: big one that splits into 1 (its init rewrites the type to `$38`); `$18`: small (child) Digdogger. One update routine for all. `Digdogger_InitWith3Children` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L65) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L42)] `Digdogger_InitWith1Child` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L99) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L57)] `Digdogger_Update` [[asm](../asm/bank4/digdogger.asm#L202) · [c](../c/bank4/digdogger.c#L132)]
- The number of children is the room-wide byte `ChildDigdoggerCount`, set by the init. [`ChildDigdoggerCount`](../asm/Variables.inc#L420) `Digdogger_InitWith1Child` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L99) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L57)]
- Q1 rooms: level 5 `$24` type `$39` (boss room); level 7 `$1C` and `$39` type `$38`, `$6C` type `$39`. [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70) [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)
- Attribute bytes: big `$A9` (bit `$20`: Link's weapons are not tested against it), small `$81`. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)
- The big body is 32x32 pixels: bounds and touch are tested at four 16x16 corners, at (0,0), (`$10`,`$10`), (`$10`,0), (0,`$10`) from its position. `Digdogger_CheckBigCollisionsAndDraw` [[asm](../asm/bank4/digdogger.asm#L253) · [c](../c/bank4/digdogger.c#L204)] [`Digdogger_CornerOffsetsX`](../asm/bank4/digdogger.asm#L72) [`Digdogger_CornerOffsetsY`](../asm/bank4/digdogger.asm#L77)

**HP**
- Big: `$F0` (nibble `$F`), never reduced. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- Small: `$80` (nibble 8), loaded when the child's slot is initialized. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](../c/bank7/object-init-table.c#L30)]
- Hits to kill a small one: wooden sword 8, white sword 4, magic sword 2; rod swing or magic shot 4; wooden arrow 4, silver arrow 2; bomb blast 2; candle fire 8. [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182) `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)] `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](../c/bank1/sword-bomb-arrow-collision.c#L92)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]

**Damage to Link**
- Touch of either size: `$0200` = 2 hearts before rings (table bytes `$02` for `$18`, `$38`, `$39`). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- No projectiles. `Digdogger_Update` [[asm](../asm/bank4/digdogger.asm#L202) · [c](../c/bank4/digdogger.c#L132)]
- No touch is tested while it is stunned, or on most frames of the shrink. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)] `Digdogger_HandleFlute@Shrinking` [[asm](../asm/bank4/digdogger.asm#L108) · [c](../c/bank4/digdogger.c#L73)]

**Weapons**
- Big: attribute bit `$20` makes the collision pass skip every weapon test; nothing hits, stuns or is parried, weapons pass through. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)
- Small: no Digdogger code sets an invincibility mask (the byte is 0 from the room-entry clear), so every weapon hurts it and the boomerang stuns it (`ObjStunTimer` `$10`, in 10-frame units). [`Digdogger_HandleFlute@LoopMakeChild`](../asm/bank4/digdogger.asm#L139) `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)] `Util_ClearRam0300UpTo` [[asm](../asm/bank7/ppu-tablejump-input.asm#L162) · [c](../c/bank7/ppu-tablejump-input.c#L105)]
- A stunned Digdogger does not move. `Digdogger_Update` [[asm](../asm/bank4/digdogger.asm#L202) · [c](../c/bank4/digdogger.c#L132)]
- A hit small one gets the usual invincibility timer `$10` (about 32 frames), but no Digdogger routine moves it by knockback. `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)] `Digdogger_Update` [[asm](../asm/bank4/digdogger.asm#L202) · [c](../c/bank4/digdogger.c#L132)]

**Behaviour**
- The recorder in a dungeon only sets `FluteUsedState` from 0 to 1 (plus the tune and the `$98`-frame freeze in which nothing is updated); once nonzero, further uses change nothing. [`Flute_Wield@FlagFluteUsed`](../asm/bank7/flute.asm#L127) `Flute_Wield` [[asm](../asm/bank7/flute.asm#L49) · [c](../c/bank7/flute.c#L26)] `Mode5Play_Update` [[asm](../asm/bank7/mode5-play-update.asm#L59) · [c](../c/bank7/mode5-play-update.c#L34)]
- `FluteUsedState` is one byte for the room, zeroed on room entry: the recorder must be played in the Digdogger's room, any time after entering. [`FluteUsedState`](../asm/Variables.inc#L439) `Digdogger_Update` [[asm](../asm/bank4/digdogger.asm#L202) · [c](../c/bank4/digdogger.c#L132)]
- In the recorder's own frame (B+0; the Digdogger's update runs after Link's) a big Digdogger sets `ObjTimer` to `$40` and `FluteUsedState` to 2 and stops moving, so the shrink starts inside the freeze: the object timers keep counting down while nothing is updated (trace). `Digdogger_HandleFlute` [[asm](../asm/bank4/digdogger.asm#L91) · [c](../c/bank4/digdogger.c#L59)]
- Shrink: `$40` frames without moving, drawn small except on the frames the timer reads `$30`, `$20`, `$10`, when it is drawn big and tested for touch. `Digdogger_HandleFlute@Shrinking` [[asm](../asm/bank4/digdogger.asm#L108) · [c](../c/bank4/digdogger.c#L73)]
- Split, when the timer reads 0, which it does inside the freeze: the split comes on the first play frame after it, B+152 (trace, 12 RNG phases; not `$98` + `$40` frames after B), the small one taking HP `$80` at B+153 and first hittable at B+168, after its spawn cloud. `FluteUsedState` back to 1, `RoomObjCount` = number of children, death cry, the parent's type cleared. `Digdogger_HandleFlute@MakeChildren` [[asm](../asm/bank4/digdogger.asm#L128) · [c](../c/bank4/digdogger.c#L90)]
- Children are written to the slots right after the parent's (not tested for being free), all at the position of object slot 1, each with a random 8-way direction. [`Digdogger_HandleFlute@LoopMakeChild`](../asm/bank4/digdogger.asm#L139)
- A child slot unused since room entry is still uninitialized with a spawn cloud pending: the child first loads attribute `$81` and HP `$80`, plays the cloud, then moves. [`Digdogger_HandleFlute@LoopMakeChild`](../asm/bank4/digdogger.asm#L139) `Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](../c/bank7/object-init-table.c#L30)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]
- With the clock (`InvClock`) or while stunned, the flute handling is skipped: a big Digdogger neither starts nor continues its shrink. `Digdogger_Update` [[asm](../asm/bank4/digdogger.asm#L202) · [c](../c/bank4/digdogger.c#L132)]
- Speed is 16-bit and changes by 1 per frame toward a target, flipping at the target: big `$003F` at start, then between `$0040` and `$0080`; small from `$003F` up to `$0180`, then between `$0140` and `$0180`. `Digdogger_SpeedUp` [[asm](../asm/bank4/digdogger.asm#L364) · [c](../c/bank4/digdogger.c#L276)] `Digdogger_SlowDown` [[asm](../asm/bank4/digdogger.asm#L389) · [c](../c/bank4/digdogger.c#L292)] `Digdogger_SetTargetSpeed` [[asm](../asm/bank4/digdogger.asm#L414) · [c](../c/bank4/digdogger.c#L306)]
- Pixels per frame = speed high byte + carry of (low byte AND `$E0`) added to a fraction: big 0.25-0.5 (0.125 at the very start), small 1.25-1.5 once up to speed, which takes `$141` frames from the split. `Digdogger_Move` [[asm](../asm/bank4/digdogger.asm#L437) · [c](../c/bank4/digdogger.c#L331)] `Digdogger_SpeedUp` [[asm](../asm/bank4/digdogger.asm#L364) · [c](../c/bank4/digdogger.c#L276)]
- The speed applies to each axis of the 8-way direction; no tile collision, only the room bounds, which reverse the direction. `Digdogger_Move` [[asm](../asm/bank4/digdogger.asm#L437) · [c](../c/bank4/digdogger.c#L331)] `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)]
- Every `$10` frames it turns at most one 45-degree step: `Random,X` >= `$80` toward the chase target, else at random (`Random+1,X` >= `$A0` none, >= `$50` clockwise, else counterclockwise). `Digdogger_ChangeSpeedAndTurn` [[asm](../asm/bank4/digdogger.asm#L215) · [c](../c/bank4/digdogger.c#L153)] `Dir_TurnObjTowardTarget8` [[asm](../asm/bank4/fairy-flyer-common.asm#L407) · [c](../c/bank4/fairy-flyer-common.c#L352)] `Dir_TurnObjRandomly8` [[asm](../asm/bank4/fairy-flyer-common.asm#L527) · [c](../c/bank4/fairy-flyer-common.c#L464)]

**Spawn**
- One object in slot 1 from list id `$38` or `$39`, from a spawn cloud at the room's spawn spot, random 8-way direction, roar sample `$40`. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] `Digdogger_InitWith3Children` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L65) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L42)]
- Non-recurring: the first kill of a small one saves the room as all dead, so it makes nothing again once left, even with other small ones alive. Leaving before any kill brings back the big one (trace, level 7 rooms `$39` and `$1C`: one small one killed, out and back, the room empty; split with none killed, out and back, a big Digdogger). The children appear stacked on the parent's spot and spread within about 40 frames; a stab on the stack hurts all of them (trace in play: all three killed on one frame). `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)] `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)] [`Digdogger_HandleFlute@LoopMakeChild`](../asm/bank4/digdogger.asm#L139)

**Drops**
- The split removes the parent without the death code: no kill counted, no drop. `Digdogger_HandleFlute@MakeChildren` [[asm](../asm/bank4/digdogger.asm#L128) · [c](../c/bank4/digdogger.c#L90)]
- Each small one is an ordinary kill of drop group 3 (type `$18` is in no group list): item only when `Random,X` < `$68`. `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- The room item (heart container in level 5 `$24`) is shown by the room's secret trigger when no monster is left. `Secret_CheckUnderworld` [[asm](../asm/bank5/underworld-secrets.asm#L61) · [c](../c/bank5/underworld-secrets.c#L50)] [`Level_BlockUW1to6Q1`](../asm/bank6/level-blocks-common-data.asm#L70)

**Notes**
- Before the recorder the big Digdogger cannot be affected in any way; without the recorder the room cannot be cleared. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `Digdogger_HandleFlute` [[asm](../asm/bank4/digdogger.asm#L91) · [c](../c/bank4/digdogger.c#L59)]
- The shrink path does not test the size: while one big Digdogger shrinks (`FluteUsedState` = 2), every other Digdogger in the room takes it too and splits when its own `ObjTimer` reads 0. `Digdogger_HandleFlute@Shrinking` [[asm](../asm/bank4/digdogger.asm#L108) · [c](../c/bank4/digdogger.c#L73)]
- Each child runs the 3-children init, so `ChildDigdoggerCount` reads 3 after any split, and writes the roar request; but the split then requests the boss death cry in the same frame, which replaces it. [`Digdogger_HandleFlute@LoopMakeChild`](../asm/bank4/digdogger.asm#L139) `Digdogger_InitWith3Children` [[asm](../asm/bank4/aquamentus-digdogger-dodongo-inits.asm#L65) · [c](../c/bank4/aquamentus-digdogger-dodongo-inits.c#L42)] `Sample_PlayBossDeathCry` [[asm](../asm/bank4/drop-items.asm#L88) · [c](../c/bank4/drop-items.c#L62)]
- A corner of the big body that crosses a room bound reverses the direction; two such corners in one frame cancel out. `Digdogger_CheckBigCollisionsAndDraw` [[asm](../asm/bank4/digdogger.asm#L253) · [c](../c/bank4/digdogger.c#L204)]

# Gohma (blue, red)

A stationary-looking boss that paces out and back from one spot. Only an arrow flying up into the fully open eye deals damage.

**Types**
- `$33` (sprite palette row 1) and `$34` (row 2); both run the same update. `Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](../c/bank4/gohma.c#L58)] `Gohma_SetSpriteAttributes` [[asm](../asm/bank4/gohma.asm#L301) · [c](../c/bank4/gohma.c#L162)]
- Attribute byte `$C9`: draws and collides itself, half-width collision middle (X + 4), does not turn round after hitting Link. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**HP**
- Type `$33`: `$60` (3 wooden or 2 silver arrows). Type `$34`: `$20` (1 arrow of either kind). [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)]

**Damage to Link**
- Touch: damage byte `$02` = `$0200`, 2 hearts before rings, on any of the five collision parts. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Gohma_CheckCollisions` [[asm](../asm/bank4/gohma.asm#L322) · [c](../c/bank4/gohma.c#L175)]
- Fireball type `$56`: `$0100`, 1 heart before rings; no shield blocks it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- Each ring grade halves both (blue 1/2, red 1/4). `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]

**Weapons**
- Invincibility mask `$FB`: every damage type except the arrow (4) is refused. Sword, sword shot, rod, magic shot and boomerang only play the parry sound; bomb and fire do nothing, silently. `Gohma_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L221) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L135)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- The boomerang does not stun it (damage type 2 is masked). `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- An arrow harms only when all three hold: it hit collision part 3 or 4 (the eye), the eye state is 3 (fully open), and the arrow's direction is up (`8`). Otherwise only the parry sound. `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)]
- Arrow damage is `$20` wooden, `$40` silver. `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](../c/bank1/sword-bomb-arrow-collision.c#L170)]
- Collision runs in 5 parts, 8 pixels apart, from `ObjX - $10` (part 5) to `ObjX + $10` (part 1), tested left to right; part 4 is at `ObjX - 8`, part 3 at `ObjX`. `Gohma_CheckCollisions` [[asm](../asm/bank4/gohma.asm#L322) · [c](../c/bank4/gohma.c#L175)]
- X window of the eye: an arrow turns into a spark on the first part it overlaps, so the eye is reached only when the arrow's hit point X is `ObjX - 1` to `ObjX + $0E`; with Link facing up the hit point is the arrow's X + 6, so the arrow's X must be Gohma's `ObjX - 7` to `ObjX + 8`. `Gohma_CheckCollisions` [[asm](../asm/bank4/gohma.asm#L322) · [c](../c/bank4/gohma.c#L175)] `Collision_CheckThinWeaponVsMonster_Thresholds` [[asm](../asm/bank1/object-overlap-test.asm#L47) · [c](../c/bank1/object-overlap-test.c#L49)]
- An arrow that touches any part is used up (spark), hit or not. `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)] `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](../c/bank1/sword-bomb-arrow-collision.c#L198)]
- An arrow on part 3 or 4 with the eye at state 3 starts Gohma's invincibility timer (`$10`, about 32 frames with no weapon or Link test on any part), whatever the arrow's direction: a sideways arrow into the open eye does no damage but still buys that pause. [`Shove_Begin@Gohma`](../asm/bank1/shove-knockback.asm#L199)
- Knockback never moves Gohma. `Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](../c/bank4/gohma.c#L58)]

**Behaviour**
- Eye states: 0 and 1 closed (alternating every 8 frames), 2 half open, 3 fully open. `Gohma_Update@AnimateClosedEye` [[asm](../asm/bank4/gohma.asm#L215) · [c](../c/bank4/gohma.c#L108)] [`Gohma_ObjEyeState`](../asm/CommonVars.inc#L17)
- An opening lasts `$80` frames: `$11` frames at state 2, `$60` (96) frames at state 3, `$0F` frames at state 2. `Gohma_Update@AnimateEye` [[asm](../asm/bank4/gohma.asm#L152) · [c](../c/bank4/gohma.c#L94)] [`Gohma_ObjEyeOpenTimer`](../asm/ObjVars.inc#L183)
- Openings start when a counter reaches 0; it is reloaded with `$C0 OR Random,X` and drops by 1 on odd `FrameCounter` frames only, so openings start 384 to 510 frames apart. The counter is 0 on room entry: the eye starts opening on the first update. [`Gohma_Update@DecNextOpenEyeCounter`](../asm/bank4/gohma.asm#L167) [`Gohma_ObjNextOpenEyeCounter`](../asm/ObjVars.inc#L181)
- Movement: 1 pixel every 2 frames. Direction by `Random,X`: `>= $B0` right, `>= $60` left, else down (never up first). It goes `$20` pixels (64 frames), reverses, comes back `$20` pixels, then picks again after one still frame. `Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](../c/bank4/gohma.c#L58)] [`Gohma_ObjDistTraveled`](../asm/ObjVars.inc#L179)
- It therefore always returns to its start point and stays within X `$60`-`$A0`, Y `$70`-`$90`; no tile or room-bound test is made. `Gohma_Update@Move` [[asm](../asm/bank4/gohma.asm#L90) · [c](../c/bank4/gohma.c#L65)]
- Fireball: type `$56` every `$41` (65) frames, independent of the eye; the first on the first update. Only a full object table (slots `$01`-`$0B`) stops it; fireballs are not counted against the 4-shot limit. `Gohma_Update@ShootAnimateCollide` [[asm](../asm/bank4/gohma.asm#L197) · [c](../c/bank4/gohma.c#L113)] `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)]
- The update has no clock test: with the clock Gohma still moves, cycles its eye and shoots, but neither it nor its fireballs can touch Link. `Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](../c/bank4/gohma.c#L58)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]

**Spawn**
- Placed at (`$80`, `$70`) with no spawn cloud; roar sample request `$20`; shoot timer set to 1. `Gohma_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L221) · [c](../c/bank4/gleeok-manhandla-gohma-inits.c#L135)]

**Drops**
- Ordinary death; the types are in no drop list, so drop group 3 (rate `$68`/256, about 41%, unless a forced drop applies). `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)] [`Drop_GroupRates`](../asm/bank4/drop-items.asm#L122)
- One kill saves the dungeon room as all dead when Gohma is the room's first monster type (types `$32`-`$48` except `$3A`/`$3B`). `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]

**Notes**
- A counted hit ends in the parry sound request too (fall-through), replacing the "harmed" sound: the sound is not a reliable sign of a miss. `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](../c/bank4/gohma.c#L195)]
- Because parts are tested left to right, an arrow slightly left of the eye (hit point X `<= ObjX - 2`) sparks on the leg part and is wasted. `Gohma_CheckCollisions` [[asm](../asm/bank4/gohma.asm#L322) · [c](../c/bank4/gohma.c#L175)]

# Moldorm

Two five-segment worms made from one room object. Killing any segment shortens the worm from the tail.

**Types**
- `$41`; attribute byte `$C1` (draws and collides itself, half-width collision middle, does not turn round after hitting Link). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)]
- Ten segments in object slots `$01`-`$0A`: worm A slots `$01`-`$05` (head `$05`), worm B slots `$06`-`$0A` (head `$0A`). `Moldorm_Init` [[asm](../asm/bank4/moldorm-init.asm#L38) · [c](../c/bank4/moldorm-init.c#L24)]

**HP**
- `$20` per segment, copied from slot `$01` to all ten. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) [`Moldorm_Init@LoopSegment`](../asm/bank4/moldorm-init.asm#L43)
- A segment that is "killed" gets HP `$20` back at once (see Notes); damage never carries from one segment to another. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)]

**Damage to Link**
- Touch: damage byte `$80` = `$0080`, half a heart before rings, per segment. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Weapons**
- No invincibility mask is set (the byte is 0 after room entry), so every weapon's damage counts: sword `$10`/`$20`/`$40`, sword shot the same, rod `$20`, magic shot `$20`, arrow `$20`/`$40`, bomb `$40`, fire `$10`. `Moldorm_Init` [[asm](../asm/bank4/moldorm-init.asm#L38) · [c](../c/bank4/moldorm-init.c#L24)] `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)]
- So one kill takes 2 wooden sword hits or 2 fire hits, and 1 hit of anything stronger. `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](../c/bank1/weapon-damage-death.c#L120)] [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)
- The boomerang sets the segment's stun timer but does no damage; nothing in the update tests the stun timer, so the segment keeps moving, yet its touch cannot hurt Link while stunned (trace, level 2 room `$3E`: a stunned segment moved on through its 160 stunned frames without hurting Link held on it, and hurt him on the frame the stun ran out). A sword kill of a stunned segment clears its stun, the death being cancelled by the tail swap, so that segment can touch Link on the same frame (trace in play, level 2 room `$3E`: 5 hurts). `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- A hit starts the usual `$10` invincibility timer (about 32 frames without any test on that segment), but never moves or turns it: direction and timer are restored after the collision pass and the update never runs the knockback. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)] `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]

**Behaviour**
- All segments move 1 pixel every 2 frames (flyer speed `$80`), in 8 directions, with no tile collision. `Flyer_Move` [[asm](../asm/bank4/fairy-flyer-common.asm#L250) · [c](../c/bank4/fairy-flyer-common.c#L208)] `Moldorm_Init` [[asm](../asm/bank4/moldorm-init.asm#L38) · [c](../c/bank4/moldorm-init.c#L24)]
- Only the heads steer. When a head's timer runs out it picks chase (state 2) if `Random,X >= $40`, else wander (state 3), with 8 turns `$10` frames apart: a state lasts `$80` frames. `Moldorm_DecideFlightState` [[asm](../asm/bank4/moldorm.asm#L281) · [c](../c/bank4/moldorm.c#L187)] `Moldorm_ChangeFlyingState` [[asm](../asm/bank4/moldorm.asm#L189) · [c](../c/bank4/moldorm.c#L126)]
- Chase turns toward the chase target (not always Link); wander turns by `Random+1,X`: `>= $A0` straight, `$50`-`$9F` one step right, `< $50` one step left. `Moldorm_Chase` [[asm](../asm/bank4/moldorm.asm#L172) · [c](../c/bank4/moldorm.c#L105)] `Moldorm_Wander` [[asm](../asm/bank4/moldorm.asm#L210) · [c](../c/bank4/moldorm.c#L141)]
- Every `$10` frames (8 pixels) each segment takes the old direction of the one ahead, so the body follows the head's path. `Moldorm_PropagateDirs` [[asm](../asm/bank4/moldorm.asm#L229) · [c](../c/bank4/moldorm.c#L163)]
- A segment whose direction is 0 is skipped entirely: not moved, not drawn, not hittable, harmless. At the start only the heads have a direction; one more segment leaves the start point every `$10` frames. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)] `Moldorm_PropagateDirs` [[asm](../asm/bank4/moldorm.asm#L229) · [c](../c/bank4/moldorm.c#L163)]
- A head at a room bound does not reverse at once: the reversed direction is stored and applied at the next propagation. `Moldorm_DeferBounce` [[asm](../asm/bank4/fairy-flyer-common.asm#L358) · [c](../c/bank4/fairy-flyer-common.c#L289)] [`Moldorm_ObjBounceDir`](../asm/ObjVars.inc#L114)
- The clock stops all movement and steering; segments are still drawn and hittable. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)]

**Spawn**
- One type `$41` object becomes ten segments, all at (`$80`, `$70`), no spawn cloud; head directions come from `Random+5` and `Random+10` (AND 7, 8-way). `Moldorm_Init` [[asm](../asm/bank4/moldorm-init.asm#L38) · [c](../c/bank4/moldorm-init.c#L24)]
- `RoomObjCount` is set to 8, not 10. It makes no difference: the count is read again only when the room is left, and there one kill already marks a room whose first type is `$41` as cleared. `Moldorm_Init` [[asm](../asm/bank4/moldorm-init.asm#L38) · [c](../c/bank4/moldorm-init.c#L24)] `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]

**Drops**
- Only the two head deaths (type `$41`) advance `WorldKillCycle`, add to `RoomKillCount` and can drop an item (drop group 3, rate `$68`/256). `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)] `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]
- The 8 tail deaths are dead dummies (type `$5D`): no drop, no kill cycle step, no room kill. [`Drop_NoDropTypes`](../asm/bank4/drop-items.asm#L96) `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Every one of the 10 kills still adds 1 to `WorldKillCount` and (up to `$0A`) to `HelpDropCount` when the hit lands. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

**Notes**
- Killing any segment removes the worm's tail instead: the lowest slot of that worm still holding type `$41` becomes a dead dummy at the hit segment's position, and the hit segment lives on with HP `$20`. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)]
- A worm therefore dies after 5 kills anywhere on it; the fifth kills the head itself. It does not matter which segment is hit. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)]
- `RoomKillCount` ends at 2, below the `RoomObjCount` of 8, but type `$41` is non-recurring: one head kill saves the dungeon room as all dead when Moldorm is the room's first monster type. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]
- Each kill plays the boss death cry. `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](../c/bank4/moldorm.c#L36)]

# Patra

A slow flyer circled by eight children. The body cannot be hit by any weapon until every child is dead.

**Types**
- Patra `$47` with eight children of type `$25`; Patra `$48` with eight children of type `$26`. Patra is object slot `$01`, the children slots `$02`-`$09`. `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)]
- The two types differ only in the children's orbit patterns and turn rate. `Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](../c/bank4/patra.c#L142)]

**HP**
- Patra `$B0` (both types): 11 wooden, 6 white or 3 magic sword hits. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)
- Child `$60` (both types): 6 wooden, 3 white or 2 magic sword hits. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)

**Damage to Link**
- Touch of Patra or of a child: damage byte `$02` = `$0200`, 2 hearts before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)
- Patra shoots nothing. `Patra_Update` [[asm](../asm/bank4/patra.asm#L62) · [c](../c/bank4/patra.c#L39)]

**Weapons**
- Invincibility mask `$FE` on Patra and on every child: only damage type 1 hurts (sword, sword shot, rod swing). Arrow, boomerang and magic shot are parried with the sound; bomb and fire silently. `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)] `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](../c/bank1/weapon-damage-death.c#L88)]
- No boomerang stun (type 2 masked). `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](../c/bank1/weapon-damage-death.c#L57)]
- While any slot `$02`-`$09` holds a child (`$25` or `$26`), Patra is tested against Link only; weapons are not tested against the body at all. [`Patra_Update@LoopChildren`](../asm/bank4/patra.asm#L77)
- Children test nothing (weapons or Link) until the last child (slot `$09`) has appeared and set Patra's state to 1; a child still waiting to appear is not drawn either. `Patra_UpdateChild` [[asm](../asm/bank4/patra.asm#L191) · [c](../c/bank4/patra.c#L107)] `Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](../c/bank4/patra.c#L142)]
- After a hit the target has the usual `$10` invincibility timer (about 32 frames) before it can be hit again. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)] `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](../c/bank1/shove-knockback.c#L44)]

**Behaviour**
- Patra flies as a flyer: start speed `$1F`, speeds up 1 unit per frame until `(speed AND $E0) >= $40`, and never slows again: 1 pixel every 4 frames from then on (1 pixel per 8 frames while still at `$20`). `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)] `Flyer_Move` [[asm](../asm/bank4/fairy-flyer-common.asm#L250) · [c](../c/bank4/fairy-flyer-common.c#L208)]
- Then it alternates: chase the chase target if `Random,X >= $40` (3 in 4), else wander; 7 turns `$10` frames apart, then choose again. `Patra_DecideFlightState` [[asm](../asm/bank4/patra.asm#L148) · [c](../c/bank4/patra.c#L92)] [`Patra_ControlFlight_JumpTable`](../asm/bank4/patra.asm#L134)
- Children appear one at a time straight above Patra: slot `$02` at once, each later slot when slot `$02`'s angle reaches its entry, so they end up 1/8 circle apart. Start radius `$2C` pixels (type `$25`), `$18` (type `$26`). [`Patra_ChildStartAngles`](../asm/bank4/patra.asm#L164) [`Patra_UpdateChild@Ready`](../asm/bank4/patra.asm#L215)
- Orbit: 32 angle steps per circle, decreasing `$70`/256 step per frame for type `$25` (about 73 frames per orbit) and `$60`/256 for type `$26` (about 85 frames). `Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](../c/bank4/patra.c#L142)] `Obj_DecreaseOrbitAngle` [[asm](../asm/bank4/orbit-rotation-math.asm#L181) · [c](../c/bank4/orbit-rotation-math.c#L93)]
- Two patterns, chosen by a maneuver index (0 or 1) held by Patra. Type `$25`: 0 = circle, 1 = ring half as tall (ellipse). Type `$26`: 0 = small circle, 1 = circle twice as wide. [`Patra_Child1RotationCosineBits`](../asm/bank4/patra.asm#L169) [`Patra_Child2RotationBits`](../asm/bank4/patra.asm#L174) [`Patra_Child1RotationSineBits`](../asm/bank4/patra.asm#L181)
- The index changes the size of a child's steps, not its place, so a pattern starts from wherever the child is at the flip (trace, level 9 rooms `$61` and `$16`, 20 entries each). Index 0: a ring 38-53 pixels from Patra for type `$25`, 18-35 for type `$26`. Type `$25`, index 1: each child keeps its sideways swing and halves its up-and-down swing about the height it had at the flip, so the eight no longer share a ring and pass 0-59 pixels from Patra, through its middle. Type `$26`, index 1: each child circles twice as wide about a point on the far side of Patra, so the whole ring swells from about 21 to 85 pixels from Patra and back once per orbit. `Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](../c/bank4/patra.c#L142)] `Obj_MoveAlongOrbit` [[asm](../asm/bank4/orbit-rotation-math.asm#L51) · [c](../c/bank4/orbit-rotation-math.c#L35)]
- The index flips when the maneuver timer (the `ObjTimer` of slot `$02`) is 0 and the child in slot `$03` is at angle 0; the timer is then reloaded with `$FF` frames. So the pattern changes at most once per 255 frames. [`Patra_Update@TryChangeManeuver`](../asm/bank4/patra.asm#L96) [`Patra_ManeuverTimes`](../asm/bank4/patra.asm#L52)
- Children follow Patra by adding its last per-frame displacement to their own position before rotating. `Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](../c/bank4/patra.c#L142)] `Patra_Update` [[asm](../asm/bank4/patra.asm#L62) · [c](../c/bank4/patra.c#L39)]
- No clock test in Patra's or the children's update: they keep flying and orbiting with the clock, but cannot touch Link. `Patra_Update` [[asm](../asm/bank4/patra.asm#L62) · [c](../c/bank4/patra.c#L39)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]

**Spawn**
- Placed at (`$80`, `$70`) facing up; room flyer top speed `$40`; roar sample request `$40`. The init writes the child type and mask into slots `$02`-`$09`. `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)]
- The children have no spawn cloud. [`Obj_Init_JumpTable`](../asm/bank7/object-init-table.asm#L177) `Obj_ResetMetastateAndTimer` [[asm](../asm/bank7/flute-secret-pond.asm#L69) · [c](../c/bank7/flute-secret-pond.c#L56)]

**Drops**
- A killed child becomes a dead dummy (type `$5D`): no drop, no `WorldKillCycle` step, no `RoomKillCount`. `DeadDummy_SetObjType` [[asm](../asm/bank4/zelda-guard-fire.asm#L133) · [c](../c/bank4/zelda-guard-fire.c#L98)] `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)]
- Each child kill still adds to `WorldKillCount` and `HelpDropCount` (up to `$0A`). `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]
- Patra itself dies as an ordinary monster in drop group 3 (rate `$68`/256). `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]

**Notes**
- The first pattern flip does not wait `$FF` frames: the `$FF` that Patra's init puts in the timer is zeroed on the next frame by the init of the child in slot `$02`, so the index goes 0 -> 1 the first time the child in slot `$03` reaches angle 0, 63 frames after Patra's init for type `$47` and 74 for type `$48`; later flips follow every 292-293 frames for type `$47` (trace). `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)] [`Patra_Update@TryChangeManeuver`](../asm/bank4/patra.asm#L96)
- The flip needs the angle byte of slot `$03` to read 0, whether or not a child is still there: once the child in slot `$03` is dead its angle stands still and the pattern never changes again (trace: that child put into its death state in either pattern, 10 entries of each Patra type: no flip in the next 1500 frames, against 5 or 6 with any other child or none killed). The death of the child in slot `$02` uses that slot's timer and leaves it 0, so the next flip comes as soon as slot `$03`'s angle reads 0 (trace: within 100 frames instead of up to 293). [`Patra_Update@TryChangeManeuver`](../asm/bank4/patra.asm#L96)
- Trace of the weapons (Link beside the ring for 400 frames, 10 entries per weapon and Patra type): the sword and the sword shot hurt the children; 170 silver arrows, 50 bombs and 170 boomerang throws did nothing, and no child was stunned. The body kept HP `$B0` under the sword with eight children or one alive and died to three magic sword hits with none. `Patra_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L42) · [c](../c/bank4/patra-ganon-inits.c#L36)] [`Patra_Update@LoopChildren`](../asm/bank4/patra.asm#L77)
- The sword shot counts as sword damage against children and body alike, at the damage of the sword held. `SwordShot_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L64) · [c](../c/bank1/sword-bomb-arrow-collision.c#L61)]

# Ganon

Type `$3E`. The fight has an entry scene, an invisible sword phase, and a brown phase in which only the silver arrow kills.

**Types**
- `$3E`, one variant; 32x32 pixels, drawn as four 16x16 quarters. `Ganon_DrawBody` [[asm](../asm/bank4/ganon-draw-collisions.asm#L297) · [c](../c/bank4/ganon-draw-collisions.c#L190)]

**HP**
- `$F0`, used only as a hit counter for the sword phase: 15 wooden (`$10`), 8 white (`$20`) or 4 magic (`$40`) sword hits. [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107) `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)] [`Sword_DamagePoints`](../asm/bank1/sword-bomb-arrow-collision.asm#L182)
- At 0 HP he does not die: HP returns to `$F0` and he turns brown. [`Ganon_CheckCollisions@CheckHarmed`](../asm/bank4/ganon-draw-collisions.asm#L408)

**Damage to Link**
- Touch: damage byte `$04` = `$0400`, 4 hearts before rings. His middle is (X + `$10`, Y + `$10`); Link is hit when both axis distances to Link's middle are under 9 pixels. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)]
- The touch is tested on every fight frame, also while he is invisible. `Ganon_ScenePhase2_Fight` [[asm](../asm/bank4/ganon.asm#L156) · [c](../c/bank4/ganon.c#L119)]
- Fireball type `$56`: `$0100`, 1 heart before rings; no shield blocks it. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Weapons**
- Invincibility mask `$FA` (only sword-class 1 and arrow 4 unmasked), but his own collision routine tests only two weapons: the sword in slot `$0D` and an arrow in slot `$12`. Sword shot, rod, bombs, fire, boomerang and magic shot are never tested. `Ganon_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L96) · [c](../c/bank4/patra-ganon-inits.c#L61)] `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)]
- Blue (state 0): the sword hits only while his timer is 0, i.e. while he is invisible, and only in sword state 2 (fully extended). `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)] `Sword_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L192) · [c](../c/bank1/sword-bomb-arrow-collision.c#L132)]
- Each sword hit makes him visible and motionless for `$40` frames, during which he cannot be hurt; no knockback, no flashing. [`Ganon_CheckCollisions@CheckHarmed`](../asm/bank4/ganon-draw-collisions.asm#L408) [`Ganon_CheckCollisions@UndoDeath`](../asm/bank4/ganon-draw-collisions.asm#L417)
- Brown (state nonzero): the sword is not tested. Only an arrow in flight (slot `$12`, state `$10`) is tested, and only when `InvArrow` = 2 (silver arrow); a wooden arrow passes through. `Ganon_CheckCollisions@CheckArrowCollision` [[asm](../asm/bank4/ganon-draw-collisions.asm#L427) · [c](../c/bank4/ganon-draw-collisions.c#L231)] [`InvArrow`](../asm/Variables.inc#L559)
- The silver arrow hit starts the death; nothing else can kill him. `Ganon_CheckCollisions@CheckArrowCollision` [[asm](../asm/bank4/ganon-draw-collisions.asm#L427) · [c](../c/bank4/ganon-draw-collisions.c#L231)] [`Ganon_ObjDyingCount`](../asm/ObjVars.inc#L202)

**Behaviour**
- Scene phase 0: Link is halted holding a Triforce piece in the dark for `$40` frames, then the room fades to light. Phase 1: `$C0` more frames, then control returns and the fight (phase 2) begins. `Ganon_ScenePhase0_LiftInDark` [[asm](../asm/bank4/ganon.asm#L71) · [c](../c/bank4/ganon.c#L62)] `Ganon_ScenePhase1_LiftInLight` [[asm](../asm/bank4/ganon.asm#L127) · [c](../c/bank4/ganon.c#L90)]
- Blue, timer 0: not drawn; moves 1 pixel per frame with the Blue Wizzrobe's teleport movement (passes over blocks and water, turns toward Link at intervals). `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](../c/bank4/ganon.c#L162)] `Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile` [[asm](../asm/bank4/wizzrobe.asm#L164) · [c](../c/bank4/wizzrobe.c#L153)]
- While moving he shoots a type `$56` fireball whenever `FrameCounter AND $3F` = 0 (every 64 frames) if a monster slot is free; it aims once at Link's position. `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](../c/bank4/ganon.c#L162)] `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- Trace of the fireballs (480 of them): every one was born on a frame with `FrameCounter AND $3F` = 0, 4 pixels right of his position, stood there 18 frames (it harms on touch meanwhile) and then flew at 1.7 to 1.9 pixels per frame; a hit cost 1 heart, 1/2 with the blue ring, 1/4 with the red. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)] `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- When the visible timer reaches 1 he jumps to Y `$A0`, X `$30` (even `FrameCounter`) or `$B0` (odd) and goes invisible again. That frame is 63 frames after the hit, so a hit on an even frame brings him back at `$B0`, one on an odd frame at `$30` (trace, 11 hits). `Ganon_RandomizeLocation` [[asm](../asm/bank4/ganon.asm#L180) · [c](../c/bank4/ganon.c#L148)] [`Ganon_StartXs`](../asm/bank4/ganon.asm#L223)
- Brown: state starts at `$FF` and drops by 1 on odd frames (about 510 frames). He stands still, does not shoot, is drawn every frame until the state is below `$30`, then flickers. At 0 he turns blue at a start spot with full HP: the sword phase starts over. The state reaches 0 on an odd frame, so that spot is always X `$B0` (trace, 5 brown phases: blue again at `$B0` 509-510 frames after the hit, flickering for the last 94). `Ganon_UpdateBrownState` [[asm](../asm/bank4/ganon.asm#L234) · [c](../c/bank4/ganon.c#L183)]
- Dying: a count rises 1 per frame. Below `$50` the body is drawn; at `$50` he becomes ashes (8 rays burst out, boss death cry); at `$A0` the room item appears at the ashes and `RoomKillCount` is incremented. `Ganon_UpdateDying` [[asm](../asm/bank4/ganon.asm#L271) · [c](../c/bank4/ganon.c#L212)] `Ganon_SetUpBurstRays` [[asm](../asm/bank4/ganon-draw-collisions.asm#L86) · [c](../c/bank4/ganon-draw-collisions.c#L66)]

**Spawn**
- No spawn cloud. The init halts Link (state `$40`) with Link's timer at `$40` and requests the roar. `Ganon_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L96) · [c](../c/bank4/patra-ganon-inits.c#L61)]
- The init sets no position: he stands on the spawn spot the room gave slot `$01`, which differs from entry to entry (trace, 20 entries by the south door, each with `SpawnCycle` written to a random value: (`$50`,`$5D`) 5, (`$A0`,`$5D`) 4, (`$60`,`$7D`) 4, (`$A0`,`$9D`) 2, (`$90`,`$7D`) 2, (`$30`,`$6D`) 2, (`$80`,`$8D`) 1). The spot follows `SpawnCycle`, which games taking the same path through the level reach with the same value: in 827 recorded arrivals along one first-quest walk he stood at (`$50`,`$5D`) every time. From the south door no stance beside that spot is reachable in his 63 still frames, but the hit just after his first step is certain: up the X `$78` column to row `$6D`, left to X `$70` and a stab hits him 71 frames after control returns, 8 frames after his first step (he is at (`$50`,`$64`)), on every arrival, since his spot, his first step and Link's walk are all fixed (in play: 40 of 40 real arrivals with different frame counters and random bytes). No fireball hits Link before the stab; one he fired while still can reach Link after it, which costs Link a hit, not Ganon his. He is drawn there from frame 50 of the scene to its end at frame 272. `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)] [`SpawnCycle`](../asm/Variables.inc#L460) `Ganon_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L96) · [c](../c/bank4/patra-ganon-inits.c#L61)]
- He starts the fight with direction 0 and so stands still, hidden, on that spot until his turn counter first reads a multiple of `$40`: his first step comes 63 frames into the fight, toward Link on the vertical axis; after that he turns every 64 frames, each time on the other axis (trace, 20 entries: 440 of 440 turns). `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](../c/bank4/ganon.c#L162)] `Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded` [[asm](../asm/bank4/wizzrobe.asm#L226) · [c](../c/bank4/wizzrobe.c#L196)]

**Drops**
- None: his object is never destroyed and never becomes a dropped item. `Ganon_UpdateDying` [[asm](../asm/bank4/ganon.asm#L271) · [c](../c/bank4/ganon.c#L212)]
- The Triforce of Power is the room item (object slot `$13`), activated 160 frames after the arrow hit, unless the room flags say it was already taken. `Ganon_ActivateRoomItem` [[asm](../asm/bank4/ganon-draw-collisions.asm#L541) · [c](../c/bank4/ganon-draw-collisions.c#L328)]
- Taking it halts Link for `$C0` frames of fanfare; `InvPowerTriforce` is set only when the fanfare ends. `Item_BeginPowerTriforceFanfare` [[asm](../asm/bank1/tile-block-power-triforce.asm#L152) · [c](../c/bank1/tile-block-power-triforce.c#L103)] `Item_UpdatePowerTriforceFanfare` [[asm](../asm/bank1/tile-block-power-triforce.asm#L99) · [c](../c/bank1/tile-block-power-triforce.c#L72)]
- Secret trigger 3 opens the room's shutters once `InvPowerTriforce` is nonzero. `Secret_Trigger3PowerTriforce` [[asm](../asm/bank5/underworld-secrets.asm#L255) · [c](../c/bank5/underworld-secrets.c#L215)]

**Notes**
- Clock: Ganon's movement and shooting have no clock test, and his touch test skips the clock and stun tests other monsters use; it tests only Link's invincibility timer. The clock adds `$10` to that timer every frame and the timer loses 1 on even frames, so the byte wraps and reads 0 on some frames (trace of the timer with the clock set). The hole is moot here: room entry turns the clock off, so it never runs in his room (mechanics.md "# Timers", "Invincibility timers"). `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)] `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](../c/bank7/mode5-play-update.c#L84)] `Link_ResetStateAndClock` [[asm](../asm/bank7/init-mode-dispatch.asm#L354) · [c](../c/bank7/init-mode-dispatch.c#L266)]
- His fireballs do use the ordinary test: with the clock they fly through Link. `MonsterShot_CheckLinkCollision` [[asm](../asm/bank4/monster-shots-fireballs.asm#L249) · [c](../c/bank4/monster-shots-fireballs.c#L171)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Shield: nothing of Ganon's can be blocked; type `$56` fireballs are never parried and his body is not a shot. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- The cancelled sword "death" still ran the kill bookkeeping: `WorldKillCount` + 1 and `HelpDropCount` + 1 (up to `$0A`) each time he turns brown. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)] [`Ganon_CheckCollisions@UndoDeath`](../asm/bank4/ganon-draw-collisions.asm#L417)
- A missed brown phase costs the whole sword count again: his HP is already back at `$F0` when he turns brown. `Ganon_UpdateBrownState` [[asm](../asm/bank4/ganon.asm#L234) · [c](../c/bank4/ganon.c#L183)]
- The death burst uses object slots `$02`-`$09` for its rays without testing that they are free. `Ganon_SetUpBurstRays` [[asm](../asm/bank4/ganon-draw-collisions.asm#L86) · [c](../c/bank4/ganon-draw-collisions.c#L66)]
- Pause and submenu stop the object timers but not `FrameCounter`: an odd number of paused frames during his visible phase swaps the corner he comes back at (trace: after a hit on an even frame, 13 paused frames brought him back at `$30`, 12 at `$B0`). [`Nmi_Isr@UpdateTimers`](../asm/bank7/run-game-nmi.asm#L239) `Ganon_RandomizeLocation` [[asm](../asm/bank4/ganon.asm#L180) · [c](../c/bank4/ganon.c#L148)]
- He shoots only while invisible, on frames with `FrameCounter AND $3F` = 0. The first frame he can be hit again is 64 frames after a hit (on the 63rd he is already invisible, but his timer still reads 1 and the sword is not tested). If the first hit lands L frames after a shooting frame and each re-hit d frames after that 64th frame (d = 0: a hit on it), no fireball comes during the sword phase as long as L is at least 1 and L plus the sum of the d is at most 64; an odd d moves the next reappearance to the other corner. A first hit on a shooting frame (L = 0) cancels that shot, but he then fires on his first hittable frame unless every re-hit lands on it (d = 0) (trace, 10 cases: none at 5, 63 and 64; at least one at 65 to 71; in 827 recorded fights, 247 chains at most 64 without a fireball and 319 over 64 with one, the only 8 exceptions all with L = 0). `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](../c/bank4/ganon.c#L162)] [`Ganon_CheckCollisions@CheckHarmed`](../asm/bank4/ganon-draw-collisions.asm#L408)
- His touch needs Link's middle within 9 pixels of his, while the sword reaches farther, so Link can stand inside his sprite and stab: facing up against the bottom wall (Y `$B1`-`$BD`) on column X `$30`, `$38` or `$40` at the left spot, or `$B0`, `$B8` or `$C0` at the right one (facing up Link's X is a multiple of 8), a swing extended 64 frames after the previous hit, his first hittable frame, hits him with Link unhurt. Facing left from the right wall also works, on rows `$A5`/`$AD` with X `$C2`-`$D0`; there he must first walk about 4 pixels toward Link, so the earliest re-hit has d = 4 (trace in play, walked from real arrivals; column `$C0` is from the code: in play the bottom-right statue blocked the way down to it). `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](../c/bank4/ganon-draw-collisions.c#L216)] `Sword_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L192) · [c](../c/bank1/sword-bomb-arrow-collision.c#L132)]

# Trap

The dungeon blade trap. It cannot be hurt; it charges when Link lines up with it and creeps back.

**Types**
- `$49` and `$4A` are generators: `$49` makes six traps, `$4A` four. Every trap made is type `$49`. `Trap_Init_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L134) · [c](../c/bank1/trap-rupee-stash.c#L80)]
- Attribute byte `$A1`: bit `$20` means Link's weapons are never tested against it, so it cannot be damaged, stunned or killed. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70) `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]

**Damage to Link**
- Touch: damage byte `$01` = `$0100`, 1 heart before rings (blue ring half, red ring a quarter). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](../c/bank1/link-collision-harm.c#L134)]

**Shield**
- None: a trap is not a shot (type below `$53`), so it harms on overlap whatever Link faces. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Behaviour**
- Start spots (X, Y) by object slot: 1 (`$20`,`$5D`), 2 (`$20`,`$BD`), 3 (`$D0`,`$5D`), 4 (`$D0`,`$BD`); slots 5 and 6 (type `$49` only) (`$40`,`$8D`), (`$B0`,`$8D`). [`Trap_StartXs`](../asm/bank1/trap-rupee-stash.asm#L112) [`Trap_StartYs`](../asm/bank1/trap-rupee-stash.asm#L117)
- Trigger lines (state 0), comparing `ObjX`/`ObjY` of Link and trap: if `|Link Y - trap Y| < $0E` and the X's differ, it wants to charge horizontally toward Link; otherwise, if `|Link X - trap X| < $0E` and the Y's differ, vertically toward Link. `Trap_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L189) · [c](../c/bank1/trap-rupee-stash.c#L115)]
- The charge starts only in a direction the slot allows: slot 1 right or down, 2 right or up, 3 left or down, 4 left or up, 5 right only, 6 left only (always toward the room's middle). A refused horizontal wish is not followed by the vertical test that frame. [`Trap_AllowedDirs`](../asm/bank1/trap-rupee-stash.asm#L167) `Trap_Update_Full@TryCharge` [[asm](../asm/bank1/trap-rupee-stash.asm#L216) · [c](../c/bank1/trap-rupee-stash.c#L94)]
- Out (state 1): q-speed `$70`, at most 1.75 pixels per frame, until less than 5 pixels from X `$78` (horizontal) or Y `$90` (vertical). [`Trap_Update_Full@CheckState`](../asm/bank1/trap-rupee-stash.asm#L288)
- Back (state 2): q-speed `$20`, 0.5 pixels per frame, until its coordinate equals the start coordinate exactly; then state 0. It does not sense Link while charging or returning. [`Trap_Update_Full@FinishState2`](../asm/bank1/trap-rupee-stash.asm#L314)
- Charge lengths: corner traps about 84 pixels horizontally, 47 (top) or 41 (bottom) vertically; side traps about 52 pixels. [`Trap_StartXs`](../asm/bank1/trap-rupee-stash.asm#L112) [`Trap_StartYs`](../asm/bank1/trap-rupee-stash.asm#L117)
- With the clock, or while Link is invincible, the trap still senses and moves; it only cannot hurt him. `Trap_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L189) · [c](../c/bank1/trap-rupee-stash.c#L115)] `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]

**Created by**
- A room whose monster list id is `$49` or `$4A` (the generator is the room's only object), or a monster list whose first entry is `$4A` followed by three empty entries (lists `$6D`, `$6E`, `$76`, `$77`: four traps plus Zols, Keese, Like-Likes or Wizzrobes from slot 5 up; Q1 level 3 rooms `$3B`, `$4C`, `$5A`). The generator sits in slot 1 and overwrites itself with the first trap; traps fill slots 1-6 or 1-4. Each shows the spawn cloud first. `Trap_Init_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L134) · [c](../c/bank1/trap-rupee-stash.c#L80)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [objlists.md](objlists.md)
- Init and update live in bank 1 behind fixed-bank trampolines. `Trap_Init` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L64) · [c](../c/bank7/object-stubs-destroy-monster.c#L42)] `Trap_Update` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L70) · [c](../c/bank7/object-stubs-destroy-monster.c#L51)]

**Notes**
- The return trip is 3.5 times slower than the charge: baiting a trap and passing behind it while it creeps back is safe until it reaches its start coordinate. `Trap_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L189) · [c](../c/bank1/trap-rupee-stash.c#L115)]
- Traps never die, so they never count toward a room's kills. [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

# Statue fireballs

Dungeon statues are not objects: a per-frame routine creates type `$55` fireballs at fixed points. Nothing can be done to a statue.

**Types**
- The fireballs are type `$55` (see `# Fireball`). `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- Pattern 0: room layout id `$24`, 4 sources at (`$24`,`$C0`), (`$C8`,`$BC`), (`$24`,`$64`), (`$C8`,`$5C`) (statue numbers 0-3). Pattern 1: layout id `$23`, 2 sources at (`$64`,`$94`), (`$88`,`$8C`). The fireball appears 4 pixels right of the source. [`Statue_RoomLayoutIds`](../asm/bank4/statues.asm#L45) [`Statue_FireballXs`](../asm/bank4/statues.asm#L64) [`Statue_FireballYs`](../asm/bank4/statues.asm#L69)
- Where the statues stand: the floor's 16-pixel square in column c, row r spans X `$20` + 16c and Y `$60` + 16r. Layout `$24` has its four statues in the floor's corners (columns 0 and `$B`, rows 0 and 6: X `$20`-`$2F` and `$D0`-`$DF`, Y `$60`-`$6F` and `$C0`-`$CF`); the left sources lie on the left statues, the right ones 8 pixels left of the right statues. Layout `$23` has two in row 3 (Y `$90`-`$9F`), columns 4 and 7 (X `$60`-`$6F`, `$90`-`$9F`); the first source lies on the left statue, the second 8 pixels left of the right one. Both are solid squares Link walks around (`docs/room-layouts.md`, `UW $23`, `UW $24`). `RoomLayout_LayOutUWFloor` [[asm](../asm/bank5/uw-floor-push-block.asm#L73) · [c](../c/bank5/uw-floor-push-block.c#L63)] [`Statue_FireballXs`](../asm/bank4/statues.asm#L64)
- Pattern 2: 2 sources at (`$48`,`$82`) and (`$A8`,`$86`), beside the person's two fires, used in any dungeon room once the room's person has been attacked; it takes priority over the layout test. `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)] `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)]
- Q1 rooms with layout `$24` (the `lay` column of `docs/levelblock-uw-*.md`): level 2 `$4F`, level 5 `$24`, level 6 `$58`, level 7 `$0A` `$1C` `$39` `$6C`, level 8 `$1E` `$5C` `$5E`. Layout `$23`: level 7 `$0C` `$69` `$78`, level 8 `$3E` `$4B` `$7D`, level 9 `$37` `$53`. Q1 rooms with a dungeon person (pattern 2 once he is attacked): level 1 `$41`, 2 `$1F`, 3 `$2B`, 4 `$00`, 5 `$17` `$67`, 6 `$0B` `$6A`, 7 `$48` `$5B`, 8 `$3B` `$3D`, 9 `$02` `$06` `$43` `$66`. [`Statue_RoomLayoutIds`](../asm/bank4/statues.asm#L45) `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)]

**Damage to Link**
- `$0080`, half a heart before rings (type `$55`). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Shield**
- Magic shield only, with Link's state `$00`-`$0F` (not swinging or using an item) and his facing against the fireball's direction on one axis (see `# Fireball`). [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)

**Behaviour**
- Runs once per frame from the play update (modes 5 and 9-`$C`) whenever `CurLevel` is not 0, after the object loop; so not while the room scrolls in or is entered, nor while the flute tune plays, a dark room brightens, the game is paused or the submenu is open: timers stand still then. `Mode5Play_Update` [[asm](../asm/bank7/mode5-play-update.asm#L59) · [c](../c/bank7/mode5-play-update.c#L34)] [`Mode5Play_UpdateWorld@CheckUW`](../asm/bank7/mode5-play-update.asm#L244)
- Each source has its own timer, zeroed on every room entry, so every source has its first chance at once when play starts in the room: a volley from all of them on the second frame in the room, unless a source rolls its 1-in-16 skip (trace in play: all four shot on 2,739 of 3,574 entries (77%) of 4-statue rooms, Link stepping back out and in by a door after 0 to 1,500 idle frames). [`Statue_FireballTimers`](../asm/ObjVars.inc#L99) `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)] [`Statue_Update@NextStatue`](../asm/bank4/statues.asm#L137)
- When a timer runs out: with `Random,X >= $F0` (X = statue number 0-3; 16 of the 256 values, 1 chance in 16) nothing is shot and the statue waits `$100` frames for its next chance; otherwise the timer is reloaded with `$50`, `$80`, `$F0` or `$60` frames (`Random,X AND 3`, each 1 in 4) and it shoots. The next chance comes 81, 129, 241 or 97 frames later. [`Statue_FireballStartTimes`](../asm/bank4/statues.asm#L54) [`Statue_Update@NextStatue`](../asm/bank4/statues.asm#L137)
- Rate, from those numbers: 137 frames between chances on average; with the 1-in-16 waits of 256 frames, a source shoots every 154 frames (2.6 seconds) on average while Link stays out of its safe square. A layout `$24` room makes about 1.6 fireballs a second, a layout `$23` room about 0.8. [`Statue_FireballStartTimes`](../asm/bank4/statues.asm#L54) [`Statue_Update@NextStatue`](../asm/bank4/statues.asm#L137)
- **The safe square.** No shot when Link's position (`ObjX`, `ObjY` of slot 0: his top-left corner) minus the source point (without the +4) is from -`$18` to +`$17` on both axes: 24 pixels, 1.5 squares of 16 pixels, either way. Link's positions that silence a source form a 48 by 48 pixel square (3 by 3 squares) around the source point; the timer is reloaded anyway, so the source's next chance is a whole reload time later. [`Statue_Update@LoopAxis`](../asm/bank4/statues.asm#L194)
- The safe squares as Link's X and Y: pattern 0: X `$0C`-`$3B`, Y `$A8`-`$D7` (bottom left); X `$B0`-`$DF`, Y `$A4`-`$D3` (bottom right); X `$0C`-`$3B`, Y `$4C`-`$7B` (top left); X `$B0`-`$DF`, Y `$44`-`$73` (top right). Pattern 1: X `$4C`-`$7B`, Y `$7C`-`$AB`; X `$70`-`$9F`, Y `$74`-`$A3`. Pattern 2: X `$30`-`$5F`, Y `$6A`-`$99`; X `$90`-`$BF`, Y `$6E`-`$9D`. Link standing against a statue's square (beside, above or below it) is inside its source's square, except flush against the right side of layout `$23`'s right statue (X `$A0`). [`Statue_FireballXs`](../asm/bank4/statues.asm#L64) [`Statue_FireballYs`](../asm/bank4/statues.asm#L69) [`Statue_Update@LoopAxis`](../asm/bank4/statues.asm#L194)
- Each source tests only its own square: next to one statue the others still shoot. In layout `$23` the two squares overlap (X `$70`-`$7B`, Y `$7C`-`$A3`): there Link silences both (trace, level 2 room `$4F`, Link held at (`$30`,`$6D`) for 4000 frames: statues 0, 1 and 3 shot 50, 36 and 46 times, statue 2 none of its own). [`Statue_Update@LoopAxis`](../asm/bank4/statues.asm#L194)
- The safe square stops new shots only: a fireball already made waits `$0F` frames at its start, able to hit, before it flies (see `# Fireball`). `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- Nothing happens at all, and timers do not count, on a frame where the highest empty object slot of `$01`-`$0B` is below `$06` or none is empty (slots `$06`-`$0B` all in use). [`Statue_Update@Shoot`](../asm/bank4/statues.asm#L106)
- Statue fireballs are not counted in `MonsterShotCount`: the only limit is a free slot. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)]

**Created by**
- The play update, in dungeons, after the object loop. `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- Pattern 2 is switched on by a weapon "kill" of the dungeon person in slot 1: his death is cancelled and `IsPersonFireballsEnabled` is set until the room is left. `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)] [`IsPersonFireballsEnabled`](../asm/Variables.inc#L383)

**Notes**
- Keeping object slots `$06`-`$0B` full (six or more live objects in the high slots) silences the statues completely. [`Statue_Update@Shoot`](../asm/bank4/statues.asm#L106)
- When several statues shoot in one frame, the frame's first fireball ends up at the start point of the last statue that passed its timer and 1-in-16 test (each such statue moves the shooter slot, where that fireball was made, to its point before its near-Link test). On entry every statue may fire on the second play frame; when the bottom-left one (statue 0 in layout `$24`, the last in the loop) passes, the first fireball comes out there even if Link beside it stops its own shot, and if it also fires and a slot is free it sends two and the top-right none (trace, level 2 room `$4F`, all four fired: fireballs at (`$28`,`$64`), (`$CC`,`$BC`), (`$28`,`$C0`) and (`$24`,`$C0`); in the same door re-entries in play the bottom-left got the moved fireball on 93% of entries). Each fireball needs a free slot: in level 6 room `$58` the eight Keese leave three, so the entry volley is three fireballs, one at the bottom left. [`Statue_Update@Shoot`](../asm/bank4/statues.asm#L106) `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)]

# Fireball

Aimed projectile of statues and several monsters. It aims once, waits, then flies straight.

**Types**
- `$55`: blockable by the magic shield. Shot by statues, the person's fires, Zora and Aquamentus. `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)] `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](../c/bank4/zora-ow-inits.c#L208)] `Fireball_ShootType55` [[asm](../asm/bank4/aquamentus.asm#L232) · [c](../c/bank4/aquamentus.c#L152)]
- `$56`: never blockable. Shot by Gohma, Ganon, Manhandla and Gleeok (necks and flying heads). `Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](../c/bank4/gohma.c#L58)] `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](../c/bank4/ganon.c#L162)] `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](../c/bank4/manhandla.c#L54)] `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](../c/bank4/gleeok.c#L120)] `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](../c/bank4/gleeok.c#L64)]

**Damage to Link**
- `$55`: damage byte `$80` = `$0080`, half a heart. `$56`: `$01` = `$0100`, 1 heart. Both before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Shield**
- `$55`: magic shield only; Link's state must be `$00`-`$0F` (not swinging or using an item) and his direction must oppose the fireball's on one axis. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138) [`InvMagicShield`](../asm/Variables.inc#L604)
- A fireball's direction always holds one horizontal and one vertical bit, so the shield works if Link faces against either component (trace, level 2 room `$4F`: a fireball passing 3 pixels below Link's row, direction right + up, was blocked facing down or left; one exactly level with him when it aimed got right + up and was blocked facing down). `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- `$56`: never parried. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Behaviour**
- Appears 4 pixels right of its shooter. On its first update it takes the directions to Link's own position (not the chase target) and picks one of 9 speed pairs. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)] `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- It then stays in place for `$0F` frames, drawn and already able to hit Link, and from the `$10`th frame flies in the fixed direction; no homing. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- Speed pairs (X/Y q-speed, pixels per frame = value / 64): from `$70`/`$00` (1.75 along one axis) through `$50`/`$50` (1.25 on both) to `$00`/`$70`. [`Fireball_QSpeedsX`](../asm/bank4/monster-shots-fireballs.asm#L268) [`Fireball_QSpeedsY`](../asm/bank4/monster-shots-fireballs.asm#L272)
- Destroyed at the room boundary and on any touch of Link, harmful or blocked; it never bounces and never tests tiles. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]
- While Link's invincibility timer, the clock or Link's stun timer is nonzero, no touch is reported: the fireball flies through Link and lives on. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Link's weapons cannot touch it (attribute bit `$20`). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**Created by**
- `Fireball_Shoot` with the type in A: needs only a free object slot in `$01`-`$0B` (the highest is used); no 4-shot limit and no `MonsterShotCount`. `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](../c/bank4/monster-shots-fireballs.c#L37)] `MonsterShot_Destroy` [[asm](../asm/bank4/monster-shots-fireballs.asm#L189) · [c](../c/bank4/monster-shots-fireballs.c#L120)]

**Notes**
- Standing next to a Zora or a boss does not help: the fireball can hit during its `$0F` waiting frames. Next to a statue it does, because a statue makes no fireball while Link is in its safe square (`# Statue fireballs`). `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)] [`Statue_Update@LoopAxis`](../asm/bank4/statues.asm#L194)
- When fireball and Link share a coordinate, the direction on that axis is left or up. `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](../c/bank4/monster-shots-fireballs.c#L190)]

# Monster shots (rock, sword shot, magic shot)

Straight-flying shots, types `$53`, `$54`, `$57`-`$5A`, sharing one update. Shield rules for every projectile type `$53`-`$5C` are listed here.

**Types**
- `$53` flying rock: Octoroks. `Octorok_Update` [[asm](../asm/bank4/octorok.asm#L48) · [c](../c/bank4/octorok.c#L30)]
- `$57` sword shot: Lynels, and Stalfos in Q2 only. `Lynel_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L69) · [c](../c/bank4/moblin-lynel-shooting.c#L41)] `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](../c/bank4/stalfos.c#L28)]
- `$58` magic shot: Blue Wizzrobe. `$59` magic shot: Red Wizzrobe. `Wizzrobe_ShootMagicShot58` [[asm](../asm/bank4/wizzrobe.asm#L523) · [c](../c/bank4/wizzrobe.c#L404)] `Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](../c/bank4/wizzrobe.c#L507)]
- `$54` (rock-like, faster) and `$5A` have live table entries but are never created: every shot type the code makes is an immediate (`$53`, `$55`-`$59`, `$5B`, `$5C`), no room's monster list id is `$53`-`$61`, and no monster list contains them. `MonsterShot_InitType54` [[asm](../asm/bank4/walker-wanderer-common.asm#L91) · [c](../c/bank4/walker-wanderer-common.c#L72)] `Shooter_Shoot` [[asm](../asm/bank4/shoot-helpers-candle.asm#L94) · [c](../c/bank4/shoot-helpers-candle.c#L66)] `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)]

**Damage to Link**
- Before rings: `$53` and `$54` `$0080` (half a heart); `$57` and `$58` `$0200` (2 hearts); `$59` and `$5A` `$0400` (4 hearts). [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Shield**
- A parry needs Link's state `$00`-`$0F` (not swinging the sword or using an item) and Link's direction opposing the shot's on one axis (up against down, or left against right). `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- Any shield: `$53` flying rock, `$54`, `$5B` monster arrow, `$5C` monster boomerang. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- Magic shield only: `$55` fireball, `$57` sword shot, `$58` and `$59` magic shots. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138) [`InvMagicShield`](../asm/Variables.inc#L604)
- Never blocked: `$56` fireball and `$5A`. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- A blocked shot goes to state `$30`: it drifts 2 pixels per frame the way Link faced (plus 1 sideways) for `$10` frames, harmless, then is destroyed. `MonsterShot_CheckLinkCollision` [[asm](../asm/bank4/monster-shots-fireballs.asm#L249) · [c](../c/bank4/monster-shots-fireballs.c#L171)] `MonsterShot_Bounce` [[asm](../asm/bank4/monster-shots-fireballs.asm#L209) · [c](../c/bank4/monster-shots-fireballs.c#L148)]

**Behaviour**
- Q-speed `$C0` = 3 pixels per frame (`$54`: `$E0` = 3.5), in the shooter's facing direction, from the shooter's position. `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)] `Shooter_Shoot` [[asm](../asm/bank4/shoot-helpers-candle.asm#L94) · [c](../c/bank4/shoot-helpers-candle.c#L66)]
- A shot can touch Link only while its state is `$10`-`$1F` (flying). `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- Destroyed at the room boundary or when it harms Link. Only `$53` and `$54` are also destroyed by an unwalkable tile ahead; sword and magic shots pass over tiles. `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](../c/bank4/monster-shots-fireballs.c#L57)]
- While Link's invincibility timer, the clock or Link's stun timer is nonzero the shot flies through Link. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]
- Link's weapons cannot touch a shot (attribute bit `$20`). [`Obj_TypeAttributes`](../asm/bank7/object-update-table.asm#L70)

**Created by**
- `Shooter_ShootLimited`: needs a free slot in `$01`-`$0B` and fewer than 4 counted shots in flight (`MonsterShotCount`; fireballs are not counted, arrows and boomerangs are). `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)] [`MonsterShotCount`](../asm/Variables.inc#L295)
- Walking shooters (Octorok, Moblin, Lynel) stand still for `$30` frames and release the shot 32 frames in; being hit cancels it; with the clock or while stunned no shot is made. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)]
- The count is given back when the shot is destroyed. `MonsterShot_DestroyCounted` [[asm](../asm/bank4/monster-shots-fireballs.asm#L198) · [c](../c/bank4/monster-shots-fireballs.c#L134)]

**Notes**
- Swinging the sword or using an item drops the shield: any shot then harms Link even head-on. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- No spawn cloud: a shot's init clears the metastate, at the cost of one frame before it first moves. `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)]

# Monster arrow

**Types**
- `$5B`, shot only by Moblins (`$03`, `$04`). `Moblin_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L55) · [c](../c/bank4/moblin-lynel-shooting.c#L27)]

**Damage to Link**
- Damage byte `$80` = `$0080`, half a heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Shield**
- Any shield, with Link idle (state `$00`-`$0F`) and facing against the arrow. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- A blocked arrow bounces for `$10` frames (state `$30`), harmless, then is destroyed. `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](../c/bank4/moblin-lynel-shooting.c#L121)] `MonsterShot_Bounce` [[asm](../asm/bank4/monster-shots-fireballs.asm#L209) · [c](../c/bank4/monster-shots-fireballs.c#L148)]

**Behaviour**
- Flies at q-speed `$80` = 2 pixels per frame in the Moblin's facing direction; no range limit. `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](../c/bank4/moblin-lynel-shooting.c#L121)]
- Tiles do not stop it. At the room bounds it becomes a spark (state `$20`) for 3 frames, then is destroyed. `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](../c/bank4/moblin-lynel-shooting.c#L121)] `Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](../c/bank7/boomerang-arrow-food.c#L90)]
- Destroyed on the frame it harms Link. `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](../c/bank4/moblin-lynel-shooting.c#L121)]
- Passes through Link while his invincibility timer, the clock or his stun timer is nonzero. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)]

**Created by**
- The Moblin's shoot timer: the Moblin stops for `$30` frames and the arrow leaves 32 frames in. Type `$03` tests for a shot every frame, type `$04` only on frames with `Random,X >= $F8`. `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](../c/bank4/moblin-lynel-shooting.c#L58)]
- Counted: needs a free slot and fewer than 4 counted shots in flight. `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)]

**Notes**
- Slower than the other straight shots (2 against 3 pixels per frame). `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](../c/bank4/moblin-lynel-shooting.c#L121)] `MonsterShot_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L82) · [c](../c/bank4/walker-wanderer-common.c#L60)]

# Monster boomerang

**Types**
- `$5C`, thrown only by Goriyas (`$05`, `$06`). `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)]

**Damage to Link**
- Damage byte `$01` = `$0100`, 1 heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Shield**
- Any shield, with Link idle (state `$00`-`$0F`) and facing against the boomerang's direction. [`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138)
- Blocked or not, a boomerang that touches Link becomes a spark for 3 frames and then returns fast. `Boomerang_DrawAndCheckCollision` [[asm](../asm/bank7/boomerang-return-draw.asm#L217) · [c](../c/bank7/boomerang-return-draw.c#L129)]

**Behaviour**
- Flies out at q-speed `$A0` = 2.5 pixels per frame for `$51` pixels in the Goriya's facing direction; tiles do not stop it, the room bounds turn it back. `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)] `Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](../c/bank7/boomerang-arrow-food.c#L90)]
- Then slows (1 pixel per frame for `$10` frames), returns slowly for `$10` frames, then fast (2 pixels per frame along an axis) until within 8 pixels of the thrower on both axes. `Boomerang_UpdateSlowAndReturn` [[asm](../asm/bank7/boomerang-return-draw.asm#L52) · [c](../c/bank7/boomerang-return-draw.c#L47)]
- It can hurt Link only in state `$1x` (flying out), and tests him only every other frame. `Boomerang_AnimateAndCheckCollision` [[asm](../asm/bank7/boomerang-return-draw.asm#L199) · [c](../c/bank7/boomerang-return-draw.c#L109)] `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- The Goriya stands still (state `$80`) until it catches the boomerang; the catch sets its timer to `$30`, `$50` or `$70` frames before the next throw. [`Boomerang_UpdateSlowAndReturn@MonsterCatches`](../asm/bank7/boomerang-return-draw.asm#L141)

**Created by**
- Throw conditions: blue Goriya `$05` any frame, red `$06` only when `Random,X` is `$23` or `$77`; its timer 0; no clock; not stunned; "wants to shoot" set; a free slot; fewer than 4 counted shots. `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](../c/bank4/goriya.c#L103)] `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](../c/bank4/shoot-helpers-candle.c#L45)]

**Notes**
- Killing the Goriya while the boomerang is out removes the boomerang at once. `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](../c/bank1/monster-collisions.c#L59)]
- A returning boomerang is harmless: only the outward flight can hit. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- It is drawn by Link's boomerang routine, whose palette follows `InvMagicBoomerang`: once Link has the magic boomerang the Goriyas' boomerangs are drawn blue too (trace, level 1 room `$23`). `Boomerang_DrawSpinFrame` [[asm](../asm/bank7/boomerang-return-draw.asm#L232) · [c](../c/bank7/boomerang-return-draw.c#L148)] `Boomerang_DrawAndCheckCollision` [[asm](../asm/bank7/boomerang-return-draw.asm#L217) · [c](../c/bank7/boomerang-return-draw.c#L129)]

# Standing fire

The two flames beside every cave person and dungeon person.

**Types**
- `$40`. `StandingFire_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L160) · [c](../c/bank4/walker-wanderer-common.c#L121)]

**Damage to Link**
- Touch: damage byte `$80` = `$0080`, half a heart before rings, with the normal knockback. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200) `Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](../c/bank1/link-collision-harm.c#L113)]

**Shield**
- None: it is not a shot (type below `$53`). `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Behaviour**
- Does not move. Each frame it only tests its touch on Link and draws itself; Link's weapons are never tested against it, so it cannot be put out. `StandingFire_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L160) · [c](../c/bank4/walker-wanderer-common.c#L121)]
- Harmless while Link is halted (state `$40`, as during the person's text), invincible, or holding the clock. `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](../c/bank1/link-collision-harm.c#L37)] `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Created by**
- Every cave or dungeon person setup: object slots 2 and 3 become type `$40` at X `$48` and `$A8`, at the person's Y (`$80`). `Person_SetUpWithFires` [[asm](../asm/bank1/cave-init-person-text.asm#L304) · [c](../c/bank1/cave-init-person-text.c#L140)]
- The fires stay when a once-only cave person has already given its item and is removed. `Cave_Init` [[asm](../asm/bank1/cave-init-person-text.asm#L101) · [c](../c/bank1/cave-init-person-text.c#L56)]

**Notes**
- These are not the sources of the fireballs shot after a person is attacked; those come from fixed points (`$48`,`$82`) and (`$A8`,`$86`) of the statue routine. `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- Link's own candle fire is a different object (slots `$10`/`$11`) that only borrows this type's animation. `Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](../c/bank7/fire.c#L41)]

# Fire prison

The four killable flames in front of Zelda; each is a prison fire.

**Types**
- `$3F`; four of them in object slots 2-5 at (`$60`,`$B5`), (`$70`,`$9D`), (`$80`,`$9D`), (`$90`,`$B5`). `Zelda_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L45) · [c](../c/bank4/zelda-lanmola-inits.c#L28)] [`Zelda_RoomObjXs`](../asm/bank4/zelda-lanmola-inits.asm#L31) [`Zelda_RoomObjYs`](../asm/bank4/zelda-lanmola-inits.asm#L36)

**Damage to Link**
- Touch: damage byte `$80` = `$0080`, half a heart before rings. [`Damage_ObjTypeDamageToLink`](../asm/bank1/monster-collisions.asm#L200)

**Shield**
- None: it is not a shot (type below `$53`). `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]

**Behaviour**
- Does not move and is never knocked back. Unlike the standing fire it runs the full collision pass: HP `$10`, no invincibility mask, so one hit of any damaging weapon kills it (the boomerang only stuns it). `FirePrison_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L123) · [c](../c/bank4/zelda-guard-fire.c#L84)] [`Obj_TypeHpPairs`](../asm/bank7/object-update-table.asm#L107)
- A killed fire turns into a dead dummy (type `$5D`): no drop, no `WorldKillCycle` step, no `RoomKillCount`; `WorldKillCount` and `HelpDropCount` still rise. `DeadDummy_SetObjType` [[asm](../asm/bank4/zelda-guard-fire.asm#L133) · [c](../c/bank4/zelda-guard-fire.c#L98)] `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](../c/bank7/object-update-table.c#L188)] `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)]

**Created by**
- Zelda's init (type `$37`, slot 1); each fire is then initialized as an ordinary type `$3F` object on its own first update. `Zelda_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L45) · [c](../c/bank4/zelda-lanmola-inits.c#L28)]

**Notes**
- Zelda's trigger does not test the fires: it fires when Link's X is `$70`-`$80` and his Y is exactly `$95`, whether or not any fire is alive. `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](../c/bank4/zelda-guard-fire.c#L33)]

# Zelda

The goal object of level 9. She is scenery with one trigger; the four fires around her are separate objects.

**Types**
- Object type `$37`, always object slot `$01`, at (`$78`, `$88`); her init also places the fire prison, four fires of type `$3F`, in slots `$02`-`$05`. `Zelda_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L45) · [c](../c/bank4/zelda-lanmola-inits.c#L28)]
- Fire prison positions: (`$60`,`$B5`), (`$70`,`$9D`), (`$80`,`$9D`), (`$90`,`$B5`). [`Zelda_RoomObjXs`](../asm/bank4/zelda-lanmola-inits.asm#L31), [`Zelda_RoomObjYs`](../asm/bank4/zelda-lanmola-inits.asm#L36)
- Her room is level 9 room `$32` (see `docs/levelblock-uw-7to9-q1.md`). [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)

**Conditions**
- Trigger (state 0): Link's X in `$70`-`$80` and Link's Y exactly `$95`. Nothing else is tested. `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](../c/bank4/zelda-guard-fire.c#L33)]
- The prison fires need not be dead: the trigger does not look at them. `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](../c/bank4/zelda-guard-fire.c#L33)]

**Effect**
- On the trigger Link is halted (`ObjState` = `$40`), moved to (`$88`, `$88`) facing left, song request `$06` is made and Zelda's timer is set to `$80` frames. `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](../c/bank4/zelda-guard-fire.c#L33)]
- On the next frame: `GameMode` = `$13` (win game), `GameSubmode` = 0, Link's state 0, and the tile map is filled with blank tile `$24`. The `$80`-frame wait never happens: the timer is read after a call that does not preserve X, so the value read is not Zelda's and is 0 (trace: Zelda's timer still `$7F` when the mode changes). `Zelda_State1WaitForEnding` [[asm](../asm/bank4/zelda-guard-fire.asm#L93) · [c](../c/bank4/zelda-guard-fire.c#L62)]

**Notes**
- Zelda's update draws her and runs no collision check: weapons and contact do nothing. `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](../c/bank4/zelda-guard-fire.c#L33)]
- A prison fire is an ordinary collision target; when it dies its type becomes `$5D` (dead dummy), so the death steps neither the kill cycle nor the room kill count. `FirePrison_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L123) · [c](../c/bank4/zelda-guard-fire.c#L84)], `DeadDummy_SetObjType` [[asm](../asm/bank4/zelda-guard-fire.asm#L133) · [c](../c/bank4/zelda-guard-fire.c#L98)]

# Old men and shopkeepers (cave and dungeon persons)

Every person stands in object slot `$01` at (`$78`, `$80`) between two standing fires, halts Link, and types a text.
Cave persons are types `$6A`-`$7D`; dungeon persons are `$4B`-`$52`. Rooms, wares and prices of each cave are listed
under `# Caves` in `docs/levelblock-ow.md`; all texts are in `docs/person-text.md`.

## Shared behaviour

- Setup puts the person at (`$78`, `$80`) with HP 0, makes slots `$02` and `$03` standing fires (type `$40`) at X `$48` and `$A8`, and halts Link (`ObjState` = `$40`). `Person_SetUpWithFires` [[asm](../asm/bank1/cave-init-person-text.asm#L304) · [c](../c/bank1/cave-init-person-text.c#L140)]
- Text is typed one character per 6 frames; tile `$25` (fast blank) takes a cell but no time. `Person_UpdateState_Textbox` [[asm](../asm/bank1/person-textbox.asm#L51) · [c](../c/bank1/person-textbox.c#L33)]
- Link is released (`ObjState` = 0) in the frame the last character is typed. `Person_UpdateState_Textbox` [[asm](../asm/bank1/person-textbox.asm#L51) · [c](../c/bank1/person-textbox.c#L33)], `Link_Unhalt` [[asm](../asm/bank1/cave-init-person-text.asm#L130) · [c](../c/bank1/cave-init-person-text.c#L75)]
- A person that shows prices waits `$0A` frames before the first character. `Cave_WritePriceList` [[asm](../asm/bank1/cave-person-prices.asm#L229) · [c](../c/bank1/cave-person-prices.c#L149)], `Person_ComplexState0Begin` [[asm](../asm/bank1/underworld-person-update.asm#L147) · [c](../c/bank1/underworld-person-update.c#L114)]
- Link cannot move up while his Y < `$8E` (highest Y is `$8D`): always in a cave, and in a dungeon room while slot `$01` holds type `$36` or `$4B`-`$52`. `Person_BlockLinkMovingUp` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L289) · [c](../c/bank1/modeb-cave-save-sprites.c#L189)], [`Walker_Move@CheckPersonBlocking`](../asm/bank7/walker-move.asm#L149)
- Rupees never change at once: prices and gifts are posted to `InvRupeesToSubtract` / `InvRupeesToAdd` and counted off later. `Inv_PostRupeeDebit` [[asm](../asm/bank1/cave-hint-money-game.asm#L176) · [c](../c/bank1/cave-hint-money-game.c#L92)], `Inv_PostRupeeCredit` [[asm](../asm/bank1/cave-hint-money-game.asm#L165) · [c](../c/bank1/cave-hint-money-game.c#L83)]

## Cave persons (`$6A`-`$7D`)

- The person's type is `$6A` + (cave index - `$10`), the cave index being bits 7-2 of the room's attribute B. `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](../c/bank5/spawn-positions.c#L44)]
- Text selector and the "pick up" / "pay" flags come from one byte per type; wares and prices from `LevelBlockAttrsE` (3 ware bytes per cave, prices 60 bytes further). [`Cave_PersonTextSelectors`](../asm/bank1/cave-init-person-text.asm#L71), `Cave_Init_SetUpTextAndWares` [[asm](../asm/bank1/cave-init-person-text.asm#L145) · [c](../c/bank1/cave-init-person-text.c#L91)]
- Wares sit at X `$58`, `$78`, `$98`, Y `$98`. Link touches one when his X equals the ware's X exactly and |Y - `$98`| < 6; nothing is tested while `InvRupeesToSubtract` is nonzero. [`Cave_WareXs`](../asm/bank1/cave-person-prices.asm#L155), `Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](../c/bank1/cave-shop.c#L47)]
- Once-only persons: `$6A`-`$6D`, `$71`, `$72`, `$7B`-`$7D`. If bit `$10` of the room's flags is set on entry, the person is removed and Link is released at once (the fires stay). `Cave_Init` [[asm](../asm/bank1/cave-init-person-text.asm#L101) · [c](../c/bank1/cave-init-person-text.c#L56)], `RoomFlags_GetItemTaken` [[asm](../asm/bank1/take-item.asm#L151) · [c](../c/bank1/take-item.c#L90)]
- The flag belongs to the overworld room, not to the person type: two rooms leading to the same kind of cave are tracked separately. [`Cave_Init@CheckTaken`](../asm/bank1/cave-init-person-text.asm#L119)
- Persons `$6E`-`$70` and `$73`-`$7A` (roads, hints, money game, shops) appear on every visit. `Cave_Init` [[asm](../asm/bank1/cave-init-person-text.asm#L101) · [c](../c/bank1/cave-init-person-text.c#L56)]
- `$6A` wooden sword: free, no requirement. [`Cave_PersonTextSelectors`](../asm/bank1/cave-init-person-text.asm#L71)
- `$6C` white sword needs `HeartValues` >= `$40` (5 heart containers); `$6D` magic sword needs >= `$B0` (12 containers). Current health does not matter. [`Cave_State2TalkOrShopOrDoorCharge@TryToTake`](../asm/bank1/cave-shop.asm#L161)
- `$6B` "take any one": red potion (left) or heart container (right), free, once per room. [`Cave_State2TalkOrShopOrDoorCharge@Take`](../asm/bank1/cave-shop.asm#L185)
- `$72` gives the letter (free, once). [`Cave_PersonTextSelectors`](../asm/bank1/cave-init-person-text.asm#L71)
- `$74` medicine shop: blue potion 40, red potion 68. Until `InvLetter` = 2 the person is drawn but shows no text or wares, and Link is released on the first frame. `Cave_UpdatePerson` [[asm](../asm/bank1/cave-person-prices.asm#L66) · [c](../c/bank1/cave-person-prices.c#L63)]
- Showing the letter: press B with the letter selected (`SelectedItemSlot` = `$0F`) in that cave; `InvLetter` goes 1 -> 2 and the selected slot becomes the potion (7). [`Cave_UpdatePerson@UseLetter`](../asm/bank1/cave-person-prices.asm#L105)
- Shops (left, middle, right): `$77` magic shield 130, bomb 20, wooden arrow 80; `$78` magic shield 160, key 100, blue candle 60; `$79` magic shield 90, food 100, heart 10; `$7A` key 80, blue ring 250, food 60. [`Cave_Init_SetUpTextAndWares@CopyCaveBytes`](../asm/bank1/cave-init-person-text.asm#L176)
- Buying needs `InvRupees` >= price; with fewer nothing happens. [`Cave_State2TalkOrShopOrDoorCharge@PickedUpWare`](../asm/bank1/cave-shop.asm#L146)
- Taking or buying a ware sets room flag `$10`, gives the item, and starts a `$40`-frame timer after which the person and the other wares vanish: one ware per visit, also in shops. [`Cave_State2TalkOrShopOrDoorCharge@Take`](../asm/bank1/cave-shop.asm#L185), `Cave_State4DelayThenHide` [[asm](../asm/bank1/cave-shop.asm#L221) · [c](../c/bank1/cave-shop.c#L127)]
- An item taken in a cave is lifted: `ItemLiftTimer` = `$80` and Link stays halted while it runs (a bomb is not held up, but the timer and song still start). `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](../c/bank1/take-item.c#L152)], `Link_CheckLiftItem` [[asm](../asm/bank7/status-bar-lift-item.asm#L162) · [c](../c/bank7/status-bar-lift-item.c#L178)]
- `$6E` "take any road", `$6F` and `$73` free hints: talk only, then stay. `Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](../c/bank1/cave-shop.c#L47)]
- `$71` door repair: when his text ends 20 rupees are posted to subtract, with no test of Link's rupees, and room flag `$10` is set so he is gone afterwards. `Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](../c/bank1/cave-shop.c#L47)]
- `$75` paid hints: 5 and 10 buy "THIS AIN'T ENOUGH TO TALK.", 20 buys "GO UP,UP, THE MOUNTAIN AHEAD.". [`Cave_HintTextSelectorsType75`](../asm/bank1/cave-hint-money-game.asm#L42)
- `$76` paid hints: 10 buys "AIN'T ENOUGH", 30 the Lost Woods route ("GO NORTH,WEST,SOUTH,WEST..."), 50 "BOY, YOU'RE RICH!". [`Cave_HintTextSelectorsOther`](../asm/bank1/cave-hint-money-game.asm#L48)
- A hint is charged when the ware is touched (needs `InvRupees` >= price), whatever text follows; the person stays. [`Cave_State2TalkOrShopOrDoorCharge@PickedUp`](../asm/bank1/cave-shop.asm#L117), `Cave_State5HintOrMoneyGame` [[asm](../asm/bank1/cave-hint-money-game.asm#L61) · [c](../c/bank1/cave-hint-money-game.c#L37)]
- `$7B`, `$7C`, `$7D` secret rupees: touching the middle rupee credits 30, 100 and 10 rupees (the middle price byte), once per room. [`Cave_State5HintOrMoneyGame@CheckGiftOrMoneyGame`](../asm/bank1/cave-hint-money-game.asm#L94)
- `$70` money game: the three amounts are fixed when the cave is entered: a loss of 10, a loss of 10 or 40 (`Random+2` bit 0), a win of 20 or 50 (`Random+2` bit 1). [`Cave_Init_SetUpTextAndWares@FoundPermutation`](../asm/bank1/cave-init-person-text.asm#L241), [`Cave_MoneyGameLossAmounts`](../asm/bank1/cave-init-person-text.asm#L77)
- Their order is one of 6 permutations chosen by `Random+1` (41/256 for the first, 43/256 for each other), so the win is behind the left or middle rupee 86/256 of the time each and behind the right one 84/256. [`Cave_MoneyGamePermutations`](../asm/bank1/cave-init-person-text.asm#L83), [`Cave_Init_SetUpTextAndWares@ChoosePermutation`](../asm/bank1/cave-init-person-text.asm#L233)
- Playing needs `InvRupees` >= 10; the chosen amount is credited when it is 20 or 50, else debited; one play per visit. [`Cave_State5HintOrMoneyGame@HandleMoneyGame`](../asm/bank1/cave-hint-money-game.asm#L119)
- A cave person's update only draws: it runs no collision check, so it cannot be hit. `Cave_UpdatePerson` [[asm](../asm/bank1/cave-person-prices.asm#L66) · [c](../c/bank1/cave-person-prices.c#L63)]

## Dungeon persons (`$4B`-`$52`)

- The text is chosen by level group and type: levels 1, 2, 5, 7; levels 3, 4, 6, 8; level 9 (types `$4B`-`$4E`). [`Person_InitUnderworld_JumpTable`](../asm/bank1/underworld-person-init.asm#L53), [`Person_TextSelectorsLevels1257`](../asm/bank1/underworld-person-init.asm#L67), [`Person_TextSelectorsLevels3468`](../asm/bank1/underworld-person-init.asm#L134), [`Person_TextSelectorsLevel9`](../asm/bank1/underworld-person-init.asm#L162)
- In levels 3, 4, 6, 8 and 9 every person only talks and stays. `Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](../c/bank1/underworld-person-update.c#L36)], [`Person_UpdateUnderworldTalker_JumpTable`](../asm/bank1/underworld-person-update.asm#L64)
- More-bombs offer (type `$4F` in levels 1, 2, 5, 7; price text "-100"): Link at X = `$78` exactly, |Y - `$98`| < 6 and `InvRupees` >= 100, tested every frame after the text. `Person_ComplexState2SellBombCapacity` [[asm](../asm/bank1/underworld-person-update.asm#L171) · [c](../c/bank1/underworld-person-update.c#L129)]
- The purchase posts 100 rupees, adds 4 to `InvMaxBombs` (8 in a new file), fills `InvBombs` to the new capacity and sets room flag `$10`; the man flickers `$40` frames and is gone for good. [`Person_ComplexState2SellBombCapacity@CheckCanPay`](../asm/bank1/underworld-person-update.asm#L195), [`InvMaxBombs`](../asm/Variables.inc#L607), `Person_DestroyIfTaken` [[asm](../asm/bank1/underworld-person-init.asm#L121) · [c](../c/bank1/underworld-person-init.c#L73)]
- Life-or-money man (type `$51`): a heart container at X `$58` and a rupee at X `$98` (Y `$98`), costs "-1" and "-50"; Link chooses by standing on one (exact X, |Y - `$98`| < 6). [`Person_LifeOrMoneyItemXs`](../asm/bank1/life-or-money.asm#L63), `Person_LifeOrMoneyState2Choose` [[asm](../asm/bank1/life-or-money.asm#L121) · [c](../c/bank1/life-or-money.c#L86)]
- Rupee choice needs `InvRupees` >= 50, else nothing happens. [`Person_LifeOrMoneyState2Choose@Pay`](../asm/bank1/life-or-money.asm#L147)
- Heart choice with 4 or more containers: one container and one full heart are removed. With 3 or fewer: containers kept, full hearts and `HeartPartial` set to 0. [`Person_LifeOrMoneyState2Choose@PayWithHeartContainer`](../asm/bank1/life-or-money.asm#L166)
- Either payment sets `ShutterTrigger` = 1 (the shutters open) and room flag `$10`; he vanishes after `$40` frames and is not made again. [`Person_LifeOrMoneyState2Choose@Paid`](../asm/bank1/life-or-money.asm#L207), `Person_InitLifeOrMoney_Full` [[asm](../asm/bank1/underworld-person-init.asm#L105) · [c](../c/bank1/underworld-person-init.c#L59)]
- Level 9, type `$4B`: with all eight Triforce pieces (`InvTriforce` = `$FF`) he sets `ShutterTrigger`, releases Link and disappears during init; otherwise he stays and blocks the way up. `Person_InitUnderworldLevel9` [[asm](../asm/bank1/underworld-person-init.asm#L172) · [c](../c/bank1/underworld-person-init.c#L110)]
- Attacking a dungeon person (or the Grumble Goriya) does not kill him: the hit sets `IsPersonFireballsEnabled`, and from then on fireballs are shot at Link from (`$48`,`$82`) and (`$A8`,`$86`), beside the two fires. `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)], `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](../c/bank4/statues.c#L44)]
- The person's HP is 0, so every weapon hit, the boomerang's included, is a kill that is then cancelled, and each runs the kill counting (`WorldKillCount` + 1, `HelpDropCount` + 1 up to `$0A`). A sword hit's knockback timer allows one every 32 frames; the boomerang sets no timer and counts several per throw (trace, Link held under him by RAM writes with the magic shield: 19 kills in 600 frames of stabbing; 7 for one boomerang throw). Without the magic shield his fireballs soon hit Link and zero the count (trace, level 1 room `$41`, Link placed in room `$42` and walked in, wooden sword written, controller input only after: stab streaks of 1 to 15 kills, 5 of 30 reaching 10). `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)], `Person_SetUpWithFires` [[asm](../asm/bank1/cave-init-person-text.asm#L304) · [c](../c/bank1/cave-init-person-text.c#L140)], `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](../c/bank1/weapon-damage-death.c#L159)], [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210)
- The fireballs stop only on leaving: the flag lies in the RAM that room entry zeroes. `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](../c/bank5/enter-room.c#L148)], [`IsPersonFireballsEnabled`](../asm/Variables.inc#L383)

# Grumble Goriya

The hungry Goriya that blocks a passage until it is given the food. It is a dungeon person in all but its update.

**Types**
- Object type `$36`, slot `$01`, at (`$78`, `$80`) with the two fires; text "GRUMBLE,GRUMBLE...". `Grumble_Init_Full` [[asm](../asm/bank1/underworld-person-init.asm#L216) · [c](../c/bank1/underworld-person-init.c#L127)]
- First-quest room: level 7 room `$28` (see `docs/levelblock-uw-7to9-q1.md`); second quest: level 2 room `$25` and level 7 room `$2F` (`docs/levelblock-uw-*-q2.md`). [`Level_BlockUW7to9Q1`](../asm/bank6/level-blocks-common-data.asm#L74)

**Behaviour**
- States: 0 type the text (Link halted until it ends), 1 wait for the food, 2 blank the text (1 frame), 3 flicker then vanish. [`Grumble_Update_JumpTable`](../asm/bank1/grumble-goriya.asm#L61)
- While it stands there Link cannot move up past Y `$8D`. `Person_BlockLinkMovingUp` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L289) · [c](../c/bank1/modeb-cave-save-sprites.c#L189)], [`Walker_Move@CheckPersonBlocking`](../asm/bank7/walker-move.asm#L149)

**Conditions**
- The food test is bit 7 of the state of object slot `$0F`: the food is out (placed in state `$80`). Where the food or Link is does not matter. `Grumble_State1WaitForFood` [[asm](../asm/bank1/grumble-goriya.asm#L73) · [c](../c/bank1/grumble-goriya.c#L45)], `Food_Wield` [[asm](../asm/bank5/wield-items.asm#L247) · [c](../c/bank5/wield-items.c#L171)]
- The test starts only after the text has been typed (state 1 follows state 0). [`Grumble_Update_JumpTable`](../asm/bank1/grumble-goriya.asm#L61)

**Effect**
- When the food is seen: Link is halted (`ObjState` = `$40`), tune-1 request `$04` plays, room flag `$10` is set at once, and a `$40`-frame timer starts. `Grumble_State1WaitForFood` [[asm](../asm/bank1/grumble-goriya.asm#L73) · [c](../c/bank1/grumble-goriya.c#L45)], `Person_FlagTakenAndBlankText` [[asm](../asm/bank1/grumble-goriya.asm#L92) · [c](../c/bank1/grumble-goriya.c#L61)]
- When the timer ends: the food object is removed, `InvFood` = 0 (the food is gone for good), Link is released and the Goriya's slot is freed. `Grumble_State3TakeFood` [[asm](../asm/bank1/grumble-goriya.asm#L109) · [c](../c/bank1/grumble-goriya.c#L72)]
- What changes in the room: slot `$01` is empty, so the block on moving up no longer applies. The routine opens no shutter and gives no item. `Grumble_State3TakeFood` [[asm](../asm/bank1/grumble-goriya.asm#L109) · [c](../c/bank1/grumble-goriya.c#L72)]
- Saved: room flag `$10`. On later visits the Goriya is not made and Link is not halted. `Grumble_Init_Full` [[asm](../asm/bank1/underworld-person-init.asm#L216) · [c](../c/bank1/underworld-person-init.c#L127)]

**Notes**
- A weapon hit does not kill it; it turns on the person fireballs, as for an old man. `Grumble_Update_Full` [[asm](../asm/bank1/grumble-goriya.asm#L41) · [c](../c/bank1/grumble-goriya.c#L24)], `Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](../c/bank1/underworld-person-update.c#L76)]

# Rupee stash

A room full of rupees lying on the floor (the "secret money" rooms of the levels).

**Types**
- Object type `$35`. Its init turns object slots `$0A`-`$01` into ten type `$35` objects, one rupee each; the stash object itself is slot `$01`. `RupeeStash_Init_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L75) · [c](../c/bank1/trap-rupee-stash.c#L49)]
- Layout, a diamond in rows of 1, 2, 4, 2, 1: (`$78`,`$70`); (`$70`,`$80`) (`$80`,`$80`); (`$60`,`$90`) (`$70`,`$90`) (`$80`,`$90`) (`$90`,`$90`); (`$70`,`$A0`) (`$80`,`$A0`); (`$78`,`$B0`). [`RupeeStash_RupeeXs`](../asm/bank1/trap-rupee-stash.asm#L55), [`RupeeStash_RupeeYs`](../asm/bank1/trap-rupee-stash.asm#L61)

**Conditions**
- A rupee is taken when |Link X - rupee X| < 9 and |Link Y - rupee Y| < 9. No button, weapon or other state is tested. `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)]

**Effect**
- Each rupee is worth 1 (`InvRupeesToAdd` + 1); its slot is freed with no drop and no kill counted. The whole stash is 10 rupees. `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)], `Item_TakeOneRupee` [[asm](../asm/bank1/take-item.asm#L557) · [c](../c/bank1/take-item.c#L360)]
- Taking any rupee sets `RoomObjCount` = 0, which makes the room count as cleared when Link leaves; a cleared room does not make the stash again. `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](../c/bank5/room-history-uw.c#L41)]

**Notes**
- Rupees left behind after the first one is taken are lost once Link leaves; a stash left untouched is made again in full. `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](../c/bank5/room-history-uw.c#L77)]
- The rupees are not dropped items: they never expire and weapons cannot collect them. `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](../c/bank1/trap-rupee-stash.c#L175)]

# Pond fairy

The fairy over a pond that refills all of Link's hearts.

**Types**
- Object type `$2F`, placed at (`$78`, `$7D`); its code reads state and timer from object slot `$01`. `PondFairy_Init` [[asm](../asm/bank4/zora-ow-inits.asm#L270) · [c](../c/bank4/zora-ow-inits.c#L191)], `PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](../c/bank4/pond-fairy.c#L40)]
- First-quest rooms: overworld `$39` and `$43` (see `docs/levelblock-ow.md`). [`Level_BlockOW`](../asm/bank6/level-blocks-common-data.asm#L66)

**Conditions**
- Trigger (state 0): Link's Y exactly `$AD` and X in `$70`-`$80`. Current health is not tested. `PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](../c/bank4/pond-fairy.c#L40)]

**Effect**
- On the trigger Link is halted (`ObjState` = `$40`) and `World_IsFillingHearts` is set. `PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](../c/bank4/pond-fairy.c#L40)]
- Healing rate: `HeartPartial` + 6 per frame; at `$F8` or more the next frame completes the heart. An empty heart takes 43 frames. `World_FillHearts` [[asm](../asm/bank5/cave-cellar-enter.asm#L343) · [c](../c/bank5/cave-cellar-enter.c#L354)]
- The refill ends when full hearts equal the heart containers (`HeartPartial` = `$FF`). [`World_FillHearts@CompleteHeart`](../asm/bank5/cave-cellar-enter.asm#L356)
- Link is released `$50` frames after the refill ends (state 2 timer), so even at full health (where the refill ends on its first frame) a trigger costs about `$50` frames. `PondFairy_UpdateStates1To3` [[asm](../asm/bank4/pond-fairy.asm#L75) · [c](../c/bank4/pond-fairy.c#L66)]
- The fairy then stays in state 3 and never rearms: one refill per room visit. [`PondFairy_UpdateStates1To3@CheckState2`](../asm/bank4/pond-fairy.asm#L91)

**Notes**
- While Link's state is exactly `$40` the monster-touch test returns at once, so nothing can hurt him by contact during the refill. `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](../c/bank1/link-collision-harm.c#L63)]
- Eight hearts orbit the pond during states 1 and 2, using object slots `$02`-`$09` for their positions; they appear one after another, 4 angle steps apart. `PondFairy_MoveHearts` [[asm](../asm/bank4/pond-fairy.asm#L146) · [c](../c/bank4/pond-fairy.c#L102)], [`PondFairy_HeartStartAngles`](../asm/bank4/pond-fairy.asm#L135)
- The fairy's update draws it and runs no collision check. `PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](../c/bank4/pond-fairy.c#L40)]

# Item fairy

The fairy a dead monster can leave. It is a dropped item (next section) with item id `$23` that flies instead of lying still.

**Types**
- Item id `$23` in a type `$60` object; set up as a flyer when the drop is decided. `Drop_SetUpItem@Commit` [[asm](../asm/bank4/drop-items.asm#L260) · [c](../c/bank4/drop-items.c#L135)], `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](../c/bank4/fairy-flyer-common.c#L45)]
- Sources: the drop table (subject to the group's random test) and the forced fairy when `WorldKillCount` = `$10`; see `# Drop tables`. `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](../c/bank4/drop-items.c#L115)]

**Behaviour**
- Starts facing up with speed `$7F`, and sets the room's flyer top speed `FlyerMaxSpeedFrac` to `$A0`. `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](../c/bank4/fairy-flyer-common.c#L45)]
- Speeds up by 1 per frame: 0.5 px/frame for the first `$20` frames, then 0.625 px/frame (`$A0`) for the rest of its life; it never slows or stops. `Flyer_State0SpeedUp` [[asm](../asm/bank4/fairy-flyer-common.asm#L210) · [c](../c/bank4/fairy-flyer-common.c#L173)], `Flyer_Move` [[asm](../asm/bank4/fairy-flyer-common.asm#L250) · [c](../c/bank4/fairy-flyer-common.c#L208)]
- At top speed it only wanders: every `$10` frames it turns 45 degrees either way or keeps its direction, at random. It never moves toward Link. `Fairy_DecideFlightState` [[asm](../asm/bank4/fairy-flyer-common.asm#L165) · [c](../c/bank4/fairy-flyer-common.c#L116)], `Flyer_State3Wander` [[asm](../asm/bank4/fairy-flyer-common.asm#L507) · [c](../c/bank4/fairy-flyer-common.c#L446)]
- No tile collision: only the room bounds turn it around. `Flyer_BoundByRoom` [[asm](../asm/bank4/fairy-flyer-common.asm#L309) · [c](../c/bank4/fairy-flyer-common.c#L248)]
- Lifetime and pickup are those of any dropped item: about 510 frames, not takeable for about the first 32, takeable by Link or an active sword, boomerang or arrow slot. `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](../c/bank4/drop-items.c#L151)]
- It does not flash during the untakeable period: it is drawn by its own routine, two frames alternating every 4 frames. [`Drop_UpdateItem@AnimateFairy`](../asm/bank4/drop-items.asm#L315), `Fairy_Draw` [[asm](../asm/bank4/fairy-flyer-common.asm#L130) · [c](../c/bank4/fairy-flyer-common.c#L86)]

**Effect**
- Taken: up to 3 full hearts are added, one at a time while full hearts < containers - 1; once they are equal the partial heart is set full (`$FF`) and the rest is discarded. `Item_TakeHeartsNoSound` [[asm](../asm/bank1/take-item.asm#L475) · [c](../c/bank1/take-item.c#L300)], [`Item_IdToDescriptor`](../asm/bank1/take-item.asm#L111)
- The healing is immediate: no halt and no gradual refill, unlike the pond fairy. `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)]

**Notes**
- `FlyerMaxSpeedFrac` is one byte for the whole room: after a fairy drop, a Keese that speeds up again tops out at `$A0` instead of its own `$C0`, and one already at `$C0` stops resting (`# Keese`). `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](../c/bank4/fairy-flyer-common.c#L45)], `Flyer_CompareMaxSpeed` [[asm](../asm/bank4/fairy-flyer-common.asm#L234) · [c](../c/bank4/fairy-flyer-common.c#L193)]

# Dropped items

What a dead monster leaves behind. Which item drops, and how often, is in `# Drop tables`; what each item does to the
inventory in full is in `items.md`.

**Types**
- Object type `$60`, created in the dead monster's own object slot (`$01`-`$0B`) when its death sparkle ends; no free slot is needed. [`Obj_EndMetastate@DropItem`](../asm/bank7/object-update-table.asm#L347), `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](../c/bank4/drop-items.c#L92)]
- `Item_ObjItemId` holds the item id, `Item_ObjItemLifetime` the life left; possible ids are heart `$22`, rupee `$18`, 5 rupees `$0F`, bomb `$00`, clock `$21`, fairy `$23`. [`Drop_ItemTable`](../asm/bank4/drop-items.asm#L132), [`Item_ObjItemId`](../asm/CommonVars.inc#L22)

**Behaviour**
- Lifetime starts at `$FF` and loses 1 on every frame with an odd `FrameCounter`; at 0 the slot is freed: about 510 frames (8.5 s). `Drop_SetUpItem@Commit` [[asm](../asm/bank4/drop-items.asm#L260) · [c](../c/bank4/drop-items.c#L135)], `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](../c/bank4/drop-items.c#L151)]
- While the lifetime is >= `$F0` (the first 16 steps, about 32 frames) the item cannot be taken. `Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](../c/bank1/take-item.c#L126)]
- During that period it flashes: drawn only when the lifetime value is odd. `Item_DrawObject` [[asm](../asm/bank7/room-item-draw.asm#L101) · [c](../c/bank7/room-item-draw.c#L104)]
- The item keeps aging while Link is halted (`ObjState` & `$C0` = `$40`) but nothing can take it then. `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](../c/bank4/drop-items.c#L151)]
- It lies where the monster died; only a fairy moves. [`Drop_UpdateItem@AnimateFairy`](../asm/bank4/drop-items.asm#L315)

**Conditions**
- Takers, tested in this order: slot `$12` (arrow or rod), slot `$0D` (sword), slot `$0F` (boomerang), then Link. [`Drop_ItemTakerObjSlots`](../asm/bank4/drop-items.asm#L280), [`Drop_UpdateItem@LoopItemTaker`](../asm/bank4/drop-items.asm#L331)
- A weapon slot counts while its state is nonzero with bit 7 clear; the object in the slot is not identified, and the food (state `$80`) never counts. [`Drop_UpdateItem@LoopItemTaker`](../asm/bank4/drop-items.asm#L331), `Food_Wield` [[asm](../asm/bank5/wield-items.asm#L247) · [c](../c/bank5/wield-items.c#L171)]
- Slots `$0E` (sword shot, magic shot) and `$10`/`$11` (bombs, fire) are not takers. [`Drop_ItemTakerObjSlots`](../asm/bank4/drop-items.asm#L280)
- Range, with the taker's position in place of Link's: |taker X - item X| < 9 and |taker Y + 3 - item Y| < 9 (taker Y - item Y from -11 to +5). `Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](../c/bank1/take-item.c#L126)]
- The item goes to Link at once wherever the weapon is: a thrown boomerang or an arrow collects at a distance. [`Drop_UpdateItem@TryToTake`](../asm/bank4/drop-items.asm#L353), `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](../c/bank1/take-item.c#L152)]

**Effect**
- Heart `$22`: one full heart, up to the containers. `Item_TakeHearts` [[asm](../asm/bank1/take-item.asm#L463) · [c](../c/bank1/take-item.c#L287)]
- Rupee `$18`: `InvRupeesToAdd` + 1. `Item_TakeOneRupee` [[asm](../asm/bank1/take-item.asm#L557) · [c](../c/bank1/take-item.c#L360)]
- 5 rupees `$0F`: `InvRupeesToAdd` + 5. `Item_Take5Rupees` [[asm](../asm/bank1/take-item.asm#L328) · [c](../c/bank1/take-item.c#L197)]
- Bomb `$00`: `InvBombs` + 4, capped at `InvMaxBombs`. `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](../c/bank1/take-item.c#L211)], [`Item_IdToDescriptor`](../asm/bank1/take-item.asm#L111)
- Clock `$21`: `InvClock` = 1 (monsters frozen, Link untouchable); cleared when Link leaves the room. `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](../c/bank1/take-item.c#L152)], `Link_ResetStateAndClock` [[asm](../asm/bank7/init-mode-dispatch.asm#L354) · [c](../c/bank7/init-mode-dispatch.c#L266)]
- Fairy `$23`: up to 3 full hearts (see `# Item fairy`). `Item_TakeHeartsNoSound` [[asm](../asm/bank1/take-item.asm#L475) · [c](../c/bank1/take-item.c#L300)]

**Notes**
- A taken item is marked by item id `$FF` and its slot is freed in the same frame. [`Drop_UpdateItem@SkipTaking`](../asm/bank4/drop-items.asm#L360)
- In mode 5 a pickup does not halt Link (the lift happens only when `GameMode` <> 5). [`Item_Take@SkipLift`](../asm/bank1/take-item.asm#L281)
- The room item (object slot `$13`) is a different object: it does not expire and only Link takes it. `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](../c/bank1/take-item.c#L105)]
