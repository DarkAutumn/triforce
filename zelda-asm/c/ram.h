/* ram.h: the game's RAM by name. Same names and addresses as the .inc files in src (index/ram.md lists them by
 * address).
 *
 * RAM[] is the console's memory as the code sees it: $0000-$07FF CPU RAM, $6000-$7FFF cartridge RAM.
 * A one-byte variable is a name for its byte:        GameMode = 5;        is   LDA #$05 / STA GameMode
 * An array is a name for its first byte:             ObjX[x] += 1;        is   INC ObjX, X
 *   Object slot arrays are parallel arrays indexed by the object slot (x), exactly as in RAM: ObjX[slot],
 *   ObjY[slot], ObjDir[slot] ... A struct per object would read better but would not be the game's layout:
 *   the arrays differ in length ([20], [19], [13] slots), the per-type aliases in ObjVars.inc rename one array
 *   for one object type, and the code reads neighbours (ObjType+1, X is ObjType[x + 1]).
 * Several names on one address are aliases (the same byte used differently by different object types).
 * Zero page $00-$0F has no names in the source: it is Tmp[0x00]..Tmp[0x0F] here (zelda.h).
 * Hardware registers are not RAM: they are the enum at the end, used with hw_read() / hw_write().
 */
#ifndef ZELDA_RAM_H
#define ZELDA_RAM_H

typedef unsigned char u8;
typedef signed char s8;
typedef unsigned short u16;

extern u8 RAM[0x8000];

/* ======== Variables.inc ======== */

/* ---- Level, game mode, frame ---- */
#define CurLevel                           RAM[0x0010]      /* Current level: 0 = overworld (OW), 1-9 = dungeon level (UW). */
#define IsUpdatingMode                     RAM[0x0011]      /* 0 = run the mode's init routine each frame; nonzero = run its update. */
#define GameMode                           RAM[0x0012]      /* Game mode, $00-$13; index into the Mode_Init and Mode_Update jump tables. */
#define GameSubmode                        RAM[0x0013]      /* Step within the mode's init or update routine; reset to 0 between them. */
#define TileBufSelector                    RAM[0x0014]      /* Which PPU transfer buffer Nmi_Isr sends this frame; 0 = DynTileBuf. */
#define FrameCounter                       RAM[0x0015]      /* Incremented once per frame in Nmi_Isr (also while paused); wraps at $FF. */
#define CurSaveSlot                        RAM[0x0016]      /* Save slot in use, 0-2; in the file menu also 3 register, 4 eliminate. */
#define IsVideoHeldOff                     RAM[0x0017]      /* Nonzero = Nmi_Isr leaves rendering off in frames that send DynTileBuf. */

/* ---- Random numbers ---- */
#define Random                             (&RAM[0x0018])   /* [13] $18-$24. Random shift register, stepped once per frame in Nmi_Isr. */

/* ---- Timers decremented in Nmi_Isr ---- */
#define LongTimerCycle                     RAM[0x0026]      /* Divider for the 10-frame timers: counts 9 down to 0 and wraps (Nmi_Isr). */
#define DoorTimer                          RAM[0x0027]      /* Frames until the next step of a door opening or closing (8 per step). */
#define ObjTimer                           (&RAM[0x0028])   /* [20] per object slot, $28-$3B. Countdown in frames, 1 per frame to 0. */
#define FluteTimer                         RAM[0x003C]      /* Frames left of the flute tune ($98 at start); the room is frozen then. */
#define ObjStunTimer                       (&RAM[0x003D])   /* [13] per object slot $00-$0C, $3D-$49. Stun left, in 10-frame units. */
#define ChaseLongTimer                     RAM[0x004A]      /* 10-frame units until the monsters' chase target flips (0-7 at reload). */
#define MonstersFromEdgesLongTimer         RAM[0x004B]      /* 10-frame units until the next monster may walk in from a screen edge */
#define SwordBlockedLongTimer              RAM[0x004C]      /* 10-frame units during which Link's sword is blocked (flashing Bubble). */
#define RedLeeverLongTimer                 RAM[0x004D]      /* 10-frame units until a Red Leever may surface. */
#define UnusedLongTimer                    RAM[0x004E]      /* Last byte of the range Nmi_Isr decrements every 10 frames. No code */

/* ---- Help drops ---- */
#define HelpDropCount                      RAM[0x0050]      /* Kills since Link last took damage, capped at $0A; $0A forces a drop. */
#define IsHelpDropBomb                     RAM[0x0051]      /* Which forced drop: 0 = 5 rupees, nonzero = bomb. */

/* ---- Link's movement and doors ---- */
#define IsDrawnItemNarrow                  RAM[0x0052]      /* Set to 1 by Anim_WriteItemSprites when the item drawn is half width (one */
#define DoorwayDir                         RAM[0x0053]      /* Direction bit of the dungeon doorway Link stands in; 0 = not in one. */
#define TriggeredDoorCmd                   RAM[0x0054]      /* Door animation command: 0 none, 2 close, 6 open (Door_Update). */
#define TriggeredDoorDir                   RAM[0x0055]      /* Direction bit (1 R, 2 L, 4 D, 8 U) of the door being opened or closed. */
#define Link_GoStraightWhenDiagInput       RAM[0x0056]      /* Flag: 1 = keep Link's direction at grid points under diagonal input. */
#define Link_GoStraight                    RAM[0x0057]      /* Flag: 1 = Link keeps his direction until the next grid point. */
#define EmptyMonsterSlot                   RAM[0x0059]      /* Object slot returned by Obj_FindEmptyMonsterSlot: the highest free slot in */
#define UndergroundExitType                RAM[0x005A]      /* Nonzero while Link leaves a cave or cellar (1) or a dungeon (2). */
#define ModeAfterStairs                    RAM[0x005B]      /* Game mode to enter when the stairs mode ($10) ends (Warp_StartStairsMode). */
#define LadderSlot                         RAM[0x0064]      /* Object slot holding the laid-down ladder; 0 = ladder not in use. */
#define UndergroundEntranceTile            RAM[0x0065]      /* OW tile Link stood on when he went underground ($24 or $70-$73). */

/* ---- Scrolling and name tables ---- */
#define VScrollAddrHi                      RAM[0x0058]      /* High byte of the mid-frame PPU address for vertical room scrolling. */
#define SwitchNameTablesReq                RAM[0x005C]      /* Nonzero = Nmi_Isr toggles the base name table ($2000/$2800) this frame. */
#define SubmenuScanRoomId                  RAM[0x005D]      /* Room id ($7F down to 0) being scanned to draw the submenu dungeon map. */
#define SubmenuScrollProgress              RAM[0x005E]      /* Countdown from $2B while the submenu scrolls in (row * 2 + flag). */
#define OddBaseNameTableOverride           RAM[0x005F]      /* 0/1 ORed into PPU control bit 0 at the split during horizontal scroll. */
#define VScrollAddrLo                      RAM[0x00E2]      /* Low byte of the mid-frame PPU address for vertical room scrolling. */
#define IsSprite0CheckActive               RAM[0x00E3]      /* Nonzero = Nmi_Isr waits for the sprite-0 hit and splits the scroll. */
#define VScrollStartFrame                  RAM[0x00E6]      /* FrameCounter phase on which vertical room scrolling moves one row. */
#define CurColumn                          RAM[0x00E8]      /* Tile column being copied to the transfer buffer; valid 1..$20. */
#define CurRow                             RAM[0x00E9]      /* Tile row being copied to the transfer buffer, 0-$15; $16 or more = none. */
#define PrevRow                            RAM[0x00ED]      /* Last row copied by Transfer_CopyColumnOrRowToTileBuf (a row is not copied twice). */
#define CurVScroll                         RAM[0x00FC]      /* Vertical scroll value Nmi_Isr writes to the PPU scroll register. */
#define CurHScroll                         RAM[0x00FD]      /* Horizontal scroll value Nmi_Isr writes to the PPU scroll register. */
#define CurPpuMask                         RAM[0x00FE]      /* Copy of the last value written to PPU mask register $2001. */
#define CurPpuControl                      RAM[0x00FF]      /* Copy of the last value written to PPU control register $2000. */

/* ---- Monsters' chase target ---- */
#define IsChasingOtherTarget               RAM[0x0060]      /* 0 = monsters chase Link; 1 = they chase the stored decoy position. */
#define ChaseTargetX                       RAM[0x0061]      /* X that chasing monsters steer toward (Link, a decoy point, or food). */
#define ChaseTargetY                       RAM[0x0062]      /* Y the chasing monsters steer toward (see ChaseTargetX). */

/* ---- Hearts refill ---- */
#define World_IsFillingHearts              RAM[0x0063]      /* Nonzero while hearts refill (potion, pond fairy, end of level). */

/* ---- Audio (bank 0) ---- */
#define SongScriptPtrLo                    RAM[0x0066]      /* Pointer (2 bytes lo/hi, $66-$67) to the current song phrase script. */
#define SongScriptPtrHi                    RAM[0x0067]      /* High byte of the song script pointer. */
#define EffectScratch                      RAM[0x0068]      /* Noise effect scratch: stairs effect, frames left of one step ($0C to 1); */
#define EffectCounter                      RAM[0x0069]      /* Steps left in the current noise-channel sound effect; counts down to 0. */
#define CurNoteLowPeriodSq0                RAM[0x006A]      /* Low period byte of the note playing on square channel 0 (for vibrato). */
#define CurNoteLowPeriodSq1                RAM[0x006B]      /* Low period byte of the note playing on square channel 1 (for vibrato). */
#define SongPhraseIndex                    RAM[0x006C]      /* Index into Song_PhraseHeaderOffsets of the current phrase of a multi-phrase song. */
#define CustomEnvelopeOffsetTune1          RAM[0x006D]      /* Offset into Audio_Tune1EnvelopeDuties; counts down from $1F during a note. */
#define NoteLengthTune1                    RAM[0x006E]      /* Length in frames of notes on tune channel 1 (set by the tune script). */
#define NoteCounterTune1                   RAM[0x006F]      /* Frames left of the current note on tune channel 1. */

/* ---- Object slots ---- */

/* ---- Object slot arrays (zero page) ---- */
#define ObjX                               (&RAM[0x0070])   /* [20] per object slot, $70-$83. X of the object's left edge in pixels. */
#define ObjY                               (&RAM[0x0084])   /* [20] per object slot, $84-$97. Y of the object's top edge in pixels. */
#define ObjDir                             (&RAM[0x0098])   /* [20] per object slot, $98-$AB. Direction: 1 right, 2 left, 4 down, 8 up. */
#define RoomItemId                         RAM[0x00AB]      /* = ObjDir[$13]. Item id of the room item. */
#define ObjState                           (&RAM[0x00AC])   /* [20] per object slot, $AC-$BF. State; meaning depends on object type. */
#define ObjShoveDir                        (&RAM[0x00C0])   /* [19] per object slot, $C0-$D2. Knockback direction bits; 0 = none. */
#define ObjShoveDistance                   (&RAM[0x00D3])   /* [13] per object slot $00-$0C, $D3-$DF. Pixels of knockback left. */

/* ---- Pause, submenu, death ---- */
#define PauseState                         RAM[0x00E0]      /* 0 running; 1 paused with Select; 2 paused by the game (potion refill). */
#define SubmenuState                       RAM[0x00E1]      /* Item submenu state: 0 closed, 1 opening ... 7/8 active, 8/9 closing. */
#define SubmenuSearchDir                   RAM[0x00EF]      /* Direction bits of the last item-slot search in the submenu. */
#define DeathModeCounter                   RAM[0x00E5]      /* Death mode ($11) countdown: spins left, later frames of the spark. */

/* ---- Rooms ---- */
#define WhirlwindPrevRoomId                RAM[0x00EA]      /* Room the screen scrolls in from when the whirlwind delivers Link. */
#define RoomId                             RAM[0x00EB]      /* Current room, $00-$7F: high nibble = map row, low nibble = column. */
#define NextRoomId                         RAM[0x00EC]      /* Room being entered (Room_CalcNext); bit 7 set = no such room. */
#define NextRoomDir                        RAM[0x00E7]      /* Direction bit of the side Link leaves by, for the next-room calculation. */
#define CurOpenedDoors                     RAM[0x00EE]      /* Direction bits of this room's true doors that are open now. */

/* ---- Boot and bank flags (not cleared with the rest of the zero page) ---- */
#define IsScrollMirroringSet               RAM[0x00F3]      /* Nonzero = name table mirroring is set for the room scroll (mode 7). */
#define IsGameInitialized                  RAM[0x00F4]      /* Nonzero once the common code and data were copied to RAM. */
#define HasCommonPatterns                  RAM[0x00F5]      /* $5A once the common pattern tables were sent to the PPU (Mode0Demo_InitPatternsOrDemo). */
#define HasDemoPatterns                    RAM[0x00F6]      /* $A5 while the demo pattern tables are loaded (tested by Mode0Demo_InitPatternsOrDemo). */
#define ReturnToBank4                      RAM[0x00F7]      /* Nonzero = switch back to bank 4 after changing a tile-object tile. */

/* ---- Controllers ---- */
#define ButtonsPressed                     (&RAM[0x00F8])   /* [2] controller 1, 2. Buttons newly down this frame. */
#define ButtonsDown                        (&RAM[0x00FA])   /* [2] controller 1, 2. Buttons held this frame; bits as ButtonsPressed. */

/* ---- Movement limits ($0100 page) ---- */
#define UnusedScrollEndByte                RAM[0x010C]      /* Zeroed by the last step of the room scroll (Mode7Scroll_Update_Sub7). */
#define PositiveGridCellSize               RAM[0x010E]      /* Positive limit of the grid offset: 8 for Link, $10 for other objects. */
#define NegativeGridCellSize               RAM[0x010F]      /* Negative limit of the grid offset: $F8 (-8) for Link, $F0 for others. */

/* ---- Sprites and PPU transfer buffer ---- */
#define Sprites                            (&RAM[0x0200])   /* [256] $0200-$02FF. Sprite (OAM) buffer copied to the PPU every frame. */
#define DynTileBufLen                      RAM[0x0301]      /* Offset in DynTileBuf of its end marker, where the next record goes. */
#define DynTileBuf                         (&RAM[0x0302])   /* [61] $0302-$033E. Dynamic PPU transfer buffer (records, $FF-terminated). */
#define RollingSpriteIndex                 RAM[0x0341]      /* 0-$27. Index into Sprite_RollingOffsets for the next object's sprite pair. */
#define FirstSpriteIndex                   RAM[0x0342]      /* RollingSpriteIndex the frame starts with; advances by 1 every frame. */
#define LeftSpriteOffset                   RAM[0x0343]      /* Offset into Sprites of the record for the drawn object's left half. */
#define RightSpriteOffset                  RAM[0x0344]      /* Offset into Sprites of the record for the drawn object's right half. */

/* ---- Room state ---- */
#define OpenDoorwayMask                    RAM[0x033F]      /* Submenu map scratch: direction bits of a room's passable sides. */
#define CurObjIndex                        RAM[0x0340]      /* Object slot being updated; $0B down to 1 each frame in mode 5. */
#define RoomBoundLeft                      RAM[0x0346]      /* Left X bound for objects: $11 in the OW, $21 in the UW. */
#define RoomBoundRight                     RAM[0x0347]      /* X bound on the right: $E0 in the OW, $D0 in the UW. */
#define RoomBoundUp                        RAM[0x0348]      /* Y bound at the top: $4E in the OW, $5E in the UW. */
#define RoomBoundDown                      RAM[0x0349]      /* Y bound at the bottom: $CD in the OW, $BD in the UW. */
#define RoomFirstUnwalkableTile            RAM[0x034A]      /* Tiles at or above this number block movement: $89 OW, $78 UW. */
#define IsShotCollidingWithLink            RAM[0x034B]      /* Set by Link_CheckMonsterTouch when a monster's shot touches Link. */
#define MonsterShotCount                   RAM[0x034C]      /* Counted monster shots in flight; Shooter_ShootLimited allows at most 4. */
#define IsRoomAllDead                      RAM[0x034D]      /* Nonzero once no monsters are left in the dungeon room. */
#define RoomObjCount                       RAM[0x034E]      /* Number of monsters the room makes on entry. */

/* ---- Object slot arrays ($034F-$04BF) ---- */
#define ObjType                            (&RAM[0x034F])   /* [13] per object slot $00-$0C, $34F-$35B. Object type id; 0 = empty slot. */
#define RoomObjTemplateType                RAM[0x035F]      /* Object type of the first monster the room was populated with. */
#define ObjMovingLimit                     (&RAM[0x0380])   /* [20] per object slot. Per-type limit: boomerang range, Trap home spot. */
#define ObjGridOffset                      (&RAM[0x0394])   /* [20] per object slot. Signed pixels moved since the last grid point. */
#define ObjPosFrac                         (&RAM[0x03A8])   /* [20] per object slot. Fraction (1/256 pixel) of the moving position. */
#define ObjQSpeedFrac                      (&RAM[0x03BC])   /* [20] per object slot. Q-speed; pixels per frame = value / 64. */
#define ObjAnimCounter                     (&RAM[0x03D0])   /* [20] per object slot. Frames until the next animation frame. */
#define ObjAnimFrame                       (&RAM[0x03E4])   /* [20] per object slot. Animation frame; walking objects alternate 0, 1. */
#define ObjInputDir                        (&RAM[0x03F8])   /* [13] per object slot $00-$0C. Direction bits the object wants to go. */
#define ObjMetastate                       (&RAM[0x0405])   /* [13] per object slot $00-$0C. 0 normal; 1-4 spawn cloud; $10-$14 dying. */
#define ObjShootTimer                      (&RAM[0x0451])   /* [13] per object slot $00-$0C. Countdown to a walking monster's shot. */
#define ObjHP                              (&RAM[0x0485])   /* [13] per object slot $00-$0C. Hit points in the high nibble (HP x $10). */
#define ObjUninitialized                   (&RAM[0x0492])   /* [12] per object slot $00-$0B. Nonzero = init routine not yet run. */
#define ObjCollidedTile                    (&RAM[0x049E])   /* [20] per object slot. Tile found by the last tile collision test. */
#define ObjInvincibilityMask               (&RAM[0x04B2])   /* [13] per object slot $00-$0C. Damage types that cannot hurt the monster. */
#define ObjAttr                            (&RAM[0x04BF])   /* [13] per object slot $00-$0C. Behaviour bits (Obj_TypeAttributes). */

/* ---- Title, story demo, name registration (alias addresses of object variables) ---- */
#define TriforceGlowCycle                  RAM[0x0413]      /* Title screen: step 0-7 of the Triforce glow palette cycle. */
#define DemoScrolledScreenCount            RAM[0x0415]      /* Story demo: number of whole screens scrolled so far. */
#define DemoLineAttrVramAddrLo             RAM[0x0417]      /* Story demo: PPU address (lo; hi at $418) of the next line's attributes. */
#define DemoLineAttrVramAddrHi             RAM[0x0418]      /* Story demo: high byte of the attribute PPU address. */
#define DemoLineIndex                      RAM[0x0419]      /* Story demo: index of the next line of the scroll (into Demo_LineAttrs). */
#define DemoTimer                          RAM[0x041A]      /* Demo: frame counter for the waits between demo steps (counts up). */
#define DemoScrolledLineCount              RAM[0x041B]      /* Story demo: pixel lines scrolled, wraps every 256 (one screen). */
#define DemoLineTileVramAddrLo             RAM[0x041C]      /* Story demo: PPU address (lo, hi at $41D) of the next line's tiles. */
#define DemoLineTileVramAddrHi             RAM[0x041D]      /* Story demo: high byte of the tile PPU address. */
#define IsHoldingButton                    RAM[0x0426]      /* Name registration: nonzero while a direction button is being held. */
#define HeldButton                         RAM[0x0427]      /* Name registration: the direction bits held when the current hold began. */
#define IsButtonRepeating                  RAM[0x0428]      /* Name registration: 0 = next timer value $10, 1 = 8 (later repeats). */
#define ButtonRepeatTimer                  RAM[0x0429]      /* Name registration: frames until a held direction moves the cursor again. */
#define ModeE_HasWrappedBoardY             RAM[0x042A]      /* Name registration: 1 = the last cursor move wrapped vertically. */
#define DemoSubphase                       RAM[0x042D]      /* Demo: step within the current demo phase. */
#define DemoLineTextIndex                  RAM[0x042E]      /* Story demo: index of the next text line (into Demo_LineTextAddrs). */
#define DemoItemRow                        RAM[0x042F]      /* Story demo: next item list row (Demo_LeftItemIds, Demo_RightItemIds). */
#define DemoPhase0Subphase1Timer           RAM[0x0438]      /* Title screen fade: frames until the next palette step. */

/* ---- Room state, cleared on room entry ---- */
#define IsPersonFireballsEnabled           RAM[0x04CC]      /* Nonzero after the person in slot 1 was hit: the room's statues shoot */
#define RoomAttrsF                         RAM[0x04CD]      /* Copy of LevelBlockAttrsF[RoomId], taken on room entry (bits: see there). */
#define ShutterTrigger                     RAM[0x04CE]      /* 1 = open the room's shutter doors; cleared when none is left closed. */
#define BlockPushComplete                  RAM[0x04CF]      /* Push block: 0 not pushed, 1 fully pushed, 2 pushed and stairs made. */
#define UnusedUniqueRoomId                 RAM[0x04E4]      /* The current room's unique room id, stored by Room_CalcNextRoomForDoor. */
#define StatusBarMapTrigger                RAM[0x04E5]      /* 1 = transfer the level's status bar map (set when the map is picked up). */

/* ---- Flyers and Gleeok, cleared on room entry ---- */
#define FlyerMaxSpeedFrac                  RAM[0x04D1]      /* Flyer top speed: speeding up ends when (Flyer_ObjSpeed & $E0) >= this. */
#define GleeokCurNeck                      RAM[0x04D7]      /* Gleeok: neck being processed, counted down from (ObjType - $42) to 0. */
#define GleeokSignedRefSegmentDistance     RAM[0x04D8]      /* Gleeok: signed distance between reference neck segments. */
#define GleeokPrimarySegmentLimits         (&RAM[0x04D9])   /* [2] X, Y. Gleeok neck segment spacing limit, tier 1: at most 4 pixels. */
#define GleeokSecondarySegmentLimits       (&RAM[0x04DB])   /* [2] X, Y. Tier 2 spacing limit: tier 1 + 4, at most 8 pixels. */
#define GleeokTertiarySegmentLimits        (&RAM[0x04DD])   /* [2] X, Y. Tier 3 spacing limit: tier 2 + 4, at most $B pixels. */
#define GleeokAnimationTimer               RAM[0x04E6]      /* Gleeok body: frames until the next animation frame (6 while writhing). */
#define GleeokBodyAnimationFrame           RAM[0x04E7]      /* Gleeok body animation frame, cycles 0-3. */
#define GleeokDeadNeckMask                 RAM[0x0511]      /* Gleeok: bit n set = the head of neck n has been cut off. */

/* ---- Object slot arrays ---- */
#define ObjInvincibilityTimer              (&RAM[0x04F0])   /* [20] per object slot $00-$13. Nonzero = cannot be harmed or shoved. */

/* ---- Item lift, drawing and counters, cleared on room entry ---- */
#define LeftAlignHalfWidthObj              RAM[0x0504]      /* Nonzero while the lifted item is drawn: a narrow item is not centered. */
#define ItemTypeToLift                     RAM[0x0505]      /* Item id Link is holding up, 0 = none ($1B Triforce piece in scenes). */
#define ItemLiftTimer                      RAM[0x0506]      /* Frames left of the lift; $80 when an item is taken outside mode 5. */
#define ChildDigdoggerCount                RAM[0x0507]      /* Small Digdoggers the big one splits into: 3 or 1. */
#define IsWhirlwindSummoned                RAM[0x0508]      /* 1 = the flute already summoned a whirlwind in this room: no second one. */
#define IsTriforceFanfareActive            RAM[0x0509]      /* 1 while Link holds up the Triforce of Power (Link halted, ObjTimer $C0). */
#define LanmolaViableDirMask               RAM[0x050F]      /* Lanmola turn scratch: direction bits allowed (all but the opposite one). */
#define ActiveRedLeeverCount               RAM[0x0510]      /* Red Leevers (type $10) above ground; a third may not surface. */
#define IsLinkParalyzed                    RAM[0x0512]      /* Nonzero while a Like-Like holds Link: direction input is discarded. */
#define HasUsedCandle                      RAM[0x0513]      /* 1 = a candle fire was made in this room; the blue candle then refuses. */
#define IsZoraActive                       RAM[0x0514]      /* 1 while the room's Zora exists (one at a time). */
#define ActiveBoulderCount                 RAM[0x0515]      /* Boulders (type $20) alive; the boulder spawner stops at 3. */
#define ShutterTouchedDirs                 RAM[0x0519]      /* Direction bits of the open shutters Link has touched in this room. */
#define SecretColorCycle                   RAM[0x051A]      /* Flute pond secret: 0 none, 1-$B draining, $C done. */
#define FluteUsedState                     RAM[0x051B]      /* 0; 1 once the flute was played in this room; 2 while Digdogger shrinks. */
#define FadeCycle                          RAM[0x051C]      /* Palette fade: high nibble = series, low nibble = step 0-3 (4 = done). */
#define PatternBlockIndex                  RAM[0x051D]      /* Index of the CHR pattern block being copied to the PPU (transfer loops). */
#define IsRoomBrightening                  RAM[0x051E]      /* 1 while a candle fire is fading a dark room to light. */
#define CandleState                        RAM[0x051F]      /* Dark room lighting: 0 not lit, 1 brightening, 2 lit (Candle_UpdateRoomLight). */

/* ---- Credits (mode $13), cleared on room entry ---- */
#define CreditsRow                         RAM[0x050A]      /* Credits: tile row being drawn. */
#define CreditsTileOffset                  RAM[0x050B]      /* Credits: pixels scrolled since the last row was drawn; a row every 8. */
#define CreditsVramPage                    RAM[0x050C]      /* Credits: nametable page index 0-$B of the row being drawn. */
#define CreditsVramLine                    RAM[0x050D]      /* Credits: line within the page (8 lines, 6 in pages with page mod 4 = 3). */
#define CreditsLineIndex                   RAM[0x050E]      /* Credits: index of the next text line. */

/* ---- Cross-room state ($520-$52F; survives room changes) ---- */
#define PrevOpenedDoors                    RAM[0x0521]      /* CurOpenedDoors of the room being left, kept while scrolling to the next. */
#define WhirlwindTeleportingState          RAM[0x0522]      /* 0 none, 1 whirlwind carrying Link away, 2 dropping him off. */
#define TeleportingLevelIndex              RAM[0x0523]      /* Whirlwind destination: (value & 7) = level number - 1. */
#define SpawnCycle                         RAM[0x0524]      /* Next index 0-8 into the 9-entry spawn position list; kept between rooms. */
#define CurEdgeSpawnCell                   RAM[0x0525]      /* Last screen-edge spawn cell: high nibble = row, low nibble = column. */
#define LevelEntranceRoomId                RAM[0x0526]      /* Overworld room of the dungeon entrance last entered; $FF = none. */
#define CellarSourceRoomId                 RAM[0x0527]      /* Dungeon room from which the current cellar was entered. */
#define HasSkippedDemo                     RAM[0x0528]      /* $5A once Start was pressed in the title demo; stops the demo animation. */
#define IsSwordShotForced                  RAM[0x0529]      /* Nonzero would allow the sword shot at any health. Only ever cleared. */
#define WorldKillCycle                     RAM[0x052A]      /* Kill cycle 0-9: column of the drop table used for the next drop. */
#define RoomTileObjType                    RAM[0x052B]      /* Object type of the room's tile object found by the layout, 0 = none. */
#define RoomTileObjX                       RAM[0x052C]      /* X of that tile object (column * $10). */
#define RoomTileObjY                       RAM[0x052D]      /* Y of that tile object (row * $10 + $40). */
#define IsSwordBlocked                     RAM[0x052E]      /* 1 = sword disabled until cured (set by Bubble type $2D, cleared by $2C). */
#define MazeStep                           RAM[0x052F]      /* Correct steps so far (0-3) in the Lost Woods ($61) or Lost Hills ($1B). */

/* ---- Play area attributes and level kill counts ---- */
#define PlayAreaAttrs                      (&RAM[0x0530])   /* [48] Nametable attribute bytes of the play area (from attrs A and B). */
#define LevelKillCounts                    (&RAM[0x0560])   /* [128] per room of the current dungeon: kills banked when leaving it. */

/* ---- Sound driver state (bank 0) ---- */
#define CurNoteLowPeriodTrg                RAM[0x05F0]      /* Low period byte of the triangle note playing (base for vibrato). */
#define SongTrgSustainFlag                 RAM[0x05F1]      /* Song phrase: header byte 7. Bit 7 set = triangle linear counter $1F, */
#define SampleCounter                      RAM[0x05F2]      /* Frames left of the DMC sample ($A0 at start). */
#define SeaSfxCounter                      RAM[0x05F3]      /* Sea noise effect phase counter, counts down from $D0. */
#define NoteLengthTableBase                RAM[0x05F4]      /* Song phrase: base offset into the note length table. */
#define FirstNoteIndexSongNoise            RAM[0x05F5]      /* Song phrase: script offset where the noise track starts (it loops). */
#define BackgroundSample                   RAM[0x05F6]      /* Looping DMC sample (request bits $F0), restarted when no other plays. */
#define SongRequest                        RAM[0x0600]      /* Song to start (one bit): $01 overworld, $02 Ganon, $04 end of level, */
#define SampleRequest                      RAM[0x0601]      /* DMC sample to start (bit mask; bits $10-$40 loop). */
#define Tune1Request                       RAM[0x0602]      /* Square-1 tune to start (bit mask). Bit 7 set = silence the song first, */
#define EffectRequest                      RAM[0x0603]      /* Noise effect to start (bit mask). Sfx_Play ORs into it. */
#define Tune0Request                       RAM[0x0604]      /* Square-0 tune to start (bit mask; $40 low-hearts beep, $80 stops song). */
#define CurTune0                           RAM[0x0605]      /* Square-0 tune playing (the whole Tune0Request byte), 0 = none. */
#define CurEffect                          RAM[0x0606]      /* Noise effect playing, 0 = none. */
#define CurTune1                           RAM[0x0607]      /* Square-1 tune playing, 0 = none; the song skips square 1 meanwhile. */
#define CurSample                          RAM[0x0608]      /* DMC sample playing, 0 = none. */
#define CurSong                            RAM[0x0609]      /* Song playing (its request bit), 0 = none. */
#define NoteOffsetSongSq1                  RAM[0x060A]      /* Song script offset of the next square-1 note. */
#define NoteOffsetSongSq0                  RAM[0x060B]      /* Song script offset of the next square-0 note (0 = track absent). */
#define NoteOffsetSongTrg                  RAM[0x060C]      /* Song script offset of the next triangle note (0 = track absent). */
#define NoteOffsetSongNoise                RAM[0x060D]      /* Song script offset of the next noise note. */
#define Tune0ScriptOffset                  RAM[0x060E]      /* Offset of the next byte of the square-0 tune in Audio_Tune0Scripts. */
#define NoteLengthSongSq0                  RAM[0x060F]      /* Length in frames of the current square-0 song note. */
#define NoteLengthSongSq1                  RAM[0x0610]      /* Length in frames of the current square-1 song note. */
#define NoteCounterSongSq1                 RAM[0x0611]      /* Frames left of the current square-1 song note. */
#define CustomEnvelopeOffsetSongSq1        RAM[0x0612]      /* Square-1 volume envelope position, counts down to 0. */
#define NoteCounterSongSq0                 RAM[0x0613]      /* Frames left of the current square-0 song note. */
#define CustomEnvelopeOffsetSongSq0        RAM[0x0614]      /* Square-0 volume envelope position, counts down to 0. */
#define NoteLengthSongTrg                  RAM[0x0615]      /* Length in frames of the current triangle song note. */
#define NoteCounterSongTrg                 RAM[0x0616]      /* Frames left of the current triangle song note. */
#define NoteCounterSongNoise               RAM[0x0617]      /* Frames left of the current noise song note. */
#define Tune1ScriptOffset                  RAM[0x0618]      /* Offset of the next byte of the square-1 tune in Audio_Tune1Scripts. */
#define SongEnvelopeSelector               RAM[0x0619]      /* Song phrase: volume envelope selector (byte 6 of the phrase header). */
#define UnusedSound61A                     RAM[0x061A]      /* Zeroed by Sample_Silence; no other code refers to it. */
#define SongVibrationCounterSq1            RAM[0x061B]      /* Frames since the square-1 song note began (vibrato phase). */
#define SongVibrationCounterSq0            RAM[0x061C]      /* Frames since the square-0 song note began (vibrato phase). */
#define SongVibrationCounterTrg            RAM[0x061D]      /* Frames since the triangle song note began (vibrato phase). */
#define SongRepetitionsTrg                 RAM[0x061E]      /* Triangle track: repetitions left of the passage being repeated. */
#define SongRepeatStartOffset              RAM[0x061F]      /* Triangle track: script offset where the repeated passage starts. */

/* ---- Room history and kill streak ---- */
#define CurRoomHistoryIndex                RAM[0x0620]      /* Slot 0-5 of RoomHistory that the next new room overwrites. */
#define RoomHistory                        (&RAM[0x0621])   /* [6] Ids of the last six different rooms entered (ring buffer). */
#define WorldKillCount                     RAM[0x0627]      /* Monsters killed since Link was last harmed (zeroed by Link_BeHarmed). */

/* ---- Save slot info (copied from the save files for the file menu) ---- */
#define QuestNumbers                       (&RAM[0x062D])   /* [3] per save slot: 0 = Q1, 1 = Q2. Read in play through CurSaveSlot. */
#define DeathCounts                        (&RAM[0x0630])   /* [3] per save slot: deaths, stops at $FF. */
#define IsSaveSlotActive                   (&RAM[0x0633])   /* [3] per save slot: nonzero = registered. The menu reads 5 entries. */
#define IsRegisterSaveFileOptionEnabled    RAM[0x0636]      /* IsSaveSlotActive[3], the menu's Register option: always 1. */
#define IsEliminateSaveFileOptionEnabled   RAM[0x0637]      /* IsSaveSlotActive[4], the menu's Eliminate option: always 1. */
#define SaveSlotNames                      (&RAM[0x0638])   /* [24] 3 slots x 8 characters: the slot names (tile codes, $24 = space). */
#define SaveSlotHearts                     (&RAM[0x0650])   /* [6] 3 slots x (HeartValues, HeartPartial) shown on the file menu. */

/* ---- Inventory: the items block ($657-$67E, $28 bytes, copied to and from the save file) ---- */
#define SelectedItemSlot                   RAM[0x0656]      /* Item slot on the B button: 0 boomerangs, 1-8 = InvItems+n, $F letter. */
#define InvItems                           (&RAM[0x0657])   /* [40] Base of the items block, indexed by item slot. InvItems+0 = sword. */
#define InvSword                           RAM[0x0657]      /* Sword: 0 none, 1 wooden, 2 white, 3 magic. Same byte as InvItems. */
#define InvBombs                           RAM[0x0658]      /* Bombs held, 0 to InvMaxBombs. A bomb pickup adds 4. */
#define InvArrow                           RAM[0x0659]      /* Arrows: 0 none, 1 wooden (damage $20), 2 silver (damage $40). */
#define InvBow                             RAM[0x065A]      /* Bow: 0 or 1. Without it the submenu skips the arrow slot and Arrow_Wield */
#define InvCandle                          RAM[0x065B]      /* Candle: 0 none, 1 blue (one fire per room), 2 red. */
#define InvFlute                           RAM[0x065C]      /* Flute: 0 or 1. The code reaches this byte only by index (InvItems, Y). */
#define InvFood                            RAM[0x065D]      /* Food: 0 or 1. Zeroed when the Grumble Goriya takes it. */
#define InvPotion                          RAM[0x065E]      /* Potion doses 0-2. Blue potion adds 1 (max 2), red sets 2; a use takes 1. */
#define InvRod                             RAM[0x065F]      /* Magic rod: 0 or 1. The code reaches this byte only by index. */
#define InvRaft                            RAM[0x0660]      /* Raft: 0 or 1. */
#define InvBook                            RAM[0x0661]      /* Magic book: 0 or 1. With it a magic shot that ends makes a fire. */
#define InvRing                            RAM[0x0662]      /* Ring: 0 none, 1 blue, 2 red. Damage to Link is halved once per grade. */
#define InvLadder                          RAM[0x0663]      /* Ladder: 0 or 1. */
#define InvMagicKey                        RAM[0x0664]      /* Magic key: 0 or 1. Opens locked doors without spending InvKeys. */
#define InvBracelet                        RAM[0x0665]      /* Power bracelet: 0 or 1. Needed to push a rock ($62), not a gravestone. */
#define InvLetter                          RAM[0x0666]      /* Letter: 0 none, 1 held, 2 shown to the cave person of type $74. */
#define InvCompass                         RAM[0x0667]      /* Compasses of levels 1-8: bit (level - 1). Reached only by index ($10). */
#define InvMap                             RAM[0x0668]      /* Maps of levels 1-8: bit (level - 1). Reached only by index (slot $11). */
#define InvCompass9                        RAM[0x0669]      /* Compass of level 9: bit 0. Reached only by index (slot $12). */
#define InvMap9                            RAM[0x066A]      /* Map of level 9: bit 0. Reached only by index (slot $13). */
#define InvFairy                           RAM[0x066B]      /* Slot $14 of the fairy item (id $23). Never written: a fairy only heals. */
#define InvClock                           RAM[0x066C]      /* Clock: 1 = monsters frozen, Link invincible. Zeroed by Link_ResetStateAndClock */
#define InvRupees                          RAM[0x066D]      /* Rupees, 0-$FF. Changes by 1 via InvRupeesToAdd / InvRupeesToSubtract. */
#define InvKeys                            RAM[0x066E]      /* Keys, 0-$FF. */
#define HeartValues                        RAM[0x066F]      /* High nibble = heart containers - 1; low nibble = full hearts. */
#define HeartPartial                       RAM[0x0670]      /* Partial heart fill: 0 empty, $01-$7F drawn half, $80-$FF drawn full. */
#define InvTriforce                        RAM[0x0671]      /* Triforce pieces: bit (level - 1) for levels 1-8; $FF = all eight. */
#define InvPowerTriforce                   RAM[0x0672]      /* Slot $1B, Triforce of Power: 1 once its fanfare ends. Opens the shutters */
#define InvFiveRupees                      RAM[0x0673]      /* Slot $1C of the 5-rupee item (id $0F). Never written: 5 x Item_TakeOneRupee. */
#define InvBoomerang                       RAM[0x0674]      /* Wooden boomerang: 0 or 1. */
#define InvMagicBoomerang                  RAM[0x0675]      /* Magic boomerang: 0 or 1. Sets the throw's range limit to $FF, else $31. */
#define InvMagicShield                     RAM[0x0676]      /* Magic shield: 0 or 1. Zeroed when a Like-Like eats it. */
#define InvMaxBombs                        RAM[0x067C]      /* Bomb capacity: 8 in a new file, +4 per upgrade bought (100 rupees). */
#define InvRupeesToAdd                     RAM[0x067D]      /* Rupees still to be credited to InvRupees, 1 every second frame. */
#define InvRupeesToSubtract                RAM[0x067E]      /* Rupees still to be taken from InvRupees, 1 every second frame. */

/* ---- World flags (saved) ---- */
#define WorldFlags                         (&RAM[0x067F])   /* [384] One flag byte per room: $67F overworld, $6FF levels 1-6, $77F 7-9. */

/* ---- PPU and controller registers ---- */

/* ---- APU registers ---- */

/* ---- Save RAM: markers and save files ($6000-$652F) ---- */
#define SaveRamBegin                       RAM[0x6001]      /* $5A once save RAM is initialized (with SaveRamEnd = $A5). */
#define SaveFileAName0                     (&RAM[0x6002])   /* [8] File A, slot 0: name. (The SaveFileA* blocks are addressed through */
#define SaveFileAName1                     (&RAM[0x600A])   /* [8] File A, slot 1: name. */
#define SaveFileAName2                     (&RAM[0x6012])   /* [8] File A, slot 2: name. */
#define SaveFileAItems0                    (&RAM[0x601A])   /* [40] File A, slot 0: copy of the items block InvItems ($657-$67E). */
#define SaveFileAItems1                    (&RAM[0x6042])   /* [40] File A, slot 1: items block. */
#define SaveFileAItems2                    (&RAM[0x606A])   /* [40] File A, slot 2: items block. */
#define SaveFileAWorldFlags0               (&RAM[0x6092])   /* [384] File A, slot 0: copy of WorldFlags ($67F-$7FE). */
#define SaveFileAWorldFlags1               (&RAM[0x6212])   /* [384] File A, slot 1: world flags. */
#define SaveFileAWorldFlags2               (&RAM[0x6392])   /* [384] File A, slot 2: world flags. */
#define SaveFileASlotActive0               RAM[0x6512]      /* File A, slot 0: nonzero = slot registered (source of IsSaveSlotActive). */
#define SaveFileASlotActive1               RAM[0x6513]      /* File A, slot 1: slot registered. */
#define SaveFileASlotActive2               RAM[0x6514]      /* File A, slot 2: slot registered. */
#define SaveFileAUnused0                   RAM[0x6515]      /* File A, slot 0: a byte with no use (only zeroed, summed and copied). */
#define SaveFileAUnused1                   RAM[0x6516]      /* File A, slot 1: byte with no use. */
#define SaveFileAUnused2                   RAM[0x6517]      /* File A, slot 2: byte with no use. */
#define SaveFileADeaths0                   RAM[0x6518]      /* File A, slot 0: death count (source of DeathCounts). */
#define SaveFileADeaths1                   RAM[0x6519]      /* File A, slot 1: death count. */
#define SaveFileADeaths2                   RAM[0x651A]      /* File A, slot 2: death count. */
#define SaveFileAQuestNumber0              RAM[0x651B]      /* File A, slot 0: quest, 0 = Q1, 1 = Q2 (source of QuestNumbers). */
#define SaveFileAQuestNumber1              RAM[0x651C]      /* File A, slot 1: quest. */
#define SaveFileAQuestNumber2              RAM[0x651D]      /* File A, slot 2: quest. */
#define SaveFileOpenMarkers                (&RAM[0x651E])   /* [3] per slot: $5A while file A is whole; 0 during the B-to-A copy. */
#define SaveFileCloseMarkers               (&RAM[0x6521])   /* [3] per slot: $A5 while file A is whole; 0 during the B-to-A copy. */
#define SaveFileAChecksums                 (&RAM[0x6524])   /* [3] x 2 bytes: file A checksum per slot; a mismatch reformats the slot. */
#define IsSaveFileBCommitted               (&RAM[0x652A])   /* [3] per slot: $FF = file B fully copied to file A; 0 = copy pending. */

/* ---- Save RAM: play area, level block and level info (working copies, not saved game data) ---- */
#define PlayAreaTiles                      (&RAM[0x6530])   /* [704] Play area tile map: 32 columns x 22 rows, stored by column. */
#define LevelBlockAttrsA                   (&RAM[0x687E])   /* [128] Dungeon: bits 7-5 N door type, 4-2 S door type, 1-0 outer palette. */
#define LevelBlockAttrsB                   (&RAM[0x68FE])   /* [128] Dungeon: bits 7-5 W door type, 4-2 E door type, 1-0 inner palette. */
#define LevelBlockAttrsC                   (&RAM[0x697E])   /* [128] Bits 7-6 index into LevelInfo_FoeCounts, 5-0 monster list id. */
#define LevelBlockAttrsD                   (&RAM[0x69FE])   /* [128] Bit 7 = bit 6 of the monster list id. Dungeon: bit 6 push block, */
#define LevelBlockAttrsE                   (&RAM[0x6A7E])   /* [128] Dungeon: bit 7 dark room, 6-5 boss roar index, 4-0 room item id */
#define LevelBlockAttrsF                   (&RAM[0x6AFE])   /* [128] Bits 5-4 index into LevelInfo_ShortcutOrItemPosArray. */
#define LevelInfo_PalettesTransferBuf      (&RAM[0x6B7E])   /* [36] PPU transfer record with the level's palettes. */
#define LevelInfo_FoeCounts                (&RAM[0x6BA2])   /* [4] Monster counts selectable by attr C bits 7-6 (dungeons: 3, 5, 6, 8). */
#define LevelInfo_StartY                   RAM[0x6BA6]      /* Link's Y when the level is entered ($DD in dungeons, $8D overworld). */
#define LevelInfo_ShortcutOrItemPosArray   (&RAM[0x6BA7])   /* [4] Positions: high nibble X, low nibble Y (each * $10). */
#define LevelInfo_SubmenuMapRotation       RAM[0x6BAB]      /* Columns the submenu map is rotated to match the level's shape. */
#define LevelInfo_StatusBarMapXOffset      RAM[0x6BAC]      /* Pixels added to the status bar position marker's X. */
#define LevelInfo_StartRoomId              RAM[0x6BAD]      /* Room where Link starts the level. */
#define LevelInfo_TriforceRoomId           RAM[0x6BAE]      /* Room marked by the compass (Triforce marker on the status bar map). */
#define LevelInfo_WorldFlagsAddr           RAM[0x6BAF]      /* 2 bytes lo/hi: address of this level's 128 bytes in WorldFlags. */
#define LevelInfo_LevelNumber              RAM[0x6BB1]      /* Level number 1-9 for the "LEVEL-n" text; 0 = overworld. */
#define LevelInfo_CellarRoomIdArray        (&RAM[0x6BB2])   /* [10] Dungeon: room ids of the cellars, $FF-padded. */
#define LevelInfo_BossRoomId               RAM[0x6BBC]      /* Boss room; while its kills flag is not "all dead" rooms play the roar. */
#define LevelInfo_SubmenuMapMask           (&RAM[0x6BBD])   /* [16] per map column: bit set = a room exists in that row. */
#define LevelInfo_StatusBarMapTransferBuf  (&RAM[0x6BCD])   /* [45] PPU transfer record of the status bar map. */
#define LevelInfo_PaletteCycles            (&RAM[0x6BFA])   /* [96] Fade series: 8-byte palette halves, indexed through FadeCycle. */
#define LevelInfo_DeathPaletteSeries       (&RAM[0x6C5A])   /* [32] Fade series $60 (death): 4 steps of 8 bytes. */
#define SaveRamEnd                         RAM[0x7FFF]      /* $A5 once save RAM is initialized; see SaveRamBegin. */

/* ======== CommonVars.inc ======== */

/* ---- Thrower and shot links (Goriya and its boomerang, monster arrows) ---- */
#define ObjRefId                           (&RAM[0x042C])   /* per slot; slot of the partner object: thrower's shot or shot's thrower. */

/* ---- Captors (Wallmaster $27, Like-Like $17) ---- */
#define ObjCaptureTimer                    (&RAM[0x042C])   /* per slot; Wallmaster, Like-Like: 0 = Link free, nonzero = Link captured. */

/* ---- Gohma's eye (types $33, $34; set by the Gohma code in bank 4, read by the knockback code, bank 1) ---- */
#define Gohma_ObjEyeState                  (&RAM[0x046B])   /* per slot; Gohma: eye frame image 0-3; an arrow harms Gohma only at 3. */

/* ---- Items ---- */
#define ObjRoomItemId                      RAM[0x0098]      /* alias of ObjDir; with X = $13 (room item slot) it is RoomItemId ($AB). */
#define Item_ObjItemId                     (&RAM[0x00AC])   /* per slot; dropped item: item id; $FF = taken. Alias of ObjState. */
#define Item_ObjItemLifetime               (&RAM[0x03A8])   /* per slot; dropped or room item: life countdown. Alias of ObjPosFrac. */
#define Item_ObjMonsterType                (&RAM[0x0412])   /* per slot; object type of the monster that died here, for the drop. */

/* ---- Room bookkeeping ---- */
#define RoomKillCount                      RAM[0x034F]      /* scalar; monsters killed in the room since it was entered. */
#define StairsTargetY                      RAM[0x0412]      /* scalar; Y where Link's walk down or up stairs ends (modes $10 and 4). */

/* ======== ObjVars.inc ======== */

/* ---- Wanderers and shooters (Wanderer_Update; Goriya, Moblin, Lynel, Octorok, Stalfos) ---- */
#define Shooter_ObjWantsToShoot            (&RAM[0x0412])   /* per slot; walking shooters: 1 = may shoot now, 0 = may not. */
#define Shooter_ObjShotCounter             (&RAM[0x0437])   /* per slot; walking shooters: decremented once per shot made. Never read. */
#define Wanderer_ObjTurnRate               (&RAM[0x041F])   /* per slot; wanderers: turn rate $00-$FF given to Wanderer_Update. */
#define Wanderer_ObjTurnTimer              (&RAM[0x0478])   /* per slot; wanderers: frames until a perpendicular turn is allowed. */

/* ---- Remaining distance (Pols Voice, Blue Wizzrobe, Ganon) ---- */
#define ObjRemDistance                     (&RAM[0x0394])   /* per slot; pixels left to move. Alias of ObjGridOffset. */

/* ---- Dungeon push block (type $68) ---- */
#define PushBlock_ObjPushTimer             (&RAM[0x0412])   /* per slot; push block: frames Link has pushed it; it moves at $10. */

/* ---- Orbiting objects (Patra's children, pond fairy hearts; Obj_MoveAlongOrbit) ---- */
#define ObjAngleFrac                       (&RAM[0x0380])   /* per slot; orbiters: orbit angle fraction (low byte). */
#define ObjAngleWhole                      (&RAM[0x0394])   /* per slot; orbiters: angle $00-$1F (32 steps a circle), a direction. */
#define ObjOrbitFracX                      (&RAM[0x0412])   /* per slot; orbiters: X position fraction (Obj_MoveAlongOrbit). */
#define ObjOrbitFracY                      (&RAM[0x041F])   /* per slot; orbiters: Y position fraction (Obj_MoveAlongOrbit). */

/* ---- Monster shots (MonsterShot_Bounce, MonsterShot_CheckLinkCollision) ---- */
#define MonsterShot_ObjBounceDir           (&RAM[0x0380])   /* per slot; monster shot: Link's facing direction when it hit his shield. */
#define MonsterShot_ObjBounceDist          (&RAM[0x0394])   /* per slot; monster shot: pixels bounced, +2 per frame; destroyed at $20. */

/* ---- Rock and gravestone (tile object types $62, $65) ---- */
#define Rock_ObjRoomId                     (&RAM[0x0412])   /* per slot; pushed rock or gravestone: RoomId when the push began. */

/* ---- Fireball (types $55, $56; Fireball_Update) ---- */
#define Fireball_ObjDirToTargetX           (&RAM[0x0412])   /* per slot; fireball: horizontal direction toward Link when fired. */
#define Fireball_ObjQSpeedX                (&RAM[0x041F])   /* per slot; fireball: horizontal q-speed from Fireball_QSpeedsX ($10-$70). */
#define Fireball_ObjDirToTargetY           (&RAM[0x0437])   /* per slot; fireball: vertical direction toward Link when fired. */
#define Fireball_ObjQSpeedY                (&RAM[0x0444])   /* per slot; fireball: vertical q-speed from Fireball_QSpeedsY ($00-$70). */
#define Fireball_ObjPosFracX               (&RAM[0x0451])   /* per slot; fireball: X position fraction. */
#define Fireball_ObjPosFracY               (&RAM[0x045E])   /* per slot; fireball: Y position fraction. */

/* ---- Aquamentus (type $3D) ---- */
#define Aquamentus_ObjFireballOffset       RAM[0x0478]      /* per fireball slot; Y step of an Aquamentus fireball: 0, 1 or $FF. */

/* ---- Flyers (Keese, Peahat, flying Ghini, Moldorm, Patra, Gleeok head, item fairy; Flyer_Move) ---- */
#define Flyer_ObjPosFrac                   (&RAM[0x0412])   /* per slot; flyer: position fraction; 1 pixel is moved on each carry. */
#define Flyer_ObjSpeed                     (&RAM[0x041F])   /* per slot; flyer: speed in 1/256 pixel per frame (bits 5-7 count). */
#define Flyer_ObjTurns                     (&RAM[0x042C])   /* per slot; flyer: turn counter of the chase or wander state. */
#define Flyer_ObjDistTraveled              (&RAM[0x0437])   /* per slot; flyer: pixels moved (wraps at $100). */
#define Flyer_ObjFlyingState               (&RAM[0x0444])   /* per slot; flyer: flight state, index into the type's flight table. */
#define Flyer_ObjOffsetX                   (&RAM[0x046B])   /* per slot; flyer: signed pixels moved horizontally since last zeroed. */
#define Flyer_ObjOffsetY                   (&RAM[0x0478])   /* per slot; flyer: signed pixels moved vertically since last zeroed. */

/* ---- Jumpers (Tektite, Boulder) ---- */
#define Jumper_ObjSpeedWholeY              (&RAM[0x0412])   /* per slot; jumper: vertical speed, pixels per frame, signed (up < 0). */
#define Jumper_ObjSpeedFracY               (&RAM[0x041F])   /* per slot; jumper: vertical speed fraction (1/256 pixel per frame). */
#define Jumper_ObjTargetY                  (&RAM[0x0444])   /* per slot; jumper: Y where the jump ends. */
#define Jumper_ObjReversalCount            (&RAM[0x0451])   /* per slot; jumper: consecutive frames the room boundary reversed it. */

/* ---- Statues (dungeon statue fireballs) ---- */
#define Statue_FireballTimers              (&RAM[0x04E8])   /* [4] by fireball number in the statue pattern (not by slot): countdown. */

/* ---- Wallmaster (type $27) ---- */
#define Wallmaster_ObjStep                 (&RAM[0x0412])   /* per slot; Wallmaster: index of its step in Wallmaster_StepsLeft. */
#define Wallmaster_ObjTilesCrossed         (&RAM[0x041F])   /* per slot; Wallmaster: squares ($10 pixels) crossed; the trip ends at 7. */

/* ---- Moldorm (type $41; two worms of 5 segments, heads in slots 5 and $A) ---- */
#define Moldorm_ObjOldDir                  (&RAM[0x0380])   /* per slot; Moldorm: the segment's previous direction. */
#define Moldorm_ObjBounceDir               (&RAM[0x03BC])   /* per slot; Moldorm head: direction to take at the next turn, 0 = none. */

/* ---- Digdogger (types $38, $39; child $18) ---- */
#define Digdogger_ObjSpeedFrac             (&RAM[0x041F])   /* per slot; Digdogger: speed low byte (1/256 pixel per frame); starts $3F. */
#define Digdogger_ObjPosFrac               (&RAM[0x0412])   /* per slot; Digdogger: position fraction. */
#define Digdogger_ObjSpeedWhole            (&RAM[0x042C])   /* per slot; Digdogger: speed high byte (pixels per frame). */
#define Digdogger_ObjTargetSpeedFrac       (&RAM[0x0437])   /* per slot; Digdogger: target speed low byte. */
#define Digdogger_ObjTargetSpeedWhole      (&RAM[0x0444])   /* per slot; Digdogger: target speed high byte. */
#define Digdogger_ObjSpeedFlag             (&RAM[0x045E])   /* per slot; Digdogger: 0 = speeding up, 1 = slowing down. */
#define Digdogger_ObjIsChild               (&RAM[0x046B])   /* per slot; Digdogger: 1 = small (child), 0 = big. */
#define Digdogger_ObjCurPart               (&RAM[0x0478])   /* per slot; big Digdogger: corner 0-3 being tested in the collision loop. */

/* ---- Dodongo (types $31, $32) ---- */
#define Dodongo_ObjBloatedSubstate         (&RAM[0x042C])   /* per slot; Dodongo in state 1 (bloated): substate 0-4. */
#define Dodongo_ObjBombHits                (&RAM[0x0437])   /* per slot; Dodongo: bombs swallowed; the second one kills it. */
#define Dodongo_ObjBloatedTimer            (&RAM[0x045E])   /* per slot; Dodongo: frames left in the bloated wait substate. */

/* ---- Pols Voice (type $16) ---- */
#define PolsVoice_ObjSpeedWhole            (&RAM[0x0412])   /* per slot; Pols Voice: jump speed, pixels per moving frame (up < 0). */
#define PolsVoice_ObjLastTile              (&RAM[0x041F])   /* per slot; Pols Voice: tile under it at the last walkability test. */
#define PolsVoice_ObjTargetY               (&RAM[0x042C])   /* per slot; Pols Voice: Y where the jump ends. */
#define PolsVoice_ObjSpeedFrac             (&RAM[0x0444])   /* per slot; Pols Voice: jump speed fraction; +$38 per moving frame. */

/* ---- Wizzrobe (blue $23, red $24) ---- */
#define Wizzrobe_ObjLastTile               (&RAM[0x041F])   /* per slot; Wizzrobe: tile found by its last collision test. */
#define Wizzrobe_ObjBlueTurnCounter        (&RAM[0x0412])   /* per slot; Blue Wizzrobe: step counter that times its turns. */
#define Wizzrobe_ObjRedFadeCounter         (&RAM[0x0394])   /* per slot; Red Wizzrobe: +1 per frame while fading; bit 0 = skip drawing. */
#define Wizzrobe_ObjRedAnimCounter         (&RAM[0x0412])   /* per slot; Red Wizzrobe: +1 per frame; bit 2 selects the frame image. */

/* ---- Manhandla (type $3C; hands in slots 1-4, base in slot 5) ---- */
#define Manhandla_ObjPosFrac               (&RAM[0x0412])   /* per slot; Manhandla: position fraction. */
#define Manhandla_ObjSpeedFrac             (&RAM[0x041F])   /* per slot; Manhandla: speed low byte (1/256 pixel per frame); starts $80. */
#define Manhandla_ObjSpeedWhole            (&RAM[0x042C])   /* per slot; Manhandla: speed high byte (pixels per frame). */
#define Manhandla_ObjPrevFrame             (&RAM[0x0437])   /* per slot; Manhandla hand: Manhandla_ObjFrame at its last change. */
#define Manhandla_ObjFrameAccum            (&RAM[0x0451])   /* per slot; Manhandla: animation accumulator; bit 4 = animation frame. */
#define Manhandla_ObjFrame                 (&RAM[0x0478])   /* per slot; Manhandla: frame image and sprite attributes. */
#define Manhandla_SegmentJustDied          RAM[0x0383]      /* scalar; Manhandla: nonzero = a hand died; the base then speeds up. */
#define Manhandla_BounceDir                RAM[0x0385]      /* scalar; Manhandla: direction the base gives all segments, 0 = none. */
#define Manhandla_BaseDirBeforeMove        RAM[0x0384]      /* scalar; Manhandla: the base's ObjDir before it moved this frame. */

/* ---- Gohma (types $33, $34) ---- */
#define Gohma_ObjShootTimer                (&RAM[0x0380])   /* per slot; Gohma: frames until the next fireball; reload $41. */
#define Gohma_ObjDistTraveled              (&RAM[0x0412])   /* per slot; Gohma: pixels moved in this sprint; reverses at $20. */
#define Gohma_ObjPosFrac                   (&RAM[0x041F])   /* per slot; Gohma: position fraction; +$80 per frame, 1 pixel per carry. */
#define Gohma_ObjNextOpenEyeCounter        (&RAM[0x042C])   /* per slot; Gohma: countdown to the next eye opening. */
#define Gohma_ObjEyeOpenTimer              (&RAM[0x0444])   /* per slot; Gohma: frames the eye stays open ($80 at opening); 0 = closed. */
#define Gohma_ObjGoStraight                (&RAM[0x0451])   /* per slot; Gohma: 0 = pick a new direction now, nonzero = keep going. */
#define Gohma_ObjSprints                   (&RAM[0x045E])   /* per slot; Gohma: number of $20-pixel sprints completed. */
#define Gohma_ObjEyeAnimCounter            (&RAM[0x0478])   /* per slot; Gohma: frames since the closed eye changed image; wraps at 8. */

/* ---- Lanmola (types $3A, $3B) ---- */
#define Lanmola_Speed                      RAM[0x04E6]      /* scalar; Lanmola: pixels per frame, object type - $39 (1 or 2). */
#define Lanmola_Type                       RAM[0x04E7]      /* scalar; Lanmola: object type of the room's Lanmola ($3A or $3B). */

/* ---- Patra (types $47, $48) ---- */
#define Patra_ObjManeuverIndex             (&RAM[0x045E])   /* per slot; Patra: 0 or 1, the children's orbit pattern. */

/* ---- Ganon (type $3E) ---- */
#define Ganon_ObjDyingCount                (&RAM[0x042C])   /* per slot; Ganon: 0 = fighting; nonzero = dying, +1 per frame up to $FF. */
#define Ganon_ScenePhase                   RAM[0x0445]      /* scalar; Ganon's room: 0 Triforce lifted in dark, 1 in light, 2 fight. */
#define Ganon_ObjAnimationFrame            (&RAM[0x046B])   /* per slot; Ganon: body animation frame 0-5; +1 per frame while moving. */
#define Ganon_ObjCloudDist                 (&RAM[0x0478])   /* per slot; Ganon: pixel distance of the 8 burst clouds from his position. */

/* ---- Gleeok (types $42-$45): stored neck data, 6 bytes per neck, index = segment 0-5 ---- */
#define Gleeok_NeckXs0                     (&RAM[0x0438])   /* [6] Gleeok neck 0: X of segments 0-5 (all start at $7C). */
#define Gleeok_NeckXs1                     (&RAM[0x0452])   /* [6] Gleeok neck 1: X of segments 0-5. */
#define Gleeok_NeckXs2                     (&RAM[0x046C])   /* [6] Gleeok neck 2: X of segments 0-5. */
#define Gleeok_NeckXs3                     (&RAM[0x0395])   /* [6] Gleeok neck 3: X of segments 0-5. */
#define Gleeok_NeckYs0                     (&RAM[0x0445])   /* [6] Gleeok neck 0: Y of segments 0-5 (start values Gleeok_SegmentStartYs). */
#define Gleeok_NeckYs1                     (&RAM[0x045F])   /* [6] Gleeok neck 1: Y of segments 0-5. */
#define Gleeok_NeckYs2                     (&RAM[0x0479])   /* [6] Gleeok neck 2: Y of segments 0-5. */
#define Gleeok_NeckYs3                     (&RAM[0x03BD])   /* [6] Gleeok neck 3: Y of segments 0-5. */
#define Gleeok_HeadInfo0                   (&RAM[0x0420])   /* [6] Gleeok neck 0: head movement block (fields: GleeokHead_* offsets). */
#define Gleeok_HeadInfo1                   (&RAM[0x042D])   /* [6] Gleeok neck 1: head movement block. */
#define Gleeok_HeadInfo2                   (&RAM[0x0381])   /* [6] Gleeok neck 2: head movement block. */
#define Gleeok_HeadInfo3                   (&RAM[0x03A9])   /* [6] Gleeok neck 3: head movement block. */

/* ---- Gleeok: working copy of the current neck's head movement block (Gleeok_MoveHead) ---- */
#define Gleeok_CurHeadInfo                 (&RAM[0x0413])   /* [6] Gleeok: head movement block of the neck being updated. */
#define Gleeok_CurHeadDirCounterH          RAM[0x0413]      /* scalar; Gleeok head: horizontal counter; at $C it resets and X flips. */
#define Gleeok_CurHeadDirCounterV          RAM[0x0414]      /* scalar; Gleeok head: vertical counter; at 6 it resets and Y flips. */
#define Gleeok_CurHeadSpeedFlagX           RAM[0x0415]      /* scalar; Gleeok head: X step: 0 = +1 pixel per move, nonzero = -1. */
#define Gleeok_CurHeadSpeedFlagY           RAM[0x0416]      /* scalar; Gleeok head: Y step: 0 = +1 pixel per move, nonzero = -1. */
#define Gleeok_CurHeadDirChangeCounter     RAM[0x0417]      /* scalar; Gleeok head: moves counted; wraps at 4. */
#define Gleeok_CurHeadDelay                RAM[0x0418]      /* scalar; Gleeok head: moves to wait before the head starts moving. */
#define Gleeok_WrithingCounter             RAM[0x0510]      /* scalar; Gleeok body: fast animation steps left after a hit (set to 6). */

/* ---- Gleeok head movement block: field offsets (constants, not addresses) ---- */

/* ======== CaveVars.inc ======== */

/* ---- Person textbox ---- */
#define PersonTextSelector                 RAM[0x0415]      /* scalar; offset of the person's text address in Person_TextAddrs. */
#define PersonTextIndex                    RAM[0x0416]      /* scalar; index of the next character of the person's text. */
#define PersonTextVramLo                   RAM[0x045F]      /* scalar; low byte of the nametable address of the next character. */

/* ---- Cave wares and flags ---- */
#define CaveFlags                          RAM[0x0413]      /* scalar; cave behaviour bits, built by Cave_Init. */
#define CaveItemIds                        (&RAM[0x0422])   /* [3] cave wares, left to right: item id in bits 0-5 ($3F = none). */
#define CavePrices                         (&RAM[0x0430])   /* [3] price or rupee amount of each ware, from LevelBlockAttrsE+60. */
#define CaveChosenIndex                    RAM[0x0438]      /* scalar; index 0-2 of the ware Link picked up. */
#define MoneyGameAmounts                   (&RAM[0x0448])   /* [3] money game: rupee amount behind each of the three rupees. */
#define MoneyGameOrder                     (&RAM[0x046C])   /* [3] money game: index 0-2 into MoneyGameBaseAmounts for each rupee. */
#define MoneyGameBaseAmounts               (&RAM[0x046F])   /* [3] money game: the amounts before they are arranged. */

/* ---- Ware drawing (Cave_DrawWares) ---- */
#define CaveDrawWareIndex                  RAM[0x0421]      /* scalar; index 2 down to 0 of the ware being drawn. */

/* ---- Price list formatting (Cave_WritePriceListWithChar) ---- */
#define CaveCurPriceIndex                  RAM[0x042E]      /* scalar; index 0-2 of the price being formatted. */
#define CaveCurPriceOffset                 RAM[0x042F]      /* scalar; offset of that price's text in the transfer record; +4 each. */

/* ======== BeginEndVars.inc ======== */

/* ---- Mode 0: title screen and story demo ---- */
#define TriforceGlowTimer                  RAM[0x0412]      /* scalar; title: frames until the Triforce's next glow colour. */
#define IsWaterfallInitialized             RAM[0x041F]      /* scalar; title: 0 until the waterfall wave Ys have been set. */
#define TitleWaveYs                        (&RAM[0x0420])   /* [6] title: Y of the waterfall wave sprites. */
#define DemoPhase                          RAM[0x042C]      /* scalar; mode 0: 0 = title screen, 1 = story scroll and item parade. */
#define DemoPhase0Subphase1Cycle           RAM[0x0437]      /* scalar; title: step 0-$E of the palette fade; at $E DemoPhase advances. */
#define DemoItemIds                        (&RAM[0x0444])   /* per object slot; item parade: item id shown; $23 = fairy. */

/* ---- Mode $E: register a name ---- */
#define CharBoardIndex                     RAM[0x041F]      /* scalar; index $00-$2B of the highlighted character in ModeERegister_CharMap. */
#define IsNameFieldInitialized             RAM[0x0420]      /* scalar; 0 until the name field of the chosen save slot is set up. */
#define NameCharOffset                     RAM[0x0421]      /* scalar; offset in SaveSlotNames of the name character the cursor is on. */
#define NameInputCharBuf                   (&RAM[0x0422])   /* [3] transfer record header for the next name character. */

/* ---- Mode $E: leaving through "End" (ModeERegister_Update copies the three names to the save files) ---- */
#define SaveSlotNameOffset                 RAM[0x0423]      /* scalar; offset in SaveSlotNames of the next name character to copy. */
#define SaveFileNameOffset                 RAM[0x0425]      /* scalar; offset 0-7 of that character within the save file's name. */
#define IsFileBReadyToSave                 RAM[0x0426]      /* scalar; 1 = the slot being copied is newly registered: a character */

/* ---- Mode $13: ending ---- */
#define EndingPeaceLongTimer               RAM[0x004D]      /* scalar; ending: long timer for the "peace returns" text submode. */
#define PeaceCharDelayCounter              RAM[0x0412]      /* scalar; ending: +1 per frame; a character is written at (n AND 7) = 4. */
#define PeaceCharIndex                     RAM[0x0413]      /* scalar; ending: index of the next character in Ending_PeaceText ($FF = end). */
#define TextboxCharIndex                   RAM[0x0416]      /* scalar; ending: index of the next character of Ending_ThanksText. */
#define TextboxCharVramLo                  RAM[0x045F]      /* scalar; ending: low byte of the nametable address of the next character. */

/* ======== Hardware registers (Variables.inc): hw_write(PpuAddr, v), hw_read(Ctrl1) ======== */
enum HwReg {
    PpuControl       = 0x2000,  /* PPU control register (write). */
    PpuMask          = 0x2001,  /* PPU mask register (write). */
    PpuStatus        = 0x2002,  /* PPU status register (read; reading resets the address latch). */
    OamAddr          = 0x2003,  /* OAM address (write). */
    OamData          = 0x2004,  /* OAM data. Not used by the code. */
    PpuScroll        = 0x2005,  /* PPU scroll (two writes: X, Y). */
    PpuAddr          = 0x2006,  /* PPU VRAM address (two writes: high, low). */
    PpuData          = 0x2007,  /* PPU VRAM data. */
    SpriteDma        = 0x4014,  /* OAM DMA: page number of the sprite buffer to copy. */
    Ctrl1            = 0x4016,  /* Controller strobe (write) and controller 1 data (read). */
    Ctrl2FrameCtr    = 0x4017,  /* Controller 2 data (read); APU frame counter (write). */
    Sq0Duty          = 0x4000,  /* Square 0: duty, envelope, volume. */
    Sq0Sweep         = 0x4001,  /* Square 0: sweep. */
    Sq0Timer         = 0x4002,  /* Square 0: period low byte. */
    Sq0Length        = 0x4003,  /* Square 0: length counter, period high bits. */
    Sq1Duty          = 0x4004,  /* Square 1: duty, envelope, volume. */
    Sq1Sweep         = 0x4005,  /* Square 1: sweep. */
    Sq1Timer         = 0x4006,  /* Square 1: period low byte. */
    Sq1Length        = 0x4007,  /* Square 1: length counter, period high bits. */
    TrgLinear        = 0x4008,  /* Triangle: linear counter. */
    TrgTimer         = 0x400A,  /* Triangle: period low byte. */
    TrgLength        = 0x400B,  /* Triangle: length counter, period high bits. */
    NoiseVolume      = 0x400C,  /* Noise: envelope, volume. */
    NoisePeriod      = 0x400E,  /* Noise: mode and period. */
    NoiseLength      = 0x400F,  /* Noise: length counter. */
    DmcFreq          = 0x4010,  /* DMC: flags and rate. */
    DmcCounter       = 0x4011,  /* DMC: output level. */
    DmcAddress       = 0x4012,  /* DMC: sample address. */
    DmcLength        = 0x4013,  /* DMC: sample length. */
    ApuStatus        = 0x4015,  /* APU channel enables. */
};

#endif
