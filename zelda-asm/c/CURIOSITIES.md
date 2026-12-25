# Zelda 1 curiosities: quirks, bugs and oddities proven in code

Quirks, bugs, dead code and oddities in *The Legend of Zelda* (NES, PRG0 / revision 0), each read from the
code and then tried in real play. Entries are numbered C1-C213 and grouped by subject. For one trick taken
apart step by step in the same way, see [RAFT-SKIP.md](RAFT-SKIP.md), the worked example.

**How entries are verified.**
- *From the code.* Each finding was read from the pseudo-C in this folder and the annotated assembly in
  [`../src/`](../asm/), following callees across banks. Every routine named links to its assembly and, where
  this folder has its C, to the C: `` `Name` [[asm] · [c]] ``. Every quoted C block sits
  directly under the link of the routine it comes from and is copied from that routine as written; a
  `/* ... */` line marks lines left out. Where an entry is about the bytes themselves, the quote is assembly.
  `tools/asm.py check` verifies that every link resolves and that every quoted C block matches the C (see
  [README.md](README.md), "What is proven", for how a C file is proven against its assembly).
- *Against the assembly.* The claims were then checked against the assembly, line by line, and what held up
  was added to [enemies.md](../docs/enemies.md), [items.md](../docs/items.md), [mechanics.md](../docs/mechanics.md) and
  [docs/](../docs/). Where an entry once said more than the assembly supports, it has been corrected to
  match those documents.
- *In real play.* Each finding that a player could meet was then redone in real play: from real room entries or
  moments cut from real games, then controller input only (at most keeping Link alive, or giving him an item a
  player could have chosen). Several findings had first been shown from prepared states (Link placed, keys set
  to 0, monsters removed, kill counts set), which shows what the code does but not that a player can reach it;
  those were redone, and corrected where play disagreed.
- *Not yet checked this way:* C28, C30-C33, C51, C60-C61, C74-C76, C90, C94, C111, C120, C130, C136, C143,
  C155, C157, C159-C160, C163-C165, C167, C172, C178, C180, C182, C184, C188, C190, C193-C194, C197-C198 and
  C203 were not part of these two checks; their **Possible in real play?** lines say what ordinary play does, from
  the code, and were not redone separately. The dead-code entries need no play.

**"Possible in real play?"** Every entry except the dead code has this line. It says whether a player can make
the finding happen on an unmodified game by ordinary means:
- *in play*: yes, with the measured rate or condition;
- *partly in play*: which part can, and what blocks the rest;
- *not in play*: it needs a state the game can't produce;
- *not redone from play*: why, and what would settle it.

An "In play:" note follows where real play corrected the claim itself, and a **Real-play replay** line says
where the play was recorded as an input replay (the recordings are not part of this folder). Elsewhere
"[inferred]" marks a judgement not seen in play, and "Observed in play" cites a behaviour recorded in the
documents. The next section sums up what can't happen.

**How to read an entry.** Each entry gives: what happens, why in the code (routines, quotes), how a player
would see it, interest, whether it is probably already known, whether it is possible in real play, and
confidence. Some findings were written up more than once, independently; the fullest write-up comes first and
the others follow under "Second write-up", with their own details kept and duplicate code quotes dropped.

**Stars** rate interest, not certainty:
- ★★★: surprising, visible or provable, often new;
- ★★: solid, worth a mention;
- ★: trivia or background proof.

Where an entry has more than one write-up, the heading shows the highest rating any of them gave.

**"Probably known?"** is a guess at whether the finding is already familiar to players, speedrunners or ROM
hackers ("common", "niche", "likely new"). It is a judgement, not a survey.

**Notation.** `9x42` = level 9 room $42, `ox1f` = overworld room $1F; Q1/Q2 = first/second quest. Positions
are hex pixels; "frames" are 60 Hz NTSC frames. A q-speed of $40 is one pixel per frame. Monster HP and weapon
damage are in sixteenths of a heart or "wooden-sword hits" ($10 = one hit) as each entry states.

**Other sections.** "Common claims, checked against the code" takes things players say and checks them;
"Top picks" lists every ★★★ entry; "Worth checking in play" lists what real play has not redone yet;
"Open questions" lists where write-ups disagree or overlap.

---

## Can't happen in real play

This section sums up the **Possible in real play?** lines (defined above). Dead-code entries (C66-C68, C70,
C92, C135, C205-C212) are left out.

- **Whole entries that can't happen:** none found. Every other entry can be produced in ordinary play, at least
  in part.
- **Unclear:** none left. C175 (the keyless pass) is in play, with 0 keys only (9x50 shutter, 9x26 bombed wall);
  C203 (lag frames) is in play: 6,709 lag frames in play mode in 50 real games.
- **Not redone from play:** C103 (a fairy drop beside Keese: the 16th-kill fairy in a Keese room failed in 127
  tries); C171's clock case (the whirlwind missing a Link who holds the clock); C176's false walls (second
  quest only); C185's odds (an RNG result checked against the game's memory during play, with no single game
  to watch). Smaller parts not yet redone are listed under "Worth checking in play".
- **Parts of entries that can't happen** (the rest of each entry can):
  - C8: the 14 free arrows on the overworld (and 7 in a cave): a debt only arises from a purchase inside a shop,
    so in play the free window is about (price − 63) × 2 frames in the shop, none at prices of 63 or less.
  - C42: Ganon's touch through the clock (no clock reaches 9x42; the entry says so).
  - C100: the clock freezing Boulders (Boulder screens hold nothing that can drop a clock, and a clock ends at
    every room change).
  - C112: the facing-up camp under Ganon off the grid columns X $30/$38/$40 and $B0/$B8/$C0.
  - C114: a silent chain started by a first hit on a fireball frame (L = 0).
  - C121: the sideways spot 9-10 px below the head (facing left or right Link always stands on a grid row).
  - C123: the clock straightening Aquamentus's fan, the fan bending other shooters' fireballs, and the slot-0
    write (1x35 and 7x2a hold Aquamentus alone, with no shooting statues and nothing that drops a clock).
  - C138: Gohma ignoring the clock (each Q1 Gohma room holds Gohma alone, and bosses never drop a clock).
  - C140: the Lanmola head-search freeze (no room lets a head reach such a square; the entry says so).
  - C156: the last-entrance branch (the overworld always has `LevelEntranceRoomId` = $FF, so Link always comes
    out at ox77's cave mouth).
  - C160: the sprite-0 hang (sprite 0 always lands on the status bar's opaque pixels).
  - C171: the whirlwind missing a Link held by a Like-Like (Like-Likes live only in dungeons, the whirlwind only
    outdoors).
  - C174: the side door's missing Y test (no reachable spot shows it).
  - C179: the up and down pushes in 7x0d (Link cannot stand above or below the block; only W and E pushes).
  - C181: the unchecked far side misfiring (every shipped key door faces a key door, every bomb wall a bomb wall).
- **Reachable, but only with care:** C2 (two 4-frame windows), C16 and C111 (a room full enough to use every
  slot), C54 (exactly 15 clean kills from other screens on arrival, ghosts woken from the side), C87 (five Zols
  split with no Gel killed, wooden sword).

---

## Common claims, checked against the code

### "Goriya dead code"

**The claim.** The Goriya carries dead code.

**What the code says.** It does, in four separate places, and the main one is not Goriya-only:
1. Every grid point the Goriya asks "is Link's state $FF?" and, if so, skips aiming and throws. No code ever
   gives Link state $FF, so the branch never runs. It looks like a leftover "Link is gone, stop tracking him"
   switch. The same impossible test sits in the shared wanderer AI used by Octoroks, Moblins, Stalfos, Zols,
   Vires, Like-Likes and others (C67).
2. An unreferenced routine, `Unused_Wanderer_SetTurnRateByType` [[asm](../asm/bank4/walker-wanderer-common.asm#L199) · [c](bank4/walker-wanderer-common.c#L161)], gives blue Goriyas a wander turn rate of $70 and
   everything else $A0, and refuses to move a monster with state bit 7 set, which is exactly the Goriya's
   "waiting for my boomerang" flag. It reads like a fossil of an older Goriya that wandered like a Moblin
   (C66). That reading is an inference; that the code is dead is not.
3. The throw sets a random 0-63-frame cool-down that the catch always overwrites (48, 80 or 112 frames), so it
   can never matter (C70).
4. The "skip the wait for Armos" test reads the type of the *next* object slot, an off-by-one that is harmless
   only because Armos and Goriyas never share a room (C68).

Related dead code in other monsters: Pols Voice opens with a branch to the next
instruction (C92); the Moblin arrow has a "wait for the archer to die" mode nothing triggers (C210); and
the general roundups (C206, C212).

### Blue vs Red Goriya throws, and the same pattern in Octoroks, Moblins, Lynels and Stalfos

**The claim.** Blue Goriyas throw differently from red ones, and other shooters may split the same way.

**What the code says.** True, and it is the same design in every shooter: blue ones fire on a
timer at the moment they turn, red ones roll dice.
- **Goriyas** (C63). Both colours only consider throwing while "facing you", which they decide at every grid
  point: within 81 px on the longer axis they turn to face you, with no randomness (C69). A blue Goriya then
  throws the instant its cool-down is zero, i.e. right as it turns. A red one also needs its random byte to be
  exactly $23 or $77 on that frame: 2 chances in 256 per frame, about 22% per 32-frame square. The cool-down
  after each catch is 48, 80 or 112 frames (19% / 25% / 56%).
- **Octoroks, Moblins, Lynels, Q2 Stalfos** (C71). One shared routine. The blue Moblin, blue Lynel and both
  blue Octoroks check their "wants to shoot" flag every frame, so they fire right at the turn. The red ones
  (and the Q2 Stalfos) check only on frames where their random byte is $F8 or more (8 in 256), for the 32
  frames after a turn (16 for fast Octoroks): they fire after about 64% of turns (40% for fast ones), from a
  random point along the next square. The rule for reds is 8/256, not the Goriya's 2/256.
- Side effects of the same code: a red fast Octorok creeps at 0.75 px/f until its first lucky roll, because
  its real speed is set only inside the shooting routine (C75); hitting any shooter during its 48-frame stop
  cancels the shot (C72); Lynels use the Goriya's lock-on, not the wanderer AI (C69).
- Red Goriyas in neighbouring object slots see the same random byte 8 frames apart, so their throws can ripple
  1-2-3 (C202).
- Kill a Goriya while its boomerang is out and the room permanently loses one of its four monster-shot slots
  until you leave (C64); hit one while its boomerang is out and it does not recoil until it catches it
  (C65).

### The magic rod's hit bugs

**The claim.** Magic rod hits are applied wrongly.

**What the code says.** Several separate faults, all from the rod sharing the sword's swing code but not its
rules:
- **The invisible wind-up hits** (C34, three write-ups). For frames 0-3 the weapon sits over Link's head and
  is not drawn. The sword's collision only accepts the extended state; the rod's accepts every state. So the rod
  hits a box about one tile above Link before it appears. Facing down, that is directly *behind* him; facing
  sideways, above and slightly behind. The monster is then knocked the way Link faces, through him. The rod is
  live on 15 frames of its swing against the sword's 8.
- **Double hits.** Press A and B together and the sword and the rod swing in the same place, both hitting:
  magic sword + rod = 6 wooden-sword hits per swing (C35). At point blank, on frame 12 the rod's magic shot
  is created while the rod is still out and both hit in one frame (C36); the "already flashing" check runs
  only before the first weapon of the frame (C41).
- **The book makes it worse.** With the Book of Magic, the shot's fire overwrites the monster's middle X with
  $F0 mid-pass, so every weapon tested after it that frame misses (C36), and the book can yank a moving
  candle fire across the room (C37).
- **The shot deletes your sword beam**, because they share one slot (C38).
- **Who ignores the rod.** Darknuts refuse the shot but take the swing as a sword-class hit, and their shield
  can be beaten by the wind-up (C78). Ganon never tests the rod at all (C117), nor does a stunned Dodongo
  (C126). For Wizzrobes the entries disagree: one says the swing hits them, two say it is never tested
  (C39 vs C85; see "Open questions").
- The rod's swing also picks up drops, including in the invisible wind-up (C15).

### Ganon: the invisible-phase spots, the hit rhythm and the stunlock

**The claim.** Ganon reappears at certain spots, and there is a hit rhythm that can stunlock him.

**What the code says.**
- **The spots** (C112). A sword hit makes him visible and frozen for 64 frames. On the last of them he is
  moved to Y $A0 and X $30 (bottom-left) or X $B0 (bottom-right): left if that frame's counter is even, right
  if odd. Then he goes invisible again from exactly there. So a hit on an even frame sends him right, odd left.
- **After a missed silver arrow he always comes back bottom-right** (C113): the brown phase counts down only
  on odd frames, so it always ends on an odd frame.
- **The rhythm** (C114). He fires only while invisible, on frames where the frame counter is a multiple of 64.
  A hit freezes him for exactly 64 frames, so he reappears at the same point of his fireball cycle, having
  skipped one fireball. Hit him just after a fireball and keep re-hitting as he reappears: he never fires, as
  long as your first hit comes at least 1 frame after a fireball and its lateness plus every re-hit's delay is at
  most 64 frames in total (4 hits with the magic sword, 8 white, 15 wooden).
- **The opening**: he stands still where you last saw him for about one second, then steps toward you; from the
  S door the fastest walk hits him just after that first step, on every arrival (C115): a free first hit.
- Supporting facts: invisible Ganon is solid and visible Ganon is untouchable (C116); only the sword in your
  hand hurts him (C117); turning brown refills his HP and the brown phase is 510 frames with a flicker tell
  (C118); his fireballs mark where he is and cannot be blocked (C119); the clock would barely protect you
  (C42).

### "Don't chase Darknuts"

**The claim.** Chasing a Darknut is a mistake.

**What the code says.** Proven, with numbers (C77). Darknuts decide only at grid points. If you are within
8 px of its column or row, it rolls against a turn rate of 128 and turns to face you along that line on 129
rolls in 256. At its 0.5 px/f a grid point usually gets two rolls, so a Darknut you follow on its line turns
its shield to you at about 3 grid points in 4. Off its line it can only turn 90° when it comes level with you.
The shield is just "the weapon's direction is opposite the Darknut's facing", for every weapon, including
bombs: a bomb dropped while you face a Darknut head-on does nothing but shove it, and the same bomb dropped
while you face sideways hurts it (C78). The safe play: approach diagonally, let it pass,
hit from the side or behind. One wrinkle: part of the time every chaser steers for a mirror image of you
instead (C107), which is why they sometimes ignore you; and walking monsters leave their spawn cloud facing
sideways away from you or vertically toward you, often with a random first step (C108).

### "Stand in front of Blue Wizzrobes"

**The claim.** Standing in front of a Blue Wizzrobe is the way to fight it.

**What the code says.** The opposite, with a twist (C80). A Blue Wizzrobe fires only when it is already
facing you along its row or column, checked once per 32 frames, so straight in front of it is exactly where it
shoots. But its aim is lopsided:
- for rows it compares only the top four bits of Y, and it always stands 3 px above a 16-px boundary, so Link
  half a square *above* its row still counts, while Link half a square *below* it never does;
- for columns it compares Link's exact X, so one pixel to the side is already safe.
The safe place is half a square off its line (below its row, or beside its column), where a stab still reaches
(stab box 12 px across). In front, with the magic shield and standing still, its spells bounce off; the moment
you swing, the shield drops and its touch still works during its post-hit flashing (2 hearts), since it is
never knocked back. Related: it teleports through blocks and water, not walls (C86); Wizzrobes test only four
of your weapon slots (C85); the Red Wizzrobe's spell does twice the Blue's damage (C45).

### The screen wrap

**The claim.** Link can walk off one side of the screen and come back on the other (the screen wrap glitch).

**What the code says.** It is not an edge bug; it is a skipped grid point (C148).
Tap a perpendicular direction for one frame close to a grid point and Link reverses with his grid offset
rewritten from the next grid point (-3 becomes +5). Press the original direction again: a plain turn-back keeps
that offset, now with the wrong sign, so it counts toward 0 instead of toward ±8. Link moves 1, 2, 1, 2 px per
frame; a 2-pixel frame steps the offset from +1 to -1, so no frame starts at offset 0. The screen-edge test runs
only on a frame that starts at offset 0 and compares for equality, so it never fires and Link walks off the
edge, reappearing on the other side of the same screen. Observed in play: left edge of ox77 on row Y $8D, from X $08:
Left 2 frames, Up 1, then Left.
- The same skip gives block clips, stair skips and ladder clips (C150, C151); a sword swing helps because in
  doorways and on ladders Link keeps walking while he swings (C17).
- Dungeons are immune because of three separate guards (C155).
- The map has no columns: leaving column 0 to the left lands in column 15 one row up (C149); and walking off
  the top-left corner of the world might reload the overworld from scratch (untested) (C156).

---

## Top picks

Every ★★★ entry, in catalogue order. "Known?" is the entry's "Probably known?" verdict, shortened.

| # | Title | In one line | Known? |
|---|---|---|---|
| C1 | Link can turn in mid-swing, and the sword turns with him | A and B are locked while Link swings, but the d-pad is not: on a grid point a held direction still becomes his facing every frame, and the sword (and rod) are re-placed from his facing every frame. | Niche. |
| C2 | The recorder or a candle fade can leave the screen black and white | The bomb flash is the grayscale bit, turned on at blast timer $16 and $11 and off at $12 and $0D, but only by the bomb's own update. | Likely new (a grey-screen glitch may be folklore; this cause is specific). |
| C3 | The magic shield blocks statue fireballs from "the side" | An aimed fireball (statues, Zora, Aquamentus; the kind the magic shield can block) always carries one direction bit on *each* axis, even when it flies almost straight (and when Link is exactly level, it gets "left" or "up" by ... | Likely new. |
| C34 | The magic rod hits the square above your head before it appears | When Link swings the rod, nothing is drawn for the first 4 frames, but the rod is already "there" and already hurts: it sits over Link's head. | Niche; some players know "the wand hits behind you", few know why. |
| C35 | Press A and B together: sword and rod swing as one, and both hit | A and B pressed on the same frame start both weapons. | Likely new or very niche. |
| C36 | The Book of Magic makes some combos weaker | With the book, a magic shot that hits a monster leaves a fire. | Likely new. |
| C40 | A monster you just hit cannot hurt you for half a second (with exceptions) | A monster knocked back by your weapon flashes for about 32 frames. | The general rule is probably felt by good players; the exceptions are likely new. |
| C41 | Two weapons on one frame both hurt, and the kill is counted twice | A monster that was just hit flashes and ignores weapons for about 32 frames, but that check is made once per frame, before any weapon is tested. | Damage stacking: niche. Double kill count / skipped fairy: likely new. |
| C42 | Your own fire (and Ganon) can hurt you through the clock, 1 frame in 33 | The clock makes Link invulnerable by adding $10 to his invincibility timer every frame, while the timer only drops by 1 every other frame. | Likely new. |
| C43 | Bombs don't blow monsters away: they push them the way you were facing | Every weapon pushes a monster "the direction the weapon faces", not away from the hit. | Possibly noticed; the "it's your facing" explanation is likely new. |
| C52 | What drops is never random; only *whether* something drops | A dying monster belongs to one of four drop groups. | Known in drop-mechanics circles. |
| C53 | The 10th-kill drop, the 16th-kill fairy, and what "without getting hurt" means | Two counters run alongside the cycle: - **Help drop**: after 10 kills without being hurt, the next drop is forced to **5 rupees**, or a **bomb** if (and only if) the kill that made it exactly 10 was a bomb blast. | The 10-kill rule is known to drop-mechanic fans; the fairy at 16 is niche; the 272 wrap likely new. |
| C54 | Fairy jackpot: deaths that don't count | Some deaths happen without a "kill": they don't add to the count, but each one still runs the drop check when its sparkle ends. | Likely new (the ghost loot shower may be noticed). |
| C55 | The old man is a kill-counter piñata | Hitting a dungeon old man (or the Grumble Goriya) "kills" him as far as the counters know: he has 0 HP, so every hit runs the full kill routine (death sound included), then his update just un-kills him and turns on the fire traps. | Likely new (hitting the old man for fireballs is known; the kill counting is not). |
| C56 | Wooden-sword Zols always come back; so do split Vires | A Zol hit for less than its $20 HP (wooden sword, its beam, fire) splits into two Gels. | Players notice Zol rooms refill; the reason is likely new. |
| C63 | Blue Goriyas throw on a timer; red Goriyas throw on a dice roll | Both colours only consider throwing while they are "facing you" (see C69). | The feel is known; the 2/256 roll on two magic values and the 48/80/112-frame cool-down are likely new. |
| C64 | Kill a Goriya while its boomerang is out and the room "loses" a shot forever | Monsters may have at most 4 counted shots (boomerangs, arrows, rocks, sword and magic beams; not fireballs) in the air at once. | Likely new (enemies.md documents it; players don't). |
| C65 | Hit a Goriya while its boomerang is out: it doesn't flinch... until it catches it | A Goriya waiting for its boomerang returns from its update before the movement code, and the movement code is what plays knockback. | Likely new. |
| C66 | Goriya dead code (b): a fossil of an older Goriya AI | An unreferenced routine sets a wander turn rate of $70 for blue Goriyas and $A0 for everything else, and refuses to move a monster whose state has bit 7 set, which is precisely the Goriya's "waiting for my boomerang" flag. | Likely new. |
| C71 | Blue shooters fire at the corner; red shooters roll dice (the Goriya rule applies to everyone) | The Blue/Red Goriya throw rule generalises. | "Blue ones shoot more" is known; the corner-versus-mid-square pattern is likely new. |
| C77 | "Don't chase Darknuts", proven: following one on its line makes it turn and face you | Darknuts walk the grid and decide only at grid points (every 16 px; every 32 frames for a red one). | The advice is common; the proof and the 129/256 + 8-pixel window are new. |
| C78 | The Darknut shield is just "opposite directions", and it covers bombs too | The shield check compares directions only, for every weapon: a bomb placed while you face a Darknut head-on is "parried" (no damage, though the blast still knocks it back); the same bomb placed while you face sideways hurts it. | The bomb-direction rule is likely new. |
| C80 | "Stand in front of a Blue Wizzrobe": the code says the opposite, and shows where the real blind spots are | A Blue Wizzrobe only fires when it is *already facing you* along its row or its column, so standing straight in its path is exactly where it shoots. | The blind spots are likely new; "it only shoots in straight lines" is common knowledge. |
| C81 | Red Wizzrobes move in lockstep, and in a crowded room some of them fire blanks | Every Red Wizzrobe runs the same 208-frame cycle (pick a spot, fade in 63 frames, solid 64, fade out 16, hidden 64), and every one starts it on the room's first frame from the same state. | Waves: widely seen. The lockstep cause and the blank casts: likely new. |
| C82 | The clock makes hidden Red Wizzrobes visible and hittable | With the clock, a Red Wizzrobe's cycle stops, and the code draws it and tests weapons on it *every frame, in every state*, including "hidden" and "fading". | Niche; some players will have noticed. |
| C87 | Split a Zol in a full room and Link gets spun around | The second Gel of a split is created without checking that a slot was found. | Likely new. |
| C91 | Pols Voice: no microphone, no flute, just one line about arrows, and the arrow keeps going | Nothing in the NES code listens for sound: the controller reader never reads the Famicom microphone bit, and neither the Pols Voice nor the weapon code tests the recorder. | Arrow kill: common. Piercing: niche. "No mic on NES": known to many, but here is the proof. |
| C93 | Wallmasters only come out if you are *exactly* flush with the wall: half a square off and they never appear | A Wallmaster waits inside the wall until Link's X is exactly $20 or $D0 (flush with the left or right wall) or his Y exactly $5D or $BD (top or bottom), and not in a corner square. | "Stay off the walls" is common advice; the exact-pixel rule and the corner exemption are niche. |
| C94 | The Wallmaster's closed fist is drawn with half a Keese, and patched every frame | The graphics table for the Wallmaster's closed-hand image points its left half at tiles $9C/$9D, which are the Keese's wing frame. | New outside ROM hackers. |
| C96 | The Zora is a stationary Blue Leever, and kill one and they stop coming | The Zora runs the Blue Leever's own six-state "burrower" cycle and timing table (mound, half-out, out, half-out, mound, under), just without walking. | "Killing a Zora stops them": niche-known among speedrunners. The shared-Leever code: new. |
| C102 | Flying enemies are biased to turn clockwise, especially when you're above them | The shared "turn one step toward the target" routine first checks whether the target is already within 45°. | Likely new. |
| C107 | "Shadow Link": half the time, monsters chase a mirror image of you | Every 0-70 frames (random) the chasing monsters switch targets. | The decoy behaviour is known to some; the mirror formula and the sweet spot likely new. |
| C109 | The statue "safe square": stand next to a statue and it won't fire, but others still will | Statues aren't objects; one routine fires from fixed points in two room layouts (4 corner statues, or 2 centre statues) and beside an angered dungeon old man. | Niche. |
| C112 | After every hit, Ganon reappears at one of exactly two spots, chosen by frame parity | A sword hit makes Ganon visible and frozen for 64 frames. | Speedrunners know the spots; the parity rule is likely new. |
| C113 | After a missed silver arrow, Ganon always comes back at the bottom-right | The brown (arrow-vulnerable) phase counts down only on odd frames, so it always ends on an odd frame, and the same "frame parity" teleport always picks X $B0. | Likely new. |
| C114 | The Ganon "rhythm": his invisible-time cycle and his fireball cycle are both 64 frames | Ganon only fires while invisible and moving, and only on frames where the global frame counter is a multiple of 64. | The rhythm is runner knowledge; the 64 = 64 explanation is likely new. |
| C115 | The fight opens with Ganon standing still for one second, then homing on you | After the intro he starts invisible with no direction, standing where he was drawn during the Triforce scene, and doesn't move until his turn counter first reaches 64 (frame 63). | Niche runner knowledge. |
| C121 | Only Aquamentus's head is real: its body and legs are not solid | Aquamentus is drawn as a 24×32 dragon, but it collides like a single 16×16 object at its top-left (the head). | Niche. |
| C124 | Dodongos only react to one of your two bombs | Link can have two bombs out (the second goes to the second bomb slot once the first is exploding); the Dodongo checks only the first. It never seeks bombs: it eats one only if its own wandering walks its mouth onto it. | Likely new. |
| C125 | Smoke-and-sword gives your bomb back; feeding it two bombs doesn't | Two ways to kill a Dodongo: it swallows a second bomb, or you stab it once (any sword) while a blast has it stunned. | Niche (some runners know "stun + stab drops bombs"). |
| C128 | Kill one small Digdogger, leave, and the others are gone | Boss types ($32-$48, except Lanmola) are "non-recurring": the room is banked as all dead as soon as one of them has died, whatever is left. | Likely new to most; maybe known to routers. |
| C131 | Gleeok's heads share one life bar and one invincibility timer | Every neck is processed in the same object slots, one at a time, and the HP and invincibility timer are not swapped per neck. | Niche. |
| C132 | Gleeok's attached heads hurt you with a machine-code instruction (3/8 of a heart) | The damage-to-Link table is indexed by object type. | Likely new. |
| C139 | Lanmolas only charge at you sideways from behind | At each 16-px point a Lanmola head has a 50% chance to steer toward Link. | Likely new. |
| C144 | Moldorm: kill any segment and the *tail* dies instead | When any Moldorm segment's HP runs out, that segment survives with full HP and the worm's last segment (lowest slot still a Moldorm) is teleported to the spot you hit and dies there. | Players see the worm shorten from the tail; the mechanism is likely new. |
| C146 | Kill Patra's second child and the orbit pattern freezes forever | Patra's children switch between two orbit patterns (circle and ellipse, or small and huge circle). | Likely new. |
| C148 | The screen wrap: one frame of sideways input skips a grid point | In the overworld, walking toward a screen edge, tapping a perpendicular direction for exactly one frame at the right moment and then going on makes Link walk *past* the edge without a room change; his position wraps round to the ... | The glitch: common speedrunner knowledge. The exact cause (offset sign after a reverse-then-forward, the 1-2-1-2 cadence deciding whether ... |
| C149 | The map has no columns: left off column 0 is the last room of the row above | The next room is `RoomId ± 1` or `± $10` in 8 bits, with no column test. | The row wrap: niche/possibly new. The ox5F route: likely new. |
| C150 | The grid-point skip: block clip, stair skip, and why the sword helps | The trick of entry 1 works at *any* grid point, not only at screen edges. | Block clips: known to runners; the shared cause and the "no second skip in a row" rule (the cadence after a skip is always wrong for the ... |
| C151 | The ladder clip: one ladder, three squares of water | The ladder normally bridges one square. With the skip it carries Link across two or three. | Niche. |
| C152 | Diagonals: the overworld prefers up/down, dungeons slide, and doors are magnetic | Hold a diagonal with both ways open. In the overworld Link always walks the *vertical* way. In a dungeon he turns once, then keeps that heading until blocked. And dungeons have hidden "door magnets": on the columns in front of ... | "Diagonals are weird in Zelda" is felt; the rules and the door magnets: likely new. |
| C153 | ox1F's invisible gap and ox0F's jingle | In ox1F one column of wall (X $80, above Y $56) is walkable for Link only. | The passage: known to players who read guides; the jingle being hard-coded: likely new. |
| C154 | The whirlwind: facing picks the order, and a second tune re-aims it | Each flute tune steps the destination level once, then on to the next level whose Triforce piece you own: forward if you face right or up, backward if you face left or down. | Facing rule: known to some runners; re-aiming mid-flight: possibly new. |
| C174 | How Link hides inside doorways: two different tricks | When Link walks through a dungeon door he appears to go *behind* the wall. | Known to ROM hackers; new to most players. |
| C175 | The keyless pass: walking through a locked door while a shutter opens | While *any* door of the room is opening (a shutter after the room is cleared, or a bombed wall), a locked door lets Link through without a key and without opening it. | Niche; possibly new as a technique. |
| C183 | Every cellar's Keese start in a perfect row, by mistake | Entering a cellar makes four blue Keese with intended heights `$9D`, `$5D`, `$7D`, `$9D`. | The line is seen by everyone; that it is a bug is likely new. |
| C184 | The save file's checksum is stored on top of the cave-entry code | Zelda runs part of its code from the cartridge's battery-backed RAM, the same chip that holds the saves. | Likely new outside disassembly circles. |
| C185 | The money-making game is fair and rigged in advance; left and middle tie, the right is the bad pick | The three amounts are chosen when you walk in, not when you pick: one win (+20 or +50), one loss of 10, one loss of 10 or 40. | Amounts: known; fixed-on-entry and the exact odds: likely new. |
| C186 | Play the money game broke: the −40 cannot take more than you have | You need only 10 rupees to play. Combined with entry 28, a −40 with 10 to 39 rupees costs you only what you have. With exactly 10 rupees the worst case is −10 and the best +50: a strongly positive game. | Niche (players notice "it can't go below 0"); the arithmetic: likely new. |
| C187 | "Leave your life or money": with three hearts it takes all of them and you live | In the life-or-money rooms (second quest only: Q2 5x0D, shown as LEVEL-4; Q2 8x3B and 8x4C, shown as LEVEL-7), choosing the heart with 4 or more containers costs a container. | Niche (3-heart Q2 runners may know); likely new to most. |
| C198 | Pausing stops every timer but not the dice | Pause and the submenu stop all NMI timers and the world, but the random register, the frame counter and the music keep going. | Known to TASers; probably not to casual viewers. |
| C199 | Zelda's 4-frame frame rule | The random register is seeded the same at every power-on and steps once per frame regardless of input. | Runners know frame rules exist; the exact mechanism likely new. |
| C205 | The Triforce of Power was meant to refill your hearts | Ganon's Triforce of Power fanfare contains a heart-refill branch that can never run: it sits inside a test that the timer is nonzero, and itself requires the timer to be zero. | Likely new. |

63 entries rated ★★★.

---

## The full catalogue

## Link and items

### C1. ★★★ Link can turn in mid-swing, and the sword turns with him

**What happens.** A and B are locked while Link swings, but the d-pad is not: on a grid point a held direction
still becomes his facing every frame, and the sword (and rod) are re-placed from his facing every frame. The beam
takes his facing on frame 12, so you can swing up and fire the beam to the right. Darknut parry and knockback use
the facing of the moment.

**Why, in the code.** `Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](bank5/link-handle-input.c#L52)]: the buttons are inside
`if (ObjState[Link_Id] == 0)`, the direction rules are not. [bank7/sword-and-rod.c](bank7/sword-and-rod.c):

`Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]
```c
    /* The weapon takes Link's direction every frame (he may have turned), and its place beside him from
     * the tables: entry (step - 1) * 4 + the direction index. */
    StateOffsets = (u8)((step - 1) * OffsetsPerStep);
    ObjDir[weapon_index] = ObjDir[Link_Id];
```
Labels: `Link_ModifyDirAtGridPoint` [[asm](../asm/bank5/link-handle-input.asm#L117) · [c](bank5/link-handle-input.c#L85)]. Observed in play, per [items.md](../docs/items.md)
("turning from down to up in mid-swing turned the sword with him").

**How a player would see it.** Swing, then roll the d-pad: the blade snaps round Link, hitting on several sides in
one 8-frame swing. Only on a grid point (between grid points Link can only reverse).

**Interest:** ★★★ (a "spin attack" in the NES game).
**Probably known?** Niche.
**Possible in real play?** in play: hold a new direction on a grid point mid-swing; between grid points a perpendicular press reverses him (and the sword) instead.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play).

### C2. ★★★ The recorder or a candle fade can leave the screen black and white

**What happens.** The bomb flash is the grayscale bit, turned on at blast timer $16 and $11 and off at $12 and $0D,
but only by the bomb's own update. The recorder's 152-frame freeze (and a dark room's 40-frame brightening) stop
every update while the bomb's timer keeps counting down in the NMI. Freeze during "on", and when play resumes the
blast is over: nothing ever turns the grayscale off until you pause, open the menu or leave the room.

**Why, in the code.** `Bomb_UpdateFlashEffect` [[asm](../asm/bank1/bomb-candle-wield.asm#L328) · [c](bank1/bomb-candle-wield.c#L236)]:
```c
    if (ObjState[bomb_index] != BombState_Blast)
        return;
    u8 time = ObjTimer[bomb_index];
    if (time == FlashOn1 || time == FlashOn2)
        CurPpuMask |= PpuMask_Grayscale;
    else if (time == FlashOff1 || time == FlashOff2)
        CurPpuMask &= ~PpuMask_Grayscale;
```
`Mode5Play_Update` [[asm](../asm/bank7/mode5-play-update.asm#L59) · [c](bank7/mode5-play-update.c#L34)]: `if (FluteTimer != 0) return;` and
`if (IsRoomBrightening) { Candle_UpdateRoomLight(); return; }`; [bank7/run-game-nmi.c](bank7/run-game-nmi.c) ticks ObjTimer regardless.
Clears: `Ppu_ClearGrayscaleInMask` [[asm](../asm/bank5/next-room-calc.asm#L121) · [c](bank5/next-room-calc.c#L80)] on pause, submenu, room change, stairs, death. Labels:
`Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)].

**How a player would see it.** Drop a bomb, switch to the recorder in the submenu (timers freeze there), close it,
and play the recorder within one of the two 4-frame "flash on" windows of the blast. The world stays grey after the tune. In a
dark dungeon room the same with a candle fire that comes to rest during the flash.

**Interest:** ★★★ (a visible, explainable glitch).
**Probably known?** Likely new (a grey-screen glitch may be folklore; this cause is specific).
**Possible in real play?** in play, with care: recorder on B (picked in the submenu), played in one of two 4-frame windows, game frames 49-52 or 54-57 after the bomb is laid with the submenu frames not counted (1-4 and 6-9 after the blast frame 48); or a candle fire coming to rest in a dark room during the flash.
**Real-play replay:** a replay exists (recorder and candle fade).
**Confidence:** High (observed in play: the recorder picked in the submenu and played in either window, and a blue-candle fire coming to rest in the dark room 4x30 during the flash, both leave the screen grey).

### C3. ★★★ The magic shield blocks statue fireballs from "the side"

**What happens.** An aimed fireball (statues, Zora, Aquamentus; the kind the magic shield can block) always carries one
direction bit on *each* axis, even when it flies almost straight (and when Link is exactly level, it gets "left"
or "up" by default). The block test accepts a facing opposite to *either* bit. So a fireball dropping nearly
straight down from slightly left of Link is blocked by facing up, and also by facing left; a fireball coming
exactly level from the left (default "up" bit) is blocked by facing down.

**Why, in the code.** `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](bank4/monster-shots-fireballs.c#L190)]:
```c
        Dir_GetDirsAndDistancesToTarget(Link_Id, fireball_index);
        Fireball_ObjDirToTargetX[fireball_index] = DirToLinkX;
        Fireball_ObjDirToTargetY[fireball_index] = DirToLinkY;
        ObjDir[fireball_index] = DirToLinkY | DirToLinkX;    /* always one bit of each axis */
```
with the test of C18. Labels: `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)].

**How a player would see it.** With the magic shield in a statue room, face sideways under a falling fireball and
hear the parry.

**Interest:** ★★★ (a shield that works perpendicular, provable from one OR).
**Probably known?** Likely new.
**Possible in real play?** in play: magic shield in any statue, Zora or Aquamentus room.
**Real-play replay:** a replay exists.
**Confidence:** High for the bit rule and the side parry (observed in play in 2x4f: 100 fireball touches on a not-flashing Link, none broke the rule; the side parry in 30 of 40 runs). The "exactly level" default ("left or up when equal") is from the code only; it was not seen in play.

**Second write-up: "The magic shield blocks a "horizontal" fireball if you face up or down".**

**What happens.** A fireball's direction always holds one horizontal and one vertical bit, even when it flies
dead level (the vertical bit is "up" when level, with zero vertical speed). The shield check accepts Link facing
against *either* bit. So a fireball coming straight at you sideways from slightly below is also blocked by
facing down, and one from slightly above by facing up. The magic shield covers two of four facings against any
blockable fireball. (Boss fireballs, type $56, are never blockable.)

**Why, in the code:** `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](bank4/monster-shots-fireballs.c#L190)]: `ObjDir[f] = DirToLinkY | DirToLinkX;
/* always one bit of each axis */`; `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]:
```c
    u8 both_dirs = ObjDir[Link_Id] | ObjDir[obj_index];
    bool facing_opposite = (both_dirs & Dir_Vertical) == Dir_Vertical
                        || (both_dirs & Dir_Horizontal) == Dir_Horizontal;
```
[`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138).

**How a player would see it.** With the magic shield, face down while a Zora fireball comes at you from the side
at a level just below yours: it should "tink".
**Interest:** ★★ unexpected shield coverage.
**Probably known?** Likely new.
**Confidence:** High for the two-bit rule (observed in play, main write-up). The exactly-level case (direction "up" by the tie rule) is from the code only.

### C4. ★★ "Full hearts" means "within half a heart", and the rings stretch it

**What happens.** The beam needs every heart container full except the last, and the last at least half full
(HeartPartial >= $80). That matches the heart meter (a partial of $80 or more is drawn as a full heart), but the
rings turn hits into small fractions: with the red ring a half-heart hit costs 1/8 heart ($20), so Link can take
three such hits and still show full hearts and still fire beams. With the blue ring, one half-heart hit.

**Why, in the code.** `SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)]:
```c
    if (!IsSwordShotForced) {
        FullHearts = HeartValues & FullHeartsMask;
        if ((HeartValues >> HeartContainersShift) != FullHearts)
            return;     /* a whole heart or more is missing */
        if (HeartPartial < HalfHeart)
            return;
    }
```
`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)] (damage shifted right once per ring grade).
Trace in [items.md](../docs/items.md): $22/$80 fires; $22/$7F does not.

**How a player would see it.** Red ring, take a hit from an Octorok rock: the meter does not move and beams still
fly. A fourth hit drops the last heart to half and the beams stop.

**Interest:** ★★.
**Probably known?** "Beams at full health" is known; the half-heart slack and the ring math are niche.
**Possible in real play?** partly in play: the "within half a heart" rule holds, but the rings' extra beam hits hold for half-heart hits only; a 2-heart hitter stops beams on the first hit even with the red ring.
**In play:** red ring: 3 half-heart hits keep the beam, 1 one-heart hit, none from a 2-heart hitter (Gibdo, Darknut-class); blue ring: 1 half-heart hit only. The free hits are ⌊$7F / damage after rings⌋.
**Real-play replay:** a replay exists.
**Confidence:** High.

**Second write-up: "Rings make the first hits invisible, and your sword beam keeps working".**

**What happens.** Each ring grade halves the damage as a 16-bit number (blue 1/2, red 1/4). A half-heart hit becomes 1/8 of a
heart with the red ring. The heart display draws the last heart full whenever it is at least half full, and the sword beam needs
exactly the same thing. So with the red ring you can take **three** half-heart hits (Octorok rock, Moblin arrow, Keese...) and
your hearts still look full and the beam still fires; with the blue ring, one.

**Why, in the code.** `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)] (the halving), and [bank7/sword-and-rod.c](bank7/sword-and-rod.c),
`SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)] (the beam test).

`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]
```c
    for (u8 ring = InvRing; ring != Ring_None; ring--) {
        u16 damage = (u16)(DamageHearts << 8 | DamageFraction) >> 1;
        DamageHearts = damage >> 8;
        DamageFraction = (u8)damage;
    }
```

`SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)]
```c
        if (HeartPartial < HalfHeart)
            return;
```
`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)], `SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)], `Text_FormatHeartRows` [[asm](../asm/bank1/format-decimal-hearts.asm#L81) · [c](bank1/format-decimal-hearts.c#L76)] (drawn full at `$80`-`$FF`).

**How a player would see it.** Red ring, full hearts: let an Octorok hit you three times. Hearts unchanged, beams still fly.
The fourth hit shows a half heart and the beam stops.
**Interest:** ★★ "free hits" you never see.
**Probably known?** Ring halving is known; the invisible-hits/beam consequence is probably niche.
**Confidence:** high (the arithmetic: `$FF` - 3 x `$20` = `$9F`, still >= `$80`).

### C5. ★★ Beam sound, no beam: the left and right edge zones

**What happens.** A beam (or magic shot) fired left or right that would start with X below $14 or at $EC and up is
deleted at once, after its sound has played. In the overworld the left threshold ($14) is well inside the bound
where a beam would stop ($06), so for about 14 pixels on the left a beam that had room to fly never appears. In a
dungeon, Link at the leftmost column (X $20) facing left gets the sound and no beam, while at the rightmost column
the beam appears and bursts on the wall. Up and down are never dropped.

**Why, in the code.** `SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)] (`Sample_Play` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L69) · [c](bank1/modeb-cave-save-sprites.c#L37)] first) then
`SwordShot_SetUpWithState` [[asm](../asm/bank7/sword-and-rod.asm#L272) · [c](bank7/sword-and-rod.c#L149)]:
```c
    ObjState[shot_index] = state;
    Link_PlaceWeaponAhead(ShotDistance, shot_index);     /* and Link's direction */

    if (ObjDir[shot_index] & Dir_Horizontal) {
        if (ObjX[shot_index] < ShotMinX || ObjX[shot_index] >= ShotMaxX) {
            Obj_ResetState(shot_index);
            return;
        }
    }
```

**How a player would see it.** Full hearts, hug the left wall of a dungeon room, face left, swing: "pew", nothing.
Do the same on the right wall: a beam pops into its sparkle.

**Interest:** ★★ (one-tile behaviour difference, left/right asymmetry).
**Probably known?** Niche.
**Possible in real play?** in play: full hearts, face a side wall from the outer column or band.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C6. ★★ Arrow and beam hit boxes follow Link's head, not the projectile

**What happens.** The hit point of a thin weapon is offset 8 pixels along and 6 across *Link's* facing axis,
whatever way the arrow, beam or magic shot is actually flying. If Link turns to the other axis while his arrow is
in flight, its hit point shifts by 2 pixels on each axis.

**Why, in the code.** `Collision_CheckThinWeaponVsMonster_Thresholds` [[asm](../asm/bank1/object-overlap-test.asm#L47) · [c](bank1/object-overlap-test.c#L49)]:
```c
    if (ObjDir[Link_Id] & Dir_Vertical) {
        Point2X = ObjX[weapon_index] + ThinWeaponHitAcross;
        point_y = ObjY[weapon_index] + ThinWeaponHitAlong;
    } else {
        Point2X = ObjX[weapon_index] + ThinWeaponHitAlong;
        point_y = ObjY[weapon_index] + ThinWeaponHitAcross;
    }
```

**How a player would see it.** Shoot a horizontal arrow that just grazes a monster's edge; turning up or down
while it flies can make the difference between hit and miss.

**Interest:** ★★ (a collision box that does not match the sprite, steered by the d-pad).
**Probably known?** Likely new.
**Possible in real play?** in play: turn while an arrow, beam or magic shot is in flight (a tiny shift).
**Confidence:** High; the effect is tiny, best shown with a hitbox overlay.

**Second write-up: "An arrow's hitbox moves when Link turns around".**

**What happens.** For the sword, rod, beams and arrows the game puts the "hit point" 8 pixels along and 6 pixels across the
weapon, but it decides "along" from the way **Link** faces now, not the way the weapon flies. Fire an arrow up, turn left, and
the flying arrow's hit point shifts 2 pixels on each axis.

**Why, in the code.** `Collision_CheckThinWeaponVsMonster_Thresholds` [[asm](../asm/bank1/object-overlap-test.asm#L47) · [c](bank1/object-overlap-test.c#L49)].
*(code excerpt same as the main write-up's, omitted)*

**How a player would see it.** Only frame-by-frame: an arrow grazing a monster's edge hits or misses depending on where Link is
facing when it arrives.
**Interest:** ★ (TAS-level).
**Probably known?** Likely new.
**Confidence:** high.

### C7. ★★ Sword rhythm: one swing per 16 frames, items from frame 14

**What happens.** A swing occupies the sword slot for 15 frames, so the fastest A-mashing is a swing every 16
frames. But Link himself is free on frame 13, so a *B* item is accepted from frame 14, while the sword is still in
its last states; and Link stands still for frames 0-12 of every swing (he moves on frame 13).

**Why, in the code.** `Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]: each step change copies the step
length into Link's own animation counter (`ObjAnimCounter[Link_Id] = frames;`), which drives his state
$11 -> $31 -> 0; `Sword_Wield` [[asm](../asm/bank5/wield-items.asm#L59) · [c](bank5/wield-items.c#L52)], refuses while `ObjState[Sword_Id] != 0`. Labels: `Link_AdvanceItemUseState` [[asm](../asm/bank7/object-animation.asm#L223) · [c](bank7/object-animation.c#L172)]. Traced table in [items.md](../docs/items.md).

**How a player would see it.** Frame-step a swing: a 16-frame cycle, a 13-frame freeze.

**Interest:** ★★ (good for a "frame data" segment).
**Probably known?** Speedrunners probably know the cadence by feel.
**Possible in real play?** in play: every swing.
**Confidence:** High (observed in play).

### C8. ★★ Arrows cost a rupee, except when they don't

**What happens.** An arrow needs at least one rupee *on the counter* and adds 1 to "rupees to take". The counter
moves one rupee per 2 frames, and when it reaches 0 any remaining debt is simply dropped. So arrows shot while a
big purchase is still counting down to zero are free. Likewise the door-repair man's 20-rupee charge is never
tested against your purse: it takes what you have.

**Why, in the code.** `Arrow_Wield` [[asm](../asm/bank5/wield-items.asm#L187) · [c](bank5/wield-items.c#L127)]:
```c
    if (InvRupees == 0)
        return;
    Sfx_Play(Sfx_BoomerangArrow);
    InvRupeesToSubtract++;
```
`Inv_ChangeRupees` [[asm](../asm/bank1/status-bar-rupees.asm#L95) · [c](bank1/status-bar-rupees.c#L52)]:
```c
    if (InvRupees == 0)
        InvRupeesToSubtract = 0;
    else if (InvRupees == 0xFF)
        InvRupeesToAdd = 0;
```

**How a player would see it.** Buy the magic shield with exactly 130 rupees and, once the shopkeeper has gone, shoot arrows inside
the shop while the counter is still falling (about 2 seconds, 5 arrows): the counter still ends at 0. The 250-rupee blue ring gives about 6 seconds.

**Interest:** ★★.
**Probably known?** "Rupees cap at 255" known; free arrows likely new; door-repair-can't-indebt known-ish.
**Possible in real play?** partly in play: only inside the shop, buying with exactly the purse, for about (price − 63) × 2 frames after the shopkeeper leaves; nothing at prices of 63 or less (the 130 shield: about 134 frames, 5 free arrows measured; the 250 blue ring: about 374 frames). The 14 free arrows (7 in a cave) are not in play: they need a debt outside a shop, which play can't produce. The door repair man with under 20 rupees was not redone from play.
**In play:** Link is halted for 126 frames while the first 63 rupees count down; only the rest of the count is free-arrow time.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: in the ox44 shop, after buying the shield with exactly 130 rupees, 5 arrows fired during the rest of the count were free; with the 80-rupee arrows, none).

### C9. ★★ The boomerang's stun has a wobble, and a stunned monster is harmless

**What happens.** A boomerang hit sets a stun of 16 "long ticks". Long timers tick once every 10 frames on one
shared clock, so the stun lasts anywhere from 151 to 160 frames depending on where that clock is. A stunned
monster cannot hurt Link by touch, and the boomerang gives no invincibility, so a sword hit can follow at once.

**Why, in the code.** `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](bank1/weapon-damage-death.c#L57)]:
```c
        ObjState[weapon_index] = BoomerangState_ReturningFast;
        if (ObjInvincibilityMask[monster_index] & DamageType)
            return weapon_index;
        DamagePoints = 0;
        ObjStunTimer[monster_index] = BoomerangStunTime;
```
`Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)] (long timers on `LongTimerCycle` wrap);
`Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)] (`| ObjStunTimer[obj_index]`).

**How a player would see it.** Walk through a stunned Moblin. Damage 0 also kills anything with 0 HP left (Keese,
Gels): "the boomerang kills Keese" is the same rule.

**Interest:** ★★.
**Probably known?** Harmless stun: known-ish; the 10-frame wobble: likely new.
**Possible in real play?** in play.
**Confidence:** High.

### C10. ★★ A diagonal boomerang flies farther, then drifts sideways

**What happens.** Throwing with a diagonal held sends the boomerang along both axes, but only the horizontal
distance counts toward its range, so the wooden one covers its full range on each axis (about 1.4 times as far; the magic one never reaches its limit anyway, C22). When it
slows down, it moves along one axis only: horizontally.

**Why, in the code.** `Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](bank7/boomerang-arrow-food.c#L90)]:
```c
    MoveFlags = 0;
    if (ObjDir[obj_index] & Dir_Horizontal) {
        Obj_MoveShot(ObjDir[obj_index] & Dir_Horizontal, obj_index);
        MoveFlags++;
    }
    /* ... */
    if (ObjDir[obj_index] & Dir_Vertical)
        Obj_MoveShot(ObjDir[obj_index] & Dir_Vertical, obj_index);
```
`Boomerang_UpdateSlowAndReturn` [[asm](../asm/bank7/boomerang-return-draw.asm#L52) · [c](bank7/boomerang-return-draw.c#L47)] ("Obj_MoveByQSpeed moves along one axis only,
so a diagonal boomerang drifts horizontally here").

**How a player would see it.** Diagonal throws reach monsters a straight throw cannot, and bend at the end.

**Interest:** ★★.
**Probably known?** Diagonal throws known; the extra reach and the bend's cause niche.
**Possible in real play?** in play: hold a diagonal while throwing.
**Confidence:** High.

### C11. ★★ Get the magic boomerang and the Goriyas' boomerangs turn blue too

**What happens.** Every boomerang is drawn with palette row 4 + "Link owns the magic boomerang", including the
ones Goriyas throw.

**Why, in the code.** `Boomerang_DrawSpinFrame` [[asm](../asm/bank7/boomerang-return-draw.asm#L232) · [c](bank7/boomerang-return-draw.c#L148)]:

`Boomerang_DrawSpinFrame` [[asm](../asm/bank7/boomerang-return-draw.asm#L232) · [c](bank7/boomerang-return-draw.c#L148)]
```c
    WeaponFrame = Boomerang_FrameCycle[step];
    LeftAttr = Boomerang_SpriteAttrCycle[step];
    /* asm: the addition is skipped for an attribute of 8, which no Boomerang_SpriteAttrCycle entry is. */
    LeftAttr += InvMagicBoomerang;
```

**How a player would see it.** Compare a Goriya room before and after level 2's magic boomerang.

**Interest:** ★★ (a lookalike difference that is really a global).
**Probably known?** Likely new.
**Possible in real play?** in play: any Goriya room after level 2's magic boomerang.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: in 1x23 with the magic boomerang owned, a red Goriya's boomerang is drawn with sprite palette 1, the magic boomerang's).

### C12. ★★ Two bombs at most, one unlit; and a bomb eats your candle fire

**What happens.** Bombs and candle fires share two slots. A bomb takes the first slot that is empty *or holds a
fire*, so placing a bomb deletes a burning candle fire even when the other slot is free. A second bomb is allowed
only once the first one is exploding: it is accepted from frame 49 after the first was laid.

**Why, in the code.** `Bomb_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L63) · [c](bank1/bomb-candle-wield.c#L48)]:
```c
    u8 slot = FirstBomb_Id;
    if ((ObjState[slot] & WeaponStateMask) == BombState_Major) {
        slot++;
        if ((ObjState[slot] & WeaponStateMask) == BombState_Major)
            return;                             /* inlined here: asm:Link_PlaceWeaponAhead_Return */
    }

    u8 other = slot ^ 1;
    if (ObjState[other] != 0 && ObjState[other] < BombState_Blast)    /*  and up: exploding, or a fire */
        return;
```
Fires never replace anything (`Candle_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L220) · [c](bank1/bomb-candle-wield.c#L165)]). Observed in play, per [items.md](../docs/items.md) (second bomb from frame 49).

**How a player would see it.** Light a fire at a tree, then drop a bomb: the fire vanishes and the tree will not
burn. Bomb-spam rhythm: a new bomb every 49 frames (a new B press exactly on frame 49; pressing every 48 frames lays one every second press).

**Interest:** ★★.
**Probably known?** The two-bomb limit is known; the fire overwrite is niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C13. ★★ The recorder stops the world but not the clocks

**What happens.** During the recorder's freeze nothing in the room moves, but every NMI timer keeps running: bomb
fuses and blasts, fire lifetimes, monster timers, stun timers, the sword-block curse. Consequences: a bomb that was
mid-blast resumes already over (no damage); a stun runs out unseen; and a fire burning a tree can miss its secret,
because a tree reacts only on a standing fire's timer-1 frame, and the standing fire (63 frames) runs out inside the 152-frame freeze: a tune on any frame while the fire stands loses the burn (a fire still moving is unaffected).

**Why, in the code.** `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]:

`Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]
```c
    if ((SubmenuState | PauseState) == 0) {
        u8 last = AddrOf(FluteTimer);
        TimerFloor = AddrOf(LongTimerCycle);
    /* ... */
        for (u8 timer = last; timer != TimerFloor; timer--) {
            if (MEM[timer] != 0)
                MEM[timer]--;
        }
    }
```
`Mode5Play_Update` [[asm](../asm/bank7/mode5-play-update.asm#L59) · [c](bank7/mode5-play-update.c#L34)] (`FluteTimer != 0` skips everything); [bank7/fire.c](bank7/fire.c),
`Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)] frees the fire on timer 0 before the tree (slot $0B) is updated (`Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](bank4/rock-wall-tree-secrets.c#L151)] in [bank4/rock-wall-tree-secrets.c](bank4/rock-wall-tree-secrets.c)
[bank4/rock-wall-tree-secrets.c](bank4/rock-wall-tree-secrets.c), `ObjTimer < 2`).

**How a player would see it.** Burn a tree, play the recorder while the fire stands on it: no stairs. Relight with the red candle (or leave and come back with the blue) and the tree burns.

**Interest:** ★★.
**Probably known?** Likely new.
**Possible in real play?** in play: recorder during a bomb blast or while a candle fire stands on a secret tree; relight with the red candle (or re-enter with the blue) to get the stairs.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play at ox6D: a tune on fire game frames 30-90 or 92 lost the stairs; earlier, and on 91 or 93 on, the tree burned; a second red-candle fire after the freeze burned it).

### C14. ★★ Whether the bait works is decided by the room's first monster

**What happens.** Food steers monsters only if the room's *first* monster type (the one in slot 1 at room
creation) is a Moblin, Goriya, Octorok, Vire or blue/red Keese. Then every target-following monster in the room,
Darknuts included, goes for it. If the first type is anything else, nothing in the room cares, even Moblins.

**Why, in the code.** `Boomerang_UpdateOrFood` [[asm](../asm/bank7/boomerang-arrow-food.asm#L70) · [c](bank7/boomerang-arrow-food.c#L52)]:

`Boomerang_UpdateOrFood` [[asm](../asm/bank7/boomerang-arrow-food.asm#L70) · [c](bank7/boomerang-arrow-food.c#L52)]
```c
    u8 type = RoomObjTemplateType;
    if ((type >= FirstFoodEater && type <= LastFoodEater) || type == Vire || type == BlueKeese || type == RedKeese) {
        ChaseTargetX = ObjX[obj_index];
        ChaseTargetY = ObjY[obj_index];
    }
```
It works because the weapon slots update after the play update has copied Link's
position into the chase target, in the same frame (`Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]).

**How a player would see it.** Mixed rooms behave inconsistently: the same Moblin ignores bait in one room and
follows it in another.

**Interest:** ★★ (a lookalike difference: same monster, different room).
**Probably known?** Niche.
**Possible in real play?** in play: mixed rooms whose first monster is or isn't on the list.
**Confidence:** High.

### C15. ★★ Your sword grabs items behind you

**What happens.** Dropped items can be collected by the sword, the boomerang, the arrow and the rod, at their
positions, in any state, using Link's pickup box. That includes the sword's invisible wind-up, which sits above
Link's head (C34): swinging while facing down collects an item just *behind* you.

**Why, in the code.** `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](bank4/drop-items.c#L151)]:

`Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](bank4/drop-items.c#L151)]
```c
        u8 taker = Drop_ItemTakerObjSlots[TakerNumber - 1];
        ObjX[Link_Id] = ObjX[taker];
        ObjY[Link_Id] = ObjY[taker];

        u8 taker_state = ObjState[taker];
        bool can_take = taker == Link_Id || (taker_state != 0 && !(taker_state & InactiveWeaponBit));
        if (can_take) {
            ItemToTake = Item_ObjItemId[CurObjIndex];
            Item_TryTake(CurObjIndex);
        }
```
`Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](bank1/take-item.c#L126)] (|dx| < 9, |dy + 3| < 9).

**How a player would see it.** An arrow sweeps up every rupee along its line; a down-swing collects a heart above.
Room items (keys, maps, heart containers) are tested against Link only.

**Interest:** ★★.
**Probably known?** Boomerang/arrow fetching known; sword-behind niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

**Second write-up: "Your weapons pick up drops, including ones you can't see".**

**What happens.** Drops can be taken by the arrow/rod slot, the sword slot and the boomerang, as well as Link, and the code
only checks that the slot is busy, not what is in it. So the arrow's spark collects items, the **rod swing** collects items,
and the sword collects items in **every** step of its swing, including the invisible wind-up over Link's head. The sword beam,
bombs and fire never do; food never does. The 10 rupees of a rupee-stash room are not drops: only Link's body takes them.

**Why, in the code.** `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](bank4/drop-items.c#L151)].
*(code excerpt same as the main write-up's, omitted)*
[`Drop_UpdateItem@LoopItemTaker`](../asm/bank4/drop-items.asm#L331), `Drop_ItemTakerObjSlots` [[asm](../asm/bank4/drop-items.asm#L280)], `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](bank1/trap-rupee-stash.c#L175)].

**How a player would see it.** Face down and swing the sword with a heart just above Link's head: it is collected.
**Interest:** ★★ (the over-the-head grab is the new bit).
**Probably known?** Sword/boomerang/arrow pickups are known; the rod, spark and wind-up cases likely not.
**Confidence:** high (observed in play: in 1x74 a drop 17 px above a down-facing Link was taken on swing frame 0; without the swing it stayed).

**Second write-up: "What can pick up a drop: sword, arrow, Magic Rod, boomerang, but not a sword beam".**

**What happens.** Dropped items are tested against four "takers": the arrow-or-rod slot, the sword, the
boomerang, and Link. The beam slot is not in the list. Nothing can be taken while Link is frozen (e.g. holding
an item up), though the item keeps aging (about 510 frames of life, untakeable while flashing for the first ~32).

**Why, in the code.** `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](bank4/drop-items.c#L151)]: the loop over
`Drop_ItemTakerObjSlots` [[asm](../asm/bank4/drop-items.asm#L280)] ($12, $0D, $0F, Link), `bool can_take = taker == Link_Id || (taker_state != 0 &&
!(taker_state & InactiveWeaponBit));`.
**Interest:** ★ the beam exception.
**Probably known?** Common except the beam detail.
**Confidence:** High.

### C16. ★★ The ladder needs a free monster seat, and switches off the screen edge

**What happens.** The ladder is an object in a monster slot; with all slots $01-$0B busy (monsters, shots, drops),
it will not be laid. While it is laid, the screen-edge room change is not tested at all, and its own direction
rule runs after the room-bound test: the basis of the ladder clip (4x21, ox5f) in the docs.

**Why, in the code.** [bank7/link-animate-ladder.c](bank7/link-animate-ladder.c), `CheckLadderRoom` (inside `Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](bank7/link-animate-ladder.c#L163)]):

`Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](bank7/link-animate-ladder.c#L163)]
```c
        if (offset == 0 && GameMode == Mode_Play)
            CheckLadderRoom();
```

Its `CheckLadderRoom` step:

`Link_EndMoveAndAnimate@CheckLadderRoom` [[asm](../asm/bank7/link-animate-ladder.asm#L190) · [c](bank7/link-animate-ladder.c#L102)]
```c
    /* A free monster slot, and Link pushing the way he faces (ObjInputDir as Link_HandleInput left it). */
    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return;
    u8 dir = ObjInputDir[Link_Id];
    if (dir == Dir_None || dir != ObjDir[Link_Id])
        return;
```
`Walker_AcceptMovingDir` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L200) · [c](bank7/walker-collision-screen-edge.c#L155)]: `if (LadderSlot != 0) return;`. Labels:
`Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](bank5/ladder.c#L40)].

**Interest:** ★★.
**Probably known?** Ladder clip known to runners; the slot requirement new.
**Possible in real play?** partly in play: the edge rule is the known ladder clip; the free-slot wait was shown in 7x49 and 7x18 (8 monsters + 3 Goriya boomerangs fill all 11 slots), never in the any% ladder rooms 4x21/4x30, so its any% use is moot.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: in 7x49 all 11 slots were busy on 4% of frames, in 7x18 on 12%; holding Up into the water then, Link stopped at the edge about 18 frames and the ladder was laid the frame a slot freed).

### C17. ★★ On a ladder or in a doorway, Link keeps walking while he swings

**What happens.** A sword swing or item use normally roots Link. But the doorway code and the ladder code set his
moving direction *after* the code that zeroed it, so on a laid ladder or in a dungeon doorway he keeps walking
mid-swing. (Also why the sword helps the grid-point skip.)

**Why, in the code.** `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](bank7/walker-move.c#L34)]:
```c
    if (is_link && (link_step == LinkState_UsingItem || link_step == LinkState_UsingItem2))
        MovingDir = Dir_None;
    /* ... */
    if (is_link && CurLevel != Level_Overworld && GameMode != Mode_Cellar)
        Doorway_CheckLink();
    /* ... */
    Walker_CheckTileCollision(walker_index);
    /* ... */
    if (is_link)
        walker_index = Ladder_CheckAndDraw();
```
Labels: `Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](bank5/ladder.c#L40)], `Doorway_CheckLink` [[asm](../asm/bank5/doorway.asm#L137) · [c](bank5/doorway.c#L83)]. Also a quirk: on the frame the
ladder is put away, `Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](bank5/ladder.c#L40)] returns the ladder's slot and the final move is applied to that freed
slot, so Link stands still for one frame.

**Interest:** ★★.
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High.

### C18. ★★ The shield is a rule, not a sprite

**What happens.** The small shield's extra tile is only patched in facing down (sideways, Link's own base tiles already show a shield edge), the magic shield on the side and down frames, never
up; but blocking works facing any way, including up. It only works while Link is idle or walking: any swing, item
use or boomerang catch (13 frames) drops it. Which shots a shield blocks: rocks, arrows, boomerangs with either;
fireballs from statues, Zoras and Aquamentus, sword beams and magic with the magic shield; the fireballs of Gohma,
Manhandla, Gleeok and Ganon never.

**Why, in the code.** `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]:

`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]
```c
    if (type == BossFireball || type == MonsterShot5A || (ObjState[Link_Id] & LinkState_StepMask) != 0)
        return Link_HarmByObjType(obj_index);

    u8 both_dirs = ObjDir[Link_Id] | ObjDir[obj_index];
    bool facing_opposite = (both_dirs & Dir_Vertical) == Dir_Vertical
                        || (both_dirs & Dir_Horizontal) == Dir_Horizontal;
```
`Link_EndMoveAndAnimate` [[asm](../asm/bank7/link-animate-ladder.asm#L150) · [c](bank7/link-animate-ladder.c#L163)] (tile patch only).

**Interest:** ★★.  **Probably known?** Mostly known; the "drawn vs. real" split is a good visual.  **Confidence:** High for the rule and the walking frames; what is drawn in the item-use pose was not settled.
**Possible in real play?** in play.

**Second write-up: "Shields: Aquamentus is the only boss whose fireballs you can block".**

**What happens.** There are two fireball types. Statues, Zoras and **Aquamentus** fire type `$55`, which the magic shield
blocks. Ganon, Gleeok, Gohma and Manhandla fire `$56`, which no shield ever blocks. Other rules: the small shield blocks only
rocks, arrows and boomerangs; nothing is blocked while you swing or use an item; a diagonal fireball is blocked by facing
either of the two directions it comes from.

**Why, in the code.** `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]; the shooters in [bank4/aquamentus.c](bank4/aquamentus.c)
(`Fireball_Shoot(Fireball, ...)`) vs [bank4/ganon.c](bank4/ganon.c), [bank4/gleeok.c](bank4/gleeok.c), [bank4/gohma.c](bank4/gohma.c), [bank4/manhandla.c](bank4/manhandla.c) (`Fireball_Shoot(BossFireball, ...)`).
*(code excerpt same as the main write-up's, omitted)*
[`Link_CheckMonsterTouch_NoReset@FacingOpposite`](../asm/bank1/link-collision-harm.asm#L138), `Aquamentus_*` / `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](bank4/monster-shots-fireballs.c#L37)].

**How a player would see it.** Magic shield, stand still facing Aquamentus: its fireballs clink off. Do the same to Gleeok: hit.
**Interest:** ★★ lookalike difference among bosses.
**Probably known?** "Boss fireballs can't be blocked" is known; that Aquamentus is the exception is probably niche.
**Confidence:** high.

### C19. ★★ Knockback goes along your walking line, not away from the monster

**What happens.** Between grid points Link is always knocked back along the axis he is walking, whatever side the
hit came from (left/right if walking sideways, even when hit from above). On a grid point he is pushed sideways
only if the attacker is within 3 pixels of his height, else up or down. Monsters are shoved the way the *weapon*
points, not away from Link, and a shove across a monster's line between grid points is simply cancelled (it still
flashes).

**Why, in the code.** `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)]:
```c
    if (other_index == Link_Id && ObjGridOffset[Link_Id] != 0)
        horizontal = (ObjDir[Link_Id] & Dir_Horizontal) != 0;
    else
        horizontal = DistanceY < SidewaysDistance;
```
`Shove_Update` [[asm](../asm/bank7/shove.asm#L55) · [c](bank7/shove.c#L28)] (`if (obj_index != Link_Id) { Shove_Reset(obj_index); return; }`).

**Interest:** ★★ (the physics of damage boosts).
**Probably known?** Runners know it by feel.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: 74 hits in 1x74 fights, every off-grid knockback along the axis Link faced, 13 of them from the side; the on-grid "within 3 pixels" sideways case was not seen in play and rests on the code).

**Second write-up: "Knockback only works along the way a monster is walking".**

**What happens.** A monster hit from the side while it is between grid squares is **not** pushed at all, but still gets its
32 frames of flashing. Only on a grid point (or when hit along its walking line) does it fly back. Link gets the mirror rule:
between his 8-pixel grid points he is always pushed along the axis he faces, even when the monster hit him from the side.

**Why, in the code.** `Shove_Update` [[asm](../asm/bank7/shove.asm#L55) · [c](bank7/shove.c#L28)] (first call), and `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)] (Link's axis).

`Shove_Update` [[asm](../asm/bank7/shove.asm#L55) · [c](bank7/shove.c#L28)]
```c
    bool facing_horizontally = ObjDir[obj_index] <= Dir_Left;
    bool across = facing_horizontally ? (shove & Dir_Vertical) != 0 : (shove & Dir_Horizontal) != 0;
    if (!across || ObjGridOffset[obj_index] == 0)
        return;

    if (obj_index != Link_Id) {
        Shove_Reset(obj_index);
        return;
    }
```
[`Shove_Update@CheckPerpendicularShove`](../asm/bank7/shove.asm#L74), [`Shove_Begin@UseDistance`](../asm/bank1/shove-knockback.asm#L100).

**How a player would see it.** Stab a Moblin walking left-to-right across your path from below: it flashes and keeps its spot.
**Interest:** ★★ explains "why didn't it fly back?".
**Probably known?** Known in feel to experienced players; the rule is probably niche.
**Confidence:** high. (The only path to Link's own "cancel" case is the raft: `Dock_Update` [[asm](../asm/bank4/dock-raft.asm#L39) · [c](bank4/dock-raft.c#L32)] ends a ride down off-grid, but monsters and shots can't touch a halted Link, so only his own candle fire could push him opposite his facing there. ★, not attempted.)

### C20. ★★ Changing rooms wipes your invincibility (and the clock, and everything you threw)

**What happens.** The moment Link starts a room change his invincibility timer, knockback and item state are
cleared; the clock turns off; every weapon slot (beam, boomerang, bombs, fires, arrow) and the ladder are emptied.

**Why, in the code.** `Mode5Play_GoToNextMode` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L281) · [c](bank7/walker-collision-screen-edge.c#L209)]:
```c
    GameMode++;
    /* ... */
    ObjState[Link_Id] = 0;
    ObjShoveDir[Link_Id] = 0;
    ObjShoveDistance[Link_Id] = 0;
    ObjInvincibilityTimer[Link_Id] = 0;
```
`Link_ResetStateAndClock` [[asm](../asm/bank7/init-mode-dispatch.asm#L354) · [c](bank7/init-mode-dispatch.c#L266)] (`InvClock = 0`). Labels: `Obj_ResetWeaponSlotsAndLadder` [[asm](../asm/bank5/mode3-mode6-init.asm#L263) · [c](bank5/mode3-mode6-init.c#L214)].

**How a player would see it.** Get hit at an edge, scroll, and you are not flashing on arrival.

**Interest:** ★★.  **Probably known?** Clock reset known; i-frame wipe niche.  **Confidence:** High.
**Possible in real play?** in play: get hit next to an edge and walk out.

### C21. ★ The beam's burst blocks the next beam for 22 frames

**What happens.** A stopped beam spreads into four sparks for 22 frames; the slot stays busy, so a swing made then
has no beam. The sparks themselves do no damage.

**Why, in the code.** `SwordShot_UpdateSpread` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L255) · [c](bank7/sword-shot-magic-shot.c#L178)] (offsets $FE down to $E9)
and `SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)]: `if (ObjState[SwordShot_Id] != 0) return;`. Bonus oddity: the spread
loop negates "the next corner's" offset by using the loop index as an address, and after the last corner it
negates the sprite X scratch byte instead (harmless).

**How a player would see it.** Far beams block the next one longer than point-blank beams (the slot is busy for the flight plus 22 frames): mashing A every 16 frames gives a beam every second swing at a wall, every fourth from mid-room toward it.

**Interest:** ★.
**Probably known?** Known.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C22. ★ The magic boomerang's range is a number it can never reach

**What happens.** The magic boomerang's range limit is $FF, but the distance it compares is an 8-bit signed
offset whose absolute value tops out at $80. It never turns back on its own; it flies until a wall bound or a
monster.

**Why, in the code.** `Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](bank7/boomerang-arrow-food.c#L90)]:

`Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](bank7/boomerang-arrow-food.c#L90)]
```c
    u8 flown = ObjGridOffset[obj_index];
    if (flown & SignBit)
        flown = -flown;
    if (flown < ObjMovingLimit[obj_index])
        return Boomerang_AnimateAndCheckCollision(obj_index);
```
`Boomerang_UpdateOrArrow` [[asm](../asm/bank7/boomerang-arrow-food.asm#L192) · [c](bank7/boomerang-arrow-food.c#L90)], table `Boomerang_RangeLimits` [[asm](../asm/bank5/wield-items.asm#L85)] (`Boomerang_Wield` [[asm](../asm/bank5/wield-items.asm#L124) · [c](bank5/wield-items.c#L94)]).

**How a player would see it.** It always crosses the whole screen.

**Interest:** ★ (the behaviour is famous; the "impossible number" is the fun bit).
**Probably known?** Behaviour known; implementation new.
**Possible in real play?** in play: the never-reached limit is the point; the screen-crossing flight is what everyone sees.
**Confidence:** High.

### C23. ★ Bombed walls open when the smoke starts, not at the bang

**What happens.** A dungeon bomb wall is tested once per bomb, on the frame its blast ends (frame 72), never
during the blast. Only the first wall hotspot within $18 pixels counts. (Monster damage is only during the 24
blast frames; bombs never hurt Link.)

**Why, in the code.** `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](bank7/bomb.c#L91)]:
```c
    if (step == BombStep_Fade && CurLevel != Level_Overworld && GameMode != Mode_Cellar) {
        for (int wall = Walls - 1; wall >= 0; wall--) {
            /* ... */
            if (!(WallDir & CurOpenedDoors) && TriggeredDoorCmd == 0
                && Door_FindTypeByDirBit() == DoorType_Bombable) {
                TriggeredDoorCmd = DoorCmd_Open;
```
Note the `TriggeredDoorCmd == 0` gate: a wall cannot open while another door is moving.

**How a player would see it.** The hole appears about a third of a second after the explosion sound.

**Interest:** ★.
**Probably known?** Known by feel.
**Possible in real play?** in play.
**Confidence:** High.

### C24. ★ Candle odds and ends

**What happens.** (a) The blue candle's one fire is per room *entry*: leave and come back and it works again.
(b) A moving fire ignores walls and bounds (it only counts 16 pixels). (c) The book's fire neither needs a candle
nor uses up the blue candle's fire. (d) When the fire burns Link, the hurt routine looks up "is the attacker a
whirlwind?" with the fire's slot ($10/$11) in an array that only has 13 entries, reading unrelated RAM
($35F/$360); it never matches, so it is harmless.

**Why, in the code.** `Candle_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L220) · [c](bank1/bomb-candle-wield.c#L165)]:
```c
    if (InvCandle == Candle_Blue && HasUsedCandle)
        return slot;

    HasUsedCandle = true;
```
(`HasUsedCandle` is in the $0300-$051F block cleared on every room entry.) [bank7/fire.c](bank7/fire.c) header quirk note;
`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]: `if (ObjType[attacker_index] != Whirlwind)`.
Labels: `Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)].

**Interest:** ★.
**Probably known?** (a)(b) known; (c) niche; (d) new but invisible.
**Possible in real play?** in play, all four parts ((d) runs whenever your own fire burns you, harmlessly).
**Confidence:** High.

### C25. ★ The recorder's pond secret: quest-locked rooms, one fixed stair spot

**What happens.** In Q1 only ox42 (level 7's lake) has the recorder secret; in Q2 ten other rooms do and ox42
summons the whirlwind. The stairs always appear at X $60, Y $90, in every such room. The secret is a real object
and needs a free slot among $01-$09; in a crowded room the recorder does nothing but play.

**Why, in the code.** `Flute_Wield` [[asm](../asm/bank7/flute.asm#L49) · [c](bank7/flute.c#L26)]:

`Flute_Wield` [[asm](../asm/bank7/flute.asm#L49) · [c](bank7/flute.c#L26)]
```c
    bool secret = i >= 0 && (i == 0 ? quest == Quest_First : quest != Quest_First);
    if (!secret) {
        Whirlwind_Summon();
        return;
    }

    if (SecretColorCycle != 0)
        return;     /* already started or done in this room */
    for (u8 slot = LastSecretSlot; slot >= FirstMonster_Id; slot--) {
        if (ObjType[slot] == 0) {
            ObjType[slot] = FluteSecret;    /* it runs the rest of the secret */
            return;
        }
    }
```
`FluteSecret_RevealPondStairs` [[asm](../asm/bank7/flute-secret-pond.asm#L157) · [c](bank7/flute-secret-pond.c#L120)].

**Interest:** ★.
**Probably known?** Quest split known; fixed spot and slot need niche.
**Possible in real play?** in play: the quest split and stair spot every time; the crowded-room refusal needs slots $01-$09 all busy in a pond room, unlikely but not ruled out.
**Confidence:** High.

### C26. ★ The recorder in a dungeon only raises a flag for Digdogger

**What happens.** In a dungeon the recorder freezes the room for 152 frames and sets one byte (0 -> 1) that only
Digdogger reads. Everything else (Gohma etc.) ignores it.

**Why, in the code.** `Flute_Wield` [[asm](../asm/bank7/flute.asm#L49) · [c](bank7/flute.c#L26)]: `if (CurLevel != Level_Overworld) { if (FluteUsedState
== 0) FluteUsedState++; return; }`.

**Interest:** ★.  **Probably known?** Known.  **Confidence:** High.
**Possible in real play?** in play.

### C27. ★ The bait is never eaten (except by one Goriya)

**What happens.** Putting the food down neither tests nor decrements the food item; you can put it down again as
soon as it is gone (765 frames). Only the hungry (Grumble) Goriya consumes it: Q1 7x28, and Q2 2x25 and 7x2F. Throwing the boomerang deletes food
lying on the ground.

**Why, in the code.** `Food_Wield` [[asm](../asm/bank5/wield-items.asm#L247) · [c](bank5/wield-items.c#L171)]:
```c
    if (ObjState[Boomerang_Id] != 0)
        return;             /* a branch to Potion_Wield_Return */
    ObjTimer[Boomerang_Id] = FoodFrames;
    Link_UseItem_SetWeaponState(FoodState_First, Boomerang_Id);
```
and `Boomerang_Wield` [[asm](../asm/bank5/wield-items.asm#L124) · [c](bank5/wield-items.c#L94)] (`state & FoodStateBit` does not refuse).

**Interest:** ★.  **Probably known?** Known.  **Confidence:** High.
**Possible in real play?** in play: 7x28 is the Q1 hungry Goriya; Q2 has two (2x25, 7x2F).

### C28. ★ Who holds things up, and who does not

**What happens.** Link holds an item over his head (halted for 127 frames) only outside the play mode: caves and
item cellars. Items taken in ordinary dungeon rooms (keys, maps, compasses, heart containers) are not lifted. A
bomb bought in a shop starts the lift timer and the item jingle, but bombs are item 0 and "0" means "nothing to
lift", so Link does not hold them up and is not halted.

**Why, in the code.** `Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](bank1/take-item.c#L152)]:
```c
    if (GameMode != Mode_Play) {
        ItemLiftTimer = ItemLiftTime;
        SongRequest = Song_Item;
        ItemTypeToLift = item_id;
    }
```
`Link_CheckLiftItem` [[asm](../asm/bank7/status-bar-lift-item.asm#L162) · [c](bank7/status-bar-lift-item.c#L178)]: `if (ItemTypeToLift == 0) return;`. Also: while
halted at exactly state $40 Link cannot be touched by monsters or shots (`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]).

**Interest:** ★.
**Probably known?** Known by sight; the bomb case niche.
**Possible in real play?** in play.
**Confidence:** High.

### C29. ★ A heart container does not heal; a heart can

**What happens.** A heart container adds one container and one full heart, nothing more. A small heart adds a whole
heart, unless the hearts are already one short of full, in which case it tops you up to completely full. A fairy is
three hearts the same way (the pond fairy is a full refill).

**Why, in the code.** `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](bank1/take-item.c#L211)]
(`InvItems[slot] + OneContainerAndHeart`, capped at 16 containers) and `Item_TakeHeartsNoSound` [[asm](../asm/bank1/take-item.asm#L475) · [c](bank1/take-item.c#L300)]:
```c
        if (Inv_CompareHeartsToContainers()) {
            if (HeartPartial != FullPartialHeart)
                HeartPartial = FullPartialHeart;
            return;
        }
        HeartValues++;
```

**Interest:** ★.  **Probably known?** Known.  **Confidence:** High.
**Possible in real play?** in play.

### C30. ★ Potions and the borrowed heart

**What happens.** (a) A potion dose is spent even at full health. (b) When damage needs to "break" a full heart,
the game turns it into a partial of $FF, not $100: every such borrow costs an extra 1/256 of a heart. Invisible,
but it means a red-ring Link takes very slightly more than a quarter per hit.

**Why, in the code.** `Potion_Wield` [[asm](../asm/bank5/wield-items.asm#L269) · [c](bank5/wield-items.c#L185)] (no health test);
`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]:
```c
        DamageFraction -= HeartPartial;
        if ((HeartValues & Hearts_FullMask) == 0)
            goto died;
        HeartValues--;
        HeartPartial = FullPartialHeart;
```

**Interest:** ★.  **Probably known?** (a) known; (b) new, invisible.  **Confidence:** High.
**Possible in real play?** in play ((b) is invisible).

**Second write-up: "A heart is worth 255/256 of a heart".**

**What happens.** When a hit needs to "break" a full heart into the partial one, the code fills the partial heart to `$FF`, not
`$100`. Each borrowed heart therefore loses 1/256. It never changes how many hits kill you, but with the red ring Link can be
left with a half heart on screen that is not enough to survive a red-ring half-heart hit.

**Why, in the code.** `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)].
*(code excerpt same as the main write-up's, omitted)*
[`Link_BeHarmed@BorrowHeart`](../asm/bank1/link-collision-harm.asm#L238).

**How a player would see it.** Practically never. (Simulated: 16 hearts, red ring, `$20` hits: 128 hits to die either way, but
the last half heart holds `$10`, not `$20`.)
**Interest:** ★ code trivia.
**Probably known?** Likely new.
**Confidence:** high.

### C31. ★ Small proofs for known facts

One-liners that prove known facts:
- Bombs never hurt Link: nothing in [bank7/bomb.c](bank7/bomb.c) tests Link (`Bomb_Update` [[asm](../asm/bank7/bomb.asm#L89) · [c](bank7/bomb.c#L61)]). ★
- The shield and rings do not change knockback or i-frame length (`Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)]). ★
- Shots and beams are not stopped by walls, only by room bounds and monsters (`SwordShot_UpdateOrMagicShot` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L56) · [c](bank7/sword-shot-magic-shot.c#L47)],
  `Obj_MoveShot` [[asm](../asm/bank1/shot-aim-boomerang-speed.asm#L49) · [c](bank1/shot-aim-boomerang-speed.c#L40)]). ★
- Heart refill: +6/256 per frame, 43 frames per empty heart (`World_FillHearts` [[asm](../asm/bank5/cave-cellar-enter.asm#L343) · [c](bank5/cave-cellar-enter.c#L354)], bank 5). ★
- Arrow damage: wooden 2, "anything else" 4: the code tests `InvArrow != 1`, not "silver" (`Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](bank1/sword-bomb-arrow-collision.c#L170)]). ★
- The potion and the recorder are the only items that do not put Link into his item-use pose (`Potion_Wield` [[asm](../asm/bank5/wield-items.asm#L269) · [c](bank5/wield-items.c#L185)],
  `Flute_Wield` [[asm](../asm/bank7/flute.asm#L49) · [c](bank7/flute.c#L26)]). ★

**Possible in real play?** in play: each one-liner happens in ordinary play.

### C32. ★ Small input facts

**What happens.** (a) A and B pressed on the same frame start the sword *and* the B item together.
(b) Drinking a potion at full health still spends the dose. (c) Bait (food) is never used up and its count is
never tested. (d) An arrow costs one rupee, the boomerang nothing; with 0 rupees the bow is dead.

**Why, in the code.** `Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](bank5/link-handle-input.c#L52)]:
```c
        if (!sword_blocked && (ButtonsPressed[Controller_1] & Button_A))
            Sword_Wield();
        if (ButtonsPressed[Controller_1] & Button_B)
            Link_WieldItem();
```
`Potion_Wield` [[asm](../asm/bank5/wield-items.asm#L269) · [c](bank5/wield-items.c#L185)] and `Food_Wield` [[asm](../asm/bank5/wield-items.asm#L247) · [c](bank5/wield-items.c#L171)]:

`Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](bank5/link-handle-input.c#L52)]
```c
        if (!sword_blocked && (ButtonsPressed[Controller_1] & Button_A))
            Sword_Wield();
        if (ButtonsPressed[Controller_1] & Button_B)
            Link_WieldItem();
```

`Potion_Wield` [[asm](../asm/bank5/wield-items.asm#L269) · [c](bank5/wield-items.c#L185)]
```c
    if (InvPotion == 0)
        return;
    InvPotion--;
```

`Food_Wield` [[asm](../asm/bank5/wield-items.asm#L247) · [c](bank5/wield-items.c#L171)]
```c
    if (ObjState[Boomerang_Id] != 0)
        return;             /* a branch to Potion_Wield_Return */
    ObjTimer[Boomerang_Id] = FoodFrames;
```
**Interest:** ★ Each is minor; (a) is a nice frame-perfect fact.
**Probably known?** (b), (c), (d): common knowledge; (a): niche.
**Possible in real play?** in play.
**Confidence:** High.

### C33. ★ The frame the ladder vanishes, Link stands still

**What happens.** On the frame the ladder is put away, Link does not move.

**Why, in the code.** `Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](bank5/ladder.c#L40)] returns the ladder's slot instead of Link's on that frame, and
Walker_Move's final move is applied to the freed slot. `Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](bank5/ladder.c#L40)]:
```c
    if (put_away) {
        LadderSlot = 0;
        Obj_DestroyMonster(ladder_index);
        return ladder_index;
    }
```
**How a player would see it.** A one-frame hitch stepping off a ladder (it also costs a frame in the ladder
clip's relay, observed in play).
**Interest:** ★ **Probably known?** Likely new. **Confidence:** High.
**Possible in real play?** in play: every time the ladder is put away.

---

## The magic rod

### C34. ★★★ The magic rod hits the square above your head before it appears

**What happens.** When Link swings the rod, nothing is drawn for the first 4 frames, but the rod is already
"there" and already hurts: it sits over Link's head. Whatever way he faces, those 4 frames hit a box roughly
one tile above Link. Facing down, that is directly *behind* him. The sword has the same wind-up position but
cannot hit in it.

**Why, in the code.** The swing places the weapon each frame from a table indexed by (state - 1) * 4 + direction.
State 1 (frames 0-3, never drawn) puts it above Link: up (-1,-9), down (+1,-14), left (0,-11), right (-8,-11).
The sword's collision test only accepts state 2; the rod's accepts every rod state.

`Sword_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L192) · [c](bank1/sword-bomb-arrow-collision.c#L132)] / `Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](bank1/sword-bomb-arrow-collision.c#L170)]:

`Sword_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L192) · [c](bank1/sword-bomb-arrow-collision.c#L132)]
```c
    if (ObjState[weapon_index] != SwordState_Extended)
        return;
```

`Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](bank1/sword-bomb-arrow-collision.c#L170)]
```c
    if (state >= ArrowState_FirstRod) {
        DamageType = DamageType_Sword;
        Collision_CheckStabVsMonster(RodDamage, monster_index);
        return;
    }
```
asm table ([asm/bank7/sword-and-rod.asm](../asm/bank7/sword-and-rod.asm)): `Sword_LinkToWeaponOffsetsY: .BYTE $F7, $F2, $F5, $F5 ; State 1: -9, -14, -11, -11`.
Labels: `Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)].

Worked out: facing down, the hit point is (X+7, Y-6) with a box of ±12 across, ±16 along: a monster whose top
is anywhere from about 30 pixels above Link down to his head is hit. Facing right, the point is (X+0, Y-5): above
and slightly *behind*. The monster is then knocked back the way Link faces (the rod's direction), i.e. a monster
behind a down-facing Link is shoved down through him; it is flashing, so its touch is not tested and it passes
through harmlessly.

**How a player would see it.** Stand below a monster with your back to it (face down) and swing the rod: the
monster above flashes and is thrown down past you, though the rod visibly swings the other way.

**Interest:** ★★★ (likely the common "rod hit bug" claim; invisible, backwards hit box).
**Probably known?** Niche; some players know "the wand hits behind you", few know why.
**Possible in real play?** in play: magic rod, monster just above Link.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: in 5x47, facing down with a Gibdo 9-29 px above him and out of touch, the rod hit it in the wind-up on 756 of 781 frames tried; the sword on the same frame never did). The rows of the zone that overlap Link need him flashing from an earlier hit.

**Second write-up: "The rod hits with its invisible wind-up, above and behind you".**

**What happens.** The sword and the rod share the swing code: frames 0-3 the weapon is placed over Link's head (not drawn),
frames 4-11 it is thrust out, then it pulls back. The **sword** only hurts in the thrust (8 frames). The **rod** hurts in every
step, 15 frames, including the invisible wind-up above Link's head. Facing down, the first 4 frames hit a monster right above
Link (behind him); facing right, they hit monsters above and 8 px behind; facing left the box is centred over Link. The monster is then knocked the way Link faces:
through Link (harmlessly, it is flashing).

**Why, in the code.** `Sword_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L192) · [c](bank1/sword-bomb-arrow-collision.c#L132)] (state 2 only) vs
`Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](bank1/sword-bomb-arrow-collision.c#L170)] (any rod state); positions from `Sword_LinkToWeaponOffsetsX/Y` in [bank7/sword-and-rod.c](bank7/sword-and-rod.c)
(`Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]). Step 1 offsets (up, down, left, right): X -1, +1, 0, -8; Y -9, **-14**, -11, -11.
*(code excerpt same as the main write-up's, omitted)*
`Sword_LinkToWeaponOffsetsY` [[asm](../asm/bank7/sword-and-rod.asm#L74)].

**How a player would see it.** Let a monster walk up behind Link (Link facing down, monster touching the top of his head) and
swing the rod: it takes damage from a rod you never see. The same with the sword does nothing.
**Interest:** ★★★ likely part of the common "rod hits are applied wrong" claim.
**Probably known?** Possibly shown in existing videos; otherwise likely new.
**Confidence:** high; the zone was measured and matches the code within a pixel (facing down: monster top-left from 12 px left to 11 px right of Link's, and from 29 px above to 1 px below), and the part outside Link's touch box was seen in play (main write-up).

**Second write-up: "The rod's melee is live on 15 frames; the sword's on 8".**

**What happens.** The sword can only hurt during its 8 fully extended frames. The rod hurts on all 15 frames of
its swing: the 4 invisible wind-up frames, the 8 extended frames, the retracting frames 12-13, and frame 14,
where it is not drawn at all (it keeps the frame-13 position).

**Why, in the code.** Same test as above (state >= $30). For step 5 the update returns before repositioning:

`Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]:
```c
    DrawFlipped = 0;
    step = ObjState[weapon_index] & WeaponStepMask;
    if (step == WeaponStep_Last)
        return;
```

**How a player would see it.** Rod swings "connect" with monsters that walk into Link just after the rod has
visibly gone away (frame 14) or before it has appeared.

**Interest:** ★★ (a clean sword-vs-rod comparison table).
**Probably known?** Niche.
**Confidence:** High.

### C35. ★★★ Press A and B together: sword and rod swing as one, and both hit

**What happens.** A and B pressed on the same frame start both weapons. The sword lives in slot $0D, the rod in
slot $12, nothing tests one against the other, and they use the *same* position table and the same hit box, so
from frame 0 they overlap exactly (both hit on frames 4-11), and every monster they touch takes both hits on the same frame. Magic sword +
rod = 4 + 2 = 6 wooden-sword hits per swing.

**Why, in the code.** The buttons are tested once, against Link's state 0, before either wield; and the monster's
invincibility timer is checked once, before all six weapon slots (see 4).

`Link_HandleInput` [[asm](../asm/bank5/link-handle-input.asm#L68) · [c](bank5/link-handle-input.c#L52)]:
```c
    if (ObjState[Link_Id] == 0) {
        Link_FilterInput();
        bool sword_blocked = (SwordBlockedLongTimer | IsSwordBlocked) != 0;
        if (!sword_blocked && (ButtonsPressed[Controller_1] & Button_A))
            Sword_Wield();
        if (ButtonsPressed[Controller_1] & Button_B)
            Link_WieldItem();
    }
```
`Sword_Wield` [[asm](../asm/bank5/wield-items.asm#L59) · [c](bank5/wield-items.c#L52)], `Rod_Wield` [[asm](../asm/bank5/wield-items.asm#L294) · [c](bank5/wield-items.c#L208)]. The docs record in play ("they run in step and both can
hit on frames 4-11").

A second route (also observed in play, per [items.md](../docs/items.md)): A, then B on frame 14 (allowed: Link's state is 0 again on frame 13),
then A on frame 17 (the sword's last two state changes set Link's animation counter to 1, freeing him early):
sword state 2 overlaps rod states $32-$35 and both hit again.

**How a player would see it.** Mash A+B with the rod on B: monsters in front (facing left, right or down) die noticeably faster than with either alone. Facing up with a monster close above, the rod's invisible wind-up hits first and A+B does less than A alone.

**Interest:** ★★★ (a "free damage" combo hidden in the input code).
**Probably known?** Likely new or very niche.
**Possible in real play?** in play: press A and B on the same frame with the rod on B; not facing up at close range, where the rod's wind-up hits first and A+B does only $20.
**Real-play replay:** a replay exists (facing right, and the facing-up failure).
**Confidence:** High (observed in play). Bosses with their own collision code (Ganon, Gohma, Gleeok heads) may differ.

### C36. ★★★ The Book of Magic makes some combos weaker

**What happens.** With the book, a magic shot that hits a monster leaves a fire. Making that fire scribbles over
the monster's middle X (sets it to $F0, the right edge of the screen) while that monster's collision pass is
still running. Every weapon tested after the shot on that frame (bombs/fires, sword, rod/arrow) then misses.
Without the book, those weapons would have added their damage (C41). This only happens when a fire is actually made: with both fire/bomb slots already busy no fire is made, and nothing is lost.

**Why, in the code.** `SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](bank7/sword-shot-magic-shot.c#L109)]:
```c
    u8 link_state = ObjState[Link_Id];
    u8 has_used_candle = HasUsedCandle;
    HasUsedCandle = 0;
    u8 fire_index = Candle_Wield();
    HasUsedCandle = has_used_candle;
    ObjState[Link_Id] = link_state;
```
`Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](bank1/bomb-candle-wield.c#L109)] (`OffsetBack = OffsetBackward;` is Tmp[2], the same
byte as `MiddleX` in the collision code). Labels: `SwordShot_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L64) · [c](bank1/sword-bomb-arrow-collision.c#L61)].

**How a player would see it.** The docs record in play: a bomb blast and a magic shot on the same monster on the
same frame did $40 + $20 without the book and only $20 with it.

**Interest:** ★★★ (an upgrade that is a downgrade, from a register clobber).
**Probably known?** Likely new.
**Possible in real play?** in play: book, rod, and a second weapon on the same monster on the shot's hit frame (e.g. a bomb blast). The rod-plus-own-shot double hit (and its loss to the book) is rare: about 1 in 1000 point-blank rod presses in play (1 in 992). It needs the monster to come within the rod's reach first on swing frame 12, or its flashing to end on that frame. A monster already in front is hit by the rod from frame 4 and is still flashing at frame 12. How: swing while a monster walks into the square in front of Link, timed so it arrives on frame 12, or swing so frame 12 lands just as a monster's post-hit flashing ends.
**Real-play replay:** a replay exists (with and without the book).
**Confidence:** High (observed in play).

**Second write-up: "Point blank, the rod hits twice in one frame".**

**What happens.** On frame 12 of a rod swing the magic shot is created 16 pixels in front of Link, in the same frame the rod is
still out. Both are tested against a monster that frame, and the "already flashing" check runs only before the first weapon
(see C41): a monster in the overlap takes the shot (C207) **and** the swing (C207), magic-sword damage from one press. With the
**book**, the double hit cannot happen: the shot turns into a fire, and the code that places that fire overwrites the monster's
middle X with `$F0`, so the rod (and sword, bombs) tested after it that frame miss.

**Why, in the code.** `Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)] (shot on step 3, rod still positioned);
`SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](bank7/sword-shot-magic-shot.c#L109)] (book quirk); weapon order in `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)].

`Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]
```c
    /* Step 3 lasts one frame (frame 12): one shot per swing. */
    if ((ObjState[weapon_index] & WeaponStepMask) != WeaponStep_Shoot)
        return;
    /* ... */
    Tune0Request = Tune0_MagicShot;
    SwordShot_SetUpWithState(MagicShotState_Flying, SwordShot_Id);     /* falls in */
```

`SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](bank7/sword-shot-magic-shot.c#L109)]
```c
    u8 fire_index = Candle_Wield();
```

`Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](bank1/bomb-candle-wield.c#L109)]
```c
    OffsetAhead = distance;
    OffsetBack = OffsetBackward;
```
`SwordShot_SetUpWithState` [[asm](../asm/bank7/sword-and-rod.asm#L272) · [c](bank7/sword-and-rod.c#L149)].

**How a player would see it.** Needs the monster to arrive in front of Link exactly at frame 12 (or its flashing to end then):
a monster walking into the square in front of Link; in play about 1 point-blank rod press in 1000 takes double (1 in 992). With the book (and a free fire slot), that frame gives only the rod's hit.
**Interest:** ★★★ (with 20, the "magic rod bugs" story; the book making it *worse* is a nice twist).
**Probably known?** Possibly shown in existing videos; likely niche.
**Confidence:** high (observed in play in 5x47: one frame-12 double hit in 992 point-blank rod presses, and $20 instead of $40 on that frame with the book); the "both fire slots busy, nothing lost" half is from the code.

### C37. ★★ The book's fire can grab your candle fire and teleport it

**What happens.** The book's fire is made through the candle's routine. If both fire/bomb slots are full, that
routine hands back slot $11 anyway, and if a *moving* candle fire sits there, the book code turns it into the
book's standing fire at the magic shot's spot: your candle fire jumps across the room.

**Why, in the code.** `SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](bank7/sword-shot-magic-shot.c#L109)]:
```c
    /* A moving fire in that slot becomes a standing fire ($22) at the shot, facing as it did. */
    if (ObjState[fire_index] == FireState_Moving) {
        ObjState[fire_index]++;
        ObjX[fire_index] = ObjX[SwordShot_Id];
        ObjY[fire_index] = ObjY[SwordShot_Id];
        ObjDir[fire_index] = ObjDir[SwordShot_Id];
        ObjTimer[fire_index] = BookFireFrames;
    }
```
`Candle_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L220) · [c](bank1/bomb-candle-wield.c#L165)]: `if (ObjState[slot] != 0) return slot;` (the last slot
tested, fire made or not).

**How a player would see it.** Red candle + book: throw a fire (or lay a bomb), switch to the rod in the submenu (timers are frozen
in the submenu) and fire a magic shot, then switch back and throw a second fire while the shot is still flying. If the shot ends while that fire is still moving
(29 frames), the fire vanishes and reappears standing where the shot ended (at a monster or the room's edge).

**Interest:** ★★ (visual and odd; hard to set up).
**Probably known?** Likely new.
**Possible in real play?** in play: candle fire, then the rod, then a second candle fire while the shot is still flying (shown at the room bound); it needs the red candle (or a bomb plus the blue candle), the book and the rod.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play at the room bound: in 1x73, fire, rod, fire from Y $9D facing up; the moving fire jumped from Y 129 to Y 78, standing, when the shot ended at the top bound, and kept moving without the book). The monster-hit case and the bomb-plus-blue-candle setup are from the code.

**Second write-up: "The book can teleport your candle fire, and the rod ignores some monsters".**

**What happens.** (a) When a book-powered magic shot hits, it borrows a fire slot. If both fire slots are busy, it takes slot
`$11` anyway, and if a candle fire is **moving** there it is yanked to where the shot hit and becomes the book's standing fire.
(b) The rod swing is "sword" damage, but some monsters never test the rod's slot: Wizzrobes (sword, beam and bombs only),
Ganon (sword only), a stunned Dodongo (sword only). (c) Darknuts block the rod's magic shot (masked) but take the swing.

**Why, in the code.** `SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](bank7/sword-shot-magic-shot.c#L109)]; [bank4/wizzrobe.c](bank4/wizzrobe.c),
`Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](bank4/wizzrobe.c#L524)]; `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)].
*(code excerpt same as the main write-up's, omitted)*

**How a player would see it.** (a) Book + red candle: throw a fire, fire the rod at a nearby monster, then throw a second fire while the
shot is still flying: if the shot hits while that fire is still sliding, the fire jumps to the monster.
**Interest:** ★★ (a) is a fun clip.
**Probably known?** Likely new.
**Confidence:** high; (a) was seen in play at the room bound (main write-up), the monster-hit case is from the code.

### C38. ★★ The rod's shot deletes your sword beam (even at full health)

**What happens.** The sword beam and the magic shot share one slot. A beam blocks a new beam, but the magic shot
only refuses to replace another magic shot: it overwrites a flying or spreading beam. With A+B together the sword
makes its beam on frame 12, and the rod, updated later in the same frame, replaces it at once.

**Why, in the code.** `Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]:

`Sword_UpdateSwordOrRod` [[asm](../asm/bank7/sword-and-rod.asm#L100) · [c](bank7/sword-and-rod.c#L70)]
```c
    /* The rod: a magic shot, one at a time. An empty slot or a sword shot ($10, $11) is overwritten. */
    u8 shot = ObjState[SwordShot_Id];
    if (shot & MagicShotState_Flying)  /* asm: tests 0 first, then bit 7 */
        return;
    Tune0Request = Tune0_MagicShot;
    SwordShot_SetUpWithState(MagicShotState_Flying, SwordShot_Id);     /* falls in */
```
Update order in `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]: sword slot $0D, ..., rod slot $12.
Traced in the docs (slot $0E ends frame 12 as $80).

**How a player would see it.** Fire a beam, then swing the rod: the beam (or its sparkle) disappears and a magic
shot comes out. A+B at full hearts: you hear both sounds but only see the magic shot.

**Interest:** ★★.
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High (observed in play).

### C39. ★★ Darknuts and Wizzrobes: the rod's beam is useless; the rod's stick works on Darknuts only

**What happens.** The magic shot has its own damage type ($10). Darknuts and Wizzrobes are immune to everything
but sword-class and bombs, so the shot pings off both (parry sound). The rod's melee counts as *sword class*, so whacking a
Darknut with the rod does a white-sword hit ($20: a red one takes 2 swings, a blue 4), except from the front. Wizzrobes never test
the rod's slot at all: the swing does nothing to them.

**Why, in the code.** [bank1/sword-bomb-arrow-collision.c](bank1/sword-bomb-arrow-collision.c):

`Arrow_CheckArrowOrRodVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L249) · [c](bank1/sword-bomb-arrow-collision.c#L170)]
```c
    if (state >= ArrowState_FirstRod) {
        DamageType = DamageType_Sword;
        Collision_CheckStabVsMonster(RodDamage, monster_index);
```

`SwordShot_CheckMonsterCollision` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L64) · [c](bank1/sword-bomb-arrow-collision.c#L61)]
```c
    DamageType = DamageType_MagicShot;
    /* ... */
    if (ObjState[weapon_index] & SwordShotState_MagicBit) {
        damage = MagicShotDamage;
```
Masks (enemies.md / mechanics.md): Darknut and Wizzrobes $F6 (only types 1 and 8 hurt). Labels:
`Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](bank1/weapon-damage-death.c#L88)].

**How a player would see it.** A rod-only Link can still kill Darknuts, at melee range.

**Interest:** ★★.
**Probably known?** The beam's immunity is known; the melee loophole is niche.
**Possible in real play?** in play: swing the rod at a Darknut.
**Confidence:** High.

---

## Combat and damage

### C40. ★★★ A monster you just hit cannot hurt you for half a second (with exceptions)

**What happens.** A monster knocked back by your weapon flashes for about 32 frames. During that time the game skips its whole
collision pass: your weapons pass through it **and its body cannot hurt you**. So right after a hit you can walk through it, though the same hit knocks it 32 px away, so walking straight in after a stab usually gives only 0-18 frames inside it.
The exceptions are the monsters that test their touch themselves: the **Ghini** (graveyard ghost), **Wizzrobes**, an **Armos**
still fading in, a **Peahat** in flight, **Patra** while its orbiters live, Bubbles, traps and the boulders. A Ghini or Wizzrobe
still hurts you while it flashes.

**Why, in the code.** `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)]: the timer test returns before
the touch test. The Ghini draws itself through `Ghini_DrawAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L91) · [c](bank4/ghini-armos.c#L61)] (a bare `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)], which never
looks at the monster's timer); the Wizzrobe's own pass skips only the weapons.

`Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)]
```c
    if (!(ObjAttr[monster_index] & ObjAttr_Untouchable)) {
        /* Still flashing from an earlier hit: no test at all this frame. */
        if (ObjInvincibilityTimer[monster_index] != 0) {
            return;
        }
        Boomerang_CheckMonsterCollision(monster_index, Boomerang_Id);
    /* ... */
    }

    *monster_io = monster_index;
    u8 y = Link_CheckMonsterTouch(monster_index);
```
`Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)], `Ghini_DrawAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L91) · [c](bank4/ghini-armos.c#L61)] ([bank4/ghini-armos.c](bank4/ghini-armos.c)),
`Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](bank4/wizzrobe.c#L524)] ([bank4/wizzrobe.c](bank4/wizzrobe.c): "Weapons are skipped while its invincibility timer runs; Link's touch
is not").

**How a player would see it.** Hit a Moblin pinned against a wall (so it can't be pushed away) and walk through it: no damage.
Do the same to a Ghini: damage.
**Interest:** ★★★ practical and has a lookalike twist (Ghini/Wizzrobe).
**Probably known?** The general rule is probably felt by good players; the exceptions are likely new.
**Possible in real play?** in play: in level 2 room $1E, walking into a just-stabbed Goriya kept Link inside it for up to 18 frames unhurt, hurt on the frame its timer ended; a Ghini hurt him with its timer still running in 11 of 12 runs (graveyard ox21).
**Real-play replay:** a replay exists.
**Confidence:** high; seen in play, the Ghini case included (and in real games a flashing Blue Wizzrobe still hurt by touch).

**Second write-up: "Beams, arrows and boomerangs fly through a flashing monster".**

**What happens.** A monster that was just hit is not tested at all while its invincibility timer runs. A shot that
reaches it then does not stop on it: it passes through and can hit the monster behind. (An immune monster, in
contrast, always stops a beam or arrow.)

**Why, in the code.** [bank1/monster-collisions.c](bank1/monster-collisions.c) (excerpt in C41): `if (ObjInvincibilityTimer[...]
!= 0) return` comes before every weapon test, including the ones that end the shot (`SwordShot_HandleBlocked` [[asm](../asm/bank7/sword-shot-magic-shot.asm#L172) · [c](bank7/sword-shot-magic-shot.c#L109)],
the arrow's spark, the boomerang's turn-back).

**How a player would see it.** Hit a monster with the sword at full hearts: the beam made on frame 12 flies through
the flashing monster to the next one in line.

**Interest:** ★★.
**Probably known?** Niche.
**Confidence:** High.

### C41. ★★★ Two weapons on one frame both hurt, and the kill is counted twice

**What happens.** A monster that was just hit flashes and ignores weapons for about 32 frames, but that check is
made once per frame, before any weapon is tested. Every weapon that overlaps it on that frame deals its damage.
If the first one kills it, the second kills it *again*: the kill counters behind the 10th-kill help drop and the
16th-kill fairy both go up by two.

**Why, in the code.** `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)]:

`Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)]
```c
        if (ObjInvincibilityTimer[monster_index] != 0) {
            return;
        }
        Boomerang_CheckMonsterCollision(monster_index, Boomerang_Id);
        monster_index = SwordShot_CheckMonsterCollision(monster_index, SwordShot_Id);
        Bomb_CheckBombOrFireVsMonster(monster_index, FirstBomb_Id);
        Bomb_CheckBombOrFireVsMonster(monster_index, FirstBomb_Id + 1);
        Sword_CheckMonsterCollision(monster_index, Sword_Id);
        Arrow_CheckArrowOrRodVsMonster(monster_index, Arrow_Id);
```
and `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](bank1/weapon-damage-death.c#L120)] (HP is left as it was when HP < damage, so the second
weapon finds it still "alive") / `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)] (`WorldKillCount++; HelpDropCount++ ...`).

Side effect on drops (`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]): the fairy is forced only when
`WorldKillCount == $10` exactly; a double-counted kill can jump 15 -> 17 and the forced fairy never comes (until
Link is hurt and the count resets). The 10-kill help drop uses `>=`, so it only comes sooner.

**How a player would see it.** Combos that land together: sword + rod (C35), bomb blast + magic shot (the docs
record in play: $20 + $40 on one frame), sword + candle fire, boomerang + sword on a Keese or Gel.

**Interest:** ★★★ (damage stacking and drop-counter manipulation, both provable).
**Probably known?** Damage stacking: niche. Double kill count / skipped fairy: likely new.
**Possible in real play?** in play: real games show one monster counted twice by two red-candle fires (Wallmasters, 7x0d), sword + bomb blast (small Digdoggers, 5x24), sword + beam and sword + boomerang. The 15 -> 17 fairy skip needs the count at exactly 15 at that moment and was not seen in play.
**Real-play replay:** a replay exists (clips of real games).
**Confidence:** High; the double count is seen in play, and the fairy skip follows from it (count 15 -> 17, no fairy, when two weapons kill on one frame).

**Second write-up: "Two weapons on the same frame both count, even on a dead monster".**

**What happens.** The flashing timer is checked once, before any weapon is tested. If two of your weapons overlap a monster on
the same frame (sword and beam, two bombs, bomb and sword, rod and its own shot: see C36), **both deal damage**. If the first one
kills it, the second one kills it again: the kill counters go up twice.

**Why, in the code.** `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)] (above): the six weapon tests run
in a row with no timer or "already dead" check between them. `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)] adds to the
counters every time it runs.

`Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)]
```c
void Damage_KillMonster(u8 monster_index /*X*/)
{
    WorldKillCount++;
    if (HelpDropCount < HelpDropKills) {
        HelpDropCount++;
        if (HelpDropCount == HelpDropKills && DamageType == DamageType_Bomb)
            IsHelpDropBomb++;
    }
```
Order tested: boomerang, beam/magic shot, bomb/fire `$10`,
bomb/fire `$11`, sword, arrow/rod.

**How a player would see it.** Damage: a sword stab that lands on the very frame a bomb blasts (or a beam arrives) deals both
hits at once. Counters: a double kill can jump the streak from 15 to 17 and skip the 16th-kill fairy (C53). (Two of your own
bombs can't blast on the same frame: a second bomb is only allowed once the first is already exploding.)
**Interest:** ★★ ("double damage" is a fun clip; the counter skip is subtle).
**Probably known?** Same-frame double hits are probably known to TASers; the double kill-count is likely new.
**Confidence:** high; same-frame sword + bomb kills are seen in play (small Digdoggers in 5x24, each counted twice).

### C42. ★★★ Your own fire (and Ganon) can hurt you through the clock, 1 frame in 33

**What happens.** The clock makes Link invulnerable by adding $10 to his invincibility timer every frame, while the
timer only drops by 1 every other frame. The byte wraps: it reads exactly 0 on one frame in every 33. Monster
touches also test the clock directly, so they never get through, but Link's own candle fire tests only the timer.
(Ganon's touch does too, but a clock can never reach his room: it comes from drops and ends at every room change.)

**Why, in the code.** `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]:
```c
    /* The clock: $10 more invincibility every frame; it drops 1 per 2 frames, so it rises and wraps. */
    if (InvClock)
        ObjInvincibilityTimer[Link_Id] += ClockInvincibility;
```
`Obj_DecInvincibilityTimer` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L119) · [c](bank7/object-stubs-destroy-monster.c#L117)] (even frames only); [bank7/fire.c](bank7/fire.c),
`Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)]: `if (ObjInvincibilityTimer[Link_Id] != 0) return;` (no clock test). A simulation of the two rules
gives a zero every 33 frames once the byte is on that cycle (not from any start: see the correction below). Labels: `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)], `Obj_DecInvincibilityTimer` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L119) · [c](bank7/object-stubs-destroy-monster.c#L117)],
`Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)]; Ganon: `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)] (mechanics.md).

**How a player would see it.** Take the clock, stand in your own candle fire: 33 frames later it burns you and
pushes you back a few pixels, where it should never touch you; hold the direction into it and it burns you again 15, 48, 81 or 114 frames later.

**Interest:** ★★★ (an invincibility item with a hole, proven by arithmetic).
**Probably known?** Likely new.
**Possible in real play?** in play for your own fire: take a clock drop, then stand in your own candle fire; holding the direction into the fire, burns come 15, 48, 81 or 114 frames apart. The Ganon half is not: no clock reaches 9x42.
**Real-play replay:** a replay exists.
**Confidence:** High; seen in play (ox21, red candle, the clock: 80 burns in 48 runs, the first 33 frames after the clock).

**Checked against the code and in play (correction).** "1 frame in 33 from any start" is not right. The clock's add comes before the even-frame decrement and the fire's test, and every burn reloads the timer to $18. From a timer of 0 the first burn comes 33 frames after the clock is taken; after a burn the timer next reads 0 15 or 48 frames later, depending on the frame's parity, and then every 33 frames; Link is burned on whichever of those frames he stands in the fire. The burn's knockback moves him only a few pixels, so holding a direction into the fire walks him back in. Observed in play: ox21, red candle, the clock taken, Up held into the fire: 80 burns in 48 runs, 15, 48, 81 or 114 frames apart, the first 33 frames after the clock. Ganon: moot, the clock is off in his room.

**Second write-up: "The clock does not protect you from your own fire".**

**What happens.** With the clock, the game adds 16 to Link's invincibility timer every frame instead of just "being invincible".
The timer is one byte, so it wraps, and it lands on exactly 0 once every 33 frames. Monsters never notice (their touch test also
checks the clock), but your own **candle fire** only checks the timer: stand in your own fire with the clock running and it can
still burn you.

**Why, in the code.** `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)], and `Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)].

`Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)]
```c
    if (ObjInvincibilityTimer[Link_Id] != 0)
        return;
```

`Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]
```c
    if (InvClock)
        ObjInvincibilityTimer[Link_Id] += ClockInvincibility;
```
Simulated: from a timer of 0 the byte reads 0 on frame
32 and every 33 frames after.

**How a player would see it.** Pick up a clock, light a candle fire, stand in it: the first burn comes 33 frames later, the next 15 or 48 frames
after a burn (by frame parity), then every 33 frames while you stay in it; the knockback is only a few pixels.
**Interest:** ★★ counter-intuitive, easy to show.
**Probably known?** Likely new.
**Confidence:** high; the order (add, then decrement, then the fire's test) is in the code, and in play the burns came 15, 48, 81 or 114 frames apart.

**Second write-up: "The clock would barely work on Ganon".**

**What happens.** Ganon's movement and shooting never test the clock, and his touch test skips the usual clock
check. The clock keeps Link invincible by adding $10 to his invincibility timer each frame; the byte wraps and
is zero on 1 frame in 33, and on that frame Ganon's touch hurts. Moot in practice (no clock can be brought
into his room), but the code clearly never considered it.

**Why, in the code.** `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]:
`if (ObjInvincibilityTimer[Link_Id] == 0) { ... Link_CheckMonsterTouch_NoReset(...); }` (the `_NoReset` entry
skips the clock and stun tests of `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)]).
**Interest:** ★ trivia.
**Probably known?** Likely new.
**Confidence:** High in code; the 1-in-33 figure is the [enemies.md](../docs/enemies.md) observation.

### C43. ★★★ Bombs don't blow monsters away: they push them the way you were facing

**What happens.** Every weapon pushes a monster "the direction the weapon faces", not away from the hit. A bomb faces the way
Link faced when he set it down. So a bomb set while facing up throws **every** monster in the blast upward, including one
standing above the bomb (pushed further away) and one below it (pushed up through the bomb). Fire does the same with the
direction it was thrown. But only a monster walking along that axis, or standing on a grid point, actually moves: one walking across it between grid points just flashes.

**Why, in the code.** `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)] (monster branch), with the bomb's direction from
`Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](bank1/bomb-candle-wield.c#L109)].

`Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)]
```c
    /* A weapon hit the monster: pushed the way the weapon faces. */
    ShoveDir = ObjDir[other_index];
    /* ... */
    ObjShoveDir[attacker_index] = ShoveDir | ShoveDir_NotStarted;
    ObjShoveDistance[attacker_index] = MonsterShoveDistance;
```

`Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](bank1/bomb-candle-wield.c#L109)]
```c
    ObjDir[obj_index] = ObjDir[Link_Id];
```
[`Shove_Begin@MonsterDefender`](../asm/bank1/shove-knockback.asm#L171), `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](bank1/sword-bomb-arrow-collision.c#L92)].

**How a player would see it.** Face up, drop a bomb, step aside; let a monster walk up to it from below. The blast throws it up
over the bomb, not back down.
**Interest:** ★★★ visible, funny, and contradicts intuition.
**Probably known?** Possibly noticed; the "it's your facing" explanation is likely new.
**Possible in real play?** in play: level 8 room $5E, bombs set facing each way among Blue Darknuts: each was pushed the way Link faced in 60 of 60 hits, 43 of them on Darknuts behind the bomb (pushed toward and through it); 27 of 28 crossing the push axis between grid points did not move.
**Real-play replay:** a replay exists.
**Confidence:** high; seen in play.

### C44. ★★ The damage chart has some strange numbers in it

**What happens.** Every monster's contact damage comes from one byte per object type. Some lookalikes hit very differently,
and a few small monsters hit as hard as the big ones:
- Ganon's touch is 4 hearts, and so is the **Red Wizzrobe's beam** (object `$59`); the Blue Wizzrobe's beam is 2.
- Gibdo (2 hearts) hits four times as hard as a Stalfos (half a heart).
- Pols Voice, the little hopping rabbit, does 2 hearts: as much as a Blue Darknut, a Gohma or Patra.
- The small Digdoggers that split off do 2 hearts, the same as the big one.
- Red Goriya half a heart, Blue Goriya 1; Red Darknut 1, Blue 2; Lynel `$02` 1, Lynel `$01` 2.
- Bubbles, the whirlwind, the pond fairy, Zelda and the old men are listed at 0, but only Bubbles and the whirlwind ever touch Link (the fairy and Zelda run no touch test, and Link can't get close enough to an old man); see C46: zero is not harmless.

**Why, in the code.** `Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)]; the table is `Damage_ObjTypeDamageToLink` [[asm](../asm/bank1/monster-collisions.asm#L200)]
([asm/bank1/monster-collisions.asm](../asm/bank1/monster-collisions.asm)): low nibble whole hearts, high nibble `$80` = half a heart.

`Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)]
```c
    u8 damage = Damage_ObjTypeDamageToLink[ObjType[attacker_index]];
    DamageHearts = damage & DamageHeartsMask;
    DamageFraction = damage & DamageFractionMask;
```
`Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)], `Damage_ObjTypeDamageToLink` [[asm](../asm/bank1/monster-collisions.asm#L200)]; the Red Wizzrobe shoots `$59` in `Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](bank4/wizzrobe.c#L507)]
([bank4/wizzrobe.c](bank4/wizzrobe.c)), the Blue one `$58` in `Wizzrobe_ShootMagicShot58` [[asm](../asm/bank4/wizzrobe.asm#L523) · [c](bank4/wizzrobe.c#L404)].

**How a player would see it.** Take one Red Wizzrobe beam with no ring and no magic shield: 4 hearts gone, the same as
walking into Ganon. Let a Pols Voice touch you vs a Stalfos.

**Interest:** ★★ a quick "damage tier list" graphic; the Red Wizzrobe = Ganon fact is the hook.
**Probably known?** The chart is on fan wikis; the Wizzrobe beam equalling Ganon is probably niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** high; in real games the `$59` spell took 4 hearts without a ring (11 hits) and the `$58` spell 2 (29 hits), and the only 0-damage touches were Bubbles and the whirlwind.

### C45. ★★ The Red Wizzrobe's spell does twice the Blue one's damage

**What happens.** Blue Wizzrobe: touch 2 hearts, spell 2 hearts. Red Wizzrobe: touch 1 heart, spell **4 hearts**
(before rings). The weaker-bodied Wizzrobe has the strongest regular projectile in the game.

**Why, in the code:** [asm/bank1/monster-collisions.asm](../asm/bank1/monster-collisions.asm), the table `Damage_ObjTypeDamageToLink` [[asm](../asm/bank1/monster-collisions.asm#L200)]:
```
; Wizzrobe $23 2, $24 1 ...
; Magic shot $58 2, $59 4; shot $5A 4; monster arrow $5B 1/2; monster boomerang $5C 1
.BYTE $02, $04, $04, $80, $01
```
and [bank4/wizzrobe.c](bank4/wizzrobe.c): the blue casts `MonsterMagicShot` ($58), the red `MonsterMagicShot2` ($59).
`Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](bank4/wizzrobe.c#L507)], `Wizzrobe_ShootMagicShot58` [[asm](../asm/bank4/wizzrobe.asm#L523) · [c](bank4/wizzrobe.c#L404)].

**How a player would see it.** Take a red spell with no ring: 4 hearts gone.
**Interest:** ★★ a damage-table oddity.
**Probably known?** Known to wiki readers; surprising to most players.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High; in play the red spell took 4 hearts (11 hits without a ring, 1 heart with the red ring).

### C46. ★★ Zero-damage hits still count as getting hurt

**What happens.** A Bubble's touch does 0 damage, but it still knocks you back, plays the hurt sound, gives you invincibility
frames, and **wipes your no-damage kill streak** (the 10th-kill drop and the 16th-kill fairy, see C53). Being picked up by the
whirlwind goes through the same "harm" routine, so a recorder warp also wipes your streak (silently: the hurt sound is skipped
for the whirlwind only).

**Why, in the code.** `Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)] then `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]. Every touch goes through
both, whatever the damage; the streak counters are zeroed before the damage is even looked at.

`Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)]
```c
    Shove_Begin(attacker_index);        /* $20 pixels away; invincibility timer $18 */
```

`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]
```c
    if (ObjType[attacker_index] != Whirlwind)
        Sample_Play(Sample_Hurt);
    /* ... */
    for (;;) {
        WorldKillCount = 0;
        HelpDropCount = 0;
        IsHelpDropBomb = false;
```
`Link_HarmByObjType` [[asm](../asm/bank1/link-collision-harm.asm#L164) · [c](bank1/link-collision-harm.c#L113)], [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210); the whirlwind: `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)] ([bank1/whirlwind.c](bank1/whirlwind.c)).

**How a player would see it.** Bump a Bubble: Link flinches and is pushed back as if hit, with no heart lost.
**Interest:** ★★ (the whirlwind reset is the surprising half).
**Probably known?** Bubble knockback is known; that it resets the drop counters, and that the whirlwind does too, probably niche.
**Possible in real play?** in play: touch a Bubble or board the whirlwind.
**Real-play replay:** a replay exists.
**Confidence:** high.

**Second write-up: "A Bubble touch resets your 10-kill bomb and 16-kill fairy streaks".**

**What happens.** A Bubble's touch takes away the sword (or gives it back), does 0 damage, but still goes
through the full "Link was harmed" path: hurt sound, knockback, invincibility, and the reset of the kill
counters behind the 10th-kill help drop and the 16th-kill fairy.

**Why, in the code.** `Bubble_Update` [[asm](../asm/bank4/bubble-keese.asm#L93) · [c](bank4/bubble-keese.c#L76)] calls `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)];
damage byte $00 for Bubbles; the reset is in [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210) (enemies.md "Bubble").
**Interest:** ★★ ties a harmless monster to the drop system.
**Probably known?** Niche.
**Confidence:** High.

**Second write-up: ""Being hurt" resets the drop counters even at zero damage".**

**What happens.** Every harm, including 0-damage touches (Bubbles, the whirlwind), a hit the ring reduces to almost
nothing and your own candle fire, zeroes the kill streak behind the 10th-kill help drop and the fairy. A touch
that is not tested (invincible, clock) resets nothing.

**Why, in the code.** `Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]:
*(code excerpt same as the main write-up's, omitted)*
Related: the bomb help drop needs the *10th* kill itself to be a bomb kill
(`Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)]: `if (HelpDropCount == HelpDropKills && DamageType == DamageType_Bomb)`).

**Interest:** ★★ (drop rules with exact code).  **Probably known?** Drop counters known to runners; the 0-damage
resets niche.  **Confidence:** High.

### C47. ★★ Who backs off after hitting you

**What happens.** After a monster touches Link it turns around, unless its type has the "keep going" attribute. Lynels, Moblins,
Goriyas, Octoroks, Leevers, Zols, Gels, Peahats, Armos and Lanmola back off; Darknuts, Stalfos, Gibdos, Ropes, Keese, Wizzrobes and
most dungeon monsters keep coming. The Vire is excluded by name. A diagonal flier (Peahat) "turns around" to a pure horizontal
direction, because the reverse routine only looks at its lowest direction bit.

**Why, in the code.** `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)]; `Obj_TypeAttributes` [[asm](../asm/bank7/object-update-table.asm#L70)] bit `$80`
([asm/bank7/object-update-table.asm](../asm/bank7/object-update-table.asm)); `Dir_GetOpposite` [[asm](../asm/bank1/qspeed-direction-math.asm#L137) · [c](bank1/qspeed-direction-math.c#L59)].

`Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)]
```c
        if (ObjAttr[attacker_index] & ObjAttr_NoTurnAround)
            return;
        if (ObjType[attacker_index] == Vire)
            return;
        u8 dir_index;
        ObjDir[attacker_index] = Dir_GetOpposite(ObjDir[attacker_index], &dir_index);
```
`Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)], `Obj_TypeAttributes` [[asm](../asm/bank7/object-update-table.asm#L70)], `Dir_GetOpposite` [[asm](../asm/bank1/qspeed-direction-math.asm#L137) · [c](bank1/qspeed-direction-math.c#L59)] (index of the lowest set bit).

**How a player would see it.** Let an Octorok bump you: it walks away. Let a Darknut bump you: it keeps pushing in.
A Peahat flying up-right that hits you leaves flying straight left.
**Interest:** ★★ a clean lookalike comparison.
**Probably known?** Niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** high; in play the backing-off types reversed and the others kept their direction (Peahats 22 of 23 reversed, a diagonal one to the opposite of its horizontal part).

### C48. ★★ Contact needs more than half a sprite of overlap; your own fire is the exception

**What happens.** Link and a monster only touch when their middles are less than 9 pixels apart on both axes: two 16x16 sprites
can overlap by 7 pixels each way without contact. Weapon boxes (distance from the weapon's point to the monster's middle):
sword/rod 12 across x 16 along, beam/magic 12, arrow 11, boomerang 10, fire 14, bomb blast **24** (a 48x48 square). Your own
candle fire touches you at 14 pixels, the biggest hurtbox in the game against Link.

**Why, in the code.** `Collision_TestPointsWithThresholds` [[asm](../asm/bank1/object-overlap-test.asm#L98) · [c](bank1/object-overlap-test.c#L83)]; [bank1/link-collision-harm.c](bank1/link-collision-harm.c)
(`TouchDistance 9`); [bank7/fire.c](bank7/fire.c) (`FireContactRange 0x0E`); [bank1/sword-bomb-arrow-collision.c](bank1/sword-bomb-arrow-collision.c) (the weapon thresholds).

`Collision_TestPointsWithThresholds` [[asm](../asm/bank1/object-overlap-test.asm#L98) · [c](bank1/object-overlap-test.c#L83)]
```c
    u8 dx = Point1X - Point2X;
    DistanceX = Math_Abs(dx, dx & SignBit);
    if (DistanceX >= ThresholdX)
        return Collided;
```

`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]
```c
    if (!Collision_TestPoints(TouchDistance, &weapon_index))
```

`Fire_Update` [[asm](../asm/bank7/fire.asm#L44) · [c](bank7/fire.c#L41)]
```c
    if (!Collision_TestPoints(FireContactRange, &unused_y))
```

`Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](bank1/sword-bomb-arrow-collision.c#L92)]
```c
        ThresholdX = BombHitDistance;
```

**How a player would see it.** Walk into the edge of a monster sprite: nothing until you're half inside it. Brush past your own
fire at a distance that a monster would never reach you.
**Interest:** ★★ (good overlay graphic: the 9x9 core vs 16x16 sprites).
**Probably known?** Small contact boxes are known to speedrunners; exact numbers and the fire comparison probably not.
**Possible in real play?** in play.
**Confidence:** high.

### C49. ★★ Fireballs freeze for 15 frames before flying, already deadly

**What happens.** A fireball (statues, Zora, Aquamentus, Manhandla, Gohma, Gleeok, Ganon) aims at Link's *real*
position on its first frame, then sits still for 15 more frames, drawn and able to hit, then flies in a straight
line. Standing next to a Zora doesn't dodge it; standing next to a statue does, because a statue doesn't fire while Link is that close (C109). Statue and Zora fireballs aren't counted against the
4-shot cap; the only limit is free slots.

**Why, in the code:** `Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](bank4/monster-shots-fireballs.c#L190)]:

`Fireball_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L286) · [c](bank4/monster-shots-fireballs.c#L190)]
```c
    if (ObjState[fireball_index] == 0) {
    /* ... */
        ObjState[fireball_index] = ShotState_Flying;
        ObjTimer[fireball_index] = FireballWaitTime;
        return;
    }

    if (ObjTimer[fireball_index] == 0) {
    /* ... */
    MonsterShot_CheckLinkCollision(fireball_index);
```
`Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](bank4/monster-shots-fireballs.c#L37)], `MonsterShot_Destroy` [[asm](../asm/bank4/monster-shots-fireballs.asm#L189) · [c](bank4/monster-shots-fireballs.c#L120)].

**Interest:** ★★ explains "I wasn't even near it".
**Probably known?** The pause is visible; that it can hit during it is less known.
**Possible in real play?** in play: in level 2 room $4F, 86 statue fireballs each sat on their start point for 17 frames from the frame they appeared (creation, the aim frame, then the hold) before flying.
**Confidence:** High.

### C50. ★ Monsters in their spawn cloud or death sparkle are ghosts both ways

**What happens.** While the puff of smoke plays (and while the death sparkle plays) a monster is not tested at all: it can't hurt
you and you can't hurt it. The first puff lasts as many frames as the monster's slot number, so monsters later in the room's list
appear later. Octoroks and Ghinis wait (slot + 1) x 16 frames instead: the sixth Octorok of a room waits about 2 seconds.

**Why, in the code.** `Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](bank7/object-update-table.c#L26)]; `Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](bank7/object-init-table.c#L30)].

`Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](bank7/object-update-table.c#L26)]
```c
    /* The spawn cloud or the death sparkle: only that. */
    if (ObjMetastate[obj_index] != Metastate_Normal) {
        Obj_UpdateMetastate(obj_index);
        return;
    }
```

`Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](bank7/object-init-table.c#L30)]
```c
    if (type != Armos && type != FlyingGhini && type < FlyingRock)
        ObjTimer[obj_index] = obj_index;    /* replaces the 7 Obj_Update stored */
```
`Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](bank7/object-update-table.c#L26)], [`Obj_Init@NormalSpawn`](../asm/bank7/object-init-table.asm#L122), `Octorok_InitFast` [[asm](../asm/bank4/zora-ow-inits.asm#L219) · [c](bank4/zora-ow-inits.c#L156)] (the `(slot+1)*$10`), [`Mode5Play_UpdateWorld@LoopObject`](../asm/bank7/mode5-play-update.asm#L198).

**How a player would see it.** Enter an Octorok screen: they pop in one by one, a fixed order every time.
**Interest:** ★ (the staggered Octoroks are a nice visual).
**Probably known?** Known in feel.
**Possible in real play?** in play.
**Confidence:** high.

### C51. ★ Blocked shots always bounce partly up (a table read off its end)

**What happens.** A shot you parry drifts 2 px/frame the way Link faces, plus 1 px sideways, for 16 frames. The
X-step table has only two entries; for Link facing left or right the code reads past it into the Y table, which
happens to give sensible values (-2, +2). Net effect: parried shots always drift upward a little when Link faces
left or right.

**Why, in the code:** `MonsterShot_Bounce` [[asm](../asm/bank4/monster-shots-fireballs.asm#L209) · [c](bank4/monster-shots-fireballs.c#L148)] ("Quirk kept: the X steps of Link facing
left and right are read past the end of MonsterShot_BounceStepsX, from MonsterShot_BounceStepsY ($FE, $02)"):
```
MonsterShot_BounceStepsX: .BYTE $01, $FF              ; up, down (left, right: next table)
MonsterShot_BounceStepsY: .BYTE $FE, $02, $FF, $FF    ; up -2, down +2, left -1, right -1
```

**Interest:** ★ code-curiosity.
**Probably known?** New.
**Possible in real play?** in play: parry a shot while facing left or right.
**Confidence:** High.

---

## Drops and kill counters

### C52. ★★★ What drops is never random; only *whether* something drops

**What happens.** A dying monster belongs to one of four drop groups. The item is fixed by a global kill cycle that counts 0-9
(it advances on almost every death and survives rooms, damage and death; only a console reset clears it). The random number only
decides yes or no (31%, 59%, 41%, 41% by group). Lookalikes are in different groups:
- group 0 (weak, 31%): red Octorok, red Tektite, red Moblin, Blue Leever, **Blue Wizzrobe**;
- group 1 (59%): Ghinis, blue Tektite, Red Leever, Zol, Rope, Stalfos, Wallmaster, Pols Voice;
- group 2 (41%, the only one with bombs): blue Octorok, blue Moblin, Lynel `$01`, Vire, **Red Goriya**, **Red Darknut**, Red Wizzrobe, Gibdo;
- group 3 (41%, hearts and fairies, never bombs or clocks): everything else: Lynel `$02`, **Blue Goriya**, **Blue Darknut**, Zora, Peahat, bosses.

| group / cycle | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | heart | rupee | heart | rupee | fairy | rupee | heart | heart | rupee | rupee |
| 1 | 5 rupees | rupee | heart | rupee | 5 rupees | heart | clock | rupee | rupee | rupee |
| 2 | heart | bomb | rupee | clock | rupee | heart | bomb | rupee | bomb | heart |
| 3 | heart | heart | fairy | rupee | heart | fairy | heart | heart | heart | rupee |

**Why, in the code.** `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]; `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)] (advances
the cycle first, so a death with the cycle on N uses column N+1).

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    DropItemId = Drop_ItemTable[(u8)(Drop_GroupRowOffsets[DropGroup] + WorldKillCycle)];
    /* ... */
    } else if (Random[item_index] >= Drop_GroupRates[DropGroup]) {
        Obj_DestroyMonster_Bank4(item_index);     /* the roll failed: no drop */
        return;
    }
```
`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)], `Drop_ItemTable` [[asm](../asm/bank4/drop-items.asm#L132)], `Drop_GroupRates` [[asm](../asm/bank4/drop-items.asm#L122)], `Drop_Group0Types` [[asm](../asm/bank4/drop-items.asm#L100)]-`Drop_Group2Types` [[asm](../asm/bank4/drop-items.asm#L111)], `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)].

**How a player would see it.** Count kills: the item sequence for a group repeats every 10 deaths. A Blue Goriya never drops
a bomb; a Red one does on columns 1, 6, 8.
**Interest:** ★★★ (the classic "drop table" segment; the lookalike groups are good B-roll).
**Probably known?** Known in drop-mechanics circles.
**Possible in real play?** in play.
**Confidence:** high.

**Second write-up: "Lookalikes with different loot: blue Goriya / blue Darknut never drop bombs or clocks".**

**What happens.** Drops come from four groups. The red Goriya and red Darknut are listed in group 2 (the only
one with bombs, and one of two with clocks). Their blue twins are in no list at all and fall through to group 3
(hearts, fairies, rupees). So a blue Goriya can drop a fairy but never a bomb; a red one can drop a bomb but
never a fairy (outside the forced drops).

**Why, in the code.** `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]:
```c
    if (!TypeInList(type, Drop_Group0Types, Group0TypeCount)) {
        DropGroup++;
        if (!TypeInList(type, Drop_Group1Types, Group1TypeCount)) {
            DropGroup++;
            if (!TypeInList(type, Drop_Group2Types, Group2TypeCount))
                DropGroup++;                 /* every other type */
        }
    }
```
Tables (enemies.md "Drop tables"): group 2 = heart, bomb, rupee, clock, rupee, heart, bomb, rupee, bomb, heart;
group 3 = heart, heart, fairy, rupee, heart, fairy, heart, heart, heart, rupee. Both groups roll at 104/256.

**How a player would see it.** Farming bombs in a Goriya dungeon: only the red ones help.
**Interest:** ★★ lookalike difference with a practical use.
**Probably known?** Niche (drop-table fans know the groups).
**Confidence:** High.

### C53. ★★★ The 10th-kill drop, the 16th-kill fairy, and what "without getting hurt" means

**What happens.** Two counters run alongside the cycle:
- **Help drop**: after 10 kills without being hurt, the next drop is forced to **5 rupees**, or a **bomb** if (and only if) the
  kill that made it exactly 10 was a bomb blast. If that 10th kill is a monster that never drops (Keese, Gel, Like-Like, Armos),
  the forced drop waits for the next monster that can drop.
- **Fairy**: a death that finishes while the no-damage count reads **exactly 16** drops a fairy, beating everything else.
  The fairy (and the help drop) reset the help counter, so the forced drops land on kills 10, 16 (fairy), 26, 36, ...
- The count is one byte and is never capped: after 256 more kills it reads 16 again (kill 272 gives another fairy).
- "Hurt" means any call to the harm routine: monster touch or shot, your own candle fire, a Bubble (0 damage), the whirlwind
  (C46). Shield blocks, room changes, time and the clock do **not** reset it.

**Why, in the code.** `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)] (counting, see C41) and [bank4/drop-items.c](bank4/drop-items.c),
`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]:

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    if (WorldKillCount == FairyKillCount)
        forced_item = Item_Fairy;
    else if (HelpDropCount >= HelpDropKillCount)
        forced_item = IsHelpDropBomb ? Item_Bomb : Item_FiveRupees;
    else
        forced = false;

    if (forced) {
        DropItemId = forced_item;
        HelpDropCount = 0;
        IsHelpDropBomb = 0;
```
`Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](bank4/drop-items.c#L115)], [`Link_BeHarmed@ResetHelp`](../asm/bank1/link-collision-harm.asm#L210).

**How a player would see it.** Kill 10 monsters cleanly, the 10th with a bomb: a bomb drops, no roll. Keep going without a
scratch: the 16th drops a fairy.
**Interest:** ★★★ (the 10th-kill bomb is in the brief; the 16-kill fairy and the 272 wrap are the extras).
**Probably known?** The 10-kill rule is known to drop-mechanic fans; the fairy at 16 is niche; the 272 wrap likely new.
**Possible in real play?** in play (the kill-272 wrap needs 256 more clean kills; the old man's boomerang (C55) gets there fast).
**Real-play replay:** a replay exists.
**Confidence:** high.

**Second write-up: "The 10th-kill help drop survives no-drop kills".**

**What happens.** The help-drop counter goes up at the killing blow for every monster, but monsters that never
drop (Keese, Gels, Like-Likes, Armos, Lanmola tail segments) free their slot before the drop code looks at the
counter. A forced drop "earned" on such a kill stays pending and comes out of the next monster that can drop.
A 16th kill on a no-drop monster, however, simply loses the fairy.

**Why, in the code.** `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]:

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    if (TypeInList(type, Drop_NoDropTypes, NoDropTypeCount)) {
        Obj_DestroyMonster_Bank4(item_index);
        return;
    }
    /* ... */
    if (WorldKillCount == FairyKillCount)
        forced_item = Item_Fairy;
    else if (HelpDropCount >= HelpDropKillCount)
        forced_item = IsHelpDropBomb ? Item_Bomb : Item_FiveRupees;
```
**Interest:** ★★ refinement of the famous 10th-kill rule.
**Probably known?** Niche.
**Confidence:** High.

### C54. ★★★ Fairy jackpot: deaths that don't count

**What happens.** Some deaths happen without a "kill": they don't add to the count, but each one still runs the drop check
when its sparkle ends. If the count reads exactly 16 then, **every one of them drops a fairy**. Three sources:
- **The graveyard** (ox20, ox21, ox30, ox31, ox40, ox41): killing the Ghini kills every flying ghost from the gravestones at once.
Push gravestones from the side to fill the screen with ghosts (see C106; a ghost woken by pushing up lands on Link and wipes the streak), and make the Ghini your 16th clean kill: Ghini + every ghost = fairies. The ghosts can't be killed, so the 15 clean kills have to come from other screens.
  Even without the setup, each ghost rolls a group-1 drop (59%): a loot shower.
- **Ringleader rooms**: killing the monster in slot 1 kills the rest (2x5e five Red Goriyas, 6x78 five Red Wizzrobes; 7x6a has
  Keese, which never drop). The followers' deaths add nothing, so if the leader is kill #16, the leader and all four followers
  drop fairies. Without the setup: four extra group-2 rolls (bombs on the right cycle).
- A **Dodongo** dies without counting, too (C55).

**Why, in the code.** `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](bank4/ghini-armos.c#L39)], sets the ghosts' metastate directly; the ringleader secret does
the same ([asm/bank5/underworld-secrets.asm](../asm/bank5/underworld-secrets.asm), `Secret_Trigger2Ringleader` [[asm](../asm/bank5/underworld-secrets.asm#L176) · [c](bank5/underworld-secrets.c#L164)]: `LDA #$10 / STA ObjMetastate+1,Y`); neither calls
`Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)]. `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)] then sends each through `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)], which does not change `WorldKillCount`.

`Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](bank4/ghini-armos.c#L39)]
```c
    /* Dying: every flying Ghini in slots $0B down to 1 dies with it. */
    for (u8 slot = LastMonster_Id; slot != 0; slot--)
        if (ObjType[slot] == FlyingGhini)
            ObjMetastate[slot] = FlyingGhiniDying;
```
`Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](bank4/ghini-armos.c#L39)], `Secret_Trigger2Ringleader` [[asm](../asm/bank5/underworld-secrets.asm#L176) · [c](bank5/underworld-secrets.c#L164)], `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)], `Drop_SetUpItem@LookUpItem` [[asm](../asm/bank4/drop-items.asm#L216) · [c](bank4/drop-items.c#L115)] ("every death that ends while
it reads $10 gives a fairy").

**How a player would see it.** Arrive at a graveyard with 15 clean kills, wake six ghosts from the side, kill the Ghini: seven fairies.
**Interest:** ★★★ big visual payoff, provable from code.
**Probably known?** Likely new (the ghost loot shower may be noticed).
**Possible in real play?** in play, with care: a graveyard screen (e.g. ox21) or 2x5e/6x78, arriving with exactly 15 clean kills from other screens (the ghosts can't be killed), waking the ghosts from the side (from below one lands on Link and wipes the streak).
**Real-play replay:** a replay exists.
**Confidence:** high on the mechanism: in play (ox21) the Ghini and every ghost out died together, the count rose by 1 only and each death rolled its own drop; the full jackpot (15 clean kills carried in) was not played through.
Ringleader order: the followers die only once the leader's sparkle has ended (slot 1 holds
a type below `$53` until then).

**Second write-up: "Kill the Ghini and every ghost dies with it, each rolling its own drop".**

**What happens.** Flying Ghinis (from gravestones) can't be hit by anything. When the room's ground Ghini dies,
every flying Ghini dies in the same frame, and each one goes through the normal drop roll (group 1, 59%),
though none counts toward the help-drop counters. A ghost still fading in at that moment survives, and after
the Ghini is dead, new ghosts are immortal until you leave.

**Why, in the code.** `Ghini_Update` [[asm](../asm/bank4/ghini-armos.asm#L56) · [c](bank4/ghini-armos.c#L39)]:
*(code excerpt same as the main write-up's, omitted)*
**How a player would see it.** In ox20/ox21/ox30/ox31/ox40/ox41: touch gravestones to release several ghosts,
then kill the Ghini: a burst of drops.
**Interest:** ★★★ ghost farming.
**Probably known?** The chain kill: common. The per-ghost drop roll and the immortal-late-ghost case: niche.
**Confidence:** High.

### C55. ★★★ The old man is a kill-counter piñata

**What happens.** Hitting a dungeon old man (or the Grumble Goriya) "kills" him as far as the counters know: he has 0 HP, so
every hit runs the full kill routine (death sound included), then his update just un-kills him and turns on the fire traps. Each
sword hit adds 1 to both streak counters (one per ~32 frames: the hit also starts his flashing). The **boomerang** sets no
flashing, so it adds 1 **every frame** it overlaps him. A player can top up the help counter to 10 (next monster drops 5 rupees,
or a bomb if the 10th "kill" was a bomb blast), or count up to 15 and make the next monster's death a fairy, as long as the
fireballs don't touch him (any harm resets everything).

**Why, in the code.** `Person_SetUpWithFires` [[asm](../asm/bank1/cave-init-person-text.asm#L304) · [c](bank1/cave-init-person-text.c#L140)] (HP 0); [bank1/underworld-person-update.c](bank1/underworld-person-update.c),
`Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](bank1/underworld-person-update.c#L76)]; `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](bank1/weapon-damage-death.c#L120)] (HP 0 dies to any damage, even the boomerang's 0).

`Person_SetUpWithFires` [[asm](../asm/bank1/cave-init-person-text.asm#L304) · [c](bank1/cave-init-person-text.c#L140)]
```c
    ObjHP[person_index] = 0;
```

`Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](bank1/underworld-person-update.c#L76)]
```c
    Collision_CheckMonsterVsWeaponsAndLink(&obj_index, &y);
    if (ObjMetastate[Person_Id] != Metastate_Normal) {
        IsPersonFireballsEnabled = ObjMetastate[Person_Id];
        ObjMetastate[Person_Id] = Metastate_Normal;
    }
```
`Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)], `Grumble_Update_Full` [[asm](../asm/bank1/grumble-goriya.asm#L41) · [c](bank1/grumble-goriya.c#L24)].

**How a player would see it.** Hit the old man: the "monster died" jingle plays and the fires start shooting. Use the boomerang
on him a few times, leave, kill one monster: guaranteed 5 rupees.
**Interest:** ★★★ (silly and provable; doubles as a tool).
**Probably known?** Likely new (hitting the old man for fireballs is known; the kill counting is not).
**Possible in real play?** in play: any dungeon old man (e.g. 1x41) or the 7x28 Goriya; without the magic shield his fireballs usually break the streak before 10 stabs, so two boomerang throws (7 kills each) are surer.
**Confidence:** high on the counting: in play (1x41, wooden sword) each stab counted one kill, about 32 frames apart, and each boomerang throw 6-8. Without the magic shield his fireballs ended a stab streak after 1-15 kills (5 of 30 streaks reached 10); with it after 1-34 (13 of 30), still a hit about every 500 frames.

### C56. ★★★ Wooden-sword Zols always come back; so do split Vires

**What happens.** A Zol hit for less than its $20 HP (wooden sword, its beam, fire) splits into two Gels. The
split is not a kill, the child Gels are not counted when they die, and the split *adds* one to the room's
monster count. So when you leave, the room is banked as "nothing killed" and all the Zols are back next time.
The same goes for Vires: the two red Keese a Vire splits into don't count either. Kill a Zol outright (white
sword or better) and it is banked normally.

**Why, in the code:** `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](bank4/zol-gel.c#L106)]:
```c
    RoomObjCount++;                             /* one Zol becomes two Gels */
    Obj_DestroyMonster(zol_index);              /* keeps the slot's position, direction and offset */
```
`Vire_Update` [[asm](../asm/bank4/vire.asm#L51) · [c](bank4/vire.c#L27)]: `RoomObjCount++; Obj_DestroyMonster(vire_index);` then two `RedKeese`. And
[asm/bank7/object-update-table.asm](../asm/bank7/object-update-table.asm), `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)]: types $5D, $14 (child Gel) and $1C (red Keese) skip
`INC RoomKillCount`. [`Vire_Update@SplitUp`](../asm/bank4/vire.asm#L61), `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](bank5/room-history-uw.c#L77)].

**How a player would see it.** In Q1 level 3 room 3x7b (six Zols), clear it with the wooden sword, step out and
back: six Zols. With the white sword: gone.
**Interest:** ★★★ a real annoyance with a precise cause.
**Probably known?** Players notice Zol rooms refill; the reason is likely new.
**Possible in real play?** in play: 3x7b with the wooden sword.
**Real-play replay:** a replay exists.
**Confidence:** High; [mechanics.md](../docs/mechanics.md) states the same.

**Second write-up: "The Vire's bats and the Zol's Gels are "free" kills".**

**What happens.** The red Keese a Vire splits into and the Gels a Zol splits into do not advance the global drop cycle, and do
not count toward clearing the room, but they **do** count toward the no-damage streak (they die by weapon). So they are free
streak kills that don't spend your drop cycle. On the other side, a split Vire or Zol is never a kill: a room of split Vires
or Zols is never banked as cleared and comes back full. (A Vire or Zol killed outright, by a strong enough hit, does count.)

**Why, in the code.** `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)]; `Vire_Update` [[asm](../asm/bank4/vire.asm#L51) · [c](bank4/vire.c#L27)].

`Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)]
```c
        if (type != DeadDummy && type != ChildGel && type != RedKeese) {
            u8 cycle = WorldKillCycle + 1;
            if (cycle == KillCycleLength)
                cycle = 0;
            WorldKillCycle = cycle;
            if (ObjType[obj_index] != Zora)
                RoomKillCount++;
        }
```
Type `$1C` (red Keese) is in no room list: only Vires make it.

**How a player would see it.** Note the cycle, split a Vire, kill both bats, kill a regular monster: it drops from the very
next column, as if the bats never died.
**Interest:** ★★ (useful for drop manipulation).
**Probably known?** Likely new.
**Confidence:** high.

### C57. ★★ How to lose the 16th-kill fairy for the whole streak

**What happens.** The fairy check is made when a death sparkle **ends** (about 19 frames after the hit), not when you hit.
And a monster type that never drops is thrown away before the check. So:
- kill #16 is a Keese, Gel, Like-Like or Armos: no fairy, the count goes on to 17, and there is no fairy for the rest of the
  streak (until 272);
- kill #17 lands within ~19 frames of #16: the 16th's sparkle reads 17: no fairy;
- a double kill (C41) skips from 15 to 17.
Four Keese in every cellar make this an easy trap.

**Why, in the code.** `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]: the no-drop exit comes first.

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    if (TypeInList(type, Drop_NoDropTypes, NoDropTypeCount)) {
        Obj_DestroyMonster_Bank4(item_index);
        return;
    }
```
`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)], `Drop_NoDropTypes` [[asm](../asm/bank4/drop-items.asm#L96)], `Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)], `Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](bank4/ghini-armos.c#L191)] (a dying Armos becomes the dead
dummy, [bank4/ghini-armos.c](bank4/ghini-armos.c)).

**How a player would see it.** 15 clean kills, then a cellar: the Keese takes the 16th and no fairy ever comes.
**Interest:** ★★ the "why didn't I get my fairy" segment.
**Probably known?** Likely new.
**Possible in real play?** in play: a Keese, Gel, Like-Like or Armos as the 16th clean kill.
**Real-play replay:** a replay exists.
**Confidence:** high.

### C58. ★★ One Stalfos (or Gibdo) per room never drops anything

**What happens.** The monster in slot 1 of a room is the one that can carry the room's item. If it is a Stalfos or Gibdo it
never drops anything, **whether or not the room has an item**. A pending 10th-kill drop skips it and waits for the next
death, but if it is the 16th clean kill the fairy is lost (the next kill makes 17, C57). You can also grab the carried item off its back without killing it.

**Why, in the code.** `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)] (slot test before the counters are read); the carry is
`Item_MoveAndDrawRoomItem` [[asm](../asm/bank7/room-item-draw.asm#L65) · [c](bank7/room-item-draw.c#L68)] / `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](bank1/take-item.c#L105)].

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    if (item_index == RoomItemCarrier_Id && (type == Stalfos || type == Gibdo)) {
        Obj_DestroyMonster_Bank4(item_index);
        return;
    }
```
`Drop_SetUpItem@Found` [[asm](../asm/bank4/drop-items.asm#L206) · [c](bank4/drop-items.c#L109)], `Item_DrawRoomItemOnMonster` [[asm](../asm/bank7/room-item-draw.asm#L46) · [c](bank7/room-item-draw.c#L46)], `Item_TryTakeRoomItem` [[asm](../asm/bank1/take-item.asm#L173) · [c](bank1/take-item.c#L105)] (range test only: carrier alive or not).

**How a player would see it.** In any Stalfos room, the first Stalfos to appear never leaves a heart or rupee.
**Interest:** ★★.
**Probably known?** Item-carrying Stalfos are known; the "never drops even without an item" rule is probably niche.
**Possible in real play?** in play: in real games 144 deaths of a slot-1 Stalfos or Gibdo dropped nothing every time; one was kill 16 (a Gibdo, 5x66) and no fairy came.
**Real-play replay:** a replay exists.
**Confidence:** high.

### C59. ★★ Take one rupee from a rupee room, and the other nine are gone for good

**What happens.** The dungeon "ten rupees" rooms: touching any rupee sets the room's monster count to 0, so the room is saved as
cleared when you leave. The stash type is non-recurring, so the room never makes it again. Leave after one rupee and you lose
nine. A stash left completely untouched comes back.

**Why, in the code.** `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](bank1/trap-rupee-stash.c#L175)].

`RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](bank1/trap-rupee-stash.c#L175)]
```c
    if (Distance(ObjY[Link_Id], ObjY[rupee_index]) < RupeeTouchDistance
        && Distance(ObjX[Link_Id], ObjX[rupee_index]) < RupeeTouchDistance) {
        Item_TakeOneRupee();
        Obj_DestroyMonster(rupee_index);
        RoomObjCount = 0;
        return;
    }
```
`RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](bank1/trap-rupee-stash.c#L175)], `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](bank5/room-history-uw.c#L77)], `RoomHistory_ModifyObjCountUW` [[asm](../asm/bank5/room-history-uw.asm#L50) · [c](bank5/room-history-uw.c#L41)] (non-recurring types `$32`-`$48`).

**How a player would see it.** Grab one rupee, step out and back in: empty room.
**Interest:** ★★.
**Probably known?** Possibly known to completionists; niche.
**Possible in real play?** in play: 7x08 in Q1.
**Real-play replay:** a replay exists.
**Confidence:** high.

**Second write-up: "The ten-rupee room: touch one and the rest are forfeit".**

**What happens.** The dungeon "rupee stash" room makes ten rupees in a diamond. Taking any single rupee marks the
room as cleared, so if you leave before taking all ten, the rest are gone for good. Take none and leave, and all
ten wait for you.

**Why, in the code.** `RupeeStash_Update_Full` [[asm](../asm/bank1/trap-rupee-stash.asm#L338) · [c](bank1/trap-rupee-stash.c#L175)]:
*(code excerpt same as the main write-up's, omitted)*
**Interest:** ★★ **Probably known?** Niche. **Confidence:** High (room-history consequence per
[mechanics.md](../docs/mechanics.md); seen in play in 7x08: one rupee taken, out and back, the room is empty).

### C60. ★★ Armos never drop anything, but they count for the streak

**What happens.** A killed Armos turns into a "dead dummy" object, which is on the no-drop list and doesn't advance the drop
cycle or the room's kill count. But the kill itself went through the normal kill routine, so it counts toward the 10-kill and
16-kill streak, and can swallow a forced drop's timing (C57).

**Why, in the code.** `Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](bank4/ghini-armos.c#L191)].

`Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](bank4/ghini-armos.c#L191)]
```c
    Collision_CheckMonsterVsWeaponsAndLink(&armos_index, &unused_y);
    if (ObjMetastate[armos_index] != Metastate_Normal)
        ObjType[armos_index] = DeadDummy;
```
`Obj_EndMetastate` [[asm](../asm/bank7/object-update-table.asm#L310) · [c](bank7/object-update-table.c#L188)], `Drop_NoDropTypes` [[asm](../asm/bank4/drop-items.asm#L96)].

**How a player would see it.** Armos fields never leave items.
**Interest:** ★ (★★ with the fairy-loss angle).
**Probably known?** "Armos don't drop" is likely known; the counter side is not.
**Possible in real play?** in play.
**Confidence:** high.

**Second write-up: "Armos never drop anything, and don't move the drop table".**

**What happens.** A dying Armos is immediately turned into a "dead dummy", a no-drop type that also doesn't
advance the drop cycle or the room count. The kill does count toward the 10-kill help drop, so Armos kills can
"charge" a forced drop that then comes from the next ordinary monster. Each Armos's speed is a coin flip at
wake-up: 0.5 or 1.5 px/f (as fast as Link). Their hidden stairs aren't saved: they reappear every time.

**Why, in the code.** `Armos_DrawAndCheckCollisions` [[asm](../asm/bank4/ghini-armos.asm#L332) · [c](bank4/ghini-armos.c#L191)]:
*(code excerpt same as the main write-up's, omitted)*
and `Armos_InitOrFlyingGhiniFadeIn` [[asm](../asm/bank4/ghini-armos.asm#L154) · [c](bank4/ghini-armos.c#L99)]: `ObjQSpeedFrac = Random[statue_index + 1] < ArmosSpeedRoll ? $20 : $60;`.
**Interest:** ★★ "why Armos never give anything".
**Probably known?** No-drop: niche. Help-counter charging: likely new.
**Confidence:** High.

### C61. ★ Killing Ganon's blue form counts as a kill

**What happens.** When Ganon's HP runs out he doesn't die: he turns brown for the silver arrow. But the sword hit that emptied
his HP went through the normal kill routine first, so it counts as a kill for the streak counters, then Ganon's code undoes the
death.

**Why, in the code.** `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)].

`Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]
```c
    Sword_CheckMonsterCollision(ganon_index, Sword_Id);
    if (ObjMetastate[ganon_index] != Metastate_Normal) {
        /* HP used up: instead of dying he turns brown (his "death" was still counted as a kill). */
        ObjHP[ganon_index] = GanonStartHp;
        ObjState[ganon_index]--;             /* $FF */
```
`Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)].

**How a player would see it.** Not visibly (no drops in 9x42).
**Interest:** ★ trivia.
**Probably known?** Likely new; irrelevant in play.
**Possible in real play?** in play: every Ganon fight (not visible).
**Confidence:** high.

### C62. ★ A flashing drop can't be taken, and drops last about 8.5 seconds

**What happens.** A new drop flashes and cannot be taken for its first ~32 frames, then lasts ~510 frames in all. It keeps aging
while Link is frozen (picking up an item, talking), and nothing can take it then.

**Why, in the code.** `Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](bank4/drop-items.c#L151)]; `Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](bank1/take-item.c#L126)].

`Drop_UpdateItem` [[asm](../asm/bank4/drop-items.asm#L297) · [c](bank4/drop-items.c#L151)]
```c
    if (FrameCounter & 1)
        Item_ObjItemLifetime[item_index]--;
    if (Item_ObjItemLifetime[item_index] == 0) {
```

`Item_TryTake` [[asm](../asm/bank1/take-item.asm#L206) · [c](bank1/take-item.c#L126)]
```c
    if (Item_ObjItemLifetime[item_index] >= ItemTakeLifetime)
        return;                         /* inlined here: asm:Item_Take_Return, as below */
```

**How a player would see it.** Rush onto a fresh drop: you pass over it.
**Interest:** ★.
**Probably known?** Known.
**Possible in real play?** in play.
**Confidence:** high.

---

## Monsters

#### Goriyas

### C63. ★★★ Blue Goriyas throw on a timer; red Goriyas throw on a dice roll

**What happens.** Both colours only consider throwing while they are "facing you" (see C69). A blue Goriya
then throws on the first frame its cool-down timer is zero while its "wants to shoot" flag (set at the last grid
point) is still up: at the turn, or mid-square the moment the cool-down ends. A red Goriya also needs a lucky random byte on that frame: 2 chances in 256 per frame. So blue
Goriyas throw constantly and predictably (48, 80 or 112 frames after each catch); red ones throw rarely, and at a random moment while
they walk toward you.

**Why, in the code.** `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](bank4/goriya.c#L103)]:
```c
    if (type == BlueGoriya) {
        /* no random roll */
    } else if (type == RedGoriya) {
        u8 roll = Random[walker_index];
        if (roll != RedGoriyaThrowRoll1 && roll != RedGoriyaThrowRoll2)
            return;
    } else {
        return;
    }
    /* ... */
    if (ObjTimer[goriya_index] != 0)
        return;
```
The cool-down comes from the catch (`Boomerang_UpdateSlowAndReturn` [[asm](../asm/bank7/boomerang-return-draw.asm#L52) · [c](bank7/boomerang-return-draw.c#L47)]):
`wait = random < $30 ? $30 : random < $70 ? $50 : $70` frames (19% / 25% / 56%). "Wants to shoot" is set
only on a grid point (every 16 px, i.e. every 32 frames at the Goriya's 0.5 px/f) and kept until the next one.

**How a player would see it.** Blue: a throw on almost every square it walks toward you once 0.8-1.9 s have
passed since it caught the last one, at the turn or mid-square as the cool-down ends. Red: in any one 32-frame square of "wanting",
the chance of a throw is about 22% by the code (19% measured in play over 59 real entries), at an unpredictable frame. The RNG is a 15-bit LFSR whose
8-bit windows are evenly spread (each byte value appears 128 times in its 32767-frame period), so 2/256 is exact.

**Interest:** ★★★ a well-known observation, now with the exact numbers and the reason (timer vs. roll).
**Probably known?** The feel is known; the 2/256 roll on two magic values and the 48/80/112-frame cool-down are likely new.
**Possible in real play?** in play: red Goriyas about 1 throw per 5 squares facing you (19% measured, not 22%); blue ones 48, 80 or 112 frames after a catch.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C64. ★★★ Kill a Goriya while its boomerang is out and the room "loses" a shot forever

**What happens.** Monsters may have at most 4 counted shots (boomerangs, arrows, rocks, sword and magic
beams; not fireballs) in the air at once. When a Goriya dies while its boomerang is out, the game deletes the
boomerang but forgets to give the shot back. Each such kill permanently uses up one of the room's four shot
slots until you leave. Kill four waiting Goriyas this way and no monster left in the room can throw a
boomerang, arrow or rock or fire a beam (fireballs are not counted and still fly).

**Why, in the code.** `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)]:
```c
    if ((type == BlueGoriya || type == RedGoriya) && (ObjState[monster_index] & GoriyaState_WaitingForBoomerang)) {
        y = ObjRefId[monster_index];
        ObjType[y] = 0;
    }
```
versus the normal catch, which calls `MonsterShot_DestroyCounted` [[asm](../asm/bank4/monster-shots-fireballs.asm#L198) · [c](bank4/monster-shots-fireballs.c#L134)] (`MonsterShotCount--`),
and the cap in `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](bank4/shoot-helpers-candle.c#L45)]:
`if (MonsterShotCount >= MaxMonsterShots) return false;`. Room entry zeroes the count ($0300-$051F clear).

**How a player would see it.** Goriyas stand still while their boomerang is out, which is exactly when players
kill them. In 2x1e (five red Goriyas): kill four mid-throw and the fifth walks at you but never throws.
Leave and re-enter: they throw again.

**Interest:** ★★★ a real leak that normal play triggers all the time.
**Probably known?** Likely new (enemies.md documents it; players don't).
**Possible in real play?** in play (from a real 2x1e entry, wooden sword): 2x1e or 7x69; kill Goriyas while their boomerangs are out; a kill on the catch frame doesn't count. (No real game shows Goriyas in 7x0a.)
**Real-play replay:** a replay exists.
**Confidence:** High. In play, four kills of waiting Goriyas from a real 2x1e entry left the shot count at 4 with no boomerang on screen, and the last Goriya never threw in the 2400 frames that followed.

**Second write-up: "Kill a Goriya while its boomerang is out, and the room loses a shot forever".**

**What happens.** A room can have at most 4 counted monster shots in the air (rocks, arrows, boomerangs, beams). If you kill a
Goriya while its boomerang is flying, the game deletes the boomerang by zeroing its type, without giving the shot back to the
counter. Do it four times in one visit and **no monster in that room can shoot again** until you leave (Goriyas stop throwing).

**Why, in the code.** `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)] (the delete) vs
`Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](bank4/shoot-helpers-candle.c#L45)] (the count) and `MonsterShot_DestroyCounted` [[asm](../asm/bank4/monster-shots-fireballs.asm#L198) · [c](bank4/monster-shots-fireballs.c#L134)] (the normal return).
*(code excerpt same as the main write-up's, omitted)*
`Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)], `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](bank4/shoot-helpers-candle.c#L45)], `MonsterShot_DestroyCounted` [[asm](../asm/bank4/monster-shots-fireballs.asm#L198) · [c](bank4/monster-shots-fireballs.c#L134)] (`DEC MonsterShotCount`).
`MonsterShotCount` (`$34C`) is cleared only by room entry.

**How a player would see it.** In a Goriya room with 5+ Goriyas, kill four of them mid-throw: the survivors walk around and
never throw again. Re-enter the room: they throw normally.
**Interest:** ★★★ (a clean, visible bug next to the Goriya throw rule).
**Probably known?** Likely new.
**Confidence:** High; confirmed in play in 2x1e (see the main write-up). A kill on the frame of the catch costs nothing, because the catch has already given the shot back.

### C65. ★★★ Hit a Goriya while its boomerang is out: it doesn't flinch... until it catches it

**What happens.** A Goriya waiting for its boomerang returns from its update before the movement code, and
the movement code is what plays knockback. Your hit is registered (damage, invincibility flash), the
knockback is queued, and nothing moves. When the boomerang comes back, the Goriya is released and on the next
frame finally slides back the full 64 pixels.

**Why, in the code.** `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]:
```c
    bool next_is_armos = ObjType[goriya_index + 1] == Armos;
    bool waiting = ObjState[goriya_index] & GoriyaState_WaitingForBoomerang;
    if (!next_is_armos && waiting)
        return;

    Walker_Move(goriya_index);
```
`Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)] just sets `ObjShoveDir`/`ObjShoveDistance`;
`Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](bank7/walker-move.c#L34)] is what runs `Shove_Update` [[asm](../asm/bank7/shove.asm#L55) · [c](bank7/shove.c#L28)].

**How a player would see it.** Stab a Goriya mid-throw: it stays put while flashing; up to a second later, as
it catches the boomerang, it suddenly flies backward. (If the knockback is across its facing and it is between
grid points, the first `Shove_Update` [[asm](../asm/bank7/shove.asm#L55) · [c](bank7/shove.c#L28)] cancels it instead.)

**Interest:** ★★★ a delayed-reaction glitch anyone can reproduce in level 1.
**Probably known?** Likely new.
**Possible in real play?** partly in play: for hits along its facing (or on a grid point); a side hit between grid points loses the knockback (5 of 29 hits).
**Real-play replay:** a replay exists.
**Confidence:** High. In play, all 29 hits on waiting Goriyas held them still until the catch; the 24 along the Goriya's facing then slid it 60-68 px (less into blocks), and the 5 across its facing between grid points lost the knockback.

### C66. ★★★ Goriya dead code (b): a fossil of an older Goriya AI

**What happens.** An unreferenced routine sets a wander turn rate of $70 for blue Goriyas and $A0 for
everything else, and refuses to move a monster whose state has bit 7 set, which is precisely the Goriya's
"waiting for my boomerang" flag. In other words: at some point Goriyas were plain wanderers (like Moblins and
Octoroks), blue ones turning toward you less often than red ones. The shipped Goriya uses its own "face the
target when within $51 px" routine instead.

**Why, in the code.** `Unused_Wanderer_SetTurnRateByType` [[asm](../asm/bank4/walker-wanderer-common.asm#L199) · [c](bank4/walker-wanderer-common.c#L161)]:

`Unused_Wanderer_SetTurnRateByType` [[asm](../asm/bank4/walker-wanderer-common.asm#L199) · [c](bank4/walker-wanderer-common.c#L161)]
```c
    bool blue_goriya = ObjType[wanderer_index] == BlueGoriya;
    Wanderer_ObjTurnRate[wanderer_index] = blue_goriya ? UnusedBlueGoriyaTurnRate : UnusedOtherTurnRate;
    if ((s8)ObjState[wanderer_index] < 0)   /* ObjState bit 7 set: nothing */
        return;
    Wanderer_MoveAndTurn(wanderer_index);    /* falls in */
```
Next to it, also unreferenced: `Unused_Walker_InitWithTimer80` [[asm](../asm/bank4/walker-wanderer-common.asm#L98) · [c](bank4/walker-wanderer-common.c#L82)].

**How a player would see it.** Never. Interesting as design archaeology: the red Goriya's octorok-style
turning (rate $A0, the Moblin's) and a calmer blue.
**Interest:** ★★★ dead code with a story.
**Probably known?** Likely new.
**Confidence:** High that it is dead; the "older AI" reading is an inference.

### C67. ★★ Goriya dead code (a): a check for a Link state that never exists

**What happens.** Every grid point, before aiming, the Goriya (and the generic wanderer) asks "is Link's state
$FF?" and if so skips aiming and goes straight to throwing. No code ever gives Link state $FF, so the branch is
never taken. It looks like a leftover "Link is gone / dead: stop tracking him" switch.

**Why, in the code.** `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]:
```c
        if (ObjState[Link_Id] == LinkState_Impossible) {
            Walker_SetInputDirAndTryThrowBoomerang(goriya_index);
            return;
        }
```
The asm notes: "Never true: no code sets bit 7 of Link's state. Slot 0 only gets 0, $10 and $40 stored, bits
$20 and $30 ORed in, and the steps $11, $21." The same dead test sits in [bank4/walker-wanderer-common.c](bank4/walker-wanderer-common.c),
`Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](bank4/walker-wanderer-common.c#L212)].

**How a player would see it.** Never; it is a proof-in-code item.
**Interest:** ★★ this is very likely the "Goriya dead code" players talk about.
**Probably known?** Niche (disassembly readers).
**Confidence:** High.

**Second write-up: "Shared wanderer AI carries an impossible test (the Goriya's dead code is everyone's)".**

**What happens.** The "turn toward the target" decision used by Octoroks, Moblins, Stalfos, Zols, Gels, Vires,
Like-Likes and others includes a check that Link's state isn't $FF, a value no code ever gives him. It's the
same dead test found in the Goriya, living in the shared wanderer too. Nearby there is a whole unused
entry point, `Unused_Wanderer_SetTurnRateByType` [[asm](../asm/bank4/walker-wanderer-common.asm#L199) · [c](bank4/walker-wanderer-common.c#L161)], with a special turn rate ($70) for the blue Goriya.

**Why, in the code:** `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](bank4/walker-wanderer-common.c#L212)]:

`Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](bank4/walker-wanderer-common.c#L212)]
```c
    /* The Link state test is never true: no code gives Link state $FF (see Goriya_Update). */
    bool homing = Wanderer_ObjTurnRate[wanderer_index] >= Random[wanderer_index + 1]
                  && ObjState[Link_Id] != LinkState_Impossible;
```

**Interest:** ★ extends the Goriya dead-code finding (shared code).
**Probably known?** New.
**Confidence:** High.

### C68. ★★ Goriya dead code (d): the "Armos exemption" reads the wrong slot, and never matters

**What happens.** The "wait while the boomerang is out" test is meant to be skipped for Armos (which share the
Goriya's walking routine). The code checks the type of the *next* object slot, not this one. It never matters:
Armos never set that state bit, and Armos (overworld) and Goriyas (dungeons) never share a room. A real
off-by-one that is harmless by luck.

**Why, in the code.** `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]: `bool next_is_armos = ObjType[goriya_index + 1] == Armos;`
(asm: `LDA ObjType+1, X` / `CMP #$1E`).

**Interest:** ★★ a textbook off-by-one in a famous enemy.
**Probably known?** Likely new.
**Confidence:** High.

### C69. ★★ Goriyas, Lynels and Armos "lock on" within 81 pixels, along the longer axis only

**What happens.** At every grid point a Goriya measures its distance to you on both axes. If the longer one is
under 81 px it turns to face you along that axis, with no randomness. It throws along that facing whether or
not you are actually on its line, so many Goriya boomerangs are near-misses that fly past you. Followed from
behind within range, a Goriya always turns back at you at its next grid point. The boomerang ignores tiles:
only the room's edge stops it.

**Why, in the code.** `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]:
```c
        bool use_vertical = dy >= dx;
        u8 distance = use_vertical ? dy : dx;
        u8 dir_toward_target = use_vertical ? dir_y : dir_x;

        Shooter_ObjWantsToShoot[goriya_index] = false;
        if (distance < GoriyaSightRange) {
            Shooter_ObjWantsToShoot[goriya_index] = true;
            ObjDir[goriya_index] = dir_toward_target;
        }
```
Lynel (`Lynel_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L69) · [c](bank4/moblin-lynel-shooting.c#L41)]) and Armos (`Armos_Update` [[asm](../asm/bank4/ghini-armos.asm#L304) · [c](bank4/ghini-armos.c#L175)]) call it too.

**How a player would see it.** Armos and Lynels relentlessly re-face you when near; a Goriya standing diagonally
from you throws "past" you.
**Interest:** ★★ explains why Armos feel aggressive and Goriya throws often whiff.
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High.

**Second write-up: "Lynels "lock on" from 81 pixels away and re-arm on every square".**

**What happens.** Lynels don't use the wanderer AI: they borrow the Goriya's. At every grid point, if the chase
target is within $51 (81) pixels on the *longer* axis, the Lynel turns to face it along that axis and wants to
shoot, whether or not it is lined up. So a blue Lynel near you fires again after every square it walks. Since it
faces along the longer axis, standing diagonally off its line makes it fire beside you (a tie picks vertical).

**Why, in the code:** `Lynel_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L69) · [c](bank4/moblin-lynel-shooting.c#L41)] calls `Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]; [bank4/goriya.c](bank4/goriya.c):

`Goriya_Update` [[asm](../asm/bank4/goriya.asm#L45) · [c](bank4/goriya.c#L38)]
```c
        /* The longer axis decides; vertical on a tie. */
        bool use_vertical = dy >= dx;
        u8 distance = use_vertical ? dy : dx;
        u8 dir_toward_target = use_vertical ? dir_y : dir_x;

        Shooter_ObjWantsToShoot[goriya_index] = false;
        if (distance < GoriyaSightRange) {
            Shooter_ObjWantsToShoot[goriya_index] = true;
            ObjDir[goriya_index] = dir_toward_target;
        }
```

**How a player would see it.** A blue Lynel within about 5 squares stops to throw a sword every square it
walks; Moblins and Octoroks only after turning.
**Interest:** ★★ explains why Lynels feel so aggressive.
**Probably known?** Niche.
**Confidence:** High.

### C70. ★ Goriya dead code (c): the throw's random cool-down is always thrown away

**What happens.** When a Goriya throws, the code sets its timer to a random 0-63 frames. But a Goriya does
nothing at all until the boomerang is caught, and the catch overwrites that timer with 48, 80 or 112 frames.
The first value can never matter (not even for the death sparkle, which ignores the timer on its first step).

**Why, in the code.** [bank4/goriya.c](bank4/goriya.c), end of `Walker_SetInputDirAndTryThrowBoomerang` [[asm](../asm/bank4/goriya.asm#L156) · [c](bank4/goriya.c#L103)]:
`ObjTimer[goriya_index] = Random[goriya_index] & GoriyaThrowDelayMask;` and the catch in
[`Boomerang_UpdateSlowAndReturn@MonsterCatches`](../asm/bank7/boomerang-return-draw.asm#L141): `ObjTimer[ObjRefId[...]] = wait;`.

**How a player would see it.** Never.
**Interest:** ★ a dead store, good as a one-liner in a dead-code montage.
**Probably known?** Likely new.
**Confidence:** High.

#### Octoroks, Moblins, Lynels, Stalfos and Ropes

### C71. ★★★ Blue shooters fire at the corner; red shooters roll dice (the Goriya rule applies to everyone)

**What happens.** The Blue/Red Goriya throw rule (C63) generalises. One shared routine runs the shot of every
walking shooter. The blue Moblin, blue Lynel and both blue Octoroks look at their "wants to shoot" flag every
frame, so they fire right where they turn. The red ones (and the Q2 Stalfos) look only on frames where their
random byte is $F8 or more (8 in 256). The flag is set by a turn and cleared at the next grid point without one,
so a red Octorok/Moblin gets one roll per frame for the next 32 frames (16 for fast Octoroks). It fires after
about 44% of the turns whose flag survives to the next square (about 25% for the fast ones; consecutive random bytes share 7 bits, so lucky frames come in clusters), and from some random point along the next square, not at the
corner.

**Why, in the code:** `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](bank4/moblin-lynel-shooting.c#L58)]:

`Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](bank4/moblin-lynel-shooting.c#L58)]
```c
    bool every_frame = type == BlueMoblin || type == BlueLynel || type == BlueOctorok || type == BlueFastOctorok;
    if (!every_frame && ObjShootTimer[shooter_index] == 0 && Random[shooter_index] < LuckyShootRoll)
        return;
    /* ... */
    if (ObjInvincibilityTimer[shooter_index] != 0) {
        timer = 0;                                      /* just hit: the shot is cancelled */
    } else if (ObjShootTimer[shooter_index] != 0) {
        timer = ObjShootTimer[shooter_index] - 1;
    } else if (Shooter_ObjWantsToShoot[shooter_index]) {
        timer = ShootSequenceTime;
    /* ... */
    } else if (timer == ShootTime) {
```
`Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](bank4/stalfos.c#L28)] repeats the same body inline with the `$F8` gate (Q2 only). The flag:
`Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](bank4/walker-wanderer-common.c#L212)] (set on a turn, cleared on a grid point without one).

**How a player would see it.** Watch a blue Moblin: it turns, stops, fires, every time. A red Moblin turns,
walks a few steps, *then* stops and fires, or doesn't.

**Interest:** ★★★ same story as the Goriya, now proven for four more monsters.
**Probably known?** "Blue ones shoot more" is known; the corner-versus-mid-square pattern is likely new.
**Possible in real play?** partly in play: the blue rule holds; red shooters set the "wants to shoot" flag on about 29% of grid decisions (31% for red Moblins) in play, and the 44% figure holds only when the flag survives to a shot.
**In play:** measured over 227 real entries, a red slow Octorok shot after about 29% of the grid decisions that set its flag (31% for red Moblins, 25% for fast red Octoroks) and 44% of the flags that survived to the stop; some turns get a second decision on the same grid point that usually clears the flag.
**Real-play replay:** a replay exists.
**Confidence:** High for the gate. The 44% and 25% are counted over the game's full random cycle (43.7% per 32-frame window, 25.0% per 16-frame one) and match play per surviving flag.

### C72. ★★ A shooter you hit forgets its shot, and the 48-frame stop is a free target

**What happens.** Every walking shooter that starts a shot stands completely still for 48 frames: 32 before the shot and 16 after
(the shot leaves 32 frames in). Hitting it during the first 32 frames (anything that starts its invincibility) resets the timer
to 0, the shot is never fired and it walks on at once. A boomerang stun only holds it (the timer runs on). For the red shooters this only takes effect on a frame the timer is running,
which it always is during the stop.

**Why, in the code:** `Shooter_RunShootTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L96) · [c](bank4/moblin-lynel-shooting.c#L58)] (above): `if
(ObjInvincibilityTimer[s] != 0) timer = 0;`, and `ObjQSpeedFrac = 0` while the timer runs.

**How a player would see it.** A Moblin or Octorok that stops walking is about to shoot; stab it and no arrow
or rock comes.
**Interest:** ★★ practical.
**Probably known?** The pause is known; the cancel is niche.
**Possible in real play?** in play.
**Confidence:** High.

### C73. ★★ Octorok rocks hit walls; Moblin arrows and Lynel swords fly over trees and rocks

**What happens.** Of the straight shots only the Octorok's rock (and the unused type $54) test the tile ahead and
break on it. Arrows, sword shots and Wizzrobe spells ignore tiles and fly until the room edge. Arrows also fly at
2 pixels per frame, slower than the 3 of rocks and swords.

**Why, in the code:** `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](bank4/monster-shots-fireballs.c#L57)]:

`MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](bank4/monster-shots-fireballs.c#L57)]
```c
    bool tile_shot = ObjType[shot_index] < Fireball;    /* FlyingRock or $54 */
    if (!tile_shot || ObjTimer[shot_index] == 0) {
        if (tile_shot && Tile_GetAheadOfObj(shot_index) >= RoomFirstUnwalkableTile) {
            MonsterShot_Destroy(shot_index);
            return;
        }
```
`MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](bank4/moblin-lynel-shooting.c#L121)] has no tile test at all (`ArrowQSpeed` $80).

**How a player would see it.** Hide behind a tree from an Octorok: safe. From a Moblin: not safe.
**Interest:** ★★ concrete, visible.
**Probably known?** Partly known by feel.
**Possible in real play?** in play.
**Confidence:** High.

### C74. ★★ Ropes still "watch" you under the clock

**What happens.** A Rope rushes at 1.5 px/frame when Link lines up within 8 pixels of its row or column, using
Link's real position. With the clock (or while stunned) it can't move, but the line-up test still runs: a
frozen Rope still snaps to face Link and switches to rush speed, ready to charge the moment the stun ends. A
rush has no time limit; it ends only when a wall turns it.

**Why, in the code:** `Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](bank4/rope.c#L43)]:

`Rope_Update` [[asm](../asm/bank4/rope.asm#L51) · [c](bank4/rope.c#L43)]
```c
    bool frozen = InvClock != 0 || ObjStunTimer[rope_index] != 0;
    if (!frozen) {
        rope_index = Walker_Move(rope_index);
    /* ... */
    if (facing != ObjDir[rope_index])
        ObjQSpeedFrac[rope_index] = RopeWalkQSpeed;     /* this ends a rush */

    if (ObjQSpeedFrac[rope_index] == RopeWalkQSpeed && ObjGridOffset[rope_index] == 0) {
        u8 dx = ObjX[Link_Id] - ObjX[rope_index];
        u8 dy = ObjY[Link_Id] - ObjY[rope_index];
        if (Math_Abs(dx, (s8)dx < 0) < InLineDistance) {
    /* ... */
            ObjQSpeedFrac[rope_index] = RopeRushQSpeed;
        } else if (Math_Abs(dy, (s8)dy < 0) < InLineDistance) {
```
Also in this routine: Q2 Ropes have 4x the HP ($40 vs $10) and flash a new palette every frame
(`Rope_Init` [[asm](../asm/bank4/rope.asm#L32) · [c](bank4/rope.c#L26)], [`Rope_Update@Animate`](../asm/bank4/rope.asm#L125)).

**How a player would see it.** Boomerang a Rope, then walk across its row: it turns to face you while stunned.
**Interest:** ★★ visible quirk.
**Probably known?** Niche.
**Possible in real play?** in play: boomerang a Rope, or a clock drop in a Rope room.
**Confidence:** High.

### C75. ★ The red fast Octorok starts out slower than its blue twin

**What happens.** Both fast Octoroks are initialised at 0.75 px/frame; the update writes the real 1 px/frame
speed only inside the shooting routine, which a red Octorok enters only on its 8-in-256 lucky frames. So a red
fast Octorok creeps at 0.75 until its first lucky roll (about half a second on average), while the blue one is
at full speed from its first frame.

**Why, in the code:** `Octorok_InitFast` [[asm](../asm/bank4/zora-ow-inits.asm#L219) · [c](bank4/zora-ow-inits.c#L156)] (`FastOctorokQSpeed` $30) and
`Octorok_Update` [[asm](../asm/bank4/octorok.asm#L48) · [c](bank4/octorok.c#L30)] ("The walking q-speed is stored only when Shooter_RunShootTimer passes its
random gate (every frame for the blue ones); until then the init's speed stays").

**Interest:** ★ small but provable.
**Probably known?** New.
**Possible in real play?** in play.
**Confidence:** High.

### C76. ★ Checked side notes: Stalfos, Moldorm/Lanmola room counts, the Zora spawn search, Like-Like sprites

- **Like-Like:** nothing to add here beyond its use of the same "draw over Link" sprite
  pair as the Wallmaster (`Sprite_DrawObjMirroredOverLink` [[asm](../asm/bank4/push-block.asm#L218) · [c](bank4/push-block.c#L196)], [bank4/push-block.c](bank4/push-block.c)).
- **Stalfos (Q1):** a plain wanderer; the only oddity is that it can't drop anything when in slot 1 because it
  carries the room item. In Q2 it fires 2-heart sword beams with the red-shooter gate (C71).
- **Moldorm's `RoomObjCount = 8` (not 10):** no effect, because one Moldorm kill already marks the room cleared
  (non-recurring boss type). Same for the Lanmola.
- **Zora spawn search:** it tries 13 random bytes per frame, but the first lies one past the 13-byte register and
  always reads 0, so it really tries 12; two water tiles ($8D, $91) never qualify (`Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](bank4/zora-ow-inits.c#L53)]). Minor.

**Interest:** ★ (side notes checked and judged minor).
**Possible in real play?** in play: each note describes what ordinary play does (the Moldorm count has no visible effect).

#### Darknuts and Gibdos

### C77. ★★★ "Don't chase Darknuts", proven: following one on its line makes it turn and face you

**What happens.** Darknuts walk the grid and decide only at grid points (every 16 px; every 32 frames for a
red one). If you are within 8 px of its column (or row), it rolls against a turn rate of 128: on 129 rolls in
256 it turns to face you along that line. At 0.5 px/f a grid point usually gets two rolls, so a Darknut you
chase from behind on its line turns its shield to you at roughly 3 grid points in 4. Off its line (more than
8 px to the side), it can only turn 90° when it comes level with you, and otherwise turns only when its random
0-255-frame turn timer runs out.

**Why, in the code.** `Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](bank4/walker-wanderer-common.c#L212)]:
```c
    bool homing = Wanderer_ObjTurnRate[wanderer_index] >= Random[wanderer_index + 1]
                  && ObjState[Link_Id] != LinkState_Impossible;
    if (homing) {
        if (SignedDistance(ChaseTargetX - ObjX[wanderer_index]) < LinedUpRange) {
            TurnVertically(wanderer_index);
            return wanderer_index;
        }
        if (SignedDistance(ChaseTargetY - ObjY[wanderer_index]) < LinedUpRange) {
            TurnHorizontally(wanderer_index);
            return wanderer_index;
        }
    }
```
Darknut passes $80: `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](bank4/darknut-gibdo.c#L61)]. The shield is
`Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](bank1/weapon-damage-death.c#L88)] ([`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157)):
`if (both_dirs == Dir_Vertical || both_dirs == Dir_Horizontal) { parry; return; }` — a hit is blocked only
when your weapon points exactly opposite to the Darknut's facing.

**How a player would see it.** Chase one down a corridor and it spins around into you, shield first. Approach
diagonally (off both its row and column), let it walk past, then hit it from the side or behind. One wrinkle:
for up to 70 frames at a time all wanderers steer at a "mirror" point (255−X, 255−Y) instead of you
([`Mode5Play_UpdateWorld@UpdateWeapons`](../asm/bank7/mode5-play-update.asm#L154)), which is why they sometimes ignore you.

**Interest:** ★★★ the well-known "don't chase Darknuts" advice, with the exact rule.
**Probably known?** The advice is common; the proof and the 129/256 + 8-pixel window are new.
**Possible in real play?** in play.
**Confidence:** High.

### C78. ★★★ The Darknut shield is just "opposite directions", and it covers bombs too

**What happens.** The shield check compares directions only, for every weapon: a bomb placed while you face a
Darknut head-on is "parried" (no damage, though the blast still knocks it back); the same bomb placed while you
face sideways hurts it. Sword, beam and the Magic Rod's swing all count as "sword" and can hurt it from the side
or behind; arrows, boomerang, fire and the rod's magic shot are refused outright. The code also zeroes its stun
timer every frame, belt and braces, since the boomerang is already refused.

**Why, in the code.** `Darknut_Init` [[asm](../asm/bank4/darknut-gibdo.asm#L44) · [c](bank4/darknut-gibdo.c#L29)]: mask $F6 lets only damage type 1
(sword class) and 8 (bomb) through. `Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](bank4/darknut-gibdo.c#L61)]: `ObjStunTimer[darknut_index] = 0;` after the collision
check. Bomb: `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](bank1/sword-bomb-arrow-collision.c#L92)]
calls `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](bank1/weapon-damage-death.c#L88)] (parry test on the bomb's direction = Link's facing when placed) and then
`if (!(ObjInvincibilityMask[monster_index] & DamageType)) Shove_Begin(monster_index);` regardless of the parry.

**How a player would see it.** Bomb a Darknut while looking straight at it: it gets shoved but takes nothing.
Turn sideways before dropping the bomb and it takes the full $40 (enough to kill a red Darknut outright).
**Interest:** ★★ counter-intuitive bomb rule; rod vs Darknut is a nice extra.
**Probably known?** The bomb-direction rule is likely new.
**Possible in real play?** in play (30 real entries): any bomb placed while Link faced opposite to the Darknut's facing at the blast is parried, even behind it.
**Real-play replay:** a replay exists.
**Confidence:** High.

**Second write-up: "Bombs can be blocked by a Darknut's shield, silently".**

**What happens.** A Darknut's shield is a direction test: a hit whose direction is exactly opposite the Darknut's is refused. A
bomb's "direction" is the way Link faced when he dropped it. So the natural play (face the oncoming Darknut, drop a bomb in its
path) is the one case that does **nothing**: the bomb is refused, with no clink (bombs never play the parry sound), yet the
Darknut is still knocked back and starts flashing, so it looks like a hit.

**Why, in the code.** `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](bank1/weapon-damage-death.c#L88)]; the knockback afterwards in

`Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](bank1/weapon-damage-death.c#L88)]
```c
    } else if (type == RedDarknut || type == BlueDarknut) {
        u8 both_dirs = ObjDir[weapon_index] | ObjDir[monster_index];
        if (both_dirs == Dir_Vertical || both_dirs == Dir_Horizontal) {
            Damage_PlayParryTuneUnlessBombOrFire();
            return;
        }
    }
```

`Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](bank1/sword-bomb-arrow-collision.c#L92)]
```c
    if (!(ObjInvincibilityMask[monster_index] & DamageType))
        Shove_Begin(monster_index);
```
[`Damage_HandleWeaponHit@CheckDarknut`](../asm/bank1/weapon-damage-death.asm#L157), `Damage_PlayParryTuneUnlessBombOrFire` [[asm](../asm/bank1/weapon-damage-death.asm#L199) · [c](bank1/weapon-damage-death.c#L145)].

**How a player would see it.** Face down at a Darknut walking up toward you, drop a bomb in front: it is thrown back but loses no
HP. Turn sideways before dropping the next bomb: it dies.
**Interest:** ★★★ (ties into "don't chase Darknuts").
**Probably known?** Likely new; the common belief is "bombs hit Darknuts from any side".
**Confidence:** High. In play (30 real entries, 204 blasts), all 145 blasts with the Darknut facing opposite to the bomb's direction did no damage, shoved it with 32 frames of invincibility and played no tune; 82 of those Darknuts faced away from the bomb, having walked past it toward Link.

**Second write-up: "A Darknut's "shield" checks the weapon's direction, not where it hits".**

**What happens.** A Darknut blocks any sword-class or bomb hit whose *stored direction* is exactly opposite to
its facing. The sword, rod and bomb store Link's facing, not the side they hit from. So: (a) a Darknut walking
down at a Link who faces down (his back to it) and swings the rod is hit by the wind-up (C34), unblocked,
straight in its face. (b) A bomb placed while Link faced the Darknut's front fails even if the blast catches it
from the side, and it still gets knocked back and made invincible for 32 frames, longer than the blast.

**Why, in the code.** `Damage_HandleWeaponHit` [[asm](../asm/bank1/weapon-damage-death.asm#L127) · [c](bank1/weapon-damage-death.c#L88)]:
```c
    } else if (type == RedDarknut || type == BlueDarknut) {
        u8 both_dirs = ObjDir[weapon_index] | ObjDir[monster_index];
        if (both_dirs == Dir_Vertical || both_dirs == Dir_Horizontal) {
            Damage_PlayParryTuneUnlessBombOrFire();
            return;
        }
    }
```
and `Bomb_CheckBombOrFireVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L126) · [c](bank1/sword-bomb-arrow-collision.c#L92)] (`Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)] is called whether or
not the hit was blocked). Bomb direction: `Link_PlaceWeaponAhead` [[asm](../asm/bank1/bomb-candle-wield.asm#L154) · [c](bank1/bomb-candle-wield.c#L109)] copies `ObjDir[Link_Id]`.

**How a player would see it.** "Don't chase Darknuts" has a twin: "don't face them when you drop a bomb".
Turn sideways, then bomb.

**Interest:** ★★★ (ties straight into "don't chase Darknuts").
**Probably known?** Bomb part: niche (enemies.md notes it). Rod-behind part: likely new.
**Confidence:** High on the code; the rod case was not redone in play.

### C79. ★ A Gibdo is a red Darknut without a shield

**What happens.** Gibdo's update is the Darknut's update minus the shield and stun override: same wanderer
call, same turn rate ($80), same 0.5 px/f speed (the red Darknut's). Besides the shield, what differs is the mask (none, so every weapon hurts it), the HP ($70 against $40), the touch damage (2 hearts against 1) and the boomerang stun, which holds a Gibdo but never a Darknut.

**Why, in the code.** `Gibdo_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L69) · [c](bank4/darknut-gibdo.c#L45)]:
`gibdo_index = Wanderer_Update(WandererTurnRate, gibdo_index);` then the same collision/animation calls as
`Darknut_Update` [[asm](../asm/bank4/darknut-gibdo.asm#L89) · [c](bank4/darknut-gibdo.c#L61)]. Its init is the plain `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](bank4/walker-wanderer-common.c#L96)].

**Interest:** ★ lookalike trivia.
**Probably known?** Likely new as a framing.
**Possible in real play?** in play.
**Confidence:** High.

#### Wizzrobes

### C80. ★★★ "Stand in front of a Blue Wizzrobe": the code says the opposite, and shows where the real blind spots are

**What happens.** A Blue Wizzrobe only fires when it is *already facing you* along its row or its column, so
standing straight in its path is exactly where it shoots. But its aim is lopsided. For rows it compares only the
top four bits of the Y coordinate, and a Wizzrobe always stands 3 pixels above a 16-pixel boundary, so Link
half a square *above* its row still counts as "in the row" while Link half a square *below* it never does. For
columns it compares Link's exact X with the Wizzrobe's column, so Link even one pixel to the side, or half a
square over, never counts. In those spots its spell would still hit you if it were fired (the touch box is 9
pixels), but it never is.

**Why, in the code:** `Wizzrobe_Blue_TryShooting` [[asm](../asm/bank4/wizzrobe.asm#L469) · [c](bank4/wizzrobe.c#L367)] and `Wizzrobe_Blue_TryShooting_CheckColumn` [[asm](../asm/bank4/wizzrobe.asm#L503) · [c](bank4/wizzrobe.c#L389)]
(the C even marks the column test "Quirk kept"):

`Wizzrobe_Blue_TryShooting` [[asm](../asm/bank4/wizzrobe.asm#L469) · [c](bank4/wizzrobe.c#L367)]
```c
    if (ObjRemDistance[wizzrobe_index] != 0 || (FrameCounter & ShootFrameMask) != 0)
        return;                     /* inlined here: asm:Wizzrobe_Blue_TryShooting_Return */

    LinePart = ObjY[wizzrobe_index] & RowMask;
    if ((ObjY[Link_Id] & RowMask) != LinePart) {
        Wizzrobe_Blue_TryShooting_CheckColumn(wizzrobe_index);
        return;
    }
    u8 toward_link = ObjX[wizzrobe_index] >= ObjX[Link_Id] ? Dir_Left : Dir_Right;
    if (toward_link == ObjDir[wizzrobe_index])
        Wizzrobe_ShootMagicShot58();
```

`Wizzrobe_Blue_TryShooting_CheckColumn` [[asm](../asm/bank4/wizzrobe.asm#L503) · [c](bank4/wizzrobe.c#L389)]
```c
    LinePart = ObjX[wizzrobe_index] & RowMask;
    if (ObjX[Link_Id] != LinePart)
        return;
```
A Wizzrobe facing sideways always has Y = 16n - 3 (`Wizzrobe_SetYAlignedToSquare` [[asm](../asm/bank4/wizzrobe.asm#L397) · [c](bank4/wizzrobe.c#L312)]), e.g. $8D, whose high
nibble is 8: Link at Y $85 (8 above) matches, Link at $95 (8 below) does not.

What else the code says about "in front":
- It never turns to face you between re-aims: it turns toward Link only every $40 steps (128 frames), on
  one axis at a time, alternating (`Wizzrobe_Blue_TurnTowardLinkIfNeeded` [[asm](../asm/bank4/wizzrobe.asm#L230) · [c](bank4/wizzrobe.c#L206)]). So it walks straight at you if
  you are in its path, and straight past you if you side-step.
- It is never knocked back (no knockback mover in its update), and while its post-hit invincibility runs
  (about 32 frames) Link's weapons are skipped but **its touch on Link is still tested**
  (`Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](bank4/wizzrobe.c#L524)]): stab it head-on and it keeps walking into you for 2 hearts.
- Its spell ($58) does 2 hearts and only the magic shield blocks it, and only while Link is not swinging.

So: in front, facing it, standing still with the magic shield, its spells bounce off; the moment you swing,
you are exposed to both the spell and the walk-in. The safe place to fight is half a square off its line
(below its row, or beside its column), where a sword stab still reaches (stab box 12 pixels across).

**How a player would see it.** In a Blue Wizzrobe room, stand so Link's head lines up half a square below the
Wizzrobe's feet line: it walks and faces you but never casts. Move half a square up: it casts every 32 frames.

**Interest:** ★★★ settles the "stand in front of Blue Wizzrobes" advice with a precise, testable rule.
**Probably known?** The blind spots are likely new; "it only shoots in straight lines" is common knowledge.
**Possible in real play?** in play: 9x46 or any Blue Wizzrobe room.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (9x15, four real entries), a sideways Wizzrobe facing Link cast on 186 of 194 checks with Link 8 px above its row and 0 of 8 with him 8 px below; one moving up or down cast 37 of 42 times on its column and 0 of 10 at 8 px off it. Stabs from the half-square spots landed 23 of 24 times.

### C81. ★★★ Red Wizzrobes move in lockstep, and in a crowded room some of them fire blanks

**What happens.** Every Red Wizzrobe runs the same 208-frame cycle (pick a spot, fade in 63 frames, solid 64,
fade out 16, hidden 64), and every one starts it on the room's first frame from the same state. Nothing
staggers them except a rejected spot, which costs exactly one frame. So in a room of six Red Wizzrobes they
all appear around Link together, all fire within a few frames of each other, and all vanish together. Each
casts at state $B0, 79 frames after it chose its spot. Monster shots are capped at 4 in flight, so of six
near-simultaneous casts at most four can become spells; a caster that finds four flying plays the magic sound with no spell. It is not always two: spells that hit Link or leave the room quickly let later casters through, so 0-3 of six casts per volley come out blank. The wave also frays slowly, one frame per rejected spot.

**Why, in the code:** `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](bank4/wizzrobe.c#L433)], `Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](bank4/wizzrobe.c#L507)], `Wizzrobe_ShootMagicShot` [[asm](../asm/bank4/wizzrobe.asm#L534) · [c](bank4/wizzrobe.c#L416)]:

`Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](bank4/wizzrobe.c#L433)]
```c
    ObjState[wizzrobe_index]--;

    switch (TableJump(ObjState[wizzrobe_index] >> RedStateShift, Wizzrobe_Red_Update_JumpTable)) {
```

`Wizzrobe_Red_State2Solid` [[asm](../asm/bank4/wizzrobe.asm#L667) · [c](bank4/wizzrobe.c#L507)]
```c
    if (ObjState[wizzrobe_index] == RedState_Shoot)
        Wizzrobe_ShootMagicShot(MonsterMagicShot2);
```

`Wizzrobe_ShootMagicShot` [[asm](../asm/bank4/wizzrobe.asm#L534) · [c](bank4/wizzrobe.c#L416)]
```c
    Tune0Request = Tune0_MagicShot;
    u8 shot_index;
    Shooter_ShootLimited(&shot_index);
```
`Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](bank4/wizzrobe.c#L433)], `Wizzrobe_Red_State3Appear` [[asm](../asm/bank4/wizzrobe.asm#L615) · [c](bank4/wizzrobe.c#L473)] (a rejected spot does `ObjState++`, so the next
frame chooses again), `Wizzrobe_ShootMagicShot` [[asm](../asm/bank4/wizzrobe.asm#L534) · [c](bank4/wizzrobe.c#L416)], `Shooter_ShootLimited` [[asm](../asm/bank4/shoot-helpers-candle.asm#L70) · [c](bank4/shoot-helpers-candle.c#L45)] (`MaxMonsterShots` 4).

**How a player would see it.** Q1 level 6 room 6x1a holds six Red Wizzrobes: they pop in as a ring around
Link, and the volley rarely has more than four spells. Up to four spells come from four sides at once, and
a shield can face only one of them.

**Interest:** ★★★ explains the "waves" everybody sees, plus a hidden cap.
**Probably known?** Waves: widely seen. The lockstep cause and the blank casts: likely new.
**Possible in real play?** in play: 6x1a; verified in 6x78 (five).
**Real-play replay:** a replay exists.
**Confidence:** High. Six Red Wizzrobes in 6x1a: 0-3 blank casts per volley, never more than 4 spells. In play in 6x78 (five, four real entries), all appeared within frames 5-10 of entry, volleys came about 209 frames apart with 0-2 blanks of five, and after about 2000 frames one Wizzrobe could lag 17-25 frames behind the rest.

### C82. ★★★ The clock makes hidden Red Wizzrobes visible and hittable

**What happens.** With the clock, a Red Wizzrobe's cycle stops, and the code draws it and tests weapons on it
*every frame, in every state*, including "hidden" and "fading". So a Red Wizzrobe that was invisible when the
clock was picked up reappears, frozen and solid, where it last stood. A Blue Wizzrobe frozen mid-teleport
also stops flickering.

**Why, in the code:** `Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](bank4/wizzrobe.c#L433)] / `Wizzrobe_Blue_Update` [[asm](../asm/bank4/wizzrobe.asm#L95) · [c](bank4/wizzrobe.c#L69)]:

`Wizzrobe_Red_Update` [[asm](../asm/bank4/wizzrobe.asm#L550) · [c](bank4/wizzrobe.c#L433)]
```c
    if (InvClock != 0) {
        Wizzrobe_DrawAndCheckCollisions(wizzrobe_index);
        return;
    }
```

**How a player would see it.** Get a clock drop in a Red Wizzrobe room while some are hidden: they all pop
into view at once and can be cut down.

**Interest:** ★★★ visible, surprising, and a real strategy.
**Probably known?** Niche; some players will have noticed.
**Possible in real play?** in play: a Red Wizzrobe can drop the clock (drop group 2), e.g. in 6x1a.
**Confidence:** High. The docs state the same.

### C83. ★★ A Red Wizzrobe can appear on the far side of the room, facing the wall

**What happens.** A Red Wizzrobe appears 2, 3, 4 or 5 squares from Link in a straight line, facing him. The
spot's Y is range-checked, but its X is not: the X just wraps around the screen. With Link pressed against the
left wall (X $20-$2F), the "5 squares to the left" choice wraps to X $D0, the last floor column on the *right*,
and since that tile is floor the spot is accepted. The Wizzrobe stands there facing right (it was meant to be
left of Link, facing right toward him), with its back to Link; its spell flies into the right wall at once.
The mirror case happens against the right wall. If the far wall has an open door on Link's row, the doorway tile is floor too, so the wrap can also land in the doorway (X $E0 when Link is at the left wall).

**Why, in the code:** `Wizzrobe_Red_State3Appear` [[asm](../asm/bank4/wizzrobe.asm#L615) · [c](bank4/wizzrobe.c#L473)]:

`Wizzrobe_Red_State3Appear` [[asm](../asm/bank4/wizzrobe.asm#L615) · [c](bank4/wizzrobe.c#L473)]
```c
    ObjDir[wizzrobe_index] = Wizzrobe_Red_AppearDirs[roll & AppearSideMask];
    u8 spot = roll & AppearOffsetMask;
    ObjX[wizzrobe_index] = (u8)(ObjX[Link_Id] + Wizzrobe_Red_AppearOffsetsX[spot] + carry_in) & SquareMask;
    /* ... */
    if (y >= AppearMinY && y < AppearEndY && !Wizzrobe_GetCollidableTile(wizzrobe_index))
        return;     /* kept: the next frame's decrement starts the fade-in (asm:Wizzrobe_Red_State0Hidden) */
    ObjState[wizzrobe_index]++;                         /* $FF -> $00: choose again next frame */
```
Offsets for "left of Link" are -$20, -$40, -$30, -$50 (`Wizzrobe_Red_AppearOffsetsX` [[asm](../asm/bank4/wizzrobe.asm#L577)]).

**How a player would see it.** Hug the left or right wall in a Red Wizzrobe room: in play, 12-18% of appearances in 6x78
(east wall) were on the opposite edge, facing away, and 26-40% at the west wall, where the open east doorway on Link's row took about half of them.

**Interest:** ★★ a clean off-by-design bug with a visible result.
**Probably known?** Likely new.
**Possible in real play?** in play: hug a side wall: 12-18% of appearances (6x78 east), up to 40% when the far wall has an open door on your row.
**Real-play replay:** a replay exists.
**Confidence:** High. 14% of appearances in 6x1a with Link at X $20; in play in 6x78, 12-18% at the east wall and 26-40% at the west wall, the rate depending on the room's doors and Link's row.

### C84. ★★ Red Wizzrobes can hurt you while still flickering in

**What happens.** During its 63-frame fade-in and 16-frame fade-out a Red Wizzrobe is drawn and tested on every
other frame only; on those frames it can be hit **and its touch hurts Link** (1 heart). Hidden, it is not
tested at all. So the vulnerable window per cycle is 64 solid frames plus about 40 flicker frames.

**Why, in the code:** `Wizzrobe_Red_State1FadeOut` [[asm](../asm/bank4/wizzrobe.asm#L597) · [c](bank4/wizzrobe.c#L456)] (also the fade-in body) and
`Wizzrobe_DrawAndCheckCollisionsIntermittently` [[asm](../asm/bank4/wizzrobe.asm#L103) · [c](bank4/wizzrobe.c#L88)]:

`Wizzrobe_Red_State1FadeOut` [[asm](../asm/bank4/wizzrobe.asm#L597) · [c](bank4/wizzrobe.c#L456)]
```c
    if (ObjState[wizzrobe_index] == RedState_FadeOutStart)
        ObjState[wizzrobe_index] = RedState_FadeOutCut;
    Wizzrobe_ObjRedFadeCounter[wizzrobe_index]++;
    Wizzrobe_DrawAndCheckCollisionsIntermittently(wizzrobe_index);
```

`Wizzrobe_DrawAndCheckCollisionsIntermittently` [[asm](../asm/bank4/wizzrobe.asm#L103) · [c](bank4/wizzrobe.c#L88)]
```c
    if (ObjRemDistance[wizzrobe_index] & 1)
        return;                         /* inlined here: asm:Wizzrobe_Blue_WalkOrTeleport_Return */
    Wizzrobe_JumpToDrawAndCheckCollisions(wizzrobe_index);    /* falls in */
```
The $7F -> $4F jump is
itself odd: the state group is 64 values long but the code deliberately skips 48 of them.

**How a player would see it.** Stab a flickering Red Wizzrobe as it fades in: it takes the hit. Walk through
one as it fades in: it can still hurt you.

**Interest:** ★★ useful timing fact.
**Probably known?** Niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C85. ★★ Wizzrobes only check four of Link's weapon slots: arrows, boomerang and the rod's swing pass straight through

**What happens.** Wizzrobes skip the shared collision routine and test just the sword, the sword beam / magic
shot slot and the two bomb/fire slots. The arrow-and-rod slot and the boomerang slot are never even tested:
no damage, no stun, no "parry" sound. The rod's swing counts as a sword-class hit everywhere else (damage $20),
but against Wizzrobes it is never looked at; the rod's magic shot is tested but masked.

**Why, in the code:** `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](bank4/wizzrobe.c#L524)]:

`Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](bank4/wizzrobe.c#L524)]
```c
    ObjInvincibilityMask[wizzrobe_index] = SwordAndBombMask;
    Obj_GetMiddle(wizzrobe_index);
    if (ObjInvincibilityTimer[wizzrobe_index] == 0) {
        wizzrobe_index = SwordShot_CheckMonsterCollision(wizzrobe_index, SwordShotSlot);
        Bomb_CheckBombOrFireVsMonster(wizzrobe_index, WeaponSlotA);
        Bomb_CheckBombOrFireVsMonster(wizzrobe_index, WeaponSlotB);
        Sword_CheckMonsterCollision(wizzrobe_index, SwordSlot);
    }
    Link_CheckMonsterTouch(wizzrobe_index);
```

**How a player would see it.** Swing the rod point-blank at a Wizzrobe: nothing, not even the "tink".
**Interest:** ★★ explains why the rod "doesn't work" at all, not just its magic.
**Probably known?** "Wizzrobes: sword and bombs only" is known; that the rod swing isn't even tested is niche.
**Possible in real play?** in play.
**Confidence:** High.

### C86. ★★ Blue Wizzrobes teleport through blocks and water but bounce off walls, and their teleport only checks the landing square

**What happens.** A walking Blue Wizzrobe that steps into a block or a water tile starts a 32-pixel "teleport"
straight through it; any other solid tile just reverses it. Its random diagonal teleport (at the end of each
walking phase) checks only the tile where it will land when it is chosen. On the way it still runs the tile test every frame: blocks and water are crossed, and any other wall turns the teleport back. While teleporting it is drawn and tested
only every other frame, and it cannot cast.

**Why, in the code:** `Wizzrobe_Blue_MoveAndCheckTile` [[asm](../asm/bank4/wizzrobe.asm#L174) · [c](bank4/wizzrobe.c#L167)], `Wizzrobe_Blue_ChooseTeleportTarget` [[asm](../asm/bank4/wizzrobe.asm#L320) · [c](bank4/wizzrobe.c#L252)]:

`Wizzrobe_Blue_MoveAndCheckTile` [[asm](../asm/bank4/wizzrobe.asm#L174) · [c](bank4/wizzrobe.c#L167)]
```c
    u8 tile_group = Wizzrobe_ObjLastTile[wizzrobe_index] & TileGroupMask;
    if (tile_group == Tile_Block || tile_group >= Tile_Water) {
        if (ObjRemDistance[wizzrobe_index] != 0)
            return;                     /* inlined here: asm:Wizzrobe_Blue_WalkOrTeleport_Return */
        Wizzrobe_Blue_BeginTeleporting(wizzrobe_index);
        return;
    }
```
Walking phase: `ObjTimer = Random | $70` ($70-$7F or $F0-$FF frames), then 14 frames standing still, then the
diagonal attempt; a blocked landing spot just starts another walking phase (no retry).
`Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer` [[asm](../asm/bank4/wizzrobe.asm#L375) · [c](bank4/wizzrobe.c#L292)].

**How a player would see it.** The 14-frame pause before each diagonal hop is a tell: the Wizzrobe stops dead,
then blinks away. Ganon reuses this exact movement.

**Interest:** ★★ "what triggers the teleport" demystified.
**Probably known?** Partly; the timing and the "block or water only" rule are niche.
**Possible in real play?** in play.
**Confidence:** High.

#### Zols, Gels and Vires

### C87. ★★★ Split a Zol in a full room and Link gets spun around

**What happens.** The second Gel of a split is created without checking that a slot was found. If all monster
slots are full, the "slot" it gets is 0, which is Link: the code then writes Link's state (to 0), his grid
offset (to the Zol's) and **his facing direction** (to right or down).

**Why, in the code:** `Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](bank4/zol-gel.c#L126)] and `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](bank4/zol-gel.c#L106)] (the C marks it "Quirk kept"):

`Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](bank4/zol-gel.c#L126)]
```c
    NewObjectType = ChildGel;
    u8 gel_index;
    Shooter_ShootLimited(&gel_index);
    ObjState[gel_index] = GelState_SetUpDash;          /* shots start in ShotState_Flying */
    ObjGridOffset[gel_index] = ObjGridOffset[zol_index];
    return gel_index;
```

`Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](bank4/zol-gel.c#L106)]
```c
    u8 second_gel = Zol_CreateChildGel(zol_index);
    ObjDir[second_gel] = dir >> 1;              /* the opposite: right, or down */
```

**How a player would see it.** Level 3's six-Zol room 3x7b: split five Zols with the wooden sword without
killing any Gel (6 + 5 = 11 objects, every slot full), then split the sixth. Link should snap to face right or
down, and any sword swing in progress is cut (state 0).
**Interest:** ★★★ a real memory-overwrite bug reachable in Q1 level 3.
**Probably known?** Likely new.
**Possible in real play?** in play, with care: 3x7b, wooden sword, split five Zols without killing a Gel, then split the sixth. It needs the wooden sword (or fire): the white sword kills Zols outright; reached in 2 of 4 real entries.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (3x7b, wooden sword, two of four real entries reached a full room), Link's facing turned from left to down on the frame of the overflowing split. The grid-offset write was seen once, with Link mid-step: his X moved one pixel (65 to 64) and he walked on normally.

**Second write-up: "When the room is full, a splitting Zol writes into Link".**

**What happens.** A Zol that splits frees its own slot and asks for two new ones for its Gels. The first always fits. For the
second it never checks that a slot was found: if none was free, the "new Gel" is slot 0, which is **Link**. Link's state is
reset (dropping whatever he was doing), his grid offset becomes the Zol's, and he snaps to face right or down. The Vire, which
splits the same way, checks for a free slot before each Keese and never does this. 3x7b has six Zols: split them all with the
wooden sword without killing a Gel and the sixth split overflows (12 objects for 11 slots); a room with a push block or a
fireball in flight overflows sooner.

**Why, in the code.** `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](bank4/zol-gel.c#L106)] / `Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](bank4/zol-gel.c#L126)], vs `Vire_Update` [[asm](../asm/bank4/vire.asm#L51) · [c](bank4/vire.c#L27)].

`Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](bank4/zol-gel.c#L126)]
```c
u8 Zol_CreateChildGel(u8 zol_index /*X*/)  /* returns Y */
{
    NewObjectType = ChildGel;
    u8 gel_index;
    Shooter_ShootLimited(&gel_index);
    ObjState[gel_index] = GelState_SetUpDash;          /* shots start in ShotState_Flying */
    ObjGridOffset[gel_index] = ObjGridOffset[zol_index];
    return gel_index;
}
```
`Zol_CreateChildGel` [[asm](../asm/bank4/zol-gel.asm#L147) · [c](bank4/zol-gel.c#L126)], `Zol_State2Split` [[asm](../asm/bank4/zol-gel.asm#L113) · [c](bank4/zol-gel.c#L106)] (`ObjDir` of the second Gel = Link's), `Vire_Update` [[asm](../asm/bank4/vire.asm#L51) · [c](bank4/vire.c#L27)].

**How a player would see it.** Link suddenly turns to face right (or down) the moment the last Zol splits, and his steps may
hitch at the next grid point while his step grid resyncs (in play, the one case seen moved him a single pixel, with no visible effect).
**Interest:** ★★★ (object-slot overflow corrupting the player, plus the Vire/Zol lookalike contrast).
**Probably known?** Likely new.
**Confidence:** High; confirmed in play (see the main write-up). The grid-offset write was seen only once, mid-step, and moved Link one pixel; a misaligned walk near walls was not seen.

### C88. ★★ The Vire's 4 HP are a lie: the first surviving hit always splits it

**What happens.** A Vire has $40 HP, but the split check fires on the same frame as any hit that leaves it alive
(it looks at the invincibility timer the hit just started). Damage never accumulates: any hit below $40 (wooden
or white sword, rod, arrow, fire) splits it at once; only $40 hits (magic sword, bomb, silver arrow) kill it.
The boomerang only stuns (no invincibility timer, so no split). While flying off to split it cannot be hit or
hurt you.

**Why, in the code:** `Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](bank4/vire.c#L97)]:

`Vire_CheckCollisions` [[asm](../asm/bank4/vire.asm#L154) · [c](bank4/vire.c#L97)]
```c
    Collision_CheckMonsterVsWeaponsAndLink(&vire_index, &unused_y);
    if (ObjMetastate[vire_index] != Metastate_Normal)
        return vire_index;                      /* dying: no split */
    if (ObjInvincibilityTimer[vire_index] != 0)
        ObjState[vire_index]++;                 /* VireState_Fly */
```
The second Keese is made only if another slot is free (`Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](bank7/object-stubs-destroy-monster.c#L168)]),
but `RoomObjCount` rises either way. The hop: `Vire_HopYOffsets` [[asm](../asm/bank4/vire.asm#L102)] applied only while facing sideways
(`Vire_State0Wander` [[asm](../asm/bank4/vire.asm#L116) · [c](bank4/vire.c#L75)]), so a Vire walking up or down never bounces.

**Interest:** ★★ tidy reveal.
**Probably known?** "Vires split into Keese" known; the HP being meaningless is niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C89. ★ Whether a Zol slides before splitting depends on *Link's* facing and the Zol's grid alignment

**What happens.** After a splitting hit, the Zol slides away at about 4 px/frame until something blocks it, then
splits, but only if Link is facing along a grid line the Zol is exactly on (a row for left/right, a column for
up/down). Otherwise it splits on the spot. The Gels always leave at right angles to the hit, dash for 4 frames,
then snap to the grid.

**Why, in the code:** `Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](bank4/zol-gel.c#L145)]:

`Zol_CheckCollisions` [[asm](../asm/bank4/zol-gel.asm#L170) · [c](bank4/zol-gel.c#L145)]
```c
    RowAlignMask = (ObjY[zol_index] & GridFineMask) == GridRowY ? Dir_Horizontal : Dir_None;
    u8 column_mask = (ObjX[zol_index] & GridFineMask) == 0 ? Dir_Vertical : Dir_None;
    u8 slide_dirs = column_mask | RowAlignMask;
    if (slide_dirs & ObjDir[Link_Id])
        ObjState[zol_index] += ZolState_Slide;
    else
        ObjState[zol_index] += ZolState_Split;
```
Sliding or splitting it tests no collisions (cannot be hit, cannot hurt). `Zol_State1Slide` [[asm](../asm/bank4/zol-gel.asm#L98) · [c](bank4/zol-gel.c#L92)], `Gel_Move` [[asm](../asm/bank4/zol-gel.asm#L281) · [c](bank4/zol-gel.c#L203)].

**Interest:** ★ explains "sometimes it flies away, sometimes not".
**Probably known?** Niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C90. ★ Gels and Keese die to the boomerang because they have zero HP

**What happens.** The boomerang does 0 damage. The death rule is "HP below the damage, or HP minus damage equals 0".
Gels (and the Keese a Vire makes) have HP 0, so 0 - 0 = 0 and they die.

**Why, in the code:** `Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](bank1/weapon-damage-death.c#L120)] ("damage 0 kills a monster whose HP is 0"):

`Damage_DealToMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L181) · [c](bank1/weapon-damage-death.c#L120)]
```c
    if (ObjHP[monster_index] < DamagePoints) {
        Damage_KillMonster(monster_index);
        return;
    }
    ObjHP[monster_index] -= DamagePoints;
    if (ObjHP[monster_index] == 0)
        Damage_KillMonster(monster_index);
```
and `Collision_CheckWeaponPointVsMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L82) · [c](bank1/weapon-damage-death.c#L57)]: boomerang sets `DamagePoints = 0` and stuns, then falls into the
damage code.

**Interest:** ★ the "why" behind a known fact.
**Probably known?** The effect is common knowledge; the cause less so.
**Possible in real play?** in play.
**Confidence:** High.

#### Pols Voice

### C91. ★★★ Pols Voice: no microphone, no flute, just one line about arrows, and the arrow keeps going

**What happens.** Nothing in the NES code listens for sound: the controller reader never reads the Famicom
microphone bit, and neither the Pols Voice nor the weapon code tests the recorder. The only special case is in
the arrow collision: an arrow touching a Pols Voice sets its HP to 0 and kills it whatever its HP ($A0, ten
wooden-sword hits) and despite its "sword only" mask. That same branch returns before the arrow is turned into
a spark, so **one arrow keeps flying and can kill several Pols Voices in a line**. Bombs, fire, the magic shot
and the boomerang do nothing (no stun either).

**Why, in the code:** `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](bank1/sword-bomb-arrow-collision.c#L198)]:
```c
    if (weapon_index == Arrow_Id) {
        if (ObjType[monster_index] == PolsVoice) {
            ObjHP[monster_index] = 0;
            Damage_DealToMonster(monster_index);
            return;
        }
        ObjState[weapon_index] = ArrowState_Spark;
        ObjAnimCounter[weapon_index] = SparkAnimTime;
    }
```
`PolsVoice_DrawAndCheckCollisions` [[asm](../asm/bank4/pols-voice.asm#L197) · [c](bank4/pols-voice.c#L110)] sets `ObjInvincibilityMask = SwordOnlyMask` every frame.
[asm/bank7/ppu-tablejump-input.asm](../asm/bank7/ppu-tablejump-input.asm), `Input_ReadOneController` [[asm](../asm/bank7/ppu-tablejump-input.asm#L223) · [c](bank7/ppu-tablejump-input.c#L155)] reads only bits 0 and 1 of $4016/$4017.

Catch: a sword hit gives it about 32 frames of invincibility, during which no weapon is tested, so an arrow
right after a sword hit passes through harmlessly.

**How a player would see it.** Line up two Pols Voices and fire once.
**Interest:** ★★★ myth-busting plus a piercing-arrow trick.
**Probably known?** Arrow kill: common. Piercing: niche. "No mic on NES": known to many, but here is the proof.
**Possible in real play?** in play: line up two Pols Voices (5x25, 5x77, 8x4c, 8x5f) and fire one arrow.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (8x4c and 5x25), 11 of 24 arrows fired at lined-up Pols Voices killed 2 to 4 of them, and the arrow was still flying after every first kill (17 of 17).

**Second write-up: "An arrow skewers Pols Voices in a row".**

**What happens.** An arrow touching a Pols Voice kills it outright and keeps flying: no spark. Any other monster,
immune or not, stops an arrow.

**Why, in the code.** `Collision_CheckShotVsMonster` [[asm](../asm/bank1/sword-bomb-arrow-collision.asm#L287) · [c](bank1/sword-bomb-arrow-collision.c#L198)]:
*(code excerpt same as the main write-up's, omitted)*

**How a player would see it.** Line up two Pols Voices: one arrow, two kills, one rupee.

**Interest:** ★★.
**Probably known?** One-shot is known; the piercing is niche.
**Confidence:** High.

### C92. ★★ Pols Voice opens with a test that does nothing

**What happens.** The very first instructions of the Pols Voice update compare its slot with 1 and branch to the
next instruction: both outcomes land in the same place. A leftover, like the Goriya's dead code.

**Why, in the code:** [asm/bank4/pols-voice.asm](../asm/bank4/pols-voice.asm), `PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](bank4/pols-voice.c#L39)]:
```
; Leftover test of slot 1: both outcomes continue at the same place.
    CPX #$01
    BNE :+
:
```
The C notes it as `/* asm: a leftover test of slot 1 here; both outcomes go on to the same place. */`.
Same file: it moves only on even frames, is never knocked back, and a wall reverses it
even in mid-jump (`PolsVoice_Update` [[asm](../asm/bank4/pols-voice.asm#L82) · [c](bank4/pols-voice.c#L39)]); above Y $78 it always jumps down, at $A8 or below always up.

**Interest:** ★★ dead code to put next to the Goriya.
**Probably known?** New.
**Confidence:** High.

#### Wallmasters

### C93. ★★★ Wallmasters only come out if you are *exactly* flush with the wall: half a square off and they never appear

**What happens.** A Wallmaster waits inside the wall until Link's X is exactly $20 or $D0 (flush with the left
or right wall) or his Y exactly $5D or $BD (top or bottom), and not in a corner square. Link walks on an 8-pixel
grid, so walking half a square away from the wall (X $28, say) keeps every Wallmaster in its wall. Only one may
emerge per 96 frames (they share one timer), and none while Link is halted.

**Why, in the code:** `Wallmaster_Update` [[asm](../asm/bank4/wallmaster.asm#L91) · [c](bank4/wallmaster.c#L77)]:

`Wallmaster_Update` [[asm](../asm/bank4/wallmaster.asm#L91) · [c](bank4/wallmaster.c#L77)]
```c
    if (ObjTimer[SharedTimerSlot] != 0 || ObjState[Link_Id] == LinkState_Halted)
        return;

    u8 link_x = ObjX[Link_Id], link_y = ObjY[Link_Id];
    bool in_band_x = link_x >= WallBandMinX && link_x < WallBandEndX;
    bool in_band_y = link_y >= WallBandMinY && link_y < WallBandEndY;
    if (!in_band_x && !in_band_y)
        return;                                         /* a corner of the room */

    if (link_x == LinkAtLeftWallX || link_x == LinkAtRightWallX) {
    /* ... */
    } else if (link_y == LinkAtTopWallY || link_y == LinkAtBottomWallY) {
    /* ... */
    } else {
        return;
    }
    /* ... */
    ObjTimer[SharedTimerSlot] = EmergeSpacing;
```
[`Wallmaster_Update@CheckLinkAtWall`](../asm/bank4/wallmaster.asm#L111).

**How a player would see it.** In a Wallmaster room, walk the outer ring of squares hugging the wall: hands come
out. Walk half a square in: nothing.
**Interest:** ★★★ a clean, actionable rule.
**Probably known?** "Stay off the walls" is common advice; the exact-pixel rule and the corner exemption are niche.
**Possible in real play?** in play; entering from a side door brings one hand out (you cross the flush column).
**Real-play replay:** a replay exists.
**Confidence:** High.

### C94. ★★★ The Wallmaster's closed fist is drawn with half a Keese, and patched every frame

**What happens.** The graphics table for the Wallmaster's closed-hand image points its left half at tiles
$9C/$9D, which are the Keese's wing frame. Rather than fix the data, the code searches the two sprites it just
drew every frame and overwrites tile $9C with the correct hand tile $AC. When the image is flipped and the
first sprite isn't the bad one, it patches the second without checking.

**Why, in the code:** [bank4/wallmaster.c](bank4/wallmaster.c), `PatchSprites` (`Wallmaster_State1Trip@PatchSprites` [[asm](../asm/bank4/wallmaster.asm#L334) · [c](bank4/wallmaster.c#L120)]):

`Wallmaster_State1Trip@PatchSprites` [[asm](../asm/bank4/wallmaster.asm#L334) · [c](bank4/wallmaster.c#L120)]
```c
    if (ObjAnimFrame[CurObjIndex] == 0)
        return;                                         /* the open hand is right as it is */
    u8 record = Sprites[LeftRecord + Sprite_Tile] == Tile_WrongLeftHand ? LeftRecord : RightRecord;
    Sprites[record + Sprite_Tile] = Tile_HandLeft;
```
The asm comment: "the left side, $9C/$9D, is the Keese's second image ... patched to the left side that both
hand images share". Wallmaster sprites near the side walls are also pushed behind the background
(`Wallmaster_PutSpriteBehindBgIfNeeded` [[asm](../asm/bank4/wallmaster.asm#L500) · [c](bank4/wallmaster.c#L268)]), which is how they look "inside" the wall.

**Interest:** ★★★ a lovely dev-hack story.
**Probably known?** New outside ROM hackers.
**Possible in real play?** in play: every frame a closed hand is drawn.
**Confidence:** High.

### C95. ★★ The Wallmaster comes from in front of you, and its whole route is fixed at birth

**What happens.** It starts inside the wall, along it from Link: $24 pixels away if Link holds no direction, $32
if he does, and on the side Link is facing when he faces "up/left" along the wall, otherwise "down/right". It
then makes a fixed 7-square trip: 2 out of the wall, 3 along it, 2 back. It never steers after that. Started
$32 ahead of a walking Link, its 48-pixel sweep ends 2 pixels short of where he was; started $24 from a standing
Link, it sweeps 12 pixels past him. A grab needs a touch that actually harms Link; then at the trip's end the
game restarts the level at its entrance (game mode 3).

**Why, in the code:** `Wallmaster_CalcStartPosition` [[asm](../asm/bank4/wallmaster.asm#L434) · [c](bank4/wallmaster.c#L234)]:

`Wallmaster_CalcStartPosition` [[asm](../asm/bank4/wallmaster.asm#L434) · [c](bank4/wallmaster.c#L234)]
```c
    u8 distance = ObjInputDir[Link_Id] == Dir_None ? StartDistanceStill : StartDistanceMoving;
    if (ObjDir[Link_Id] == DecreasingDir) {
        Wallmaster_ObjStep[wallmaster_index] += Steps_OtherWay;
        distance = (u8)-distance;
    }
    StartMinor = LinkMinor + distance;
```
and `Wallmaster_State1Trip` [[asm](../asm/bank4/wallmaster.asm#L231) · [c](bank4/wallmaster.c#L174)] (`if (Wallmaster_ObjTilesCrossed >= 7) { if (captured) GameMode = Mode_Unfurl; ... }`).

**How a player would see it.** Walking along a wall, the hand appears ahead of you; stop, and it slides past.
Reversing direction the moment it appears escapes it, since it won't follow.
**Interest:** ★★ practical.
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High.

#### Zoras and Leevers

### C96. ★★★ The Zora is a stationary Blue Leever, and kill one and they stop coming

**What happens.** The Zora runs the Blue Leever's own six-state "burrower" cycle and timing table (mound,
half-out, out, half-out, mound, under), just without walking. Differences: a Zora can be hit and hurts in the
half-out states too (65 frames per surfacing), a Leever only fully out. It fires one fireball 3 frames into
"out" and the state is cut short. Each dive *destroys* the Zora and a new one with full HP is made elsewhere, so
damage never carries over between surfacings. If you kill one, the "a Zora exists" flag is never cleared, so no
Zora appears again until you re-enter the screen.

**Why, in the code:** `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](bank4/zora-ow-inits.c#L208)] and `Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](bank4/zora-ow-inits.c#L53)]:

`Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](bank4/zora-ow-inits.c#L208)]
```c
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
```

`Zora_TrySpawn` [[asm](../asm/bank4/zora-ow-inits.asm#L77) · [c](bank4/zora-ow-inits.c#L53)]
```c
    if (IsZoraActive)
        return;                 /* also once one was killed here, until the room is entered again */
```
`Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](bank4/leever.c#L88)]: `can_collide = state == Out || (Zora && (HalfOut ||
Sinking))`. `Burrower_Update` [[asm](../asm/bank4/leever.asm#L94) · [c](bank4/leever.c#L62)].

**How a player would see it.** Kill one Zora on a river screen: the river goes quiet until you leave.
**Interest:** ★★★ lookalike comparison plus a useful fact.
**Probably known?** "Killing a Zora stops them": niche-known among speedrunners. The shared-Leever code: new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C97. ★★ Red Leevers pop up where you're looking (and can't in the top two rows)

**What happens.** A Red Leever surfaces 40 px from Link along his facing (75%) or behind him (25%), facing him,
then runs straight until blocked. At most 2 are up at once. It refuses to surface above Y $5D (the top two
rows of the screen) and across the screen wrap. Facing left or right it surfaces on Link's exact Y; up or down
it snaps to a grid row.

**Why, in the code.** [bank4/leever.c](bank4/leever.c), `TrySurface` in `Leever_UpdateRed` [[asm](../asm/bank4/leever.asm#L252) · [c](bank4/leever.c#L174)]: it
starts with `ObjDir[leever] = ObjDir[Link_Id];        /* ahead of him */` and
`if (Random[leever + 1] >= BehindLinkRoll)` `Obj_ReverseDirAndMovingDir(leever);  /* behind him */`, then, sideways:

`Leever_UpdateRed@PlaceHorizontally` [[asm](../asm/bank4/leever.asm#L318) · [c](bank4/leever.c#L135)]
```c
        /* asm:Leever_UpdateRed@PlaceHorizontally: Link's Y, not aligned. */
        ObjY[leever] = ObjY[Link_Id];
        if (ObjY[Link_Id] < TopSurfaceY)
            return false;
```
**How a player would see it.** Turn around and the next Leever appears behind your old facing. Standing in the
top two rows facing sideways or up, they can't surface ahead of you at all.
**Interest:** ★★ a usable, provable rule.
**Probably known?** "They appear in front of you" is common; the top-rows rule is likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (ox48 and ox0B), facing sideways in the middle row, 109 of 149 surfacings were ahead of Link, all on his exact Y; in the top two rows, facing sideways, none came up in 11,563 standing frames, and facing up all 64 came below him.

**Second write-up: "Red Leevers surface in front of you, from your facing".**

**What happens.** A Red Leever surfaces $28 (40) pixels from Link in the direction he is *facing* (behind him on
1 roll in 4), then runs straight back along that line and never turns. At most two are out at once, and they
come at least 11-20 frames apart. Placed sideways, it takes Link's exact Y (not snapped to the grid).

**Why, in the code:** [bank4/leever.c](bank4/leever.c), `TrySurface` (`Leever_UpdateRed` [[asm](../asm/bank4/leever.asm#L252) · [c](bank4/leever.c#L174)]): the same
facing and 1-in-4 reversal as above, then:

`Leever_UpdateRed@PlaceHorizontally` [[asm](../asm/bank4/leever.asm#L318) · [c](bank4/leever.c#L135)]
```c
        /* asm:Leever_UpdateRed@PlaceHorizontally: Link's Y, not aligned. */
        ObjY[leever] = ObjY[Link_Id];
        if (ObjY[Link_Id] < TopSurfaceY)
            return false;
    /* ... */
    leever = Leever_CycleRedStateAndDraw(leever);
    Obj_ReverseDirAndMovingDir(leever);      /* it faces back toward where Link is */
```
**How a player would see it.** Walk backwards (face away from where you're going) through Leever fields and
they surface ahead of your face, i.e. behind your path.
**Interest:** ★★ practical.
**Probably known?** Known to many speedrunners in some form.
**Confidence:** High.

### C98. ★★ Blue Leevers travel underground, and the clock doesn't stop them burrowing

**What happens.** A Blue Leever keeps walking (slowly) in all six states, including fully underground, so it
resurfaces somewhere else. It can only be hit, and only hurts, in state 3 (fully out, 255 frames). The clock
and a boomerang stun stop its walking but not its sink/surface timers.

**Why, in the code.** `Leever_UpdateBlue` [[asm](../asm/bank4/leever.asm#L79) · [c](bank4/leever.c#L47)] always runs
`Wanderer_MoveAndTurn` [[asm](../asm/bank4/walker-wanderer-common.asm#L224) · [c](bank4/walker-wanderer-common.c#L212)] then `Burrower_Update` [[asm](../asm/bank4/leever.asm#L94) · [c](bank4/leever.c#L62)]; speeds by state (`Burrower_StateQSpeeds` [[asm](../asm/bank4/leever.asm#L57)]): $08, $0A, $10, $20,
$10, $0A. `Burrower_AnimateDrawAndCheckCollisions` [[asm](../asm/bank4/leever.asm#L152) · [c](bank4/leever.c#L88)]: `bool can_collide = state == Burrower_Out || (Zora ...);`.
**Interest:** ★ explains Leever "teleporting".
**Probably known?** Niche.
**Possible in real play?** in play: the underground walk always; the clock half needs a clock drop on a Blue Leever screen (Blue Leevers can't drop one themselves).
**Confidence:** High.

**Second write-up: "The clock treats the three burrowers three different ways".**

**What happens.**
- **Zora:** the clock makes its update return at once: it is not even drawn, cannot be hit, cannot shoot. It
  vanishes.
- **Blue Leever:** stops walking, but its surface/sink timers keep running: it still rises and sinks.
- **Red Leever:** frozen only while fully out (and hittable); its other states keep going, so Red Leevers still
  pop up under the clock and then freeze.

**Why, in the code:** `Zora_Update` [[asm](../asm/bank4/zora-ow-inits.asm#L301) · [c](bank4/zora-ow-inits.c#L208)] (`if (InvClock != 0) return;`); [bank4/leever.c](bank4/leever.c),
`Leever_UpdateBlue` [[asm](../asm/bank4/leever.asm#L79) · [c](bank4/leever.c#L47)] (the clock is only tested inside `Walker_Move` [[asm](../asm/bank7/walker-move.asm#L64) · [c](bank7/walker-move.c#L34)]), `Leever_UpdateRed` [[asm](../asm/bank4/leever.asm#L252) · [c](bank4/leever.c#L174)] (`frozen` tested only
in state 3). [`Leever_UpdateRed@CheckStunned`](../asm/bank4/leever.asm#L409).

**Interest:** ★★ lookalike oddity.
**Probably known?** Niche.
**Confidence:** High.

#### Tektites and Boulders

### C99. ★★ Tektites drift upward a little with every hop

**What happens.** A Tektite's jump ends on the first falling frame within 3 pixels of the target height, and
the landing is never snapped back. Worked through the tables, a sideways hop lands 2 pixels *higher* than it
started, a down-hop 2 pixels short of its 32, an up-hop 1-2 pixels over. So Tektites creep up the screen until
the room edge turns them. Every hop has a sideways part (a straight up/down direction gets left or right
added), and the last 32 frames before a hop show a still "crouch" frame: a tell.

**Why, in the code:** `Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](bank4/tektite-boulder.c#L105)]:

`Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](bank4/tektite-boulder.c#L105)]
```c
    if ((s8)Jumper_ObjSpeedWholeY[jumper_index] < 0) {
        Jumper_AnimateAndCheckCollisions(jumper_index);     /* still rising */
        return;
    }
    u8 dy = ObjY[jumper_index] - Jumper_ObjTargetY[jumper_index];
    if (Math_Abs(dy, (s8)dy < 0) >= LandingDistance) {
        Jumper_AnimateAndCheckCollisions(jumper_index);
        return;
    }

    /* Landed: on the ground again. */
```
Simulating `Jumper_MoveY` [[asm](../asm/bank4/tektite-boulder.asm#L483) · [c](bank4/tektite-boulder.c#L237)] with the table values (blue: start -3, gravity $40/256; red: -4, $80/256): sideways
blue lands at -2 after 29 frames, red at -2 after 20. `Jumper_AnimateAndCheckCollisions` [[asm](../asm/bank4/tektite-boulder.asm#L390) · [c](bank4/tektite-boulder.c#L183)]. Also dead: the Tektite's knockback branch at the top of
`Jumper_Update` [[asm](../asm/bank4/tektite-boulder.asm#L166) · [c](bank4/tektite-boulder.c#L105)] ("Never taken: ... every shoving weapon kills a Tektite", HP $10 vs a minimum damage of $10).

**Interest:** ★★ subtle drift plus dead code.
**Probably known?** New.
**Possible in real play?** partly in play: red Tektites hold in play (9164 hops); blue Tektites not redone from play, since no recorded game reaches them; a real entry into a blue-Tektite screen would settle it.
**Real-play replay:** a replay exists.
**Confidence:** High for red Tektites: in play, 9164 hops over 48 real entries all ended 2 px higher sideways, 30 px down and 34 px up, as the tables give. Blue Tektites (up hops of 33 px) were not seen in play.

### C100. ★ Boulders fall on your half of the screen and can't be touched by anything

**What happens.** The boulder spawner keeps up to 3 Boulders; each starts at Y $40 at a random X *in whichever
half of the screen the chase target is in*. No weapon test exists for Boulders at all; only their touch on Link
(half a heart). Only the left and right edges bounce them; they vanish at the bottom. The clock freezes
Boulders in mid-air but not the spawner, which keeps making new ones while there are fewer than 3.

**Why, in the code:** `Boulder_UpdateSpawner` [[asm](../asm/bank4/tektite-boulder.asm#L62) · [c](bank4/tektite-boulder.c#L56)]:

`Boulder_UpdateSpawner` [[asm](../asm/bank4/tektite-boulder.asm#L62) · [c](bank4/tektite-boulder.c#L56)]
```c
    if (ActiveBoulderCount == MaxBoulders) {
        ObjTimer[spawner_index] += Random[spawner_index + 1];     /* the timer is 0 */
        return;
    }
    /* ... */
    ObjX[boulder] = ChaseTargetX >= ScreenHalfX ? (x | ScreenHalfX) : (x & LeftHalfMask);
    ObjY[boulder] = BoulderStartY;
```
`Jumper_AnimateAndCheckCollisions` [[asm](../asm/bank4/tektite-boulder.asm#L390) · [c](bank4/tektite-boulder.c#L183)]: a Boulder goes to `Obj_DrawNotMirroredAndCheckLinkCollision` [[asm](../asm/bank4/ghini-armos.asm#L132) · [c](bank4/ghini-armos.c#L82)] (Link only).

**Interest:** ★ small but provable ("they aim at your half").
**Probably known?** Partly.
**Possible in real play?** in play, except the clock half: Boulder screens have nothing else that can drop a clock, and a clock ends at every room change.
**Confidence:** High.

#### Like-Likes

### C101. ★★ While a Like-Like holds you, nothing else can hurt you

**What happens.** The Like-Like's capture sets a "paralysed" flag; while it is set no monster or shot can touch
Link at all. It eats the magic shield 95 frames after the grab (and re-zeroes it every frame after). Neither
the clock nor a boomerang stun pauses that countdown; your sword and B item still work while held.

**Why, in the code.** `LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](bank4/like-like.c#L24)] (`LikeLike_Update@HandleCaptured` [[asm](../asm/bank4/like-like.asm#L100) · [c](bank4/like-like.c#L57)]):

`LikeLike_Update` [[asm](../asm/bank4/like-like.asm#L46) · [c](bank4/like-like.c#L24)]
```c
    ObjCaptureTimer[likelike_index]++;
    if (ObjCaptureTimer[likelike_index] >= CaptureTimeToEatShield) {
        InvMagicShield = 0;                  /* the small shield remains */
        ObjCaptureTimer[likelike_index] = CaptureTimeShieldEaten;
    }
```
No stun/clock test on that path; `IsLinkParalyzed++` on capture blocks touches (`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]).
**How a player would see it.** In a crowded room, being eaten is a 1.5-second bubble of safety, if you
already lost the shield or kill it in time.
**Interest:** ★★ funny upside of the worst monster.
**Probably known?** Shield timing: common. The immunity: niche.
**Possible in real play?** in play.
**Confidence:** High.

#### Keese, Peahats and other flyers

### C102. ★★★ Flying enemies are biased to turn clockwise, especially when you're above them

**What happens.** The shared "turn one step toward the target" routine first checks whether the target is
already within 45°. If not, it tries the counter-clockwise neighbour, straight on and the clockwise neighbour,
but accepts a candidate only if neither it nor the target direction contains "up", and they don't span both
left and right. When nothing passes, it turns one step clockwise. So any turn toward a target above the flyer,
and many others, go clockwise, even when counter-clockwise is the short way. A flyer sitting right on its target
(no direction) also turns clockwise every 16 frames: it circles.

**Why, in the code.** `Dir_TurnObjTowardTarget8_TestCandidate` [[asm](../asm/bank4/fairy-flyer-common.asm#L496) · [c](bank4/fairy-flyer-common.c#L431)] and `..._NextCandidate`
(`Dir_TurnObjTowardTarget8_TestCandidate` [[asm](../asm/bank4/fairy-flyer-common.asm#L496) · [c](bank4/fairy-flyer-common.c#L431)]):

`Dir_TurnObjTowardTarget8_TestCandidate` [[asm](../asm/bank4/fairy-flyer-common.asm#L496) · [c](bank4/fairy-flyer-common.c#L431)]
```c
    if ((candidate | TargetDir) >= CandidateRejectedFrom) {
        Dir_TurnObjTowardTarget8_NextCandidate(mover_index, index);
        return;
    }
    Dir_SetObjDir8FromIndex(mover_index, index);
```

`Dir_TurnObjTowardTarget8_NextCandidate` [[asm](../asm/bank4/fairy-flyer-common.asm#L475) · [c](bank4/fairy-flyer-common.c#L395)]
```c
    /* Step 3: no candidate passed; index is the facing + 2: back one, a step clockwise. */
    Dir_SetObjDir8FromIndex(mover_index, index - 1);     /* falls in */
```
Direction bits: right 1, left 2, down 4, up 8 (`Dir_EightWayDirs` [[asm](../asm/bank4/fairy-flyer-common.asm#L177)]). Example: a Keese flying right with you
up-left of it turns down-right, down, down-left, left (4 clockwise steps, 64 frames) instead of up-right, up
(2 steps). Users: Keese, Peahat, flying Ghini, Moldorm, Patra, Gleeok flying heads, Digdogger, Manhandla,
Tektite, Boulders.

**How a player would see it.** Stand above a Keese or Peahat: it swings around you in clockwise loops instead of
cutting straight at you.
**Interest:** ★★★ one bug that shapes how half the bestiary moves.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (35 real entries, every Keese room and Peahat screen), 1037 of 1042 turn chances went as the code says: 558 clockwise turns, 42 counter-clockwise, and none counter-clockwise toward a target above. The other 5 fell on frames where the game lagged.

### C103. ★★ One shared top-speed byte: a fairy drop slows every Keese in the room

**What happens.** All flyers in a room share a single "top speed" byte, rewritten by whichever flyer initialized
last. Keese set it to $C0; a dropped fairy sets it to $A0. After a fairy appears, every Keese that next
accelerates stops at the fairy's speed. Keese already cruising at $C0 are hit harder: the same compare runs when they slow down, so each attempt to slow down takes off one step and gives up, and they keep flying at $A0-$BF and practically never land again during the visit.
The reverse does not happen: a Vire's Keese re-raise the byte, but a fairy accelerates only in its first 32 frames, so it does not get faster.

**Why, in the code.** `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](bank4/fairy-flyer-common.c#L45)]: `FlyerMaxSpeedFrac =
FairyMaxSpeedFrac; /* $A0 */`; `Keese_InitBlue` [[asm](../asm/bank4/bubble-keese.asm#L57) · [c](bank4/bubble-keese.c#L49)]: `FlyerMaxSpeedFrac = KeeseMaxSpeedFrac; /* $C0 */`;
`Flyer_CompareMaxSpeed` [[asm](../asm/bank4/fairy-flyer-common.asm#L234) · [c](bank4/fairy-flyer-common.c#L193)]: `if (speed_bits < FlyerMaxSpeedFrac) return;`.
**Interest:** ★★ cross-monster interference.
**Probably known?** Likely new.
**Possible in real play?** not redone from play: the 16th-kill fairy needs 16 unharmed kills in a room whose Keese harm Link, and 127 tries failed; a run that gets a fairy to drop in a room with Keese (16th-kill or otherwise) would settle it.
**Confidence:** High on the code, and seen with a fairy forced to drop in 5x27: the cruising Keese never landed in 4000 frames, against 635 landed frames without the fairy. Not reproduced in real play.

**Second write-up: "A fairy drop slows down every Keese in the room".**

**What happens.** A dropped fairy is a flier, and its setup writes the room's single "top flying speed" byte. Keese share it,
so after a fairy appears, Keese that speed up again top out at the fairy's speed (`$A0`) instead of their own (`$C0`).

**Why, in the code.** `Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](bank4/fairy-flyer-common.c#L45)] ([asm/bank4/fairy-flyer-common.asm](../asm/bank4/fairy-flyer-common.asm)) sets `FlyerMaxSpeedFrac`, one byte for the room;
`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)] calls it for a fairy drop.

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    if (DropItemId == Item_Fairy)
        Fairy_Init(item_index);              /* a fairy flies */
```
`Drop_SetUpItem@Commit` [[asm](../asm/bank4/drop-items.asm#L260) · [c](bank4/drop-items.c#L135)].

**How a player would see it.** In a Keese room, get a fairy to drop; the bats stop resting and keep flying, a little slower.
**Interest:** ★★ cross-object side effect.
**Probably known?** Likely new.
**Confidence:** High on the code (see the main write-up); not reproduced in real play.

### C104. ★★ Keese freeze when Link holds up an item (the cellar Keese)

**What happens.** Keese are the only monsters that check the "Link is holding up an item" timer. That timer is
only used outside normal play, i.e. in cellars, and every cellar spawns four blue Keese. So in an item cellar,
the Keese stop dead in the air while Link raises his prize.

**Why, in the code.** `Keese_Update` [[asm](../asm/bank4/bubble-keese.asm#L163) · [c](bank4/bubble-keese.c#L117)]:
```c
    bool frozen = InvClock != 0 || ItemLiftTimer != 0;
    if (!frozen) {
        Keese_ControlFlight(keese_index);
        Flyer_Move(keese_index);
    }
```
`Item_Take` [[asm](../asm/bank1/take-item.asm#L259) · [c](bank1/take-item.c#L152)]: `if (GameMode != Mode_Play) { ItemLiftTimer = ItemLiftTime; ... }`; cellar Keese:
[enemies.md](../docs/enemies.md) "Keese" (`Mode9Cellar_KeeseXs` [[asm](../asm/bank5/spawn-positions.asm#L44)]).
**Interest:** ★★ a polite little special case.
**Probably known?** Likely new.
**Possible in real play?** in play: any item cellar.
**Real-play replay:** a replay exists.
**Confidence:** High. In play, in real level-1 cellar entries, the Keese held still on all 127 frames of the bow lift and flew again after.

### C105. ★★ Peahats: the boomerang or the clock keeps a landed Peahat grounded and vulnerable

**What happens.** Weapons are tested against a Peahat only in its "resting" state. A stunned Peahat doesn't run
its flight logic at all, so if you boomerang a landed one it stays in the resting state, hittable, for the whole
~2.5 s stun instead of taking off when its 64-127-frame rest ends. Likewise the clock freezes landed Peahats on
the ground (killable) and airborne ones in the air (unkillable). It lands on 32/256 of its decisions.

**Why, in the code.** `Peahat_Update` [[asm](../asm/bank4/flying-ghini-peahat.asm#L101) · [c](bank4/flying-ghini-peahat.c#L71)]:

`Peahat_Update` [[asm](../asm/bank4/flying-ghini-peahat.asm#L101) · [c](bank4/flying-ghini-peahat.c#L71)]
```c
    if (ObjShoveDir[peahat_index] != Dir_None) {
        Shove_Update(peahat_index);
    } else if (InvClock == 0 && ObjStunTimer[peahat_index] == 0) {
        Peahat_ControlFlight(peahat_index);
        Flyer_Move(peahat_index);
    }
    /* ... */
    if (Flyer_ObjFlyingState[peahat_index] == FlyerState_Delay) {
        u8 unused_y = Unused;                /* Y is only handed back */
        Collision_CheckMonsterVsWeaponsAndLink(&peahat_index, &unused_y);
    } else {
        Link_CheckMonsterTouch(peahat_index);
    }
```
**Interest:** ★★ practical overworld tip.
**Probably known?** Niche.
**Possible in real play?** in play: the boomerang half always; the clock half only on a Peahat screen with another monster that can drop the clock.
**Confidence:** High.

#### Ghinis and Armos

### C106. ★★ Gravestones spawn ghosts without limit (until the slots run out); Armos need a clean slot

**What happens.** Pushing into a gravestone releases a flying Ghini; there is no counter and no random chance, so the same
gravestone works again once its ghost has moved off its square. Only the 11 object slots stop it. Armos statues wake the same way, but only once per visit: a woken statue's square turns into floor or stairs. Two
refusals: no free slot, or the slot found was freed "dirty" (its type zeroed without the full reset, as the whirlwind and the
Goriya-boomerang delete do): then the gravestone or statue gives nothing. The same applies when something is still standing exactly on that square.

**Why, in the code.** `Spawn_CheckTouchedArmosOrGravestone` [[asm](../asm/bank1/armos-ghini-spawn.asm#L54) · [c](bank1/armos-ghini-spawn.c#L35)].

`Spawn_CheckTouchedArmosOrGravestone` [[asm](../asm/bank1/armos-ghini-spawn.asm#L54) · [c](bank1/armos-ghini-spawn.c#L35)]
```c
    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return Link_Id;
    /* ... */
    if (ObjUninitialized[slot] == 0)
        return Link_Id;
    /* ... */
    ObjType[slot] = TouchedTile >= FirstArmosTile ? Armos : FlyingGhini;
    Obj_ResetMetastate(slot);
    ObjTimer[slot] = FadeInTime;
```

**How a player would see it.** Keep bumping one gravestone: ghost after ghost until the screen holds ten. Feeds 26.
**Interest:** ★★ (★★★ combined with the fairy jackpot).
**Probably known?** Repeat ghosts probably known; the limit and the dirty-slot refusal likely new.
**Possible in real play?** in play: push a graveyard gravestone repeatedly.
**Confidence:** high.

#### Behaviour shared by many monsters

### C107. ★★★ "Shadow Link": half the time, monsters chase a mirror image of you

**What happens.** Every 0-70 frames (random) the chasing monsters switch targets. Half the time they go for Link; the other
half they go for a frozen point mirrored through the screen's middle: (255 - X, 255 - Y) of where Link stood when it switched.
Consequences: stand in a corner and the room drifts to the opposite corner; stand near the bottom and "shadow Link" is above the
floor (in the top wall in a dungeon, in the status bar on the overworld), so monsters crowd the top wall. The point where Link
and his shadow coincide is Link at (128, 128): about half a square right of and just under a square above the room's centre
square (`$78`, `$8D`); stand there and every chaser comes at you all the time. (If thrown food happens to share
Link's X on the switch frame, the food's target is mirrored instead.)

**Why, in the code.** `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)].

`Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]
```c
        if (!IsChasingOtherTarget) {
            ChaseTargetX = ObjX[Link_Id];
            ChaseTargetY = ObjY[Link_Id];
        }
        /* ... */
        if (ChaseLongTimer == 0) {
            ChaseLongTimer = Random[1] & ChaseTimerMask;
            IsChasingOtherTarget ^= 1;
            if (IsChasingOtherTarget && ChaseTargetX == ObjX[Link_Id]) {
                ChaseTargetX = (u8)~ChaseTargetX;   /* 255 - X */
                ChaseTargetY = (u8)~ChaseTargetY;
```
[`Mode5Play_UpdateWorld@CheckChaseTarget`](../asm/bank7/mode5-play-update.asm#L145), `IsChasingOtherTarget` (`$60`), `ChaseTargetX/Y` (`$61`/`$62`); which monsters use
it: [mechanics.md](../docs/mechanics.md) "# Who chases what".

**How a player would see it.** Park Link in the top-left of a Goriya room: the Goriyas pace in the bottom-right "for ages".
**Interest:** ★★★ (already a favourite; the HUD-shadow and the (128,128) spot are the new details).
**Probably known?** The decoy behaviour is known to some; the mirror formula and the sweet spot likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** high on the code; the sweet spot is arithmetic (Link's floor spans Y `$5D`-`$BD` in a dungeon, centre `$8D`).

**Second write-up: "Monsters chase a mirror-image Link part of the time".**

**What happens.** Every 0-70 frames (random) a flag flips. While it is set, target-following monsters steer for
(255-X, 255-Y): Link's position mirrored through the screen centre. Standing near the centre (128,128) puts both
targets on you. (Food overrides it, C14.)

**Why, in the code.** `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]:
*(code excerpt same as the main write-up's, omitted)*
Which monsters use the target: [mechanics.md](../docs/mechanics.md) "Who chases what".

**Interest:** ★★★ (an AI shortcut that explains "why did it walk away?").
**Probably known?** Niche.
**Confidence:** High.

### C108. ★★ Monsters leave their spawn cloud facing sideways-away or toward you, then may sidestep

**What happens.** A walking monster's first direction (after its spawn cloud) is chosen oddly: vertically
*toward* you if the vertical difference is smaller, otherwise horizontally *away* from you. The differences are
unsigned bytes, so a target above or to the left counts as "far". A monster that spawns below and beside you
usually starts walking sideways away from you.

**Why, in the code.** `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](bank4/walker-wanderer-common.c#L96)]:
```c
    u8 diff_x = ChaseTargetX - ObjX[walker_index];
    u8 diff_y = ChaseTargetY - ObjY[walker_index];
    u8 dir_away_x = target_right ? Dir_Left : Dir_Right;
    u8 dir_toward_y = target_below ? Dir_Down : Dir_Up;
    /* ... */
    ObjDir[walker_index] = diff_y < diff_x ? dir_toward_y : dir_away_x;
```
Used by Goriya, Darknut, Gibdo, Like-Like, Stalfos, Bubble, Rope, Octorok, Leever, Ghini, Lynel, Moblin...
**Interest:** ★★ a "spawn grace" that may be deliberate.
**Probably known?** Likely new.
**Possible in real play?** in play; but the first step out of the cloud is a random sidestep for ~14% of walkers.
**In play:** "facing away" overstates it. The cloud facing (vertically toward, or horizontally away, by the unsigned rule) held for 1222 of 1222 monsters. On its first frame out a walker has no input direction, so its first step is a random turn perpendicular to that facing; if it moves a pixel then it walks that way for a square. 86% of wanderers (1432 of 1664) face the target after that frame. There is no spawn grace.
**Real-play replay:** a replay exists.
**Confidence:** High; in real games every one of 17,709 walker starts took the facing this rule gives: 57.5% sideways away, 42.5% vertically toward.

**Second write-up: "Walking monsters start out facing *away* from Link (horizontally)".**

**What happens.** The shared walker init picks a first direction: toward Link vertically if the vertical
difference is the smaller one, else horizontally **away** from him. The "differences" are raw unsigned
subtractions, so a target up or left counts as huge. Octoroks, Moblins, Lynels, Stalfos, Vires, Zols, Ropes
and others start this way.

**Why, in the code:** `Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](bank4/walker-wanderer-common.c#L96)]:

`Walker_Init` [[asm](../asm/bank4/walker-wanderer-common.asm#L113) · [c](bank4/walker-wanderer-common.c#L96)]
```c
    u8 diff_x = ChaseTargetX - ObjX[walker_index];
    u8 diff_y = ChaseTargetY - ObjY[walker_index];
    u8 dir_away_x = target_right ? Dir_Left : Dir_Right;
    u8 dir_toward_y = target_below ? Dir_Down : Dir_Up;
    /* ... */
    ObjDir[walker_index] = diff_y < diff_x ? dir_toward_y : dir_away_x;
```

**How a player would see it.** On room entry many monsters step away from Link before their first turn.
**Interest:** ★★ odd and visible (shared code).
**Probably known?** New as a rule.
**Confidence:** High for the code; whether "away" was intended is unknowable.

#### Statues and their fireballs

### C109. ★★★ The statue "safe square": stand next to a statue and it won't fire, but others still will

**What happens.** Statues aren't objects; one routine fires from fixed points in two room layouts (4 corner
statues, or 2 centre statues) and beside an angered dungeon old man. A source doesn't fire while Link is within
$18 (24) pixels of its point on both axes: a 3x3-square box around it. Each source checks only its own box. The
timer is reloaded anyway, so standing there also delays that statue's next chance. Statues also go silent while
the six high object slots ($06-$0B) are all in use, and their timers don't even count down then.

**Why, in the code:** `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)]:

`Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)]
```c
    Obj_FindEmptyMonsterSlot(&type_seen, &slot);
    if (type_seen != 0)
        return;                     /* no free slot: the search answers the type in slot 1 */
    if (slot < LowestShooterSlot)
        return;
    /* ... */
        Statue_FireballTimers[statue] = Statue_FireballStartTimes[roll & StartTimeMask];
    /* ... */
        NearMask = BothAxesFar;
        if (IsNear(LinkPosY - StartY))
            NearMask >>= 1;
        if (IsNear(LinkPosX - StartX))
            NearMask >>= 1;
        if (NearMask != 0) {
            u8 fireball_index;
            Fireball_Shoot(Fireball, &shooter, &fireball_index);   /* fails when no slot is free */
        }
```
[`Statue_Update@LoopAxis`](../asm/bank4/statues.asm#L194).

**How a player would see it.** Hug a corner statue in a 4-statue room: that one never fires at you; the other
three do. In the 2-statue layout the two boxes overlap between the statues, a spot that silences both.
**Interest:** ★★★ actionable.
**Probably known?** Niche.
**Possible in real play?** in play: 2x4f, 5x24, 7x0a and the other layout-$23/$24 rooms.
**Real-play replay:** a replay exists.
**Confidence:** High; the docs list the exact boxes per layout.

### C110. ★★ On entering a statue room, one statue's fireball comes out of another statue

**What happens.** Every statue's timer is zeroed on room entry, so all of them are due on the first frame. The
routine uses the highest free slot as a stand-in "shooter": it moves that slot to the statue's point and fires.
But the first fireball of the frame is *created in that same slot*, so the next statue moves the first fireball
to its own point before firing its own. The first fireball ends up at the last statue processed. In the
4-statue layout the loop runs top-right, top-left, bottom-right, bottom-left, so the top-right statue's fireball
should pop out of the bottom-left statue, which fires two. This happens even if Link stands in the last statue's
safe square: that statue doesn't fire, but it still moves the first fireball onto itself, next to Link.

**Why, in the code:** `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)] (C header: "Quirk kept: the free slot plays the shooter
... the frame's first fireball is made in that very slot; a second statue in the same frame moves it to its
own start point before shooting"):

`Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)]
```c
        u8 shooter = ShooterSlot;
        StartX = ObjX[shooter] = Statue_FireballXs[position];
        StartY = ObjY[shooter] = Statue_FireballYs[position];
            /* ... */
            Fireball_Shoot(Fireball, &shooter, &fireball_index);   /* fails when no slot is free */
```
[`Statue_Update@Shoot`](../asm/bank4/statues.asm#L106).

**How a player would see it.** Enter a 4-statue room (e.g. 5x24 in Q1 level 5) and watch the first volley.
**Interest:** ★★ subtle, visible.
**Probably known?** New.
**Possible in real play?** in play: walk into 2x4f or any layout-$24 room; on about 3 entries in 4 (each statue skips 1 in 16; 77% of 4,991 real entries); in 6x58 only three fireballs come.
**Real-play replay:** a replay exists (2x4f, and 6x58).
**Confidence:** High: over 4,991 real door entries the statues acted on the 2nd frame in the room (one frame, not "within three"), all four fired on 77% of entries, and the first fireball ended at the bottom-left statue whenever that statue passed its test (93% of entries).

**Checked against the code and in play (correction).** Not every entry. Each statue whose timer runs out reads its random byte and does not fire on $F0 or more (1 chance in 16; it then waits 256 frames), and none fires while Link is within 24 px of it. So all four fire on entry in about (15/16)^4 ≈ 77% of entries. The first fireball ends at the last statue that passed the random test: the bottom-left double needs statue 0 (bottom-left, the last processed) to pass it and to fire. The note above holds: a statue 0 in whose safe square Link stands still moves the first fireball onto itself. Observed in 2x4f: all four fired on the second play frame, the top-right statue's fireball came out of the bottom-left one, which sent two. The docs' "within three frames" is one frame.

### C111. ★★ Fire statues go quiet when the room is crowded

**What happens.** Dungeon statues (and the two fires beside an attacked old man) only shoot if one of the top object slots
(`$06`-`$0B`) is free. In a busy room their timers don't even run. And the free slot they find "plays" the statue: the first
fireball of a frame is made in that very slot.

**Why, in the code.** `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)].

`Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)]
```c
    u8 type_seen, slot;
    Obj_FindEmptyMonsterSlot(&type_seen, &slot);
    if (type_seen != 0)
        return;                     /* no free slot: the search answers the type in slot 1 */
    if (slot < LowestShooterSlot)
        return;
```
`Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](bank7/object-stubs-destroy-monster.c#L168)].

**How a player would see it.** In a statue room with many monsters, the statues start firing only after you thin the room out.
**Interest:** ★★.
**Probably known?** Likely new.
**Possible in real play?** in play: e.g. 6x58 (eight Keese plus three statue fireballs fill slots $06-$0B).
**Confidence:** high on the code; check in a statue room with 6+ objects.

---

## Bosses

#### Ganon (9x42)

### C112. ★★★ After every hit, Ganon reappears at one of exactly two spots, chosen by frame parity

**What happens.** A sword hit makes Ganon visible and frozen for 64 frames. On the last of those frames he is
teleported to Y $A0 (the bottom of the room) and X $30 (bottom-left) or X $B0 (bottom-right): left if that
frame's counter is even, right if odd. Then he goes invisible again, starting from that exact spot. That is why
players camp the bottom corners and swing: half the time he reappears inside their sword.

**Why, in the code.** `Ganon_ScenePhase2_Fight` [[asm](../asm/bank4/ganon.asm#L156) · [c](bank4/ganon.c#L119)] and `Ganon_RandomizeLocation` [[asm](../asm/bank4/ganon.asm#L180) · [c](bank4/ganon.c#L148)]:

`Ganon_ScenePhase2_Fight` [[asm](../asm/bank4/ganon.asm#L156) · [c](bank4/ganon.c#L119)]
```c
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
```

`Ganon_RandomizeLocation` [[asm](../asm/bank4/ganon.asm#L180) · [c](bank4/ganon.c#L148)]
```c
    ObjY[ganon_index] = GanonStartY;
    ObjX[ganon_index] = Ganon_StartXs[FrameCounter & 1];
```
Since the spot is fixed on frame H+63 after a hit on frame H, a hit on an even frame sends him right, odd left.

**How a player would see it.** Ganon's body is 32×32 from that corner, so his middle is at ($40,$B0) or
($C0,$B0). Stand facing up against the bottom wall on column X $30, $38 or $40 (left spot) or $B0, $B8 or $C0 (right spot) and keep swinging: the hit lands on his first invisible frame. (Facing up, Link's X is always a multiple of 8, so these columns are the only ones.) The right-wall camp, facing left on row $A5 or $AD with X $C2-$D0, also works, but there he must first walk about 4 pixels toward Link, so the hit comes 4 frames after he vanishes.
**Interest:** ★★★ the "certain spots" players report, exactly.
**Probably known?** Speedrunners know the spots; the parity rule is likely new.
**Possible in real play?** partly in play: the parity rule and the pause flip hold (2151 real returns); the facing-up camp only on the grid columns X $30/$38/$40 and $B0/$B8/$C0.
**Real-play replay:** a replay exists (the pause flip, both standing spots).
**Confidence:** High. In play, walking to each stance from real fights, facing up on columns $30-$40 and $B0/$B8 and facing left from the right wall all hit him with no touch.

### C113. ★★★ After a missed silver arrow, Ganon always comes back at the bottom-right

**What happens.** The brown (arrow-vulnerable) phase counts down only on odd frames, so it always ends on an
odd frame, and the same "frame parity" teleport always picks X $B0. Every time you miss the brown window,
Ganon restarts invisible in the bottom-right corner.

**Why, in the code.** `Ganon_UpdateBrownState` [[asm](../asm/bank4/ganon.asm#L234) · [c](bank4/ganon.c#L183)]:
```c
    bool odd_frame = FrameCounter & 1;
    if (odd_frame && --ObjState[ganon_index] == GanonState_Blue) {
        Ganon_RandomizeLocation(ganon_index);
        Ganon_AppendPaletteRowTransferRecord_Blue();     /* not drawn this frame */
        return;
    }
```
**How a player would see it.** Fail the arrow, then stand at the bottom-right: the first hit of the second round is guaranteed.
**Interest:** ★★★ a deterministic tell nobody would guess.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C114. ★★★ The Ganon "rhythm": his invisible-time cycle and his fireball cycle are both 64 frames

**What happens.** Ganon only fires while invisible and moving, and only on frames where the global frame
counter is a multiple of 64. A hit freezes him for exactly 64 frames, so he always reappears at the same
point of the fireball cycle as when you hit him, having skipped exactly one fireball. Hit him just after a
fireball and he reappears with almost a full 64 frames before the next one. Hit him again within that window
and he skips that one too. The catch: every re-hit's delay pushes the phase forward, and the delays add up.
Your first hit must come at least 1 frame after the fireball, and its lateness plus every re-hit's delay must be
at most 64 frames in total for him to never fire during the sword phase (4 hits with the magic sword, 8 white,
15 wooden).

**Why, in the code.** `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](bank4/ganon.c#L162)]:
```c
    ObjRemDistance[ganon_index] = WizzrobePassThrough;
    Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile(ganon_index);

    if ((FrameCounter & ShootIntervalMask) != 0)
        return;
    u8 fireball_index;
    Fireball_Shoot(BossFireball, &ganon_index, &fireball_index);
```
and `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]: `ObjTimer[ganon_index] =
HitShowTime;` ($40). Collisions run before the shot in the same frame, so a hit on a "fireball frame" cancels
that fireball, but then he fires the instant he reappears 64 frames later.

**How a player would see it.** Wait for the first fireball, hit him right after it, then stay on the spot and
keep swinging: he blinks in and out without firing, until your accumulated lateness (or a reappearance at the
far spot, C112) lets one out.
**Interest:** ★★★ the known Ganon stunlock, explained to the frame.
**Probably known?** The rhythm is runner knowledge; the 64 = 64 explanation is likely new.
**Possible in real play?** partly in play: with L ≥ 1 (a first hit on a fireball frame does not start a silent window). In real fights, 247 chains with a total of at most 64 had no fireball and 319 over 64 had one; the only 8 exceptions all had L = 0.
**Real-play replay:** a replay exists (sums 64 and 65, and the L = 0 exception).
**Confidence:** High. The 64-frame limit held exactly in play: from a real first hit with L = 52, re-hits totalling 64 gave no fireball and 65 gave one. From the right-wall camp (facing left at X $D0) the earliest re-hit is 4 frames after he vanishes, because he first walks into reach.

### C115. ★★★ The fight opens with Ganon standing still for one second, then homing on you

**What happens.** After the intro he starts invisible with no direction, standing where he was drawn during the
Triforce scene, and doesn't move until his turn counter first reaches 64 (frame 63). From then on he walks
1 px/frame, and every 64 frames turns toward you, alternating vertical and horizontal, snapping to the 16-px
grid when he turns. Walls bounce him back; blocks and water don't stop him (borrowed Blue Wizzrobe movement).
His start spot is just the spawn spot the room handed to slot 1. That spot depends on the room's history; on the usual route it is always ($50,$5D) (827 of 827 real arrivals).

**Why, in the code.** `Wizzrobe_Blue_TurnTowardLink` [[asm](../asm/bank4/wizzrobe.asm#L241) · [c](bank4/wizzrobe.c#L220)]:

`Wizzrobe_Blue_TurnTowardLink` [[asm](../asm/bank4/wizzrobe.asm#L241) · [c](bank4/wizzrobe.c#L220)]
```c
    if (Wizzrobe_ObjBlueTurnCounter[wizzrobe_index] & TurnAxisBit)
        dir = ObjY[wizzrobe_index] >= ObjY[Link_Id] ? Dir_Up : Dir_Down;
    else
        dir = ObjX[wizzrobe_index] >= ObjX[Link_Id] ? Dir_Left : Dir_Right;
    if (dir == ObjDir[wizzrobe_index])
        return;                             /* inlined here: asm:Wizzrobe_Blue_Move_Return */
    ObjDir[wizzrobe_index] = dir;
    Wizzrobe_Blue_AlignWithNearestSquare(wizzrobe_index);
```
`Ganon_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L96) · [c](bank4/patra-ganon-inits.c#L61)], sets no position. [enemies.md](../docs/enemies.md) (Ganon, observed in play) records the first step at
frame 63 in 440/440 turns.

**How a player would see it.** He stays where you last saw him for 63 frames after control returns, then steps
toward you. On the usual route he stands at ($50,$5D), too far from the S door to reach while he is still, but
the hit just after he starts moving is free: walk straight up the X $78 column to row $6D, left to X $70 and
stab. The hit lands 71 frames after control, 8 frames after his first step, with him at ($50,$64).
His spot, his first step and Link's walk are all fixed, so the same walk hits him on every arrival.
**Interest:** ★★★ a free first hit, every time.
**Probably known?** Niche runner knowledge.
**Possible in real play?** in play: from 40 real arrivals in 9x42 (37 different frame counters at control, 31
different fireball phases, 36 different random bytes), the walk above hit him 71 frames after control on all 40,
and no fireball hit Link before the stab (one he fired while still can reach Link after it: a hit for Link, not
a lost hit on Ganon). The 63 still frames hold (827 of 827 real arrivals); a hit *before*
he moves needs a spawn spot within about 60 frames' walk of the door, which the usual route ($50,$5D) is not.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C116. ★★ Invisible Ganon is fully solid, visible Ganon is untouchable

**What happens.** His collision test runs every frame of the fight, drawn or not: invisible Ganon can be hit
anywhere he is, and his touch (4 hearts before rings) works while invisible. While he is *visible* after a hit,
nothing can hurt him. The pose you see when he is revealed is effectively random: his animation steps every
frame while unseen.

**Why, in the code.** `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]:
```c
    /* Blue. Visible after a hit: nothing hurts him. */
    if (ObjTimer[ganon_index] != 0)
        return ganon_index;
    Sword_CheckMonsterCollision(ganon_index, Sword_Id);
```
The touch test at the top runs whenever Link's invincibility timer is 0. `Ganon_MoveAndShoot` [[asm](../asm/bank4/ganon.asm#L195) · [c](bank4/ganon.c#L162)]:
`if (++Ganon_ObjAnimationFrame[ganon_index] == GanonAnimFrames) ... = 0;` every invisible frame.

**Interest:** ★★ inverts the intuition (visible = safe for him).
**Probably known?** Common among runners.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C117. ★★ Only the sword in your hand hurts Ganon: no beams, no Magic Rod, no wooden arrow

**What happens.** Ganon's own collision routine tests exactly two things: the sword object (only fully
extended) while he is blue, and a flying arrow while he is brown, and only if you own the silver arrow. Sword
beams, the Magic Rod (swing or shot), bombs, fire and the boomerang are never even looked at; a wooden arrow
passes straight through brown Ganon.

**Why, in the code.** `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]:

`Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]
```c
    if (ObjState[ganon_index] != 0) {
        /* asm:Ganon_CheckCollisions@CheckArrowCollision: brown. */
        if (InvArrow != SilverArrow)
            return ganon_index;
        TouchedLink = 0;                     /* here: the arrow's hit */
        if (ObjState[Arrow_Id] != ArrowState_Flying)
            return ganon_index;
        Arrow_CheckArrowOrRodVsMonster(ganon_index, Arrow_Id);
    /* ... */
    Sword_CheckMonsterCollision(ganon_index, Sword_Id);
```
(The mask $FA set in `Ganon_Init` [[asm](../asm/bank4/patra-ganon-inits.asm#L96) · [c](bank4/patra-ganon-inits.c#L61)], would allow sword-class and arrow, but the
routine never offers him anything else.)

**Interest:** ★★ the rod and beams being useless is a good "don't bother" fact.
**Probably known?** Beams: common. Rod: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C118. ★★ Turning brown refills Ganon's HP, and the brown phase is a 510-frame timer

**What happens.** When the sword phase drains his HP he does not die: HP goes straight back to full and he
turns brown where he stands. He then stands still for about 510 frames (8.5 s), drawn solidly until the last
~96 frames, when he starts flickering as a warning. Miss with the silver arrow and the whole sword count
starts over. The cancelled "death" still runs the kill bookkeeping (the 10-kill and 16-kill counters go up).

**Why, in the code.** `Ganon_CheckCollisions` [[asm](../asm/bank4/ganon-draw-collisions.asm#L360) · [c](bank4/ganon-draw-collisions.c#L216)]:
```c
    if (ObjMetastate[ganon_index] != Metastate_Normal) {
        /* HP used up: instead of dying he turns brown (his "death" was still counted as a kill). */
        ObjHP[ganon_index] = GanonStartHp;
        ObjState[ganon_index]--;             /* $FF */
        ganon_index = Ganon_AppendPaletteRowTransferRecord_Brown();
    }
```
`Ganon_UpdateBrownState` [[asm](../asm/bank4/ganon.asm#L234) · [c](bank4/ganon.c#L183)]: `if (ObjState >= BrownSteadyState || odd_frame) Ganon_DrawBodyAndReturn(...)`
($30: below it, odd frames only). Kill counting: `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)].

**Interest:** ★★ the flicker tell and the full refill.
**Probably known?** Refill: common. Flicker timing: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C119. ★★ Ganon's fireballs give him away, and nothing can block them

**What happens.** Each fireball spawns 4 px right of Ganon's top-left corner and hovers for ~16 frames before
launching, so it marks where invisible Ganon is. They are type $56, which no shield parries.

**Why, in the code.** `Fireball_Shoot` [[asm](../asm/bank4/monster-shots-fireballs.asm#L58) · [c](bank4/monster-shots-fireballs.c#L37)]:
`ObjX[fireball_index] = ObjX[shooter] + FireballOffsetX; ObjY[fireball_index] = ObjY[shooter];`;
`FireballWaitTime` $10. Shield rule: `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]:
`if (type == AimedFireball || ...) return Link_HarmByObjType(obj_index);`.

**Interest:** ★★ the classic tell, now with offsets.
**Probably known?** Common.
**Possible in real play?** in play.
**Confidence:** High.

### C120. ★ Ganon's death: an accidental +1 lines up the ashes, and the burst borrows eight slots blindly

**What happens.** At 80 frames after the arrow, his object moves onto his ashes. The code adds 7 to X, but a
carry flag left over from the palette routine adds 1 more: the ashes land 8 px right (and 8 down), centred.
The eight light rays are written into object slots 2-9 without checking what is there, and Ganon's own object
is never destroyed (the ashes stay forever). The Triforce of Power appears at the ashes 160 frames after the
arrow.

**Why, in the code.** `Ganon_UpdateDying` [[asm](../asm/bank4/ganon.asm#L271) · [c](bank4/ganon.c#L212)]:
```c
        bool carry = Ganon_AppendPaletteRowTransferRecord_Triforce(&ganon_index);
        u16 x = ObjX[ganon_index] + AshesOffsetX + carry;
        ObjX[ganon_index] = (u8)x;
        carry = x > 0xFF;
        ObjY[ganon_index] += AshesOffsetY + carry;
        Ganon_SetUpBurstRays(ganon_index);
```
**Interest:** ★ off-by-one that happens to be right.
**Probably known?** Likely new.
**Possible in real play?** in play: every Ganon death.
**Confidence:** High.

#### Aquamentus (1x35, 7x2a)

### C121. ★★★ Only Aquamentus's head is real: its body and legs are not solid

**What happens.** Aquamentus is drawn as a 24×32 dragon, but it collides like a single 16×16 object at its
top-left (the head). Link is hurt only when his middle is within 8 px of the head's middle, and every weapon
is tested against that same point. You can stand overlapping its lower body and legs without damage, and
sword hits there do nothing.

**Why, in the code.** `Aquamentus_Update` [[asm](../asm/bank4/aquamentus.asm#L54) · [c](bank4/aquamentus.c#L49)] calls the standard `Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)],
which uses `Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](bank1/monster-collisions.c#L105)]: `MiddleX = ObjX + 8; MiddleY =
ObjY + 8;`. The six sprites are drawn at offsets X 0/8/16, Y 0/16 (`Aquamentus_SpriteOffsetsX` [[asm](../asm/bank4/aquamentus.asm#L249)]/Y); the face
tile is sprite 0, at (0,0).

**How a player would see it.** Walk into the lower half of the dragon: no damage. [level-1.md](../docs/level-1.md)'s route note
"stand on row Y $7D left of its head" is the practical version.
**Interest:** ★★★ visible hitbox mismatch on the first boss.
**Probably known?** Niche.
**Possible in real play?** partly in play: the 9-10-px-below sideways stance is not reachable; the reachable stances (rows $75/$7D/$85 facing right, row $8D facing up on column $B0) held in 32 walked fights from real entries, 0 touches.
**Real-play replay:** a replay exists (each stance, in 1x35 and 7x2a).
**Confidence:** High. In play, 32 fights walked from 8 real entries of 1x35 and 7x2a killed it with no touch, with Link standing inside the drawn body (row $8D facing up on column $B0).

**Checked against the code and in play (correction).** Confirmed in code: a Link 9 or more px below the head's Y is never touched, even overlapping the body. But a spot that is both safe and hit by a sideways swing (Link 9-10 px below the head's Y) cannot be reached: facing left or right Link always stands on a grid row (Y ending in 5 or D; only during a vertical knockback is he off it for a frame or two), and with the head's Y fixed at $80 those rows are $85 (touchable) and $8D (out of the sideways sword's reach). The stances that work in play (32 walked fights from real entries, 0 touches): row Y $75 facing right, Link 11-18 px left of the boss's X; rows $7D and $85 facing right, at least 9 px left of it; or row Y $8D facing up on column X $B0, under the head.

### C122. ★★ Aquamentus breathes on one of two tempos

**What happens.** After each volley the next one is set to `random OR $70` frames: either 112-127 frames
(~2 s) or 240-255 frames (~4.2 s), nothing in between. The mouth opens for the last 32 frames before every
volley, a reliable tell. It paces 1 pixel every 8th frame (tied to the global frame counter), in legs of 7 or 15
pixels, never leaving X $87-$C8.

**Why, in the code.** `Aquamentus_Shoot` [[asm](../asm/bank4/aquamentus.asm#L166) · [c](bank4/aquamentus.c#L120)] and `Aquamentus_Draw` [[asm](../asm/bank4/aquamentus.asm#L258) · [c](bank4/aquamentus.c#L165)]:

`Aquamentus_Shoot` [[asm](../asm/bank4/aquamentus.asm#L166) · [c](bank4/aquamentus.c#L120)]
```c
    ObjTimer[aquamentus_index] = Random[aquamentus_index] | VolleyDelayBits;
```

`Aquamentus_Draw` [[asm](../asm/bank4/aquamentus.asm#L258) · [c](bank4/aquamentus.c#L165)]
```c
        if (face_tile && ObjTimer[aquamentus_index] < MouthOpenTime)
            tile = MouthOpenTile;
```
`Aquamentus_Move` [[asm](../asm/bank4/aquamentus.asm#L86) · [c](bank4/aquamentus.c#L82)]: `if ((FrameCounter & MoveFrameMask) != 0) return;` ($07).

**Interest:** ★★ a clean "it only looks random" fact.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Confidence:** High.

### C123. ★★ The fireball fan is a room-wide effect owned by Aquamentus

**What happens.** The three fireballs aim at you individually; the "fan" is added by Aquamentus's own update,
which shifts the outer two 1 px up/down every other frame, including during the ~16 frames they hover before
launching. Because it is Aquamentus doing the shifting, (a) it moves *every* fireball of that type in the room,
whoever fired it, using a per-slot byte shared with other monster variables; (b) with the clock active, or once
Aquamentus is dying, the fireballs in flight stop curving and fly straight. With no free slot, the shoot routine
hands back slot 0 and the step byte is written into Link's entry of that shared array (harmless).

**Why, in the code.** `Aquamentus_Shoot` [[asm](../asm/bank4/aquamentus.asm#L166) · [c](bank4/aquamentus.c#L120)]:

`Aquamentus_Shoot` [[asm](../asm/bank4/aquamentus.asm#L166) · [c](bank4/aquamentus.c#L120)]
```c
        for (s8 slot = LastMonster_Id; slot >= 0; slot--) {
            if (ObjType[slot] != Fireball)
                continue;
            if (FrameCounter & SpreadFrameBit)
                continue;
            ObjY[slot] += FireballYStep[slot];
        }
```
and `Aquamentus_Update` [[asm](../asm/bank4/aquamentus.asm#L54) · [c](bank4/aquamentus.c#L49)]: `if (InvClock == 0) { Aquamentus_Move(...); Aquamentus_Shoot(...); }`.

**Interest:** ★★ "the dragon steers its own fireballs".
**Probably known?** Likely new.
**Possible in real play?** in play for the fan and for a killing blow straightening a volley. Not in play in Q1: the clock half, the "whoever fired it" half and the slot-0 write (1x35 and 7x2a hold Aquamentus alone, with no shooting statues and no clock source).
**Real-play replay:** a replay exists.
**Confidence:** High. In play (1x35 and 7x2a), the gap between the outer fireballs stopped growing on the very frame of the killing hit, and the outer two then flew straight.

#### Dodongo (2x0e, 5x56, 7x0c, 7x58)

### C124. ★★★ Dodongos only react to one of your two bombs

**What happens.** Link can have two bombs out (the second goes to the second bomb slot once the first is
exploding). Dodongo code only ever looks at the first bomb slot: a bomb in the second slot is never eaten and
its blast never stuns a Dodongo. (A Dodongo never looks for bombs: it walks as an ordinary wanderer, turning at
random, and only reacts to a bomb that happens to lie just ahead of its centre, or to a blast within 12 pixels.)

**Why, in the code.** `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](bank4/dodongo.c#L290)]:

`Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](bank4/dodongo.c#L290)]
```c
    sum = ObjX[FirstBomb_Id] + CentreOffset + carry;
    /* ... */
    u8 bomb_state = ObjState[FirstBomb_Id];
    if (bomb_state == 0)
        return;
    if (bomb_state == BombState_Fuse) {
        Dodongo_TryEatBomb(dodongo_index);
        return;
    }
```
**How a player would see it.** Drop a second bomb while the first is still smoking, right in a Dodongo's mouth:
it walks over it untouched and the blast does nothing to it.
**Interest:** ★★★ explains "why didn't it eat that one?" moments.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (2x0e), a Dodongo walked over a bomb in the second slot for 52 frames without eating it; with the same inputs and no first bomb, the same bomb, now in the first slot, was eaten. The "blast never stuns" half rests on the code.

**Second write-up: "Dodongo: finish it with the sword for a guaranteed bomb, and it can't see your second bomb".**

**What happens.** A Dodongo dies two ways: swallowing a second bomb, or one sword stab while dazed by a blast. The sword death
forces the next drop to be a bomb (it sets the help counter to 10 with the bomb flag); the two-bomb death leaves the drop to
the table. Neither death counts as a kill. Separately: the Dodongo only ever looks at bomb slot `$10`. A bomb dropped while the
first is still exploding goes into slot `$11`, and the Dodongo neither eats it nor is dazed by it.

**Why, in the code.** `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](bank4/dodongo.c#L232)] and `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](bank4/dodongo.c#L290)] (all reads from `FirstBomb_Id`).

`Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](bank4/dodongo.c#L290)]
```c
    u8 bomb_state = ObjState[FirstBomb_Id];
    /* ... */
    if (bomb_state == BombState_Fuse) {
        Dodongo_TryEatBomb(dodongo_index);
```

`Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](bank4/dodongo.c#L232)]
```c
    Dodongo_State1Bloated_Die(dodongo_index);
    HelpDropCount = ForcedBombDrop;
    IsHelpDropBomb = ForcedBombDrop;
```
`Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](bank4/dodongo.c#L232)], `Dodongo_State1Bloated_Die` [[asm](../asm/bank4/dodongo.asm#L271) · [c](bank4/dodongo.c#L208)], `Dodongo_CheckBombHit` [[asm](../asm/bank4/dodongo.asm#L400) · [c](bank4/dodongo.c#L290)], `Bomb_Wield` [[asm](../asm/bank1/bomb-candle-wield.asm#L63) · [c](bank1/bomb-candle-wield.c#L48)] (slot choice).

**How a player would see it.** Bomb once, stab: a bomb drops (refund). Drop two bombs in quick succession in front of a
Dodongo: it walks over the second.
**Interest:** ★★ (overlaps C125 and C126; the drop part is the new detail here).
**Probably known?** "Dodongo drops bombs" may be known; the slot-`$11` blindness likely new.
**Confidence:** high. The second-bomb case is confirmed in play (C124), and in 90 real sword kills of a stunned Dodongo the next drop was forced to a bomb with no kill counted.

### C125. ★★★ Smoke-and-sword gives your bomb back; feeding it two bombs doesn't

**What happens.** Two ways to kill a Dodongo: it swallows a second bomb, or you stab it once (any sword) while
a blast has it stunned. The sword kill force-sets the "help drop" counters, so its drop is a guaranteed bomb.
The bomb kill uses neither the counters nor the kill tally (it is not even counted toward the 10th-kill or
16th-kill drops) and gets an ordinary 41% roll from the fairy-heavy group 3. HP ($F0) plays no part: the
sword death is triggered by the knockback's invincibility timer, not by damage.

**Why, in the code.** `Dodongo_CheckCollisions` [[asm](../asm/bank4/dodongo.asm#L296) · [c](bank4/dodongo.c#L232)]:
```c
    Dodongo_State1Bloated_Die(dodongo_index);
    HelpDropCount = ForcedBombDrop;
    IsHelpDropBomb = ForcedBombDrop;
```
and `Dodongo_State1Bloated_Die` [[asm](../asm/bank4/dodongo.asm#L271) · [c](bank4/dodongo.c#L208)] calls `DeadDummy_StartDeathSparkle` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L139) · [c](bank7/object-stubs-destroy-monster.c#L130)] directly, bypassing `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)].

**How a player would see it.** 1 bomb spent, 1 bomb back (observed in play, per [enemies.md](../docs/enemies.md): the drop was item $00) vs. 2 bombs
for a random heart/fairy/rupee.
**Interest:** ★★★ concrete economy fact on a famous boss.
**Probably known?** Niche (some runners know "stun + stab drops bombs").
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C126. ★★ The stunned-Dodongo stab is a second, sword-only collision pass

**What happens.** Every frame the Dodongo is first tested with a mask that refuses everything (your stab plays
the "tink"), and only if it is stunned is the sword slot tested again with the sword allowed. So the killing
stab plays a parry sound and kills in the same frame, and the beam and the Magic Rod can never kill it, stunned
or not.

**Why, in the code.** `Dodongo_CheckCollisionsStandardSize` [[asm](../asm/bank4/dodongo.asm#L347) · [c](bank4/dodongo.c#L269)]:

`Dodongo_CheckCollisionsStandardSize` [[asm](../asm/bank4/dodongo.asm#L347) · [c](bank4/dodongo.c#L269)]
```c
    ObjInvincibilityMask[dodongo_index] = ImmuneToAll;
    u8 unused_y = Unused;                    /* Y is only handed back */
    Collision_CheckMonsterVsWeaponsAndLink(&dodongo_index, &unused_y);
    if (ObjState[dodongo_index] != DodongoState_Stunned)
        return dodongo_index;
    ObjInvincibilityMask[dodongo_index] = ImmuneButSword;
    Obj_GetMiddle(dodongo_index);
    Sword_CheckMonsterCollision(dodongo_index, Sword_Id);
```
**Interest:** ★★ a bespoke hack worth showing.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Confidence:** High.

### C127. ★★ A Dodongo facing up, down or right checks the floor 16 pixels to its right

**What happens.** A sideways Dodongo is 32 px wide with its position at the left end; facing up or down it is
drawn 16 px wide at that same position. The walking code temporarily adds 16 to X for every facing except left
(so the head of a right-facing Dodongo is tested), which also applies to up and down: a vertical Dodongo tests
tiles and its "lined up with Link" window one column to the right of where it is drawn. A separate patch turns
any Dodongo found left of X $20 to face right.

**Why, in the code.** `Dodongo_State0Move` [[asm](../asm/bank4/dodongo.asm#L125) · [c](bank4/dodongo.c#L111)] (`Dodongo_State0Move` [[asm](../asm/bank4/dodongo.asm#L125) · [c](bank4/dodongo.c#L111)]; asm `AND #$0D`):

`Dodongo_State0Move` [[asm](../asm/bank4/dodongo.asm#L125) · [c](bank4/dodongo.c#L111)]
```c
    if (ObjDir[dodongo_index] & WalkShiftDirs) {
        ObjX[dodongo_index] += HalfWidth;
        undo_shift = (u8)-HalfWidth;
    }
    Wanderer_ObjTurnRate[dodongo_index] = DodongoTurnRate;
    dodongo_index = Wanderer_MoveAndTurn(dodongo_index);

    u8 x = undo_shift + ObjX[dodongo_index];
    ObjX[dodongo_index] = x;
    /* Only ObjDir: the next walk copies it to ObjInputDir. */
    if (x < LeftLimitX)
        ObjDir[dodongo_index] = Dir_Right;
```
**How a player would see it.** In 7x0c, the one Dodongo room with obstacles, a vertical Dodongo walks straight over a statue in its own column; one in the next column to the right would stop it.
**Interest:** ★★ a hitbox/terrain mismatch.
**Probably known?** Likely new.
**Possible in real play?** in play in 7x0c (the one Q1 Dodongo room with obstacles), when a Dodongo walks up or down past its statues.
**Real-play replay:** a replay exists.
**Confidence:** High. In play, in all 4 real entries of 7x0c, Dodongos facing up or down walked straight through both statue squares.

#### Digdogger (5x24, 7x1c, 7x39, 7x6c)

### C128. ★★★ Kill one small Digdogger, leave, and the others are gone

**What happens.** Boss types ($32-$48, except Lanmola) are "non-recurring": the room is banked as all dead as
soon as one of them has died, whatever is left. A big Digdogger of type $38 splits into three small ones; kill
one, step out and back in, and the room is empty (and its shutters open). Lanmola gets its own variant (C140).

**Why, in the code.** `RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](bank5/room-history-uw.c#L77)], with `IsNonRecurring`:
`return type >= SingleDodongo && type != RedLanmola && type != BlueLanmola && type <= Patra2;`

`RoomHistory_SaveKillCountUW` [[asm](../asm/bank5/room-history-uw.asm#L110) · [c](bank5/room-history-uw.c#L77)]
```c
    u8 kill_bits = AllDeadBits;
    if (RoomObjCount == 0
        || (RoomKillCount != 0 && IsNonRecurring(RoomObjTemplateType))
        || RoomKillCount >= RoomObjCount) {
        LevelKillCounts[RoomId] = AllDeadKills;
```
The split keeps the room's template type $38 and sets `RoomObjCount = ChildDigdoggerCount`
([bank4/digdogger.c](bank4/digdogger.c), `Digdogger_HandleFlute@MakeChildren` [[asm](../asm/bank4/digdogger.asm#L128) · [c](bank4/digdogger.c#L90)]).

**How a player would see it.** 7x1c (three children; its way out is the W key door Link came in by) and 7x39: kill one, leave,
re-enter, done. The children start stacked on the big one's spot and spread within about 40 frames; a stab on the stack hurts all three, so to kill only one you must wait for them to spread.
**Interest:** ★★★ a skip-shaped quirk.
**Probably known?** Likely new to most; maybe known to routers.
**Possible in real play?** in play: 7x1c or 7x39.
**Real-play replay:** a replay exists.
**Confidence:** High. In play, in both 7x1c and 7x39, recorder, one small Digdogger killed, out and back by the door Link came in by: the room was empty.

### C129. ★★ The big Digdogger isn't "immune": your weapons literally don't exist for it

**What happens.** Most immune monsters "tink". The big Digdogger has an attribute bit that skips every weapon
test: no sound, no stun, no knockback; weapons pass through. Only its touch (2 hearts, tested at each of its four
16×16 corners) runs. After the recorder it shrinks for 64 frames, drawn small except on 3 single frames
(timer $30, $20, $10) when it is drawn big and can touch you. Each small Digdogger asks for a roar when it is born,
because each child runs the parent's init (which also resets the children count to 3), but on the split frame the boss death cry overwrites those requests, so no roar is heard.

**Why, in the code.** `Digdogger_HandleFlute` [[asm](../asm/bank4/digdogger.asm#L91) · [c](bank4/digdogger.c#L59)] (`Digdogger_HandleFlute@Shrinking` [[asm](../asm/bank4/digdogger.asm#L108) · [c](bank4/digdogger.c#L73)]):

`Digdogger_HandleFlute` [[asm](../asm/bank4/digdogger.asm#L91) · [c](bank4/digdogger.c#L59)]
```c
        if ((timer & ShrinkToggleMask) == 0) {
            Digdogger_ObjIsChild[digdogger_index] ^= 1;
            if (Digdogger_ObjIsChild[digdogger_index] == 0) {
                Digdogger_CheckBigCollisionsAndDraw(digdogger_index);
                return;
            }
        }
        Digdogger_DrawAsLittle(digdogger_index);
```
Children: `Digdogger_InitWith3Children(child_index);` (it sets `SampleRequest = Sample_BigRoar` and
`ChildDigdoggerCount = 3`). Weapon skip: [bank1/monster-collisions.c](bank1/monster-collisions.c), ObjAttr bit $20 (`Collision_CheckMonsterVsWeaponsAndLink` [[asm](../asm/bank1/monster-collisions.asm#L101) · [c](bank1/monster-collisions.c#L59)]).
**Interest:** ★★ how the recorder "split" works on screen.
**Probably known?** Niche.
**Possible in real play?** in play.
**In play:** the split plays the boss death cry (`SampleRequest` $02), not a roar: the children's roar requests ($40) on that frame are overwritten.
**Real-play replay:** a replay exists (C128's 7x39 one shows the split).
**Confidence:** High.

### C130. ★ Digdogger speed has only three visible gears, and the small ones outrun Link diagonally

**What happens.** Its speed ramps 1/256 px per frame toward a target and back, but only the top 3 bits of the
fraction move it, so the big one visibly steps between 0.25, 0.375 and 0.5 px/f. Small ones go 1.25-1.5 px/f
per axis, and a diagonal applies the full amount on both axes: about 2 px/f diagonally, faster than Link.

**Why, in the code.** `Digdogger_Move` [[asm](../asm/bank4/digdogger.asm#L437) · [c](bank4/digdogger.c#L331)]:

`Digdogger_Move` [[asm](../asm/bank4/digdogger.asm#L437) · [c](bank4/digdogger.c#L331)]
```c
    u16 fraction = (Digdogger_ObjSpeedFrac[digdogger_index] & SpeedCountingBits)
                 + Digdogger_ObjPosFrac[digdogger_index];
    /* ... */
    MovePixels = Digdogger_ObjSpeedWhole[digdogger_index] + carry;

    u8 dir = ObjDir[digdogger_index];
    MoveMask = DirTestMask;
    if (dir & MoveMask)
        ObjX[digdogger_index] += MovePixels;          /* right */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjX[digdogger_index] -= MovePixels;          /* left */
    MoveMask <<= 1;
    if (dir & MoveMask)
        ObjY[digdogger_index] += MovePixels;          /* down */
```
**Interest:** ★ numbers.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Confidence:** High.

#### Gleeok (4x13, 6x18, 8x3c)

### C131. ★★★ Gleeok's heads share one life bar and one invincibility timer

**What happens.** Every neck is processed in the same object slots, one at a time, and the HP and
invincibility timer are not swapped per neck. So all attached heads share one HP pool: damage dealt to any
head counts toward whichever head takes the final blow, and after any hit, *every* head is invincible (and
harmless) for ~32 frames. The first head falls after $A0 total damage, every later one after $60.

**Why, in the code.** `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](bank4/gleeok.c#L120)] (`Gleeok_Update@LoadNeckBytes` [[asm](../asm/bank4/gleeok.asm#L195) · [c](bank4/gleeok.c#L129)]) copies only X, Y and the head
movement block per neck:

`Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](bank4/gleeok.c#L120)]
```c
        for (s8 k = NeckLength - 1; k >= 0; k--) {
            ObjX[1 + k] = MEM[(u16)(W16(NeckXsPtr) + k)];
            ObjY[1 + k] = MEM[(u16)(W16(NeckYsPtr) + k)];
            Gleeok_CurHeadInfo[k] = MEM[(u16)(W16(HeadInfoPtr) + k)];
        }
```
`Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](bank4/gleeok-head-body.c#L105)]: on a cut,
`ObjHP[segment] = NextHeadHp; /* $60 */`.

**How a player would see it.** Spread hits across heads and one suddenly pops off. White sword: 5 hits for the
first head, 3 for each next, wherever they land. While the body flashes, all heads are safe to touch.
**Interest:** ★★★ changes how you fight it.
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High.

### C132. ★★★ Gleeok's attached heads hurt you with a machine-code instruction (3/8 of a heart)

**What happens.** The damage-to-Link table is indexed by object type. The attached head lives in a work slot
whose type is 0, and entry 0 of the table is not data: it is the RTS opcode ($60) ending the routine just before
it. $60 reads as 6/16 of a heart, so an attached head deals 3/8 of a heart (3/16 with the blue ring, 3/32 with
the red). Neck bases and flying heads do a normal full heart.

**Why, in the code.** The assembly, since the point is the bytes themselves (an RTS opcode doubling as a table's
first entry) ([asm/bank1/monster-collisions.asm](../asm/bank1/monster-collisions.asm)):
```asm
    STA $03
; Entry $00 is not data: it is the RTS opcode ($60) that ends Obj_GetMiddle.
Damage_ObjTypeDamageToLink:
    .BYTE $60, $02, $01, $80, $80, $01, $80, $80
```
`Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](bank1/monster-collisions.c#L105)] "runs into the first byte of
Damage_ObjTypeDamageToLink, $60, the RTS opcode"; [bank4/gleeok-head-body.c](bank4/gleeok-head-body.c): "The head harms Link with type 0's
damage ($60/256 of a heart: slot 5's type is 0)". Low nibble = whole hearts, high = sixteenths
([bank1/link-collision-harm.c](bank1/link-collision-harm.c), DamageHeartsMask/DamageFractionMask).

**How a player would see it.** Get bitten by an attached head and watch the heart meter lose an odd
fraction (displayed hearts round, so watch the RAM or count bites).
**Interest:** ★★★ the best "odd number" story in the bank.
**Probably known?** Likely new.
**Possible in real play?** in play: any bite from an attached head (visible only in RAM or by counting bites).
**Real-play replay:** a replay exists.
**Confidence:** High. In play, every bite from an attached head (217 in 4x13 and 8x3c, no ring) cost $60 of HeartPartial ($61 when the partial byte borrows).

**Second write-up: "A routine that ends by running into the damage table".**

**What happens.** Code trivia. The routine that finds a monster's middle point has no "return" instruction of its own: it runs
straight into the first byte of the damage-to-Link table, which happens to be `$60`, the 6502's return opcode. That byte is
also the "damage" entry for object type 0 (no object). Related: the starting-HP table covers types up to `$4B`; types past it
read their HP nibble out of the code that follows the table (dungeon persons, shots), which the game then ignores or
overwrites.

**Why, in the code.** `Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](bank1/monster-collisions.c#L105)]; `Obj_TypeHpPairs` [[asm](../asm/bank7/object-update-table.asm#L107)] note in [asm/bank7/object-update-table.asm](../asm/bank7/object-update-table.asm).

`Obj_GetMiddle` [[asm](../asm/bank1/monster-collisions.asm#L173) · [c](bank1/monster-collisions.c#L105)]
```c
    MiddleX = ObjX[obj_index] + half_width;
    MiddleY = ObjY[obj_index] + ObjHalfSize;
```
`Damage_ObjTypeDamageToLink` [[asm](../asm/bank1/monster-collisions.asm#L200)].

**How a player would see it.** They can't.
**Interest:** ★★ for a programmer audience ("a byte that is both code and data").
**Probably known?** Known to disassemblers.
**Confidence:** high.

### C133. ★★ One Gleeok fireball on screen at a time, no matter how many heads

**What happens.** Every head (attached or flying) may only fire if object slot $0B is empty, and the fireball
always takes the highest free slot, which is then $0B. So the whole boss has at most one fireball in the air.
Attached heads move only on every 4th frame (one neck per frame) and roll 1 in 8 to shoot on their move frame.

**Why, in the code.** `Gleeok_Update` [[asm](../asm/bank4/gleeok.asm#L175) · [c](bank4/gleeok.c#L120)]:
```c
        MovingNeck = FrameCounter & NeckMoveFrameMask;
        if (neck_index == MovingNeck) {
            Gleeok_MoveNeck();
            Gleeok_MoveHead();
            /* ... */
            }
```
and the same `ObjType[FireballSlot_Id] == 0` test in `Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](bank4/gleeok.c#L64)].
**Interest:** ★★ reassuring for players fighting the 4-headed one.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Confidence:** High.

### C134. ★★ The neck base: hit it all you like, it can't die, but it keeps "dying" for the drop counters

**What happens.** The bottom of each neck can be hit (the body writhes), but its death is cancelled every time.
Once its HP is used up, every further hit is a cancelled kill that still adds to the 10-kill help-drop and
16-kill fairy counters. Cut heads count too, and the flying heads, unkillable, also count once their HP runs out.
Since Gleeok's own drop is decided when it dies, you can in principle steer that drop (force 5 rupees, or a
fairy at exactly 16) by tapping a neck base, as long as nothing harms Link meanwhile: being hurt zeroes both counters, and the bites come at the base.

**Why, in the code.** `Gleeok_CheckSegmentCollisions` [[asm](../asm/bank4/gleeok-head-body.asm#L128) · [c](bank4/gleeok-head-body.c#L105)]:
```c
        if (segment == Base_Id) {
            /* ... */
            Obj_ResetMetastate(segment);
                /* ... */
                }
```
Kill counting is in `Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)]: `WorldKillCount++;
if (HelpDropCount < HelpDropKills) HelpDropCount++;`. The middle neck segments are drawn only: no hit, no touch.

**Interest:** ★★ drop manipulation via an invincible body part; walkable necks are a bonus.
**Probably known?** Likely new.
**Possible in real play?** in play, while Link is not harmed (a bite zeroes the counters).
**Real-play replay:** a replay exists.
**Confidence:** High. In play (8x3c), single swings at a neck base added 3 to 8 kills, one per frame of overlap; a bite in the middle of one reset both counters.

### C135. ★★ Dead Gleeok code: a neck routine that subtracts a number from itself, and a one-headed Gleeok

**What happens.** (a) The neck-bending code computes a segment's horizontal distance as "X minus the same X",
always 0, so its horizontal-contraction branches (three jump-table entries) can never run; necks only ever
contract vertically. (b) Type $42, a one-necked Gleeok, is fully supported by the code but used by no room in
either quest, and would get the wrong palette (the palette table lists only $43-$45). (c) Each neck stores a
sixth segment that is loaded and saved every frame but never read.

**Why, in the code.** `Gleeok_StretchNeck` [[asm](../asm/bank4/gleeok.asm#L493) · [c](bank4/gleeok.c#L287)]:

`Gleeok_StretchNeck` [[asm](../asm/bank4/gleeok.asm#L493) · [c](bank4/gleeok.c#L287)]
```c
    u8 dx = ObjX[3 + middle] - ObjX[3 + middle];
    u8 distance = Math_Abs(dx, dx & 0x80);
    if (distance >= GleeokPrimarySegmentLimits[LimitAxisX])
        index++;
    if (distance >= GleeokSecondarySegmentLimits[LimitAxisX])
        index++;
    /* ... */
    case Stretch_ContractXH2:
    case Stretch_ContractXH2V1: Gleeok_ContractSegmentX(middle);    break;   /* never */
```
(b): [enemies.md](../docs/enemies.md) "Gleeok" (`Palette_BossObjTypes` [[asm](../asm/bank7/init-mode5-play.asm#L49)]). (c): `Gleeok_SegmentStartYs` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L48)] note.
**Interest:** ★★ bug + unused boss variant.
**Probably known?** One-headed Gleeok: niche (ROM hackers). The x−x bug: likely new.
**Confidence:** High.

### C136. ★★ Cut-off Gleeok heads are the fastest flyers in the game and are simply deleted at the end

**What happens.** A cut head becomes a flying head using the blue Keese's init with a top speed of $E0
(0.875 px/f per axis), and its flight never slows down or rests: it only chases (208/256 of decisions) or
wanders. It can be hit, but its death, knockback and invincibility are undone every frame. When the last neck
falls, slots 2-$0A are just emptied; the fireball in slot $0B survives the boss.

**Why, in the code.** `Gleeok_InitFlyingHead` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L240) · [c](bank4/gleeok-manhandla-gohma-inits.c#L151)]:
`Keese_InitBlue(head_index); FlyerMaxSpeedFrac = FlyingHeadMaxSpeedFrac;` and [bank4/gleeok.c](bank4/gleeok.c),
`Gleeok_UpdateFlyingHead` [[asm](../asm/bank4/gleeok.asm#L78) · [c](bank4/gleeok.c#L64)]: `u8 zero = Obj_ResetMetastate(head_index); Shove_SetDirAndDistance(zero, head_index);
ObjInvincibilityTimer[head_index] = zero;`.
**Interest:** ★★ "the flying heads are souped-up Keese".
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High.

#### Gohma (6x1c, 8x1e, 8x4d)

### C137. ★★ Gohma only takes arrows flying *up* into the fully open eye

**What happens.** Gohma refuses every weapon but the arrow. An arrow hurts only if it hits one of the two eye
parts, while the eye is fully open (96 of the 128 frames of each opening), *and* the arrow is travelling up.
A sideways arrow into the open eye does no damage but still gives Gohma ~32 frames of invulnerability. A real
hit plays the same "tink" as a miss (the parry request is made after the damage).

**Why, in the code.** `Gohma_HandleWeaponCollision` [[asm](../asm/bank4/gohma.asm#L367) · [c](bank4/gohma.c#L195)]:
```c
    bool eye_part = Part == EyePartA || Part == EyePartB;
    if (eye_part && Gohma_ObjEyeState[gohma_index] == EyeFullyOpen && ObjDir[weapon_index] == Dir_Up) {
        SampleRequest = Sample_BossCry;
        Damage_DealToMonster(gohma_index);
        Sample_PlayBossDeathCryIfDying(gohma_index);
    }
    Tune0Request = Tune0_Parry;
```
Invulnerability on any eye-part arrow with the eye open: `Shove_Begin` [[asm](../asm/bank1/shove-knockback.asm#L65) · [c](bank1/shove-knockback.c#L44)] (Gohma case).
Gohma also moves only right, left or down from its start ($80,$70), always returning; it never goes above it.

**Interest:** ★★ the "up only" rule and the misleading sound.
**Probably known?** "Shoot the eye" is common; "only upward, and the hit sounds like a miss" is niche.
**Possible in real play?** in play.
**Confidence:** High.

### C138. ★★ Gohma opens its eye and fires on the very first frame of the room, and ignores the clock

**What happens.** Its eye-open countdown starts at 0, so the eye begins opening on its first update; its shot
timer starts at 1, so the first fireball also leaves immediately. Afterwards the eye opens every 384-510 frames
(6.4-8.5 s) and fireballs come every 65 frames regardless of the eye. Gohma's update never tests the clock:
with a clock it still walks, blinks and fires (its fireballs just can't touch you). It roars with the
Dodongo's sample.

**Why, in the code.** `Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](bank4/gohma.c#L58)] (`Gohma_Update@AnimateEye` [[asm](../asm/bank4/gohma.asm#L152) · [c](bank4/gohma.c#L94)], @ShootAnimateCollide):

`Gohma_Update` [[asm](../asm/bank4/gohma.asm#L63) · [c](bank4/gohma.c#L58)]
```c
    if (Gohma_ObjNextOpenEyeCounter[gohma_index] == 0) {
        Gohma_ObjEyeOpenTimer[gohma_index] = EyeOpenTime;
        Gohma_ObjNextOpenEyeCounter[gohma_index] = NextOpenBase | Random[gohma_index];
    }
    if (FrameCounter & 1)
        Gohma_ObjNextOpenEyeCounter[gohma_index]--;
    /* ... */
    if (--Gohma_ObjShootTimer[gohma_index] == 0) {
        Gohma_ObjShootTimer[gohma_index] = ShootInterval;
        u8 fireball_index;
        Fireball_Shoot(BossFireball, &gohma_index, &fireball_index);
    }
```
`Gohma_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L221) · [c](bank4/gleeok-manhandla-gohma-inits.c#L135)]: `SampleRequest = Sample_DodongoRoar; Gohma_ObjShootTimer[gohma_index]++;`.
**How a player would see it.** Enter below Gohma with an arrow ready and fire at once: the first window is free.
**Interest:** ★★ practical timing.
**Probably known?** Runners know to shoot immediately; the 384-510 window is likely new.
**Possible in real play?** in play for the first-frame eye and shot; the clock half is not in Q1: each Gohma room holds Gohma alone, and bosses never drop a clock.
**Confidence:** High.

#### Lanmola

### C139. ★★★ Lanmolas only charge at you sideways from behind

**What happens.** At each 16-px point a Lanmola head has a 50% chance to steer toward Link. Vertically it
always goes toward him (even reversing). Horizontally it goes toward him *only if Link is facing the same
direction it would travel*, i.e. only if Link is facing away from it. Face the worm and its steering never brings it at
you along your row; it switches to the vertical approach instead (the random half still sends it your way along the row about 1 time in 10).

**Why, in the code.** `Lanmola_UpdateHead` [[asm](../asm/bank4/lanmola.asm#L167) · [c](bank4/lanmola.c#L123)] (`Lanmola_UpdateHead@TurnTowardLink` [[asm](../asm/bank4/lanmola.asm#L297) · [c](bank4/lanmola.c#L147)]):

`Lanmola_UpdateHead` [[asm](../asm/bank4/lanmola.asm#L167) · [c](bank4/lanmola.c#L123)]
```c
        TowardLinkX = ObjX[Link_Id] >= ObjX[head_index] ? Dir_Right : Dir_Left;
        TowardLinkY = ObjY[Link_Id] >= ObjY[head_index] ? Dir_Down : Dir_Up;
        bool horizontal = (TowardLinkX & LanmolaViableDirMask) && (TowardLinkX & ObjDir[Link_Id]);
        dir = horizontal ? TowardLinkX : TowardLinkY;
```
**Interest:** ★★★ a genuinely strange AI rule with a usable counter.
**Probably known?** Likely new.
**Possible in real play?** in play: in 9x55 the head came at Link along his row in 40% of its decisions with Link facing away, 9% with Link facing it, 12% with Link facing up or down.
**Confidence:** High.

### C140. ★★ Hitting a Lanmola's head kills its tail; the room keeps a wrong count; a freeze avoided by level design

**What happens.** Any segment you kill comes back to life and the worm loses its tail instead; the head is
always last. One room entry makes ten segments but records 8 monsters; only the two head deaths count as kills,
so the room is never "cleared" by count. Yet once one worm is dead the room comes back empty: Lanmola is excluded
from C128's one-kill rule, but the room's list says "1 Lanmola" and one banked kill brings that to 0. The head's direction search has no
exit if all three of its allowed directions are blocked; no Lanmola room lets a head reach such a square.

**Why, in the code.** `Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](bank4/lanmola.c#L54)] (`Lanmola_Update@FindTail` [[asm](../asm/bank4/lanmola.asm#L116) · [c](bank4/lanmola.c#L84)]):

`Lanmola_Update` [[asm](../asm/bank4/lanmola.asm#L43) · [c](bank4/lanmola.c#L54)]
```c
    ObjHP[segment_index] = RevivedHp;

    /* asm:Lanmola_Update@FindTail: the lowest slot of this worm still of the Lanmola type. */
    u8 k = segment_index < FirstWormB_Id ? WormATailBefore : WormBTailBefore;
    do
        k++;
    while (ObjType[1 + k] != Lanmola_Type);
    /* ... */
    ObjX[1 + k] = ObjX[segment_index];
    ObjY[1 + k] = ObjY[segment_index];
    if (k == WormAHeadK || k == WormBHeadK)
        return;                              /* the head was the last: it dies as an ordinary monster */
    ObjType[1 + k] = DeadDummy;              /* the tail plays the sparkle */
    Obj_ResetMetastate(segment_index);       /* and the hit segment lives on */
```
Infinite loop: `Lanmola_UpdateHead@FindNonOpposite` [[asm](../asm/bank4/lanmola.asm#L266) · [c](bank4/lanmola.c#L176)] (`do dir = RotateDir(dir); while (!(dir & mask));` inside
an unbounded `for (;;)`). Count: [enemies.md](../docs/enemies.md) "Lanmola" (`Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](bank4/zelda-lanmola-inits.c#L46)] sets `RoomObjCount` to 8).
**Interest:** ★★ the tail-swap illusion plus a latent freeze.
**Probably known?** Tail-swap: niche. Freeze: likely new.
**Possible in real play?** in play; the head-search freeze is not (no Lanmola room lets a head reach such a square).
**Confidence:** High.

#### Manhandla

### C141. ★★ One bomb kills Manhandla, and killing hands together makes it slower

**What happens.** Each hand has $40 HP, exactly a bomb's damage, and a blast hits every segment within $18
pixels. A bomb near the centre kills all four hands in the same frame, and the last of them takes the base with
it. The speed-up is applied once per *frame* in which hands died, not once per hand: kill two hands in one
frame and Manhandla stays half a pixel per frame slower for the rest of the fight. Its speed also applies in
full to *both* axes on a diagonal, so diagonal movement is about 1.4x faster.

**Why, in the code:** `Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](bank4/manhandla.c#L54)]:

`Manhandla_Update` [[asm](../asm/bank4/manhandla.asm#L60) · [c](bank4/manhandla.c#L54)]
```c
        if (Manhandla_SegmentJustDied != 0) {
            /* Every segment's speed (slots 5 down to 1) goes up by half a pixel a frame. */
            for (int segment = ManhandlaBase_Id; segment >= 1; segment--) {
                u16 frac = Manhandla_ObjSpeedFrac[segment] + ManhandlaSpeedStep;
                Manhandla_ObjSpeedFrac[segment] = (u8)frac;
                Manhandla_ObjSpeedWhole[segment] += frac >> 8;     /* the carry */
            }
            Manhandla_SegmentJustDied = 0;   /* it may have counted more than one hand */
        }
```
and `Manhandla_Move` [[asm](../asm/bank4/manhandla.asm#L316) · [c](bank4/manhandla.c#L189)]: `if (dir & Dir_Right) ObjX += pixels; ... if (dir & Dir_Down) ObjY += pixels;`.
`Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](bank4/manhandla.c#L124)].

**How a player would see it.** Bomb Manhandla's middle: instant kill. Kill hands one by one: 0.5 -> 1.0 -> 1.5
-> 2.0 px/frame.
**Interest:** ★★ the bomb trick is known; the "multi-kill skips a speed-up" proof isn't.
**Probably known?** Bomb: common. Speed detail: new.
**Possible in real play?** in play, when one blast covers all four hands (3 of 102 real fights; more often a blast killed the last two or three).
**Real-play replay:** a replay exists.
**Confidence:** High.

### C142. ★★ Manhandla's centre is a kill-counter pump

**What happens.** The base can be hit but never dies: the code resets its death every frame and clears its
invincibility every frame. Once its HP is gone, *every frame* a weapon overlaps it counts as a fresh kill in
the drop counters (`WorldKillCount`, `HelpDropCount`). So poking the centre pushes the "16th kill gives a fairy"
count past 16 (no fairy) and maxes the "10th kill gives a forced drop" counter, and a bomb blast on the base
counts once per frame of the blast. If a bomb hit is the one that reaches 10, the next forced drop is a bomb.

**Why, in the code:** `Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](bank4/manhandla.c#L124)]:

`Manhandla_CheckCollisions` [[asm](../asm/bank4/manhandla.asm#L206) · [c](bank4/manhandla.c#L124)]
```c
    Collision_CheckMonsterVsWeaponsAndLink(&segment_index, &unused_y);
    /* ... */
    if (is_base)
        ObjInvincibilityTimer[segment_index] = 0;   /* never temporarily invincible */
    /* ... */
    if (is_base) {
        ObjMetastate[segment_index] = zero;          /* Metastate_Normal: the base dies only with the last hand */
        return segment_index;
    }
```
`Damage_KillMonster` [[asm](../asm/bank1/weapon-damage-death.asm#L216) · [c](bank1/weapon-damage-death.c#L159)]: `WorldKillCount++; if (HelpDropCount < 10) HelpDropCount++;`.

**How a player would see it.** Hold the sword out against the base: the "monster harmed" sound repeats. The last
hand's drop (Manhandla's only drop) then becomes the forced 5 rupees, or a bomb.
**Interest:** ★★ a hidden counter exploit.
**Probably known?** New.
**Possible in real play?** in play, while Link is not harmed (a hit zeroes the counters).
**Confidence:** High. Poking the base before killing the last hand forced its drop to 5 rupees, and in play the base added 1 to 4 kills per frame.

### C143. ★ Manhandla's start-up reads its X offsets out of its Y table

**What happens.** Manhandla's init places four hands around the base using an X-offset table only 2 bytes long;
for hands 2-4 it runs off the end into the Y table, which happens to hold the right values (0, −16, +16). The
base also takes whatever spawn spot slot 5 got, not slot 1's.

**Why, in the code.** `Manhandla_Init` [[asm](../asm/bank4/gleeok-manhandla-gohma-inits.asm#L155) · [c](bank4/gleeok-manhandla-gohma-inits.c#L106)]:
```c
        ObjX[slot] = ObjX[Base_Id] + Manhandla_SegmentOffsetsX[segment];
        ObjY[slot] = ObjY[Base_Id] + Manhandla_SegmentOffsetsY[segment];
```
**Interest:** ★ byte-saving trick.
**Probably known?** Likely new.
**Possible in real play?** in play: every Manhandla (no visible effect).
**Confidence:** High.

#### Moldorm

### C144. ★★★ Moldorm: kill any segment and the *tail* dies instead

**What happens.** When any Moldorm segment's HP runs out, that segment survives with full HP and the worm's last
segment (lowest slot still a Moldorm) is teleported to the spot you hit and dies there. So the death sparkle
appears where you struck, but it's the tail that disappears. Five kills anywhere end a worm, and the head always
dies last: you can't behead a Moldorm. Damage you put into the tail earlier is wasted if the tail is the one
sacrificed.

**Why, in the code:** `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](bank4/moldorm.c#L36)]:

`Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](bank4/moldorm.c#L36)]
```c
    ObjHP[segment_index] = MoldormSegmentHP;
    /* ... */
    u8 tail = segment_index < MoldormWormB_FirstSlot ? FirstMonster_Id : MoldormWormB_FirstSlot;
    while (ObjType[tail] != Moldorm)
        tail++;
    /* ... */
    ObjX[tail] = ObjX[segment_index];
    ObjY[tail] = ObjY[segment_index];

    if (tail == MoldormHeadA_Id || tail == MoldormHeadB_Id)
        return;                         /* the worm's last segment: the head dies as a Moldorm */

    ObjType[tail] = DeadDummy;           /* starts its death on its next update */
    Obj_ResetMetastate(segment_index);   /* this segment lives on */
```

**How a player would see it.** Hit the head: the head flashes on, the tail end vanishes.
**Interest:** ★★★ visual "wait, what?" with a clean explanation.
**Probably known?** Players see the worm shorten from the tail; the mechanism is likely new.
**Possible in real play?** in play.
**Confidence:** High.

### C145. ★★ A boomeranged Moldorm keeps crawling but can't hurt you

**What happens.** The boomerang stuns a Moldorm segment, but nothing in the Moldorm's update looks at the stun
timer, so it keeps moving normally. The shared touch test, however, refuses any touch from a stunned object. So
the boomerang turns a segment into a harmless ghost for about 160 frames, unless the sword "kills" it: the cancelled death (the tail dies instead, C144) clears its stun, and it can bite on that same frame. Only the two heads steer; every $10
frames each body segment takes the old direction of the one ahead. Body segments with no direction yet sit
invisible and untouchable at the start point.

**Why, in the code:** `Moldorm_Update` [[asm](../asm/bank4/moldorm.asm#L59) · [c](bank4/moldorm.c#L36)]: `if (InvClock == 0) { Moldorm_ControlFlight(seg);
Flyer_Move(seg); }` (no stun test); `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)]:
`if ((ObjInvincibilityTimer[Link] | InvClock | ObjStunTimer[Link] | ObjStunTimer[obj]) != 0) return;`.
`Moldorm_PropagateDirs` [[asm](../asm/bank4/moldorm.asm#L229) · [c](bank4/moldorm.c#L163)].

**Interest:** ★★ counterintuitive.
**Probably known?** New.
**Possible in real play?** in play; a stunned segment that the sword "kills" is unstunned on that frame and can bite.
**Real-play replay:** a replay exists.
**Confidence:** High. In play (2x3e), Link stood within 6 pixels of a stunned segment on 253 frames without being hurt; 5 real hurts came from stunned segments on the frame the sword "killed" them.

#### Patra

### C146. ★★★ Kill Patra's second child and the orbit pattern freezes forever

**What happens.** Patra's children switch between two orbit patterns (circle and ellipse, or small and huge
circle). The switch fires only when the maneuver timer is 0 *and* the child in slot 3 is at angle 0. Slot 3 is
the second child to appear. Kill that child and its angle byte stops changing, so (unless it died exactly at
angle 0) Patra never switches pattern again. The docs' observations: no switch in 1500 frames after killing that child,
5-6 switches otherwise. Also: Patra's body takes no weapon tests at all while any child lives, and the children
are untouchable (and harmless) until the eighth has appeared.

**Why, in the code:** `Patra_Update` [[asm](../asm/bank4/patra.asm#L62) · [c](bank4/patra.c#L39)]:

`Patra_Update` [[asm](../asm/bank4/patra.asm#L62) · [c](bank4/patra.c#L39)]
```c
    if ((ObjTimer[patra_index + 1] | ObjAngleWhole[PatraAngleWatch_Id]) == 0) {
        Patra_ObjManeuverIndex[patra_index] ^= ManeuverToggle;
        ObjTimer[patra_index + 1] = Patra_ManeuverTimes[leftover_y];
    }
```
[`Patra_Update@TryChangeManeuver`](../asm/bank4/patra.asm#L96). Bonus quirk in the same lines: on the frame Patra dies the reload index
is the collision code's leftover Y ($10), past the 2-byte `Patra_ManeuverTimes` [[asm](../asm/bank4/patra.asm#L52)].

**How a player would see it.** Count children as they pop out above Patra; kill the second one first, and the
ring stops changing shape.
**Interest:** ★★★ actionable and strange.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Confidence:** High (code plus the docs' observations in play).

### C147. ★★ Patra's "big orbit" isn't a circle around Patra

**What happens.** The children are not placed on a circle around Patra. Each frame they *add* a sine/cosine step
to their own position, plus Patra's last movement. The pattern switch only changes the step size, so the new
pattern is drawn from wherever each child happens to be. For the second Patra type that makes the ring swell
from about 21 to 85 pixels and back once per orbit, centred on a point on the far side of Patra. For the first
type the "ellipse" sends children through Patra's middle.

**Why, in the code:** `Obj_MoveAlongOrbit` [[asm](../asm/bank4/orbit-rotation-math.asm#L51) · [c](bank4/orbit-rotation-math.c#L35)] ("The object is not placed on a circle
around a centre: each frame it moves by +sin and -cos of its angle scaled by its q-speed"); [bank4/patra.c](bank4/patra.c),
`Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](bank4/patra.c#L142)]:

`Patra_UpdateChild_State1Orbit` [[asm](../asm/bank4/patra.asm#L261) · [c](bank4/patra.c#L142)]
```c
    ObjX[child_index] += Flyer_ObjOffsetX[Patra_Id];
    ObjY[child_index] += Flyer_ObjOffsetY[Patra_Id];

    AngleStepHi = 0;
    Obj_DecreaseOrbitAngle(ObjType[child_index] == PatraChild1 ? Child1AngleStep : Child2AngleStep, child_index);
    /* ... */
    ObjY[child_index] = Obj_MoveAlongOrbit(cosine_bits, child_index, sine_bits);
```

**Interest:** ★★ nice "how it really works" segment.
**Probably known?** New.
**Possible in real play?** in play.
**Confidence:** High; the docs' observations measured the ring sizes.

---

## World and overworld

### C148. ★★★ The screen wrap: one frame of sideways input skips a grid point

**What happens.** In the overworld, walking toward a screen edge, tapping a perpendicular direction for
exactly one frame at the right moment and then going on makes Link walk *past* the edge without a room
change; his position wraps round to the other side of the same screen.

**Why, in the code.** Two rules collide. Between grid points a perpendicular press close to the last grid
point *reverses* Link and rewrites his grid offset as seen from the next grid point (−3 becomes +5). Pressing
the original direction again is a plain turn-back, which keeps the offset as it is; its sign is now opposite
to the heading, so it counts *toward* 0 at the next grid point instead of toward ±8. Link moves 1, 2, 1, 2
pixels per frame; a 2-pixel frame steps the offset from +1 to −1, so no frame ever starts at offset 0 at the
edge. The edge test only runs on a frame that starts at offset 0, and compares for *equality*.

`Link_ModifyDirOnGridLine` [[asm](../asm/bank5/link-handle-input.asm#L338) · [c](bank5/link-handle-input.c#L208)]:

`Link_ModifyDirOnGridLine` [[asm](../asm/bank5/link-handle-input.asm#L338) · [c](bank5/link-handle-input.c#L208)]
```c
    if (both == Dir_Horizontal || both == Dir_Vertical) {
        Link_SetDirAndInputDir(Dir_ReverseIndexToDir[input_index]);
        return;
    }
    /* ... */
    ObjDir[Link_Id] = ReversedDir;
    /* The same position seen from the other heading: 8 + n for a negative n, n - 8 for a positive one. */
    offset = ObjGridOffset[Link_Id];
    u8 base = (offset & SignBit) ? LinkGridCell : (u8)-LinkGridCell;
    NegatedOffset = Math_Negate(offset);
    ObjGridOffset[Link_Id] = base - NegatedOffset;
```
`Link_CheckScreenEdge` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L243) · [c](bank7/walker-collision-screen-edge.c#L185)]:
```c
    EdgeCoord = coord;
    if (EdgeCoord != Link_ScreenEdgeBounds[dir_index])
        return;
```
The C file header of [bank5/link-handle-input.c](bank5/link-handle-input.c) names it outright: "a 2-pixel frame can step it over 0, and Link
crosses that grid point with no frame at offset 0."

**How a player would see it.** Left edge of ox77 on row Y $8D: from rest at X $08 (having walked a full cell
left into it), Left 2 frames, Up 1 frame, then Left: Link passes X $00 and reappears at X $FF of the same
screen (observed in play). Right edge: from X $E0, Right 8, Up 1, Right (observed in play). Works on all four edges.

**Interest:** ★★★ The best-known Zelda 1 glitch, shown to be one shared fault (an unchecked grid point), not
an edge bug at all.
**Probably known?** The glitch: common speedrunner knowledge. The exact cause (offset sign after a
**Possible in real play?** in play: the known screen wrap.
reverse-then-forward, the 1-2-1-2 cadence deciding whether it works): likely new to most.
**Real-play replay:** a replay exists.
**Confidence:** High; observed frame by frame in play, per the docs ([mechanics.md](../docs/mechanics.md) "# Screen wrap (overworld)").

**Second write-up: "The screen wrap, in two lines of code".**

**What happens.** The known overworld screen wrap: one frame of perpendicular input 5 pixels short of the edge makes
Link reverse with a rewritten grid offset; reversing back leaves the offset counting toward 0 with the wrong sign,
a 2-pixel frame steps it from +1 to -1, and the edge test (which demands an exact match, on a frame that starts at
offset 0) never fires.

**Why, in the code.** `Link_ModifyDirOnGridLine` [[asm](../asm/bank5/link-handle-input.asm#L338) · [c](bank5/link-handle-input.c#L208)]:
*(code excerpt same as the main write-up's, omitted)*
`Link_CheckScreenEdge` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L243) · [c](bank7/walker-collision-screen-edge.c#L185)]: `if (EdgeCoord !=
Link_ScreenEdgeBounds[dir_index]) return;`.
[mechanics.md](../docs/mechanics.md) has full frame tables and the softlock rows between ox74 and ox75.

**Interest:** ★★★ (the best-known glitch; this is the proof).
**Probably known?** Known glitch; the mechanism is less known.
**Confidence:** High (observed in play).

### C149. ★★★ The map has no columns: left off column 0 is the last room of the row above

**What happens.** The next room is `RoomId ± 1` or `± $10` in 8 bits, with no column test. Leaving any
column-0 screen to the left lands in the column-15 screen one row *up*; leaving column 15 to the right lands
in column 0 one row *down*.

**Why, in the code.** `Room_CalcNextRoomForDoor` [[asm](../asm/bank5/next-room-calc.asm#L76) · [c](bank5/next-room-calc.c#L38)]:
```c
    UnusedUniqueRoomId = Room_GetUniqueRoomId();
    NextRoomId = Room_NextRoomIdOffsets[index] + RoomId;
    if (CurLevel == Level_Overworld)
        Maze_CheckStep();           /* the Lost Woods and Lost Hills may keep Link in the room */
    if (NextRoomId & NoRoom)
        Mode_LeaveLevelToOW();      /* falls in */
```
Normal play never notices, because every column-0 and column-15 overworld screen has a solid outer column
(checked against the decoded layouts: no edge screen of the 16 x 8 map has a walkable square on its outer
edge). The screen wrap makes it reachable: a right wrap in ox60 (row 6, column 0) leaves Link at X $00
*inside* the solid left wall, and then:

`Link_StopAtUnwalkableTile` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L167) · [c](bank7/walker-collision-screen-edge.c#L127)]:
```c
    if (CurLevel == Level_Overworld)
        link_index = Spawn_CheckTouchedArmosOrGravestone();
    ButtonsPressed[Controller_1] = Obj_ResetMovingDir();
    if (CurLevel == Level_Overworld)
        Walker_AcceptMovingDir(link_index);
```
So Left at X $00 fires the edge test into a wall, and ox60 − 1 = ox5F, the last screen of row 5.

**How a player would see it.** ox60, row Y $8D: Right 7, Up 1, Right 15 (X $00 on frame 23, inside the wall),
Left 1: 104 frames later Link stands in ox5F at (X $F0, Y $8D) *on the water*, because the arrival spot of a
room change is never tested against the new screen (observed in play). With the ladder, a ladder clip from there reaches
the overworld's only room-item heart container in ox5F (C151).

**Interest:** ★★★ "The overworld is one long strip": a visible proof that the map is a flat list of 128 rooms.
**Probably known?** The row wrap: niche/possibly new. The ox5F route: likely new.
**Possible in real play?** in play: ox60 to ox5F.
**Real-play replay:** a replay exists.
**Confidence:** High (both observed in play).

### C150. ★★★ The grid-point skip: block clip, stair skip, and why the sword helps

**What happens.** The trick of C148 works at *any* grid point, not only at screen edges. Everything that is
tested only on a grid point is skipped once: the tile ahead (so Link walks 8 pixels into a block), the screen
edge, the stairs and cave check, and a laid ladder's stop.

**Why, in the code.** Warps share the offset-0 requirement. [bank5/warps-stairs-caves.c](bank5/warps-stairs-caves.c),
`Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](bank5/warps-stairs-caves.c#L42)]:
```c
    if ((UndergroundExitType | ObjGridOffset[Link_Id]) != 0)
        return;     /* a branch to Warp_CheckUnderLink_Return */
```
and Walker_Move's tile test (`Walker_CheckTileCollision` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L89) · [c](bank7/walker-collision-screen-edge.c#L33)]):

`Walker_CheckTileCollision` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L89) · [c](bank7/walker-collision-screen-edge.c#L33)]
```c
    if (ObjGridOffset[walker_index] != 0)
        return;
```
After the skip Link stands half inside a block; his hotspot is then in the block's lower tile row, and a
sideways test reads only the tile *beside* him, never the one he stands in, so he can walk out sideways.

**How a player would see it.** 1x22 (the diamond room): from rest on (X $A0, Y $AD), Up 14, Right 1, Up 10:
Link is at (X $A0, Y $8D) inside the east block; Left 22 frames walks him onto the stairs in the middle of the
diamond, 117 frames from the east door, no bomb and no push needed (observed in play). The same layout is used by
5x06, 5x64, 7x1A, 7x29, 8x1F, 8x7C and seven level 9 rooms. With the sword there is a second working frame:
A on the frame that starts 1 pixel past the previous grid point, then the sideways tap (observed in play).
Dungeon *walls* cannot be clipped: room bounds are tested every frame by inequality.

**Interest:** ★★★ One bug, many tricks: wrap, block clip, ladder clip, stair skip.
**Probably known?** Block clips: known to runners; the shared cause and the "no second skip in a row" rule
(the cadence after a skip is always wrong for the next grid point): likely new.
**Possible in real play?** in play: 1x22 (into the east block, onto the stairs) and 7x1A (through the west block, with its Goriyas alive), with no push and no kill; the other rooms with this layout (5x06, 5x64, 8x1F, 8x7C, level 9) are not redone from play.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play, including 46,650 attempts at a second skip, none passing).

### C151. ★★★ The ladder clip: one ladder, three squares of water

**What happens.** The ladder normally bridges one square. With the skip it carries Link across two or three.

**Why, in the code.** Only the grid point at distance 0 from the ladder consults the tile ahead; at every
other distance, facing the ladder's way, case A moves Link "whatever the tile test or the room bound said".
Skip the distance-0 test and he walks on; at distance $10 the ladder is put away and, if water is still
ahead, a new one is laid at once (a relay).

`Ladder_CheckAndDraw` [[asm](../asm/bank5/ladder.asm#L44) · [c](bank5/ladder.c#L40)]:
```c
        dir = ObjDir[Link_Id];
        if (Distance != 0 && dir == ObjDir[slot])
            break;                                      /* A */
        dir = ObjDir[slot];
        if (dir == MovingDir)
            break;                                      /* B */
```
Because the ladder runs after the room-bound test, it can also carry Link 8 pixels *past* a dungeon's top
bound, the only way to beat a dungeon wall.

**How a player would see it.** 4x21 (island room), from rest at (X $78, Y $8D): Up 8, Left or Right 1, Up 34:
Link crosses both water squares and ends at (X $78, Y $55), 8 pixels into the top wall; bomb the N wall from
the door spot to go on (observed in play). ox5F after C149: Left 9, Up 1, Left 22 takes the heart container (observed in play).

**Interest:** ★★★ The ladder item has no timer and no length; it is a state machine you can lie to.
**Probably known?** Niche.
**Possible in real play?** in play: ox5F's heart container, from a real arrival by the C149 wrap with the ladder (the grid rule: a full cell into X $E8, Left 2, Up 1, Left); 4x21 is not redone from play.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play).

### C152. ★★★ Diagonals: the overworld prefers up/down, dungeons slide, and doors are magnetic

**What happens.** Hold a diagonal with both ways open. In the overworld Link always walks the *vertical* way.
In a dungeon he turns once, then keeps that heading until blocked. And dungeons have hidden "door magnets":
on the columns in front of the left and right doors he always turns, and at the top door's floor spot he
turns up into it, but only if he was already walking sideways along the top row. The bottom door has no magnet of
its own, yet an open bottom doorway still catches him.

**Why, in the code.** Directions are tried right, left, down, up, so the last walkable one found is vertical.
`Link_ModifyDirAtGridPoint_HaveInput` [[asm](../asm/bank5/link-handle-input.asm#L157) · [c](bank5/link-handle-input.c#L130)]:
```c
        Link_GoStraight++;
        go_straight_when_diag = 0;
        dir = WalkableDir;

        if (WalkableCount != 1 && CurLevel != Level_Overworld) {
            /* ... */
            if (link_x == SideDoorColumnLeftX || link_x == SideDoorColumnRightX) {
                turn = !(link_y == AboveSideDoorRowY && (ObjDir[Link_Id] & Dir_Down));
            } else {
                go_straight_when_diag = Link_GoStraightWhenDiagInput;
                bool at_top_door = link_x == TopDoorColumnX && link_y == TopFloorRowY;
                turn = go_straight_when_diag == 0 || (at_top_door && (ObjDir[Link_Id] & Dir_Horizontal));
```
`Link_GoStraight` also makes the sideways half of the diagonal be ignored until the next grid point.

**How a player would see it.** Overworld, open field: hold Up+Right; Link goes straight up, never right, until
something blocks up. Dungeon: walk down the left column (X $20) holding Down+Left; at the side door's row he
snaps into the door (but not 8 pixels early: the Y $85 exception). Walk along the top row holding Left+Up:
at X $78 he turns into the top door if he was already walking left along that row (from a standstill facing
sideways he turns up at once and stalls against the wall). Along the bottom row holding Left+Down he turns down
into an *open* bottom doorway at X $78 and leaves the room; he walks past only a closed bottom door.
There is also an unreachable infinite loop here (with no facing, two labels branch to each other).

**Interest:** ★★★ A built-in steering assist that players feel but never see; plus a top/bottom asymmetry.
**Probably known?** "Diagonals are weird in Zelda" is felt; the rules and the door magnets: likely new.
**Possible in real play?** in play; the infinite loop it mentions is unreachable.
**Real-play replay:** a replay exists.
**Confidence:** High; every rule above was seen in play (Up+Right at ox77; the one turn, both side-door and top-door magnets, the top-row stall and the open bottom door in 1x73).

**Second write-up: "Diagonals: the overworld goes vertical, dungeons zigzag".**

**What happens.** With two directions held and both open, the overworld always picks the vertical one; a dungeon
alternates, turning once then going straight, so Link staircases. Near the side doors the dungeon always turns, so
a diagonal never runs you past a side door.

**Why, in the code.** `Link_ModifyDirAtGridPoint_HaveInput` [[asm](../asm/bank5/link-handle-input.asm#L157) · [c](bank5/link-handle-input.c#L130)]:
*(code excerpt same as the main write-up's, omitted)*
Labels: `Link_ModifyDirAtGridPoint` [[asm](../asm/bank5/link-handle-input.asm#L117) · [c](bank5/link-handle-input.c#L85)]. Also a kept quirk: at the top
door spot with no facing the asm would loop forever (Link always has a facing, so it never happens).

**Interest:** ★★.  **Probably known?** Known by feel to runners.  **Confidence:** High.

### C153. ★★★ ox1F's invisible gap and ox0F's jingle

**What happens.** In ox1F one column of wall (X $80, above Y $56) is walkable for Link only. It leads up into
ox0F, the top-right corner, and every time Link *walks* into ox0F the "secret found" jingle plays. ox0F holds a
"secret to everybody" cave worth 100 rupees in Q1 (in Q2 it is a shop, but the jingle still plays).

**Why, in the code.** `Tile_GetAtObjOffset` [[asm](../asm/bank7/tile-collision.asm#L97) · [c](bank7/tile-collision.c#L71)]: "Quirk
kept: OW room $1F, Link tested vertically at X $80 with Y < $56 gets $26: a wall he can walk through."
`Mode5Play_Init` [[asm](../asm/bank7/init-mode5-play.asm#L60) · [c](bank7/init-mode5-play.c#L34)]:
```c
        if (RoomId == SecretTuneRoom && UndergroundExitType == 0)
            Tune1Request = Tune1_Secret;
```
Both are hard-coded room numbers: the only walk-through wall and the only "jingle on entry" in the game.
Monsters cannot use the gap (the override is for slot 0 only).

**Interest:** ★★★ A hand-coded secret passage and a hand-coded reward sound.
**Probably known?** The passage: known to players who read guides; the jingle being hard-coded: likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

**Second write-up: "ox0f plays the secret jingle on entry, in both quests".**

**What happens.** Walking into the far north-east screen plays the "secret found" tune every time (not when coming
up from its cave). In Q1 the room holds a secret 100-rupee cave; in Q2 the same room holds a shop, but the jingle
still plays: the check has no quest test.

**Why, in the code.** `Mode5Play_Init` [[asm](../asm/bank7/init-mode5-play.asm#L60) · [c](bank7/init-mode5-play.c#L34)]:
*(code excerpt same as the main write-up's, omitted)*
Room data: [docs/levelblock-ow.md](../docs/levelblock-ow.md) (Q1 cave $22 "IT'S A SECRET TO EVERYBODY", Q2 cave $20 shop).

**Interest:** ★★.  **Probably known?** Q1 jingle known to some; Q2 leftover likely new.  **Confidence:** High.

**Second write-up: "ox1f's walk-through wall is a hard-coded pixel".**

**What happens.** The hidden passage in ox1f is not a special tile: the tile reader is patched so that Link, testing
up or down at exactly X $80 with Y < $56 in that room, reads a walkable tile.

**Why, in the code.** `Tile_GetAtObjOffset` [[asm](../asm/bank7/tile-collision.asm#L97) · [c](bank7/tile-collision.c#L71)]:

`Tile_GetAtObjOffset` [[asm](../asm/bank7/tile-collision.asm#L97) · [c](bank7/tile-collision.c#L71)]
```c
    if (obj_index == Link_Id && RoomId == WallRoomOW && (ProbeDir & Dir_Vertical)
        && ObjX[Link_Id] == WallRoomX && ObjY[Link_Id] < WallRoomMaxY)
        ObjCollidedTile[Link_Id] = Tile_OWFloor;
```

**Interest:** ★★ (one-pixel special case).  **Probably known?** The passage is known; the hard-code is new.
**Confidence:** High.

### C154. ★★★ The whirlwind: facing picks the order, and a second tune re-aims it

**What happens.** Each flute tune steps the destination level once, then on to the next level whose Triforce
piece you own: forward if you face right or up, backward if you face left or down. The destination is read at
the moment the whirlwind *touches* Link. Playing the flute again while the first whirlwind is still crossing
makes no second whirlwind but does step the destination again, so you can re-aim it.

**Why, in the code.** `Whirlwind_StepLevelIndex` [[asm](../asm/bank1/whirlwind.asm#L314) · [c](bank1/whirlwind.c#L160)] and `Whirlwind_Summon` [[asm](../asm/bank1/whirlwind.asm#L243) · [c](bank1/whirlwind.c#L127)]
(`Whirlwind_StepLevelIndex` [[asm](../asm/bank1/whirlwind.asm#L314) · [c](bank1/whirlwind.c#L160)], `Whirlwind_Summon` [[asm](../asm/bank1/whirlwind.asm#L243) · [c](bank1/whirlwind.c#L127)]):

`Whirlwind_StepLevelIndex` [[asm](../asm/bank1/whirlwind.asm#L314) · [c](bank1/whirlwind.c#L160)]
```c
    TeleportingLevelIndex++;
    if (ObjDir[Link_Id] & Dir_Increasing)
        return;
    TeleportingLevelIndex -= 2;
```

`Whirlwind_Summon` [[asm](../asm/bank1/whirlwind.asm#L243) · [c](bank1/whirlwind.c#L127)]
```c
    Whirlwind_StepLevelIndex();
    /* ... */
    if (IsWhirlwindSummoned || WhirlwindTeleportingState != Teleport_None)
        return;
```
and in `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)], at the touch:

`Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)]
```c
            WhirlwindPrevRoomId = Whirlwind_PrevRoomIds[TeleportingLevelIndex & LevelIndexMask];
```
Each tune freezes play for $98 frames (`Flute_Wield` [[asm](../asm/bank7/flute.asm#L49) · [c](bank7/flute.c#L26)]).

**How a player would see it.** Face left and play: the whirlwind goes to the previous level. Play, then play
again once the first tune's 152-frame freeze has ended, before the whirlwind reaches you: it takes you one level
further.
**Interest:** ★★★ Destination control nobody explains in the manual.
**Probably known?** Facing rule: known to some runners; re-aiming mid-flight: possibly new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High; seen in play at ox0B: facing down picks level 5, facing right level 2, and a second play after the freeze, with the whirlwind already out, sends the one whirlwind to level 4 instead.

**Second write-up: "The way Link faces picks the whirlwind's destination".**

**What happens.** Each play steps the destination: forward (next level) when Link faces right or up, backward when
he faces left or down, skipping levels whose Triforce piece he lacks. The step happens even when no whirlwind can
come, so a second play before boarding redirects the whirlwind already on screen.

**Why, in the code.** `Whirlwind_StepLevelIndex` [[asm](../asm/bank1/whirlwind.asm#L314) · [c](bank1/whirlwind.c#L160)] / `Whirlwind_Summon` [[asm](../asm/bank1/whirlwind.asm#L243) · [c](bank1/whirlwind.c#L127)]:
*(code excerpt same as the main write-up's, omitted)*
The redirect is observed in play in [items.md](../docs/items.md) (two plays facing
down from ox0b: set down in ox45).

**How a player would see it.** Face left to go back a level instead of forward.

**Interest:** ★★.
**Probably known?** Facing rule: known to runners; the mid-flight redirect: niche.
**Confidence:** High (observed in play).

### C155. ★★ Why it is a dungeon-proof glitch: three separate guards

**What happens.** The same press never wraps you out of a dungeon room.

**Why, in the code.** Dungeons stack three defences, any one of which kills the trick: room bounds hold Link
every frame by inequality outside doorways; inside a doorway the input is forced onto the facing axis; and in
the outer border band a dungeon strips the perpendicular bit before the movement rules see it.

`Link_ModifyDirInDoorway` [[asm](../asm/bank5/doorway.asm#L52) · [c](bank5/doorway.c#L36)]:
```c
    u8 kept = ObjDir[Link_Id] & ObjInputDir[Link_Id];
    if (kept == Dir_None) {
        u8 dir_index;
        kept = Dir_GetOpposite(ObjDir[Link_Id], &dir_index) & ObjInputDir[Link_Id];
        if (kept == Dir_None)
            kept = ObjDir[Link_Id];
    }
```
`Link_MaskInputInBorder` [[asm](../asm/bank5/border-input-mask.asm#L119) · [c](bank5/border-input-mask.c#L68)]:
```c
    if (CurLevel == Level_Overworld || ButtonsMask != KeepNone)
        return;
    u8 axis = (ObjDir[Link_Id] & Dir_Vertical) ? Dir_Vertical : Dir_Horizontal;
    ObjInputDir[Link_Id] &= axis;
```

**How a player would see it.** In a doorway, holding only Left or Right makes Link keep walking forward
(a "magnet"); near a dungeon edge a sideways tap just pauses him (observed in play: 2x7d top doorway, every position).

**Interest:** ★★ Explains why the wrap is overworld-only, and shows the developers knew the edge was fragile.
**Probably known?** Niche.
**Possible in real play?** in play.
**Confidence:** High (observed in play, per the docs).

### C156. ★★ Walking off the top-left corner of the world reloads it at the start screen

**What happens.** Room ox00 minus 1 is $FF, which has bit 7 set, "no such room". The
code's answer to "no room" is the dungeon-exit path: load the overworld from scratch.

**Why, in the code.** Same excerpt as C149: `if (NextRoomId & NoRoom) Mode_LeaveLevelToOW();`, and
`Mode_LeaveLevelToOW` [[asm](../asm/bank5/next-room-calc.asm#L107) · [c](bank5/next-room-calc.c#L63)]:
```c
    NextRoomDir = zero;
    CurLevel = zero;
    GameMode = Mode_LoadLevel;
    UndergroundExitType = UndergroundExit_Dungeon;
```
ox00's right edge is open on row 5 (Y $8D), and its two left columns are solid, the same shape as ox60. A right
wrap there should leave Link at X $00 inside the wall; Left would then compute room $FF and reload the
overworld. That load would start in `LevelEntranceRoomId` if one were remembered, but every overworld load
clears it to $FF, so in the overworld it is always $FF and the reload always starts at ox77.

**How a player would try it.** Enter ox00 from ox01 on row Y $8D, do the right wrap (C148), then press Left.
The screen reloads and Link stands at the start screen (ox77's cave mouth), with no death and his hearts unchanged.

**Interest:** ★★ A "warp to start" with no Up+A and no heart reset.
**Probably known?** Unknown; possibly new.
**Possible in real play?** in play: right wrap in ox00 entered from ox01, then Left; Link always comes out at ox77's cave mouth (the last-entrance branch needs `LevelEntranceRoomId` set, which the overworld never has).
**Real-play replay:** a replay exists.
**Confidence:** High: seen in play, walking from a real game into ox00 from ox01; Link came out at ox77's cave mouth with his hearts unchanged.

**Checked against the code and in play (correction).** The reload works as described: no death, no heart change, modes 6, 7, 2, 3, 4, 5. But in play it always lands at ox77's cave mouth ($40, $4D): `LevelEntranceRoomId` is consumed every time the overworld is loaded, so it always reads $FF while Link is in the overworld. The "last dungeon entrance" branch was seen only with the value written into RAM ($22: out at the level 6 entrance). It is a warp to the start screen, never to a dungeon entrance.

### C157. ★★ No items near the edge: the border bands

**What happens.** Facing a screen edge within about two squares of it, B does nothing (no boomerang, bomb,
candle, arrow), though the sword still works. In the last cell before the edge even the sword is refused.
And for a few frames after walking into a new screen (the edge *behind* you) every new press is ignored.

**Why, in the code.** `Link_FilterInput` [[asm](../asm/bank5/border-input-mask.asm#L54) · [c](bank5/border-input-mask.c#L37)] and the table
`Link_BorderBounds` [[asm](../asm/bank5/border-input-mask.asm#L38)] ([asm/bank5/border-input-mask.asm](../asm/bank5/border-input-mask.asm): outer OW $D6/$45/$E9/$07, outer UW $C6/$55/$D9/$17,
inner $BE/$54/$D1/$1F for down/up/right/left):

`Link_FilterInput` [[asm](../asm/bank5/border-input-mask.asm#L54) · [c](bank5/border-input-mask.c#L37)]
```c
    Link_MaskInputInBorder(KeepOnlyA, side + InnerBounds);
    /* ... */
    if (ButtonsMask == NotReached) {
        TestDir = ObjDir[Link_Id];
        Dir_GetOpposite(ObjDir[Link_Id], &side);
    }
    if (CurLevel != Level_Overworld)
        side += OuterUWBounds;
    Link_MaskInputInBorder(KeepNone, side + OuterOWBounds);     /* falls in */
```
Off-by-one: in a dungeon the outer "up" bound ($55) is one pixel *outside* the inner one ($54), so facing up at
exactly Y $54 neither test hits and both buttons work.

**How a player would see it.** Overworld: walk to within two squares of the right edge facing right, press B
with the boomerang: nothing. Turn around: it flies. Enter a screen from the left and press A immediately: the
first presses (X $00-$06) are swallowed. In a dungeon, these bands only reach into the doorways.

**Interest:** ★★ Explains "my item didn't work" moments; a deliberate guard so weapons never spawn past the
8-bit screen edge.
**Probably known?** Players notice it; the exact bands and the "behind you" lockout: niche.
**Possible in real play?** in play.
**Confidence:** High for the code; band widths per the table.

**Second write-up: "No B items near the edge; no sword on your first steps into a screen".**

**What happens.** Facing a screen edge, a band about 2 tiles deep refuses new B presses; a narrower band refuses A
too. The narrow band is also checked *behind* Link, so right after scrolling into a room he cannot swing until he
has taken a step or so in (overworld X < $07 entering from the left, Y < $45 from the top...).

**Why, in the code.** `Link_FilterInput` [[asm](../asm/bank5/border-input-mask.asm#L54) · [c](bank5/border-input-mask.c#L37)]:
*(code excerpt same as the main write-up's, omitted)*
Labels: `Link_MaskInputInBorder` [[asm](../asm/bank5/border-input-mask.asm#L119) · [c](bank5/border-input-mask.c#L68)].

**Interest:** ★★.
**Probably known?** Edge item lockout known; the "behind" check niche.
**Confidence:** High.

### C158. ★★ The mountain stairs let Link go 8 pixels early

**What happens.** On the overworld's mountain stair squares (tiles $74/$75) Link walks at half speed (0.75 px
per frame). The speed is decided from the tile *ahead* of him at each grid point. Going up he slows on the first
frame his feet touch the stairs; going down he is back at full speed 8 pixels before his feet leave the last stair row.

**Why, in the code.** `Link_InitSpeed` [[asm](../asm/bank5/link-handle-input.asm#L277) · [c](bank5/link-handle-input.c#L183)]:
```c
    Speed = LinkWalkQSpeed;
    if (CurLevel == Level_Overworld) {
        u8 tile = ObjCollidedTile[Link_Id];
        if (tile == MountainStairsTile1 || tile == MountainStairsTile2) {
            Speed = LinkSlowQSpeed;
            if (ObjQSpeedFrac[Link_Id] != LinkSlowQSpeed)
                ObjPosFrac[Link_Id] = 0;
```
The decoded layouts put square $0A (tiles $74 $74 $75 $75) in the top-row mountain screens, e.g. ox00-ox03,
ox07, ox17, ox1A-ox1E.

**How a player would see it.** Walk up a mountain stair: Link slows as he steps on. Walk down it: he speeds
up 8 pixels before he steps off.

**Interest:** ★★ A tiny "look-ahead" quirk; also the only terrain that changes Link's speed.
**Probably known?** The slowdown: known; the one-tile offset: likely new.
**Possible in real play?** in play: any mountain stair, e.g. ox1A.
**Real-play replay:** a replay exists.
**Confidence:** High: seen in play in ox1A with its Tektites alive: slowed at Y $84 going up (the first frame on stair tile $74), full speed again at Y $7F going down (still on $74).

### C159. ★★ During a scroll the controller is not read; in dungeons Link disappears

**What happens.** While the screen scrolls between rooms the game does not read the controllers at all.
Overworld scrolls run twice as fast as dungeon scrolls (64 vs 128 frames sideways), and Link is drawn riding
along in the overworld but is not drawn at all during a dungeon scroll.

**Why, in the code.** `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]:
```c
    /* The controllers, not during the sprite-0 split (they keep their last values). */
    if (!IsSprite0CheckActive)
        Input_ReadControllers();
```
`Mode7Scroll_ScrollWorldH` [[asm](../asm/bank5/scroll-world.asm#L154) · [c](bank5/scroll-world.c#L126)]:
```c
    ScrollSpeed = UWScrollSpeed;
    FirstLeftScroll = UWFirstLeft;
    if (CurLevel == Level_Overworld) {
        ScrollSpeed = UWScrollSpeed * 2;
```
`Link_EndMoveAndAnimateBetweenRooms` [[asm](../asm/bank7/link-animate-ladder.asm#L126) · [c](bank7/link-animate-ladder.c#L95)]:

`Link_EndMoveAndAnimateBetweenRooms` [[asm](../asm/bank7/link-animate-ladder.asm#L126) · [c](bank7/link-animate-ladder.c#L95)]
```c
    if (CurLevel != Level_Overworld)
        return;  /* a branch to an RTS of walker-collision; inlined here: asm:Walker_FaceUnblockedDir_Return */
    Link_EndMoveAndAnimate(Unused);    /* falls in */
```
Vertical scrolls move one tile row every 2nd frame (OW) or every 4th (dungeon).

**Interest:** ★★ The input freeze is why buffered presses never "carry" into a new screen.
**Probably known?** Speeds: known; input freeze: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C160. ★★ The status bar is held still by a hidden sprite, and the wait has no exit

**What happens.** To scroll the play area but not the status bar, the game puts an invisible sprite (sprite 0,
drawn behind the background at X $58 in the status bar) where the hardware will flag the moment it is drawn,
then spins until that flag appears and changes the scroll mid-frame. This split is only switched on during
room scrolls and the death sequence. If sprite 0 ever failed to overlap an opaque pixel, the game would hang
forever.

**Why, in the code.** `Scroll_WaitSprite0AndSplit` [[asm](../asm/bank5/sprite0-split-scroll.asm#L34) · [c](bank5/sprite0-split-scroll.c#L19)]:
```c
    while ((hw_read(PpuStatus) & PpuStatus_Sprite0Hit) == 0)
        ;
    hw_read(PpuStatus);
    /* about 1005 cycles (4 x 49 passes of DEX / BPL), then 9 NOPs */
```
Sprite 0's record is `Scroll_Sprite0Record` [[asm](../asm/bank5/mode7-scroll-init.asm#L345)] = $27, $61, $20, $58 ([asm/bank5/mode7-scroll-init.asm](../asm/bank5/mode7-scroll-init.asm)): Y $27,
tile $61, attribute $20 (behind background), X $58. Modes 8-$10 even blank the video below the split.

**Interest:** ★★ A classic NES technique in plain sight; good for a "how it works" segment.
**Probably known?** Known to NES developers; not to most players.
**Possible in real play?** in play for the split, every scroll; the hang is not, since sprite 0 always lands on the status bar's opaque pixels.
**Confidence:** High.

### C161. ★★ ox22 has a wide door

**What happens.** Everywhere else Link must stand exactly on a 16-pixel square to enter stairs or a cave. In
ox22 (Q1: the level 6 entrance) any multiple of 8 works, so three positions enter. The exception stays in Q2,
where ox22 is a 30-rupee secret cave instead.

**Why, in the code.** `Warp_CheckUnderLink` [[asm](../asm/bank5/warps-stairs-caves.asm#L55) · [c](bank5/warps-stairs-caves.c#L42)]:
```c
    if (CurLevel == Level_Overworld && RoomId == Room_Level6Entrance) {
        if (ObjX[Link_Id] & HalfSquareMask)
            return;
    } else if (ObjX[Link_Id] & SquareMask) {
        return;
    }
```
**How a player would see it.** Level 6's entrance accepts X $70, $78 and $80.
**Interest:** ★★ A one-room patch, probably for a mouth drawn half a square off the grid.
**Probably known?** Likely new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C162. ★★ "Take any road": a fixed cycle, and arriving reveals the hidden stairs

**What happens.** The four warp-cave stairs (ox1D, ox23, ox49, ox79, each normally hidden under a rock that
needs the bracelet) form a cycle: stairs 1, 2, 3 go to the next, second and third entry of that list. Arriving
by a warp permanently uncovers the destination's stairs, so you only ever push one rock.

**Why, in the code.** `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](bank5/cave-cellar-exits.c#L40)]:
```c
    u8 next_index = (index + StairsNumber) & ShortcutRoomMask;
    ModeALeaveCellar_GoFromCellar(LevelInfo_CellarRoomIdArray[next_index]);    /* falls in */
```
and `ModeALeaveCellar_GoFromCellar` [[asm](../asm/bank5/cave-cellar-exits.asm#L173) · [c](bank5/cave-cellar-exits.c#L95)] calls `RoomFlags_MarkVisited` [[asm](../asm/bank7/next-room-room-flags.asm#L120) · [c](bank7/next-room-room-flags.c#L94)], which
sets room flag $20, the flag that redraws a room's secret stairs ([asm/bank7/next-room-room-flags.asm](../asm/bank7/next-room-room-flags.asm)).

**How a player would see it.** Open one warp with the bracelet, take a warp elsewhere, and the stairs there are
already open on arrival, and stay open on later visits.
**Interest:** ★★ **Probably known?** Known to completionists; the code proof is new.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: from ox1D, stairs 1, 2 and 3 led to ox23, ox49 and ox79, and from ox79 to ox1D, ox23 and ox49; each arrival uncovered that room's stairs and no other).

### C163. ★★ Lost Woods: a wrong step does not count as a first step

**What happens.** The Lost Woods (ox61) wants up, left, down, left. A wrong move resets the counter *without*
counting itself, even if it was "up", the correct first move. Leaving right (to ox62) always works and does not
reset the counter. The counter survives caves and dungeons; any other overworld screen change clears it.

**Why, in the code.** `Maze_CheckStep` [[asm](../asm/bank1/mazes-lost-woods-hills.asm#L56) · [c](bank1/mazes-lost-woods-hills.c#L35)]:
```c
    if (dir == sequence[step]) {
        if (step == LastMazeStep) {
            Tune1Request = Tune1_Secret;
            return;
        }
        MazeStep++;
    } else {
        if (dir == free_exit)
            return;
        MazeStep = 0;
    }
    NextRoomId = room;
```
**How a player would see it.** Up, Up, Left, Down, Left fails; Up, Up, Up, Left, Down, Left works.
**Interest:** ★★ A classic pattern-matching bug (no restart on a partial match).
**Probably known?** Players learn "start over"; the not-counted rule: likely new.
**Possible in real play?** in play.
**Confidence:** High.

### C164. ★★ The mountain says "up, up"; the code wants four

**What happens.** The Lost Hills (ox1B) need Up *four* times (three repeats of the screen, out on the fourth),
while the paid hint says "GO UP,UP, THE MOUNTAIN AHEAD.". Left out (to ox1A) always works; right and down reset
and repeat the screen.

**Why, in the code.** [asm/bank1/mazes-lost-woods-hills.asm](../asm/bank1/mazes-lost-woods-hills.asm): `Maze_LostHillsDirs` [[asm](../asm/bank1/mazes-lost-woods-hills.asm#L41)] = $08, $08, $08, $08, used
by the same `Maze_CheckStep` [[asm](../asm/bank1/mazes-lost-woods-hills.asm#L56) · [c](bank1/mazes-lost-woods-hills.c#L35)] as above.
**Interest:** ★★ The hint undersells the puzzle by half.
**Probably known?** Known that it is "keep going up"; the count of four: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C165. ★★ Up+A on controller 2: the built-in escape

**What happens.** In the item menu, holding Up and A on the *second* controller opens the CONTINUE / SAVE /
RETRY menu without dying. Continue restarts you at the level's start (or the last dungeon entrance in the
overworld) with 3 hearts, but keeps the dungeon's kill counts.

**Why, in the code.** `Submenu_UpdateActive` [[asm](../asm/bank5/submenu-states.asm#L301) · [c](bank5/submenu-states.c#L265)]:
```c
    if ((ButtonsDown[Controller_2] & ExitButtons) == ExitButtons) {
        SubmenuState = Mode_End();      /* 0 */
        GameMode = Mode_ContinueMenu;
```
**Interest:** ★★ **Probably known?** Common speedrunner knowledge. **Confidence:** High.
**Possible in real play?** in play: needs a second controller.

### C166. ★★ Monster spawn spots are not random

**What happens.** Where a screen's monsters appear depends only on the side you entered from and a counter that
carries over from the previous screen, so re-entering the same screen can give a different layout without any
randomness. The "not too close to Link" check uses 8-bit differences, so a spot at the opposite screen edge can
count as "too close" (Link at X $00, spot at X $F0 reads as 16 pixels away).

**Why, in the code.** `Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](bank5/spawn-positions.c#L44)] and `Spawn_IsFarFromLink` [[asm](../asm/bank5/spawn-positions.asm#L208) · [c](bank5/spawn-positions.c#L115)]
(`Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](bank5/spawn-positions.c#L44)], `Spawn_IsFarFromLink` [[asm](../asm/bank5/spawn-positions.asm#L208) · [c](bank5/spawn-positions.c#L115)]): "Nothing here is random: the positions depend only on Link's
entry direction, SpawnCycle and which spots are safe."
**Interest:** ★★ **Probably known?** Niche. **Confidence:** High.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.

**Second write-up: "Monsters always appear on 9 fixed spots, chosen by the way you walked in".**

**What happens.** Monster positions are not random. Each entry direction (right, left, down, up) has a list of 9 spots that
keeps clear of the side you came from. Slots 1-9 take the spots in order, starting where the previous room stopped. A spot on a
wall or within 34 pixels of Link (on both axes) is skipped. Since all 9 slots get a spot every time, the starting point only
moves when a spot is skipped: in open rooms monsters start in the same places on every visit.

**Why, in the code.** Lists in [asm/bank5/mode-inits-obj-lists.asm](../asm/bank5/mode-inits-obj-lists.asm), `Spawn_PosListFacingRight` [[asm](../asm/bank5/mode-inits-obj-lists.asm#L124)] etc.:

`Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](bank5/spawn-positions.c#L44)]
```c
        /* Slots 1-9, from where the previous room stopped in the list. */
        spot_index = SpawnCycle;
        u8 slot = FirstSpawnSlot;
        do {
            u8 spot = MEM[(u16)(W16(SpotListPtr) + spot_index)];
            ObjX[slot] = spot << 4;
            ObjY[slot] = (spot & SpotRowMask) + SpotYOffset;
            if (!Spawn_IsSafeSpot(slot, spot_index, &spot_index))
                slot++;                 /* safe: on to the next slot; unsafe: this slot tries the next spot */
            if (++spot_index >= SpotCount)
                spot_index = 0;
        } while (slot <= LastSpawnSlot);
```
[`Spawn_AssignPositions@LoopSpawnSpot`](../asm/bank5/spawn-positions.asm#L103), `Spawn_IsSafeSpot` [[asm](../asm/bank5/spawn-positions.asm#L189) · [c](bank5/spawn-positions.c#L98)], `Spawn_IsFarFromLink` [[asm](../asm/bank5/spawn-positions.asm#L208) · [c](bank5/spawn-positions.c#L115)], `SpawnCycle` (`$524`).

**How a player would see it.** Enter a dungeon room from the left twice: the monsters appear on the same squares.
**Interest:** ★★ (route planners care).
**Probably known?** Known in practice to runners; the "only moves when skipped" rule probably niche.
**Confidence:** high. (If all 9 spots were unsafe the loop would never end; the lists seem designed so this can't happen.)

### C167. ★★ The overworld remembers six screens, and ox00 starts "remembered"

**What happens.** A cleared overworld screen stays empty while it is among the last six screens visited; drop
out of that list and it refills. The list is cleared by filling it with zeroes, which is also the id of ox00,
so ox00 counts as "recently visited" right after a reset of the list.

**Why, in the code.** `Room_RunEntryTasks` [[asm](../asm/bank7/init-mode5-play.asm#L169) · [c](bank7/init-mode5-play.c#L105)]:
```c
    for (int i = RoomHistoryLength - 1; i >= 0; i--) {
        if (RoomHistory[i] == room)
            entries_holding_it++;
    }
```
with `RoomHistory_Clear` [[asm](../asm/bank7/init-mode-dispatch.asm#L271) · [c](bank7/init-mode-dispatch.c#L201)] writing six zeroes ([asm/bank7/init-mode-dispatch.asm](../asm/bank7/init-mode-dispatch.asm)).
**Interest:** ★★ for the six-screen rule; ★ for ox00.
**Probably known?** Six-screen respawn: known to runners; ox00: likely new.
**Possible in real play?** in play: leaving a dungeon zeroes the list, so a cleared ox00 stays empty if Link reaches it within five new screens [inferred].
**Confidence:** High.

### C168. ★★ Overworld monsters walk in from the edges in a fixed, counter-clockwise order

**What happens.** In overworld screens where monsters "walk in", they enter one at a time, about 11-50 frames apart, at the next open
cell going counter-clockwise round the screen's border (down the left side, along the bottom, up the right, along the top). The
cell carries over from screen to screen, starts at the top-left after power-on, and uses no randomness. The bottom-left and top-right corners are never used (the top-left and bottom-right can be),
and some tiles Link can walk on (`$84`-`$88`) are refused. A cell too close to Link is used up: the monster enters at the next open cell instead.
"Too close" is an 8-bit distance, so a Link standing at the left edge also blocks the right edge's cells on his rows (in play in ox4D: Link at X $00, cells $AF, $9F, $8F refused, the monster entered at $4E).

**Why, in the code.** `Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](bank7/object-init-table.c#L30)]; [asm/bank5/edge-spawn-cell.asm](../asm/bank5/edge-spawn-cell.asm), `EdgeSpawn_FindNextCell` [[asm](../asm/bank5/edge-spawn-cell.asm#L35) · [c](bank5/edge-spawn-cell.c#L35)].

`Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](bank7/object-init-table.c#L30)]
```c
        if (MonstersFromEdgesLongTimer != 0) {
            ObjUninitialized[obj_index] = MonstersFromEdgesLongTimer;   /* nonzero: again later */
            return;
        }
        EdgeSpawn_FindNextCell();       /* the next usable edge cell */
        u8 cell = CurEdgeSpawnCell;
        ObjX[obj_index] = cell << EdgeCellColumnShift;
        ObjY[obj_index] = (cell & EdgeCellRowMask) - EdgeCellYOffset;
        MonstersFromEdgesLongTimer = (Random[1 + obj_index] & EdgeWaitMask) + EdgeWaitMin;
```
[`Obj_Init@InitMonsterFromEdge`](../asm/bank7/object-init-table.asm#L79), [`EdgeSpawn_FindNextCell@LoopEdgeCell`](../asm/bank5/edge-spawn-cell.asm#L40), `CurEdgeSpawnCell` (`$525`).

**How a player would see it.** On an edge-spawn screen, watch where each Octorok walks in: they march round the border.
**Interest:** ★★.
**Probably known?** Niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** high.

### C169. ★★ Overworld rocks and gravestones only ever move up or down, instantly

**What happens.** Unlike a dungeon block (16 frames of pushing, any direction), a rock (needs the bracelet) or a
gravestone (needs nothing) moves on the first frame Link presses into it, and only vertically: Link must be at
exactly its X and press up from below or down from above. Sideways pushes are never tested. The stairs then
appear at the room's stored "shortcut position", not computed from the object.

**Why, in the code:** `Rock_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L62) · [c](bank4/rock-wall-tree-secrets.c#L42)]:

`Rock_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L62) · [c](bank4/rock-wall-tree-secrets.c#L42)]
```c
        if (ObjType[tile_obj_index] != Gravestone && InvBracelet == 0)
            return;
        if (Secret_IsForOtherQuest())
            return;
        if (ObjX[Link_Id] != ObjX[tile_obj_index])
            return;
        /* ... */
        u8 push_dir = ObjInputDir[Link_Id] & Dir_Vertical;
        if (push_dir == Dir_None || push_dir != Rock_PushDirs[side])
            return;

        ObjDir[tile_obj_index] = push_dir;
        ObjState[tile_obj_index]++;
```
Also there: object type $66, a pushable *Armos* that would leave an Armos tile, wired into
the update table but produced by no screen layout (dead).

**Interest:** ★★ lookalike comparison plus a dead object type.
**Probably known?** Vertical-only: known by feel; the dead Armos-push: new.
**Possible in real play?** in play.
**Confidence:** High.

### C170. ★★ A tree burns only on the fire's very last frame

**What happens.** Candle (or book) fire burns a secret tree only when the fire is standing still, within 16
pixels of the tree, *and its timer is below 2*, i.e. the frame it goes out. A fire that drifts off the tree
before dying, or a moving fire, never counts. Bombable walls need the bomb's 24-frame blast within 16 pixels.

**Why, in the code:** `Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](bank4/rock-wall-tree-secrets.c#L151)]:

`Tree_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L249) · [c](bank4/rock-wall-tree-secrets.c#L151)]
```c
    if (ObjState[WeaponSlotA] == FireState_Standing)
        fire = WeaponSlotA;
    else if (ObjState[WeaponSlotB] == FireState_Standing)
        fire = WeaponSlotB;
    else
        return;
    WeaponSlot = fire;

    if (ObjTimer[fire] >= FireAboutToGoOut)
        return;
    bool apart = Collision_CheckTileObjWeapon(tile_obj_index, fire);   /* Z: no touch */
    if (apart)
        return;
    Secret_RevealAndFlagStairsObj(tile_obj_index);    /* falls in */
```
`RockWall_Update` [[asm](../asm/bank4/rock-wall-tree-secrets.asm#L214) · [c](bank4/rock-wall-tree-secrets.c#L124)].

**How a player would see it.** The tree doesn't burn when the flame lands; it burns as the flame dies.
**Interest:** ★★ explains a common "why didn't it work".
**Probably known?** The delay is noticed; the rule is niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C171. ★★ Miss the whirlwind and it will not come back; boarding it costs your kill streak

**What happens.** The whirlwind picks Link up through the ordinary monster-touch test, so it cannot pick him up
while he is flashing from a hit, holding the clock, or held by a Like-Like. One whirlwind per room visit, so a
miss means leaving the room. And because boarding runs the "Link was hurt" path (damage 0), it zeroes the kill
counters for the 10th-kill help drop and the fairy.

**Why, in the code.** `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)]:
```c
    } else {
        Link_CheckMonsterTouch(obj_index);
        if (Collided) {
            ObjDir[Link_Id] = Dir_Right;        /* the way the room will scroll */
            /* ... */
            ObjState[Link_Id] = LinkState_Halted;
```
`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]: `WorldKillCount = 0; HelpDropCount = 0;
IsHelpDropBomb = false;` on every call. Labels: `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)].

**How a player would see it.** Get hit just before the whirlwind reaches you: it passes through you and leaves.

**Interest:** ★★.
**Probably known?** Niche.
**Possible in real play?** in play: a hit 7 frames before the whirlwind arrives (it passes through Link), stepping off its row, and the kill counters zeroed by boarding; the clock case is not redone from play; the Like-Like case is not in play (Like-Likes live only in dungeons, the whirlwind only outdoors).
**Real-play replay:** a replay exists.
**Confidence:** High.

**Second write-up: "The whirlwind cannot catch a hurt Link, and catching resets your drop streak".**

**What happens.** The whirlwind picks Link up through the ordinary "monster touches Link" test. While Link is
flashing from a hit (or holds the clock), the touch fails and it sails past. The pickup also goes through the
harm routine with zero damage, which zeroes the kill counters behind the 10th-enemy bomb drop. At the far end
it lands Link by overwriting object slot 9 of the new screen, whatever is there.

**Why, in the code.** `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)]:
*(code excerpt same as the main write-up's, omitted)*
`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]: "The help-drop counters are zeroed on
every call, even with no damage" and the hurt sound is skipped only for the whirlwind.
**Interest:** ★★ Ties the whirlwind to the drop system.
**Probably known?** Likely new. **Confidence:** High.

**Second write-up: "The whirlwind can miss you".**

**What happens.** The whirlwind picks Link up with the ordinary monster-touch test. That test refuses while Link is flashing
from a hit or holds the clock, so if you play the recorder right after getting hurt (or under the clock) the whirlwind blows
straight past you. Only one whirlwind is made per room visit, so you must leave the screen to call another. With all 11 object
slots full no whirlwind comes at all.

**Why, in the code.** `Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)] (pickup) and `Whirlwind_Summon` [[asm](../asm/bank1/whirlwind.asm#L243) · [c](bank1/whirlwind.c#L127)] (once per visit, needs a slot).

`Whirlwind_Summon` [[asm](../asm/bank1/whirlwind.asm#L243) · [c](bank1/whirlwind.c#L127)]
```c
    if (IsWhirlwindSummoned || WhirlwindTeleportingState != Teleport_None)
        return;
    u8 type_seen, free_slot;
    if (!Obj_FindEmptyMonsterSlot(&type_seen, &free_slot))
        return;
    IsWhirlwindSummoned++;                      /* room entry clears it with $0300-$051F */
```

`Whirlwind_Update_Full` [[asm](../asm/bank1/whirlwind.asm#L99) · [c](bank1/whirlwind.c#L65)]
```c
        Link_CheckMonsterTouch(obj_index);
        if (Collided) {
            ObjDir[Link_Id] = Dir_Right;        /* the way the room will scroll */
```

**How a player would see it.** Stand near the left edge (the whirlwind enters at X 0 on Link's row), take a hit, and play the
recorder at once: the whirlwind passes through Link. Playing again in the same room does nothing.
**Interest:** ★★ (a real way to waste time in a race).
**Probably known?** Niche.
**Confidence:** High; seen in play at ox0B: a monster's hit 7 frames before the whirlwind reached Link let it pass through him (it left without him), and a second tune in the room stepped the destination but brought no whirlwind; in real games every one of 157 pickups zeroed both kill counters.

### C172. ★ The pond fairy fires on one exact pixel row and costs time even at full health

**What happens.** The healing fairy triggers when Link's Y is exactly $AD with X $70-$80, with no health check.
It halts Link, refills (6/256 heart per frame), then keeps him another $50 (80) frames, even if he was already
full. Once per visit: it never re-arms. While halted no touch can hurt him.

**Why, in the code:** `PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](bank4/pond-fairy.c#L40)], `PondFairy_UpdateStates1To3` [[asm](../asm/bank4/pond-fairy.asm#L75) · [c](bank4/pond-fairy.c#L66)]:

`PondFairy_Update` [[asm](../asm/bank4/pond-fairy.asm#L43) · [c](bank4/pond-fairy.c#L40)]
```c
    if (ObjY[Link_Id] != PondEdgeY)
        return;
    if (ObjX[Link_Id] < PondEdgeMinX || ObjX[Link_Id] >= PondEdgeEndX)
        return;
    ObjState[Fairy_Id]++;                   /* FairyState_Filling */
    ObjState[Link_Id] = LinkState_Halted;
    World_IsFillingHearts = LinkState_Halted;   /* any nonzero value: the same byte as the asm stores */
```

`PondFairy_UpdateStates1To3` [[asm](../asm/bank4/pond-fairy.asm#L75) · [c](bank4/pond-fairy.c#L66)]
```c
    if (state == FairyState_Filling) {
        if (World_IsFillingHearts == 0) {
            ObjState[Fairy_Id]++;                   /* FairyState_Lingering */
            ObjTimer[Fairy_Id] = FairyLingerTime;
```

**Interest:** ★ speedrun-relevant trivia.
**Probably known?** Known to speedrunners by feel.
**Possible in real play?** in play.
**Confidence:** High.

### C173. ★ The raft only launches from one exact pixel

**What happens.** The dock in ox3f and ox55 starts a ride only when Link's X is exactly the dock's ($60 or
$80) and his Y exactly $7D (to ride up) or $3D (to ride down from the top edge). The ride takes 64 frames up,
66 down; Link is frozen throughout.

**Why, in the code.** `Dock_Update` [[asm](../asm/bank4/dock-raft.asm#L39) · [c](bank4/dock-raft.c#L32)]:

`Dock_Update` [[asm](../asm/bank4/dock-raft.asm#L39) · [c](bank4/dock-raft.c#L32)]
```c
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
```
**Interest:** ★ why the raft ignores a Link clipped into the water beside the pier (on land the pier is one cell wide, so walking up it always works).
**Probably known?** Common in practice.
**Possible in real play?** in play: walk up the one-cell pier (X $80); the exact-pixel test only shows for a Link clipped into the water beside it (the dock warp), whom the raft ignores.
**Real-play replay:** a replay exists.
**Confidence:** High.

---

## Doors and dungeons

### C174. ★★★ How Link hides inside doorways: two different tricks

**What happens.** When Link walks through a dungeon door he appears to go *behind* the wall. For the left and
right doors the game sets the sprite "behind background" bit. For the top and bottom doors it uses a different
trick: it places 16 blank sprites on the two door rows to exhaust the NES's limit of 8 sprites per scanline,
so Link (drawn from later sprite records) simply is not drawn there. (Why the two sides differ is not stated
in the code.)

**Why, in the code.** `Sprite_WriteBlankPrioritySprites` [[asm](../asm/bank1/world-fading.asm#L129) · [c](bank1/world-fading.c#L72)]:
```c
    for (u8 offset = 0; offset != BlankSpriteBytes; offset++) {
        Sprites[offset] = Sprite_BlankPriorityTemplates[template_index];
        template_index = (template_index + 1) & TemplateMask;
    }
```
`Link_PutSpritesBehindSideDoorways` [[asm](../asm/bank1/room-bounds.asm#L67) · [c](bank1/room-bounds.c#L51)]:
```c
        u8 x = TestCoord + Sprite_HalfOffsetsX[half];
        if (x >= DoorwayRightEdge || x < DoorwayLeftEdge)
            Sprites[attr_offset] |= SpriteAttr_BehindBackground;
```
Side effects: *anything* drawn in those two 16-pixel bands (the outer strip of the top and bottom walls,
screen Y $3E-$4D and $DE-$ED) is invisible in a dungeon; the side test runs every frame by X alone.

**How a player would see it.** Walk up through a top door: Link is cut off in a straight line. A beam or
boomerang fired up from the room stops at Y $4D, just below that strip; only the beam's burst pieces fly into it.
Stop inside the top doorway (Y $55, the lowest spot where the sword still works facing up) and swing: the beam
appears at Y $45, half inside the strip; it never moves, and only its lower half shows.

**Interest:** ★★★ "Zelda uses the NES sprite limit as a feature."
**Probably known?** Known to ROM hackers; new to most players.
**Possible in real play?** in play; a beam fired from inside the top doorway is created half inside the masked band and shows only its lower half; the side-door "no Y test" cannot show in play.
**Real-play replay:** a replay exists.
**Confidence:** High: seen in play in 1x73 (the masks on every frame, the beam stopping below the strip from the room, the half-hidden beam from inside the top doorway); the boomerang from the doorway was not tried.

### C175. ★★★ The keyless pass: walking through a locked door while a shutter opens

**What happens.** While *any* door of the room is opening (a shutter after the room is cleared, or a bombed
wall), a locked door lets Link through without a key and without opening it. He arrives with the door open on
the far side; walking back through it then leaves it open on both sides, for free. It works only with no keys
(and no magic key): with a key in hand the key is spent and the door opens normally.

**Why, in the code.** Only one door command exists at a time; the key-door handler treats "a command is
running" as "this door is opening" and only checks Link's timer, which a shutter or bomb wall never set.
`Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](bank5/touch-door.c#L116)]:

`Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](bank5/touch-door.c#L116)]
```c
    if (TouchDoorDir & CurOpenedDoors) {
        Door_Touch_Return();
        return;
    }
    if (TriggeredDoorCmd != 0) {
        Door_Touch_BlockWhileTimer();
        return;
    }
    if (InvMagicKey == 0) {
        if (InvKeys == 0) {
            Door_Touch_BlockAtWall();
            return;
        }
        InvKeys--;
    }
```
Once Link has passed, `DoorwayDir` is set, and a block no longer stops him (C176). In the new room the
side he entered by is forced into `CurOpenedDoors` (`Door_SetEnteringDoorwayOpened` [[asm](../asm/bank5/mode7-scroll-init.asm#L368) · [c](bank5/mode7-scroll-init.c#L276)]), so that side is drawn
open and saved; the old room's side stays locked.

**How a player would see it.** 9x50, with **no keys**: kill the last Zol beside the locked N door and hold Up.
The door blocks Link until the E shutter's open command starts 18 frames after the blow; he passes 5 frames
later and arrives in 9x40, still with no keys (in play; pushing Up from any time up to about 26 frames after the
blow gets through). With keys in hand it saves nothing: Link touches the door on every frame of the ~20-frame walk
through the doorway, every command ends within 8 frames, and the first touch after it ends spends a key.

**Interest:** ★★★ A door clip for a Link with no keys, provable in five lines.
**Probably known?** Niche; possibly new as a technique.
**Possible in real play?** in play, with 0 keys only: shown from real room entries in 9x50 (the E shutter opening as the last Zol dies) and 9x26 (a bombed wall opening).
**Real-play replay:** a replay exists (both).
**Confidence:** High (seen in play, from real room entries, in 9x50 and 9x26; with keys, a key was spent in 2x2E).

**Second write-up: "Bomb a wall, walk through a locked door for free".**

**What happens.** While any door command is running (a bombed wall opening, shutters opening), a locked door
lets Link through without a key and without opening, as long as Link's own timer is 0. A key unlock and a door
closing set his timer, so they do not allow it; a bombed wall does not.

**Why, in the code.** `Door_TouchKey` [[asm](../asm/bank5/touch-door.asm#L160) · [c](bank5/touch-door.c#L116)]:
*(code excerpt same as the main write-up's, omitted)*
plus C23 (`TriggeredDoorCmd = DoorCmd_Open` from the bomb). Labels: `Door_Touch_BlockWhileTimer` [[asm](../asm/bank5/touch-door.asm#L193) · [c](bank5/touch-door.c#L151)], `Bomb_TryOpenWall` [[asm](../asm/bank7/bomb.asm#L136) · [c](bank7/bomb.c#L91)].

**How a player would see it.** In a room with a bomb wall and a locked door, bomb the wall and be pushing into the
locked door during the opening with no keys: you pass, keyless, and the door stays locked behind you (in play in
9x26: the wall's command started 71 frames after the bomb was laid, and Link, 88 pixels away, passed on the next frame).

**Interest:** ★★★ (a key skip that falls out of door bookkeeping).
**Probably known?** Possibly known to runners; likely new to most.
**Confidence:** High (seen in play in 9x26); each open command runs 8 frames, so a key in hand is spent and only a Link with no keys passes.

### C176. ★★ Once you are in a doorway nothing stops you; false walls want exact timing

**What happens.** Door handlers can say "blocked", but the block only applies while Link is *not yet* in a
doorway. False walls (Q2 only, there are none in Q1's data) make Link push for $18 frames, and he passes only
if he is pushing on the exact frame the timer reads 1; miss it and the wait starts over. They also borrow
Link's general timer, so a timer already running for something else is used as is.

**Why, in the code.** `Door_TouchFalseWall` [[asm](../asm/bank5/touch-door.asm#L90) · [c](bank5/touch-door.c#L65)]:
```c
    u8 timer = ObjTimer[Link_Id];
    if (timer == FalseWallPassTime)
        return;
    if (timer == 0)
        ObjTimer[Link_Id] = FalseWallPushTime;
    Door_TouchWall();
```
`Walker_CheckTileCollision` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L89) · [c](bank7/walker-collision-screen-edge.c#L33)]:
```c
        if (DoorwayDir != Dir_None) {
            Walker_AcceptMovingDir(walker_index);
            return;
        }
        if (DoorwayResult & DoorBlocks)
            return;
```
Q2 has seven one-way false walls (false on one side, plain wall on the other) in the level data.

**Interest:** ★★ "Doors are checked at the threshold, never inside."
**Probably known?** Niche.
**Possible in real play?** partly in play: the doorway half is (Link walks on through a locked door in C175); the false-wall timing is not redone from play: it needs Q2 (Q1 has no false walls), and no Q2 game was available to check it.
**Confidence:** High.

### C177. ★★ One door at a time: shutters open in a fixed order, and keys wait

**What happens.** A room with several shutters opens them one after another, always up, then down, left,
right, about 8 frames each. Every key door, shutter and bomb wall shares one command slot.

**Why, in the code.** `Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](bank5/shutters-door-flags.c#L48)]:

`Shutter_OpenTriggered` [[asm](../asm/bank5/shutters-door-flags.asm#L68) · [c](bank5/shutters-door-flags.c#L48)]
```c
        for (SideDir = Dir_Up; SideDir != Dir_None; SideDir >>= 1) {
            if (SideDir & CurOpenedDoors)
                continue;
            FindDoorDir = SideDir;
            if (Door_FindTypeByDirBit() != DoorType_Shutter)
                continue;
            if (TriggeredDoorCmd != 0)
                return;
            Door_TriggerOpen(FindDoorDir);      /* falls in */
```
A shutter's open state is never saved (it closes again next visit); entering through an open shutter issues a
close command that sets Link's timer to $30 "whatever the type", but only a shutter actually closes. A bombed
wall opens without the door sound; key doors and shutters play it on both steps.

**Interest:** ★★ The sequencing is visible and the "only one command" rule is the root of C175.
**Probably known?** Niche.
**Possible in real play?** in play.
**Real-play replay:** a replay exists.
**Confidence:** High.

### C178. ★★ Dark rooms: who fades, and the world stops while a candle lights

**What happens.** Walking from a lit room into a dark one fades the old room to black *before* the scroll.
Dark to dark: no fade. A candle-lit dark room into another dark room: fade again (the light does not carry).
Lighting a dark room with the candle freezes every monster and even the rupee counter for the 30-frame fade.

**Why, in the code.** `Mode7Scroll_Init_Sub5` [[asm](../asm/bank5/mode7-scroll-init.asm#L256) · [c](bank5/mode7-scroll-init.c#L197)]:

`Mode7Scroll_Init_Sub5` [[asm](../asm/bank5/mode7-scroll-init.asm#L256) · [c](bank5/mode7-scroll-init.c#L197)]
```c
    if (!Room_IsDark_Bank5(NextRoomId)) {
        Mode7Scroll_Init_Finish();
        return;
    }
    if (Room_IsDark_Bank5(RoomId) && CandleState == 0) {
        Mode7Scroll_Init_Finish();      /* dark to dark: nothing to do */
        return;
    }
    CandleState = 0;                    /* the next room is not lit yet */
    FadeCycle = FadeToBlack;
```
`Candle_UpdateRoomLight` [[asm](../asm/bank4/shoot-helpers-candle.asm#L132) · [c](bank4/shoot-helpers-candle.c#L98)]: "called ... by the
play update on every frame while IsRoomBrightening is set (nothing else of the play update runs then)".
A small leftover: a horizontal scroll queues a blank row for NT 2 that only lands where intended when a fade
follows; otherwise it overwrites the status bar's already-blank bottom row.

**How a player would see it.** Light a dark room with monsters in it: they all pause for half a second.
**Interest:** ★★ The freeze is a free half-second of safety.
**Probably known?** Fades: known; the freeze: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C179. ★★ Only one block per room can move: the first one from the left in the middle row

**What happens.** When a dungeon room has the "push block" flag, the game scans only floor row 3 (Y $90), left to
right, and makes the first block tile it finds the pushable one. It can then be pushed in any of the four
directions, once per visit, after all counting monsters are dead (Bubbles don't count), by holding exactly that
one direction against it for 16 frames in a row. Nothing checks what is behind it. In layout $08 (Q1 7x0d and
9x10) the first block in that row stands in a vertical column of blocks, so an up or down push would slide
it into its neighbour, but in 7x0d Link cannot stand above or below it: walking reaches only its E and W sides,
and either push opens the stairs at (X $D0, Y $60). In layout $07 (Q2 6x24, 7x4d) it is the leftmost of a whole row of blocks, and pushing it
right should do the same.

**Why, in the code:** [asm/bank5/uw-floor-push-block.asm](../asm/bank5/uw-floor-push-block.asm), `PushBlock_FindAndCreate` [[asm](../asm/bank5/uw-floor-push-block.asm#L234) · [c](bank5/uw-floor-push-block.c#L132)] (row $A, from column 4,
first `$B0`; Y set to $90); `PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](bank4/push-block.c#L61)], `PushBlock_State1Moving` [[asm](../asm/bank4/push-block.asm#L165) · [c](bank4/push-block.c#L130)]:

`PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](bank4/push-block.c#L61)]
```c
    if (IsRoomAllDead == 0) {
        PushBlock_ResetPushTimer(block_index);
        return;
    }
    /* ... */
    if (diff >= PushReach || ObjInputDir[Link_Id] != PushBlock_PushDirs[side]) {
        PushBlock_ResetPushTimer(block_index);
        return;
    }

    PushBlock_ObjPushTimer[block_index]++;
    if (PushBlock_ObjPushTimer[block_index] < PushTime)
        return;                         /* inlined here: asm:PushBlock_State0Idle_Return */

    ObjDir[block_index] = ObjInputDir[Link_Id];
    ObjState[block_index]++;            /* PushBlockState_Moving */
    ReturnToBank4++;                    /* back to bank 4 after the call below */
    block_index = Tile_ChangeTileObjTiles(Tile_UWFloor, block_index);
```
Side quirks:
`IsRoomAllDead` is a counter that wraps to 0 one frame in 256, which resets a push in progress; and a branch for
layout $21 (the level entrance) that would place a block at ($40,$80) is dead, since no room has both.

**Interest:** ★★ explains which block moves; the push-into-a-block case is in the code but not reached by walking in 7x0d.
**Probably known?** "Which block" partly known by memorisation; the rule and the no-destination-check are new.
**Possible in real play?** partly in play: 7x0d, pushed W or E only (Link cannot stand above or below its block, so the up and down pushes into the neighbouring blocks are not in play there); 9x10 not checked.
**Real-play replay:** a replay exists.
**Confidence:** High for the rule (in play in 7x0d, cleared in a real game: pushed W and E, both open the stairs). The push into a neighbouring block was seen only with Link placed between blocks, which walking cannot reach.

### C180. ★★ Zelda's ending skips its own 128-frame pause, and the guard fires are optional

**What happens.** Zelda's trigger checks only that Link's X is $70-$80 and his Y is exactly $95; the four guard
fires are never consulted (they are ordinary half-heart, one-hit objects). On the trigger she sets a 128-frame
wait, but the next frame reads the timer through a slot number a draw call left behind, reads 0, and starts
the ending at once: one frame instead of 128.

**Why, in the code:** `Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](bank4/zelda-guard-fire.c#L33)], `Zelda_State1WaitForEnding` [[asm](../asm/bank4/zelda-guard-fire.asm#L93) · [c](bank4/zelda-guard-fire.c#L62)] ("Quirk kept: the
timer is read with the slot the call that draws Link hands back"):

`Zelda_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L42) · [c](bank4/zelda-guard-fire.c#L33)]
```c
    u8 link_x = ObjX[Link_Id];
    if (link_x < FrontMinX || link_x >= FrontEndX || ObjY[Link_Id] != FrontY)
        return;                                 /* inlined here: asm:Zelda_Update_Return */
    /* ... */
    ObjTimer[zelda_index] = ZeldaWaitTime;      /* never waited for: see Zelda_State1WaitForEnding */
```

`Zelda_State1WaitForEnding` [[asm](../asm/bank4/zelda-guard-fire.asm#L93) · [c](bank4/zelda-guard-fire.c#L62)]
```c
    u8 slot = Link_EndMoveAndDraw_ReturnToBank4(zelda_index);   /* Link is halted: drawn from here */
    if (ObjTimer[slot] != 0)
        return;                                       /* inlined here: asm:Zelda_Update_Return */
    /* ... */
    GameMode = Mode_WinGame;
```
`FirePrison_Update` [[asm](../asm/bank4/zelda-guard-fire.asm#L123) · [c](bank4/zelda-guard-fire.c#L84)]. Each fire's kill becomes a "dead
dummy": no drop, no kill-cycle step, but it still advances the fairy/forced-drop counters.

**How a player would see it.** The fanfare starts and the screen closes almost instantly after Link reaches her.
A player can also take one fire hit and walk through on the invincibility frames.
**Interest:** ★★ ending timing (speedrun-relevant) plus a register bug.
**Probably known?** Fires optional: known to speedrunners. The skipped pause: likely new.
**Possible in real play?** in play.
**Confidence:** High (the docs' observations saw Zelda's timer still $7F when the mode changed).

### C181. ★ Door memory: one key opens both sides, but nothing checks the other side

**What happens.** Unlocking a key door or bombing a wall also marks the matching side of the room behind it as
open, by room arithmetic, with no check of the neighbour's door type or of the map edge.

**Why, in the code.** `Door_Update` [[asm](../asm/bank5/update-doors.asm#L60) · [c](bank5/update-doors.c#L48)]:
```c
        if (Door_FindTypeByDirBit() != DoorType_Shutter) {
        /* ... */
        u8 door_index = DoorDirIndex;
        u8 room_id = RoomFlags_SetDoorOpened(door_index);
        u8 next_room_id = room_id + Door_NextRoomIdOffsets[door_index];
        u8 opposite_index = door_index ^ OppositeDoorIndexBit;
        MEM[(u16)(W16(RoomFlagsPtr) + next_room_id)] |= Util_BitMasks[opposite_index];
```
I checked every door pair in the four dungeon blocks: every key door faces a key door and every bomb wall a bomb
wall, so the missing check never misfires in the shipped data.

**Interest:** ★ A latent bug the level designers never tripped.
**Probably known?** Likely new (and harmless).
**Possible in real play?** in play for the both-sides memory; the missing check never misfires, since every shipped key door faces a key door and every bomb wall a bomb wall.
**Real-play replay:** a replay exists.
**Confidence:** High: both-sides memory seen in play (opening 1x73's N key door also opened 1x63's S side, and walking back spent no key); the door pairs checked over the level data, 220 doors, all paired.

### C182. ★ A pushed block can be refused one frame in 256

**What happens.** A push block needs 16 consecutive frames of pushing in a cleared room. "Room cleared" is a
byte that counts up every frame the room is empty, so it wraps to 0 one frame in 256, which restarts the push.

**Why, in the code.** [asm/bank5/underworld-secrets.asm](../asm/bank5/underworld-secrets.asm), `Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](bank5/underworld-secrets.c#L108)]
(`Secret_UpdateRoomAllDead` [[asm](../asm/bank5/underworld-secrets.asm#L124) · [c](bank5/underworld-secrets.c#L108)]) increments `IsRoomAllDead` every empty frame, and [asm/bank4/push-block.asm](../asm/bank4/push-block.asm),
`PushBlock_State0Idle` [[asm](../asm/bank4/push-block.asm#L74) · [c](bank4/push-block.c#L61)] restarts its count when it reads 0 (per [mechanics.md](../docs/mechanics.md)
"# Push blocks and room secrets").

**How a player would see it.** Rarely, a block takes up to 16 frames longer to move.
**Interest:** ★ **Probably known?** Likely new. **Confidence:** Medium (asm reading via docs).
**Possible in real play?** in play (rarely).

---

## Caves, shops and people

### C183. ★★★ Every cellar's Keese start in a perfect row, by mistake

**What happens.** Entering a cellar makes four blue Keese with intended heights `$9D`, `$5D`, `$7D`, `$9D`. The height table is
read with the wrong index register, which is always 0 there, so all four start at `$9D`, in one horizontal line.

**Why, in the code.** [`Spawn_AssignPositions@AssignSpecialPositions`](../asm/bank5/spawn-positions.asm#L128):

`Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](bank5/spawn-positions.c#L44)]
```c
    if (GameMode == Mode_Cellar) {
        for (s8 i = CellarKeeseCount - 1; i >= 0; i--) {
            ObjType[FirstSpawnSlot + i] = BlueKeese;
            ObjX[FirstSpawnSlot + i] = Mode9Cellar_KeeseXs[i];
            /* Indexed by the spot index instead of i: the caller zeroes the list id and the count in a
             * cellar, so it is 0 here and every Keese gets $9D. */
            ObjY[FirstSpawnSlot + i] = Mode9Cellar_KeeseYs[spot_index];
        }
```
`Mode9Cellar_KeeseYs` [[asm](../asm/bank5/spawn-positions.asm#L49)].

**How a player would see it.** Every cellar: four bats lined up across the room at the start.
**Interest:** ★★★ (visible in every playthrough, provably a bug, with the intended layout recoverable).
**Probably known?** The line is seen by everyone; that it is a bug is likely new.
**Possible in real play?** in play: every cellar.
**Real-play replay:** a replay exists.
**Confidence:** High. In play, all 72 real cellar entries, levels 1-9, started with the four Keese at X $20, $60, $90, $D0, all at Y $9D.

**Second write-up: "The cellar bats were meant to be staggered".**

**What happens.** Every tunnel/item cellar spawns four blue Keese. The table gives them four different heights
($9D, $5D, $7D, $9D), but all four always start on the same row.

**Why, in the code.** [`Spawn_AssignPositions@AssignSpecialPositions`](../asm/bank5/spawn-positions.asm#L128)
(`Spawn_AssignPositions` [[asm](../asm/bank5/spawn-positions.asm#L64) · [c](bank5/spawn-positions.c#L44)]):
*(code excerpt same as the main write-up's, omitted)*
**How a player would see it.** Enter any cellar: four Keese in a straight line at X $20, $60, $90, $D0, Y $9D.
**Interest:** ★★ A one-letter bug (Y for X) with the intended data still in the ROM.
**Probably known?** Likely new.
**Confidence:** High.

### C184. ★★★ The save file's checksum is stored on top of the cave-entry code

**What happens.** Zelda runs part of its code from the cartridge's battery-backed RAM, the same chip that holds
the saves. Six bytes in the middle of the "walk into a cave" routine double as the checksums of the staging
save file (file B). Saving writes the checksums over the code; every level load and reset copies the code back.

**Why, in the code.** `ModeBCave_Init_Sub7_EnterCave` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L104) · [c](bank1/modeb-cave-save-sprites.c#L59)] and
`Save_FileBChecksums` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L124) · [c](bank1/modeb-cave-save-sprites.c#L87)] (`ModeBCave_Init_Sub7_EnterCave` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L104) · [c](bank1/modeb-cave-save-sprites.c#L59)]):

`ModeBCave_Init_Sub7_EnterCave` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L104) · [c](bank1/modeb-cave-save-sprites.c#L59)]
```c
    ObjX[Link_Id] = CaveEntranceX;
    ObjY[Link_Id] = CaveEntranceY;
    /* Save_FileBChecksums: the next six code bytes are also save file B's checksums (see below). */
    ObjDir[Link_Id] = Dir_Up;
    Link_EndMoveAndAnimate(Unused);
```
[asm/bank1/modeb-cave-save-sprites.asm](../asm/bank1/modeb-cave-save-sprites.asm) notes that the stored checksum "does not survive a reset". It is
harmless because the save sequence commits file B to file A straight away ([asm/bank2/mode1-init-save-files.asm](../asm/bank2/mode1-init-save-files.asm),
`Save_CommitOrRepairFiles` [[asm](../asm/bank2/mode1-init-save-files.asm#L82) · [c](bank2/mode1-init-save-files.c#L76)]), before any cave can run.

**Interest:** ★★★ "The game saves on top of its own code" is a great one-liner.
**Probably known?** Likely new outside disassembly circles.
**Possible in real play?** in play: every save (no visible effect).
**Confidence:** High (the overlap); the "harmless" part is inferred from the save order.

### C185. ★★★ The money-making game is fair and rigged in advance; left and middle tie, the right is the bad pick

**What happens.** The three amounts are chosen when you walk in, not when you pick: one win (+20 or +50), one
loss of 10, one loss of 10 or 40. The win is equally likely behind each rupee except
the right one, which is a hair less likely; but the −40 sits on the right most often, so the right is the bad pick. Averaged over the three picks the result is almost exactly zero.

**Why, in the code.** `Cave_Init_SetUpTextAndWares` [[asm](../asm/bank1/cave-init-person-text.asm#L145) · [c](bank1/cave-init-person-text.c#L91)]:
```c
        u8 band = OrderBandStart;
        u8 order = MoneyGameOrders;
        while (band >= Random[1]) {
            band -= OrderBandWidth;
            if (--order == 0)
                break;
        }
        /* ... */
        MoneyGameBaseAmounts[Amount_VariableLoss] = Cave_MoneyGameLossAmounts[Random[2] & BigLossBit];
        MoneyGameBaseAmounts[Amount_FixedLoss] = FixedLoss;
        MoneyGameBaseAmounts[Amount_Win] = (Random[2] & BigWinBit) ? BigWin : SmallWin;
```
The six orders (`Cave_MoneyGamePermutations` [[asm](../asm/bank1/cave-init-person-text.asm#L83)]): win at right for orders 0 and 5 (41 + 43 = 84/256), middle for 1
and 3 (86/256), left for 2 and 4 (86/256). Expected value per play (with the link between the random bytes, see In play): left +50/256 ≈ +0.2, middle +50/256 ≈ +0.2,
right −100/256 ≈ −0.39 rupees. Average win 35, average losses 10 and 25: (35 − 10 − 25) / 3 = 0.

**How a player would see it.** Re-entering the cave re-rolls; picking never changes what was behind the rupees.
**Interest:** ★★★ "The fairest game in Hyrule", except that the right rupee is the one to avoid.
**Probably known?** Amounts: known; fixed-on-entry, the exact odds and the right pick's disadvantage: likely new.
**Possible in real play?** in play for the game itself; the odds are not redone from play as games: they come from the RNG tables checked against 12,000 frames of the game's memory during play (there is no single play to watch). Counting a few thousand real money-game entries would settle them directly.
**In play:** the two random bytes are not independent: `Random+2` bit 0 (which picks the −10 or −40 loss) equals `Random+1` bit 0 XOR bit 7 on every play frame, so where the −40 sits depends on the order. Per 256 entries the win still sits left 86, middle 86, right 84 times, but the expected value is left +50/256, middle +50/256, right −100/256 rupee a play: left and middle tie, and the right is the bad pick.
**Confidence:** High for the code and the tables. The odds above take the link between `Random[1]` and `Random[2]` into account (it held on every one of 12,000 play frames); they assume `Random[1]` uniform and bit 1 of `Random[2]` independent.

### C186. ★★★ Play the money game broke: the −40 cannot take more than you have

**What happens.** You need only 10 rupees to play. Combined with C189, a −40 with 10 to 39 rupees costs you
only what you have. With exactly 10 rupees the worst case is −10 and the best +50: a strongly positive game.

**Why, in the code.** `Cave_State5HintOrMoneyGame` [[asm](../asm/bank1/cave-hint-money-game.asm#L61) · [c](bank1/cave-hint-money-game.c#L37)]:
```c
    if (InvRupees < MoneyGameMinRupees)
        return;                                 /* inlined here: asm:Cave_State4DelayThenHide_Return */
    /* ... */
    if (amount == MoneyGameWins1 || amount == MoneyGameWins2)
        Inv_PostRupeeCredit(amount);
    else
        Inv_PostRupeeDebit(amount);
```
With 10 rupees, left pick: EV = (86·35 − 86·10 − 84·10)/256 ≈ **+5.1 rupees per play**; the middle pick ties (+1310/256 ≈ +5.1) and the right gives +1220/256 ≈ +4.8.

**How a player would see it.** Walk in with 10-39 rupees; a "−40" result drains the counter to 0 and stops.
**Interest:** ★★★ A legit money farm built from two "safe" rules.
**Probably known?** Niche (players notice "it can't go below 0"); the arithmetic: likely new.
**Possible in real play?** in play: enter with 10-39 rupees.
**Confidence:** High.

### C187. ★★★ "Leave your life or money": with three hearts it takes all of them and you live

**What happens.** In the life-or-money rooms (second quest only: Q2 5x0D, shown as LEVEL-4; Q2 8x3B and 8x4C,
shown as LEVEL-7), choosing the heart with 4 or more containers costs a container. With only 3 containers the
game keeps the containers and empties *every* heart instead, and Link stays alive on zero hearts until the next
touch of anything.

**Why, in the code.** `Person_LifeOrMoneyState2Choose` [[asm](../asm/bank1/life-or-money.asm#L121) · [c](bank1/life-or-money.c#L86)]:

`Person_LifeOrMoneyState2Choose` [[asm](../asm/bank1/life-or-money.asm#L121) · [c](bank1/life-or-money.c#L86)]
```c
    } else if ((HeartValues & Hearts_ContainersMask) < Hearts_FourContainers) {
        HeartValues &= Hearts_ContainersMask;
        HeartPartial = 0;
    } else {
        Containers = (HeartValues & Hearts_ContainersMask) - Hearts_OneContainer;
        u8 full = HeartValues & Hearts_FullMask;
        HeartValues = (full ? full - 1 : 0) | Containers;     /* asm: SBC #1, and 0 when it goes negative */
    }
```
Death is only checked when damage is taken (`Link_BeHarmed` [[asm](../asm/bank1/link-collision-harm.asm#L193) · [c](bank1/link-collision-harm.c#L134)]), so nothing
kills Link here; the low-health beep starts.

**How a player would see it.** A 3-heart second-quest run: stand on the heart, all hearts go empty, the beeping
starts, the shutters open, and you walk on. Any hit, even half a heart, kills.
**Interest:** ★★★ A zero-health Link, by design or by accident.
**Probably known?** Niche (3-heart Q2 runners may know); likely new to most.
**Possible in real play?** in play: Q2 with three heart containers (5x0D, 8x3B, 8x4C). Shown in play in 5x0D on a new second-quest file, from Link at the room's south door with nothing else changed: the hearts go from $22/$FF to $20/$00 and he plays on. The walk from the Q2 overworld to 5x0D (long, with keys) was not redone.
**Real-play replay:** a replay exists.
**Confidence:** High (observed in play: three empty hearts, and Link still playing 300 frames later).

### C188. ★★ Old men: the cave ones cannot be touched, the dungeon ones fight back

**What happens.** Swing at a dungeon old man and the two fires start shooting at you until you leave the room.
Swing at a cave old man or shopkeeper and nothing happens at all: the sword passes through. In every cave Link
cannot walk above Y $8E even when nobody is standing there.

**Why, in the code.** Dungeon persons run collisions; cave persons only draw.
`Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](bank1/underworld-person-update.c#L76)]:

`Person_CheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L89) · [c](bank1/underworld-person-update.c#L76)]
```c
    Collision_CheckMonsterVsWeaponsAndLink(&obj_index, &y);
    if (ObjMetastate[Person_Id] != Metastate_Normal) {
        IsPersonFireballsEnabled = ObjMetastate[Person_Id];
        ObjMetastate[Person_Id] = Metastate_Normal;
    }
```
`Cave_DrawPerson` [[asm](../asm/bank1/cave-person-prices.asm#L140) · [c](bank1/cave-person-prices.c#L97)] draws and returns; no collision call.
`Person_BlockLinkMovingUp` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L289) · [c](bank1/modeb-cave-save-sprites.c#L189)]: "Does not look
for a person: in caves it always runs".

**Interest:** ★★ Lookalike NPCs, opposite rules; the "death" of an old man is literally recycled as the
fireball switch.
**Probably known?** Fireballs: known; cave immunity: commonly noticed; the invisible line: niche.
**Possible in real play?** in play.
**Confidence:** High.

**Second write-up: "Old men can be hit, shopkeepers can't".**

**What happens.** Dungeon persons run the full collision pass (hence 27 and the fire trap). Cave persons (shopkeepers, the
sword givers, hint men) only draw themselves: your weapons pass straight through them and nothing happens.

**Why, in the code.** `Person_DrawAndCheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L237) · [c](bank1/underworld-person-update.c#L161)] vs `Cave_UpdatePerson` [[asm](../asm/bank1/cave-person-prices.asm#L66) · [c](bank1/cave-person-prices.c#L63)]
([asm/bank1/cave-person-prices.asm](../asm/bank1/cave-person-prices.asm): "runs no collision check").

`Person_DrawAndCheckCollisions` [[asm](../asm/bank1/underworld-person-update.asm#L237) · [c](bank1/underworld-person-update.c#L161)]
```c
void Person_DrawAndCheckCollisions(u8 obj_index /*X*/)  /* clobbers X */
{
    obj_index = Person_CheckCollisions(obj_index);
    u8 frame = Anim_FetchObjPosForSpriteDescriptor(obj_index);
```

`Cave_UpdatePerson` [[asm](../asm/bank1/cave-person-prices.asm#L66) · [c](bank1/cave-person-prices.c#L63)]
```c
    if (ObjState[Person_Id] != CaveState_Vanish || !(FrameCounter & 1)) {
        Cave_DrawPerson(obj_index);
```

**How a player would see it.** Swing at a shopkeeper: nothing. Swing at a dungeon old man: fire.
**Interest:** ★.
**Probably known?** Known.
**Confidence:** high.

**Second write-up: "Attack a dungeon old man and the "fire fireballs" come from the statue code, at lopsided points".**

**What happens.** Attacking a dungeon old man turns on a third statue pattern for the rest of the visit: two
fireball sources at ($48,$82) and ($A8,$86). These sit by the two flames but are not the flames (the flames
themselves can't be hit and never shoot), and the right one is 4 pixels lower than the left. Because it's the
statue routine, the same safe squares and the same "silent when the high slots are full" rule apply. The statue
routine runs only in dungeons (`CurLevel <> 0`); whether cave old men retaliate is not covered here.

**Why, in the code:** `Statue_Update` [[asm](../asm/bank4/statues.asm#L86) · [c](bank4/statues.c#L44)]: `u8 pattern = Pattern_PersonFires; if
(!IsPersonFireballsEnabled) { ...layout test... }` and the table `Statue_FireballXs/Ys`; [bank4/walker-wanderer-common.c](bank4/walker-wanderer-common.c),
`StandingFire_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L160) · [c](bank4/walker-wanderer-common.c#L121)] (only `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)]).

**Interest:** ★ small, but connects two systems.
**Probably known?** The fireballs are known; the mechanism and safe squares are new.
**Confidence:** High.

### C189. ★★ Rupees are a queue: you can never go into debt, and the 255 cap eats gifts

**What happens.** No price is taken at once: it is queued and counted off at 30 rupees a second. When the
counter reaches 0 the rest of a debt is simply dropped; at 255 the rest of a gift is dropped. So the door
repair man, who charges 20 without asking, takes only what you have. Shops refuse to sell while a debt is
still counting down.

**Why, in the code.** `Inv_ChangeRupees` [[asm](../asm/bank1/status-bar-rupees.asm#L95) · [c](bank1/status-bar-rupees.c#L52)]:
```c
    if (InvRupees == 0)
        InvRupeesToSubtract = 0;
    else if (InvRupees == 0xFF)
        InvRupeesToAdd = 0;

    if (FrameCounter & 1)
        return;                         /* odd frame */
```
`Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](bank1/cave-shop.c#L47)]:
```c
    if (!(CaveFlags & CaveFlag_PickUp)) {
        ObjState[Person_Id] = CaveState_Stay;
        if (ObjType[Person_Id] != DoorRepairMan)
            return;
        InvRupeesToSubtract += DoorRepairCharge;
        RoomFlags_SetItemTaken();               /* gone on the next visit */
        return;
    }
```
**How a player would see it.** Visit a door-repair cave with 5 rupees: you lose 5, not 20. Take a 100-rupee
secret at 200 rupees: you end at 255. A 100-rupee purchase takes 200 frames to count, and the shop ignores you.
**Interest:** ★★ **Probably known?** Cap: known; floor and door repair: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C190. ★★ Paid hints: pay the right amount, and the two hint men want opposite choices

**What happens.** "Pay me and I'll talk" takes your money whichever rupee you touch, even for "THIS AIN'T ENOUGH
TO TALK". At the ox1A man (5/10/20) only the 20 buys the hint. At the other (10/30/50) the 30 buys the Lost
Woods route and the 50 buys "BOY, YOU'RE RICH!".

**Why, in the code.** `Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](bank1/cave-shop.c#L47)]:
```c
    if (CaveFlags & (CaveFlag_Hint | CaveFlag_MoneyGame)) {
        if (CaveFlags & CaveFlag_Hint) {
            if (InvRupees < CavePrices[ware])
                return;                         /* inlined here: asm:Cave_State2TalkOrShopOrDoorCharge_Return */
            Inv_PostRupeeDebit(CavePrices[ware]);
        }
        ObjState[Person_Id] = CaveState_Choice;
        return;
    }
```
[asm/bank1/cave-hint-money-game.asm](../asm/bank1/cave-hint-money-game.asm): `Cave_HintTextSelectorsType75` [[asm](../asm/bank1/cave-hint-money-game.asm#L42)] = $14, $14, $16 and
`Cave_HintTextSelectorsOther` [[asm](../asm/bank1/cave-hint-money-game.asm#L48)] = $14, $18, $1A (read through the first table with index + 3).
**Interest:** ★★ **Probably known?** Known to players. **Confidence:** High.
**Possible in real play?** in play.

### C191. ★★ Shops never ask whether you need it

**What happens.** A shop sells you anything, including things that do nothing for you. A blue potion bought on
top of a red one is wasted (40 rupees). Conversely, a second blue potion on top of a half-drunk red/blue
gives a full red potion for 40 instead of 68. Wooden arrows when you own silver, bombs when full, a heart at
full health, a second magic shield: all charged, nothing gained. One ware per visit, any visit.

**Why, in the code.** `Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](bank1/take-item.c#L211)] and `Item_TakeClass2Grade` [[asm](../asm/bank1/take-item.asm#L536) · [c](bank1/take-item.c#L344)]
(`Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](bank1/take-item.c#L211)], `Item_TakeClass2Grade` [[asm](../asm/bank1/take-item.asm#L536) · [c](bank1/take-item.c#L344)]); the blue potion is "class 1, add 1", the red "class 2,
grade 2" (`Item_IdToDescriptor` [[asm](../asm/bank1/take-item.asm#L111)] in [asm/bank1/take-item.asm](../asm/bank1/take-item.asm)):

`Item_Take_CheckClass1` [[asm](../asm/bank1/take-item.asm#L337) · [c](bank1/take-item.c#L211)]
```c
        u16 sum = ItemValue + InvItems[slot];
        value = sum > Byte_Max ? Byte_Max : (u8)sum;
    /* ... */
    if (slot == Slot_Potion && value > MaxPotionDoses)
        value = MaxPotionDoses;
```

`Item_TakeClass2Grade` [[asm](../asm/bank1/take-item.asm#L536) · [c](bank1/take-item.c#L344)]
```c
    if (ItemValue < InvItems[slot])
        return;                         /* inlined here: asm:Item_TakeOneRupee_Return, as below */
    InvItems[slot] = ItemValue;
```
**Interest:** ★★ Practical: the cheap red potion.
**Probably known?** "Blue + blue = red" is known to some; the waste cases: niche.
**Possible in real play?** in play.
**Confidence:** High.

### C192. ★★ Same old man, different job: the bomb seller

**What happens.** Dungeon person type $4F sells +4 bomb capacity for 100 in levels 1, 2, 5, 7. Placed in a
level 3, 4, 6 or 8 room, the same type only talks ("SPECTACLE ROCK IS AN ENTRANCE TO DEATH" in Q1 8x3D).
The upgrade refills your bombs and is not capped; each seller works once.

**Why, in the code.** `Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](bank1/underworld-person-update.c#L36)]
(`Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](bank1/underworld-person-update.c#L36)]) and `Person_ComplexState2SellBombCapacity` [[asm](../asm/bank1/underworld-person-update.asm#L171) · [c](bank1/underworld-person-update.c#L129)]:

`Person_ComplexState2SellBombCapacity` [[asm](../asm/bank1/underworld-person-update.asm#L171) · [c](bank1/underworld-person-update.c#L129)]
```c
        return;
    /* ... */
    InvRupeesToSubtract += OfferPrice;
    Tune0Request = Tune0_KeyTaken;
    InvMaxBombs += OfferBombs;
    InvBombs = InvMaxBombs;
    Person_FlagTakenAndBlankText();
}
```

`Person_UpdateUnderworld_Full` [[asm](../asm/bank1/underworld-person-update.asm#L44) · [c](bank1/underworld-person-update.c#L36)]
```c
    if (CurLevel < 3 || CurLevel == 5 || CurLevel == 7) {
        Person_UpdateUnderworldComplex(obj_index);
```
The behaviour depends on the *internal* level number, so in Q2 (where internal and shown numbers differ) the
rule follows the internal one (Q2 7x6B sells; it is shown as LEVEL-8).
**Interest:** ★★ A lookalike decided by which dungeon you are in.
**Probably known?** Niche. **Confidence:** High.
**Possible in real play?** in play.

### C193. ★★ Text oddities

**What happens / why.** Data from [asm/bank1/cave-init-person-text.asm](../asm/bank1/cave-init-person-text.asm) (`Person_Text` [[asm](../asm/bank1/cave-init-person-text.asm#L54)], decoded in
[docs/person-text.md](../docs/person-text.md)), typed by `Person_UpdateState_Textbox` [[asm](../asm/bank1/person-textbox.asm#L51) · [c](bank1/person-textbox.c#L33)]
(`Person_UpdateState_Textbox` [[asm](../asm/bank1/person-textbox.asm#L51) · [c](bank1/person-textbox.c#L33)]), one character every 6 frames:

`Person_UpdateState_Textbox` [[asm](../asm/bank1/person-textbox.asm#L51) · [c](bank1/person-textbox.c#L33)]
```c
    } while (tile == Chr_FreeBlank);

    DynTileBuf[CharRecordTile] = tile;
    Tune0Request = Tune0_TextChar;
```
- The hints are encoded exactly as the mazes need them: "GO NORTH,WEST,SOUTH, WEST" = up, left, down, left
  (`Maze_LostWoodsDirs` [[asm](../asm/bank1/mazes-lost-woods-hills.asm#L36)] = $08 $02 $04 $02). See C164 for the mountain one.
- "GO NORTH,WEST,SOUTH, / WEST TO THE FOREST / OF MAZE." is the only text whose indent uses *slow* blanks
  (line 3): it pauses before "OF MAZE".
- Hint texts are picked by *internal level group* (1, 2, 5, 7 / 3, 4, 6, 8 / 9) and object type, not by room.
- "10TH ENEMY HAS THE BOMB." is literally the help-drop rule (kill counter reaching $0A).
- The tables still have entries for type $51 in both groups ($3E, $42) that are never used: the life-or-money
  man sets his own text.
- The magic key shows as "XA" in the key counter (`StatusBar_FormatText` [[asm](../asm/bank1/status-bar-rupees.asm#L148) · [c](bank1/status-bar-rupees.c#L85)]).

**Interest:** ★★ for the encoding and the slow-blank pause; ★ for the rest.
**Probably known?** Typos and text: known; the slow-blank line and unused entries: likely new.
**Possible in real play?** in play, except the unused type-$51 text entries.
**Confidence:** High.

### C194. ★ Cellar exits and the frozen map marker

**What happens.** A cellar is left by walking up off its top (Y < $40) with Up held; the left half and right
half lead to different rooms, but both put Link at the *same* spot in whichever room. The cellar's own monster
list is thrown away. While Link is in a cellar the status-bar map marker does not move.

**Why, in the code.** `Warp_CheckSubroomExit` [[asm](../asm/bank5/cave-cellar-exits.asm#L43) · [c](bank5/cave-cellar-exits.c#L40)]:
```c
        if (ObjX[Link_Id] < CellarMiddleX)
            ModeALeaveCellar_GoFromCellar(LevelBlockAttrsA[cellar_room_id]);
        else
            ModeALeaveCellar_GoFromCellar(LevelBlockAttrsB[cellar_room_id]);
        u8 exit_spot = LevelBlockAttrsC[cellar_room_id];
```
[asm/bank1/map-marker-curtain.asm](../asm/bank1/map-marker-curtain.asm), `StatusBar_UpdateLinkPositionMarker` [[asm](../asm/bank1/map-marker-curtain.asm#L53)] returns in mode 9. The room search
there has no end and relies on the room being in the list.

**Interest:** ★ **Probably known?** Niche. **Confidence:** High.
**Possible in real play?** in play.

### C195. ★ The sword caves count containers, not health

**What happens.** The white sword needs 5 heart containers and the magic sword 12, whatever your current
health. The test compares the whole hearts byte against $40 / $B0, which works only because the low nibble
(current full hearts) can never push it over the next container count.

**Why, in the code.** `Cave_State2TalkOrShopOrDoorCharge` [[asm](../asm/bank1/cave-shop.asm#L55) · [c](bank1/cave-shop.c#L47)]:
```c
    if (CaveFlags & CaveFlag_NeedsHearts) {
        u8 needed = ObjType[Person_Id] == WhiteSwordMan ? WhiteSwordHearts : MagicSwordHearts;
        if (needed > HeartValues)
            return;
    }
```
The same function posts the price *before* the heart test: a ware with both flags would charge you and not
give the item. No cave has both, so it never happens.
**Interest:** ★ **Probably known?** Common. **Confidence:** High.
**Possible in real play?** in play.

### C196. ★ The medicine shop and the letter

**What happens.** Until you show the letter, the old woman is drawn but says nothing and sells nothing, and
Link is free to walk. Showing it means pressing B *with the letter selected* inside her cave; the game then
writes the potion slot as the B item, but since you own no potion then, the selection goes back to the letter in the same frame; the potion becomes the B item only once one is bought.

**Why, in the code.** `Cave_UpdatePerson` [[asm](../asm/bank1/cave-person-prices.asm#L66) · [c](bank1/cave-person-prices.c#L63)]:

`Cave_UpdatePerson` [[asm](../asm/bank1/cave-person-prices.asm#L66) · [c](bank1/cave-person-prices.c#L63)]
```c
        if (ObjType[Person_Id] == MedicineShop && InvLetter != LetterShown) {
            if (SelectedItemSlot != Slot_Letter || !(ButtonsPressed[Controller_1] & Button_B)) {
                if (ObjState[Link_Id] == LinkState_Halted)
                    Link_Unhalt();
                return;
            }
            Tune1Request = Tune1_Secret;
            InvLetter++;
            SelectedItemSlot = Slot_Potion;
```
**Interest:** ★ **Probably known?** Known. **Confidence:** High.
**Possible in real play?** in play.

### C197. ★ "Once per room", not "once per cave"

**What happens.** Gifts, the take-any choice, the door repair charge and the secret-rupee caves are remembered
per overworld *screen*. Q1 has four screens leading to the same 100-rupee secret (ox0F, ox53, ox62, ox6B) and
six to the 10-rupee one: each pays once.

**Why, in the code.** `RoomFlags_SetItemTaken` [[asm](../asm/bank1/take-item.asm#L140) · [c](bank1/take-item.c#L77)] sets bit
$10 of the *current room's* flag; `Cave_Init` [[asm](../asm/bank1/cave-init-person-text.asm#L101) · [c](bank1/cave-init-person-text.c#L56)] removes a
once-only person only if that room's bit is set.
**Interest:** ★ **Probably known?** Known to completionists. **Confidence:** High.
**Possible in real play?** in play.

---

## RNG, timing and the engine

### C198. ★★★ Pausing stops every timer but not the dice

**What happens.** Pause and the submenu stop all NMI timers and the world, but the random register, the frame
counter and the music keep going. So pausing for a few frames changes every later random outcome (monster turns,
drops) without costing any game time. The heart refill and rupee counter also keep running while paused.

**Why, in the code.** `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]:
```c
    if ((SubmenuState | PauseState) == 0) {
        /* ... */
        }
    /* ... */
    RandomBit = Random[0] & RandomTapBit;
```
`Mode5Play_Update` [[asm](../asm/bank7/mode5-play-update.asm#L59) · [c](bank7/mode5-play-update.c#L34)] (`World_UpdateHeartsAndRupees()` while paused).

**Interest:** ★★★ (RNG manipulation, provable).
**Probably known?** Known to TASers; probably not to casual viewers.
**Possible in real play?** in play.
**Confidence:** High.

### C199. ★★★ Zelda's 4-frame frame rule

**What happens.** The random register is seeded the same at every power-on and steps once per frame regardless of
input. The walk into a black cave mouth or dungeon entrance (tile $24; not stairs under a rock, bush or statue, which end at once) moves Link one pixel only on frames where FrameCounter is a
multiple of 4, so the walk always ends on such a frame. Waiting 0-3 frames longer before it arrives with the same
random register and frame counter: Zelda's frame rule is 4 frames (coming up out of an entrance is quantized the
same way). The docs' observations add one caveat: within a frame rule, the start room's chase timer can still split it
into 2-3 games.

**Why, in the code.** `Mode4Enter_StepOutside` [[asm](../asm/bank7/update-mode-dispatch.asm#L247) · [c](bank7/update-mode-dispatch.c#L221)]:
```c
    Link_AnimateAndDrawBehindBackground();
    if ((FrameCounter & RiseFrameMask) != 0)
        return;
    ObjY[Link_Id]--;
```
(the stairs-down walk is `Mode10Stairs_Update_Full` [[asm](../asm/bank5/mode8-continue-mode10-stairs.asm#L176) · [c](bank5/mode8-continue-mode10-stairs.c#L106)] in bank 5, same mask); `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]
(random step). [mechanics.md](../docs/mechanics.md)
records observations in play (261 waits; no game shared by two frame rules).

**Interest:** ★★★.
**Probably known?** Runners know frame rules exist; the exact mechanism likely new.
**Possible in real play?** in play.
**Confidence:** High (observed in play).

### C200. ★★ The whole game runs inside the NMI, in a fixed order

**What happens.** The main program is an empty loop. Every frame is one NMI: PPU writes, sprite DMA, tile
transfer, status-bar split, scroll, then timers, then controllers, then the random number step, then sound, then
the game mode. In play: Link, then his weapons ($0D sword, $0E beam, $0F boomerang/food, $10/$11 bombs/fires,
$12 arrow/rod), then monsters $0B down to $01 (each tests the weapons after it has moved), then room checks, item
lift, room item, hearts and rupees.

**Why, in the code.** `Reset_LoopForever` [[asm](../asm/bank7/run-game-nmi.asm#L84) · [c](bank7/run-game-nmi.c#L46)] (`for (;;) ;`) and `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]; play order
in `Mode5Play_UpdateWorld` [[asm](../asm/bank7/mode5-play-update.asm#L129) · [c](bank7/mode5-play-update.c#L84)]:
```c
    Link_Update();
    if (IsUpdatingMode) {
        /* ... */
        Sword_UpdateSwordOrRod(Sword_Id);
        SwordShot_UpdateOrMagicShot(SwordShot_Id);
        Boomerang_UpdateOrFood(Boomerang_Id);
        Bomb_UpdateBombOrFire(FirstBomb_Id);
        Bomb_UpdateBombOrFire(SecondBomb_Id);
        Rod_UpdateRodOrArrow(Arrow_Id);
```
Consequences used elsewhere here:
the rod's shot overwrites the beam (7), food beats Link as chase target (36), a frame that ends a room change skips
all weapons and monsters.

**Interest:** ★★ (a good framing piece).  **Probably known?** Known to ROM hackers.  **Confidence:** High.
**Possible in real play?** in play.

### C201. ★★ Even frames, odd frames, tenth frames

**What happens.** Several "timers" are really frame-parity rules: invincibility drops only on even frames (so 48
frames of i-frames can be 47 or 48), rupees count only on even frames, long timers (stun, sword curse, chase timer)
tick on a shared every-10th-frame clock (so they vary by up to 9 frames), the pond secret steps on FrameCounter & 7
= 4 (81-88 frames), the bomb's outer clouds swap positions on odd frames.

**Why, in the code.** `Obj_DecInvincibilityTimer` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L119) · [c](bank7/object-stubs-destroy-monster.c#L117)]:
```c
    if (ObjInvincibilityTimer[obj_index] != 0 && !(FrameCounter & 1))
        ObjInvincibilityTimer[obj_index]--;     /* even frames only */
```
plus `Inv_ChangeRupees` [[asm](../asm/bank1/status-bar-rupees.asm#L95) · [c](bank1/status-bar-rupees.c#L52)] (`if (FrameCounter & 1) return;`), `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)] (LongTimerCycle), `FluteSecret_Update` [[asm](../asm/bank7/flute-secret-pond.asm#L101) · [c](bank7/flute-secret-pond.c#L82)],
`Bomb_DrawOuterClouds` [[asm](../asm/bank7/bomb.asm#L280) · [c](bank7/bomb.c#L172)].

**Interest:** ★★.  **Probably known?** Niche.  **Confidence:** High.
**Possible in real play?** in play.

### C202. ★★ The red-Goriya "wave": neighbours in the object table see the same dice roll 8 frames later

**What happens.** The random generator is one 104-bit shift register read a byte at a time, one byte per object
slot. Byte n+1 holds exactly what byte n held 8 register steps earlier: 8 frames, or more when a lag frame falls between (C203). A red Goriya throws when *its* byte is $23 or
$77; the red Goriya in the next slot will see that same byte 8 frames later, the one after it 16 frames later.
If several red Goriyas are facing you with their timers at 0, a throw by one can ripple through the others at
8-frame intervals.

**Why, in the code.** [bank7/run-game-nmi.c](bank7/run-game-nmi.c) / [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279) rotates $18-$24 right as one value each
frame (bit 0 of each byte into bit 7 of the next); [bank4/goriya.c](bank4/goriya.c) reads `Random[walker_index]` with the slot as
index (excerpt in C63). [mechanics.md](../docs/mechanics.md) "Random numbers" states the 8-frame relation.

**How a player would see it.** A row of red Goriyas in 2x1e (five of them) occasionally loosing boomerangs in a
quick 1-2-3 cadence rather than independently. Requires each to "want to shoot" at that moment, so it is
intermittent.

**Interest:** ★★ a visible fingerprint of the RNG design.
**Probably known?** Likely new.
**Possible in real play?** in play: 2x1e, intermittently (a third of throws chain 8 frames apart in 4 real entries); the gap is 8 register steps, and a lag frame stretches it.
**Real-play replay:** a replay exists.
**Confidence:** High on the RNG relation (in real games it held on every step of the register); how often it shows is from play: about a third of throws chained 8 frames apart in 4 real entries of 2x1e.

**Second write-up: "Drop rolls echo between neighbouring slots".**

**What happens.** The random number generator is a 13-byte shift register that shifts one bit per frame, and a dead monster
rolls its drop against "its" byte (indexed by its slot). Byte k+1 holds what byte k held 8 register steps (normally 8 frames) earlier. So if a monster in
slot k dies and, 8 frames later, a monster in slot k+1 finishes dying, they roll **the same number**: both drop or neither does.

**Why, in the code.** `Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)] (`Random[item_index]`); the register in [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279).

`Drop_SetUpItem` [[asm](../asm/bank4/drop-items.asm#L157) · [c](bank4/drop-items.c#L92)]
```c
    } else if (Random[item_index] >= Drop_GroupRates[DropGroup]) {
        Obj_DestroyMonster_Bank4(item_index);     /* the roll failed: no drop */
```
[`Drop_SetUpItem@RandomlyCancel`](../asm/bank4/drop-items.asm#L253), [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279), [mechanics.md](../docs/mechanics.md) "# Random numbers".

**How a player would see it.** Hard to see live; a TAS or a RAM watch shows it.
**Interest:** ★ (RNG nerd segment: "what only looks random").
**Probably known?** Known to TASers who study the RNG.
**Confidence:** high on the register; the drop consequence is arithmetic.

### C203. ★ Lag frames simply vanish

**What happens.** The NMI keeps itself disabled until it finishes. A frame that overruns the next vertical blank
loses that NMI entirely: no timer tick, no random step, no frame counter. Lag shifts RNG and frame parity relative
to real time.

**Why, in the code.** `Nmi_Isr` [[asm](../asm/bank7/run-game-nmi.asm#L140) · [c](bank7/run-game-nmi.c#L99)]:
```c
    control &= (u8)~PpuCtrl_Nmi;
    /* ... */
    hw_read(PpuStatus);
    /* ... */
    control = CurPpuControl | PpuCtrl_Nmi;
    hw_write(PpuControl, control);
```

**Interest:** ★.  **Probably known?** Known to TASers.  **Confidence:** High.
**Possible in real play?** in play: 6,709 lag frames in play mode in 50 real games (the RNG doesn't step on them).

### C204. ★ Slot limits in one place

**What happens.** Eleven slots (`$01`-`$0B`) hold every monster, monster shot, dropped item, ladder, whirlwind and, in slot
`$0B`, the room's push block or overworld tile object. What each "make a new object" does when they are full:
- monster shots, fireballs: not made (and at most 4 counted shots anyway, 38);
- Zol split: corrupts Link (C87); Vire split: second bat skipped (the room count still goes up as if both were made);
- statues: stop (C111); Armos/gravestone: nothing (C106); whirlwind: nothing (C171);
- the death drop needs no slot (the dead monster's own slot becomes the item).

**Why, in the code.** `Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](bank7/object-stubs-destroy-monster.c#L168)]: highest free slot from `$0B` down.

`Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](bank7/object-stubs-destroy-monster.c#L168)]
```c
    u8 slot = LastMonster_Id + 1;
    u8 type = 0;
    while (--slot != Link_Id) {
        type = ObjType[slot];
        if (type == 0) {
            EmptyMonsterSlot = slot;
            break;
        }
    }
```
`Obj_FindEmptyMonsterSlot` [[asm](../asm/bank7/object-stubs-destroy-monster.asm#L169) · [c](bank7/object-stubs-destroy-monster.c#L168)] and its callers.

**Interest:** ★ (a summary).
**Probably known?** n/a. **Confidence:** high.
**Possible in real play?** in play: each limit can be met in a crowded room (see C16, C87, C111).

### C213. ★★ The register screen erases a save file over $100 bytes of the game's own running code

**What happens.** C184 tells how six bytes of the cave code double as the checksums of the staging save files
(file B). The overlap is much larger: file B's area runs from $6880 to $6DA1, and the common code that the game
copies into cartridge RAM starts at $6C90. The world flags of the third slot's file B ($6C10-$6D8F) lie over the
first $100 bytes of that code, the three slots' single bytes ($6D90-$6D9B) over the next twelve, and the
checksums over the last six. Opening the register or the eliminate screen erases all three file B's, so it
writes zeros over the routine that starts a mode's update, the rupee counter, the status bar's text and number
formatting, the two sound request helpers and the start of the cave's walk-in step. Registering a name and saving
a game write there too: any slot's single bytes and checksum, and the third slot's world flags. A call of any of
those routines would then run zeros or save data. None comes:
the title, the file menus and the save do not use them, and every level load copies the whole block of code
into RAM again before play starts.

**Why, in the code.** `Save_FormatFileB` [[asm](../asm/bank2/mode1-init-save-files.asm#L359) · [c](bank2/mode1-init-save-files.c#L239)] clears the $180 world flags through the slot's pointer, which for the
third slot is $6C10 ([`Save_FileBAddressSet2`](../asm/bank2/register-eliminate-init.asm#L66)):
```c
    for (u16 left = FileWorldFlagsSize; left != 0; left--) {
        MEM[W16(B_WorldFlagsPtr)] = 0;
        SetW16(B_WorldFlagsPtr, W16(B_WorldFlagsPtr) + 1);
    }
```
`ModeERegister_Init_Full` [[asm](../asm/bank2/register-eliminate-init.asm#L184) · [c](bank2/register-eliminate-init.c#L58)] does it for all three slots on its first frame. The code overwritten starts at
`Mode_BeginUpdate` [[asm](../asm/bank1/status-bar-rupees.asm#L53) · [c](bank1/status-bar-rupees.c#L29)] ($6C90) and ends inside `ModeBCave_Init_Sub7_EnterCave` [[asm](../asm/bank1/modeb-cave-save-sprites.asm#L104) · [c](bank1/modeb-cave-save-sprites.c#L59)]. It comes back in
`Bank_CopyCommonCodeToRam` [[asm](../asm/bank1/copy-code-demo-patterns.asm#L37) · [c](bank1/copy-code-demo-patterns.c#L28)], called once after power on (`Mode_InitGameOrMode` [[asm](../asm/bank7/init-mode-dispatch.asm#L60) · [c](bank7/init-mode-dispatch.c#L29)]) and at the start of
every level load (`Mode2Load_Init` [[asm](../asm/bank7/init-mode-dispatch.asm#L147) · [c](bank7/init-mode-dispatch.c#L109)]).

**How a player would see it.** Never in the game. In a RAM viewer: open the register screen and $6C90-$6D9B
turn to zeros; start a game and the code is there again.

**Interest:** ★★ (C184's one-liner, some forty times larger: a program that overwrites part of itself as a matter
of routine and is saved by the order of its modes).
**Probably known?** Likely new.
**Possible in real play?** in play: every visit to the register or the eliminate screen. Seen in recorded calls:
in the frame that erases the files, $6C90, $6D90 and $6D91 read $00 while the save routines run.
**Confidence:** High for the overlap, the writes and the copy. That nothing calls the overwritten routines before
the next level load is shown by the game working, not by a search of every path [inferred].

---

## Dead and unused code

### C205. ★★★ The Triforce of Power was meant to refill your hearts

**What happens.** Ganon's Triforce of Power fanfare contains a heart-refill branch that can never run: it sits
inside a test that the timer is nonzero, and itself requires the timer to be zero. So the Triforce of Power heals
nothing.

**Why, in the code.** `Item_UpdatePowerTriforceFanfare` [[asm](../asm/bank1/tile-block-power-triforce.asm#L99) · [c](bank1/tile-block-power-triforce.c#L72)]:
```c
    if (ObjTimer[Link_Id] != 0) {
        u8 selector = TileBuf_LevelPalettes;
        if (ObjTimer[Link_Id] == 0) {
            /* Dead: the timer was just found nonzero. Would start a heart refill. */
            World_IsFillingHearts = FillHearts_Start;
            GameSubmode++;
            return;
        }
```
`Item_UpdatePowerTriforceFanfare` [[asm](../asm/bank1/tile-block-power-triforce.asm#L99) · [c](bank1/tile-block-power-triforce.c#L72)] (the dead branch inside the timer test).

**How a player would see it.** Take the Triforce of Power at low health: you stay at low health for the walk to
Zelda.

**Interest:** ★★★ (dead code with an obvious intent, in the final room).
**Probably known?** Likely new.
**Confidence:** High.

### C206. ★★ Dead-code roundup for this bank

**What happens.** A quick montage of things that can never happen:
- Object types $54 (a 3.5 px/f shot with its own init) and $5A exist in the tables, but nothing ever creates them.
- Five orphan bytes in the Dodongo code, shaped like one of its direction tables, unreachable from anywhere.
- An RTS after an unconditional jump in the Red Leever code.
- A Gleeok branch "if the head slot isn't 5" that is always 5.
- The standing fire's update tests "if I'm not a standing fire", which it always is.
- `Unused_Walker_InitWithTimer80` [[asm](../asm/bank4/walker-wanderer-common.asm#L98) · [c](bank4/walker-wanderer-common.c#L82)] (and C66's Goriya fossil).

**Why, in the code.** `MonsterShot_InitType54` [[asm](../asm/bank4/walker-wanderer-common.asm#L91) · [c](bank4/walker-wanderer-common.c#L72)] (`MonsterShot_InitType54` [[asm](../asm/bank4/walker-wanderer-common.asm#L91) · [c](bank4/walker-wanderer-common.c#L72)]: "Only
Obj_Init_JumpTable refers to it, and nothing ever creates a type $54 object"); asm [asm/bank4/dodongo.asm](../asm/bank4/dodongo.asm) "Five unused
bytes"; [asm/bank4/leever.asm](../asm/bank4/leever.asm) "Unreachable: follows an unconditional JMP"; [asm/bank4/gleeok-head-body.asm](../asm/bank4/gleeok-head-body.asm) "this branch is never
taken"; `StandingFire_Update` [[asm](../asm/bank4/walker-wanderer-common.asm#L160) · [c](bank4/walker-wanderer-common.c#L121)]: `if (ObjType[fire_index] != StandingFire) FlipHorizontally = 0;`.
**Interest:** ★★ as a montage.
**Probably known?** Type $54/$5A: niche (ROM hackers). Others: likely new.
**Confidence:** High.

### C207. ★★ Two projectiles in the damage table that nothing ever fires

**What happens.** The game has entries for a faster rock (`$54`, 3.5 px a frame) and a shot `$5A` that does **4 hearts and can
never be blocked by any shield**. No monster, list or room ever creates either.

**Why, in the code.** `Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]: `$5A` is special-cased as unblockable,
like the boss fireball; the damage table gives it 4 hearts. The monster-shot code still updates and draws both types.

`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]
```c
    IsShotCollidingWithLink++;          /* set even when the shot is parried */
    if (type == BossFireball || type == MonsterShot5A || (ObjState[Link_Id] & LinkState_StepMask) != 0)
        return Link_HarmByObjType(obj_index);
```
`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)], `MonsterShot_Update` [[asm](../asm/bank4/monster-shots-fireballs.asm#L102) · [c](bank4/monster-shots-fireballs.c#L57)], `MonsterShot_InitType54` [[asm](../asm/bank4/walker-wanderer-common.asm#L91) · [c](bank4/walker-wanderer-common.c#L72)]; [enemies.md](../docs/enemies.md) "# Monster shots" says no code
or list makes `$54` or `$5A`.

**How a player would see it.** Not at all in play; a RAM poke (an object of type `$5A` in a slot) would show it.
**Interest:** ★★ cut content, "the 4-heart unblockable beam".
**Probably known?** Possibly known to ROM hackers; likely new to players.
**Confidence:** high that nothing creates them (from the docs' search); medium on what `$5A` was meant for.

**Second write-up: "Two monster shots exist in the tables but no monster ever fires them".**

**What happens.** Shot type $54 is a faster rock (3.5 pixels per frame, breaks on walls, half a heart) and type
$5A is a 4-heart shot that no shield can block. Both have init/update/damage entries; neither is ever created.

**Why, in the code:** `MonsterShot_InitType54` [[asm](../asm/bank4/walker-wanderer-common.asm#L91) · [c](bank4/walker-wanderer-common.c#L72)] ("Only Obj_Init_JumpTable refers
to it, and nothing ever creates a type $54 object"); [bank1/link-collision-harm.c](bank1/link-collision-harm.c),
`Link_CheckMonsterTouch_NoReset` [[asm](../asm/bank1/link-collision-harm.asm#L73) · [c](bank1/link-collision-harm.c#L63)]: `if (type == AimedFireball || type == MonsterShot5A || ...) return
Link_HarmByObjType(...)` (never parried); damage table: `shot $5A 4`.
`Damage_ObjTypeDamageToLink` [[asm](../asm/bank1/monster-collisions.asm#L200)]. In the same file, `Unused_Walker_InitWithTimer80` [[asm](../asm/bank4/walker-wanderer-common.asm#L98) · [c](bank4/walker-wanderer-common.c#L82)]
is another init nothing calls.

**Interest:** ★★ cut content.
**Probably known?** Possibly known to ROM hackers.
**Confidence:** High.

### C208. ★★ Link has a "stunned" timer that nothing ever sets

**What happens.** Every touch test checks whether Link himself is stunned, as if some monster could stun him the way the
boomerang stuns monsters. Nothing in the game ever stuns Link: his stun timer is only ever cleared.

**Why, in the code.** `Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)]. The only write to slot 0's stun timer is the
clear on room entry ([asm/bank5/enter-room.asm](../asm/bank5/enter-room.asm), `STA ObjStunTimer`); every other write is indexed by a monster slot.

`Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)]
```c
    if ((ObjInvincibilityTimer[Link_Id] | InvClock | ObjStunTimer[Link_Id] | ObjStunTimer[obj_index]) != 0)
        return y;
```
`Link_CheckMonsterTouch` [[asm](../asm/bank1/link-collision-harm.asm#L48) · [c](bank1/link-collision-harm.c#L37)], `Room_EnterCommon` [[asm](../asm/bank5/enter-room.asm#L143) · [c](bank5/enter-room.c#L148)] (the clear).

**How a player would see it.** They can't; it is a leftover.
**Interest:** ★★ dead code with a "what was this for?" question.
**Probably known?** Likely new.
**Confidence:** high (grep of every `ObjStunTimer` write in the asm).

### C209. ★★ A "forced beam" cheat flag nobody ever sets

**What happens.** The beam test has a bypass flag, `IsSwordShotForced`, that would allow beams at any health.
Nothing in the game ever sets it. Stranger: the code that draws the heart meter clears it whenever it draws a
half heart, a hint that the beam rule was once tied to the meter's drawing.

**Why, in the code.** `Text_FormatHeartRows` [[asm](../asm/bank1/format-decimal-hearts.asm#L81) · [c](bank1/format-decimal-hearts.c#L76)]:
```c
        else if (HeartPartialArg >= HalfHeartLimit)
            tile = Chr_FullHeart;
        else {
            IsSwordShotForced = false;
            tile = Chr_HalfHeart;
        }
```
Also cleared by `RoomHistory_Clear` [[asm](../asm/bank7/init-mode-dispatch.asm#L271) · [c](bank7/init-mode-dispatch.c#L201)] ([bank7/init-mode-dispatch.c](bank7/init-mode-dispatch.c)) and the file menu. Labels:
`SwordShot_Make` [[asm](../asm/bank7/sword-and-rod.asm#L327) · [c](bank7/sword-and-rod.c#L184)]. RAM $529.

**How a player would see it.** Only by poking $529 = 1: beams at any health (a Game Genie-style demo).

**Interest:** ★★ (dead debug code with a story).
**Probably known?** Likely new outside disassembly readers.
**Confidence:** High that it is never set; the "once tied to the meter" reading is [INFERENCE].

### C210. ★★ The monster arrow has a "wait for the archer to die" feature nobody ever uses

**What happens.** The Moblin arrow's update starts with a branch: if the arrow's own timer is running, it only
draws itself and watches its shooter's slot; when the shooter's slot is empty it zeroes the timer and flies.
No code ever gives an arrow a timer, so this never runs: a leftover of some "held arrow" idea.

**Why, in the code:** `MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](bank4/moblin-lynel-shooting.c#L121)]:

`MonsterArrow_Update` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L236) · [c](bank4/moblin-lynel-shooting.c#L121)]
```c
    /* Not reached in play: the arrow is made with timer 0 and nothing sets it. While it runs the arrow
     * only draws, and flies on the next frame once its shooter's slot is empty. */
    if (ObjTimer[arrow_index] != 0) {
        if (ObjType[ObjRefId[arrow_index]] == 0)
            ObjTimer[arrow_index] = 0;
        Arrow_Draw(arrow_index);
        return;
    }
```
The asm notes an observation of six Moblin rooms, 21,976 arrow frames, timer always 0. [`MonsterArrow_Update@CheckShooter`](../asm/bank4/moblin-lynel-shooting.asm#L263).
Related dead writes in the same file: after a shot, `ObjTimer = $80` and `Shooter_ObjShotCounter--`, which
nothing reads (`Shooter_ShootAndSetTimer` [[asm](../asm/bank4/moblin-lynel-shooting.asm#L216) · [c](bank4/moblin-lynel-shooting.c#L103)], and again inline in `Stalfos_Update` [[asm](../asm/bank4/stalfos.asm#L43) · [c](bank4/stalfos.c#L28)]).

**Interest:** ★★ dead code with a story.
**Probably known?** New.
**Confidence:** High.

### C211. ★ Three empty object types

**What happens.** The object update and init tables have three types that do nothing at all: $19, $29 and $69.
Gaps in the enemy list (cut or never-assigned monsters).

**Why, in the code.** `Obj_Update` [[asm](../asm/bank7/object-update-table.asm#L122) · [c](bank7/object-update-table.c#L26)]:
```c
    case UnusedType19:       Obj_DoNothing();                      break;
    /* ... */
    case UnusedType29:       Obj_DoNothing();                      break;
    /* ... */
    case UnusedType69:       Obj_DoNothing();                      break;
```
`Obj_Init` [[asm](../asm/bank7/object-init-table.asm#L45) · [c](bank7/object-init-table.c#L30)]. Also dead: `Unused_WalkerReverseWhenBlocked` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L130) · [c](bank7/walker-collision-screen-edge.c#L68)] in
[bank7/walker-collision-screen-edge.c](bank7/walker-collision-screen-edge.c) (no type has the attribute).

**Interest:** ★.  **Probably known?** Known to ROM hackers.  **Confidence:** High.

### C212. ★ Dead code and unguarded loops in the world code

- `Room_CalcNextRoomForDoor` [[asm](../asm/bank5/next-room-calc.asm#L76) · [c](bank5/next-room-calc.c#L38)] computes `UnusedUniqueRoomId` on every room change; nothing reads it
  (`Room_CalcNextRoomForDoor` [[asm](../asm/bank5/next-room-calc.asm#L76) · [c](bank5/next-room-calc.c#L38)]).
- `Unused_SplitRoomId` [[asm](../asm/bank5/door-flags-dark-room.asm#L104) · [c](bank5/door-flags-dark-room.c#L58)] and `Unused_HideSpritesOverLink_Bank5` [[asm](../asm/bank5/doorway.asm#L82) · [c](bank5/doorway.c#L55)]
  (`Unused_HideSpritesOverLink_Bank5` [[asm](../asm/bank5/doorway.asm#L82) · [c](bank5/doorway.c#L55)]) have no callers ([bank5/door-flags-dark-room.c](bank5/door-flags-dark-room.c), [bank5/doorway.c](bank5/doorway.c)).
- `Room_CalcNextRoomByDir` [[asm](../asm/bank5/next-room-calc.asm#L134) · [c](bank5/next-room-calc.c#L91)], `Room_CalcNextRoomForDoor` [[asm](../asm/bank5/next-room-calc.asm#L76) · [c](bank5/next-room-calc.c#L38)] and two diagonal-input labels loop forever on a
  direction of 0; the cellar and shortcut searches loop forever if a room is not in the list; the door face
  fetch loops 255 times on face 0. None is reachable in normal play.
- `Link_WieldItem` [[asm](../asm/bank5/wield-items.asm#L95) · [c](bank5/wield-items.c#L69)] jumps through a 9-entry table with no range check.
- `Walker_RejectDirAndTryNext` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L150) · [c](bank7/walker-collision-screen-edge.c#L97)] tests an object attribute ($10, "reverse when blocked") that no monster has
  (`Unused_WalkerReverseWhenBlocked` [[asm](../asm/bank7/walker-collision-screen-edge.asm#L130) · [c](bank7/walker-collision-screen-edge.c#L68)]).
- A cave index of 0 on a screen with stairs would "enter level 0" (reload the overworld); the decoded layouts
  show no such screen.

**Interest:** ★ (a "trust but verify" segment). **Probably known?** Likely new. **Confidence:** High.

---

## Worth checking in play

What real play has not redone yet, from the entries' **Possible in real play?** and **Confidence** lines. Everything
else in the catalogue that a player can meet has been redone in play.

- **C8 ★★** Arrows cost a rupee, except when they don't: the door repair man with under 20 rupees.
- **C78 ★★★** The Darknut shield is just "opposite directions": the rod case (a Darknut facing away from a Link
  who swings the rod behind him, hit by the wind-up).
- **C99 ★★** Tektites drift upward a little with every hop: blue Tektites (a real entry into a blue-Tektite screen
  would settle it).
- **C103 ★★** A fairy drop slows every Keese in the room: seen only with a fairy made to drop in 5x27; a real fairy
  drop in a room with Keese would settle it.
- **C111 ★★** Fire statues go quiet when the room is crowded: count the objects in a statue room with six or more,
  and watch which statues stop.
- **C150 ★★★** The grid-point skip: the other rooms with the 1x22 layout (5x06, 5x64, 8x1F, 8x7C, level 9).
- **C151 ★★★** The ladder clip: 4x21.
- **C171 ★★** Miss the whirlwind and it will not come back: the clock case.
- **C176 ★★** False walls want exact timing: the false-wall timing (second quest only).
- **C185 ★★★** The money-making game: the odds, counted over a few thousand real money-game entries.
- **C187 ★★★** "Leave your life or money": the walk from the second-quest overworld to 5x0D.

11 entries.

---

## Open questions

Points where two write-ups disagree, or where entries overlap. Each names the entries involved.

1. **A statue room's first fireball (settled).** On entry every statue is due on the same frame (the 2nd in the room); each
   skips with 1 chance in 16, so all four fire on 77% of entries. The top-right statue's fireball ends at the last statue
   that passed its test (the bottom-left one 93% of the time), which then shows two. In 6x58 the room's Keese leave
   too few free slots: three fireballs, one at the bottom-left. "Within three frames" was one frame.
2. **The Red Wizzrobe's beam at 4 hearts (settled).** The Red Wizzrobe casts `$59` and the Blue `$58`; in real games the `$59`
   spell took 4 hearts without a ring and the `$58` spell 2, and a Red Wizzrobe's touch 1 heart, a Blue one's 2, so the
   names are right as C44 and C45 give them.
3. **Does the rod's swing hurt Wizzrobes? (settled)** No. C39 once said Darknuts and Wizzrobes take the rod's
   swing as a white-sword hit; C85 and C37 (part b) said Wizzrobes test only the sword, the beam/magic slot and
   the two bomb/fire slots. The second is right: `Wizzrobe_DrawAndCheckCollisions` [[asm](../asm/bank4/wizzrobe.asm#L683) · [c](bank4/wizzrobe.c#L524)] never tests the rod's slot, and
   C39 now says the swing works on Darknuts only.
4. **The clock's 1-in-33 gap (settled).** From a timer of 0 the first zero comes after 33 frames; after a burn the next comes 15 or 48
   frames later by frame parity, then every 33. In play (ox21, red candle, the clock) burns came 15, 48, 81 or 114 frames
   apart. "1 in 33 from any start" was wrong; the C42 entry now says so.
   No clock can reach Ganon's room.
5. **The random number generator's shape.** C63 calls it "a 15-bit LFSR ... 32767-frame period"; both write-ups of
   C202 call it a 104-bit (13-byte) shift register read a byte per slot, with byte n+1 equal to byte n eight
   register steps (normally frames) earlier. Both may be true (15-bit feedback over a longer shift), but the 2/256 and 22% figures in C63
   rest on the 15-bit description. Settle from [`Nmi_Isr@ScrambleRandom`](../asm/bank7/run-game-nmi.asm#L279). The 13-byte register is also behind
   C76's Zora search reading one byte past the end.
6. **Fairy drops slowing Keese.** C103's two write-ups agree on the code (`Fairy_Init` [[asm](../asm/bank4/fairy-flyer-common.asm#L82) · [c](bank4/fairy-flyer-common.c#L45)], `Keese_InitBlue` [[asm](../asm/bank4/bubble-keese.asm#L57) · [c](bank4/bubble-keese.c#L49)]). With a
   fairy made to drop in 5x27 the cruising Keese never landed; a real fairy drop in a Keese room has not been
   seen (127 tries at the 16th-kill fairy failed). Still open in play.
7. **Lanmola room clearing.** C140 says Lanmola is *excluded* from the boss one-kill rule and the room comes
   back empty only because its list says "1 Lanmola" and one banked kill brings that to 0. C76 says one
   Lanmola (or Moldorm) kill marks the room cleared because it is a non-recurring boss type. Same outcome,
   different mechanism; settle in `Lanmola_Init` [[asm](../asm/bank4/zelda-lanmola-inits.asm#L75) · [c](bank4/zelda-lanmola-inits.c#L46)] and the room-history code.
8. **The keyless door (settled).** C175 works in play only with no keys: shown from real room entries in 9x50 (a
   shutter opening as the last Zol dies) and 9x26 (a bombed wall opening). With a key in hand the key is spent,
   because each open command runs only 8 frames. Walking back leaves the door open on both sides.
9. **Dungeon old men's fireballs.** C188 says the two fires start shooting; the second write-up merged
   into it says the sources are two fixed points *beside* the flames, at ($48,$82) and ($A8,$86), the right one
   4 px lower, and the flames themselves never shoot. Use the second version.
10. **Base "kill pumps" (settled).** Both bases pump: in play a single swing on a Gleeok neck base (8x3c) added
    3 to 8 kills, one per frame of overlap, and Manhandla's centre (3x4d) 1 to 4 per frame. A bite or any other
    harm zeroes the counters, so the pump works only while Link is not hurt.
11. **Shadow Link.** C107 and C77 say chasers switch every 0-70 frames and aim at the mirror point "half the
    time"; C107 gives the sweet spot where Link and his shadow coincide as Link at (128,128), about ($78,$8D)
    in room terms. Make sure the (128,128) point uses the same reference (Link's top-left vs middle) as the
    target code before putting a marker on screen.
12. **Darknut bombs: is it silent? (settled)** Yes. In play (30 real entries, 145 parried blasts) a parried bomb
    did no damage, shoved the Darknut with 32 frames of invincibility and played no tune.
13. **Old man piñata vs kill counting (settled).** In play a boomerang throw on a dungeon old man adds 6-8 kills and a stab one;
    without the magic shield his fireballs usually reset the streak before 10 stabs, so two boomerang throws are surer.
14. **Zol overflow outcome.** C87's two write-ups agree on the code: the second Gel goes into slot 0, Link,
    resetting his state, grid offset and facing. In play the grid-offset write was seen once, mid-step, and
    moved Link one pixel; a misaligned walk near walls was not seen.
15. **Overlaps kept as separate entries** (related but not the same finding), which can be read together:
    the cellar Keese freezing while Link lifts an item (C104) vs the cellar Keese all starting on one row
    (C183); Goriya lock-on (C69) vs the Blue/Red throw rule (C63, C71); the drop-group table (C52) vs
    the lookalike drops (C52 already includes the blue/red Goriya and Darknut split); the general harm reset
    (C46) vs the whirlwind's own entry (C171); the sword's wind-up grabbing items (C15) vs the rod's
    wind-up hitting (C34); Manhandla's (C142) and Gleeok's (C134) base pumps vs the old man (C55).

