# The wand with the sword: every swing in every situation, and what it should pay

SwingStudy, Dec 25. **The design, reviewed (approve with changes) with the changes in, and the pay in code behind a
setting no task has yet.** Numbers marked P come from small probes (under 1,000 swings on the emulator,
`~/zelda/research/wand-study/`); section 9 has the measurements, section 10 what the pay's tests hold.

The owner's words this answers: "the reward signal needs to be CLEAR [...] make SURE that spoiling a sword attack using
the wand is correctly discouraged by ensuring the sword swing is more value there [...] every scenario is covered and
that the rewards are always higher when we do more damage than times we would do lower damage"; "handle the case where
there's two enemies on one side, two on the other for a split swing"; "does the shape of wind up in the left/right axis
differ from the sword? If so you could imagine the wind up hitting an enemy unreachable by the sword north."

Damage is written in units of `$10`: the wooden sword 1, white 2, magic 4, rod 2, magic shot 2, book's fire 1 a burn.

## 1. In short

- **Yes, the wind-up differs from the blade, and it hits a third side.** The rod already hits on frames 0-3, over
  Link's head, whichever way he faces. Swinging left or right it hits monsters above him; swinging down, monsters
  behind him. The blade reaches neither (P2, P3).
- **Facing up at a healthy monster, sword and wand together is nearly always a mistake with the magic sword:** the
  wind-up covers 97% of the blade's area, so the monster takes 2 instead of 4 and can't be hit again for 31 or 32
  frames. In play the shot and the fire make up for it more often than not (9.1).
- **Left and right are not mirror images:** the wind-up spoils 25% of the blade's area facing left, 15% facing right.
  A monster 14 pixels ahead and 8 higher takes 2 facing left and 6 facing right (P3).
- **Today's pay cannot tell these apart.** It pays one hit whatever was hit and however hard.
- **Proposal:** one term, a fixed price for each unit of damage that lands, summed over the monsters, each capped at the
  health it had, outside the step's clamp, taken back unit by unit when a predicted shot misses. The order then holds
  because the pay *is* the damage, not because prices were tuned.
- **Two faults in today's damage count had to be fixed first** (section 5.3): a kill by two weapons on one frame was
  counted short, and a shot whose fire didn't burn as predicted kept the unearned pay.
- This generation's any% is untouched: everything sits behind a switch that is off by default. The next one drops the
  extra pay for range, the owner's decision of Dec 25 (6.2).

## 2. The moves

| Move | Buttons | Notes |
|---|---|---|
| SWORD | A | no beam (hearts not full, or a shot still out) |
| BEAMS | A | the same swing with a beam on frame 12; the mask offers SWORD or BEAMS, never both for a direction |
| SWORD SPLIT, BEAMS SPLIT | A, then the opposite way | the executor turns on the frame after the blade's first hit, 5 at the earliest, 11 with no hit (`split::turn_now`) |
| WAND+SWORD | A and B on one frame | the magic shot replaces the beam |
| WAND+SWORD SPLIT | A and B, then the turn | same turn rule, decided by the **blade's** hit: a wind-up hit on a third side must not trigger it |
| WAND, WAND SPLIT | B | offered exactly while the sword is blocked (a Bubble's touch blocks A, not B), and then alone; never otherwise. In the measurements, also the control |

Each has four directions: 24 measured from every state, of which the mask will offer the first four rows or the last.
A split is named by the side it ends on. Turn frames 1-4 are mapped too, because the executor turns early when Link's
lock is about to end (`last_locked`). All of them hold Link 13 frames with the shield down 13 frames, and free him on
the same frame (`split_swing.rs`), so frames and shield never decide between them.

## 3. What is known now

### 3.1 The boxes (P2, equal to the tables' arithmetic on all 32 edges)

A monster's top-left corner minus Link's, inclusive:

| Link faces | Wind-up, frames 0-3 | Blade and rod, frames 4-11 | Blade area spoiled by the wind-up | The same, outside Link's touch box |
|---|---|---|---|---|
| left | x -15..15, y -24..-2 | x -26..4, y -10..12 | 25% | 18% |
| right | x -23..7, y -24..-2 | x -4..26, y -10..12 | 15% | 5% |
| up | x -14..8, y -24..6 | x -14..8, y -25..5 | 97% | 95% |
| down | x -12..10, y -29..1 | x -12..10, y -2..28 | 13% | 5% |

- The lead's boxes are right. `zelda-asm/docs/items.md` has the four right-hand X edges one pixel too far.
- On frames 12-14 the rod is drawn in and reaches monsters the blade never does: up to 12 pixels behind Link facing left
  or right, 14 below him facing up (P4, a hit on frame 13).
- A turn on frames 1-3 moves the wind-up with Link: left turned to right on frame 2 hits a monster 22 pixels left and 20
  above on frame 2, which the plain left swing never touches (P4).

### 3.2 Worked cases, magic sword, healthy monsters (P3)

| Situation | SWORD | WAND+SWORD | Better |
|---|---|---|---|
| Facing up, one ahead at 16 | 4 | 2 | sword, by 2 |
| Facing left, one 14 ahead and 8 higher | 4 | 2 | sword, by 2 |
| Facing right, the same place mirrored | 4 | 6 | wand, by 2 |
| Facing right, one ahead, one above | 4 | 6 + 2 | wand, by 4 |
| Facing down, one ahead, one behind (above) | 4 | 6 + 2 | wand, by 4 |
| Split left to right, two on each side, one above | 16 | 24 + 2 | wand, by 10 |
| Split up to down, or down to up, one on each side | 4 + 4 | 2 + 6 | equal: sword |
| Full hearts, one at 16 and one at 64 | 4 + 4 | 6 + 2 | equal: sword |
| Facing up, a Vire (health 4) ahead | dies | splits in two | sword |

With the white sword the up/down split is 4 against 6, with the wooden one 2 against 5: the best move changes with the
sword, which is why the pay must read the damage and not the sword.

### 3.3 Rules found by the probes that change what a swing is worth

- **The flash decides which frame counts.** A hit leaves the monster untouchable to the end of frame 30 (31 by the
  timer's parity). A monster still flashing when Link swings can lose the wind-up and then take both weapons; one
  whose flash ends on frame 13 takes 4 from rod and shot together where the sword does nothing (P4, without the book).
  Flash left at the press is a full axis of the study, not a detail.
- **A two-weapon kill counts as two kills** when the health left after the blade is 2 or less: the kill counters go up
  by 2 (P3: magic sword on health 4; P4: Zols). So it should bring the 10th-kill drop sooner and may jump over the
  16th-kill fairy (from the code; S17 measures it).
- **A Darknut's front blocks both weapons** (P3) and starts no flash (from the code). **One above Link facing down is
  hit by the wind-up of a sideways swing**, since the rod points sideways (P3).
- **The wand replaces a beam already in flight** on its frame 12 (P4), losing whatever that beam would have hit.

## 4. The scenario space and how it is covered (stage 2)

The method has three layers. **Maps** measure every pixel for each weapon alone, resetting the monster's flash and
health before each frame so that one swing shows every frame's hits. **Scenes** play real combinations and check that
the maps, the flash rule and the health cap predict them exactly; any scene that differs is a finding. **Play**
branches recorded games with nothing pinned. Bosses and monsters whose parts move from a body (Gleeok, Patra,
Manhandla, Lanmola, the small Digdoggers) are judged by S19 alone: pinning breaks them.

**The falsifier, fixed before anything runs: any two moves from one state whose damage, read from RAM, orders one way
and whose net pay orders the other, ties apart.** Stage 2 supplies the damage; stage 3's test applies it to the pay.

| # | Scenario | What is measured, and how | Cases | What would prove the arithmetic wrong |
|---|---|---|---|---|
| S1 | Every facing, frame, turn frame and turn direction | hit maps of blade and rod, 72 x 72 offsets, 4 facings, no turn and turns on 1-14 in 3 directions, 5 monsters a run. **Half-width monsters** (Gel, Patra's child: their middle is 4 pixels left of a full one's), 4 facings, no turn | 891,648 offsets + 41,472 | any pixel off the boxes of 3.1, or off the same boxes 4 pixels right for the half-width ones |
| S2 | Monsters on four sides | 0-3 on each side with 6 or fewer in all (150 combinations: 2+2, 2+1, 2+0, a third side above, all four), placed cleanly and on the spoiled strip; all 24 moves; **the magic sword**; hearts full and not; 5 health profiles (healthy, 1, 2, 4, mixed) | 72,000 runs of up to 60 frames | a scene's damage differs from the maps' sum |
| S3 | Seven to eleven monsters | the collision test is per monster; the only link is a shot ending on its first. 200 scenes with 8 monsters | 4,800 | a monster's damage depends on the others |
| S4 | Low health, overkill, the other swords | every health 0-10, each of the 3 swords, clean and spoiled, SWORD, WAND, WAND+SWORD | 198 | damage above the health it had; a kill whose credit is short |
| S5 | Flash already running | timer 0-16 at the press, both counter parities, 4 facings, clean and spoiled places, 6 moves | 1,632 | first hit not on the frame the flash ends |
| S6 | Near and far, beam against magic shot | one monster at 16, 32, ... 112 ahead, with and without a near one; 3 swords; full hearts, half a heart short, just under | 1,512 | a beam made by A+B; a shot stopped by a flashing monster |
| S7 | A shot already out | a beam or a magic shot at 5 stages of its flight and spread, then each move | 240 | the old shot surviving frame 12 of a wand swing |
| S8 | The book | the fire on each route monster and on Link; both fire slots busy, a candle fire moving, a bomb in a slot; the frame-12 loss; the dark-room freeze. **The lock-out:** damage over 96 frames when a sword swing follows every 16 frames, with the fire on the target and without the book | 300 | a burn off the flash's rhythm; the fire not costing the sword its hits |
| S9 | A live bomb nearby | each move on the bomb's target at each fuse frame in steps of 4: damage dealt, blast damage lost | 480 | a wind-up hit that leaves the blast its hit |
| S10 | Link off the grid | the 16 offsets on both axes, 24 moves | 768 | the box not following Link by the pixel |
| S11 | Doorways, walls, screen edges | each door side and wall, every pixel of the last 24: which of A and B is read, whether the shot is made, where the fire stands, whether the turn moves Link | 1,500 | B read where A is not |
| S12 | Ladder, cellars, caves | the places the split is offered today | 200 | the turn moving Link more than the sword's does |
| S13 | The shield | frames down for each move, and a shot arriving on each of them | 200 | any move above 13 |
| S14 | Rod not on B, arrow in slot `$12` | menu frames; A+B with another item on B; with an arrow out | 40 | the rod starting with the slot busy |
| S15 | Held by a Like-Like | SWORD, WAND and WAND+SWORD at each offset within 8 pixels, 4 facings | 3,468 | the swing refused, the turn working, or a hit off the boxes (at offset 0, facing left or right should be clean, up or down spoiled) |
| S15b | Knocked back | each move on each frame of a shove | 120 | the swing refused, or the turn working |
| S15c | Sword blocked by a Bubble | each move with the block's timer running | 24 | A starting a swing, or B not |
| S16 | Pickups | both weapons take a drop on every frame of the swing; same reach expected | 400 | a different reach |
| S17 | Kill counters | two-weapon kills at streaks 8, 9, 14 and 15: the counters, the drop. **Gleeok's base and flying heads:** kills counted a swing by the sword and by the rod, which stabs 15 frames to its 8 | 48 + 40 | the counters rising by 1 on a two-weapon kill |
| S18 | Every monster type on the route | section 4.1: blade, rod, shot, fire, A+B, from each side and in each of its states | about 40 types | any cell of 4.1 |
| S19 | Moving monsters, nothing pinned | decisions from recorded games, **100 for every boss and every monster family of 4.1** (the lead, Dec 25: down from 200), more only where the choice between two swings is within two standard errors, the magic sword and rod given; all 24 moves, then sword follow-ups to frame 112; clock running, with and without the book | 27 families x 100 x 24 moves | see 4.2 |

### 4.1 Monsters on the route after the rod

The types are those of the 96 rooms from the rod's cellar to the end (`draft_routes.yaml` joined with the level-block
tables). **Stalfos, Rope and Moldorm are in none of them.** A Zora is not in a room's monster list but lives in five
of them (0x17, 0x27, 0x28, 0x38, 0x7b), and is added below. What hurts what is `wand::hurts`, from the disassembly;
`wand_damage.rs` already checks 24 types on the emulator one weapon at a time. S18 adds the missing ones, the two
weapons together, and states. "Swings" is magic sword alone / with a clean rod hit.

| Monsters | Health | Swings | Rod | Shot | Fire | What to check |
|---|---|---|---|---|---|---|
| Blue Goriya, Blue Lynel | 5, 6 | 2 / 1 | yes | yes | yes | the rod saves a swing |
| Like-Like, Pols Voice | 9, 10 | 3 / 2 | yes | not Pols Voice | not Pols Voice | the rod saves a swing; swinging while held |
| Gibdo, Blue Darknut, small Digdogger | 7, 8, 8 | 2 / 2 | yes | not Darknut | not Darknut | no swing saved; Darknut fronts, all 16 facing pairs |
| Red Darknut, Vire, Red Lynel, Blue Leever | 4 | 1 / 1 | yes | not Darknut | not Darknut | spoiled, the kill becomes 2 of 4, and the Vire splits |
| Red and Blue Moblin, Red Goriya, Zol, Zora, Red Leever, Peahat, Wallmaster, Octorok, Tektites, Keese, Gel | 0-3 | 1 / 1 | yes | yes | yes | overkill; a Leever or Zora below, a flying Peahat, a Wallmaster in the wall; the Gel is half as wide |
| Blue and Red Wizzrobe | 10, 4 | 3, 1 (rod adds nothing) | no | no, but ends on it | no | A+B only loses the beam; no spoiling, as the rod is never tested |
| Aquamentus | 6 | 2 / 1 | yes | yes | no | one-swing kill |
| Manhandla's hands | 4 each | 1 / 1 | yes | yes | no | the base, which can't die, must not pay |
| Gleeok's heads | 10, then 6 | 3, 2 / 2, 1 | yes | no | no | heads share one health byte and one flash. The neck base and the cut-off flying heads lose health but can't die: no damage |
| Patra and its children | 11, 6 | 3, 2 / 2, 1 | yes | no | no | the eye while children live; the children are half as wide |
| Lanmola | 2 a segment | 1 / 1 | yes | yes | yes | a second kill on the frame the segment revives |
| Dodongo | - | - | no | no | no | stunned, the sword still kills with the rod out |
| Gohma, Ganon, big Digdogger, Bubble, traps | - | the sword's own rule | no | no | no | the rod changes nothing; the arrow and the rod share a slot |

### 4.2 Moving monsters and the look-ahead

A shot or fire is credited on the step that fires it, by playing the game ahead with Link standing still. It is wrong
when Link's next moves change where the monsters go, or when another weapon hits first. S19 records, for each move and
monster family: damage predicted and damage landed; the frames from firing to settling; damage over 96 frames after
the swing with sword follow-ups, with and without the book; hits Link took; and the trips to the item screen the wand
would need, with their frames spread over the swings between them. It also gives the answer that matters for training:
how often each move is the best one, and how often the wind-up spoils.

## 5. The reward

### 5.1 The rule

With D the damage the swing lands, in units, and S what a hit of the sword Link holds takes (1, 2 or 4; 4 without one):

    D   = sum over monsters of min(health it had at the start of the step, damage it took)
    pay = 0.0625 x W x decay x (D x 4 / S - 1/2 if the wand swung - 1/4 if Link turned)

and `penalty-attack-miss` (-0.01) added where the swing hit nothing. One thing is taken off D that is not damage: the
book's fire where it stands between Link and his next swing (5.5).

- **D counts the swing's own weapons only:** the blade, the rod, the beam or magic shot it made and the book's fire that
  shot lit, landed in the step or predicted. A monster at health 0 (a Keese) counts 1. A kill counts all the health that
  was left. Bodies that lose health but can't die count nothing: Manhandla's base, Gleeok's neck base and flying heads.
  A stunned Dodongo, whose health byte reads 15 and whom one stab kills, counts the blade's own damage (4). Where
  several weapons touch a monster on one frame, each takes what it deals in the order the game tests them (shot, fire,
  blade, rod), and one that can't hurt it nothing. A monster that leaves by itself is nobody's hit.
- **A hit the task refuses to pay** (`keep_fairy`, `cellar_keese`, a cave) stays refused. It is not a miss either.

What each kind of step pays in a task with the term:

| Step | Pays |
|---|---|
| SWORD, BEAMS and their wand forms | the term, and nothing else for a hit |
| BOMB | exactly today's pay: `reward-hit`, `reward-bomb-hit` 0.5 a monster, the bomb's cost. The term pays none of a blast, on this step or any later one |
| ARROW, CANDLE, BOOMERANG | exactly today's pay |
| MOVE, WAIT, CLIP | nothing for a swing's hit (a blast nobody predicted pays as today). When a shot or fire ends during such a step, its account is settled here at the price of the step that fired it: predicted damage that never landed is taken back, damage that landed beyond the prediction is added |

So a shot's damage is paid once, to the swing that fired it, and **a swing's net pay is its price times the damage that
landed**.

- **0.0625 x 4 / S** makes a full hit pay 0.25 with any sword, as today. The first form paid 0.0625 a unit whatever the
  sword. Over 150 recorded any% games (PreFacts, `next-version/pre/3-four-prices.md`) a wooden sword's hit then paid 0.08
  on average and lost to a 16-frame walk in 3,069 of 36,535 moments. S is the sword held, blocked or not: a Bubble's touch
  doesn't raise the rod's price.
- **W** is read from the state before the move:
  - 4 while a boss can be hurt. A full hit on a boss then pays 1.0, as today. Patra can be hurt once none of her children
    is left (asm:Patra_Update), and nothing else in her room can then.
  - 3 in a Patra room Link only crosses, until four hits on her children have been paid there, then 1. Today such a
    hit pays 0.75 (`reward-hit` and `reward-orbiter-hit`, the first four); with W = 3 a full hit pays 0.75.
  - 1 in a fight with Patra while her children live, where a child hit pays 0.25 today and with the term, and 1 everywhere
    else.
- **decay** is today's room decay: 1 for the first nine swings that hit in the room, then halved with each; by health
  instead with `decay_beyond_health` (6.4). There is none
  where W is 4, and none while a Moldorm or a Lanmola lives: a worm's segments are one monster's health, and its last hits
  open the way.
- **Anything may go into W, S and decay as long as it is read before the move:** it is then the same for all 24 moves and
  cannot change their order. That is the test for any later addition. It is why Patra has a room of her own and not a
  price of her own: a hit on her never decayed beside a decayed hit on her children would turn the order round.
- **The two small costs are the only tie-breaks:** at equal damage the sword before the wand, and a plain swing before
  a split. Together they are 3/4 of the magic sword's unit, less than the smallest possible difference in damage, so they
  can never outweigh damage. S doesn't scale them: with the wooden sword a needless split would cost four times as much.
  They are there because the wand's real costs are not in the pay: the trip to the item screen (124-129 frames, which
  this term doesn't see: 5.6), the arrow's slot, the next beam blocked.

| Magic sword | D | New pay | Today |
|---|---|---|---|
| Facing up, one ahead: sword / wand+sword | 4 / 2 | 0.250 / 0.094 | 0.25 / 0.25 |
| Facing right, one ahead and one above: sword / wand+sword | 4 / 8 | 0.250 / 0.469 | 0.25 / 0.25 |
| Split, two on each side and one above: sword / wand+sword | 16 / 26 | 0.984 / 1.578 | 0.50 / 0.50 |
| Split, one on each side: sword / a needless split with one side empty | 8 / 4 | 0.484 / 0.234 | 0.50 / 0.15 |
| Up and down split: sword / wand+sword | 8 / 8 | 0.484 / 0.453 | 0.50 / 0.50 |

"Today" uses `d3first`'s split prices (0.6 and 2.0) and no beam.

### 5.2 The property, and how it is held

**For any two moves from one state, the one that lands more damage is paid strictly more, counting later settlements;
equal damage is paid equal but for the two named costs.** It holds given four things the code must respect:

1. **Outside the clamp.** Inside it, a 26-unit swing and a 16-unit one would both read 1.0, and an item picked up in the
   same step would hide the swing. The term joins `is_unclamped`.
2. **Not halved when Link is hurt.** Today every reward of such a step is halved, which would let 4 units outpay 6. The
   hit keeps its own prices (`penalty-lost-health`, the heart value).
3. **No other term pays for a hit.** `reward-hit`, `-beam-hit`, `-beam-distance`, `-beam-kill`, `-beam-timed`,
   `-boss-hit`, `-split-swing-*`, `-split-child`, `-orbiter-hit` and `-clump-kill` are replaced. The far-kill 0.5 alone
   would let a beam doing 1 outpay a swing doing 6. A task that turns on both is refused when it loads. For the range
   terms this is the owner's decision (Dec 25): "No from farther should pay just the damage it inflicts. I think we'll
   drop that from any% too for the next retrain." It replaces his round 38 wish for "more reward for long range kills".
4. **Exact take-back**, 5.3.

**The test must be able to fail.** Checking the term against the critic's own damage would prove nothing: one is
computed from the other. So the permanent test (`crates/env/tests/swing_damage.rs`) reads damage from raw RAM frame by
frame (health lost, and what was left on a kill), drives the swing through the executor, the look-ahead and the critic,
and compares that damage with what every later step paid for it. With the monsters held it also compares the step's
**whole** pay, move against move. With the monsters free, and Link walking about while his shot flies, it holds the
swing's pay to the damage and names the other terms that turn a pair of moves round.

### 5.3 The damage count: two faults, fixed

- **A two-weapon kill was counted short.** The game leaves a monster's health as it was when a hit exceeds it. A wooden
  sword and the rod on a monster of health 2: the blade takes 1, the rod kills, health still reads 1 (P4).
  `observe_damage` and the frame log credited 1, where the rod alone gets 2. Now a kill counts all that was left.
- **A prediction was settled by monster, not by damage.** A magic shot that hits for 2 and whose fire was predicted to
  burn twice counted as landed after the shot alone (`Settlement::unlanded`), and the 2 units of fire were never taken
  back. Now each swing's shot and fire keep an account in units (`zelda::ledger::SwingAccount`), what was seen and what
  came, settled when both are over at the price of the step that fired.

Each had its failing test first (`crates/zelda/tests/swing_damage.rs`). A session counts so only when its task has the term
(`Session::set_count_by_damage`), and then **every** reader uses the repaired count, the Vire and Zol split test
included; other tasks keep today's count to the unit. `keep_fairy` reads the game's own kill count, so it knows when one
monster moves it by 2 (the blade kills and the rod takes all its health byte still holds): paid from a streak of 14
(the fairy falls), refused from 15 (it is jumped).

**The take-back is always scaled for the discount.** Rewards lose 1% per 8 frames, and a shot with its fire can take
about 180 frames to settle, by which time a plain take-back is worth only 80% of what was paid. A 5-unit prediction
that wholly missed would keep a whole unit, more than the wand's cost. So a settlement is multiplied by
0.99^(-frames/8) for the frames since the shot was fired, at most the 400 the look-ahead can see (1.65 times).

### 5.4 Where more damage is not what a good player would do

| Case | What the pay does | Why |
|---|---|---|
| Killing one monster (4) against hurting three (6) | pays the 6 | the owner's rule. The kill's worth comes through fewer hits taken. A kill bonus below one unit would only settle ties; left out, the lead's choice |
| Splitting three Vires with the rod (6) against killing one (4) | pays the 6 | the clearest disagreement: the best-paid swing killed fewer than another in 13 of 100 Vire moments (9.1) |
| A shot whose fire stands on its target | a burn within the blade's reach costs a blade hit | 5.5 |
| A hit taken for a better swing | the damage is paid whole, the hit charged separately | what half a heart is worth is below |
| Swinging through Patra's children to get past | W = 3 for the first four hits | today's bonus kept at its size (5.1) |
| A bomb against a swing | not compared: the bomb keeps today's pay | one bomb on one monster nets 0.50, a magic sword hit 0.25 |
| The beam against the magic shot | by the damage each lands; equal goes to the sword | the blocked next beam is not priced |
| A live bomb | today's rule stands: a swing on the bomb's target is held, and dropped if it spoils the blast | the owner's Dec 19 rule; the order is claimed only where no bomb is live |
| A two-weapon kill counting twice toward drops | not paid | the counting itself earns nothing; `keep_fairy` knows of it (5.3) |
| Zol by the wooden sword | 1 + 2 Gels = 3 units, against 2 for a clean kill | one hit's pay in all, only before the magic sword; accepted |

**What half a heart is worth.** Losing it costs 0.25, and at least 0.30 more in tasks that price hearts as `d3first`'s
do; losing the beams with it costs another 0.25.

| | Flat price only | With `d3first`'s heart price |
|---|---|---|
| Ordinary room (W 1) | 4 units, one magic sword hit | 8.8 units |
| Boss room (W 4) | 1 unit | 2.2 units |

In a boss room the term therefore favours trading. A magic sword hit made while losing half a heart nets +0.75 at the
flat price; today it nets +0.25, because the hit's pay is halved. With the wand's rod it nets +1.125. In S19 a plain sword
swing in a boss's room cost 0.085 of a half heart in its own 16 frames, the same with the wand 0.069: 0.1 to 0.2 units.

**No farming, Ganon included.** Apart from Vires, Zols and the room decay a monster pays its health once however it
dies. Ganon is the exception: his 15 units come back each time he turns brown.

- One cycle pays 1.00, 1.00, 1.00 and 0.75 for four magic sword hits, 3.75 in all, about what it pays today (4.00). (The
  review found the last of the four unpaid, 3.00 in all: the game fills his health again on the frame of the hit. It is
  counted now, so the sums below stand.) It takes at least 700 frames: 192 between the hits and about 510 brown.
- Discounted, a cycle is worth 3.36 at its first hit, and cycling for ever 5.7.
- Killing him ends the room with a success worth 10 to 20. In six won games (`ganon_end.py`) Link was out of the room
  640 to 646 frames after Ganon turned brown, so from there the kill is worth 4.4 to 8.9.
- Seen from a brown Ganon, one more cycle first adds 1.8 (3.36, 510 frames away) and delays the kill by 700 frames,
  which costs 2.6 to 5.2. **Stalling always loses, so no cap is needed.** The margin at the lowest success pay is 0.8.

### 5.5 The fire: three ways

**The owner's spoiling, one step later.** The book's fire burns a monster for 1 and flashes it; the fire stands 79
frames, so each burn closes the monster to the sword for the next two swings. Paid as plain damage, the wand's swing
ranks first at 32 to 40 pixels, where the sword does three times as much over the next 112 frames (section 9).

S8 judges the ways: 60 rows, a monster walking up to Link from 16 to 88 pixels away at three speeds, from both sides, a
sword swing every 16 frames after the first. A row is wrong when the swing the pay ranks first does less in the 112
frames. The tables row by row are `~/zelda/research/wand-study/fire-prices.md` (`fire_prices.py`).

| Way | Rows wrong | Damage lost by it | Worst row | Costs |
|---|---|---|---|---|
| A. A burn pays its unit, as first designed | 20 of 60 | 115 of 616 | 8 units | nothing |
| B. A burn pays what it adds to the sword's next swings: the look-ahead plays them with the fire and without | 2 | 4 | 2 | two more look-aheads of 112 frames a shot, and a guess at what Link does next, which nothing can settle |
| **C. A burn on a monster within the blade's reach costs a blade hit (1 - 4 units with the magic sword); any other pays its unit** | **4** | **6** | **2** | nothing: the look-ahead already places each burn, and each is settled as it lands |
| D. No sword and wand together where a burn would land in reach | 4 | 6 | 2 | the look-ahead before every decision, and the move lost where other monsters make it right |

| It starts at, half a pixel a frame | Sword first | Wand+sword, book | A ranks first | B | C and D |
|---|---|---|---|---|---|
| 16-24 | 16 | 18 | both | both | both |
| 32-40 | 12 | 4 | **both, wrong** | sword | sword |
| 48 | 8 | 4 or 7 by side | **both, wrong** | sword | sword |
| 56 | 8 | 7 | **both, wrong** | sword | **both, wrong by 1** |
| 64-88 | 4, 4, 0, 0 | 7, 7, 3, 3 | both | both | both |

**C is built,** as `reward.burn_in_reach`: what such a burn costs, in hits of the weapon Link would swing (1 for C, 0 for
way A; the rod's 2 units where the sword is blocked). It has no default: a task that names `swing_damage` without it is
refused.

**The reach is judged from where Link stood when the shot was made,** for the burns foreseen and those that land alike: a
swing is paid for what it does, not for where he walks afterwards. Judged as each burn landed, walking up to a monster
already burning would have cost him up to 3 units a burn, on a step that did nothing wrong.

It is the one place where the pay leaves the damage: 5.2's order holds for the damage less this price, and is tested at
0 and at 1. It asks only where the monster stands and not whether Link would have swung, so it is hard on a fire that
burns a monster he means to leave.

**S19 neither confirms nor refutes C.** From moments of real play with the book held, the swing each price picks, and what
it does in the next 112 frames with sword swings after it:

| Price of a burn in reach | Link stands (650 moments): damage, hearts lost, share of best picks | Link follows the monster (578) |
|---|---|---|
| 1 (A: pays its unit) | 6.78, 0.27, 76% | 7.55, 0.58, 66% |
| 1 - 4 (C) | 6.75, 0.28, 76% | 7.59, 0.54, 66% |
| 1 - 2 | 6.76, 0.27, 76% | 7.59, 0.55, 65% |
| C less A, standard error | damage -0.03 (0.03), hearts 0.00 (0.01) | damage +0.04 (0.04), **hearts -0.04 (0.01)** |

The two pick another swing in one moment of ten. In S8's scenes, where a monster walks straight at Link, they part; over
real play the damage is the same either way, and C loses slightly less health when Link follows. So C rests on S8 and
that small saving, and A would keep the pay equal to the damage without exception. It is one setting.

### 5.6 The trip to the item screen

**Decided: no price now.** The damage term should not carry it, and doesn't: a trip is a cost of where the B item stands,
not of the swing, and inside the term it would let a smaller hit outpay a larger one. If it is ever priced, it is a
term of its own (say `penalty-item-screen`, a price a frame), charged on the step that opens the screen for any B item,
bombs and candle too. That is asked when the 100% network trains.

**The figures for then.** No task sets `frame_penalty`, so frames cost only through the discount, 1% per 8 frames of all
that is still to come, and that leaves the screen's frames out on purpose. A trip of 126 frames would cost 15% of the
future by that rate: about 1.5 with a success of 10 ahead, 12 times the 0.125 the rod's 2 units pay. With the wand on
every swing, trips came to 16.7 frames a swing over 365 games (20.1 trips there and 19.2 back a game), so spread out
they weigh about 0.2 a swing at that rate: more than the rod is worth. So a price at the full rate would all but forbid
the wand, and none lets the network switch for a gain of 2 units.

## 6. Any%

### 6.1 This generation: nothing changes

The term is a task setting, `reward.swing_damage`, absent by default and then unwritten in the task's JSON, as
`split_one_side` is. The pinned hashes in `tests/test_inputs.py`, the critic's tests and the reward scorer over recorded
games are the proof: six whole games, 22,845 steps, are scored alike to the byte with r46-int's code and the branch's.

### 6.2 The next generation: three prices side by side

Decided: the range terms go (5.2), and with them the beam's double pay and `penalty-beam-unfired`: range is neither paid
nor pushed. Whether any% also takes the whole damage term is a separate decision. The three columns are:

- **Today:** `reward-beam-kill` 0.5 (a kill beyond 32 pixels), `reward-beam-timed` 0.1 (a shot at a monster lined up
  beyond 32 pixels, hit or miss), `reward-beam-distance` 0.05 (a hit beyond 48), a hit worth 0.50 instead of 0.25 when
  a beam leaves with the swing, and the 0.02 charge.
- **Without them:** a hit pays 0.25, near or far; everything else as today.
- **The damage term,** a full hit at 0.25 with any sword, for monsters healthy enough to take the whole hit.

Full hearts, split prices 0.6 and 2.0, no decay, no boss, far monsters lined up and beyond 48 pixels. Worked out from
the critic's code, not run.

| | One step | Today | Without them | Damage term |
|---|---|---|---|---|
| a | Near hit, the beam flying on | 0.50 | 0.25 | 0.250 |
| b | Far hit that doesn't kill | 0.65 | 0.25 | 0.250 |
| c | Far kill | 1.00 (1.15 clamped) | 0.25 | up to 0.250, by the health it had |
| d | Two monsters ahead, both hit near | 0.50 | 0.25 | 0.500 |
| e | Near hit and far kill in one swing | 1.00 (1.15 clamped) | 0.25 | up to 0.500 |
| f | Split, one hit near on each side | 1.00 | 0.50 | 0.484 |
| g | Split, two on each side | 1.00 | 0.50 | 0.984 |
| h | Split, one side near, far kill on the other | 1.65 | 0.50 | up to 0.484 |
| i | Split that only makes the far kill | 0.95 | 0.15 | up to 0.234 |
| j | Lined-up far shot that misses | +0.09 | -0.01 | -0.01 |
| k | Moving on with a far shot lined up | -0.02 | 0 | 0 |
| l | A bomb that hits one monster, for comparison | 0.50 | 0.50 | 0.50 |

**What dropping them puts right:**

- A far kill no longer pays twice a near hit (a, c), and a two-sided split beats a single far kill (c, f; today they
  tie).
- **The owner's price for a needless split works again** (c, i). Today the range terms and the clamp shrink its cost
  to 0.05 of 1.00; without them it pays 0.6 of the plain shot, as he set it.
- A shot that misses no longer pays (j).

**What only the damage term puts right:** without it the pay still counts swings and sides. Two monsters pay as one
(a, d), near and far together pay as either alone (e), two on each side pay as one on each (f, g), and a hit for 4
pays as a hit for 1.

**What to watch in both:**

- Round 38 added the range terms because the network walked up to monsters it could shoot. Now a shot and a hit after
  walking pay the same, and only the discount favours the shot: about 5% for a 40-frame walk, plus the hits he avoids.
  The bench keeps counting far kills and lined-up shots not fired.
- One bomb on one monster (l) now pays twice a beam that does the same, as it already does against a swing with no
  beam.

**In the code:** `beam_kill_reward`, `beam_timed_reward` and `beam_unfired_penalty` are task settings that take 0. The
distance term and the beam's double have none and need one, unwritten at today's value so that no pinned task changes.

### 6.3 Two faults to put right with it

Both change any%'s numbers, so neither is touched now. The patches are in `~/zelda/research/wand-study/`.

| Fault | What it does today | Patch |
|---|---|---|
| The beam's first frame (section 9) | a lined-up shot is projected one frame late: 261 of 10,997 lined-up decisions in 20 games judged differently, 144 of 8,796 `penalty-beam-unfired` | `beam-first-frame.patch` |
| A monster that leaves by itself | its slot empties, takes another monster or starts over with less health, with no weapon near it, and the step is paid `reward-hit` or a child's share, whatever the step. Seldom: 3 of 22,845 steps of six recorded games (a `MOVE` paid 0.25 on a Zora's screen, one paid 0.20 beside a Vire). A ringleader's followers (section 10) are paid so too | `leaves-by-itself.patch` |

### 6.4 What the room's decay takes

The decay counts swings that hit, not health: nine at full pay, then each half the one before. PreFacts' 150 recorded any%
games, a hit at 0.25 with any sword, the decay as it was before Patra's and the worms' rule (5.1):

| Room, monster | Swings that hit, a game | Paid under half | Mean pay, of the full |
|---|---|---|---|
| 9x52 and 9x16, Patra herself | 3 | 96%, 98% | 0.02 of 0.23 |
| 7x1b, Blue Goriyas | 22 | 69% | 0.09 of 0.34 |
| 5x05, Blue Darknuts | 16 | 65% | 0.10 of 0.26 |
| 4x32, Like-Likes | 14 | 55% | 0.13 of 0.28 |
| 7x49, Blue Goriyas | 14 | 54% | 0.12 of 0.27 |
| 5x66, Gibdos | 16 | 35% | 0.17 of 0.26 |
| 2x3e, Moldorm | 12 | 21% | 0.41 of 0.53 |
| 8x5e, 8x3e, 9x14, with the magic sword | 7 to 11 | 1 to 10% | nearly all |

Digdogger's small ones, Manhandla's hands and Gleeok's heads count as bosses and never decayed. In the ordinary rooms the
same thing happens today: the count is the same.

**The decay by health** (`reward.decay_beyond_health`, in the 100% tasks alone; `env::fight`). What the decay is for is monsters that
come back. With the setting it counts the health Link's weapons took in the room, by whatever weapon, and leaves the pay
whole until that is all its monsters came in with. From there it is a half, and half of that again for every further hit
of the sword he holds. So a finite fight is paid whole, however weak the sword.

- **What a room came in with** is the health of the first monster in each of its object slots, over the whole episode. One
  that comes back in its slot adds nothing: a Leever, a Zora, a Moblin from the edge, a room left and entered again. What
  splits off a Vire or a Zol adds its own health as it appears, or its hits would use up what the others came in with.
- **It covers every combat reward of the room,** as the count of hits does, so a task may take it with or without
  `swing_damage`. Parries take no health; they decay on their own count then.
- **The order of 5.1 holds:** the decay is read before the move, so it is the same for all 24.
- **What a returning crowd is worth,** played with the magic sword until four or five waves were dead:

| Screen | Came in with | Taken in all | Paid | Beyond the first wave |
|---|---|---|---|---|
| 0x38, a Zora's lake | 9 | 36 | 12.2 | 3.2 |
| 0x34, Leevers | 16 | 64 | 20.0 | 4.0 |
| 0x28, Peahats | 14 | 44 | 17.4 | 3.4 |
| 0x3d, Moblins | 12 | 48 | 15.7 | 3.7 |
| 0x44, Octoroks | 6 | 24 | 9.1 | 3.1 |

  In units of health; a hit of that sword takes 4, so all that comes back is worth one hit at most there. A swing that
  starts just short of the budget is paid whole, so a wand swing through several monsters can go further over, once.

- **Measured (Dec 26).** Over 10,000 rows of 8 to 10 swings at monsters set alive again between them, 6 rows are paid otherwise
  than what was taken, by 0.6 units at the most; with the old decay it is 9 of the same rows, so it is the monsters brought
  back under a shot in flight, not the decay. Over 150 of 2.0.6.1's games the pay by damage with this decay changes 95,224 of 575,567 steps
  (16.5%); 7x1b gains most, 3.8 a game, then 4x13 3.5 and 5x05 2.4.
- **Trial T6 (Dec 26):** any%'s Goriyas, all with the wooden sword, trained on from one network by damage with this decay and on
  the settled pay, two seeds. Hits a visit, damage less settled, summed over 18 doors: +0.48 ± 0.09 and +0.28 ± 0.09; time turned round between
  the seeds. Any% stays on the settled pay, and the 100% tasks pay by damage only from the magic rod on
  (`reward.swing_damage_with_rod`), where he has sword, wand and split to choose from.
- **Trial T7 (Dec 26):** 100%'s Goriyas of Level 7 with the magic sword and the rod, the same two pays, two seeds. Wins and hits level (+0.12 ± 0.07
  hits in both), but by damage +228 ± 13 and +282 ± 12 frames slower over the 14 doors, with two to three bombs thrown at 7x49 instead of one.
  So the 100% tasks are on the settled pay too and no task pays by damage; the wand is swung all the same (docs/decisions.md).

## 7. Decided (the owner and the lead, Dec 25)

1. **The unit is 0.0625 with the magic sword,** and a full hit pays 0.25 with any (5.1; the lead, after PreFacts' 150 games).
2. **The range terms go,** the owner's decision, with the beam's double pay and `penalty-beam-unfired` (6.2).
3. **W is 4 in boss rooms,** Patra once her children are gone, with what half a heart is worth stated (5.4).
4. **WAND and WAND SPLIT are offered exactly while the sword is blocked,** and no sword form then; never otherwise. 16
   of the 96 rooms have Bubbles.
5. **The wand forms are offered when the item screen can open,** like every other B item, so a bomb doesn't lose the
   wand for good. The pay can't see the trips: with the wand on every swing they come to 16.7 frames a swing (9.1).
6. **Dodongo counts 4,** what the blade deals.
7. **A kill that counts twice toward drops earns nothing for it;** `keep_fairy` reads the right count (5.3).
8. **The fire costs a blade hit within the blade's reach** (C of 5.5). A task that names `swing_damage` must name the
   price too.
9. **The item screen has no price now,** in the term or beside it (5.6).
10. **A heart dropped by a monster the swing kills may turn two swings round** (section 10): the one named exception, as
    it is luck of the drop.
11. **A monster that leaves by itself pays nothing,** on any step of a task with the term. Any% keeps paying it until its
    next generation (6.3).

**Open:** whether the fire keeps price C, which S19 leaves to choice (5.5); and when the 100% network trains, whether the
item screen gets a price, asked for all B items at once.

## 8. Stages 2 and 3

- **Stage 2** builds on `split_swing.rs`. `crates/zelda/tests/wand_swing.rs` holds the maps and scenes: one assert per
  rule in the suite, the full runs behind `--ignored`. `crates/pool/examples/wand_play.rs` plays S19 from recorded
  games. `~/zelda/research/wand-study/run.sh` remakes every table there.
- **Stage 3** is the pay in code: `crates/env/src/swing_pay.rs` (the term), `zelda::ledger` (the accounts), `reward.swing_damage`
  and `reward.burn_in_reach` (the settings), `Session::swing_wand` (a wand swing through the executor, no action naming
  it yet). `crates/env/tests/swing_damage.rs` is 5.2's test: the worked scenes of 3.2, random scenes held still and free,
  swings in a row, a boss's room, Patra's crossed and a stunned Dodongo; samples in the suite, the long runs of section
  10 behind `--ignored`.
- **Before a warm-started network trains on this pay, its value head is refitted.** A beam falls from up to 1.0 to
  0.25, so the old head expects several times what it will get, and a policy update made on that error would push the
  beam away. The value head trains alone on the new pay first, the policy held.

## 9. What stage 2 found: maps and scenes (S1 to S18)

All of it is `crates/zelda/tests/wand_swing.rs`; the tables are in `~/zelda/research/wand-study/` (`scenes.md` sums them up).
Each run was played on the emulator and compared drop by drop with the arithmetic of the disassembly.

| Measured | Runs | Differ from the arithmetic |
|---|---|---|
| S1, full-width monster: every pixel, facing, frame, turn frame and turn direction | 891,648 offsets, 13.4 million frames | 0 |
| S1, half-width: Gels held in place; Patra's children where they fly | 20,736 offsets; 835 hits | 0 |
| S2, scenes on four sides | 72,000 | 0 |
| S3, eight monsters at once, a small set | 288 | 0 |
| S4 health and overkill; S5 flash left over; S6 near and far | 198; 1,632; 1,296 | 0 |
| S10 off the grid; S15 held by a Like-Like | 156; 3,468 | 0 |
| S12, S13: places all over the game (doorways, walls, ladders, caves, cellars) | 11,288 swings | 0 between the weapons |
| S18, 28 types that can be held in place | 816 | 0 |

**What contradicted what we believed:**

- **A beam starts 3 pixels farther out than the magic shot, one frame ahead of our model.** The sword's slot is updated
  before the shot's, so a beam already moves on the frame it is made. `zelda::beams` puts it 16 pixels ahead on that
  frame; it is 19. Any%'s projection of a lined-up shot is one frame late. It is left as it is: any% is frozen here.
- **The flash can undo the spoiling.** Facing up, a monster whose flash timer reads 3 to 6 as Link swings takes both
  weapons, 6. At 7 or 8 the sword does nothing and the wand still lands 4 or 2.
- **A two-weapon kill really does move the drops** (S17). At a streak of 14 it brings the 16th-kill fairy at once; at 15
  it jumps past it and the fairy is lost. At 8 it brings the forced drop two kills early.
- **Gleeok's cut-off heads count kills faster with the rod.** Once a flying head's health is used up, one swing counts 5
  kills with the sword, 9 with the rod and 14 with both.
- **A swing spoils a bomb only late in the fuse** when the monster stays put (S9, swings every 4 frames from 14 on: those
  pressed on 38 and 42 of 48). Earlier, its flash is over before the 24 blast frames are. In play a hit monster is also
  shoved out, which this doesn't show.
- **Both weapons can cost a lag frame** in a busy room (12 of 11,288 swings). Nothing moves on it. Round Patra lag frames
  are common with any swing, so a swing must be timed by the game's own clock, as the split already is.

**What held:** the third side; the spoiled strip; the Like-Like at Link's own place (6 facing left or right, 2 facing up or
down); the rod never tested on Wizzrobes; a Bubble's block keeping A out and not B; an arrow in flight keeping the rod
out; both weapons picking up drops alike; no swing longer than the sword's.

**The owner's split cases, healthy monsters, magic sword** (damage of the best direction):

| Monsters (left, right, above) | Placed | Sword | Sword split | Wand+sword | Wand+sword split |
|---|---|---|---|---|---|
| 2, 2, 0 | clean | 8 | 16 | 12 | **24** |
| 2, 2, 1 | clean | 8 | 16 | 12 | **24** |
| 2, 1, 0 | clean | 8 | 12 | 12 | **18** |
| 2, 0, 0 | clean | 8 | 8 | **12** | 12 |
| 2, 2, 0 | close and a little higher | **16** | 16 | 8 | 12 |
| 2, 1, 0 | close and a little higher | **12** | 12 | 6 | 10 |

Over all the scenes, adding the wand to the same plain swing did more in 57%, the same in 32% and less in 11%. With monsters
of 4 health or less the sword alone is always the best-paid swing, as it should be: there is nothing left for the rod.

**The fire's lock-out, held monsters** (S8; one walks up to Link at half a pixel a frame, a sword swing every 16 frames,
damage over 112 frames):

| It starts at | Sword first | Wand+sword, no book | Wand+sword, book |
|---|---|---|---|
| 16-24 pixels | 16 | 18 | 18 (the shot flies past, no fire near) |
| 32-40 | 12 | 10 | **4** |
| 48-56 | 8 | 10 | 7 |
| 64-72 | 4 | 6 | 7 |
| 80-88 | 0 | 2 | 3 |

At 32 to 40 pixels the pay as designed ranks the wand's swing at 3.5 units and the sword's at 0, a miss, while over the
next two seconds the sword does three times as much. This is the spoiling the review described, at its worst.

5.5 has what is done about it.

**Not covered, on purpose:** the second quest; the arrow, boomerang, candle and bomb as moves to compare (they keep
their pay); whether a network can see the wind-up's box from its inputs, which belongs to the observation work.

**Evidence.** `~/zelda/research/wand-study/`: P2 `probe2.py`, P3 `probe3.py` (its Zol rows pinned a trap and are void;
P4 has the Zol), P4 `probe4.py`, each with its output in the `.txt` beside it. `probe1.py` is their lab: monsters
pinned, the clock on, health, flash and kit written to RAM.

### 9.1 S19: moving monsters, nothing pinned

2,876 moments of 612 recorded games, 595 more with the sword blocked, all 24 moves from each, the magic sword and rod
given; the trips counted over 365 games. The tables are in `~/zelda/research/wand-study/s19.md` (`summarize.py`).

**Which swing pays most** (book held, damage less the wand's half unit and the turn's quarter, each form in its best
direction, moments with something in reach):

| Best on average | Monsters |
|---|---|
| Wand+sword | Gel, Goriya, Lanmola, Leever, Like-Like, Moblin, Patra, Peahat, Pols Voice, Wallmaster, Zol |
| Sword | Dodongo, Gleeok, Manhandla, Octorok, Wizzrobe |
| Sword split | Ganon (8 moments) |
| Within two standard errors, 0.3 of a unit or less | Aquamentus, Darknut, small Digdogger, Gibdo, Keese, Lynel, Tektite, Vire, Zora |

| Question | Answer |
|---|---|
| The wand added to the same plain swing (4,311 that hit) | more damage in 60%, the same in 31%, less in 9%. Less most often on Manhandla (59%), Lynel (34%), Leever (22%) and Gleeok (19%) |
| By the way Link faces: less, more | up 16%, 47%; down 2%, 66%; left 8%, 64%; right 11%, 59%. Up is the worst way in play too, but the shot and the fire make up for the wind-up more often than not |
| Shots foreseen against landed, units a shot | beam 2.42 and 2.40; magic shot 1.67 and 1.64; with its fire 2.60 and 2.46. Nothing landed of what was foreseen: 1%, 2%, 4% |
| Frames until a shot is settled: median, 90%, longest | beam 31, 46, 193; magic shot 35, 56, 240; with its fire 111, 135, 240 |
| Damage over 112 frames, sword swings after the first: sword, wand+sword, wand+sword with the book | Link stands 5.44, 5.70, 6.11; Link follows 7.22, 7.44, 7.48 |
| Swings the pay ranks above the sword's that do less over those frames | without the book 7%; with it 8% standing, 12% following |
| The best-paid swing kills fewer than another would | Vire 13%, Goriya 12%, Like-Like 11%, Wizzrobe 8%, the rest 7% or less |
| The split's turn waiting for the blade, where the wind-up hit (1,209) | right as it is: 3.003 units, 2.981 turning at once |
| The sword blocked: the wand alone | lands something in 68% of 595 moments, 2.11 units on average |
| Trips to the item screen, the wand on every swing, levels 6 to 9 | 20.1 there and 19.2 back a game over 297 swings: 16.7 frames a swing |

**Fewer than the 100 moments asked for:** Gohma 44, small Digdogger 73, Ganon 87, Patra 91, Lynel, Pols Voice and
Wizzrobe 98. The nine families within two standard errors were left at 100: either choice is within 0.3 of a unit of
the other.

## 10. What the pay's tests hold

Every swing below is pressed by the executor, credited by the look-ahead, followed by the ledger and paid by the critic
until its shot and fire are over; what it took is counted from the frames' memory by the test's own code.

| Run | Swings | Paid other than what they took | Pairs that differ in damage | Turned round by another term |
|---|---|---|---|---|
| 3,000 random scenes, monsters held, a burn at its unit | 72,000 | **0** | 315,225 | 309, all by a dropped heart that fell on Link |
| The same, a burn in reach at a blade hit | 72,000 | **0** | 314,747 | 351, the same way |
| 3,000 random scenes, monsters free, Link walking about | 72,000 | **0** | 333,955 | 33,152 |
| 10,000 rows of 3 to 5 swings, 0 to 2 steps apart, shots and fires still out | 40,000 | **0** | - | - |

The suite plays 250, 250, 150 and 200 of them. A sweep checks the count alone, in every room the repo has a start state
of (`crates/zelda/tests/swing_damage.rs`), whole in the suite: 783 fights, 24 decisions each, the monsters as the game
plays them. 43 types were hit, Gleeok, Patra, Manhandla and Aquamentus among them, and the units counted are the units
lost in **every** fight.

- **The swing's own pay never turned a pair.** With the monsters held the whole pay follows the damage but for the
  dropped heart, about 1 pair in 1,020: the kill's drop lands on Link and `reward-gained-health` (up to 0.75) outweighs 2
  units. That is luck of the drop, not of the swing. Without the health picked up, no pair turns.
- **With the monsters free the other terms do turn pairs,** as they should: a heart lost to a blow 25,529, a shot parried
  5,748, a door opened 785, a death 579, a heart gained 483, several together 28. A swing that takes more and costs Link
  a heart is still paid less in all.
- **Two each side and one above takes 28, not 26,** once the monsters may move: the swing shoves one 64 pixels and the
  magic shot catches it as its flash ends. One each side takes the wand's split 6, not 4, the same way.

**Faults these tests and the review found, all fixed, each with a test that failed first:**

| Fault | What it did |
|---|---|
| A shot made point-blank ends on the frame it is made | a hit by no weapon, nobody's |
| The hit that turns Ganon brown | unpaid, and charged as a miss: 3.00 a cycle instead of 3.75 |
| A magic shot over a beam still flying | its hits went to the beam's swing |
| A fire lit in a slot another fire had just left | its burns were nobody's |
| An older fire standing on the monster a new swing hits | it took 1 of that hit, and the older swing was charged for a burn in reach; on Aquamentus, whom fire can't hurt, too |
| A worm's tail, which dies for the segment that was hit | the tail's health was counted, not the segment's |
| Gleeok's heads hit after the swing's step | could be booked to a magic shot, which can't hurt them |
| A shot's unforeseen hit on a live bomb's target | paid at once instead of held for the blast |
| A burn in reach | judged from where Link had walked to, not from where he fired |
| A shot's kill nobody foresaw | paid though it threw the fairy away (`keep_fairy`) |
| Patra's children foreseen and not hit | used up the four that pay 3 |
| An arrow in the rod's slot | the sword's swing was charged for a wand that never swung |
| Evaluation, which looks ahead for bombs alone | kept no account of a shot, so it paid other than training |
| A monster that leaves by itself | paid as another weapon's hit on every step but a swing's |
| A ringleader's followers: in three rooms of the first quest (2:$5E, 6:$78, 7:$6A) the monster in slot 1 takes the others with it, 19 frames after its own death | their health was booked to whatever swing was out just then |
| A Like-Like that holds Link moves him inside the frame | the rod's box missed by a pixel at both of the frame's ends: a hit by no weapon, one in 783 fights |
| Several weapons near a monster on one frame | one that passed within a pixel or two was credited with a share: 15 of 10,000 rows of swings. The weapons that landed are now those whose damages add up to the loss |
| A beam that spreads after its hit | taken for a flying shot, though it hits nothing |

**Not covered:** the pay in a real training run; the wand's swings on offer in the mask, which wait for the action's
design; a swing in a cave through the executor (no cave has a monster; the rule is tested on a built state).
