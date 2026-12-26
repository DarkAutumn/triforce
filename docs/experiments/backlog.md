# Experiment backlog

The long-term plan: what the project is trying to do now, the experiments queued for it, and what was found but not
acted on. The short-term list is the lead's todo. Everything before Nov 21, 2026 (rounds 1-35: the whole game on
`d2first`, the first `d3first`, 2.0.0.3) is in `backlog.old.md`, kept as it stood; an item carried over from it is
named below with its place there.

## The program (the owner, Nov 21): the corrected d3 route, played by one network

**The goal since Dec 18 (the owner): an uncheated win under 30:00 ("Our new and final goal is under 30 minutes for an
uncheated win"; 108,177 frames; AGENTS.md "Goal").** It replaced the first north star, kept here as it stood:
**The north star (the owner, Nov 27): "37 minutes or less from the time link is controllable to the time the game
completes standing next to zelda."** From the first frame Link can be controlled to the frame he stands beside
Zelda: 37 minutes = 133,419 frames (60.0988 frames a second). Every experiment reports what it does to a finished
run's time beside its success rate. (The first golden path, 2.0.0.0: 153,308 frames from power on, 42.5 minutes.)

**The end goal:** beat the game on the d3 route with a single neural network. A handful is acceptable and is likely
where the project starts and may end; one is still what to try for. "You should consider this a reset of
expectations": the merged models are not gated on matching today's specialists segment by segment (they are still
compared with them).

**The target, and the only stopping point (the owner, Nov 22):** **one run in 10,000 tries that completes the game
without restarting**, one network, the corrected route. A golden path does not count ("No, it doesn't count"); it
is wanted first all the same, to watch (one network won one on the corrected route on Nov 22:
`corpus/replays/golden-d3first-single-network.tfreplay`). The lead does not stop short of that target unless the
owner says so.

**Stronger combat is the goal, and it must look it:** "your goal should be stronger combat. it's ok if combat is
weaker compared to the old model, but the gameplay should be 'fun' to watch, and look like skilled combat, not just
completing a run because it accidentally got lucky." Hits taken a room visit is the number that says it.

**`d2first` is out of this program:** "Once d3 is completely, completely done, I MAY want a single (separate) model
that does d2 first. The d3 first winning model shouldn't be trained on d2 routes." It stays as it is, 34 networks.

**Contact features are allowed** (monsters' and shots' paths extended a few frames by arithmetic on the current
state, no emulator step): "This is fine, hopefully you do this with projectiles too."

**It is an experiment, in many rounds, not one attempt.** The owner: "You may change the observation drastically,
you may try multiple neural network architectures, you could try many different techniques (lstm, rnn, graph
networks, etc), or not try those things if you don't think they would help. You have full access to the game's ram,
you could normalize some of the data with embeddings or small calculations so the model doesn't have to. [...] This
is going to be multiple rounds of experiments, this is NOT a single round. Plan accordingly."

**What counts as one model:** one shared body with several heads, the head chosen by a deterministic rule (the
route step), is one model. No learned head selector ("overkill").

**The scale to think in:** the world-record holder has 252 completions in 13,135 attempts (1.9%, resets included).
That is the order of magnitude for a golden path, and for the later goal of beating Ganon from the start in one
unsegmented run.

**The route** is corrected (below) and replaces `d3first` under the same name. Both changes need retraining, so
they are done together, in whatever order works.

**Standing rules that still hold** (AGENTS.md): clips on only; no potions, no CONTINUE; the planner (the emulator's
look-ahead at play) is reported beside, never the result; look-ahead in training is fine, never at inference; no
route hands items over; a required wall with no bomb in hand is still given one and counted ("cheated bombs are
fine (for now) to make up the shortfall... but only as a way to progress going to rooms"); bombs are never bought:
drops only; things answerable by playing the game are found in the emulator and its RAM, not asked.

## Track R: the corrected d3 route

The owner's order: Dungeons 3, 4, 1, the heart at 0x2c, the bomb-wall rupees at 0x2d, Dungeon 2, the 100 rupees at
0x0f, Dungeon 5, the recorder to Level 4's screen, the raft south to 0x55, **the wrong warp out of 0x55** to the
meat under the Armos (0x34), the arrows (0x44), Dungeon 7 (wood sword, 9 containers), the world wrap at 0x60, the
hearts at 0x5f and 0x2f, **the wrong warp out of 0x3f** into the graveyard, the magic sword (12 containers),
Dungeons 6, 8, 9. Kept although speedruns skip them: 0x47's heart and the red ring. No blue candle (the red one
from Dungeon 7).

What the Nov 21 investigation found (reports kept by the lead; the facts go into the route's documents as it is
built):

- Both wrong warps are one mechanism, read from the disassembly and reproduced in the emulator with controller
  input: a whirlwind carries Link over the dock's trigger spot, the dock starts a raft ride north
  (`asm:Dock_Update` checks only his position), and the game scrolls up instead of east from the whirlwind's
  stand-in room (`Whirlwind_PrevRoomIds`): Link lands one row above the stand-in room of the level the whirlwind was
  heading for. 0x34 is Level 4's; the graveyard's 0x31 is Level 7's.
- The destination depends on the whirlwind index each play steps. From the route as reconstructed (two plays facing
  down out of Level 5 to reach 0x45): at 0x55 "north, a one-frame turn west, play again" lands at 0x34 and "north
  twice" lands at 0x26; at 0x3f two plays north land in 0x31 and one lands on the start screen. The owner's memory
  of the counts may be of another index: settle it by search in the emulator, not by asking.
- Tolerances: Link's Y in the water must be exact; any X west of the dock works (the owner clips right beside the
  dock at 0x3f); the second play has a 50-64 frame window; every miss leaves him alive at a recoverable screen.
- Hearts 7 / 8 / 9 at Levels 2 / 5 / 7 (today 10 / 7 / 11); keys never cheated; rupees 10 + 30 + 100 against the
  meat (60) and the arrows (80), with 0x3d's 30 as the only cushion; bombs 26 walls plus Manhandla and Dodongo
  against 28 from fixed pickups.
- Of 891 start states 483 are unchanged, 72 differ in an exit or the index, 249 hold other hearts or items, 9
  depend on the 0x3f landing, 78 go; about 300 are rebuilt, all between 0x2d's cave and the magic sword.

- [x] **Recorder plays for the whole route, found by search** (2.0.0.5; round36.md "The recorder chain"): out of
  Level 5 two facing S; 0x55 N, a one-frame turn W, play; 0x3f N twice; out of Level 6 turn up, then two; out of
  Level 8 one S. The owner's counts fit no index history of this order.
- [x] **Engine** (2.0.0.5; "How the warps are played"): the dock warp is a macro the engine plays from the dock
  step (MOVE S, CLIP N, RECORDER), with a sword strike S from the dock at a monster below and a wait while a shot
  flies; a wrong landing ends the run `dock-warp-missed`.
- [x] **Route data, states, audit, tests, documents** (2.0.0.5): 292 steps, steps 90-216 rebuilt on three chains,
  861 states audited clean, `docs/routes/d3first.md` and `d3first-walks-c.md`.
- [x] **Baseline** (2.0.0.5; round36.md "The baseline", "The golden race"): every segment 1000 runs (300 where
  marked), the route from the start, a golden race from power on that won three of three (411 runs).
- [x] Decided by the lead: 0x3d's 30 rupees taken; 0x2d to Level 2 by 0x3d, 0x4d, 0x4c; the turn at Level 6's
  exit stands (the search found none without it); 7:0x1b stays a crossing.

What the baseline leaves open, in the order it costs the route (runs lost per 1000 entering the room; nothing has
been retrained on the corrected order):

- [x] **The leg from Level 7 to Level 6, 22.4%** (2.0.0.11: `ow-lynel@d3first` `r38rw-lynel`, 98.7% of 1000):
  ow-lynel at 0x50 (644: leaves N into 0x40, its `d2first` way, and bounces between 0x40 and 0x50) and 0x60 (320:
  back E instead of the wrap W).
- [x] **Out of Level 6 to Level 8, 32.0%** (2.0.0.12: ow-lynel's `late.d3first` run `r38d-lynel-late-s1`, 33.3 ->
  100.0% of 1000): ow-lynel at 0x22 (680) walked back into Level 6 instead of turning up and playing.
- [ ] **Dungeon 7 at 9 containers and 2 bombs, 13.1%:** goriya at 7:0x1b (689, against 149 at 11 with the bag),
  7:0x1a 116, 7:0x19 70; boss-digdogger 7:0x1c 161.
- [ ] **The leg from Level 5 to Level 7, 78.9%** after the dock change (0x55 still loses 85, 58 of them rafted
  back to the bounce limit).
- [ ] **ow-leever at 0x0b's whirlwind out of Level 5** (86: two plays facing S now; 62 runs bounce between 0x0b and
  0x1b).
- [ ] **The whirlwinds at 0x0b and 0x22 played by the engine as the docks are** DECIDED (the owner, Nov 23): yes,
  in the fresh generation, as fixed button sequences masked by Link's position only; the network chooses the moment
  and does its own dodging; the dock warp loses its two monster give-ways then (below, "The fresh generation").
- [ ] **Cheated wall bombs, 0.76 a run in Dungeon 7** (7:0x1a 0.75), the largest count on a dungeon the reorder
  changed (`d1`'s 1.00 at 1:0x53 is in a segment it did not change).
- [x] **Bombs as a weapon only in dungeon rooms the route must clear** (landed 2.0.0.6, round37.md "The owner's
  bomb rules": weapon bombs in crossings 1.94 a run to 0, cheated wall bombs 0.66 to 0.30) (the owner, Nov 22: "The agent wastes bombs
  in rooms I wish it didn't. For example d3 0x69. In dungeons, link should only use bombs in rooms it somehow needs
  to clear. [...] it's fine to use bombs in 0x59 because we have to clear the room to open the south door, in 0x69
  it needs to slide past the darknuts to get the raft, then out of the room (I use sword-hit an enemy to make them
  pass-through in this room, not kills with bombs)."). Today the rule is by family (`items: {bombs: free | required
  | tenth | never}`) and the route's `bomb_reserve`; the owner's rule is by room: BOMB as a weapon is offered in a
  dungeon room only while the step's objective is to clear it (a shutter the monsters hold, a treasure or block
  that appears on the clear, a boss), and at a wall the route leaves through; nowhere else in a dungeon. To build
  on branch `r37-rules` (no training is interrupted for it); it also saves bombs for the walls that are
  cheated today. The rooms where the golden replay's network threw bombs that this rule forbids: scouted Nov 22,
  the list is in round37.md "Bombs thrown where the route needs no clear".
- [x] **Rooms where the owner forbids bombs but for the wall** (landed 2.0.0.6: `wall_only`, 3:0x5b the first) (Nov 22: "some rooms I want to explicitly say 'don't
  use bombs in this room just because the owner says so' [...] 0x5b is a great example, the point of fighting the
  darknuts in that room is to get the bomb drop, wasting the bombs to kill them is not the right play. BUT link
  still needs to bomb the wall to get through there. So no bombs except the 1 to blow up the wall."): a step mode
  in routes.yaml; 3:0x5b is the first, more will come from the owner's watching.
- [x] **The floor for fighting a room for its bombs is the bag** (landed 2.0.0.6: `treasure_below: 8`;
  7:0x1b is a fight under either floor, runs arrive with 0.21 bombs: 12.6% against 12.7%) (the owner, Nov 22, a blanket rule): the route
  fights a room for its bomb treasure while Link holds 7 or fewer (it was 5 at 8:0x3f, 2 at 7:0x1b on `d3first`,
  the last pass of 3:0x5b by its own rule). **7:0x1b's six Blue Goriyas** are then a wood-sword fight again whenever
  the bag is not full (round 34 had made it a crossing because the fight killed half the runs). The owner: "that's
  tough. I want you to measure the impact, and you have the ability to skip that fight for bombs if it kills too
  many runs [...] Speedrunners skip that fight, but speedrunners are better at 'forcing' bombs than our model [...]
  Feel free to decide this room either way, but I want you to try to improve the model's combat before calling it
  'skip'." So: measured both ways with the rules; combat first (the contact inputs with Goriyas and their
  boomerangs, the threat lane below, the hit head); the lead then decides, tells the owner with the numbers, and a
  skip is recorded as an option to revisit if too many bombs are cheated later.
- **Over all three: the 10th kill's bomb is always allowed and encouraged** (the owner, Nov 22: "we must ALWAYS
  allow bombs and deeply encourage them if we are on the 10th kill force drop, no matter the room or enemies, that
  remains true"): the forced drop of four is the route's bomb supply.
- **`d2first` gets the same bomb rules later** (the owner: "d2-first is also in-scope for bomb rules for when we go
  back and work on that single-model. Don't waste time on d2 first until we've completed this work on d3-first,
  entirely."): the rules are route-level switches, off for `d2first` until then.
- [x] **Two route changes from the owner's watching (Nov 22)** (done: 2:0x5e crossed, landed with 2.0.0.6;
  0:0x2d's cave dropped in 2.0.0.7, round38.md "0x2d dropped"): "Drop the fight with the
  goriyas in d2 0x5e, that's only for d2 first. (It's high bomb chances on start of a d2 run, but needless
  heart/time wasting in the d3 first route). Overworld: drop the bomb for rupees in 0xd2, keep the armos rupees in
  3d (losing too many hearts in that d2 fight, and it's redundant with 0x3d)... we may have to cheat rupees more,
  but that 1 30 secret + the 100 secret + drops is the intended route." So on `d3first` 2:0x5e is crossed, and the
  bomb-wall cave of 0:0x2d (the owner confirmed: "0x2d is indeed what I meant") is left out; the purse is then
  10 + 30 + 100 and drops against the meat and the arrows, with the shortfall cheated and counted.
- **An input to try, the owner's idea (Nov 22): a shooter's threat lane.** "maybe a projectile-using enemy with no
  current projectile always has a 'danger zone' in front of them unless their projectile is in air... at which
  point we use that projectile." And: "only maybe 3 tiles (ish, you measure) in front of the enemies with
  projectiles. IE there's no reason to be scared of the tile in front of an octorok all the way across the screen
  [...] Perhaps based on the speed of the projectile." Per shooter that can fire, along its facing: the frames a
  shot fired now would take to reach Link at that shot's speed, cut off where he could still leave the lane, and
  for his five motions whether he walks into or out of it; off while its shot flies (the shot's own contact inputs
  carry the danger then). Schema 6's `in_line` is the bare form; to be ranked on the hit bench (hits by shots fired
  after the decision as their own slice) and carried into an arm if it helps.
- [x] **A Bubble's touch is not penalised** (done Nov 22, round38.md "A Bubble's touch": 1.4 touches a visit
  to its rooms, about 0.075 hearts and 90 frames a touch; `penalty-sword-blocked` 0.05; counted beside hits) (the owner, Nov 22: "link does get hit by the blue bubble often, does
  he get penalized for that directly?"): it does no damage, so neither the health penalty, the yardstick's hits nor
  the hit head's labels see it. Branch `r38-bubble`: what a touch costs, a penalty a touch, touches counted where
  hits are.
- [x] **A room's bombs left on the floor** (landed 2.0.0.6: the objective re-read the floor live; fixed with a
  test of the owner's case) (the owner, Nov 22, 8:0x3f: a drop lifted Link from 2 to 6 and he
  ignored the room's bombs): the objective and the shaping must want bombs on the floor whenever he holds fewer
  than 8, and the decision to fight a room for its bombs holds for the visit. On branch `r37-rules`.
- [ ] **Aimless walking** (the owner, Nov 22: "the opening room link walks back and forth a while before grabbing
  the sword. In 0x4c [Dungeon 8] in the golden replay, he walks back and forth after the bombed wall is opened
  before going north. While these aren't run killers or anything, they are unaesthetic to watch [...] you could
  create an 'aimless walk' score, where there are no enemies and all link has to do is go to the cave, door,
  heart, triforce, etc (and isn't being actively pushed to an item... walking towards a heart that disappears
  shouldn't count). Some amount of missed steps is totally fine"). **The score is built and measured** (round38.md
  "Aimless walking": `aimless_frames` and its companions in every chain room record, visit, rollout, bench and
  room-stats; `penalty-aimless`, default off). Both rooms are confident loops that only sampling breaks (golden
  replay: 457 and 1,282 aimless frames; today's medians 493 and 3,723 a visit, 0x4c 7% stuck). Act mode alone:
  `relax:4` trims the opening about 14%, nothing helps 0x4c. Next: the first training experiment written there
  (`ow-start` and `pols-voice` fine-tuned with `penalty-aimless` 0.002 and 0.005 a frame against 0); below combat
  (the owner). **The owner's two causes to test first (Nov 22):** 0:0x77: "it gets confused if it has the sword or
  not. The route walks north first, then east, and it gets confused because we walk west out of the cave in the
  earlier training. I wonder if we train a fresh 0x77 model to learn from going north, east, in cave, due south,
  west"; clarified: "I suspect it was trained moving North, then West, then grab sword, then walk east then North.
  A fresh training run of 'North, west, sword, south, west' would avoid the back and forth confusion of the
  model"; 8:0x4c: "the runs used to get the key which would require walking left away from the bombed hole, but now
  we bypass the key even though it's still in the room. A byproduct of earlier training maybe?"
- [ ] **Beams at range, not melee** (the owner, Nov 22: "The current golden run [...] doesn't value ranged kills with
  beams enough. The model is super happy to walk up to enemies and just hit them up close. It should get more
  reward for long range kills (out of melee range), and possibly a small penalty for ignoring a lined up shot. [...]
  I used to zero out the correct-movement reward (or discount it a bit) if link was correctly in-line for a shot but
  didn't take it. That had its drawbacks as I wasn't projecting ahead position, but you could use the enemy is
  moving forward at this rate in this direction calculation you already do to reward timing beams that WOULD
  intersect even if the enemy turns the other way in reality before it hits. [...] One problem with how much
  damage the agent takes is closing with the enemy when he doesn't have to... he doesn't use the full effect of full
  hearts, and instead gets close and loses beams." Nov 23: "I want to be clear about `Why beams rarely happen.` I
  notice this everywhere. [...] look at rooms in dungeon 3. 0x6b and 0x4a are particularly bad. Link goes and hunts
  down gel and keese up close (more often than not) with full hearts, in 0x6b it's really noticeable because he walks
  all the way around the block geometry and rarely fires beams at them.")
  Reward built (round38.md "Beams at range; rupees per pickup"): `reward-beam-kill`, `reward-beam-timed`,
  `penalty-beam-unfired`, `beam_*` in every record. Before: 0.3% of wizzrobe's sword kills out of melee range, 2.8%
  of patra's. Continued with it, wizzrobe (1M steps) and patra (2M) fought as before and lost 3-7 points on `d6`/`d9`.
  MEASURED, NOT SOLVED (round39.md "Beams at range"): stronger weights on wizzrobe did not carry to the chains; a
  supervised beam head (`beamshift`, gated to fights) makes Link fire when lined up (3:0x6b unfired 54% → 4-16%,
  far kills ×1.5) but three kills in four stay in melee: nothing makes him stand back to line a shot up. Two
  causes: wizzrobe and Patra rooms are entered ~7 hearts short (hits, not pickups: a hit head for them), and in
  Dungeon 3 Link is full (0x6b 93% of visits) and walks to the monsters anyway.
  **Not a verdict yet** (the owner, Nov 23: is this "a 'Retraining' problem, yet again", old networks "too stuck" in
  their behaviour for new rewards or inputs to sway them?). Every arm so far was a continuation or a head on a
  frozen policy, so none tested whether the beam terms can teach the behaviour. The lead's reading of the code:
  three things hold the old behaviour in place. (1) A continuation's policy is nearly deterministic in the
  situations it has mastered, and `--sil-coeff 0.1` re-imitates its own past wins (melee wins). (2) The supervised
  beam head scores one decision, so it can fire a lined-up shot but can't plan the several steps back to a firing
  line. (3) Fresh training wouldn't fix it either: in a fight the objective's targets are the monsters' own tiles
  (`crates/zelda/src/objectives.rs`, the FIGHT branch's `enemy_tiles`). So the movement reward (PBRS) pays every
  step closer to a monster, and the observation's target input points at it. The rewards teach melee even from
  scratch. Next, as one experiment: at full hearts with the sword able to beam, a fight's targets become
  firing-line tiles (aligned with a monster, at range, the line clear), a family-scoped switch so no other
  family's inputs change. Arms, 3 seeds each, zol@d3first (0x6b) first: from scratch with/without the switch, and
  a continuation with it. Measure far kills per sword kill, unfired lined-up shots, hearts lost, frames, and the
  `d3` segment. After the replay target stream lands (it touches the same code).
- [ ] **Rupees rewarded per pickup, not per counted rupee** (the owner, Nov 22, 0:0x0f: "the agent waits for all
  rupees to finish before leaving, probably because it gets reward per rupee incremented. What should ACTUALLY be
  awarded for getting rupees is the 'rupees to add' counter getting set once. It could be a larger reward for 1 vs
  5 vs more, but [...] you don't want that reward to hit on actions other than stepping on a rupee.")
  Reward built (round38.md "Beams at range; rupees per pickup"): paid once per pickup by its size. Open: ow-start,
  which plays 0x0f, trained on it (2.0.0.8: the cave visit 329 frames, the step out 198, medians of 996 runs).
- [ ] **Red candle and boomerang in Bubble rooms** (the owner, Nov 22: 7:0x0d "Real speedrun strat is to pull out
  the red candle and use it when our sword is disabled. [...] using boomerang to stun, then red candle to kill them
  should be a real option. In fact, any room with bubbles after getting the red candle is an option (d6 38, for
  example) but only an option... if it doesn't result in more clears of the particular dungeon in testing, don't
  use it for the rooms in question. Reverse-C seems like a bad idea... but you never know until you try.")
- [ ] **6:0x78's Wizzrobes sniped on the way through** (the owner, Nov 22: "Opportunistically killing a couple
  wizrobes in d6 0x78 should be strongly encouraged, as they have a leader, and killing 1-2 might clear the room for
  some lucky drops. I don't know we should say clearing the room is the goal, but you might give it a try to see
  how often that costs us health/d6 completions versus bombs added. Or somehow encourage a quick snipe or two").
- [x] **Is Moldorm's key needed?** DONE in 2.0.0.13 (the owner, Nov 22, after the scout's ledger: needed only for
  Dungeon 9, short at 9:0x63's west door): "drop the moldorm fight (it's now passthrough) and fight in d9 0x56 to get
  the missing key". `d3first` crosses 2:0x3e and takes 0x56's key (the count never below 0); fine-tuned moldorm and
  like-like: 2:0x3e 0.35 hearts and 1 death in 1000 crossing (0.52 and 1 fighting), 9:0x56's key in 999 of 1000 runs,
  Dungeon 9 51.2% (53.0% before, −1.8 ± 2.2 paired). round39.md "Moldorm crossed, 9:0x56's key: the two fine-tunes".
  (the owner, Nov 22: "Can we bypass the moldorm, or do we drop to 0 keys in the run. If so where do we drop to 0
  keys without it?")
- [ ] **3:0x5b with a full bag walks between the wall and the bombs** TRAINED, NOT PROMOTED (round38.md "3:0x5b
  with a full bag, trained", branch `r39-dark5b`): darknut@d3first was trained before the bomb rules;
  `r39-dark5b-s1` continued it on full-bag starts (`ram_randomization.room_bombs`, landed): the owner's case 69% ->
  100%, 5,542 -> 407 frames a visit; chains d3 +2.2 ± 2.2, d5 +0.4 ± 2.1, d8 −3.8 ± 1.5. The lead did not promote
  it (Nov 23): the gain is within noise, the usual return to 3:0x5b takes more hits (0.33 -> 0.62 a visit, deaths 54
  -> 100 of 1000 runs), a full bag there is 3 visits in 1000 runs, and the fresh generation trains darknut with the
  full-bag starts anyway. (the owner, Nov 22: "If full on bombs the target
  should be the bomb wall, he drops a bomb, the target should be on the bombs, when the bombs picked up, the target
  is moving to the next room. [...] I suspect he has two targets here? Or was trained with something that had
  conflicting targets?")
- [ ] **An input and a target for "the next kill may drop bombs"** (the owner, Nov 22, for the next observation
  change: "an observation flag for 'the next bomb-group enemy has the possibility of dropping a bomb' and targets
  should be set to encourage killing those enemies. [...] if there's a darknut in a passthrough room, the target
  should both be that nearest darknut and the exit, it's acceptable to passthrough, but also rewarded to walk to the
  darknut, kill him, hope for a bomb drop. This [...] should NOT light up if link is full of bombs, couldn't receive
  bombs (for example, a vire drops bombs but if link has the wood sword it shouldn't light up... that just creates
  keese), or if the 10th kill part of the obs is lit up [...]. over the course of the run that should generate more
  bombs, less cheated bombs.")
- [ ] **7:0x0d's Wallmaster runs out of steps on 2.0.0.7** (Hit38c, Nov 22: 37 of 1000 `d7` runs with the goriya
  head stopped there against 7 on 2.0.0.6): what changed for wallmaster between the two (states rebuilt from step 88
  with the 0x2d change: keys, bombs, hearts on arrival?), and the fix.
- [ ] **0:0x1f's Peahats missed by the entry row** (the owner, Nov 23): "If your training route has link walk to the
  second highest position in 1e before heading to 1f, it's very easy to navigate 1f without taking damage. That
  is, link is standing such that his head touches the rocks (not overlaps, he could walk up a half tile but
  doesn't). If you move 1e -> 1f in that position, there's a way to only move east or north only (maybe with a
  brief pause) that misses all hits of peahats." On the route: `d3first` steps 111-112 (0x1e W -> E, ow-tektite;
  0x1f W -> N, ow-peahat); `d2first` (165-166) stays as it is. Build: 0x1e's E exit constrained to that row (an
  exit-tile target, the Y found in the game where Link's head meets the rocks), then 0x1f N/E with at most a pause:
  demos of the line (`train --demos`) or a path cost off the Peahats' reach. Find the row and the line in the
  emulator first (walk it, count hits over seeds); measure 0x1f's hits and hearts lost a visit before/after. A
  route change: ow-tektite and ow-peahat trained on it (the fresh generation, or `d3first`-only continuations
  measured on the leg).
- [x] **0:0x1e from W to E by the screen wrap** (the owner, Dec 25, of the 29:58 record; decisions 2026-12-25 "The
  owner's answers of the evening", 2). On for `d3first`: game.yaml's `wrap_way` on 0x1e's E exit, ow-tektite's `clips:
  {wrap_ways: true}` (docs/architecture.md "wrap way"), step 111's demonstrations (they walk across) left out.
  **1,000 whole games of 2.0.6.0 with it**, paired by seed with its official set (5000-5999; every game the same up to
  0x1e): 879 won against 883 (59 gained, 63 lost, -4 ± 11), 0x1e 182.6 frames against 383.8 and 0.008 hits against
  0.306; at Dungeon 5's door 201 ± 3 frames (3.35 s) sooner, 7.81 hearts against 7.70, 7.25 bombs both, 162.5 rupees
  both (283 pairs); 7:0x1b entered with 0.52 bombs against 0.55; the 820 seeds won both ways 310 ± 68 frames shorter.
  945 of 949 visits wrapped at once (202 frames at most). In four he went N along the W edge first, away from CLIP W's
  rows, and dithered: two got across after 1,312 and 2,017 frames, two left W, back into 0x1d, which the route takes for
  the way home (step 118), so 0x0f's 100 rupees were skipped; both games died in Dungeon 5. Training on the wrap is
  what should mend that.
  All 48 visits in the kept replays of 2.0.0.3 to 2.0.0.13 wrap here (142 frames, CLIP W and MOVE E); the exit
  row for 0x1f's Peahats (the entry above) made that landing row a wrong exit and so vetoed the wrap, from 2.0.1.0 on.
  Played by hand frame by frame from 574 real arrivals (2.0.6.0's official games, seeds 2500-4999; one Tektite layout,
  Y `$8D` on 569, `$85` on 5): room to room 176 frames with the macro's run-up (E to X `$10`), 164 with a step N at X `$08`
  that sets the cadence, against his 382; no hit on any of them against his 0.29 a visit (0.28 over all 4,784; full
  hearts lost on 690). Saved: 206 to 218 frames, 3.4 to 3.6 s a game. 0x1f is then entered on the same row and takes
  its 206 frames without a hit; the way back (step 117, wrapped in every game) took no hit whatever Link had killed on
  the way out (0 kills: 231 games). What he gives up: 2.8 kills a visit and what they drop (0.04 hearts healed).
  **2.0.6.0's network wraps the moment it is offered**, untrained on it: with the overlay, 300 episodes of
  `d3first_0_1ew_0` (seeds from 700000, its own act mode), 300 of 300 by CLIP W and out on Y `$5D`, 182 frames, no hit;
  without it 0 of 300 and 385 frames, every input as `main` plays them. 31 of the 300 counted as wrong exits all the same:
  the MOVE E was chosen at Y `$61`, inside the last cell N, Link snapped to `$5D` and left there, but `exit_is_correct`
  reads his tile at the decision (`$61` is tile row 5). In a whole game that count changes no play: the route's step
  follows the room and the side he comes in by. It marks the visit `exit-wrong` and is one of the 20 wrong exits that end
  a run `stuck`; in training it pays the wrong exit. Under the switch alone the exit is now judged by the row he comes
  out on (`exit_taken_is_correct`); no other room's judgement moved.
- [ ] **Other wraps of `d3first`'s overworld, legal, shorter and never played** (Ox1e, Dec 25; a search over every
  step's tiles and arrivals, then played by hand; route changes are the owner's):
  - 0:0x31 N -> E (step 194): S along the W side to Y `$75`, CLIP W, E. 83 frames to the edge against 195, no hit in
    60 real arrivals either way: 1.9 s a game. CLIP W is offered on the W edge's rows `$75`-`$9D`; Link never goes
    there, since no jump of the path search leads by it. Built, off: game.yaml's `wrap_way` on 0x31's E exit; the
    owner's yes is the commented line in `specialists/d3first/ow-ghini.yaml`.
  - 0:0x5d N -> S (step 217): S to Y `$75`, CLIP W, W to X `$C0`, S. 202 frames against 232, but 0.6 hits a crossing
    played blind against his 0.15. Played in 13 of 4,623 games.
  - 0:0x2d S -> N (109) and 0:0x4f S -> N (184) by the vertical wrap: about 10 frames each by the count of tiles, not
    played; CLIP N and S are offered on no any% room.
- [ ] **9:0x10's block pushed W from the corridor** (the lead, Dec 26, on RoomSearch's find). Built, off:
  `reward.push_trip` (docs/architecture.md "The push block's side"), `specialists/d3first/_push_trip.yaml`. By script
  from 40 states at the last kill of real games, a room's frames from there to the stairs or door: 9:0x10 396 with the
  nearest side (E every time), 343 with the whole trip's (W 28, E 12), 347 always W; the eight other rooms with a push
  change by 3 frames or fewer. 2.0.6.0 untrained, the same arrivals and seeds both ways: 9:0x10 1,497 of 1,500 won both
  ways and 26.3 ± 2.4 frames slower with the switch. It still pushes E in about four of five visits, 43 ± 4 frames later
  than before; where it takes W instead of E (108 of 600) it saves 43 ± 10. The seven others looked at (500 each; 7:0x0d
  is W by data): the same wins, -1.9 to +2.1 frames. So it stays off for 2.0.6.0 and is for a generation that trains
  with it, 9:0x10 alone being worth it (`push_block: [W]` there, as 7:0x0d has, gives nearly as much in data alone).
- [ ] **Later, the owner's stated goal:** a win without a cheated bomb. Drops only; the walls' shortfall is counted
  until the bomb economy closes it (old backlog "A win without a cheated bomb").

## Track M: fewer networks, toward one

**Where it starts (verified Nov 21):** 51 networks play the route (34 families, 17 of them with a second,
wood-sword run). All are the same architecture (about 866,000 parameters: a room embedding, a 1-layer entity
transformer, a 3-layer tile conv, two 256-wide towers, factored kind/direction/duration heads) on the same
observation (schema 6, every family with `objective` and `target` on) with nearly the same reward settings. The
observation already holds what tells situations apart: the room, each monster's type, the objective, the sword.
What differs between "specialists" is mostly the training task (rooms, start states, demonstrations, which items
the mask allows), not the network.

**Target shape, a hypothesis to test:** one larger shared body; one action head, with dedicated heads only where a
boss needs them, chosen by the route step; a hit-prediction head inside the network whose output feeds the action
choice (the owner's idea: the guard as a piece of the network), trained on labels made in training (what happened
to the action taken; look-ahead for the others), never looking ahead at play.

### Infrastructure (blocks the experiments)

- [x] **A lab that can try any network** (on `main` since Nov 22, `docs/lab.md`; its extensions for memory, the
  hit head's labels and sampling by need are on `r36-lab` until verified): a training run over several families at once; teachers (today's models)
  as an imitation target that fades; experimental architectures playable by the same evaluations and chains
  without a hand-written Rust port each (the Rust actor stays the production path; winners are ported); old and
  new architectures loadable side by side.
- [x] **A yardstick for experiments** (`triforce/lab/bench.py`; today's 51 networks: 91.9% success, 0.241 hearts
  lost an episode, 0.697 hits a room visit, 20 minutes): a fixed, cheap suite (representative rooms at the hearts runs bring, with
  success, hearts lost and hits a visit) and a full tier (segment chains, the route from the start, the golden
  path), so two networks are compared on the same thing in an hour, not a day.
- [ ] **Stage 2's record by the team in use drops late states** (Stage86, Dec 7): `r36_merge_record.py`'s `entry_states` hands an `entries`/`rooms` state past `own_models_until` to the family's key only with named teachers (`whole_route`); with none (`TRIFORCE_TEAM`), patra, lanmola, ganon, wizzrobe, ow-boulder and boss-gohma got no rooms rows and others lost their late rooms, silently.
  2.0.3.0 recorded with the team's slots named (`target/s86/s2.sh`); the fix: route such a state to the key whose teacher plays its step (`:late` slot), or refuse.

### Experiment queue (in order; each names the decision it feeds)

1. [x] **Cross-play: how specialised are the specialists?** (round36.md "Cross-play", Nov 22.) No merge is free:
   the best stand-in network costs 7-8 points on a segment (ow-zora for ow-tektite on `post-d1`, goriya for
   dodongo-crossing on `d7`), and the matrix predicts the chain room by room. How general a network is follows how
   many rooms its family trained in (ow-zora and ow-moblin play the other overworld tasks at 0.87-0.88 of their own
   networks; goriya, darknut and stalfos-keese-gel 0.70-0.74 of the dungeon rooms and 0.80-0.84 of the overworld;
   the narrow families 0.09-0.21). What does not transfer is a room's own objective (wrong exits, special actions
   at one exit) and boss fights. **Decided from it:** merging means training with every family's rooms in the mix,
   never picking a best network; the first groups are the overworld (10 families and the item cellars), the
   dungeon rooms (15), the bosses as one body with a head each, then overworld and dungeon rooms in one body.
2. [x] **What the observation lacks for seeing a hit coming** (round36.md "What the observation lacks",
   `r36-hit`, Nov 22). Not information: trees on the flat observation read the look-ahead's verdict better (0.76 /
   0.68 precision = recall) than a policy-shaped network does (0.66 / 0.54 at 10 epochs, 0.73 / 0.66 at 60); raw
   RAM bytes hurt. It is representation, then data and training time: contact geometry per entity (the touch rule
   extrapolated along straight lines) adds 0.04-0.10, more data helps steeply, hits land in an action's first
   frames. **Feeds:** observation v7's contact block and Link-relative pixel scale (its §4), a per-entity hit head
   (§5), and the supervised hit bench as the cheap screen for representations and shapes. **The screen's answer
   (§7-§8, Nov 22):** on that bench (precision = recall on the planner's / the model's own draws; today's shape
   0.66 / 0.56, trees 0.76 / 0.68) each monster's position relative to Link in pixels on the touch test's scale
   (`rel`, ten columns a monster) with **Link as a token attending to the monster tokens** (no mean pool) reads the
   hit at 0.86 / 0.81, 0.87 / 0.81 with the contact columns, 0.89 / 0.85 on 2 million decisions; the Link token
   alone on today's observation 0.85 / 0.78; it holds on Gleeok (0.77 / 0.68) and now moves Darknuts (0.85 / 0.78).
   No gain from wider or deeper towers, a tile patch round Link, past observations, the action as an input. A
   learned veto with it would catch 26 of 32 hits per 1000 decisions for 6 wrong refusals (round 35's guard: 15
   for 17). Labels: the look-ahead's verdicts on untaken actions are needed (the taken action's outcome alone:
   0.51). Nothing from it has played yet.
3. [ ] **Capacity by imitation alone** (round36.md "One network by imitation" on `r36-merge`; in progress): ONE
   network of today's size, copying the 51 on 1.49 million of their decisions, keeps 98.1% of their success on the
   yardstick (−1.6 ± 0.3 points; the worst ten slots 88%); what it does not copy are fights (Gleeok with the wood
   sword −32, Dungeon 8's Darknuts −23, the wallmaster −12.5). Open: the larger sizes, the room identity, the data
   curve, and that network on the route's chains and in a golden race.
4. [ ] **The wood-sword pairs first** (51 to 34; round36.md "The wood-sword pairs" on `r36-merge`): on the
   yardstick darknut, goriya, zol and ow-octorok hold, wallmaster is not shown to, boss-gleeok fails (−24); but
   Dungeon 3's chain loses 4.7 ± 1.8 with the merged darknut and zol (the rooms that already kill most): **the
   yardstick shortlists, only chains decide.** Open: teachers kept on until both parts match, rows toward the
   hard part, judged on the chain.
5. [ ] **Groups** (34 to a handful: overworld, dungeon rooms, bosses, utility rooms, or what cross-play says), then
   the groups into one body.
6. [ ] **The hit head in the network:** as an auxiliary target only; as an input to the action choice (its own
   labels only, so it stays an honest predictor); against the planner on the same rooms. The lab can train it
   (`--aux`, `--try-others`: four other actions tried on a quarter of the decisions cost no measurable time); a
   first smoke on today's shape was too short to read (0.10 at the veto rate). Next with the shape and inputs
   experiment 2 chose (below).
7. [ ] **Observation v7** (specified by experiment 2: round36.md §4, §8): per monster ten `rel` columns and 23
   contact columns from the RAM (the game's touch rule extrapolated straight and stopped at walls: arithmetic on
   the current state, no emulator step), as a NEW observation key so today's networks play unchanged; the room
   identity kept and also tried without. **Allowed** (the owner, Nov 23: no emulator steps at play; moving the
   emulator ahead and back is fine in training only, never when playing or building replays). **Range-aware** (the
   owner, Nov 23): a monster or shot across the screen is no threat this decision, so the contact columns speak in
   frames to contact with a horizon (beyond it: "not soon", not a far-away hit), and the same for projectiles and
   the shooter's threat lane.
8. [ ] **Architectures:** a wider and deeper body; Link as a token attending to monsters and to tile patches; a
   graph over entities; memory (GRU/LSTM) where something is hidden or timed (Wizzrobes, Ganon, a Like-Like's
   hold); a head a boss against one head for all.
9. [ ] **Training method:** imitation of teachers on the student's own states then PPO with the imitation fading,
   against from scratch; value normalisation across tasks; prioritised sampling across tasks (`plr.py`); the
   look-ahead as a teacher at full weight (old backlog "Idea 3: search distilled into the network"; round 34's
   0.05-0.15 imitation of the planner's rows did not take).
10. [ ] **The next generation's teachers, trained fresh** (the owner, Nov 23; decisions 2026-11-23): every
    teacher family trained from scratch on the new inputs, targets and rewards (v7, the bomb-carrier input; no
    firing-line targets: the owner, Nov 23, decisions "Firing-line targets: not merged"), measured on its chains; only then the student(s) of 11 learn from them.
    Imitating today's 51 copies today's behaviour, so it is a capacity experiment, not the next generation.
11. [ ] **One network on the corrected route:** the merged model(s) trained on the new states; a golden path with
    them; then single runs at the world-record scale.

Each experiment is logged in a round document (`round36.md` on) with its setup, numbers and what it decided; an
idea tried and dropped is marked here with the round, not deleted.

### The fresh generation (2.0.1.0): what goes in before it trains

The next from-scratch retrain is the last for a while (the owner, Nov 23), so everything that changes what a
network sees, is steered to, is rewarded for or may do goes in first; otherwise the new networks learn the old
thing and have to be taught again. Swept from this backlog Nov 23 (the lead):

- **The product is one network; no 51-network team is built or tested** (the owner, Nov 23; decisions 2026-11-23
  "2.0.1.0's team is the one network"). Teachers stay (about five group teachers from scratch), judged on their own
  chains as teachers; only the one network is versioned, raced on the golden path, put through the 250 test and
  chained on every segment.
- **Timing: the executor's closing no-button frame goes, with no switch kept** (the owner, Nov 23; decisions
  2026-11-23 "The fresh generation plays without the closing no-button frame"): 2,851 frames (1.78%, 47.5 s) of the
  2.0.0.13 win are Link standing still between two moves the same way, and the 0x1e -> 0x1f line (0 hits held, 1 hit
  every time as actions) fails only because of it. Before the generation's code is fixed (Peahat40, branch
  `r40-peahat`, the measurement switch `HoldMoves`): the input reading confirmed from the disassembly, every piece
  tuned at today's timing re-proven or re-searched (dock warps, whirlwinds, clips, pushes, attacks' turn frames, the
  planner's trials), chains on today's team with the frame removed.
- **Inputs:** v7 (`rel`, contact columns range-aware, projectiles too); the shooter's threat lane (screened on the
  hit bench first); the "next kill may drop bombs" input (BombStats' `bomb_carrier_window`, so the metric and the
  flag are one definition).
- **Targets and objective:** no firing-line targets (rejected for this generation, the owner Nov 23; revisit damage
  from range long after the retrain, against monsters that do not split); bomb-carrier targets
  in pass-through rooms (the exit and the nearest eligible carrier); 6:0x78's snipe as a case of them; the 0x1e
  row and 0x1f's line; 9:0x56's key and Moldorm crossed (Key39b's route data).
- **Rewards:** rupees once per pickup and the beam terms (built, never trained from scratch); the Bubble touch
  penalty; `penalty-aimless` on or off (its experiment first: ow-start and pols-voice at 0.002 / 0.005 a frame).
- **What the engine plays, not the network** (the owner, Nov 23: allowed if the network chooses the moment and the
  macro never dodges): the whirlwinds out of Level 5 (0x0b) and Level 6 (0x22) as fixed button sequences offered as
  a choice; the dock warp's two monster give-ways (`dock_warp_mask`: the forced sword strike, the forced wait)
  removed so the network times the plays itself. The owner confirmed (Nov 23): today's team keeps the docks as they
  are; the next team "gets no help from swords or dodging", and masking stays where the trick would not work from
  where Link stands (as for the screen wrap): position only, never the monsters.
- **A cheated wall bomb appears only when the wall is the objective** (the owner, Nov 23: "I want cheat-bombs to
  not show up unless the objective is to go into a wall that needs it (or dodongo d2 boss). [...] when we enter
  something like [7:]0x1a to get the red candle, he has the cheated bombs this entire room, even when grabbing the
  candle, or other rooms hit twice like the first time we hit d3 5b. Those bombs shouldn't show up until we are
  headed towards the bomb-door and we aren't on a 'clear the room' directive like 0x5b on the way to 0x5c with
  zero bombs."). Today the room's grant is topped up on entering a `requires_bombs` room (`zelda::cheats`,
  `CheatLedger::settle`: "in the room Link is in now, a count below the need is topped up"). New rule, a route
  switch on for the fresh generation (today's team keeps its timing): the grant is given only while the objective's
  target is the bomb wall the route leaves through (not while it is a fight, a treasure, an item or another exit),
  taken back if the objective turns away before the bomb is laid, and in Dodongo's room (2:0x0e, the bomb is the
  weapon) for the fight. So the observation's bomb count, the BOMB mask and the 10th-kill logic see no bomb that
  is not Link's own until the wall is next. Tests: 7:0x1a with the candle still to take, 3:0x5b's first visit (the
  fight for its bombs) and its last pass with an empty bag, Dodongo.
- **Teachers by group first** (the owner: "yes to all", start with the lead's idea, stop when it works): about five
  groups from scratch, a family split off where its group can't learn it; an arm without the room identity if cheap;
  the planner as a teacher in training at the lead's judgement.
- **Items and masks:** the red candle and boomerang in Bubble rooms (7:0x0d, 6:0x38): measured on today's code
  first, then on or off per room in the generation's masks; 7:0x1b fight or crossing (its measurement at the new
  combat).
- **Architecture:** the Link token with the hit head (experiments 6 and 8, on the hit bench first); memory only if
  the screens show the hidden or timed monsters need it.
- **Solved by training fresh, nothing to build:** 0:0x77's opening order, 8:0x4c's key walk, 3:0x5b with a full
  bag, the ow-lynel legs: today's networks learned those before the route changed.
- **Recipe (the owner: "use your best judgement", not weeks; at least two long jobs at once, never one giant job):**
  time one family from scratch on today's code first (also the repeatability check); then families in parallel
  waves of two to three jobs, three seeds each, each judged on its chains; then the student(s).
- **The 1000-run validation chains saved as replays** (the owner, Nov 26): when the finished network gets its
  1000-run chains on every segment and the full route, every run is recorded as a `TFREPLAY` (`--replays DIR`) and
  kept on local disk (about 3-10 GB at about 115 KB a run). Not archived to `/backup`, and may be deleted early;
  they're there to watch and to mine (the first question: how often each MOVE and WAIT length is used, per room).
  That 1000-run check is officially 2.0.1.0; any change after it bumps the last number (2.0.1.1, ...); the next
  retrain is 2.0.2.0.

### 2.0.2.1 candidates (Dec 3; round41.md "The best network")

What 2.0.2.0 (`gen2-one/a4-dig-s2`) still loses, in the order to try, each as one PPO arm from it by **arm 4's
recipe** (round41.md §7): the one key free (`--teacher-weight KEY@d3first=0`), a third of the games, the earlier
freed keys (Ganon, Manhandla, Digdogger) carried as free families and left out of `--rehearse-keys`, every other
key rehearsed ×3, the starts (0.67) the network's own every-room arrivals harvested from whole games from power on
(seeds 400000+), critic 0.05, 100 iterations, two seeds; judged by the whole game from power on, 1000 runs on seeds
0-999 paired with 2.0.2.0's official file, then on fresh seeds 1000-1999 (315 to beat), with the room's ends a
visit and hearts lost beside it. An arm that clears on both seeds lands as 2.0.2.1. Ends are of 2.0.2.0's 1000
whole games on seeds 0-999.

1. **The Wizzrobes free** (6:0x3a 54 ends, 6:0x2c 44, 9:0x30 20; Dungeon 6 from its entrance is the one scope behind
   2.0.1.2, −5.8 ± 1.4). 6:0x2c is the copy's loss (2.5% of visits for the teachers, 8% here; the draw at `6_2ce` is
   8.1 hearts and 29% full where the game brings 6.6 and 7%), 6:0x3a the teacher's level. Held, the key did not
   move (arm 1). It plays 15 rooms in two dungeons: watch Dungeon 9's (9:0x10, 9:0x30, 9:0x17), and a freed Wizzrobe
   was a coin flip in 2.0.1.x (arms 10, 11) at fewer games.
2. **Gleeok** (4:0x13, 50 ends): the copy a little under its teacher (5.3% of visits against 3.1%).
3. **The Goriyas' 7:0x1b** (40 ends, and 7:0x2a's 27 that follow from the hearts lost before it): the game reaches
   7:0x1b with no bomb in 69% of arrivals, the saved states with 5, so only a whole-game harvest shows the room.
4. **Patra's 9:0x52** (37 ends; Dungeon 9 passes 66% of the runs that reach it).

**The Dungeon 7 and Dungeon 6 saved states' bags** (round41.md §5, training-mistakes M24): both Dungeon 7 states
carry 8 bombs where the whole game brings 1.9 on average and never 8, both Dungeon 6 states 6 where three runs of
four bring none (Dungeon 4's carry 1 for 4.7, Dungeon 2's none for about 2). Until they carry what the game brings,
their scopes overstate (Dungeon 7 84.2% and 94.1% from its states, 77% in the whole game), no arm there can be
judged or harvested from them, and the official measurement's two rates for each are not the game's. To do: set
each state's bag to the whole games' typical arrival (2.0.2.0's `route-po` replays have every arrival), or report
the segments from harvested whole-game arrivals beside the states (2.0.3.0 does the second by decision 2026-12-03,
"Training starts match real play"). A change of the states is a change of the official measurement: with the
lead, before the next version is measured.

### 9x16 Patra 1's one hit (D9x86, Dec 7; a candidate PPO arm or next-generation item, not scheduled)

The route's one crossing of Patra 1, W -> N (`d3first` step 245, no fight with 4 or more bombs: 98-100% of
arrivals), costs one hit of 2 hearts in about 99% of visits, for every patra teacher measured: gen3-others/s1b (1.15
hits a visit, 2.30 hearts) and gen3-patra/c1 with hearts priced in Level 9 (1.08-1.09, 2.16-2.19), in 2.0.3.0's
Dungeon 9 chains (seeds 1300-1599). The crossing is deterministic: Link enters at the same frame each time, walks
row y=93 over the Patra (which sits at about (130, 110), below the N key door at x=120), turns up x=120, and a child
of the swelling ring ($48: 21 -> 85 px once an orbit) hits him at y≈70, about 320 frames into the visit
(`scripts/experiments/r42_d9_probe16.py` on chain replays). **Worth:** with gen3-teachers-d9 Link reaches Ganon
with 6.0-6.4 hearts, and Ganon's win rate there rises with them (0.50 at 2, 0.72 at 4, 0.87 at 6, 0.94 at 8; a
logistic fit over 532 arrivals); two more hearts carried to Ganon would be up to +8 points a scope, likely +3-6 (124
of 532 runs heal to within 2 of full before Ganon, and arrival hearts also stand for how well the run played).
**The plan:** search a hit-free timing for the fixed crossing (hold near (120, 93) until the ring contracts, then go
up; 2 of 300 stage-1 crossings were hit-free by chance), record it as 9x16's curriculum track or a demonstration, and
continue patra from gen3-patra/c1 on it (a short run, both `patra@d3first` slots); judged by Dungeon 9's chains
paired on fresh seeds and 9x16's hits a visit.

## Carried over from the old backlog

- **Link never learns to pick up items with the boomerang** (the owner, Nov 23; an idea, not scheduled, not part of
  the fresh generation's scope): the thrown boomerang carries back what it touches, so a heart, bombs, rupees or a
  key across the room, behind monsters or over water can be taken without walking to it, and a drop about to
  vanish can be reached in time. Today a dropped item is only a place to walk to (`reward.item_targets`,
  `heal_targets`) and BOOMERANG is offered as an attack. To look at when it is picked up: which items the boomerang
  carries (from the disassembly, not from memory), whether BOOMERANG is offered toward an item with no monster in
  line, whether a pickup made this way is rewarded like any other, and a target that says "in the boomerang's
  reach" as the firing lines say "in a shot's line".
- The learned guard as built (branch `r35-guard`): superseded as a design by the hit head (queue 6); its label
  logging and data are what queue 2 starts from.
- Round 35's stopped Dungeon 3 trainings and the ledger of where Dungeon 3 is lost (`backlog.old.md` "Where the
  work stopped"; round35.md): the ledger still describes the rooms; the runs are specialists and are not continued.
- What loses each route today, per room (`backlog.old.md` "`d3first`, the main route", "The whole game on
  `d2first`"): the yardstick's rooms are chosen from these lists.
- The unused `grant:` vocabulary; one like-like run for both routes; the per-route tables never refitted;
  `select-checkpoint --segment` on `d3first`: tool and data debts, picked up when the code they touch is touched.
- **From the lead's todo, Nov 23 (rewritten that day; these are not in the new short list):**
  - The one network's Dungeon 4 (57.0% against the team's 68.4%; round38-one.md): the trap room 4:0x11 stuck 79 a
    thousand with the hit head at weight 8 (none without it: weights 4 and 16 are built, `models/r38c/d2b-all-w{4,16}`
    in the r38-one worktree); Gleeok 4:0x13 loses 367 a thousand against 282 (a DAgger round with the team's Gleeok
    as the teacher). Superseded if the fresh generation's network does not show them.
  - A full-route record of 1000 runs for each landed team from 2.0.0.12 on (`r40-2012-1k-full`), beside the 250 test.
  - Power on against the start state: no difference in 100 + 100 runs; 1000 each would settle it.
  - Tool debts found Nov 23: `python -m triforce.explore --variant` with a yaml path loses its tracks; `eval-batch`'s
    summary step failed after a four-segment batch (Key39b, not looked into); replays with the decision streams are
    several times larger (measure after the sparse encoding; `/backup` keeps 2 TB free).
  - **A front door for jobs** (the owner's question, Nov 23: should the queue be an API rather than environment
    variables kept on scout's honour; the lead's answer: a thin front door, not a service). `triforce job submit NAME
    [--express] -- <tool and its arguments>` validates the name (`<work>-<subject>-<what>`), starts the tool detached,
    prints the job's id and returns; `triforce job list | status ID | wait ID | cancel ID` (cancel only the caller's
    own). A tool started directly without a name and without a terminal is refused, so the rules are enforced at
    the door. The registry files stay the format (old trees and running jobs keep working); no daemon. Not before
    the backtest is done (it ports `jobs.py` into 26 trees). Proposed, not started: the owner decides.
  - **The Python suite was slow: done Nov 23 (r40-tests).** It was 7 minutes on ONE core (the owner, Nov 23: "Why
    does pytest take so long?"; 982 tests, 410-433 s in three runs at load 2-5, the sum of ~980 small tests, many
    end to end). Now `triforce job test python` runs it in 8 processes (pytest-xdist, worksteal): about a minute
    on a quiet machine (AGENTS.md "Environment"). The owner's follow-up replaced the printout of slow tests: every
    test run writes a timing log into the logs folder (`triforce.testlog`, the Rust suite per test binary) and
    `triforce test-times` reads them together (each test's median and worst, the slowest, what grew), so a test
    that grows slow is seen in the history. Left: `test_entry_states.py::test_configured_start_states_are_clean`
    (12 s) and the select-checkpoint test (about 25 s alone, 7 chains) set the suite's floor; nothing else is above
    7 s.
  - **The Rust suite runs its test programs one after another** (Nov 23, from the first timing log: 820 s = 377 s
    of a cold build + 440 s of 73 programs, mostly on one core; `tests/cli.rs` 151 s, `explore_bomb_grant` 62 s,
    `attacks` 52 s, `wrap_exit` 32 s, `bomb_mask` 28 s, `zcore_session` 23 s). Drafted and never run (branch
    `r40-tests`, commit 3335b576, stopped at the owner's order to fan the work out again): `triforce/cargo_tests.py`,
    a pool that lists the programs with `cargo test --no-run --message-format=json` and runs several at once,
    longest first by the timing logs, each as cargo runs it. Read from the code, untimed: `cli.rs`'s pole is
    `the_replay_corpus_still_verifies` (`tf replay verify` checks the corpus's ten replays one after another, six of
    them whole games; a `--jobs` option would spread them), and `explore_bomb_grant` is one 62-second test, the
    floor whatever the pool does. To finish: wire it into `triforce job test rust`, one real run, measure the pool
    size.
  - The plain ways the first-quest draft left open (the Lost Woods maze in the objective, the overworld ladder clip):
    dropped, the program plays clips on only.

## Questions for the owner (next check-in)

- None blocking. The first results that will want steering: the cross-play matrix (how far merging goes for free),
  the oracle test (what the observation should become), and how the wrong warps are offered to a network (a macro
  the engine plays, or the plays themselves).

## Recorded for later (the owner, Nov 23)

- **(Done Dec 10, on the owner's word to start at once: main is 198 themed commits from `0c2fca1a`, `9cc3aa74`, every
  version's tree checked equal to its old tag, the 31 `v*` tags re-pointed and force-pushed; the old main is the
  pushed tag `archive/main-before-rewrite` (`170985b3`), the old tag list in
  `/backup/triforce/git/tags-before-rewrite-261210.txt`, the tool in `~/zelda/history-rewrite-tools/`. Branches made
  before it (r44-int and its worktrees, video) keep the old history: they land on main by paths, never by a merge.)**
  **Rewrite main's history into themed commits, after 2.0.4.0 lands** (the owner, Dec 10: "When we quiesce this work
  down to main after this checkin, I'm going to have you rewrite main's history to do this. This will be one big
  effort with a single force push at the end. You'll do the work in a sidebranch for me to review. This only goes back
  as far as when we stopped working in triforce2 and moved back into triforce."). The rule it applies is AGENTS.md
  "Landing on main is a few commits by theme". **Where it starts:** `0c2fca1a` (2026-11-12 08:40 -0500, "Backlog:
  fewer writes to memory ...; AGENTS.md: the public repo and its branches"), the last of the three commits that moved
  the project into the public `triforce` repository (`f7e9fbbd` no local paths, `33178c5c` the README's landing page,
  `0c2fca1a`); it and everything before it stay as they are. **Its size:** 2,560 commits after it (801 on main's
  first-parent line) to `9d5d364c` (Dec 10); more by the time it runs. **How:** on a side branch from `0c2fca1a`,
  version by version (each landed version's themes: code, data, landing, docs, backlog and takes, tools and formats;
  the zelda-asm C as one unit), every tag re-pointed to its version's landing commit, and at the end `git diff
  <rewrite> main` empty; the owner reviews the branch, then one force push of main and the tags. Every pre-rewrite
  ref is kept: `archive/main-before-rewrite` (pushed) and the existing `archive/*` tags.

- **(Decided the same evening: decisions "The fresh generation's Dungeon 3". 0x7b and 0x6b crossed, one Darknut in
  0x5b's first pass, the Moldorm's key back; in the retrain, not before.)** **Speedrunners bypass 3:0x6b on entry**: they kill nothing before the first Darknut encounter (3:0x5b), so they do
  not take 0x6b's key (it appears when its five Zols are dead). Where they make that key up is not known to us yet
  ("I'm not sure where they make up the key without digging into it"). The route is NOT changing for it now; when
  Dungeon 3's route is next looked at, find the key they use instead (zelda-asm/docs/level-3.md: keys at 0x7b, 0x6b, 0x49,
  0x4b, 0x2a; locked doors 0x59|0x5a, 0x4a|0x4b, 0x4b|0x4c, 0x4b|0x3b) and measure the route without the 0x6b fight
  (today 1,164 frames a visit and 7 deaths in 1000 runs).
- **Damage from range, after the retrain**: firing-line targets were rejected on zol@d3first (Zols split, the Gels
  scatter and are not finished up close). The owner's reading is that beams pay against Darknuts and that Dungeon 3
  hides it (3:0x59 is a bomb room, 3:0x5b is a pass-through first and reached without beams second). A later
  experiment should pick rooms where Link arrives with beams against monsters that do not split, and may be a
  different technique than a target rule.
- **A red Goriya's lane** (the owner asked why it has none; left as is for now): once a red Goriya is ready to throw
  (timer 0, "wants to shoot"), it throws on a frame only when its random byte is one of two values of 256, so the
  moment cannot be told, but the risk can: standing in its line then costs about a 1-in-128 chance a frame, 37% a
  second. A third lane state, "armed, may throw any frame" (the line it would fly, no countdown), would say so
  without the random byte. Try it if the fresh networks struggle with red Goriyas.
- **Rust suite, the four long sweeps** (Tests40's measurement, not done): `attacks`, `wrap_exit`, `bomb_mask` split
  by state / row / wall so the harness runs the parts side by side (same coverage); estimated floor 60-70 s.
- **A flaky test**: `tests/test_train_cli.py::test_an_interrupted_run_saves_but_exits_130` failed once in a full
  suite under load (exit 1 instead of 130) and passed three times alone.
- **Another flaky test**: `tests/native/test_pool.py::test_a_finished_chain_run_can_hold_its_last_frame[False]`
  failed once in a full suite under load (Nov 28, #2840; `frame_counter(0)` still 0 right after `wait_idle`: the
  first reset's frame not yet published) and passed on the next full run (#2841). A race between `wait_idle` and
  the reset's first rendered frame; untouched by the change under test (the replay slicer).
- **For the retrain (decisions 2026-11-23, three entries on Dungeon 3):** the wrap in 0:0x76 and 0:0x75 as the
  route's way; 3:0x7b (key taken) and 3:0x6b crossed; 3:0x5b's first pass trained half at drop cycle 0 (kill one
  Darknut for its bombs) and half at 1 (cross); 3:0x59's starts at exactly 4 or 8 bombs with `bomb_reserve: 4` held
  to 3:0x5b's last pass; 3:0x69's golden line planned, given as `path_costs` and taught by demos, sword only; the
  Moldorm fought again for its key and the route's key and bomb budget redone; goals tracked in the run statistics
  (wrap taken, no kill where the route crosses, the cycle on entering 3:0x5b, hits a visit in 3:0x69).
- **9x16 northbound: fight the Patra or bypass him** (the owner, Nov 26; after the retrain). Southbound he is never
  fought; northbound he is in the way and the route fights him every time, which stays for this training run. The
  owner's intent: if Link lacks the bombs to finish the run, fight him, period; if fighting costs about the same
  health as bypassing him or less, always fight (the bombs come free). Only if a model can bypass him for very little
  (about 1.5 Patra hits or fewer) does it become a real choice, weighing the health actually lost against the
  distribution of bombs Link brings into the room from the south (the bypass also needs 8 bombs to be worth it: the
  drop is useless with a full bag). Measure: hearts lost fighting vs a trained bypass, and the bag on entering 9x16
  from S, on the new team's chains.
  **Decided for 2.0.3.0 (the owner, Dec 3; decisions "the route without the red ring is approved"):** with the ring
  stretch gone 9x16 is one visit, W → N, and the bag decides: "If less than the minimum number to complete the game,
  kill; if we have them, skip." The minimum is the four walls left after his room; route data on `route65`
  (`bomb_rules: treasure_below_rooms` 9x16 below 4). The weighing of hearts against a trained bypass is not part of it.
- **Statues as "fake" entities, in the next retrain** (the owner, Nov 26: "I don't want statues as enemies YET [...]
  it can be in the next retrain"; not this generation). A dungeon statue is no object: `Statue_Update` makes type
  `$55` fireballs at fixed source points in layouts `$24` (4 sources) and `$23` (2), and beside an attacked person
  (2); the network sees a fireball only once it exists, and the statue only as a solid grid tile. The mechanics, with
  labels: zelda-asm/docs/enemies.md "Statue fireballs" (sources and where they stand, a volley from every source as play
  starts in the room, reloads of 81 / 129 / 241 / 97 frames, the 1-in-16 skip of 256 frames, about 154 frames
  between one source's shots, timers frozen while slots `$06`-`$0B` are full, the magic shield). **The safe square**:
  a source does not shoot while Link's position is within `$18` px (24 px, 1.5 squares) of its source point on both
  axes, a 48 by 48 px square (3 by 3 squares) per source; standing against a statue is inside it. The idea: one token
  per firing source in a new observation key (additive: schema +1, `OLDEST_OBS_SCHEMA` unchanged), with the frames
  until it can fire (its timer; 0 = may fire this frame), whether Link is in its safe square, its position relative
  to Link, and whether the room's fireballs are the person's. The tokens are known from RAM (`Statue_FireballTimers`,
  `IsPersonFireballsEnabled`, the room's layout id), so nothing is guessed; a network then can learn to hug a statue
  or cross between volleys. Measured Nov 26 (`scripts/experiments/r48_statue_hits.py` on express chains, 100 runs
  from each dungeon entrance, seeds 0-99, `--act model`; **new** = `2.0.0.15+@darknut=gen1-darknut/s1r+@walkers=
  gen1-walkers/s1r+@overworld=gen1-overworld/s1r2` with the boss teachers `gen1-boss-digdogger/s1r3`,
  `-aquamentus/s1r`, `-manhandla/s1r`, `-gohma/s1r`; **old** = `current`, 2.0.0.15). A hit is a `$55` within 16 px
  of Link vanishing on the frame his health drops; a death counts for the fireballs when the visit's last hit was
  one. Per room, visits / hits / hearts to fireballs (a visit) / deaths in the room (a fireball's last):

  | Room | new | old |
  |---|---|---|
  | 5:0x24 (Digdogger) | 79 / 147 / 73.7 (0.93) / 14 (6) | 44 / 65 / 32.6 (0.74) / 6 (5) |
  | 7:0x69 | 108 / 23 / 11.5 (0.11) / 3 (1) | 117 / 15 / 7.5 (0.06) / 1 (0) |
  | 7:0x39 | 100 / 28 / 14.0 (0.14) / 0 | 116 / 25 / 12.5 (0.11) / 0 |
  | 7:0x1c (Digdogger) | 19 / 23 / 11.5 (0.61) / 4 (1) | 98 / 233 / 116.9 (1.19) / 7 (5) |
  | 7:0x0c | 15 / 1 / 0.5 (0.03) / 0 | 91 / 0 / 0 / 0 |
  | 6:0x58 | 100 / 151 / 75.7 (0.76) / 0 | 100 / 143 / 71.7 (0.72) / 0 |
  | 8:0x5e | 100 / 127 / 63.6 (0.64) / 0 | 100 / 202 / 101.2 (1.01) / 0 |
  | 8:0x3e | 100 / 109 / 54.7 (0.55) / 0 | 100 / 173 / 86.8 (0.87) / 1 (0) |
  | 9:0x06 (person attacked) | 7 / 4 / 0.5 (red ring) / 0 | 10 / 8 / 1.0 / 0 |

  Per 100 runs from the entrance, hearts to fireballs (deaths with a fireball last, of all deaths): Dungeon 5 new
  73.7 (6 of 35), old 32.6 (5 of 61); Dungeon 7 new 37.6 (2 of 94), old 136.9 (5 of 39); Dungeon 6 new 75.7 (0 of
  69), old 71.7 (0 of 57); Dungeon 8 new 118.3 (0 of 0), old 188.0 (0 of 3); Dungeon 9 about 1 (9:0x66's person was
  never attacked). About half a heart to a heart a visit in every four-statue room, rarely the killing blow (8 of
  1000 new runs, 10 old): the cost is the hearts carried into later fights. The four-statue rooms where Link fights
  fired 9 to 21 fireballs a visit (all sources together); the safe square held shots back mostly in 8:0x3e (about 2.5
  a visit) and 7:0x69 (about 0.8), almost never elsewhere. Measure again on the next team before building it.

- **WAIT with a direction, for the next retrain (2.0.2.0)** (the owner, Nov 26): "turning in that direction and
  stopping is what I mean by wait; it will move him sometimes by more than a pixel or two, that's fine." WAIT D
  presses D for one frame (Link turns to face D, moving a little) and then holds no buttons; WAIT toward the way Link
  already faces is today's plain WAIT, so no separate undirected WAIT is needed. It is the way to turn and hold the
  shield without a sword swing (today the only way to turn in place is a swing, which drops the shield: the "attacks
  thin air" habit). Lengths: the owner's idea is two, 0 ("look this way") and 4 ("look this way and really wait"), or
  today's lengths shifted down to 0, 4, 8, 16; or something else, decided from use. Today's networks never trained a
  direction for WAIT (the mask's WAIT-direction row exists and is unused), so it is a switch for the new generation
  only. How WAIT is used today (the lead, Nov 26, from recorded replays; "frames" = to the next decision, median):

  | Where | Team | Decisions | WAIT share | WAIT 4 / 8 / 16 / 32 (of WAITs) | Frames per WAIT 4 / 8 / 16 / 32 | MOVE 4 / 8 / 16 / 32 |
  |---|---|---:|---:|---|---|---|
  | overworld, every leg (450 runs) | new teachers | 84,236 | 0.6% | 8% / 39% / 44% / 8% | 5 / 9 / 67 / 87 | 27% / 36% / 16% / 21% |
  | overworld, every leg (450 runs) | 2.0.0.15 | 97,492 | 5.8% | 29% / 29% / 11% / 31% | 5 / 2 / 2 / 2 | 42% / 23% / 12% / 23% |
  | dungeons 5-9 from the entrance (500 runs) | new teachers | 345,602 | 5.9% | 69% / 15% / 15% / 2% | 5 / 9 / 17 / 31 | 49% / 26% / 9% / 16% |
  | dungeons 5-9 from the entrance (500 runs) | 2.0.0.15 | 349,580 | 2.9% | 63% / 25% / 10% / 2% | 5 / 9 / 12 / 33 | 31% / 29% / 18% / 21% |

  WAIT 4 dominates in the dungeons and WAIT 32 is rare (2%), which supports shifting the lengths down. The previous
  team's long overworld WAITs end after about 2 frames (an interrupt already in force, such as a monster near), so on
  the overworld its WAIT acted as a 2-frame pause; the new overworld teacher's long WAITs run into transitions (67
  and 87 frames). Measure again on the finished 2.0.1.0's saved 1000-run replays, per room, before choosing.

  **Built (Act58, Nov 28, branch `act58`; action schema 4):** WAIT takes a cardinal direction and the lengths 0, 4, 8,
  16 (the owner's "shift down"; MOVE keeps 4, 8, 16, 32: the one duration head indexes each kind's own lengths,
  `zelda::actions::durations`). WAIT D presses D on its first frame only (Link turns; he moves a pixel or two where
  the way is open), then nothing for its length, then the closing frame of no buttons every action but a MOVE keeps:
  WAIT D 0 is 2 frames, WAIT D 4 is 6. Toward Link's facing it presses nothing (WAIT 0 is the closing frame alone);
  a text `WAIT 8` without a direction is that one (`Action::resolved`, played and reported with Link's facing). The
  turning frame is watched for interrupts like any other. The mask offers WAIT toward the facing always and another
  cardinal where one frame of it is a turn the game takes (`actions::wait_turns`: not in a Like-Like's hold, not
  dropped in a border band, not into a doorway, a door or out of the room, no Armos or gravestone square ahead); in a
  shove still no WAIT (Noops52's mask unchanged). A 2.0.1.x network (schema 3) is refused, not converted.

- **2.0.2.0's scope, decided Nov 28 evening** (decisions 2026-11-28 "What goes into 2.0.2.0"): every entry below
  marked "for 2.0.2.0" is in, with these changes: keys are granted only when no key of the room's own (a drop or a
  treasure) can still come; 8x4c gets no arrows (ARROW masked, crossed by the owner's line: a bomb north, round the
  blocks, sword through the Pols Voices in the way) and no rupee top-up; 1x35's floor is 3, not 1; the clump spot is
  an experiment from the 2.0.1.x networks first; the Goriyas' throw inputs become full observation members and the
  blue Wizzrobe gets hints a player could learn (justified afterwards); a knockback input (where the shove lands)
  beside today's mask. Out: statues, 9x16 northbound (the no-ring retrain), the no-ring measure. Training speed first.
- [x] **A teacher's checkpoint accepted on its health, not success alone, for 2.0.2.0** (the owner, Nov 28: "Should
  we also be checking teachers for random walks (aimless walking) before training the full models? I.e. not just
  success rate, but wasted movement may need to be a secondary metric we check when accepting which iteration to use
  for a teacher."; round40.md §7d: two gen1 teachers shipped after a late collapse). **Built** (TeacherCheck58,
  Nov 28; docs/lab.md "A teacher's health"; decisions 2026-11-28 "A teacher's checkpoint is judged on its health"):
  training logs per start room the shares of long tails, long post-kill times and long aimless walks beside success;
  `python -m triforce.lab.health RUN` judges every saved checkpoint against each room's best so far and names the
  last healthy one; `lab.train` writes `health.json` when a run ends, and every teacher consumer (the teacher term,
  the rehearsal, `lab.record`, stage 2's recording and imitation, `r40_hit_data`, `eval-batch --teacher`) refuses a
  flagged checkpoint without `--allow-unhealthy-teacher` and records its health. On gen1 it flags exactly the
  Aquamentus and Ganon finals and passes their it675 / it720 and the other twelve.
- **Bombs: no priming, for 2.0.2.0** (the owner, Nov 28): "I want to stop editing memory to 'prime' bombs." Today a
  wall that needs a bomb Link doesn't have gets one written into the bag up front (`zelda::cheats`, `wall_grant`),
  and taken back if unused (seed 817's 9x17 and 9x20: a bomb for about a second, never used). Instead: write nothing
  up front and unmask the BOMB action with zero bombs; when the network picks BOMB with an empty bag, the library
  then adds the one bomb and plays the action. A BOMB with zero bombs is legal **only where a bomb is required to
  progress**: test that, and backtest once at the end of 2.0.2.0's training (every replayed decision with BOMB
  legal at zero bombs is at a required wall) that it leaked nowhere. Memory is then edited only when it matters.
  - **Keys**: probably less relevant (in a locked room without the key, the key is simply needed); when building
    this, test whether a key is ever granted and taken back unused, as bombs are, and fix it the same way if so.
  - **Rupees for arrows: the same, no priming** (the owner, Nov 28: "At 0 rupees in the ghoma fight, unmask arrow
    firing, at 0 rupees and an arrow action, add the cheated rupee at that point, so we never add 1 then take it away
    if not used"). Investigated (the lead, Nov 28): the fights do get their rupees today, primed: `zelda::cheats`
    tops Link's rupees up on entry to the room's `requires_rupees` while the monster its arrows are for lives (Gohma
    6x1c: 2, the route's reserve of 1 and a shot; Pols Voice 8x4c: 9; Ganon 9x42: 1, the silver arrow) and takes back
    what is unused on leaving. Instead: write nothing up front; in those rooms, while the monster lives, ARROW is
    offered at 0 rupees (the game refuses it at 0, asm:Arrow_Wield), and an ARROW at 0 grants the 1 rupee, then plays.
    The shops (0x44's arrows, 0x34's food; `requires_rupees` 80 and 60) are a purchase, not an arrow: check them when
    this is built.
  **Built (Econ58, Nov 28; docs/architecture.md "Cheated items"):** nothing is written up front any more. BOMB is
  offered with an empty bag (`zelda::cheats::CheatLedger::on_demand`, `Session::set_on_demand`; a replay's MASKS
  names it `on-demand`) only at the route's wall while it is the objective's target, and in Dodongo's and
  Manhandla's rooms while the boss lives (Manhandla keeps the rule: the owner's Nov 23 "we always kill Manhandla with
  bombs"); choosing it writes the one bomb in and plays it, one cheated bomb, nothing ever taken back. Keys: the
  grant waits while the room's own key can still come (`cheats::room_key_pending`: the room item, lying, appearing on
  the clear or carried; no monster drops a key, asm:Drop_ItemTable): that was already the rule, now named and
  tested; a key grant taken back unused is counted (`CheatLedger::returned`) and the d3first walks assert none.
  Arrows: Gohma's and Ganon's rooms are game.yaml `arrow_weapon` (their `requires_rupees` gone); ARROW is offered on
  demand at 0 rupees while the boss lives (both steps' `rupee_reserve` 0 after the fable review: Gohma's reserve of
  1 for Ganon went, Ganon's arrow comes on demand too), the rupee written in when it is chosen. The shops keep their
  top-up (a purchase). 8x4c: `arrows: false` on its step, no `rupee_reserve`, no `requires_rupees`. Round 40's
  `wall_grant: objective` went with the priming. Backtest: `scripts/on_demand_backtest.py` (to be run on 2.0.2.0's
  training replays). Smoke on econ58 with the 2.0.1.2 team (24 runs from power on, seeds 0-23, `--act model`): 4
  wins; cheated bombs per run 0-8 (mean 3.2), all at route walls or Dodongo/Manhandla; no cheated key or rupee; the
  backtest found 129 decisions with BOMB legal at 0 bombs (1x53 28, 3x4d 31, ox2c 20, 7x1a 8, 7x19 7, 2x0e 10,
  ...), every one at a required wall or a weapon room's living boss, and none with ARROW at 0 rupees.
  After the fable review (Econ58, Nov 28): `Session::act` writes the unit only where the mask allows the action (a
  lenient caller's masked BOMB lays nothing) and takes it out again if the action fails; a bomb is the wall's only
  where the new bomb fell (`bombs::new_bombs`: a weapon bomb laid while the wall's blasts counts against a budget);
  the loader refuses a step that skips a key room's key while leaving by a locked door (the key wait would never
  end) and `requires_rupees` on a dungeon room; ARROW on demand at 0 rupees only, both arrow bosses' reserves 0;
  no BOMB on demand once a Dodongo has swallowed his second bomb (`Dodongo_ObjBombHits` $437: he dies 160 frames
  later); `CheatLedger::returned` is reported (terminal info and training metrics `returned/<item>`, eval records,
  the backtest's take-backs from EDITS); a wall room whose budget is spent names `bomb-cap` beside `bomb-targets`.

- **Bombs: a most-used cap beside the floor, for 2.0.2.0** (the owner, Nov 28: "We have a bomb minimum, which is
  fine, but I also want to add a 'use at most x bombs'"). A room step gets a cap on the bombs Link may use there
  beside today's floor (`treasure_below`, `if_bombs_below`, `bomb_reserve`). **First Factor (3x5b): keep the floor of
  2 and use no more than 2**, and fight the room only when Link comes in with **6 or fewer bombs, 5 or fewer after
  the bomb for the doorway** ("only fight the room if at 6 or fewer bombs on entry, 5 or fewer after dropping the bomb
  for the doorway"; today's floor is 7: `treasure_below: 8`). Not for 2.0.1.x.
  **Built (Econ58, Nov 28):** a list in the route's `bomb_rules` (`bomb_budgets: [{level, room, cap, floor}]`, not a
  step key: the rooms' steps live in blocks d2first shares). In a budget room BOMB is a weapon (`free`) for at most
  `cap` bombs a visit, never with `floor` or fewer of Link's own (the floor replaces the route reserve there); the
  wall's bomb and the 10th kill's are neither counted nor capped (the wall's is progress, the 10th kill's pays itself
  back); `wall_only` and `treasure_wall_only` give way, `fights_only` holds. First Factor 2/2 (3x5b left `wall_only`,
  so its fight may now use 2 weapon bombs: the owner's "allow no more bombs used than 2"); its fight floor is
  `treasure_below_rooms` 7, judged with the doorway's bomb counted back in (in with 6: wall, 5, fight; in with 7:
  wall, 6, cross). **Corrected (the owner, Nov 29, built Walk58):** "This was supposed to be SECOND Factor. Not
  first": the 2/2 budget is 3x59's (Second Factor; its floor replaces the step's reserve of 5 in the room); 3x5b has
  no budget again, `treasure_wall_only` holds its last pass (no weapon bomb), its floor of 7 stays.
- **The clump spot, for 2.0.2.0** (the owner, Nov 28): "gently push the agent to the clump spot in rooms where it
  makes sense, like the blue lagoons" (Blue Lagoon 1 and 2, 8x5e and 8x3e; `docs/owner/darknuts.md` for the spot
  where Darknuts bunch). A small shaping term toward the spot, not a rule; which rooms is the lead's call with the
  owner (the Olive Garden, 5x64, Second Factor are candidates). Not for 2.0.1.x.
- **The Breakfast Room (4x32): up to 2 bombs, never below 5, for 2.0.2.0** (the owner, Nov 28): "allow up to 2 bombs
  to be used in the breakfast room, not dropping below 5 bombs. You are trying to hit one bomb on both the like like
  and the zol as you enter, near the top. Then another bomb opportunistically if the other zol lines up. It's a lot
  of swings to get the Zol -> gel down. But really it helps if sword locked due to bubble." A cap of 2 (the "most
  used" cap above) with a floor of 5. Not for 2.0.1.x.
  **Built (Econ58, Nov 28):** `bomb_budgets` 4x32 cap 2, floor 5 (like-like plays BOMB as `free` in the room).
- **Aquamentus: one bomb each, for 2.0.2.0** (the owner, Nov 28): "allow 1 bomb to be used on both aquamentus": 1x35
  and 7x2a, a cap of 1. The floor in 7x2a: **3**. The floor in 1x35: **3** (the owner, Nov 28 evening: "only use a
  bomb if we are at 4 or more [...] we do need to save more bombs for the run"; the lead's route reading had given
  1: after Dungeon 1 only ox2c's rock wall needs a bomb before 2x1e's treasure). Not for 2.0.1.x.
  **Built (Econ58, Nov 28):** `bomb_budgets` 1x35 and 7x2a cap 1, floor 3 (boss-aquamentus plays BOMB as `free`
  there).
- **9x61 (Patra 2): skip its key, for 2.0.2.0** (the owner, Nov 28: "link goes after the key, but it's not needed. In
  the next retrain make sure that key is skipped"; seed 817 in 2.0.1.0's eval fetched it, 245 frames, and still held
  it at Zelda). Inspect817 (Nov 28): the key is never spent after it (`r40_route.py ledger`: step 279 "+1, left at the
  end 1"); stretch `patra-61`'s clips line has `treasure: skip` but `patra-61n`'s does not, so the way back takes it.
  The change (d3first only): `treasure: skip` on `patra-61n`'s clips line, and on `patra-61` plain and `patra-61n`
  plain; `R40[268] = ('9:0x61', 0)` in `scripts/experiments/r40_route.py`; `r40_route.py check`/`patch` for the states
  after step 279 (keys 1 → 0). Not for 2.0.1.x. **Built (Patra61, Nov 28):** steps 268, 269, 279 and 280 all skip
  it; the 11 states of steps 281-291 (`9_51s`, `9_41s`, `9_31s`, `9_30e`, `9_67cave`, `9_04c`, `9_03e`, `9_77cave`,
  `9_52c`, `9_42s`, `9_32s`) set to keys 0 and rehashed in `d3first_walk.json`; the ledger ends at 0 keys, never
  below 0, identical to the list; `entry_states audit` 1318 states, 0 problems. `check` also lists 18 older states
  one key below the ledger (4_60cave; Dungeon 5 steps 136-144; Dungeon 7 steps 171-177), left for the lead.
  **Re-walked (Walk58, Nov 29):** every `d3first` state but `9_32s` walked again on 2.0.2.0 (`entry_states walk` from
  power on to 0_37c_v2, then the six segments from the walk's own dungeon exits). `r40_route.py check` (now also
  containers, items and each key room's taken flag) agrees on keys at all 284: the 29 key-short states fixed (D4's 7:
  the walk had opened 4x31's N key door crossing W→E, now refused by `step_accept`; Dungeons 2, 5 and 7: the segment
  starts set the Moldorm's key), 9x61's key and flag left through Dungeon 9. Open: the D4 map (the walk no longer
  picks up 4x21's map; maps are no objective; steps 47-79 hold $668 4/5, the D2 start sets it); `9_32s` is still
  round 44's patched file: the walk does not end Ganon (14 attempts) and `r29_demos.py ganon`'s rule is masked under
  action schema 4 (off the grid at decision 27 only MOVE W 16, SWORD W and BOOMERANG are offered, its WAIT is not).
- **The 10th-kill bomb stays; one room is exempt** (Inspect817 found it, the owner decided, Nov 28): "Generally
  speaking the 10th streak is unimpeachable [...] However we need a way to disable the '10th bomb slot' in rooms where
  no human would choose to do it. [...] only PERFECT play will kill a wizzrobe several rooms later to get the bombs, so
  we simply shouldn't bomb for the 10th in that room": 9x62 (seed 817 spent 2 bombs there and lost the armed drop at
  the next room's first hit). No per-chance limit. Being built now (RupeeTenth): a route-data switch per step, set
  on 9x62. **Nov 29 (the owner, built Walk58):** "Disable bombs in the Belfry too": 6x58 (Belphry) in `tenth_off`
  beside 9x62.
- **Off the grid, a press across Link's line where the game carries him elsewhere, for 2.0.2.0** (Inspect817 found
  it; the owner, Nov 28: "2.0.2.0 is the right place to tighten that"): MOVE W is offered 3 pixels off the grid though
  the game walks Link back to the grid point (N), where W is blocked (asm:Link_ModifyDirOnGridLine). The mask offers
  such a press only where its direction is walkable from the grid point Link is carried to.

  **Built (Act58, Nov 28, branch `act58`):** `GameView::can_link_move` off the grid, outside a doorway and with no
  ladder out, tests a press across Link's line as a press on the grid point the game carries him to
  (`can_link_move_at`: case 6 back to the point he left, else on in his facing). Tested against the game
  (`crates/zelda/tests/wait_turn.rs`: every interior grid point of 1:0x44 and 0:0x1f, Link 2 frames off it, MOVE W
  and E offered exactly where holding them moves him that way). **Census** (the owner's check, "stuck rooms or
  similar"; the r41-int build against this one on the same states, the mask without route narrowing): every
  `d3first` entry state (285) loses nothing (they are on the grid); on 2.0.1.2's 1000-run replays (25 runs of each of
  the 18 segment folders, 503,937 decisions) 72% of decisions are off the grid and 25.0% lose at least one MOVE
  (175,175 directions; from 15.4% of decisions in d6 to 33.9% in post-d8; most in 4:0x32, 4:0x31, 9:0x10,
  9:0x14). **No decision is left without a real MOVE** (the all-four fallback never newly fires: the press along his
  line stays offered, and with it the walk to the grid point). 2.0.1.2 chose a now-removed MOVE in 20,564 decisions
  (4.1%); played, 20,551 of them moved Link nowhere that way. The other 13: 8 a tile changing under the action (in
  0:0x2c, 0:0x34 and 0:0x05 the tile map changed within its frames) and 5 squares half floor, half water (1:0x33 S
  from (152, $6D) and N from (168, $A5), 5:0x47 S from (40, $5D)): going up or down the game's collision test takes
  the higher of the two columns' tiles, water, and with the ladder it lays the ladder and walks Link onto it
  (asm:Tile_GetAtObjOffset, asm:Link_EndMoveAndAnimate@CheckLadder), where `GameView::lays_ladder` wanted water in
  both columns and the model held a wall (2.0.1.x's mask refused those MOVEs on the grid already; the off-grid press
  was the only way and the new mask had closed it). Fixed (Nov 29, the fable review's "phantom walls"): the ladder is
  laid on the tile the test found. The one consequence found in the scripts: the tests' route walkers and the darknut
  fighter (r40_darknut_fighter.py) lined Link up with a sideways press (the game walks him to the grid point first),
  and stood still forever once it was masked (0:0x50, 0:0x51, 3:0x7c, 5:0x05's stairs); they now plan from the press
  point (`GameView::press_tile`), as the observation's target does, and the pushes (a push block, the secret Armos
  and gravestone) are judged from it too (`GameView::press_point`).

  **The fable review (Nov 29, "ship after fixes"), fixed:** WAIT D is offered only where its frame turns Link
  (`attack::step`'s next facing is D, no doorway entered): off the grid a press across his line walks him on and is
  the grid-point skip's priming press (`MOVE s 8`, `WAIT perp 0`, `MOVE s` clipped walls); not in a doorway at all (a
  press across walks him along it, a turn back can take him out of it, on the screen edge out of the room); nor where
  the frame lays the ladder. Trials (guard, planner, the hit head's `--try-others` labels) judge an action on at least
  4 frames (`session::MIN_TRIAL_FRAMES`, the lead's decision). Demo files name their action schema and a mismatch is
  refused; replays are version 5; `Action.to_indices` refuses a plain WAIT. Two more places where the model and the
  game disagreed, found by the wider off-grid scan: a cave mouth is entered only going up (from the side its tile is
  a wall: 0:0x1f), and water ahead with the ladder is a move on the room bound too (1:0x33 N from (96, $5D)). The
  target observation walks from the press point's tile (`GameView::press_tile`; from Link's own tile where that takes
  no step, his distance unchanged): on 90,930 decisions of 2.0.1.2's census replays (5 per directory) the blank
  one-hot (off the target, reachable) fell from 521 (225 off the grid) to 322 (26 off the grid).
- **The observation's rupees read the raw count, for 2.0.2.0** (the lead's audit, Nov 28; the owner: `InvRupees`
  only where the game checks it, the purse everywhere else): `observation.rs` RUPEES, RUPEES_SPARE and RUPEES_FEW
  read `InvRupees` ($66D), so while a count runs (0x0f's 100 rupees: 200 frames) the network sees the purse climb one
  at a time. For the next retrain they read the purse (`InvRupees` + `InvRupeesToAdd` − `InvRupeesToSubtract`), with
  an observation schema bump (it changes what the columns mean, so not inside 2.0.1.x: it would refuse every
  2.0.1.x network). **Built (Obs58, Nov 28, branch `obs58`): observation schema 11, docs/observation-2.0.2.0.md.**
- **No red ring, two retrains from now (2.0.3.0)** (the owner, Nov 28): "I think we are covering up real problems
  getting the red ring. It's counter to our speedrun goals (no speedrunner gets it), and it allows sloppy play from
  then on. We are adding to the backlog that in TWO retrains from now, we are removing the red ring. This will not be
  the next retrain, but the one after that." d3first leaves out the ring stretch (9x16 S → 26, 27, 17, 07, the ring
  cellar and back: 71.8 s in seed 817). Inspect817's estimate for seed 817 without it (the same hits recounted at the
  game's own damage, no ring = 4× the red ring's): Link dies in 9x10 (Reverse C) on the fifth Wizzrobe hit; the
  network's Patra habit (inside the eyes, stabbing the centre: half a heart a touch with the ring, 2 without) would
  not survive either. The retrain without the ring trains under full damage and should learn the cleaner play
  itself; what 2.0.2.0 can add is the measure: its Dungeon 9 runs recounted at no-ring damage, to see beforehand
  whether the Patras and 9x10 are getting clean enough.
  **The route is built (Dec 3, branch `route65`; not walked):** `d3first` crosses 0x38 W → N once (0x47's heart left: "skip the
  walk south for the extra heart between d8 and d9, the route lines up"; 14 containers into Level 9) and 9x16 once,
  W → N; 275 steps (292). Walked in the real game by its objective from the door out of Level 8 to the ending, both
  ways (`crates/zelda/tests/d9.rs`, the `d3first_without_the_ring` tests). What 2.0.2.0's candidate's whole games
  say (2,000 games, `a4-dig-s1-1k` and `-s2-1k`): the two snips are 1:47 of a finished game (the ring stretch 68-78 s,
  0x47 29 s); finished games lose 7.7-8.0 hearts after the ring cellar at the ring's damage, about 31 at the game's
  own, so 3 and 6 of the 315 and 317 would still finish on the same hits; 44-46% of arrivals at 9x16 from W hold 3
  bombs or fewer (on today's reserve of 3 there; 4 from 9x55 on the new route). **Waits for the walk** (a queue job,
  after 2.0.2.0 lands): 39 doors from 0x28 to Zelda's room hold the old route's Link (15 containers, the old walk's
  bombs and kills) and 16 are no door of the route any more (`entry_states.pending_walk`; pinned in
  `tests/test_entry_states.py`); a task that would start from one is refused (`inputs.check_pending_walk`). Then the
  tracks and demonstrations of those doors, `heart_value.d3first.json` (realigned without a fit: `pending_refit`
  from step 229), `chain_hp.d3first.json`, the lab's yardstick and reference.
- **The slot-1 Gibdo or Stalfos is a hidden non-carrier: hide it, for the next retrain (2.0.3.0)** (the owner, Nov
  30; 2.0.2.0's teachers were already training). Today `is_bomb_carrier` (`crates/zelda/src/bomb_windows.rs`) leaves
  out the Gibdo or Stalfos in object slot 1, which the game gives no random drop (it carries the room item,
  asm:Drop_SetUpItem), so the observation's `bomb_carrier` column and the route's carrier targets mark every other
  one and never that one. The owner: "That's actually hidden knowledge to the player and should be hidden knowledge
  to the agent." The rule:
  - **The room has no carried treasure when Link enters** (the monsters carried none, or Link took the treasure on
    an earlier visit without killing them): every Gibdo or Stalfos of the room is treated the same, the slot-1 one
    included. A player can't tell which one can't drop bombs, so the network isn't told either.
  - **A Gibdo or Stalfos is carrying a treasure when Link enters** (a key, say, visible on it): that monster is known
    not to be a drop carrier for the whole visit, even after the treasure is taken, because a player saw it carry
    it.
  - Build: the entering state decides (the watch or the objective remembers "carried on entry" per visit); the
    `bomb_carrier` column, the carrier targets and Metric B (`bomb_carrier_window`) use the same answer. Tests: a
    Gibdo room with a carried key (slot 1 excluded the whole visit, after the pickup too), one whose treasure was
    taken on a previous visit (all Gibdos carriers), one with no treasure.
  - **The video's highlight follows the same rule** (the owner: "make sure the 'knows vs doesn't know' properly
    reflects with the golden highlight"): in a room entered with a key carrier, the carrier is not highlighted for
    bomb drops; in a Gibdo room entered with no carried treasure, every Gibdo is. Today the video highlights all
    but the slot-1 one, the observation's answer: fix it with the observation, so the two stay one definition.
  - **Built (Carrier65, Dec 3, branch `carrier65`; merged in `int70`, nothing walked or trained): observation schema
    12, docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)" §6.** The watch remembers the treasure seen on the slot-1
    monster for the visit
    (`zelda::watch::Watch::treasure_carrier_seen`); `zelda::bomb_windows::is_bomb_carrier` leaves the slot-1 Gibdo
    out only then, for the column, the carrier targets and Metric B alike; the video needed no change of its own (it
    rings the targets a replay recorded) and is tested on a recorded run. A Stalfos is drop group 1, never a bomb
    carrier, so its rooms read as before. `OLDEST_OBS_SCHEMA` 12: every 2.0.2.x network is refused, the generation
    retrains.
- **Bomb-wall rooms that are also fights: the wall's bomb as a weapon, for 2.0.3.0** (the owner, Nov 30): "Rooms
  where we need to bomb a wall to go through AND kill enemies we should try to train the bomb drop to kill more
  enemies instead of clearing the room then dropping the bomb. Best example is 1x53 but there are others too. The
  right way to fight that room is to push hard north, drop the bomb to open the wall (hopefully kill stalphos with
  the bomb too) and fight stalphos while waiting for the bomb to go off." Today the network clears the room, then
  walks to the wall and bombs it. The goal: lay the wall's bomb early, from the wall's spot, catching monsters in its
  blast, and fight beside it while the fuse runs, so the bomb does double duty and the room takes less time.
  - **First, the owner's take** (the owner: "I want to create a replay of this for you before we do that one, so
    remind me"): **remind him to record 1x53 before this work starts**, and file it with `owner_takes.py add`. The
    take shows the line and the timing; it is compared against, not trained on, unless he says so (the solved-rooms
    rule).
  - Find the other rooms: every route step that both leaves through a bomb wall (`requires_bombs`, a wall the
    objective leaves by) and fights (`clear:`, a shutter, a treasure on the clear), on d3first.
  - Then the design (open): the wall's bomb rewarded for the kills it makes, the wall offered as a target during the
    fight, the order of the objective (FIGHT then MOVE today), demos from a scripted line like the owner's.
    Measured on time a visit and hearts lost, at equal success.
  - **Started (Wall65, Dec 3, branch `wall65`; nothing trained or walked: decisions 2026-12-03):**
    docs/experiments/wall-fights.md has the rooms (`python -m triforce.wall_fights rooms`: 3x5b's last pass, 1x53,
    9x56, 9x20 on the plain way), today's order and numbers, the game's rules, the designs and the one recommended:
    the wall first, as route data (`bomb_rules: {wall_fight_rooms}`; off then, 1:0x53 listed since Dec 5), then the
    fight under
    the fuse; a term for the wall bomb's kills (`reward.wall_bomb_kill`, 0; refused at load, so arm B is blocked,
    until the look-ahead's take-back for 5x24 lands: wall-fights.md §9, 5); the visit's wall bomb in the chain
    record (`wall_bomb_*`) and read from any replay (`wall_fights passes`). Scripted demonstrations of his line are
    allowed (Dec 3). The goal for this run (the owner, Dec 3, 1x53): "a reminder this run we want to try to get the
    agent to bomb the wall while enemies are alive, bonus if they hit enemies": arm A lists 1x53 alone and passes on
    success, hearts and frames a visit; `wall_bomb_laid` with `wall_bomb_laid_alive` >= 1 (the goal, which the switch
    all but guarantees) is a diagnostic and `wall_bomb_hits` / `_kills` the bonus. His takes, his answers to its six
    open questions and every measurement wait.
- **What the network is told that a player might not know: the audit's rulings, for 2.0.3.0** (the owner, Dec 3; the
  audit is `/home/leculver/zelda/2.0.3.0-scout.md` part (b), 23 items, read-only on `r42-int`; his rule, Nov 28:
  "Give as much info as possible, but don't cheat"). The rulings, by the audit's item:
  - **Item 3, the ringleader mark: removed.** "we are removing the ringleader mark, that's too much hidden
    knowledge". `entity_features` `ringleader` marked the monster in object slot 1 of a ringleader room (2x5E, 6x78,
    7x6A; asm:Secret_Trigger2Ringleader); `room_state` `trigger_ringleader` stays (a veteran knows the room).
  - **Item 5, a Leever under ground, and the Zora: hidden until they surface.** "zora too. He gets position when
    they surface." They join the Red Wizzrobe's rule (`obs.hidden_positions: last_seen`): where they were last
    drawn, nowhere before the first time. "Surfaced" is the first frame anything of them is drawn, the mound.
  - **Item 2, the heading of an object that is not drawn: hidden, Ganon aside.** No facing, no RAM velocity, no
    touch forecast for a Red Wizzrobe between appearances, a Leever under ground, the Zora before its mound.
  - **Item 4, the frame counter: replaced by the beat since a shot was seen**, in 2-frame steps, where a Blue
    Wizzrobe is in the room. **Ganon's room keeps the counter** (next entry).
  - **Item 6, the slot-1 Gibdo or Stalfos:** the entry above (decided Nov 30; branch `carrier65`).
  - **Items 7-23: kept as they are.** "The rest is as you say": the drop cycle behind `bomb_carrier` (item 7) is
    kept, the 10-kill streak, a room's treasure before it appears, bomb walls and the push block, the overworld's
    secret tile object as an entity, the secret trigger, monsters not yet on screen, the counted and watched values,
    the mask echoed into `link`, the route's targets, the secret Armos's MOVE, the whirlwind's index.

  **Built (Hidden65, Dec 3, branch `hidden65`): observation schema 12, docs/observation-2.0.2.0.md "2.0.3.0 (schema
  12)"** (one schema bump with `carrier65`'s; every 2.0.2.x network is refused, 2.0.3.0 retrains). Nothing was
  trained or walked. For the owner, found on the way and not changed:
  - **"When they surface": the mound, or fully out?** Built as the mound (a player sees it). Fully out would show a
    Blue Leever 47 frames later and hide it 112 frames sooner each cycle (a Red one 24 and 24), the Zora 32 frames
    later and 96 sooner.
  - **The engine's `enemy-near` interrupt reads RAM positions** (`crates/zelda/src/executor.rs`
    `FrameWatch::new`): a MOVE or WAIT ends early when a Leever under ground, a hidden Red Wizzrobe's old place or
    invisible Ganon comes within the interrupt radius, and `history` `interrupt_enemy-near` says so: one bit of a
    hidden position. Changing it changes how actions play (the walks and the tracks explored on them).
  - **Before its first appearance a hidden object's `entity_rel` row is geometry from the screen's top-left corner**
    (its position columns are 0): the Red Wizzrobe's rule since schema 6, now every Leever's for its first
    half-second to three seconds in a room.
  - **A FIGHT's targets in a Red Wizzrobe room are RAM positions**: a hidden Wizzrobe's is where it last stood, but
    for the one frame it has chosen its next place and is not yet drawn (asm:Wizzrobe_Red_State3Appear).
  - **Two RAM velocities that are not motion** (`entity_contact` `vx`, `vy` and their forecasts, drawn objects):
    the Zora's ObjDir is its body image (2 front, 3 back, asm:Burrower_Update), read with its state's q-speed as a
    walk to the left; a Red Wizzrobe never walks but keeps the q-speed `$20` of its init, read as half a pixel a
    frame along its facing. Wrong values, not hidden ones; one line each in `zelda::contact::velocity`.
- **DONE in 2.0.4.0 but for item 4 (his room's frame counter): Ganon's hidden position and heading reach the network** (the owner, Dec 3: "it's a big
  problem but that fight is going to be so annoying without it"; nothing of it is in 2.0.3.0, and nothing in 2.0.3.0
  may change his fight). The audit's findings (items 1, 2 and 4; file and line are `r42-int`'s):
  - **Item 1, his true position through the target.** While he is blue and not drawn the fight objective's targets
    are the tiles around his RAM position (`crates/zelda/src/objectives.rs:2651`, `ganon_tiles`:
    `GanonPhase::Scene | GanonPhase::Hidden => body(g.position.x, g.position.y)`, used at `:2150`); the `ganon` task
    observes the target (`specialists/ganon.yaml` `obs: {objective: true, target: true}`), so the `target` block
    (`crates/env/src/observation.rs:1714` `target_features`) points at him every decision, and the reward's shaping
    pays along the same wavefront (`crates/env/src/critic.rs:800`). The game: he walks a pixel a frame unseen and
    turns toward Link every 64 frames (asm:Ganon_MoveAndShoot,
    asm:Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded). The entity row already shows `last_seen`
    (2.0.2.0). `specialists/ganon.yaml`'s own note: "A rule with his position from RAM wins 20 of 20 [...]; from
    the screen alone 10-14 of 20."
  - **Item 2, his heading while invisible.** `facing_*` (`observation.rs:1495-1499`, ObjDir whatever `visible`
    says), `entity_contact` `vx`, `vy` (`observation.rs:1003`, `crates/zelda/src/contact.rs:64`) and the forecasts
    built on them (`contact_*`/`closest_*`, `entity_threat` `soon_*`/`near_*`: his true velocity from the last-seen
    position). He moves by ObjDir while hidden (asm:Ganon_MoveAndShoot); with item 1 fixed the heading and the
    64-frame turn rule add up to his track. Schema 12 hides this for every other hidden-position type
    (`zelda::object_rules::hides_heading` leaves Ganon out).
  - **Item 4, the frame counter in his room.** `room_state` `frame_phase_64` is his fireball's beat
    (asm:Ganon_MoveAndShoot: a fireball on `FrameCounter AND $3F` = 0), which a player has only after a fireball;
    and its parity with his `phase_time` (the frames to his jump after a sword hit) gives the side he jumps to (X
    `$30` on an even frame, `$B0` on an odd one, asm:Ganon_RandomizeLocation, asm:Ganon_StartXs), which nothing on
    screen shows: his position on the first frame he is invisible again. The objective names both spots because the
    state does not hold which ("the parity of the hit's frame"); the observation holds it. Schema 12 keeps
    `frame_phase_32` and `frame_phase_64` in his room only, as schema 11 read them.
  - **What a player would have instead.** Where he was last drawn (after a hit, both jump spots); a fireball born 4
    pixels right of him every 64 frames (asm:Fireball_Shoot); his rule (a pixel a frame, a turn toward Link every
    64 frames on alternating axes), which can be learned and walked forward in the watch (`zelda::watch`) from the
    last sighting or the newest fireball; the fireballs' beat counted from one seen, in 2-frame steps (the Blue
    Wizzrobes' `shot_beat_*` of schema 12, with a 64-frame period).
  - **The cost.** Retrain `ganon` (and the one network on 9x42). The target change needs no schema bump (the
    `target` block's columns keep their meaning; the replay's TARGETS role stays `monster`); the heading and the frame
    phase change what columns mean (a schema bump, with whatever else that retrain changes). The owner decides
    whether the reward's shaping may keep the true position ("look-ahead in training only") when the observation's
    target does not. **Items 1 and 2 are in 2.0.4.0** (the owner, Dec 9, after GanonScout's scout: MASK 81.0% won
    against OPEN's 74.3%; `obs.ganon_masked` in `specialists/d3first/ganon.yaml`, the target from the watch's predictor,
    the shaping on his true position, docs/observation-2.0.4.0.md §2); item 4 stays (the frame phase is what the
    predictor's jump-spot parity reads). Pinned on 2.0.4.0's code: `tests/test_obs_schema12.py`
    `test_ganons_room_reads_as_recorded`; the switch off: `crates/env/tests/hidden.rs`
    `ganons_room_is_observed_as_schema_11_observed_it`.

- **The blue Wizzrobe's movement as an input, for a later retrain** (the owner, Nov 27: "Leave it out [of the
  shooter key] but add to the backlog to investigate later. [...] the blue wizzrobes are less interesting in when
  they fire but when they change direction. [...] Typically chasing a blue wizzrobe is safest. They seem to have a
  clear movement pattern."). Today `entity_shooter`'s rows are 0 for the blue Wizzrobe `$23` (Shooters49: its shot
  depends on its walk and teleports). Its movement (zelda-asm/docs/enemies.md "Wizzrobe", `asm:Wizzrobe_Blue_WalkOrTeleport`,
  `asm:Wizzrobe_Blue_TurnTowardLink`, `asm:Wizzrobe_Blue_ChooseTeleportTarget`) is almost all known from RAM: the
  walking phase's length (`ObjTimer` = `Random,X` OR `$70`, set when the phase starts), the 14-frame stand before a
  teleport try, the next turn toward Link (every `$40` walking steps of `Wizzrobe_ObjBlueTurnCounter`, 128 frames,
  axis by its bit 6, alternating, flipped by each teleport; the new direction from Link's position on that frame),
  the turn on landing, the bounce off walls and the straight teleport through blocks and water. Random: only the
  phase length when a phase starts (short ~100 or long ~230 frames, even odds) and the teleport's diagonal (one of
  four, taken only if its target tile is walkable). An input per blue Wizzrobe: frames to its next turn and that
  turn's axis, frames to its stand / teleport try, teleporting or not (and the walkable candidate landings). Measure
  first how many hearts blue Wizzrobes take on the then-current team (Wizz50, Nov 27, 2.0.0.15 vs the first new team
  in 6x38: touch 1.07 vs 1.48 hits a visit; 9x05 magic 0.85 vs 1.71). **Built for 2.0.2.0 (Obs58, Nov 28, branch
  `obs58`): `entity_wizzrobe`, schema 11, docs/observation-2.0.2.0.md "Blue Wizzrobe": what a player sees and can
  learn (its phase, the frames walked and the chance its stand comes, the walkable landings, the landing while it
  teleports, the next turn once one was seen), never the drawn phase length, the drawn diagonal or the counter before
  a seen turn. The hearts measure was not taken.**

- **Decisions during a knockback, for the next retrain** (the owner, Nov 27). Noop51's census: decisions are handed
  out mid-shove (a hit interrupts the running action on the shove's first frames); the game ignores directions then
  but reads A and B (419 attacks chosen mid-knockback, all effective). For 2.0.1.x (Noops52; the owner's final call,
  Nov 27, replacing the WAIT first briefed): during a shove the mask offers the attacks and exactly one MOVE, in the
  shove's direction, with the duration whose ordinary walk covers about the shove's distance (`$20` pixels: MOVE 16;
  a wall-shortened shove a shorter one), and no WAIT; that MOVE plays until the shove ends, so the next decision sees
  where Link landed (docs/architecture.md, `GameView::link_shove`, `Executor::run_shove`). The owner's reasoning: a
  WAIT that carries Link 32 pixels teaches the network that WAIT sometimes moves him; a MOVE in the shove's direction
  has the outcome a MOVE normally has. One behaviour, committed for this model; revisit at the next retrain. The
  owner earlier: "the problem with letting link
  move after the shove is that the agent sees the state of the world during the shove, not at the end of the shove.
  So he's choosing to move from a position that he won't start walking from. I feel like there's a bigger fix to
  this in the next retrain." Ideas: the observation says where the shove lands and how many frames are left
  (`ObjShoveDistance` $D3, 4 px a frame, cut at an unwalkable tile on the grid); or a hit is an interrupt that
  returns at the landing, with the mid-shove attack as its own decision. **Built for 2.0.2.0 (Obs58, Nov 28, branch
  `obs58`): the first idea, `link` `shove_land_dx`, `shove_land_dy`, `shove_frames` (schema 11,
  docs/observation-2.0.2.0.md); today's mask stays.**
- **Kills timed to the drop cycle, for 2.0.4.0 or later** (the owner, Dec 4, watching 2.0.2.0's best run: "link
  doesn't go for kills with anticipation. For example, in 7x1a this is a good room to line up kills onto the global
  counter to try to get bomb drops. There's 3 red goriyas in the room, and we hit the bat cave below during it. This
  is a solid 1-2 opportunities to kill OTHER monsters until we are on a 0, 5, or 7 then try to kill a red goriya.
  Getting a drop in this room would usually completely skip 0x1b which is a big time waster and difficult room."
  "How would we design training to teach the model to understand 'I'm close to a bomb drop cycle, killing 2 enemies
  then a bomb dropping one would net bombs'?"; "Put this on the backlog for 2.0.4 or beyond"). Today the network is
  told only a one-step answer (`bomb_carrier`, the carrier targets: this monster's kill now drops bombs). The lead's
  view (Dec 4): not impossible, a two- or three-kill plan over countable state (the drop cycle is LEARN-count, the
  audit's item 7, kept). Three pieces: (1) the input: per monster, kills until its next bomb column (fair: a player
  counts); (2) frequency: starts with the cycle one or two kills before a bomb column in rooms like 7x1a, since the
  game's natural rate is too rare to learn from; (3) the payoff, the open problem: a drop in 7x1a is worth skipping
  7x1b, the next room, which a single-room teacher never sees: bombs priced by their worth to the rest of the route
  (as `heart_value` prices hearts), or training on whole-game segments. Drops are a roll, so it is a bet, not a
  certainty. The measurement over 2.0.2.0's 1000 games (how often 7x1a was a kill or two from a bomb column, whether
  the carrier rule pushed toward the Red Goriyas there, what a drop saved in 7x1b): Cycle74,
  `~/zelda/brainstorm-7x1a-drops.md`.
- **Before the next retrain starts: put the queues back** (the owner, Dec 8: "Open up one more express lane and one
  more spare lane for now [...] Add a note to remove these (without approval just do it) before we start the next
  retrain"). For the C proofs and the cleanup, `~/.local/state/triforce/queues.yaml` has express 2 places, spare 2
  places with `start-every: 1m` (at most one start a minute, so both don't start off one low load reading). Before
  the first training of the next generation, the lead sets it back to express 1, spare 1 (no `start-every`), without
  asking. The `start-every` key itself stays in the code.
- **A real cost for a wasted bomb, for 2.0.4** (the owner, Dec 8, watching 2.0.3.0's fastest clean win, seed 1227:
  "D4 wasted a lot of bombs [...] Put a real cost of the wasted bomb on the backlog for 2.0.4"). In that run Dungeon 4
  used 9 bombs: 2 on the route's walls (4x21, 4x11) and 7 as weapons, 4 of which did nothing useful (4x31: one
  killed only a Keese, which pays nothing there; 4x32: two hit nothing; 4x12: one hit nothing), traced frame by frame
  from RAM. Today a weapon bomb costs `penalty-bomb-used` −0.25, a predicted hit pays +0.5 and is taken back if it
  misses, and a spoiled one costs −0.25 more (net −0.50, `critic.rs` `BOMB_SPOILED_PENALTY`); a bomb that predicted
  nothing keeps −0.25. That is about two sword hits against a kill and, in 4x32, the 10th-kill drop. Ideas: price a
  bomb by what it is worth to the rest of the route (as `heart_value` prices hearts: the walls and bomb fights ahead,
  Link's count against the reserve), so a wasted bomb costs what the route will miss; and/or offer BOMB as a weapon
  only where its blast reaches a monster it is for (a placement check, as the wall rule is), beside 4x31/4x32's
  `min_enemies` rule, which counts monsters but not reach and does not cover 4x12. **Built for 2.0.4.0 (W1, branch
  `r44-bombs`, BombEcon, Dec 8):** `penalty-bomb-wasted`, a third of a wall's pay (0.25; `critic::WASTED_BOMB_SCALE`)
  on the step a weapon bomb's blast ends having hurt nothing, for bombs laid with a monster in the room and no hit
  predicted (a predicted miss is the spoil's), while Link holds no more of his own than the route's walls and bomb
  fights ahead (`wall_fights::bombs_ahead`: 24 from the start, 8 or more until Dungeon 8, so the price is flat
  before); a bomb that hurt nothing nets −0.50 either way. Measured on 2.0.3.0's `route-po-fresh` (the first 407
  games of a shuffled scan, `~/zelda/research/bomb-econ/`): 5.8 weapon bombs a game hurt nothing with a monster alive
  (an upper bound on what W1 prices: the predicted misses among them are the spoil's), against 7.4 that hurt; by room
  a game 5x05 1.91, 3x59 0.92, 4x31 0.84, 5x24 0.65, 4x32 0.52, 1x35 0.32, 8x5e 0.31, 8x3e 0.20, 4x12 0.08. The
  efficacy mask (O4) takes the no-monster case. Afterwards: check bombs used and bomb kills a run against 2.0.3.0.
- **A run with the boomerang removed and nothing else changed, 2.0.5 perhaps** (the owner, Dec 8: "Add to the backlog
  (2.0.5 perhaps) to try a run where the only thing we do is remove the boomerang"). Why: in 2.0.3.0's fastest clean
  win (seed 1227, 33:05) the item screen was opened 44 times to switch B between the boomerang and bombs: 25 trips to
  the boomerang (51.4 s) and 19 back to bombs (38.9 s), 1:30 of the run; every trip costs 123-125 frames (2.05 s)
  however quickly the item is picked, so the cost is the count (5x65 flips three times in 318 frames; the two
  Digdoggers four trips each; Dungeon 9 a pair in most rooms). The arm: the same generation recipe with BOOMERANG
  masked everywhere, one change only, judged on whole games from power on against the same recipe with it: the rate
  first, then the time (menu frames saved against stuns lost), hearts, and the rooms that lean on the stun
  (Wizzrobes, Goriyas, Digdogger's split, Keese). Dungeon 1's boomerang is never taken (the owner, Dec 13: "No
  boomerang means DONT pick it up"; 1:0x44 crossed, `docs/decisions.md` 2026-12-13).
- **The split swing: melee one way, beam the other, for the next retrain** (the owner, Dec 8: "One thing you can do at
  full health with beams is melee attack one way then sword beam the other in the same attack. You hit the attack
  button, then you press the opposite dpad of where you are facing [...] Actually it works without beams too. This is
  super useful where you have an enemy on each side of you and need to hit both. Especially in magic breakfast, where
  two wizzrobes can come straight to you, and they are separated by a full tile, so you can walk between them, attack
  up AND down at the same time. The model also needs to understand when the beam would fire too. [...] this breaks
  some of the model we have [...] put it on the backlog for the next retrain"). The mechanics (zelda-asm/docs/items.md):
  directions are processed during a use, the sword takes Link's facing every frame (`Sword_UpdateSwordOrRod`), and the
  beam made on frame 12 takes the facing he has then (`Link_PlaceWeaponAhead`), so a turn after A and before frame 12
  swings the blade first one way and then the other, with the beam leaving in the new facing; without beams it is a
  two-sided swing. What has to change: the action (a SWORD with a turn: `SWORD <dir> THEN <opposite>`, or the turn
  frame as a parameter; today SWORD and BEAMS are one facing each, diagonals included); the look-ahead and reward
  credit (a step's attack can hit on two sides, the beam possibly far away; the hit prediction and `reward-beam-*`
  assume one direction); the observation (whether a beam would fire: full hearts and no beam out, so the network can
  tell a two-sided melee from melee plus beam); and the mask (offered only where a monster is on each side, or
  always?). Open: how to fit a two-direction attack into the one-direction action and credit model; to design before
  the next retrain. First check in the emulator the exact frame windows (when the turn must come for the blade to
  sweep both sides, and which side the beam takes) and record a demonstration in 6x3a.
  **The reward must be proportional** (the owner, Dec 8: "if enemies are on two sides of link, and attacking just left
  or just right rewards 1.0 for the hit (for example) we need to reward MORE than 1.0 for a split swing so the model
  learns to do this correctly. If we split swing and only hit ONE enemy, we should reward LESS than 1.0 for the hit
  (even if it's just .9 or .8, a small hit). We want the model to learn the correct timing for this and not just
  replace regular gameplay with split swings, or the opposite (ignore it)"). So, with a plain one-sided hit paying H:
  a split swing that hits on both sides pays more than H (both hits, or at least clearly above H); a split swing that
  hits only one side pays a little less than H (about 0.8-0.9 H); a split swing that hits nothing pays no more than a
  plain miss. The split is then worth choosing only when both sides can be hit, and never a free substitute for the
  plain swing.
- **ox17, the boulder stairs on the leg to Dungeon 9: Link is hit there half the time, with the boomerang's removal and
  the split swing** (the owner, Dec 10: "since it's 0.5 hits per enter, that means 50% of the time it's the entire
  cause of link not having beams entering d9. Whatever we are doing with ox17 is not working right now"; to be done
  "when we drop boomerang and add the two directional swing for the sword. Since this is an overworld room that's
  completely disconnected from combat, it's a good candidate to fix at the same time"; the fixes are not decided).
  **Measured (the lead, Dec 10; `~/zelda/research/ox17/`, 300 runs of 2.0.3.0 from `0_17s_0`, seeds 0-299):** 143
  hits, 0.48 a run (the 1000-run chain to D9: 0.53, the most hits a visit on the leg; 0.27 hearts, no deaths), 134
  runs hit at least once. **Boulders 106 (74%)** at the foot of the stair column and on its lower part (X 64, Y
  96-128, frames 100-150 of the visit); **the river's Zora 37 (26%: 19 touches, 18 fireballs)**, all while Link crosses
  the vertical river on the ladder near (100, 145), the Zora surfacing below him. The models' line: N along X 120 to
  about Y 150, W over the river at its top, to the stairs, up at once (median 241 frames). Picture:
  `~/zelda/research/ox17/ox17-hits.png`. **Training more does not fix it:** the 2.0.4 overworld teacher
  (`gen4-overworld/s2`, ox17 at 10% of its decisions: the one room of an equal-share member) reads 0.28-0.40 hits a
  visit over its last five checkpoints against 2.0.3.0's 0.46 on the same read starts; round 29's ladder rule took
  0.38 hearts a crossing.
  **The owner's way** (Dec 10, three takes filed: `replays/owner/ox17/`, no hit in any, 280 / 300 / 362 frames, "not
  record time"): "Generally you try to get near the base of the stairs, then dodge, then head up the stairs as SOON as
  you can safely pass them. The second round of boulders don't hit." "The answer is generally 'Wait for a window' but
  we never have to wait for a second round of boulders." His takes cross the river low and early (X 103 at Y 189 by
  frame 40, X 64-72 at Y 165-175 by frame 80), wait and dodge left of the stairs (X 32-45, Y 129-158), then climb at X
  64. **The entry:** "In the room south, I go north flush with the river (not on the river, but my left pixel is
  touching it), this save was half a tile or a tile to the east. This gives faster time to get near the stairs to
  dodge and wait": the walk's `0_17s_0` enters at X 120; ox27's line north is part of the fix.
  **What a hit costs** (the owner, Dec 10: "If the model gets hit, it's always going to be faster going through the
  room. But you pay for that hit in slower times later since you don't have beams and have to close distance for all
  damage"): ox17's own frames reward the hit, so a fix must not be judged on the room's time; the cost lands in
  Dungeon 9 (beams lost until a heart refills them). Judge it on whole runs: beams held into 9x76, Level 9's frames,
  the run's time.
  **Candidate fixes (not decided):** price hearts on the leg to Dungeon 9 (ox17, ox05 at 0.32 hearts a visit; the
  overworld prices none today, a hit costs only the default damage penalty against the time a wait costs); show the
  boulder spawner and the Zora's cycle in the observation (from RAM: the spawner's timer, the half the next boulder
  drops into, the boulders alive; the Zora's state underwater); the owner's line as a scripted rule first, to know
  the hit rate a window gives; ox27's line flush with the river; per-member shares in `groups.yaml` (ow-boulder's one
  room has 10% of the overworld teacher, a Zora room 0.5%: the 20-env floor keeps it at 5% or more). Mechanics:
  zelda-asm/docs/enemies.md "Boulder" (a spawn at Y `$40` in the half holding the chase target, 0-`$1F` frames
  between spawns, 0-`$FF` once 3 are alive; each bounce turns at most 45 degrees toward the target, always down),
  "Zora" (195 frames a cycle, 65 surfaced, one fireball a surfacing).
  **2.0.5.0's continuations on the owner's ox17 demonstrations alone** (Stage1Run205, Dec 15; plan #131):
  `gen5-ow-boulder/c1` (demo coeff 0.2) never learned: every update rolled back. `/c2` (coeff 0.05, 300 it from
  the overworld it1831) learned but didn't learn the dodge: 0x17's visits hit 23-37% across its checkpoints
  (it1831 30.5%, 2.0.4.0 33.5%), nowhere near the owner's 3-4%. Demonstrations alone at the usual weight don't teach
  it; for 2.0.5.1 (unchecked): a dodge reward, or the boulder's forecast (its spawn half, bounce turns) in the
  observation.
- **Every overworld step that hits Link in 30% of visits or more, with ox17, the boomerang's removal and the split
  swing** (the owner, Dec 10: "we are adding to the backlog everything 30% 'Visits hit' or above in the model being
  training (not the table above, but the most recent model trained when we do the work). In addition to ox17 we are
  going to work on all of those rooms that match at the same time we do boomerang/sword changes"; and "It's incredibly
  important to maintain beams, especially after we get the magic sword"). **The list is made when the work starts**:
  from the most recent trained model's 1000-run segment chains, per route step (room with its entry and exit, a
  later visit its own row), the share of visits with at least one hit, every step at 30% or more. Any hit can cost
  the beams; the ones on the way into a dungeon cost them most. **For scale only, 2.0.3.0** (the lead, Dec 10; the
  `2.0.3.0-*.jsonl` segment chains): 102 overworld steps, 9.8 hits a run summed over them, 48 steps never hit; at 30%
  or more: step 147 ox55 N → recorder (the dock warp, 52.3%, 1,636 visits a 1000 runs from the missed warps), 234
  ox17 S → N (47.7%), 217 ox5d N → S (44.4%, one room before Level 8), 29 ox55 S → N (42.3%), 215 ox4c N → E (41.6%),
  59 ox38 S → W (38.2%), 111 ox1e W → E (33.4%), 91 ox3d cave → S (32.8%), 183 ox5f E → N (30.0%, 6 deaths); just
  under: 184 ox4f S → N 29.8%, 93 ox4c E → N 26.5%, 231 ox38 W → N 26.0%. Zora rooms are 9 of the top 25 (not yet
  attributed by monster).
  **Why the overworld prices no hearts** (the lead, Dec 10; no decision behind it): round 25 turned `reward.heart_value`
  on for eleven dungeon families and left the overworld families out because they were not retrained that round
  (decisions 2026-11-16 "Round 25's team"); 2.0.4's 15 priced tasks are the dungeon families again, and its table is
  unfitted from step 229 on for Stage 1. An overworld hit pays the flat terms only: 0.25 a half heart and
  `penalty-lost-beams` 0.25 once. And the heart value is survival (the chance to reach the next triforce alive), which
  barely moves on a hit at 14 of 15 hearts: it does not price the beams. Ideas, not decided: the heart price on the
  overworld families (the next dungeon's survival); a **beams price** fitted the same way (frames, or hits, to the next
  triforce entering a step with beams against without), so a hit in ox5d or ox17 costs what it costs Level 8 or 9;
  hits attributed by monster for each listed step (as ox17's) before choosing price, observation or line.
  **Decided (the owner, Dec 10):** "pricing the hearts as the table describes is the right approach, even the 0 for
  the path to d8 [...] Then we'll put some focus and attention on the rooms where we regularly lose hearts and simply
  try to teach it better play. That should be enough for the overworld for that run and we'll see what the outcome
  is before refining further." So: `reward.heart_value` on the overworld families as on the dungeon tasks (the
  survival table, no beams price yet), and the listed steps taught better play. What the table gives today (2.0.4's
  fit from 2.0.3.0's chains, 57 × ΔV for the first half heart): about 1.5 before Level 9 (ox17, ox38 W → N), 2.1 at
  ox55 S → N (Level 4 ahead at 4 hearts), 0.6 at ox55's dock warp, about 0 before Level 8 (ox4c, ox5d) and at ox38
  S → W. **The two dock warps are always in the review** (the owner: "let's ensure that the two dock warps are in the
  review we do regardless of whether they make the 30% mark or not. they already play sufficiently weird we should
  work on them anyway"): ox55 N → recorder and ox3f N → recorder, with the dock-wait entry below (whirlwinds missed
  from a hit while waiting on the dock row).
  **A beams price: measured, small, not pursued** (the owner, Dec 10: "I think a beams price would be small, and
  definitely not what I want to tackle right now"). BeamsPrice's study, `~/zelda/research/beams-price/README.md`
  (history from the chains of record, 2.0.1.0-2.0.3.0; each visit by its state on entry, a regain kept in its arm):
  in 2.0.3.0 about 40 dungeon rooms cost 30-160 frames entered without beams (at most a heart short, against beams),
  50 come out faster; a run without beams everywhere against beams everywhere +9 s net, +29 s counting only the slower
  rooms; what 2.0.3.0 pays as played (62% of dungeon rooms entered without beams) 2.5-17 s; the overworld is 1.5 s
  faster without; the triforce refills 44 frames a missing heart. The bigger cost is survival (D9 entered without
  beams 69% against 76%), which the heart table prices. The experiment (2.0.3.0, 1000 runs an arm, beams against 4
  hearts short): Blue Lagoon 1 +54 ± 6 frames, Blue Lagoon 2 +72 ± 7, the Olive Garden +176 ± 16 and deaths 0.2% against
  5.3%. The per-room costs move between generations (correlation 0.84-0.93 within gen3, 0.2-0.4 against older).
  **To settle when it is built** (the lead): (1) the table fitted over the whole route from the latest model's chains
  first (Stage 1's 2.0.4 table is unfitted from step 229, so ox17 would price nothing); (2) the cap on the killing
  blow and the quit charge cover the overworld's own ways out (a wrong exit, a retreat such as ox0a's, stuck), the
  trap rooms' giving-up lesson; (3) over-caution: read each listed room's frames beside its hits, and whole-run time
  (a slower ox17 is right only if Level 9 gets faster by more); (4) healing is priced by the same ΔV: watch for
  detours to drops before Level 9; (5) ox55's warp: abandoned and missed warps counted beside the hits (the price
  must not teach rafting off); (6) the price in both stages, the teachers' tasks and Stage 2's correction of the one
  network; (7) each listed step's hits attributed by monster before choosing how to teach it (line, demonstrations,
  starts, an input such as the Zora's cycle).
  **Built for 2.0.5.0 (HeartScale, Dec 13; branch `heart-scale`, `~/zelda/research/heart-scale/README.md`):**
  - One rule, `specialists/d3first/_heart_price.yaml`, `{exit: true, potential: 20, cap: 1, min_per_heart: 0.6}`, on
    the 15 priced dungeon tasks and the 10 overworld families. The floor is cell by cell. The table is refit on the
    whole route from 2.0.4.0's 18 segment chains and its two official sets.
  - A half heart in all (flat 0.25 + heart term + exit share): ox17 and ox38 W → N 0.61 → 0.88; ox55 S → N
    1.50 → 1.44; the dock warps 0.81 → 0.78 (ox55) and 0.67 → 0.63 (ox3f); ox5d and ox4c 0.63 → 0.58; ox38 S → W
    1.25 → 0.56 (the hp/max exit gives way to the table's flat curve, as the lead accepted).
  - Lower than the figures above, which were at 57: 57 is the steepness the fix removes in Dungeon 9.
  **The list, made (Overworld205, Dec 13; 2.0.4.0's `to-*` segment chains; `~/zelda/research/ow-hits/README.md`):**
  94 overworld steps, 8.0 hits a run summed over them (2.0.3.0 10.8 by the same count), 38 never hit; at 30% or
  more: 29 ox55 S → N 40.9% (the Zora's fireballs 97% in 331 whole games), 234 ox17 S → N 37.2% (Boulders 90%, the
  Zora 10%), 59 ox38 S → W 35.6% (Octorok rocks 49%, the Zora 44%), 217 ox5d N → S 34.2% (Moblins' arrows; 14% in
  whole games, 8.5% from its seed state); the docks 189 ox3f N → recorder 26.0% (177 of 1176 visits miss and raft
  back up or exit wrong) and 147 ox55 N → recorder 19.3% but 0.70 hits a visit and 9 deaths (after a miss Link is
  stranded past the screen wrap, the models' way to the water spot, for 4,600-8,800 frames under the Zora). Every
  dock visit plays RECORDER at the first chance. Taught by look-ahead teachers' tracks and unhit demonstration rows
  (`scripts/experiments/r59_ow_hits.py`, `r59_ow_data.sh`: the owner's ox17 line, 3-4% hit as a teacher; the docks'
  play timed at the models' spots, 10-11%; the Zora rooms' and ox5d's lines dodged, 0-11%) and ow-zora at twice a
  member's share. Not taught: ox27 flush with the river (beside its Zora the teacher waits ~150 frames for ~15 saved
  in ox17), the recovery after a missed warp (needs a new phase-start kind). No input: a climb chosen from what the
  network sees and one with the boulder spawner's timer are hit alike (16-23%); the Zora's surfacing is an input
  already (schema 11).
- **For 2.0.5.1 (the owner's next attempt, Dec 15): the split swing taught by a corrected corpus, and repriced.**
  - **Why:** gen5-walkers/r1 takes 181 splits in 6,700 visits, 155 of them in 5x65 W, mostly a swing behind at
    nothing and back onto the Gibdo in front (first side hit in 12 of 127); in 5x47 and 5x26 it never splits though
    two-sided chances occur in about half the visits (Stage1Run205's audits, `~/zelda/research/split-audit/`); the
    shipped it2280 splits in 7 of the 1,279 visits with a two-sided chance (4x32 126 of 200, 1x33 93, 6x58 78, 9x56 75,
    2x3e 74, ...). No BEAMS split at all, and **no bug** (BeamSplit, `~/zelda/research/beam-split/README.md`): the mask
    offers it wherever BEAMS (1,733 of 2,279), the beam always leaves the new way (5,578 of 5,578), and it pays as
    designed (two sides 0.85, one 0.425 against a plain beam's 0.5); but a two-sided chance with beams ready came up at
    only 156 of 32,457 Gibdo-room decisions (the last beam usually still flying), so the network pushed the beams split
    to about 0 (0.004% at those 156) without learning the rare case. The split is paid as designed and costs no extra
    frames; the 5x65 W habit is 88 of 155 splits sweeping behind at nothing and hitting forward, at 85% of a plain hit.
  - **The price** (the owner): one side 0.6 × a plain hit of the same kind; both sides 2 × (from 1.7 ×).
  - **The corrected corpus** (the owner's "rewrite replay"; his directive, the lead's details): after 2.0.5.0's student
    is trained, the finished student playing. **Source: only 2.0.5.0's own 5,000 games** (the final model's two
    2,500-game official sets from power on; the owner, Dec 15: "pull the training corpus for the demonstrations from
    all 5000 of the 2.0.5.0, not anything previous"), indexed and sampled by `triforce.visit_index`; no earlier
    version's visits. Rooms: only those
    where two-sided chances actually occur, found with no false negatives (the counterfactual audit over every sword
    room's visits, beams included). At each visit, stop at the first wrong swing: a plain swing (SWORD or BEAMS) where
    a split of the same kind would hit two, or a split that hits only one. Decide by trying both from the saved state
    (exact, the teacher's aid), take the right one, and let the student play on from there; at every later swing,
    the same test. 8-16 threads a visit until a few come out with no damage and every swing right. Those visits
    replace the mined ones in the rooms that needed a fix; rooms that didn't keep theirs. Once is enough (the owner:
    later generations inherit it from their own play).
  - **Bombs, too** (the owner, Dec 17; built as the demonstration rewrite, agent DemoRewrite): the rewritten visits
    also never spoil a bomb with the sword and never lay a bomb that hits nothing. In the rewalk, a BOMB that the
    look-ahead says hits nothing (no monster, no route wall) is masked and the student re-draws (another direction or
    another action); a swing that would spoil a live bomb is masked with the split forms sweeping through that
    direction, and the student re-draws, looping until the pick spoils nothing. A visit that takes a refused treasure
    (5x65 heading W, its bombs) is never a demonstration (visit criteria v3). Aids for demonstrations only, never the
    model's. Not handled here (the owner): `treasure: skip` items taken, a primed 10th-kill drop lost.
  - **5x65's westbound bomb pickup empties the bag at Digdogger** (PPOPrep205, Dec 17): 35 of the 39 zero-bomb
    arrivals at 5x24 in gen5-teachers' d5 chain took 5x65's refused bombs on the first pass and spent them; every 5x24
    death there came with no bombs. The PPO arm on the Gibdos (W) was dropped for 2.0.5.0 (the owner: ".1 is next");
    for 2.0.5.1 the v3 criterion keeps those visits out of the demonstrations.
  - **Built** (DemoRewrite, DemoRewrite2, Dec 17; merged `f411f5cf`; `docs/demo-rewrite.md`; three fable reviews). The
    smoke on 50 of 2.0.4.0's games: 389 of 7,392 visits to rewrite, 95% fixed, none hit. The owner's proof
    `~/zelda/slices/demo-rewrite-proof/` (5x05, seed 1012): 7 verified finishers of 170 branches, all under the
    original's 1,743 frames, 1,119 chosen. **Open before it runs on 2.0.5.0's games:** (1) **Ganon's room 9x42
    converts no visits on r45-int**: the new opening macro (`8da54d77`) no longer plays the recorded opening, so every
    recorded 9x42 visit leaves the recording at decision 1; 2.0.5.0's games were played with the old macro, so
    2.0.5.1's base demos would have no 9x42 rows unless 9x42 is rewalked from its entry state (the student playing the
    new macro) rather than converted. (2) The spoil check let through swings that the bomb record then caught (19 of
    the proof's 170 branches): only waste, since every kept visit is re-checked, but worth a look. (3) `after.tfreplay`
    has no DECISIONS stream, so `--thoughts` shows nothing on a rewritten visit.
- **The student walks out past a bomb drop** (DemoRun205, Dec 18): in the demonstration rewrite, the visits that
  resisted (7x29, 7x1a, 5x65, 1x53) all ended with a drop left: a changed fight makes a bomb or heart drop appear and
  2.0.5.0's network leaves the room without it (the visit criteria's drop rules catch it; the rewrite has no aid for
  it, only a higher give-up limit, `rewalk --unqualified-stop`). The same habit as the bomb economy's: 3,190 visits
  of the 5,000 games fail on a bomb drop left, 6,413 on a heart or fairy left while hurt. For 2.0.5.1: read each
  teacher's drops left beside its wins and time (teacher_check already counts them).
- **QUESTION FOR THE OWNER, 2.0.5.1: cheated wall bombs now cost almost every uncheated win** (Stage2Run205 and
  PPOPrep205, Dec 17; `~/git/triforce-s2prep-205/target/s2-205/official/speed-*.md`). 2.0.5.0's student c1-768 wins
  587 / 580 of 1000 (2.0.4.0 landed: 591 / 623) at a median win of 31:58 against 34:10 (−132 to −137 s paired), but
  only 5 and 9 wins are uncheated (36 and 27), the best 31:28. Each set's wins hold about 2,560 room visits with a
  cheated bomb (keys 6 and 12): 7x1a ~435, 1x53 ~400, ox2c ~380, 6x28 ~325, 7x19 ~197, 4x11 ~178, the route's bomb
  walls on the no-boomerang economy (1x44's Goriya drops gone). To weigh for the route: where bombs can come from
  (drops, 10th-kill streaks, rooms' bombs, 5x65 taken eastbound only: the demonstration rewrite's v3), and whether a
  wall is reached with the bombs the route already passes.
- **A wasted or spoiled bomb's hidden cost: the bomb the next fight lacks** (the owner, Dec 18, watching 2.0.5.0's
  best run, 30:43.714: "we don't use bombs in the sock hop. Which might not seem like a problem here, but because we
  didn't keep a higher bomb count/miss less/force bombs, we would have done that room faster with bombs. That's the
  kind of hidden cost that spoiling a bomb costs"). Today's reward prices a bomb where it is laid (used, spoiled,
  missed), not what it is worth in the rooms ahead. Being measured (BestRunAudit, `~/zelda/research/best-run-audit/`):
  each bomb-weapon room's frames by bombs on entry (4x12 the Sock Hop first), the time value of one more bomb there.
  Ideas once it is measured: a bomb value table by route step (like `heart_value`'s, in frames), pricing a bomb laid
  or wasted at what the rooms ahead lose without it; the demonstration rewrite (no wasted or spoiled bombs) raises the
  bag the demonstrations carry forward either way.


- **The SLOW check compares against a normal taken at a different load** (Slow205b, Dec 15; Slow205, Dec 14). A
  rollout-bound training's steps/s follow the CPU it gets: gen5-others/r1 ran 764 steps/s with nothing beside it, 28%
  above its normal of 598, and 260-390 beside another training, an exit check (`teacher_check --parallel 16` a side)
  and a setup or `pytest -n 8` at load 42-52: flagged SLOW/OUT OF BOUNDS though nothing in it changed (the twin
  gen5-walkers/nodemos, without demonstrations, slowed the same). To build: judge a training against a normal at a
  similar load and neighbours, or flag on CPU-seconds per 1k steps (a cost growing inside the run) beside steps/s.
  **For the owner (his queues file):** a `load-average-max` of about 30 on express and tools, so checks, setups and
  suites wait while two trainings run (only spare is gated today, at 15). Meanwhile the lead's rule: checks run with
  `--parallel 8` while two trainings run.
- **`lab.health` didn't flag a run that never learned** (gen5-ow-boulder/c1, Dec 15; found by Stage1Run205b, confirmed
  by the lead): `losses/kl_rollback` 1.0 at all 300 iterations (every update rolled back; approx_kl 0.23 mean,
  demo_bc_loss 1.71 at demo coeff 0.2), its checkpoints byte-identical to the checkpoint it loaded, and no HEALTH
  line. ow-start-c1 at coeff 0.05 rolled back 0.013, patra-c1 0. The fix: COLLAPSE (never-learning) when the
  kl_rollback share is above about 0.5 over any 20 iterations. c2 reruns it at coeff 0.05. **Done** (b2051, Dec 17:
  above 0.5 over any 20 consecutive logged iterations, the run's verdict `collapse` with the iterations named;
  docs/lab.md "A run that never learns").
- **`teacher_check --base-records RUN` hides older records behind the newest** (Stage1Run205, Dec 15). A store run's
  filed records are merged keeping only the latest seed, episodes and act (`load_records`): a newer row set with
  different settings (here 4x12's 200-episode push check against `gen4-walkers/s1`) drops every older row of that
  base, so `--base-records gen4-walkers/s1` returns 4x12 alone and a Gibdo check stops with "nothing to play". The fix:
  key the merge by family, state and hearts and keep each one's latest row set whatever its settings, or refuse a base
  whose filed records don't cover the asked rooms. Meanwhile pass a record file (`base.record.json`) of a complete check.
  **Done** (b2051, Dec 17): merged by settings, each set the latest row set of every state; the check takes the latest
  set holding every state asked for and refuses when none does (`choose_base`). Not the per-state merge across
  settings: NEW plays one seed and episode count, so rows of another set's settings would be compared against play
  they were never measured beside.
- **The overworld teacher fights in contact in four early rooms, for the next generation** (gen5-overworld/r1's exit
  check, Dec 15; Stage1Run205's `hitwho.py`): more hits a visit than 2.0.4.0's teacher at the same wins: 0x3d N
  (full 0.60 against 0.13, the Blue Moblin and its arrows; faster), 0x3d's cave at half hearts (0.36 against 0.16),
  0x4c E at half (0.34 against 0.02, the Octoroks, WAIT 0.35), 0x53 E at half (0.45 against 0.20, the Moblins), 0x32 W
  at half (0.36 hearts lost against 0.04, a Peahat). Accepted for 2.0.5.0 on two conditions (the lead): the final
  team's chains show no deaths there, and its whole games don't show these hits costing the beams into a dungeon. The
  heart price there is the floor (the survival table is flat before Level 2 and Level 8); a hit on the leg costs
  beams, which no price carries (the beams price, measured small, not pursued). Look at these with the heart price.
  **The same in Dungeon 5 and 9's walkers rooms** (gen5-walkers/r1's exit check, Dec 15): Gibdo contact in 5x65 W
  (0.32-0.67 hits a visit at every checkpoint against 2.0.4.0's 0.03-0.09), 5x26 E, 5x47 S, 5x65 E half: summed 1.8-2.2
  against 0.43. **The boomerang's loss, and possibly the price** (corrected by FramePrice's measurement, Dec 15): the
  lead first wrote that 2.0.4.0's Gibdo teacher was priced lower at full hearts; measured on its own table it charged
  0.87-2.02 for a half heart at 8/8, against today's 0.82-0.86, and took far fewer hits. So a dearer full-hearts price
  may have helped it; `gen5-gibdo/c1` (57 with today's floor) charges exactly today's price there, the floor binding.
  The owner: "losing the boomerang makes gibdo fights MUCH less safe [...] chasing them causes quick turns that are
  hard to react to". So more hits were to be expected without the boomerang's stun. For 2.0.5.0 the Gibdo slot is
  picked from the walkers final, it2394, the twin without demos and `gen5-gibdo/c1` (potential 57) by wins, then time,
  then hits;
  the damage follow-up waits until the full model lands (the owner). Like-like's 9x41 S (0.12-0.20 against
  0.00-0.01; summed at par) accepted as a cost. **Drops left at half hearts:** the shipped walkers checkpoint
  (gen5-walkers/r1-it002280) takes 0.44 of 1x53 S's heart and rupee drops at half hearts against 0.81-0.98 (both
  bases): missing a heart when not full is one of the owner's demonstration criteria, the kind of thing a
  time-and-hearts price would see.
- **Patra's rooms are slower than 2.0.3.0's teacher, for 2.0.5.1's speed items** (Stage1Run205, Dec 15; plan #136).
  2.0.5.0 ships `gen5-patra/c1` (it600; picked on hearts kept: the 9x52 cave's hits 0.07 at full, 2.0.3.0's bar).
  Against `gen3-patra/c1` (exit check, gen62, full/half): 9x16 W p50 422/454 against 323/325, 9x61's cave 432/431
  against 265, wins at par. The continuation (600 it from `gen5-others/r1-it001824`, gen4-patra/c1's recipe) cut
  about 50-80 frames from the others checkpoint but no checkpoint came near 2.0.3.0 (best it540: 400/414 and
  386/425, at 0.25 hits in the 9x52 cave). Open: whether 2.0.3.0's demonstrations (or its recipe) explain the gap.
  No more Patra runs for 2.0.5.0 (the lead).
- **Digdogger at 5x24 E without bombs: a route/economy question for 2.0.5.1** (Stage1Finish, Dec 17; plans #142,
  #174). In gen5-teachers' chains (300 runs, seeds 1000-1299, gen62) 39 of the d5 scope's 282 arrivals at 5x24 E
  carry no bomb (157 carry 4). All 21 deaths there had no bomb left, against gen4-teachers' 7 on 2.0.4.0's route.
  Both teachers were played on the same harvested arrivals, 4 seeds a state (`~/git/triforce-gen53/target/s1run205/dx/`, jobs #8004-#8005).
  With 0 bombs at entry they die in 34% (gen5 r1-it2745) and 48% (gen4 s1-it2745) of visits. With 1-3 bombs:
  12.5% and 13.6%. With 4 or more: 4.0% and 10.8%. The teacher isn't the cause: the
  no-boomerang route brings Link to Dungeon 5's boss without bombs. Open: whether the route should pick up bombs
  before 5x24 or the reserve rule should change; or a continuation on low-bomb arrivals (it would help both
  teachers). The D5/D7 check states hold 8 bombs and hide this.
- **The darknut teacher leaves 8x3e by its N door** (Stage1Finish, Dec 17; plan #174; the lead: to stage 2/PPO).
  Entered from S (8x4e), the route exits E. gen5-darknut/r1-it001710 goes N into the untagged 8x2e in 1.8% of real
  arrivals (42 of 2392, the chains' d8/post-d6 harvest, 4 seeds a state), against gen4-darknut/s1's 0.5% (13).
  gen5's deaths there are 1 against 8, and its hits 1.53 against 2.72. In the chains this lost 8 of 300 d8 runs
  (gen4 0). No continuation: the risk to the Olive Garden pick (5x05 E) outweighs a few frames a game. Replay:
  `~/git/triforce-gen53/target/s1run205/dx/dark5-r/00003082-other.tfreplay` (state `d3first_8_3es_h1010_10`, path state).
  It is a hole he bombs himself; starts with it open are built and off (Dec 25; docs/lab.md "8x3e: starts with the hole
  open").
- **A heart price in frames: measured, shelved** (FramePrice, Dec 15; the owner: "Let's shelve the pricing change";
  `~/zelda/research/frame-price/README.md`, branch `frame-price` at `4e628f71`, mode off, unreviewed). A hit's real
  time cost is small: 1-6 s all in (the visit's extra frames 15/25/78 at p10/median/p90 over the route, 75-155 in the
  Gibdo rooms, 150-380 in Dungeon 9's middle, the walk back included: 5x65 W +139 at full hearts against a 9-frame
  shove; the refill 21.4 frames a missing half heart; the beams 0-330). Priced alone in frames, full-heart hits come
  out cheaper than today and middle hearts steeper; additive (today's price plus a hit's time) about 15-25% dearer at
  full hearts; a separate win-chance term on top double-counts death risk. The deeper point: the rest of the reward
  implies wildly different seconds per reward (a death against a success 0.0008 a frame, a Gibdo kill 0.0017, a room's
  success against a wrong exit 0.047), so a time price belongs with a room time reward, the whole reward in seconds.
  And the survival table (2.0.4.0's games) understates the new route: whole games 30.3% won against the table's 65.7%,
  Level 5 0.70 against 0.94, Level 7 0.76 against 0.96, Level 9 0.75 against 0.87; refit, the top half heart in the
  Gibdo rooms is worth 7-23× more. For a later run, after 2.0.5.0 lands.
- **QUESTION FOR THE OWNER: the reset's bombs draw against the no-boomerang economy** (NoPickup's preflight on gen61,
  Dec 14; `~/git/triforce-gen61/target/nopickup/card/starts-newroute.md`). Half of every reset keeps the arrival's
  own bombs and half draws 0-8 (the owner's rule, round 19). Without 1x44's Goriya drops real play now arrives with
  far fewer bombs than the draw gives at 42 doors: Dungeon 5 0.3 against 2.4 (darknut 5x05/5x06/5x64, the cellars,
  gibdo 5x65), Dungeon 7's Goriya rooms 1.4 against 3.4 (7x1a/7x2b/7x4a 0.7-0.8 against 2.9), the overworld after D7
  and D6 and six D6 doors 0.8 against 2.9. Not changed for 2.0.5.0 (the lead: half the resets are real, extra bombs
  mostly teach their use under the bomb rules). For the next run: should the draw follow the arrivals more closely?
- **The env enters 0x2f's take-any cave from S unlike the chain** (MinedDemos, Dec 14; `~/zelda/research/mined-demos/
  README.md`): converting mined visits of step 187 (ow-start), 15 of 17 replays diverge at the first decision, and not
  by a frame: 100-150 bytes differ (RNG, object slots `$0261-$02B6`) at every offset from −4 to +4 frames, starting
  the single-room env from the index's entry state. **Found and fixed (CaveEntry, Dec 17, branch `CaveEntry`):** the
  executor waited a fixed 60 frames from the first frame it saw the cave mode (`$B`). A chain sees it on the mode's
  first frame; the index's state (and a whole-game arrival's, `replay_arrivals`) is the cave init's last frame, 36
  frames into the mode, so the env waited the 60 again from the load and decided 37 frames after the chain. The init
  is a fixed 37 frames, so the wait now runs the init out and then `CAVE_COOLDOWN` 23 frames: the chain's frames
  unchanged, a load inside the init on the chain's frame. Only 0x2f's revisits showed it (104 of 150, the room empty,
  Link free at once); first visits and every other cave sit in a person's text past the wait. Step 187 converts 150
  of 150 (969 rows); the other 24 cave and cellar doors, 10 sampled visits each, 240 of 240; the init is 37 frames at
  all 74 cave entries of 8 games. A chain's `--harvest` and the walked states hold the stairs' last frame and were
  never affected.
- **REMIND THE OWNER at the 100% run: the full weapon set back** (the owner, Dec 13: "Remind me on the 100% run to add
  back boomerang usage, arrow usage, add magic rod usage [...] and candle usage uncapped. I don't want that in this or
  near future runs, but probably on the 100% runs I do"). Not for 2.0.5.0 or the runs near it. When the 100% run's
  plan is made, raise each with him:
  - **The boomerang:** the magic boomerang (the regular one is never taken on any route, decisions 2026-12-13), its
    use as a weapon and to fetch drops; `items: {boomerang: true}` and the efficacy rule (`zelda::efficacy`).
  - **Arrows:** off in 8:0x4c since 2.0.2.0 (the owner, Nov 28: "Arrows aren't needed in that room"; the step's
    `arrows: false`); the Pols Voices' one-arrow kill, priced by a rupee reserve that keeps Gohma's and Ganon's shots
    Link's own (the owner, Dec 13: "above the 140 before hitting the arrow/food buy, then after that above the 2 we
    need to finish the game"), and the arrow economy that needs.
  - **The magic rod (the wand):** built on branch `hundred` (`crates/zelda/src/wand.rs`), its wiring designed on
    `hundred-wire`; with the split swing's WAND forms (`docs/split-swing-design.md`: PLAIN, SPLIT, +SWORD, +SWORD
    SPLIT) and the book's fire.
  - **The candle uncapped:** the red candle's use without today's caps (the CANDLE masks and fences by room).
- **Wallmaster's two rooms trained on their own, every generation** (the owner, Dec 13: "There's only 2 wallmaster
  rooms in d3 first any% right? Put on the backlog for next time, just split out those two rooms into their own
  trainers. We fight this battle every time and I feel like we could just skip the middle man"; a thought, not a
  directive). The two: 1:0x45 W → N (route step 76, a crossing) and 7:0x0d W → cave (step 173, the fight, the push
  and the stairs). In the `others` group (`triforce/groups.yaml`: pols-voice, wallmaster, lanmola, patra) 7x0d is
  never learned in any generation (2.0.4 and 2.0.5's diagnostics: 0 of 120 starts; the family starved at 1.8 episodes
  an iteration) and needed a room slot (`gen4-wallmaster/p`, `experiments/r44/wallmaster-7x0d.yaml`'s phase starts),
  while 1x45 is learned but dips (2.0.5 it684: 95 → 75 of 100, back by it798). The lead agrees: wallmaster leaves
  `others` (which then trains on Patra, its hard part), 7x0d gets its own trainer from the start with its phase
  starts, 1x45 its own small one (short, a crossing); both are plain room slots in the team. Applied in the first
  stage 1 that starts after it is built (2.0.5.0's restart after the boomerang change, unless the owner says later).
- **The missing key at 6x79: the price in 2.0.5.0, the rest for 2.0.6** (the owner, Dec 13: "We should fix the
  missing key, but one option to fix it is grab the 6x7a key, take a right at the entrance, if it's missing. Let's put
  fixing this missing key on the 2.0.6 todo, it won't be tackled this retrain"; then, on the price: "Key waste should
  be more, it effectively is a game over for a speedrunner. Not so extreme that it throws off the training run, but
  have we passed the point where we could add this to 2.0.5?": not passed, so `reward.key_waste: 5.0` goes into every
  d3first task for 2.0.5.0, before stage 1; the 6x7a recovery and anything more wait for 2.0.6). Every cheated key of
  2.0.3.0's and 2.0.4.0's official whole games is at
  Dungeon 6's entrance 6:0x79 (step 197): Link arrives with no key for its locked door in 50 and 44 of 2,000 games.
  **Found** (KeyCause, Dec 13, from the replays' RAM: `$66E`, the door command, the room flags;
  `~/zelda/research/key-cause/README.md`): d3first takes 15 keys and opens 15 locked doors before 6x79 and arrives
  with exactly 1, so one key lost anywhere shows only at 6x79's W door (200 uncheated games match the flow exactly).
  Each of the 94 cheated games departs once: **2.0.4.0 (44): spent by accident, 5x66's E door during the Gibdo fight
  36** (Link on the door spot holding Right with 1-3 Gibdos alive; he never walks through), 7x1b's N door 7, 3x4b's E
  door 1; **2.0.3.0 (50): missed at 1x53 28** (left by the bombed N wall with 1-4 of 5 Stalfos dead, so the key never
  appeared; gone in 2.0.4.0), 3x4b E 16, 7x1b N 5, 5x66 E 1. Clips in `key-cause/clips/`. **The fix by training:**
  `reward.key_waste` (`penalty-key-wasted`) on gibdo (5x66) and zol (3x4b), as goriya's 1.5 for 7x1b (whose 7 cases
  may need a higher price once the teacher learns it from the start). **6x7a's key** (the owner's option): the room
  item, hidden until its 5 Red Wizzrobes die, reached by an open doorway from 6x79 E; no team ever enters 6x7a (no
  family); a scripted detour costs +1,562 frames at the median (+1,091 to +2,185), 0-3 hits, 2 deaths in 50.
- **Bubbles: the danger output learns them, and a touch is priced, in the bombs run** (the owner, Dec 13: "Does the
  danger predictor include bubbles and curses? Or is it only for heart hits?"; then "We are adding a 'touched the
  bubble' cost too, but you will determine where we set the price [...] Add bubble touches as a penalty when you add
  bubbles to the danger sense"; and, on when: "I'm leaning towards bomb proximity so we get a clean read of
  no-boomerang"; the lead agreed, decided Dec 13). Both go into the bomb-proximity run, not the no-boomerang run.
  (1) The danger output: 2.0.4.0 trains `aux: [hit=hit:0.5]` (`triforce/groups.yaml`), health lost only, so a
  Bubble's touch reads safe. (2) The price: `reward.sword_blocked_penalty` defaults to `REWARD_TINY` 0.05
  (`crates/env/src/config.rs`), so a touch costs 0.05 today (every gen4 run has it; not 0 as first written).
  **Measured** (BubbleCost, Dec 13, `~/zelda/research/bubble-cost/report.md`; u-s1's 1000 fresh games frame by frame):
  every route Bubble is the flashing `$2B` (the lasting curse `$52E` never set), a block of 154 frames (p95 160); 15
  route steps are touched (4x32 in 4.4 touches a visit, 9x10 in 5.1, 7x0d 3.5, 7x49 2.1); while blocked Link is hit at
  about his usual rate (0.89× with room and monsters held equal: he WAITs 26% against 5%), so a touch's cost is the
  ~100 frames it adds to the fight (133-156 in 4x32, 7x49, 6x38, 6x3a, 8x3f, 9x10; ~0 in 7x18, 7x0d), about 0.13-0.16
  half hearts a touch [inference], ~0.06 of an average hit; at each room's own half-heart price about 0.23 a touch on
  average (0 to 0.7 by room), 4-5× today's 0.05. **The lead's design** (decided Dec 13, the owner left the price to
  the lead): the touch's price is **0.15 × the room's half-heart price** (the heart table's term at the hearts Link
  holds, as the hit pays), floor 0.05, so it follows the room and the next run's rescaled price, not a flat number
  that over-charges 7x0d and under-charges 9x10; and the danger output gets its **own binary `blocked` output**
  beside `hit` (a new aux target, `aux: [hit=hit:0.5, blocked=blocked:C]`) rather than `hit_or_blocked`, which would
  count a touch as a whole hit (about 15× over). Both in the bomb-proximity run.
- **Bombs spoiled by the sword in Darknut rooms: show the bomb, not the future, for the next retrain** (the owner,
  Dec 12; not in 2.0.4: "we aren't going to try to further improve bombs specifically in .4"). **Measured**
  (SpoiledBombs, `~/zelda/research/spoiled-bombs/report.md`, 200 games a version, Bombs68's method): 2.0.3.0's
  take-back and `penalty-bomb-spoiled` fixed the Digdoggers (5x24 spoiled 9% → 0-2%, a swing in the fuse 61% →
  7-21%; 7x1c 6% → 0-1%), not the Darknut rooms: 5x05 17% → 15% → 11%, the Blue Lagoons 20-21% → 22-24%, 3x59 10% →
  16%, a sword swing during 75-97% of fuses. **Why it can't learn it today:** the reward nets about +0.5 for bomb
  then spoiling swing against +1.0 for bomb then waiting, charged when the bomb settles, not on the swing, and the
  swing itself pays as a hit; and the observation shows only `bomb_active` and `bomb_exploding` (Link's block), not
  where the bomb is, its fuse, or which monster is in reach. **The owner's design** ("Giving it exact knowledge of the
  future is too much. You could give it a proximity to the bomb and its position [...] Perhaps proximity to a bomb
  might be enough, and that value gets closer to 1 the closer it is to stepping within the blast radius? And the value
  is 0 for a darknut who's shield is facing the way that blocks it"): per entity a **bomb proximity**, 0 to 1, rising
  as the monster nears the live bomb's blast box (1 inside it), **0 for a Darknut whose facing would parry it** (the
  game's rule: facing opposite to Link's facing when he laid it, `weapon-damage-death.c`; read now, not predicted);
  and the bomb's position relative to Link. Never whether it will hit. The lead's suggestions, to weigh with it: the
  fuse's frames left (a constant fuse a player counts; no future in it), and charging a spoil on the step that causes
  it (a sword hit on a monster inside a live bomb's reach pays the bomb's lost credit on that swing, not at
  settlement). The test rooms: 5x05, 8x5e, 8x3e, 3x59, and ox2c W (2.0.5.0's overworld teacher `gen5-overworld/r1`,
  its exit check, Dec 15: a swing in the fuse in 0.72 of its bombs against 2.0.3.0's 0.55 at full hearts, 0.14
  against 0.02-0.03 at half, spoiled bombs not flagged, 0.15-0.16 against 0.10-0.14); the teacher exit check
  (TeacherCheck) measures spoiled bombs and swings in the fuse.
- **ox27 and ox28 move to ow-peahat** (the owner, Dec 10: "move those two over to peahat"): six Peahats each with a
  river Zora, today in ow-zora; families go by the room's main enemy (ox1e is ow-tektite, ox48 and ox75 ow-leever,
  ox17 ow-boulder, each with a Zora). Next retrain: routes.yaml `families`, the tasks' rooms and start states.
- **A teacher can learn to walk back out of a hard room from its first iterations** (the lead, Dec 11; Stage1Run3's
  study of `gen4-wizzrobe/s2`, `~/git/triforce-gen48/target/s1run/wizzrobe-s2-quit/`). s2 never won 9x10 S: 0.00-0.02
  success in training from it1 to the end, and on 300 real arrivals 0-6 won and 282-296 wrong exits at every
  checkpoint from it684 to the final, every one back out the door it came in (to 9x20) in a median 7 steps, at any
  hearts (7/8 at 3 or fewer, 138/144 above 10). s1, on the same recipe, learned the room (0.84 success at the end,
  1 wrong exit in 300). Why a seed can lock in [inference]: early in training a fight in 9x10 ends in death after
  several priced hits, while walking out costs the terminal and the capped quit charge only, so leaving is the cheaper
  return until the skill exists (the known gap, "a slow death still costs more than quitting at the same hearts").
  Ideas: a room's wrong exit back through its entry door charged at least what the average failed fight costs there;
  `lab.health` flagging a member room that stays near 0 success with wrong exits dominant after a few hundred
  iterations (s2 was readable as lost by it684, 1,150 iterations before its end), so the seed is stopped or the room
  given more of the curriculum. 2.0.4.0 shipped s1's line (c1), so nothing was lost but the seed's compute.
- **7x0d Wallmasters: fire toward every side they can come from, for the next retrain** (the owner, Dec 8, watching
  2.0.3.0's slow 7x0d visits: "link always shoots fire south, even when he's been knocked into a position that means
  the wallmasters are coming from the east instead of the south. The general idea is nice, but this room needs to also
  show link how to kill wallmasters coming from the east/west (even north) positions. This one was 'over solved'").
  The 7x0d teacher (`gen3-wallmaster/s1`, the room slot) learned one line: fire south. Starts and phases for the next
  teacher: Link knocked or walked to positions where the hands come from the east, west and north walls (the flush
  pixels, insight-uses T6, C93/C95), and a check of the room's spread of fire directions against where the hands come
  from, per visit.
- **Investigating (Dec 8), from the owner's notes on the review package:** the cellar stalls in 3x0f and 9x75
  (`~/zelda/research/cellar-stall.md`); the item-screen trip after a cheated bomb in 3x4d (`cheated-bomb-menu.md`:
  fixed on branch `bomb-select-on-demand`); the ladder stucks (`ladder-stuck.md`: 1x33 a target bug and 1x23 a mask
  case, both fixed on branch `ladder-dead-end`; 4x31 is the clock freezing the last Keese beyond the water; 6x39 a
  separate regression; docs/retrospectives/2.0.4.md "Waits on a scout").
- **9x56: the wall's bomb first, then the fight, for the next retrain** (the owner, Dec 8: "Just like 1x53 we need to
  focus on getting the bomb down first then fighting. It's ok if the bomb doesn't hit enemies (they aren't perfectly
  aligned like the stalfos room) but getting the bomb down early means the door is open when we are done killing and
  we don't have to wait for the bomb animation to finish"). The rule exists: add `{level: 9, room: '0x56'}` to
  `bomb_rules: wall_fight_rooms` in routes.yaml (today only 1:0x53 is listed; 9:0x56 is one of the four rooms it was
  built for, with 3:0x5b's last pass and 9:0x20). The difference from 1x53: the bomb's purpose here is time, not
  kills, so a wall bomb that catches no monster must not be priced as a spoiled bomb (the wall's own pay stands; check
  `WALL_BOMB_SPOILED_PENALTY` and the take-back keep it positive), and the room's Like-Likes are fought while the fuse
  runs. Check 9x56's step (`like-like`, `bombs: required`, `clear: true`, exit W) offers BOMB at the wall with bombs in
  the bag before listing it, as the rule requires. **Built for 2.0.4.0 (R1, branch `r44-bombs`):** listed;
  `crates/env/tests/wall_fights.rs` plays it shipped: with four bombs BOMB is offered at the wall from the door (Link's
  own, nothing on demand), and a wall bomb that catches no Like-Like nets +0.50 (−0.25 used, +0.75 the wall; +0.31
  where a predicted hit is spoiled), never a wasted bomb.
- **Ganon 9x42: the opening walk-stab, then only the sword and the silver arrow, for the next retrain** (the owner,
  Dec 8, after watching 2.0.3.0: "the ganon fight was abysmal. It worked, but could have been a lot better. Ganon
  always starts in the same spot and can be sworded immediately by just walking up and stabbing him. Then link stood
  around and threw his boomerang. [...] we want to ensure that the ganon fight does the walk-stab right off to get one
  hit out of the way, then disable boomerang for that room [...] The only things link should use in that room is the
  sword and the silver arrow to finish the fight. It may not matter now, but if we stop giving ganon's position away
  that's going to be a big deal"). **No reason to keep the boomerang**, from the code (`c/bank4/ganon-draw-collisions.c`
  `Ganon_CheckCollisions`; enemies.md "Ganon"): blue, only the sword in slot `$0D` is tested (fully extended, while
  he is invisible); brown, only a silver arrow in flight in slot `$12`. The boomerang, bombs, fire, the sword shot and
  the rod are never tested: no damage, no stun. It can't fetch anything either: Ganon never drops an item, and the
  Triforce of Power is the room item, taken only by Link's own position (`Item_TryTakeRoomItem`; the boomerang
  carries dropped items only, `Drop_UpdateItem`). It costs item-screen trips too (seed 1227: two in 9x42). So:
  BOOMERANG masked in 9x42 (and no item-screen trip to it there); then the sword phase, the silver arrow when he
  turns brown. **The opening hit is free** (the owner, Dec 8, correcting the lead's "not free": "Even if he's moving
  he can still be hit. You aren't hitting before he starts moving, you are hitting JUST AFTER he starts moving. The
  fixed position + fixed link movement means that if you can hit him at all, you CAN hit him every time. And you can
  hit him at all. The fireball sometimes gets in the way, but IIRC that's just a choice of whether you take a hit,
  not whether gannon gets hit"). The facts behind it: he always spawns at (`$50`, `$5D`) (827 of 827 arrivals; enemies.md
  "Ganon"), Link is halted through the same 258-frame scene, and the known line (up the X `$78` column to row `$6D`,
  left to X `$70`, as he steps toward Link; `C115-9x42-opening-fastest-hit`) lands 71 frames after control, just after
  he starts moving. On 2.0.3.0 (8 wins of the 1000-game set, games 0, 1, 3, 4, 7, 8, 9, 10) the network's first hit
  came 301-304 frames after control in 6 of 8 and 429-435 in 2: ~4-6 s (230-360 frames) a run lost against the line.
  The first decision was that walk-stab: **built as a forced macro for 2.0.4.0** (GanonScout, Dec 8: routes.yaml
  `macros: ganon_opening`, `zelda::objectives::ganon_opening`, `Executor::walk_ganon_opening`). **Confirmed in the
  emulator** (GanonOpening, Dec 17; `~/zelda/research/ganon-opening/README.md`): the line hit on 904 of 904 real
  arrivals (gen5-teachers' 560, 2.0.4.0's 144, 2.0.3.0's 200; every frame phase), 71 frames after control, nothing
  hurt or dead before it; gen5-ganon it1600 and 2.0.4.0 hit at 71 on every one (the macro), 2.0.3.0 at a median 291
  (220 frames, 3.7 s, a visit lost to it). **Tweaked for 2.0.5.1** (branch `ganon-opening`): what the macro left was
  his corner. The hit's frame parity picks where he comes back (`$30` or `$B0`, `ganon_next_spot`), chance under the
  fixed timing (`$30` on 333 of 616), and gen5-ganon's second hit came 126-134 frames after the opening at `$B0`
  but 311-370 at `$30` (133 and 153 of 286 fights): the stab now waits a frame when its hit would send him left
  (a look-ahead of the swing, `GANON_OPENING_SPOT`), stabs from X `$72` and walks Up on the scene's one free frame
  and the frame after control (`ganon_opening_lead_in`): the hit 67-68 hidden frames in, at `$B0` on every arrival
  tested (24 fixtures, delays 0-3). **Measured** (Dec 17, c1-768 playing, 300 runs from `261214-gen6h`'s 9x42
  arrivals, old macro vs new, the same arrivals by seed): on the 152 that open on the route's spawn (the chain's
  reset drew other spawns for the rest, where nothing changes) his corner went `$B0` on 152 of 152 (the old macro: 71
  of 152), the first hit 67-68 frames in (old: 71), and the room took 168 ± 19 frames less a visit won by both (median 181.5;
  1366 against 1550 frames median, 150 and 149 of 152 won); 329 frames less where the old one sent him left, 12
  more where it already sent him right (the earlier hit shifts the network's own second hit, and an odd gap flips
  the third hit's corner in 5 of 70: the stunlock below).
  **What's left in 9x42:** keeping the corner on every re-hit (an odd delay flips it: ~250 frames on about one fight
  in ten, the stunlock below), the brown phase's arrow (137 frames median, 130 at best) and the ~510 frames from the
  kill to the exit.
  Why it will matter more: today the observation shows where Ganon is while he is invisible; a fairer observation
  that hides it leaves the known spawn as the one predictable hit.
  **Then stunlock him at one corner** (insight-uses #7, R2; C112-C114, bosses.md; enemies.md "Ganon"; the owner, Dec
  8: "add this to the ganon thing"): after a sword hit he is visible and still for 64 frames, then reappears at Y
  `$A0`, X `$30` if the frame counter is even on his timer-1 frame, `$B0` if odd (an odd number of paused frames
  in the visible phase swaps it). With L = `FrameCounter AND $3F` at the first hit (L ≥ 1) and each re-hit d frames
  after he vanishes, he fires nothing while L + Σd ≤ 64 (247 real chains fit); even d keeps the corner. Camp that
  corner facing up against the bottom wall (X `$B0`/`$B8` or `$30`-`$46`, Y `$B1`-`$BC`) and press A 5 frames
  before he reappears; after the brown phase he always returns at `$B0` (C113), so a missed silver arrow camps
  there. Worth ~8-12 s against 9x42's 27.1 s median (2.0.1.0's wins) and no sword-phase fireballs [estimate].
  Teach it by demonstrations or a ganon curriculum track; the room keeps the frame phase in the observation, so
  the parity is computable. Test first: `C114-9x42-lock-L52-sum64-no-fireball` and `ganon_spots.py`.
- **The 10th-kill bomb primed on a monster that can't drop, after 2.0.3.0** (the owner, Dec 5: "Investigate how often
  the 10th bomb comes up, and we bomb-kill something that doesn't drop (like-like, gel, keese), priming the bomb, but
  then needing to kill something that drops bombs to get it [...] record in the backlog (not for this run) to do
  something about this...maybe, it depends how often it comes up"). Prime82, over 2.0.2.0's 1000 games
  (`~/zelda/brainstorm-primed-bomb.md`): 298 times in 263 games; the bombs collected 111 (37%, a median 11 s later,
  often rooms on: leaving a room never clears the armed drop), lost 187 (a monster's hit 127, 61 of them in Gleeok's
  4x13; a Bubble's touch 57, which does no damage but clears it through `asm:Link_BeHarmed@ResetHelp`, 46 in the
  Breakfast Room 4x32; death 2; a fairy 1); more non-dropping kills after priming in 207 (1,944 kills, mostly the
  Red Keese of Vires split by the sword). Net +0.35 bombs a case, by room: it pays in 3x5a, 5x66 and the cellars 3x0f,
  5x07; it loses on Level 4's stretch from 4x51/4x21 to Gleeok (−34 bombs per 1000 games; 4x21's is the wall bomb,
  collected 1 time in 50) and in 9x14's Like-Likes (−11). Options: `tenth_off` for the Level 4 rooms and 9x14 (about
  +45 bombs per 1000 games); dropping monsters as targets while a drop is armed; a Bubble's touch counted as a loss
  while one is armed. Re-measure on 2.0.3.0 first: the Vire split's pricing, the 2-enemy bomb rule in 4x31/4x32 and
  the settlement change how often it arises.
- **Three blank targets on re-visits only, after 2.0.3.0** (Stage85's scan, Dec 7,
  `scripts/experiments/r42_blank_targets.py` over every walk state and the `harvested/261207-gen3t` arrivals; M28).
  With the one vertical rule (target85) the arrivals that are blank (no direction, the objective set) where the
  walk's state of the same door is not are three doors: 7x1c W, 7x49 S and 8x3e S, in re-visits from seeds 1008,
  1009, 1068 and 1081 (the team walking Dungeon 7 again after the 7x0d grab). Not the M28 cause: a dungeon door
  fixes where Link stands on entry, so the arrival stands where the walk's state does, and the difference is on the
  target side (the objective set while no target tile is reachable at the first decision: the re-visit's monsters not
  yet active, or every monster tile cut off; FableTarget85b's reading, not checked). To do: load one blank arrival of
  each door and print `objective`, the room's enemies and the wavefront's grid at the first decision; then decide
  whether the objective should be empty there or the target should name the exit. No teacher trained on the walk met
  them, so the re-visit plays them blind until then.
- **Patra 1 and 2: sword through the orbiters when bypassing, for the next retrain** (the owner, Dec 8: "link
  didn't sword through the 'bees' to avoid damage when bypassing him [...] Did the same on patra 2"). Review203 over
  2.0.3.0's 1000 fresh games (`~/zelda/slices/2.0.3.0-a3-mwg-s1/patra-bypass/README.md`): the 9x16 bypass took
  damage in 428 of 445 visits, 1.09 hits a visit, all 2 hearts (no ring), 463 of the 487 hits from orbiters; 350 of
  the damage visits never swung, and only 86 of 445 visits swung at all. The 9x61 second pass took damage in 536 of
  583 visits, 505 of them with no swing, and 17 deaths. Swinging through would have carried beams to Reverse C
  (9x10) in 53 games instead of 16; not to Patra 3 (9x10, 9x30, 9x05 and 9x04 hit those games anyway). Idea: a
  reward or mask shaping for the sword through the orbiters in the Patra crossings, and the hit forecast covering
  orbiters.

### From the verified insights (Dec 8)

From `~/zelda/insights-uses.md` (the ids are `~/zelda/zelda-curiosities.md`'s; the facts are verified in
`~/zelda/verify/` and folded into `zelda-asm/`). Ganon's stunlock (#7) is in the Ganon 9x42 item above. Nothing
here is scheduled; each names its first test.

- **Fireballs are forecast with the wrong speed** (#1, T1; C49, enemies.md "# Fireball", Behaviour). A fireball
  stands still and harmful for 17 frames, then flies on one of 9 X/Y speed pairs kept in `Fireball_ObjQSpeedX`/`Y`
  (`$41F`/`$444` + slot). `zelda::contact::velocity` reads `ObjQSpeedFrac` (`$3BC`), where `Fireball_MoveOneAxis`
  leaves only the vertical speed, so a sideways fireball reads as still and the hold as whatever the byte held.
  Fix: velocity 0 during the hold, then the pair / 64 signed by `$412`/`$437`. ~0.3-0.9 hearts a run [estimate; statue
  fireballs alone cost ~3 a run]. S, a schema bump (with the next retrain). Test first: forecast against a real
  track on one 8x5e or 5x24 replay.
- **A weapon-efficacy mask: no BOOMERANG or BOMB where nothing it hits is alive** (#3, T3; C85, C117, C129, the
  weapon lines of enemies.md). A table by monster type of what BOOMERANG, BOMB and ARROW do (damage, stun,
  nothing); offer the item, and the item-screen trip to it, only while a live monster it affects is in the room or
  a drop lies for the boomerang to fetch. Each trip is 123-125 frames; seed 1227's win made 44. ~5-30 s a run and
  fewer wasted bombs [estimate]. S, no retrain: 2.0.3.0 can play with it on paired seeds. Generalises Ganon's mask.
- **A flashing monster cannot touch Link** (#4, T4; C40, mechanics.md "# Combat", Order and gates). While its
  `ObjInvincibilityTimer` runs nothing is tested, touch included (1,939 overlap episodes in 50 games, no hurt but
  the exceptions). `contact::harms_on_touch` ignores the timer, so a just-hit monster reads harmful for ~32 frames.
  Add the test, keeping `harms` for the Ghini, the Wizzrobes, a Peahat taking off and Patra with live children.
  Small payoff; S, bundle with the fireball fix's schema bump. Test first: count decisions with a flashing
  monster's `harms` set.
- **Bomb walls: stand at the wall through the blast** (#5, R1; C23, items.md "# Bombs"). A wall is tested once, on
  the frame the blast ends (72 after the bomb is laid), skipped if a door command runs then; bombs never hurt Link.
  Measure first on 2.0.3.0's replays: frames from frame 72 to Link entering the doorway, and his distance from the
  wall at 72. If he steps back, make the wall tile the target through fuse and blast. Up to ~17 s a run [estimate:
  ~25 walls × ~40 frames]; nothing if he already waits. S to measure, M to fix. **Measured (W5, BombEcon, Dec 8; the
  same 407 games, `~/zelda/research/bomb-econ/w5.py`): he already waits; nothing built.** From the blast's end
  (frame 72) to the doorway (the play mode leaving 5) the floor is 11 frames (the door command's 8 and a step);
  at 4x21, 4x11, 5x66, 7x0c, 7x29, 7x1a, 6x28, 9x56, 9x06, 9x04 the median is 10-18 and Link stands within 8 px of
  the wall in 58-100% of blasts. The frames above the floor, outside the wall-fight rooms (1x53, 3x5b: a fight under
  the fuse by design) and two that are no waiting (8x4c: the route turns away for the key; 8x3e: its N wall is no
  route wall), are 2.2 s a game, spread: 7x69 25 frames median, 3x4c 29 (Link stays on the bomb spot 16 px back,
  which keeps him out of the corner blade traps' column, `objectives::bomb_spot`), 7x19, 9x31, 8x6e, 5x65 about 5-9
  frames a game each. Making the wall tile the target would save at most part of that.
- **Wallmasters by the exact flush rule** (#8, T6; C93, C95, enemies.md "# Wallmaster"). A hand comes only when
  Link's X is exactly `$20`/`$D0` or Y `$5D`/`$BD`, not in a corner square, one per 96 frames. `critique_wallmaster`
  penalises whole wall tiles. Shape on the exact pixels (a `flush` input beside `wallmaster_cooldown`); in 7x0d stand
  flush facing along the wall to summon hands into the sword. 7x0d cost ~3.4 s a winning run (5 of 2.0.1.0's 133
  wins sent back to Level 7's entrance). S. Test first: `~/zelda/verify/tests/P93-wallmasters.py`.
- **Manhandla: one bomb where the base will be at the blast** (#11, R3; C141, C142, enemies.md "# Manhandla"). A
  bomb within 8 px of the base on both axes kills all four hands and the base (3 of 102 real fights). Aim at where
  the base will be 48 frames on (its speed and direction are in RAM); a placement probe and a bombs-per-kill
  measure, a Dodongo-style trainer. ~1-2 bombs and 1-3 s a run [estimate]. M. Test first:
  `C141-3x4d-one-bomb-four-hands`, scripted placements from `d3first_3_4d`.
- **Keep the 16th-kill fairy** (#12, T9; C53, C57, C58, mechanics.md "# Combat", Kill counters). A Keese, Gel,
  Like-Like or Armos as the 16th kill, a 17th within ~19 frames, or a 15-to-17 double kill throws the fairy away
  until kill 272. While `fairy_next` is set, mark those kills non-targets and pay the pickup like a heal (the
  `bomb_windows` machinery). M. Count first on 2.0.3.0's replays: streaks at 15 whose 16th was a no-drop type or
  a double kill.
- **Kill a Goriya while its boomerang is out** (#13, T10; C64, C65, enemies.md "# Goriya"). Such a kill takes one of
  the room's 4 shots with it until Link leaves (not on the catch frame); four silence the room. A small reward for
  it in 7x1b, 7x49, 7x2b, 2x1e. 7x1b ended 40 of 2.0.2.0's 1000 games. M. Test first: scripted kills from
  `d3first_7_1b` entries.
- **7x1c: one small Digdogger, then out W and back** (#14, R4; C128, C130, bosses.md). Bosses don't recur: once one
  small Digdogger dies the room is saved empty. In the ~15% of visits the `recorder: near` line leaves some alive,
  make the objective "out W and back" instead of chasing them; ~5-10 s and the statue fireballs in those visits
  [estimate]. S-M. Test first: `C128-7x1c-one-small-killed-out-and-back`.
- **Aquamentus's safe stances and tempo** (#15, R5; C121-C123, bosses.md). Only the head's 16 × 16 box touches; the
  stances row `$75` ~14 px left facing right, rows `$7D`/`$85` facing right, row `$8D` facing up on X `$B0` took 0
  touches in 32 walked fights. Targets at those stances in 1x35 and 7x2a, demonstrations from the walked fights.
  M. Test first: `~/zelda/verify/tests/play/aqua.py`.
- **Dodongo: one bomb at a time, then the stab** (#16, R6; C124, C125). Only bomb slot `$10` is eaten; a stab while
  stunned forces a bomb drop. Mask a second BOMB in 2x0e while the first is out. ~0.1 bombs a run (12 of 102 real
  kills were two-bomb). S. Test first: replays.
- **Small beam corrections** (#17, T11; C4, C5, C21, items.md "# Sword beam"). `penalty-lost-beams` should use
  `holds_beams` (last heart at least half full) rather than exact full health; mask BEAMS facing a side wall from a
  dungeon's outer column (no beam is made). S. Test first: `C05-1x73-beam-sound-no-beam`.
- **Micro-saves and the frame rule** (#18, R7; C199, mechanics.md "# Random numbers"). Stairs and cave walks move on
  frames where `FrameCounter` is a multiple of 4, so only whole frame rules count before them. A rule for judging
  small saves (C161 ox22's wide door, C158, C177, C15, C19), not worth building alone.
- **Up+A on controller 2** (#19, K1; C165, mechanics.md "Mode 8"). CONTINUE without dying keeps the inventory, sets
  3 hearts and restarts at the level's start room. Candidates: Level 9's walk out after the silver arrow (13
  entries) and Level 5's second passes; the price is arriving at Ganon on 3 hearts. A different category from
  `d3first`'s; S per leg to price with the route search, emulator first.
- **The raft skip** (#20, K2; `zelda-asm/c/RAFT-SKIP.md`). From 0x46's shop cave into Dungeon 4 without the raft.
  Nothing on `d3first`; price it for a route that puts Level 4 before 3 or skips the dock warps. M.
- **The keyless pass** (#21, K3; C175, world-doors.md). While a door command runs, a locked door lets Link through
  with 0 keys. Nothing on `d3first` as built; a tool for key-tight routes (rooms listed in the insight). M,
  `C175-in-play.py`.
- **100%: the economy** (#22, K4; C185, C186, C189, C191, C192, C162, C169, C170, C54). Money-game rules, rupee cap,
  potion and bomb-upgrade order, bracelet and rock moves, and the 15-kill graveyard fairy bank. For a 100% route.
- **100%: combat with the full kit** (#23, K5; C35, C34, C38, C39, C82, C3, C139, C140, C144, C145, C105). Rod and
  sword together, the clock on Red Wizzrobes, the magic shield, Lanmola, Moldorm and Peahat lines. For rooms
  `d3first` does not fight.
- **TAS and RNG** (#24, K6; C198, C52, C185, C203). Pauses reroll later outcomes at no game time; drops are fixed by
  the kill cycle. TAS only: the network does not see the random register. Ganon's corner flip (#7) is the one
  exception, through the frame phase his room keeps.
- **Rejected: kill a Zora before the docks** (#9, T7; C96). The owner, Dec 8: "You need the magic sword to
  reliably kill a zora, unless you had some other suggestion. Zora heals when it submerges, so you have to land two
  quick swords in succession (and beams are too slow, it has to be next to you)."
- **The blue Wizzrobe's cast lane as an input, for the next retrain: encoding A** (#6; C80;
  `~/zelda/research/wizzrobe-lane.md`). The game's test: a blue Wizzrobe casts every 32 frames, only when not
  teleporting and facing Link, and only with Link in its row (13 px above its Y to 2 px below; it stands at 16n−3) or
  exactly on its column; so half a square below the row (and half a square either side of the column) is never cast
  at, sword reach kept. In 9,000 replays (2.0.1.0-2.0.3.0) no cast came 3-12 px below the row (20,201 facing beats
  within 3 squares) or off a column (26,834); 2 in 1,439,457 where the rule says none. No version learned it: Link
  stands half a square below on 23-35% of level beats (chance about a third), takes 40-65% as many hits a beat there,
  and 750 of 2.0.3.0's 848 blue spell hits in 1000 games came in the lane within 3 squares (up to ~2.3 hearts a run
  reaching Level 9, an upper bound). Today `entity_threat` `lane_*` and `entity_shooter` are 0 for blue Wizzrobes and
  `entity_rel` `in_row` reads above and below the same. **The owner, Dec 8: "A only"**: fill `entity_threat`
  `lane_ready/wait/in/soon` for blue Wizzrobes with that exact test (no new columns; a schema bump, with the retrain).
  **B, to investigate after the next retrain** (the owner): `entity_wizzrobe` `cast_stand/N/S/W/E`, whether it would
  cast if Link stayed or stepped half a square each way (the input that names the spot).
- **The Darknut's bomb parry: already learned, no input needed** (#10; C77, C78; `~/zelda/research/darknut-bombs.md`).
  The rule (`weapon-damage-death.c`): parried when, on the blast frame, the Darknut faces opposite to Link's facing
  when he laid the bomb (24,691 of 24,745 hits match). Over 4,846 replays (2.0.0.x-2.0.3.0, 17,438 bomb-Darknut
  pairs) the network lays head-on 14% of the time (random 25%, facing it 31%), the same in every version. What is
  left is the Darknut turning during the 48-frame fuse: head-on parried 61%, from the side 48%; 77% of parries are
  not head-on; 60% parried when Link faced the Darknut while laying it, 7% when he didn't. 11% of bombs that reach a
  Darknut are lost to a parry (about 0.9 a 2.0.3.0 game, mostly 5x05 and 8x5e), 55% of parried blasts still hurt
  something; blasts on a Darknut still flashing from a sword hit waste more (27% of pairs). If anything: "don't lay a
  bomb while facing the Darknut" (3x5b First Factor lays head-on 43%). The facing and next turn are already inputs.
- **Rejected: no RECORDER while Link flashes** (#2; C171, C13; `~/zelda/research/recorder-flash.md`). Over 3,730
  replays (2.0.0.0-2.0.3.0, 8,343 whirlwinds) a whirlwind was missed because Link flashed at the play 12 times, all
  before 2.0.2.0 and all from the hit's knockback moving him off the row; 0 in 2,021 replays of 2.0.2.0 and 2.0.3.0,
  where the mask would have held back 157 plays, 129 of which worked. The clock was never held at a play.
- **The dock wait at ox55 and ox3f costs the whirlwinds** (found by the #2 study). 833 of 8,343 whirlwinds were
  missed (816 from a hit while Link waited on the dock row, all but one at ox55 or ox3f) and 420 more abandoned; on
  2.0.3.0 ox55 misses 24% (and 13% more end with Link rafting north to ox45), ox3f 7%; a miss costs ~1,350 frames
  (~22 s), 0.32 a game (~7 s a game). The route plays twice there, so Link sits through two 152-frame freezes while
  the monsters' timers run, then stands ~58 frames; the first hit comes 40-60 frames after the last freeze (743 of
  1,224). To look at: which monster hits him (the Zora, ox55's red Octorok), whether the Zora's shot lines up with
  the end of the second freeze [guess, unchecked], and a play timed off the Zora's cycle or a different spot on the
  row. Tools and a line per miss for slicing: `~/zelda/research/recorder-flash-tools/`.

- **Re-walk the 20 early doors before the next generation's preflight** (Dec 20, the owner: "Rewalk if you think they need to be"): 20 of the 74 `d3first` start states walked in November no longer reproduce byte for byte on today's code (timing and small counts). Re-walk them with `entry_states walk --segment` at the start of the generation after 2.0.6.0, then the audit. **Why they moved** (DoorsCheck, Dec 20, `~/zelda/research/early-doors/README.md`): not emulation (November's actions give November's machines on today's code); three intended play-code changes of Dec 8: a cheated bomb selected without the item-screen trip (`9e499325`; 3_3ds, 4_01s, 1_43s), BEAMS offered as SWORD where the shot is deleted at once (`551a4bb9`; 9 overworld and Level 3 doors: the explorer finds another way), and the path map's dead-end ladder rule (`4d471553`; 8 doors in Levels 4 and 1). The other 54 early doors differ only in file format (version 6, no WTCH section).
- **A PPO arm for 2.0.6.0: the heart price refit from 2.0.5.0's games** (Dec 20, decisions): a hit at full hearts in Dungeons 3 and 4 from 0.7-0.9 to about 0.3; measured against the current table on whole games and speed.
- **Flaky test: `tests/native/test_pool.py::test_a_finished_chain_run_can_hold_its_last_frame[False]`** (Dec 20): failed
  once in 6 ms in the full parallel suite on r45-int `8b1be523` (load about 45, two trainings), passed 3 of 3 alone
  (`-n 0`). No traceback was kept in the timing log. Find what it races on (a fixture shared between workers, or the
  pool's first reset racing `wait_idle`) before it hides a real failure.
- **The target's path distance saturates at 32 tiles in the observation** (`TARGET_DISTANCE_SCALE`; found Dec 20 by
  Stage1Run206b at 3x4b S, `~/git/triforce-gen69/target/s1run206/stallprobe.py`): where the way to a target is a long
  detour (3x4b's key inside the block C, Link in the bottom lane east of x≈150), the distance reads 1.0 whatever Link
  does and only the first-step direction tells the network which way to go (the reward still pays the full
  difference). `gen7-walkers/r1` dithered there in 10 of 300 visits while the path map and reward were right. A
  longer scale (or a second, coarser distance) is an observation change for a future schema; measure how often a
  route target sits past 32 tiles first.
- **Done for 2.0.6.0 (Dec 22) and 2.1.0.0 (Dec 26, dropped packs of bombs too): the sampler takes its visits by strata**
  (docs/lab.md "Mined demonstrations"). **The demonstration sampler's fastest tier drops every hurt pickup** (HeartDrops, Dec 21,
  `~/zelda/research/heart-drops/README.md`): with 2.0.5.0's 5,000 games, doors with enough qualifying visits switch to
  the fastest 10%, and a hurt visit that heals (the criteria require taking a reachable heart while hurt) is slower,
  so 7x1c, 5x24 and 1x35's demonstrations hold no hurt pickup at all (gen12/gen14; 2.0.4.0's had 55, 17, 3). 2.0.6.0's
  Digdogger and Aquamentus teachers take 17-44% of heart drops against 2.0.5.0's 70-91%, fairies fall more widely.
  Next generation: split the speed tier by whether a drop fell while Link was hurt (keep the fastest of each). The
  survival at stake this generation is small (about 0.1-0.3 points a game; drops before a triforce are worth nothing),
  and the reward in heart-priced tasks itself prefers leaving a heart more than 20-30 frames off the way.
- **Done, as above: the demonstration sampler also drops whole fights** (Waiting, Dec 21, `~/zelda/research/waiting/README.md`): at
  Patra's 9x16 W the fastest 10% of 2.0.5.0's visits are the walk-throughs (201 of 300 arrivals don't fight), so
  `261219-gen14` holds no fight row there (gen11: 4,725), and the teacher's fight there is passive (long WAIT streaks,
  every enemy more than 32 px away). The sampler fix for the heart drops should keep each door's fights and its hurt
  pickups apart from its fastest visits. Also: the exit check counts WAIT by decisions, so one-frame timing waits
  (a Leever's surfacing at 0x0b E, a Wizzrobe stepping into line at 9x05 E) read like idling; count it in frames.
- **A PPO run can freeze for good on the KL rollback, and nothing says so** (Dec 22, `triforce/ppo.py`): when one
  gradient step moves the policy past `kl_rollback * target_kl` (0.08), the iteration is undone, weights and optimizer
  alike, and the next one tries the same step size again. `gen7-darknut-5x05/c1` rolled back 88 of its last 90
  iterations from it511 (2 updates each, KL about 0.1) and stayed in its collapsed policy; `gen5-ow-boulder/c1` rolled
  back all 300 of its iterations, so it trained nothing. The other gen5-gen7 teachers had 0 to 16. Do: a health flag
  (say 10 rollbacks in a row) that stops the run and names the last checkpoint before them; then try halving the
  learning rate after a rollback, measured before it becomes the recipe. What set off the big step at it510 is open.
- **The exit check compares unlike starts when a task's reset draws differ between the sides** (Dec 22): each side's
  starts come from its own checkout's task, so darknut's 3x5b W (2.0.5.0 drew a full bag for half the resets) and 3x59
  N (exactly 4 or 8 bombs) read 835 against 488 frames for the same play. Give both sides the same drawn starts, or
  refuse a comparison whose draws differ.
- **Fixed in 2.0.6.0 (PbrsFix, `853123bf`): the walking potential is held through a gap** (found by RewardHunt, Dec 22:
  one step paid +293,031,584 at 7x0d; `gen7-wallmaster-7x0d/7x0d` it847 had a value loss of 4e24; mistakes M41). Open:
  (1) retrain the 7x0d teacher on the fixed reward next generation and compare with it1300; (2) a health flag in
  `lab.health` for `charts/reward_abs_max` above the bound or a value loss over 1,000, so a run says so itself; (3) a
  20-iteration 7x0d smoke warm from `gen7-wallmaster-7x0d/7x0d-it000800`, where the blow-ups happened; (4) debug
  assertions for the other crates in `release-tests` (11 asserts in policy, replay, zcore and zelda never run in the
  suite).
- **From TeacherTools (Dec 22), for the next generation's stage 1:** stamp every gen7 exit-check record with its draws
  (`teacher_check --stamp-draws RECORD --base-code` its frozen worktree) before one is named in `--base-records`;
  calibrate the WAIT floor (+0.10 of the frames) and the tables' 8-frame time floor on split halves; record rewards
  in evaluation replays so the bomb read takes the reward's own verdict (the no-swing misses included); run
  `teacher launch PLAN --run` once on a two-teacher plan with a room continuation before depending on it; give WAIT
  share and drops taken the same spread-by-run rule as the bombs. Closed by the tool: "the exit check compares unlike
  starts", "count WAIT in frames".
- **Dec 22 closures and what is left of them (GenFixes):** the flaky pool test is fixed (`0c202e62`: the test's race;
  1 in 62 runs before, 0 in 51 after). The KL-rollback freeze is flagged and stopped; still to do: continue
  `gen7-darknut-5x05/c1` from it500 with and without `--rollback-lr-factor 0.5` on the same seed before any recipe
  uses it, and what set off the step at it510 is open. The sampler is fixed (`451bcc16`): next generation, build the
  index with it, sample, and read P2's snapshot check before a teacher trains. **19 strata ran short (212 visits):
  7x1c W 63, 7x1a cave 33, 7x29 cave 28, 8x5e S 20, 6x68 S 16, 5x24 E 15: more games of the same habit will not
  supply them; the demonstration rewrite could (re-walk a hurt visit to take the drop), to be designed.**
- **The 32-tile cap, measured** (GenFixes, `~/zelda/research/genfixes/target32.md`; 227,430 decisions of 2.0.5.0's
  games): 2.7% of decisions read 32 tiles or more, and another 2.7% read the same 1.0 with no path at all; 37 of 267
  steps. Every visit of all 18 equipment-room steps (22-33% of their decisions), ox1e E>W 79%, 3x4b S 11.7% of
  decisions (up to 63 in a row), 9x14 8.9%. No path: ox55 N 47%, 3x4a E 28%, 7x0d W 23%, 8x3f W 22%. For the next
  observation schema: a longer scale, and "no path" told apart from "far".
- **RewardHunt's shortlist (Dec 22; `~/zelda/research/reward-hunt/README.md`, 92 of 2.0.5.0's games scored with
  training's own rewards; tool `crates/pool/examples/reward_score.rs`, on `main` since Dec 24):**
  - **A stall is nearly free in 29 of 34 tasks:** standing still for ever costs at most 2.6 discounted, and a stall
    cutoff is not a failure in goriya, wallmaster, like-like and lanmola (the mechanism exists since round 34). 7x28's
    stuck visit is worth -0.45 at entry (a clean pass +12.7); 14 of the 25 slowest wins stood 2.3 to 5.5 minutes in
    9x14. A PPO arm candidate for 2.0.6.0 (the owner to say, it is a price).
  - **Overworld bomb walls pay nothing for the wall** (`critic.rs:594` returns at level 0): the route's own bombs at
    ox05 and ox2c net -0.42 and -0.23 every game; a mistake, small.
  - **A cheated wall bomb nets more than Link's own** (+0.79 against +0.60: no term reads whether a bomb was granted),
    and a missed bomb at Manhandla costs 0.25 and nothing else (5.4 laid, 2.0 cheated, 3.6 missed in a median win).
  - **A far beam kill pays in rooms the route only crosses:** +0.49 return at entry for 21.6 frames, above 0 at 40 of
    41 crossing doors. The beam terms should read the objective, or pay less in crossings.
  - **A parried shot pays 0.50 (goriya's task 0.75), a sword hit 0.25:** 7x1b pays 5.87 a visit from parries against
    1.66 from sword hits and an exit worth 3.51 at entry. Intended (round 40; the owner, Dec 5); listed for his eye.
  - **No frame is charged:** the exit's 20 fades with the room's length; at 5x05 a second costs 0.14.
  - Left to do when the queue is free: the 57 failures not yet scored (five 7-minute jobs) and the examples as
    reward-play replays (one 8-minute job); commands in `~/zelda/research/handoff/RewardHunt.md`.
- **The manifest does not see the heart-price table** (PPOPrep206, Dec 22): `triforce/heart_value.<route>.json` is
  loaded from the module's root and only game.yaml and routes.yaml are hashed, so `--same-recipe-as` passes two runs
  on different tables, and a table can only be swapped by a worktree of its own (2.0.6.0's heart arm: `ppo-206h`).
  Hashed into the manifest since Dec 25 (`data.tables`, with the hearts and bombs table); still open: let a task or
  `--data` name the table.
- **`triforce/chain_hp.d3first.json` grew threefold in a generation** (Landing206, Dec 24: 5.7 to 18.6 MB, 2.0.5.0's 5,000
  games in place of 2,000): it could be stored compactly.
- [x] **The disassembly's stage 3 as C** (AsmC, landed Dec 25): banks 0, 2 and 3, 24 files, all proven; with the earlier
  banks, all the code the game runs from power on to the credits is C (`zelda-asm/c/STATUS.md`). Left open: mutation
  scores of banks 1, 4, 5, 6 and 7 taken before Dec 25 counted a mutant past its time limit as killed, so a loaded
  machine may have hidden a survivor; only a rerun of `prove.py --mutate` shows it (hours of queue; do it when it is idle).

**The 100% line (Hundred, Dec 22; branch `hundred2`, `~/zelda/research/hundred/`):**

Under the "REMIND THE OWNER at the 100% run" item, replace "built on branch `hundred`" and "`hundred-wire`" by
`hundred2` (`docs/hundred-wiring.md` stays on `hundred-wire`: it was not carried), and add:

- **A candle fire's burn is credited a step late** (Hundred, Dec 22; `~/zelda/research/hundred/AUDIT.md` Finding 1).
  The look-ahead starts when the fire comes to rest (`GameView::animation_state`: a fire is active in state `$22`
  only), a step or more after CANDLE; a burn while it flies goes to whichever step it falls in. Paid once and in
  full, to the wrong step. Before the candle is "uncapped" as a weapon: follow the fire from state `$21`
  (`zelda::change`), and decide whether `fire_active` should too (an observation meaning change). The test is written
  and ignored: `crates/zelda/tests/hundred_items.rs::a_candle_fires_burn_is_credited_to_the_step_that_lit_it`.
- **Hearts are read in halves; a ringed hit can be invisible** (Hundred, Dec 22; AUDIT Finding 2).
  `GameView::health` counts half hearts. With the blue ring a touch takes a quarter, with the red an eighth: off full
  hearts `health_lost` is 0. For a run with the red ring (100%; any% before 2.0.3.0): read hearts in 256ths for the
  reward, or leave it. A reward decision.
- **Cheated candles are not in "uncheated"** (Hundred, Dec 22). The candle cheat's count (`cheated_candles`,
  `_native.CHEAT_ITEMS`) is in every chain record at 0; `run_stats.ITEM_RUN_FIELDS` still lists bombs, keys and
  rupees. When a route turns `cheats: {blue_candle: true}` on, add it there and read older stats files as 0.
- **The wand's executor shares the attack's turn loop but not its swing wait** (Hundred, Dec 22).
  `Executor::run_attack` keeps its own press-and-wait (it plays the split swing's turn); `press_and_wait` is the
  wand's. When WAND becomes an action kind with the split swing's forms (action schema 6), the two become one.
- **ox27's wrap rows `$55`-`$6D` land Link in a closed pocket of ox26** (HundredScout, Dec 15): to fence off in
  game.yaml (`wrap_in: [7, 10]`) when ox27 and ox26 become route data.
- **The 100% route as data: what is left after `hundred-a`** (`docs/routes/hundred.md` "The route as data"): cave
  rooms for ten caves, waypoints for seven items, the wrap keys of ox26 and ox27, the `shortcut` entry and exit, the
  bracelet's rock in the MOVE mask, the bomb-upgrade men and the letter as objectives, WAND.
- **A walk resumed inside a stretch loses the stretch's plain doors** (Hundred, Dec 22; read in the code, not run:
  `triforce/entry_states.py` `walk`). A resumption deletes every door whose route step is past `--start-step`
  ("the abandoned branch"), and a stretch's plain way is walked only when the stretch's first clip step is crossed.
  The plain steps' indexes lie between the clip way's and the rejoin's, so `--start-step` at a later clip step of
  the stretch deletes the plain doors and never walks them again; nothing says so. Either refuse such a
  `--start-step` naming the stretch's first step, or walk the branch again. (`d3first`'s stretches too.)
- **`hundred-a`'s open route data** (Hundred, Dec 22): 2:0x4f has no `requires_bombs` (no bomb on demand at its N
  wall; the walk leaves Level 4 with one bomb); its bomb reserves are `d3first`'s numbers, no `bomb_rules:`; 3:0x4b
  is `clear: false`; the tags goriya (2:0x4f) and trap-room (2:0x3f) are a first guess; the lake has no plain way.
  Each is one line of data and none is decided.
- **The walk of `hundred-a` stands at step 73** (Hundred, Dec 22; `~/zelda/research/hundred/WALK.md`): 71 of 98
  steps walked, none failed; the lake and Level 2 wait for the queue. Its states are not installed: installing makes
  every task without `state_routes:` draw them.
- **Reward changes agreed for the next generation** (the owner, Dec 22; decisions): (1) withdrawn: a
  wall pays the same whoever's bomb opens it (the owner); instead **what empties the bag before a wall**: before each
  of 346 cheated wall bombs in RewardHunt's 92 games Link had laid 4.7 weapon bombs since the last one, 1.7 of them
  missing (142 had laid none: too few picked up); at Manhandla a miss costs 0.25 and nothing else (3.6 of 5.4 miss in a
  median win, 2.0 cheated; 0.9 of 2.4 in the fastest). Propose to the owner what a miss should cost there and what a
  drop left lying should, from a table of bombs in and out by room; (2) **no pay for range at all** (the owner, Dec 25,
  replacing "at range only where the objective is a fight"): a beam pays for the damage it lands, whatever the
  distance; the wand study (docs/wand-swing-study.md) says what each network's pay by damage would be;
  (3) `reward-opened-bomb-wall` on the overworld (ox05, ox2c), the mistake at
  `critic.rs:594`. The blocked shot stays. Each with a before-and-after table by room (preflight P12) and a count of
  the steps it changes (mistakes M39). **Built Dec 25, off** (`reward.beam_hit_reward`, `beam_distance_reward`,
  `overworld_walls`, `beam_first_frame`, `weapon_hits_only`; the tables: docs/reward-faults.md): the generation's task
  file names them when the owner's plan is settled.
- **The console's timing, version 2: built, off; the next generation turns it on** (`zcore::Timing::V2`, Dec 25;
  `docs/architecture.md`, "The console's timing", has the rules, the evidence and the steps of the switch). 2.0.6.0 won
  882 of 1,000 whole games on it (seeds 2500-3499) and 880 on `V1`. A `$4010` write in the
  cycle the sample timer reloads takes the old rate, as in Mesen, not the new one, as on a console
  (`Dmc::RELOAD_TAKES_NEW_RATE`, off; decisions 2026-12-26; the owner may overrule until the version trains). The sample timer starts where Mesen's does, by the owner's word, not at
  the 1,024 cycles the chip's circuit gives.
- **A network shape and an action set per route** (the owner, Dec 22: any% isn't polluted with 100%'s items, code or
  network shape): the design to make before `hundred2` is anyone's base: which of the action kinds, observation
  columns and schemas are global today, how a 100% network carries the wand while any%'s stays bit for bit as it is,
  and how a teacher shared by both routes labels a 100% student's larger action set.
- **The bomb ledger of the route** (BombLedger, Dec 23, `~/zelda/research/bomb-ledger/README.md`; the student's 2,000
  games, closing in every one): 4.11 bombs cheated a game. The route needs at least 24 bombs (22 walls, one each for
  Manhandla and Dodongo) against 32 from sure sources, so the budget can close. Uncheated wins pick up more (55.5
  against 48.1), not lay fewer. Where it goes: Manhandla 19% of all cheated bombs, 59% of them from 122 bad fights; from
  Dungeon 5's door to 5x24, 7 weapon bombs are affordable without a drop and the student lays 8.1; 7x19 rose from 0.20
  to 0.54 a game since 2.0.5.0, probably 5x66's new bomb; 1.12 bomb drops a game left with room in the bag. Upper bounds:
  3x4d at most 2, none at 4x31 and 5x66 saves up to 1.8-2.5 a game at no time; 5x05 at most 4 besides, 2.3-3.1 for about
  90 frames. Being played with the student, no training (BombRules); the rules are the owner's to change. **Rooms, 300
  arrivals each (BombRules, Dec 23):** 5x66 with no weapon bomb leaves 0.85 more in the bag and is 24 frames faster;
  5x05 at most 4 leaves 1.05 more for 157 frames; 4x31 with none leaves 1.15 more for 79 frames, half what the ledger
  said (a Vire bombed whole can drop bombs, one split by the sword can't). A cap on granted bombs at 3x4d is not built:
  worth 0.42 a game at most, and 202 of the 228 visits it would cut killed him.
  **Whole games, 300 a set, seeds 1000-1299:** 4x31 and 5x66 none: 223 won (221), granted 2.95 a game (3.83), clean wins
  21 (18). The same with 5x05 at most 4: 222 won, granted 2.60, **clean wins 45**, +5.3 ± 2.5 s where both won, 29 wins
  inside 31:00 (46), best clean 30:42.2 (30:30.9). By room: 5x66 -0.51 bombs at no time; 5x05 -0.35 for 2.7 s; 4x31 -0.37
  for 0.9 s. The third set, 5x66 none and
  5x05 at most 4: 229 won, granted 2.95, clean wins 28, +3.2 ± 2.1 s, 34 inside 31:00, best clean 30:32.8. **5x66 is not
  free after all:** 74 ± 9 frames in Digdogger's room, because an empty bag after 5x05 puts the recorder on B and 5x66's
  bomb used to put bombs back. No set brings a clean 30:00 nearer; they pay once wins are 30-60 s faster. The lead's
  proposal: today's rules for 2.0.6.0, B's limits taught from the start next generation. The owner decides.
- **The time ledger of the route** (BombLedger, Dec 23, `~/zelda/research/time-ledger/README.md`; the student's 1,483
  wins, frames summing exactly). 78.6 s separate the median win from 30:00, and no room holds the minute. Hits cost a
  win about 27 s (11 where they land, 9.9 waiting for hearts to refill at the eight triforces, 6 in later rooms without
  beams); Bubble touches about 18 s (17.2 a win; 9x10 6.0, 7x49 3.1, 4x32 2.2, 8x3f 1.8); missed weapon bombs 5.5 s
  (3x4d 1.8, 5x05 1.4, 3x59 1.0); trips to the item screen for a bomb after the bag ran dry 2.9 s; 5x65 fought on the way
  back 3.1 s; Patra 1 entered with fewer than 4 bombs 3.9 s; aimless walking 2.3 s. The best network in hand at every door
  is worth about 27 s. BombRules' estimate beside it: a clean win under 30:00 is about 1 game in 100,000 today, 1 in 110
  if every win were 60 s faster. The Bubble price (0.05, kept Dec 18) is the owner's; these seconds weren't known then.
- **`board.board_span` can't time a late seed** (Run25k, Dec 24, read in the code): it looks for the clock's start in a
  replay's first 60,000 frames, and a power-on run of seed 14,900 or later still waits on the file-select screen then
  (4 frames a seed), so `board_time` would count the wait as play. No official set reaches such seeds. The control
  event's frame says where to look, as `scripts/clean_games.py` `check_win` does.
- **Zelda's touch is one or two frames before the end of the game** (Run25k, Dec 24; 1,346 clean wins played back: one in
  1,283, two in 63). asm:Zelda_State1WaitForEnding waits on the timer of the slot X is left at, in these traces Link's
  own (`$28`), which still read 2 instead of 1 on the touch in the longer ones; its comment and `level-9.md` say always
  one. So a win's board time is its run's frames + 1 or + 0: only the emulator tells (`board.board_time` measures it).
- **A chain's record is not byte for byte the same run to run: two float sums a room** (Merges206, Dec 24; jobs
  #11474, #11476, #11477). The same ten power-on games (seeds 0-9, team 2.0.6.0, `--parallel 10`) played twice by one
  build give the same result, frames, steps, rooms, replay inputs, memory edits, cheats, end memory and decisions,
  and records that differ in `decisions.act_entropy` (2,287 of the 2,347 rooms) and `decisions.surprisal` (1,927).
  `r46-int`'s build against the six pieces' gave the same picture (2,290 and 1,903 rooms; a room's entropy
  2.9008558958566937 against 2.9008557754859794; at most 9e-6 of the value for the entropy and 3e-4 for the
  surprisal), and so did the official set's games, played at `--parallel 20` (2,315 and 1,969). No decision
  differed in any of the thirty pairs of games. The cause was not looked for (a guess: which envs share a forward
  pass depends on timing, and the probabilities' last bits with it). So "the same run" is told by its replay and
  its record's other fields, never by the record's bytes.
- **Harvested arrivals that can't be won** (PPOPrep206, Dec 24): 9 of 298 arrivals at 7x28 in `261219-gen7h` hold no food for the
  Grumble, so every start drawn from them trains and measures a lost room (3% of the door). A harvest should drop, or name, an
  arrival without the item its route step needs (food at 7x28; arrows, the recorder and the raft where a step uses them), and
  `teacher play` should refuse to count one. The harvest and the audit drop them since Dec 25 (`harvest_audit.needed_items`:
  the food, Gohma's arrows; the recorder and the raft were checked before); `teacher play` on an older harvest still
  counts them.
- **Bomb packs left lying (RewardHunt2, Dec 24-25; `~/zelda/research/reward-hunt/DROPS.md`):** 5,490 packs left with room in the
  bag in 2.0.6.0's 5,000 games (1.10 a game, 0.45 with the bag empty), most of them in six rooms: 7x1a, 1x23, 7x29, 7x1c, 1x44, 2x5e.
  The pack is the one target the network is shown; the door's 20 outweighs its 0.5, and leaving costs nothing in the goriya and
  digdogger tasks. Teachers leave them too. Where leaving one fails the episode (`drops-left`) he takes them (Dodongo 4,666 of 4,666,
  Manhandla 3,882 of 3,886); at 3.0 a pack, 84%. By arithmetic the packs left could cover at most 1.28 of the 4.07 bombs granted a
  game and make at most 796 more wins clean (264 today). To try, on the owner's word: `endings: {drops-left: soft-failure}` in goriya
  and boss-digdogger, narrowed (reachable, 4 or fewer in the bag, ticks left for the walk), as a PPO arm from the landed network
  against its twin; read packs taken, hits, deaths, granted bombs and clean wins.
- **Smaller notes from the same hunt:** a stall that is a failure still pays at the door when the cutoff is 200 steps away (9x10's
  stuck visit, six failures paid, worth +1.04 at entry); the Bubble arm of Dec 23 is to be read against the spread between two
  trainings at one price (0.11 touches a visit at 7x49, 0.22 at 9x10), which its +0.24 and +0.47 at 7x49 still exceed; a far beam
  kill in a room only crossed costs a win about 8.5 s in all (paying beams only where the room must be fought is agreed, Dec 22).
  Tools: `reward_score` and `drop_scan` (`crates/pool/examples/`).
- **The tables of cheated items read the three every route counts** (Hundred2, Dec 24): `run_stats`, `room_stats`,
  `land`'s best-run rule, `evaluate`, `metrics`, `golden`, `replay.cheated`. A route that turns `cheats:
  {blue_candle: true}` on writes `cheated_candles` in its records and names `candles` in its replays' META; teach
  those tables the route's items then (`_native.route_cheat_items(route)`, `runner.ROUTE_CHEAT_ITEMS`). Replaces
  Part 1's "Cheated candles are not in 'uncheated'".
- **The equality proofs as a tool** (Hundred2, Dec 25): `streams.py` (two sets of replays stream by stream, the
  network's float noise counted), `traincheck2.py` and `real.sh` (a training with standing updates on several
  trees), the reward scorer's line compare: today scripts under `~/zelda/research/hundred/proof3/`. A `triforce`
  verb that runs all three against the landed version's tree would make "this branch changes nothing any% plays or
  is paid" one command.
- **A training A/B whose updates are all rolled back proves the rollout, not the update** (the lead, Dec 25):
  Merges206's first check and Hundred2's copy of it had every update rolled back by the KL guard, so the equal
  network hashes were the start's. Use a learning rate the guard keeps, or the guard off, and check that the
  weights moved.
- **A walk does not say whose bomb opened a wall** (Hundred2, Dec 25; `entry_states.walk_crossing`): the explorer
  plays with the cheat ledger, and the replay's terminal info (`cheated`) is dropped, so `walk.json` cannot tell a
  wall opened by a granted bomb from one opened by Link's own. Keep `info['cheated']` in the door's record and print
  it on the step's line; a door reached with a granted item is then named, and the audit can flag the states after it.
- **An express window is too short for a fight the explorer cannot end** (Hundred2, Dec 25): 2x4f on `hundred-a`
  (three Blue Goriyas, a treasure, a bomb wall) took the explorer's four attempts, the sparkle, and more attempts,
  past ten minutes, twice. Walk windows need the regular lane where a step's `clear:` is a fight.
- **Seven old scaffold scripts copy the families' files alone** (`scripts/experiments/r26_walk_scaffold.py`,
  `r27_walk_scaffold.py`, `r28_walk_scaffold.py`, `r28_demos.py`, `r29_fight_scaffold.py`, `r29_route_scaffold.py`,
  `r29_data_ab.py`): such a copy no longer loads while routes.yaml holds a route with rooms of its own
  (`hundred-a`); the refusal names the missing file. Left as they are (the lead, Dec 25).
