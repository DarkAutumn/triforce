# Model versions: what each one was and what it changed

Every version of the model, from the hand-written projects to the fresh generation training now, with what each
changed and how far it got. Built from the history: the `VERSION` file's log (`git log -p -- VERSION`), the release
tags `v<VERSION>`, `docs/experiments/round*.md`, `docs/decisions.md`, `docs/experiments/backlog.md`,
`docs/runs250/`, AGENTS.md "Where things stand", README.md "History", the `v1-original-design` and `v2-stable-retro`
branches, the backup's index (`/backup/triforce/INDEX.md`) and the old development checkout `triforce2` (below,
"History not in this repository").

**The goal, reached: an uncheated win under 30:00.** First by 2.0.6.0's network, `gen7-one/r3c1-s1`, on Dec 24: **29:58.155** (seed 6799),
nothing cheated, no edit in the replay. It is the goal the owner set on Dec 18, and he says it "meets the goal of the project" ("2.0.6.0"
below, "The record run"). 2.0.6.1 played 29:54.644 (Dec 26). **The record of a landed network's official games is 2.1.0.0's 29:25.410**
(seed 64577, Dec 28).

**The best model: 2.1.0.0** (the store's current team, what `play-zelda.py` plays): two networks. Any%, `gen8-one/b-s3-it000600`: 4,529 of 5,000 whole games from power
on, 90.6% (2.0.6.1 89.2%), the median win 30:21.9 (31:00.9), 428 uncheated wins (362), 72 of them under 30:00 (1). 100%, `gen8-hundred-one/c1-768`: 83.9% of 2,500. The best is
not always the newest (decisions 2026-11-28): more games finished beyond noise wins; at parity, faster wins.

## What a version is here

- **One version for the code and the models it plays**, `MAJOR.MINOR.GEN.REV`, in the `VERSION` file since Nov 11
  (commit `65c1f101`, 1.3.1.0; AGENTS.md "Versioning"). `triforce.__version__`, `_native.VERSION`, `pyproject.toml`
  and the Cargo workspace repeat it; every run dir carries a `version` file (provenance only: whether a model loads is
  decided by its checkpoint's schemas since Nov 23). A release is tagged `v<VERSION>` on `main`.
- **`MAJOR`**: only when the owner says so. 2.0 is the `d3first` route (the speedrunners' order) and, from 2.0.1.0,
  the program of one network.
- **`MINOR`**: through 1.9 it counted the dungeons the route completes (1.3 = three, 1.9 = all nine: Dungeons 8 and 9
  landed together, so there is no 1.8). From Nov 19 a minor bump is a big change, with a fresh generation.
- **The third number**: `COMPAT` until Nov 23 (+1 when old models could not load the new code: an observation or
  action layout change), then `GEN`, the retrain generation: +1 when every network the version plays is trained
  from scratch by that version's pipeline ("breaking the ship of Theseus"; decisions 2026-11-23). No version through
  2.0.0.16 was a fresh generation; none was renumbered.
- **`REV`**: every other change to what plays or how it trains (rewards, env or training code, networks continued or
  replaced, route data, a widened observation).
- **The current numbers** (decisions 2026-11-26 and 2026-11-27): the first fresh generation's one network,
  `gen1-one/c1-768`, is **2.0.1.0**, stamped at its 1000-run chains; an improvement on it is 2.0.1.1, 2.0.1.2, ...;
  the second fresh retrain's network, `gen2-one/a4-dig-s2`, is **2.0.2.0** (Dec 3); the third's, `gen3-one/a3-mwg-s1`,
  is **2.0.3.0** (Dec 8); the fourth's, `gen4-one/u-s1`, is **2.0.4.0** (Dec 13); the fifth's, `gen5-one/u2-s1`, is
  **2.0.5.0** (Dec 18); the sixth's, `gen7-one/r3c1-s1`, is **2.0.6.0** (Dec 24; its teachers and networks are
  `gen7-*`: the `gen6-*` teachers were 2.0.5.1's, a number given up on Dec 19); the
  seventh's two, `gen8-one/b-s3-it000600` and `gen8-hundred-one/c1-768`, are **2.1.0.0** (Dec 29).

**How to read an entry.** Each version (small REV bumps grouped, every number listed) has a short paragraph saying
what the model was, a list of what it changed against the versions before it, by theme, and **Results**. A "segment"
is a chain from a fixed start state to the next milestone, 1000 runs unless said, models alone; "the full route" is a
single run from the game's start; "clips on | off" gives both switch states where they were measured (from round 26
on, clips only). The "250 test" is 250 runs of `d3first` from console power on (`docs/runs250/`). **From 2.0.5.0 on
(the owner, Dec 18) a landed version is measured only by its two official sets of whole games from power on** (2,500
each, seeds 0-2499 and 2500-4999): its dungeon-by-dungeon table, room statistics, 250-test record
(`docs/runs250/<version>.json`, `test: official-sets`), speed card and kept runs come from those games
(`~/triforce-shared/replays/<version>/stats/`), and a dungeon's rate is then over the games that entered it, not from
a start state: no segment chain and no 250 test is played. The honest
planner (from 1.5.0.1) is an act mode that tries each action on redrawn random numbers first; its numbers are
reported beside the models', never as the model's. Where a number was not measured, the entry says so. **Dates**
(2026 unless given) are commit dates: from the commit that set `VERSION` to the number to the release tag's commit
(the round's commits where there is no tag); the old projects' eras are their branches' first and last commits.

## The older models (before this code)

The project's first two versions were written by hand by the owner, to learn reinforcement learning; both are kept
on their own branches (README.md "History").

**v1, `v1-original-design`** (Dec 30, 2023, `ab746be0`, to Jan 4, 2025, `02139ee8`; 199 commits). Built on
stable-retro (NES emulation through
FCEUmm) and stable-baselines3's PPO with its default `MultiInputPolicy`. The network saw a grayscale viewport
centred on Link plus a few vectors (to the nearest enemy, item, projectile and the objective, and whether the beams
were up); actions were four moves and four attacks; an objective selector pointed Link where to go, critics gave
rewards and a separate score judged scenarios. Several models split the game by place and equipment
(`overworld1beams`, `overworld1nobeams`, `dungeon1beams`, `dungeon1nobeams`, `dungeon1boss`, `dungeon1entrance`,
`overworld-sword`), each picked by priority and the conditions it declared. It played from the start through the end
of Dungeon 1, though usually without winning; the README's [video](https://www.youtube.com/watch?v=yERh3IJ54dU) shows
it beating Dungeon 1. Its `models/evaluation.csv` (1000 episodes a scenario) records 93.1% for `dungeon1beams`, 93.7%
for `dungeon1nobeams`, 99.7% for `overworld1beams` and 98.4% for `overworld1nobeams`. Why it was replaced: the
stable-baselines architecture made action masking and frame stacking awkward (the v2 README: the model "simply never
trained" with stacked frames, and masks could not reach the policy), and the owner wanted his own networks and PPO.

**v2, `v2-stable-retro`** (Jan 7, 2025, `62ae9189`, to Aug 4, 2026, `80b26635`; it shares v1's history up to Jan 4,
2025, then 128 commits of
its own). Still stable-retro, still hand-written at first, with a PPO implemented from the original paper and the
owner's own networks: action masking, frames stacked, one model instead of the beams/no-beams split, and a one-hot
objective in place of v1's objective vector ("it felt too much like cheating"). Later work (2026, with LLM agents
helping) added an IMPALA ResNet with CoordConv and multi-head attention over items, enemies and projectiles
(`impala-multihead`), potential-based movement shaping, an all-items action space, weighted training circuits and a
Qt debugger. Its last recorded experiment (`docs/experiments/experiment5-summary.md` and
`dungeon1-completion-plan.md` on that branch, Aug 2026) puts it at: the overworld solved, Dungeon 1 stopping at
Aquamentus; the full-game evaluation 0 of 100 with a median of 13 of 17 milestones, the late Dungeon 1 chain 0%. Why
it was replaced: having learned what he set out to learn by hand, the owner moved to agent-written code to test
ideas quickly and get through the game (README.md "History"), starting from a fresh design (below).

## This code, version by version

This code (called v3 in the README) started on Nov 1, 2026 as a fresh repository, developed in the checkout
`triforce2` and merged into this repository's `main` with its whole history on Nov 12 (`cc26b050`, "Triforce v3: the
Rust emulator rewrite replaces the Python code on main"). Its first commit (`9f5eabae`) calls it "Triforce v2: first
working version", after the design document it was built from; the README's numbering (v3) is the one used here.

### Before the version file (Nov 1, `9f5eabae`, to Nov 11; rounds 1-18; no version number)

Specialist PPO models, one per family of rooms, read structured game state out of RAM (no pixels) and chose timed
options ("move W for 16 frames"); a runner picked the specialist for each room and played a fixed route. The route
was `milestone1` (the game start through Dungeon 1 to Dodongo's room in Dungeon 2) until round 13, then `d2first`
(Dungeon 2 first, then Dungeon 1, later on to Dungeon 3). There was no `VERSION` file; observation and action
schemas were numbered on their own.

- **Rounds 1-7 (Nov 1-3, Python on stable-retro):** every specialist trained once (round 1); Go-Explore with a
  backward curriculum over saved states for the families plain PPO could not learn (rounds 2-3); start states saved
  before room entry; one-room episodes and route fixes; families by enemy rather than by dungeon (the owner, round
  6: goriya, wallmaster, stalfos-keese-gel); the fairy route after Dungeon 1; heart tracking.
- **Rounds 8-11 (Nov 5-8, the Rust port):** `zcore`, a Zelda-only NES core cut down from TetaNES, and the game, env,
  pool and chain runner in Rust, with Python left for the network, PPO and orchestration (round 8); the core moved
  from reproducing FCEUmm to hardware timing, one quirk at a time (round 9); observation schema 2's `target` block
  and items as shaping targets (round 10); power-on RAM `$00`, every state regenerated and the whole team retrained
  from scratch (round 11).
- **Rounds 12-15 (Nov 8-9):** Dodongo beaten the owner's way, bomb-stun and sword (round 12); the reset onto
  `d2first` with every family retrained (round 13); the bow detour, `trap-room` and `equipment-room` (round 14); the
  whole overworld and Dungeon 3 mapped, cheated items in one ledger (round 15).
- **Rounds 16-18 (Nov 9-11):** inference in Rust (the Rust actor), AVX policy kernels, self-imitation (SIL), act
  modes per family (round 16); a 192-finding code review worked through and a fresh team `r61` from scratch with SIL
  (round 17); the hearts-aware early stop and continuations (round 18, whose team became 1.3.1.0).

**Results:** round 1's chain 0 of 20 (every run died in the overworld's Zora room 0x38); round 6 the first full
`milestone1` chain to Dodongo's room, 1 of 40; round 10's target observation took Dodongo-room arrivals per 120 runs
from 44/12/18/3/6 to 74/43/61/27/46 across the D2, post-D1 (two routes) and full (two routes) segments
(`round10.md` §8-§10; the same figures are in
the Nov 8 status note, below); round 12's Dodongo 300 of 300 fights; round 13's `d2first` 25 of 120 (21%) from the
start to the Dungeon 1 triforce; round 15 0 of 120 to the Dungeon 3 triforce; round 16's SIL team 4 of 120; round
17's `r61` 1 of 120 (Dungeon 1 115 → 80 of 120). Chains of 1000 runs a segment start in round 18 (next entry).

### 1.3.1.0 (Nov 11: `65c1f101`, tag `v1.3.1.0` at `5a5d4d23`; round 18's team)

The first numbered version: the team of round 18 (20 networks, `r61`-`r63`) on `d2first` from the game start
through Dungeon 2, the white sword and Dungeon 1 to the Dungeon 3 triforce, versioned when the replays branch
merged.

- Versioning itself: the `VERSION` file, a version stamp in every run dir, incompatible models refused.
- The hearts-aware early stop (round 18): a training stops only when hearts lost an episode have stopped improving
  too, not on success alone; stalfos-keese-gel and zol continued 500 iterations, 13 families continued and
  promoted.
- Starts from console power on, `TFREPLAY` replays, `zelda-headless.py` and the golden path (a race of runs until one
  reaches each segment's end), `play-zelda.py` playing replays from queues.

**Results** (round 18, 1000 runs a segment, against the previous team on its own code): Dungeon 2 87.6% (73.1%),
after Dungeon 2 81.9%, Dungeon 1 97.8%, after Dungeon 1 100%, Dungeon 3 40.6% (23.8%); from the start to Dungeon 1
49.3%, to Dungeon 3 29.2%, **the full route to the Dungeon 3 triforce 10.6%** (2.6%). The golden path from power on
to the Dungeon 3 triforce took 15-19 runs (the corpus's `golden-d2first-to-dungeon3-triforce`, 61,551 frames).

### 1.3.1.1 and 1.3.1.2 (Nov 11: `eb9a9ee4`, `291f4f74`; not tagged)

Two small revisions of 1.3.1.0's team, no network retrained.

- 1.3.1.1: a fix for the endless 0x4c/0x4d bounce (off the route the objective prefers only the route exits Link
  can play with his progress), and chains end `stuck` on the fifth return in a row (`bounce-limit`).
- 1.3.1.2 (branch `d4`): Dungeon 4 scouted (its map, room names, a scouting route `d2first-d4` and start states); no
  training. Merged into 1.3.2.0's line.

**Results:** not measured as versions of their own (the bounce had burned whole step budgets in 120-run tests;
`backlog.old.md`).

### 1.3.2.0 (Nov 11-12: `6b97144e`, tag `v1.3.2.0` at `8ee1fc23`; round 19)

The bombs version: the same route and its 20 families, every one retrained from scratch with bombs (the owner: "this
is the new baseline").

- Bombs by family: `free` as a weapon for goriya, darknut, moldorm, Dodongo and Manhandla, `required` where the route
  needs a wall opened, the 10th damage-free kill's forced bomb drop for everyone else; a route bomb reserve ("from
  here to there never below X", Dungeon 3's 5).
- Observation schema 3 (bomb inputs), bomb rewards and metrics, an early stop that also waits on the bomb value.
- Route: 2:0x5e cleared for its Goriyas' bomb drops before the Moldorm (the owner's idea, `treasure: clear`); half
  the resets keep the start state's bombs.

**Results** (1000 runs, round 18 in brackets): from the start to Dungeon 1 55.2% (49.3%), to Dungeon 3 36.3%
(29.2%), to the Dungeon 3 triforce 10.3% (10.6%, within noise); the Dungeon 2 segment 82.1% (87.6%), Dungeon 3 39.5%
(40.6%). Dungeon 3's Darknuts stalled on 3:0x59 and Manhandla killed more.

### 1.3.3.0 and 1.3.3.1 (Nov 12: `671fa8a7`, `376b6fdd`; branch `clips`, not tagged)

The first clips, on a branch off 1.3.2.0; they reached `main` inside 1.4.1.0.

- 1.3.3.0: the overworld screen wrap as a macro the executor plays, offered to the policy in several designs
  (`clips.action`, `clips.shaping`).
- 1.3.3.1: the dungeon block clip, proven in 1:0x22; only clips that help the route are offered.

**Results:** no chains on these versions; round 21's design experiments measured them (the overworld wrap gauntlet
99.4% against 96.2-96.4% without, `round21-gauntlet.md`).

### 1.4.0.0 (Nov 12: `fb730ef2`, tag `v1.4.0.0` at `04b18b83`; round 20)

Four dungeons: `d2first` runs on through Dungeon 4 (steps 98-122) to its triforce. 24 networks.

- New route stretch: by raft from 0x55 to Dungeon 4's island, its two keys, the ladder, Gleeok.
- New families `vire`, `like-like`, `ow-peahat`, `boss-gleeok`; the old ones continued on Dungeon 4's rooms.
- Engine gaps found in the disassembly closed: the ladder over 0x30's water, Gleeok's heads observable (and his body
  no longer paying boss hits), kills the game does not count resetting the stall penalty; a game-faithful doorway
  mask after the explorer found Link walking through a wall.

**Results** (1000 runs, `r70-1k`): Dungeon 4 21.1% to its triforce (Gleeok: 199 deaths and 188 stalls per 1000, Link
arriving with 2.1 hearts), Dungeon 3 38.6%, after Dungeon 3 99.8%; from the start to Dungeon 3 26.7% (36.3%) and **to
the Dungeon 4 triforce 1.8%**. The Dungeon 2 segment fell to 68.6%: a doorway mask one pixel too strict, found in round
21.

### 1.4.1.0 (Nov 12-13: `10d47bae` on `clips`, merged at `9978e5d`, tag `v1.4.1.0` at `74109a5e`; round 21)

Clips and attacks by buttons, with all 24 families retrained from scratch (`r71`, 93.7M steps).

- New action kind `CLIP <N|S|W|E>` (the speedrunners' grid-point skip: block clip, ladder clip; the overworld wrap),
  legal only where a skip is available and useful, played as a macro; on for vire, stalfos-keese-gel, trap-room and
  the nine overworld families. Observation schema 4 (`clip_usable_*`), action schema 2.
- Attacks played by buttons: no writes of Link's facing or the selected item; B items chosen on the sub-screen.
- New route stretch: Dungeon 4's shortcut onto 0x21's island and off it by the ladder clip.
- The doorway mask's one-pixel error fixed.

**Results** (1000 runs, `r71-1k-dks`; round 20 in brackets): Dungeon 2 85.6% (68.6%), after Dungeon 2 88.6%, Dungeon 1
99.1%, after Dungeon 1 99.4%, Dungeon 3 46.5% (38.6%), after Dungeon 3 100%, Dungeon 4 56.4% (21.1%); from the start
to Dungeon 3 56.7%, **to the Dungeon 4 triforce 12.8%** (1.8%; 15.4% with darknut on argmax, within noise). Clips
learned in every room tried (4:0x50: 2,397 of 2,400 episodes clip; −0.07 to −0.17 hearts against −0.48 to −0.61 on
the zigzag).

### 1.4.1.1 (Nov 13-14: `90c5d13b`, tag `v1.4.1.1` at `637fdde6`; round 22)

The same route with a run-time clips switch, so every number from here to round 25 is given clips on and off. 12
families retrained (`r72`), 12 kept.

- Every start writes a natural RNG state (a phase of the game's own cycle), so start states no longer share one RNG.
- A clips switch any decision can flip; the route holds both ways through each stretch where they differ
  (`d3-approach`, `d4-island`) and re-plans from where Link stands; clip families train half their episodes with
  CLIP masked.
- New route stretch: the overworld wrap exit (`CLIP E` into 0x74 on the way to Dungeon 3).
- The BOMB mask for `required` families (BOMB only where it opens the route's wall).

**Results** (1000 runs, clips on | off): Dungeon 2 87.2 | 87.2%, after Dungeon 2 91.0 | 89.5%, Dungeon 1 98.9 | 99.5%,
after Dungeon 1 99.9 | 98.9%, Dungeon 3 50.4 | 50.4%, after Dungeon 3 100 | 100%, Dungeon 4 73.6 | 56.8%; from the
start to Dungeon 3 59.5 | 41.0%, to the Dungeon 3 triforce 19.5 | 10.2%, **to the Dungeon 4 triforce 13.6 | 4.8%**.

### 1.4.1.2 (Nov 14: `2c676388`, tag `v1.4.1.2` at `9478d1e5`; round 23)

Round 22's team under one act mode.

- Act modes over the joint action (`temperature`, `floor`, `escape`, `relax`, combinations) in every tool that plays;
  the owner chose `temperature:0.5+relax:16` for play, and the same rule became every model's mode for evaluation and
  training (before, argmax for some families and sampling for others).
- One bomb per wall; 3:0x5b's last pass fights first.

**Results** (1000 runs, clips on | off): Dungeon 2 89.9 | 89.9%, Dungeon 3 60.1 | 60.1%, Dungeon 4 78.6 | 64.7%; from
the start to Dungeon 3 63.8 | 48.1%, to the Dungeon 3 triforce 33.5 | 22.7%, **to the Dungeon 4 triforce 28.7 | 15.3%**
(1.4.1.1: 13.6 | 4.8%).

### 1.4.2.0 (Nov 14: `97967058`; not tagged; the start of round 24)

Three item actions added; the 1.4.1 networks widened, not retrained.

- New action kinds `RECORDER`, `FOOD <dir>`, `CANDLE <dir>` (every older index kept), masked unless a family's
  `items:` turns them on; observation schema 5.
- `triforce convert-model`: older checkpoints widened to the new layout, proven to act bit for bit as their sources.

**Results:** play unchanged by construction (the converted models were proven identical); no chains of their own.

### 1.5.0.0 (Nov 15: `5c2b23c4`, tag `v1.5.0.0` at `2b297cb6`; round 24)

Five dungeons: `d2first` runs from the game start to the Dungeon 5 triforce (209 steps). 28 networks.

- New route stretch: after Dungeon 4 the leg (steps 134-185: the raft back to 0x55, 0x5f's heart container round the
  world or by the coast, the Lost Hills by the plain way, 0x2f's take-any cave, 0x0f's 100 rupees), then Dungeon 5
  (steps 186-208: 0x64 by the block clip, the Olive Garden 5:0x05 for the recorder, Digdogger by bomb, recorder and
  sword).
- New families gibdo, pols-voice, dodongo-crossing, boss-digdogger.
- Training starts: state names for later visits, staged starts (`room_kills`), states after a fight the explorer
  could not clear harvested from chain runs.

**Results** (1000 runs, clips on | off): Dungeon 2 89.9 | 89.9%, Dungeon 3 67.3 | 67.3%, Dungeon 4 81.3 | 59.7%, the
leg to Dungeon 5 99.8 | 92.0%, Dungeon 5 34.9 | 22.0% (46.4 | 34.0% with the promoted darknut `r74-darknut5`); from the
start the Dungeon 4 triforce 33.3 | 19.2%, **the Dungeon 5 triforce 4.8 | 0.3%**.

### 1.5.0.1 (Nov 16: `a71ebc4c`, tag `v1.5.0.1` at `b6d4e351`; round 25)

The same route, the round of "leave rooms with more hearts".

- New reward: `reward.heart_value`, hearts priced by the fitted chance to reach the next triforce alive from that
  route step with that many hearts, on for eleven dungeon families (continued with SIL); heal targets for three
  overworld families.
- Manhandla fought with dropped bombs; path costs keep the objective's path off monsters' spawn spots (0:0x27,
  0:0x1f, 5:0x37); `train --demos` clones a scripted rule's clean runs during PPO (5:0x37's column).
- The honest planner, reported beside the models from here on.
- Measuring rules: a 1000-run chain has a standard error of about 1.6 points; an arm needs three seeds and a chain
  comparison; checkpoints chosen by a chain segment (`select-checkpoint`). Jobs go through `triforce job`.

**Results** (1000 runs, round 24 → 25, clips on | off): Dungeon 2 89.9 → 88.2 | 89.9 → 88.2%, Dungeon 3 67.3 → 81.0 |
67.3 → 81.0%, Dungeon 4 81.3 → 92.3 | 59.7 → 79.9%, the leg 99.8 → 99.9 | 92.0 → 97.0%, Dungeon 5 34.9 → **68.0** |
22.0 → 47.5%; **from the start to the Dungeon 5 triforce 4.8 → 19.7 | 0.3 → 2.6%**. The planner beside: the full
route 82.6% (clips on).

### 1.5.1.0 (Nov 16-18: `11438788`, until 1.6.0.0; not tagged)

Observation schema 6, the one input change made for Dungeon 7 to Ganon; the 1.5.0 networks converted, not retrained.

- New observations from per-type object rules (`zelda::object_rules`): whether a touch harms, weapon target,
  visibility, phase and phase time, touch damage, in-line, the Wallmaster lure; 8 entity, 6 Link and 4 room-state
  features; hidden positions read from RAM, last seen or zero.

**Results:** the converted 1.5.0 runs proven identical (round 26); no chains of the version on its own.

### 1.6.0.0 (Nov 18: `3b0b58e9`, tag `v1.6.0.0` at `6b4157f5`; round 26)

Seven dungeons by the route's count: `d2first` runs to the Dungeon 7 triforce (248 steps). 28 networks.

- New route stretch (steps 209-247): 0x0b's recorder and the whirlwind to 0x45, 0x44's arrows, the Armos and the
  food at 0x34, 0x42's pond, Dungeon 7 with the Grumble, the red candle, two Digdoggers, the Wallmaster room and
  Aquamentus.
- Engine and route vocabulary: recorder entries and exits, item waypoints, overworld secrets as targets, shops and a
  rupee reserve, ARROW masked unless a family's items allow it, opened bomb holes as doorways; the granted-bomb rule
  (a granted bomb opens the wall and nothing else); 7:0x0d's Wallmaster objective and clock fixes with demonstrations.
- Two teams trained; the second adds goriya `r76-goriya4-s78` and ow-zora `r76-zora-arrows`. From here on chains are
  clips on only (the owner, Nov 18).

**Results** (1000 runs; round 25 in brackets): Dungeon 2 81.5% (88.2%; goriya's 2:0x5e and 2:0x1e), after Dungeon 2
95.7%, Dungeon 1 99.0%, Dungeon 3 78.2%, Dungeon 4 92.1%, the leg 99.9%, Dungeon 5 68.7%, after Dungeon 5 98.7%,
**Dungeon 7 40.0%** (7:0x1b took 324 of 872); from the start the Dungeon 5 triforce 22.4% (19.7%) and **the Dungeon 7
triforce 6.7%**. The planner beside: the full route 85.0%, Dungeon 7 95.3%.

### 1.7.0.0 (Nov 18: `32c2149d`, tag `v1.7.0.0` at `e7065bae`; round 27)

The magic sword and Dungeon 6: `d2first` runs to the Dungeon 6 triforce (281 steps). 31 networks.

- New route stretch (steps 248-280): out of 0:0x42, the wrap exit of 0x51 or the Lost Woods, the graveyard, 0x21's
  gravestone pushed for the magic sword, Dungeon 6 with its blocks, bomb wall, tunnel and Gohma.
- New families ow-ghini, wizzrobe, boss-gohma; wizzrobe taught by the honest planner's play of 0x38 and 0x3a and
  priced by the heart value; ow-lynel a joint continuation over both its lanes.
- The owner's rules: no potions, no CONTINUE.

**Results** (1000 runs; round 26 in brackets): after Dungeon 2 94.0% (95.7%), Dungeon 1 98.7%, Dungeon 3 78.6%,
Dungeon 4 91.1%, the leg 100%, Dungeon 5 69.1%, **Dungeon 6 30.0%** (6:0x3a killed 376 of 824 entering it with 6.1
hearts); the full route: Dungeon 1 left 64.2%, the Dungeon 5 triforce 23.3%, the Dungeon 7 triforce 6.1%, **the
Dungeon 6 triforce 1.1%**. The planner beside: Dungeon 6 67.3%, the full route 37.7%.

### 1.9.0.0 (Nov 18-19: `106351f8`, tag `v1.9.0.0` at `10d4522a`; rounds 28 and 29)

The whole game: `d2first` runs from the game start to the ending (358 steps), one team of 34 networks for every
room. Dungeons 8 and 9 landed together, so there is no 1.8.

- New route stretches: the leg to Dungeon 8 and Dungeon 8 (the whirlwind out of 0x22, 0x6d's burned tree, the Blue
  Darknut rooms, Pols Voice, the four-headed Gleeok); the leg to Dungeon 9, Dungeon 9 and Ganon (the silver arrow,
  the red ring, `exit: end`).
- New families lanmola, patra, ganon; route vocabulary for burned and pushed secrets, a step's own bomb mode, kills
  the game keeps across visits (`banked_kills`), ARROW only at the brown Ganon.
- Scripted rules from the walks used as demonstrations, harvested handoff states at the chain's hearts, and the
  census (`route-team.md`) that chose one team for the whole route.

**Results** (1000 runs a segment, `r29land-1k`): Dungeon 2 91.6%, after Dungeon 2 93.2%, Dungeon 1 99.8%, Dungeon 3
82.7%, Dungeon 4 91.7%, the leg 100%, Dungeon 5 72.2%, after Dungeon 5 98.0%, Dungeon 7 46.6%, after Dungeon 7 99.1%,
Dungeon 6 31.4%, after Dungeon 6 100%, Dungeon 8 24.8%, after Dungeon 8 100%, **Dungeon 9 to the ending 31.0%**. The
full route: Dungeon 1 left 73.0%, the Dungeon 5 triforce 26.2%, the Dungeon 7 triforce 9.1%, the Dungeon 6 triforce
1.7%, Dungeon 9 entered 0.4%, **the game ended 0 of 1000**. The models end the game from Dungeon 9's entrance (310 of
1000) and from the Dungeon 8 triforce (105 of 1000). The planner beside ends the game in 29.7% of 300 runs from the
start.

### 1.9.0.1 (Nov 20: `e79307cd`, tag `v1.9.0.1` at `8b48df60`; rounds 30 and 31)

The owner's eight phase IX changes to `d2first` (354 steps) and the optimisation round's team.

- Route: Dungeon 1 left by its S door and entered again, rooms dropped (0x72, 0x74, 0x52, 0x42), 0x53's wall bombed
  into 0x43, Dungeon 6's drops and keys, Dungeon 8's 0x4c key left, Dungeon 9's 0x66 and 0x55 changed.
- One family at a time retrained or continued, each by its own gate: wizzrobe, patra, boss-manhandla, gibdo, goriya,
  darknut, ow-lynel, ow-octorok (the Dungeon 1 trip).

**Results** (1000 runs, `r31land-1k`, paired with 1.9.0.0): Dungeon 3 85.3%, Dungeon 5 76.3% (+4.1), Dungeon 7 56.9%
(+10.3), Dungeon 6 28.5% (the new route costs 10.3), Dungeon 8 36.3% (+11.5), Dungeon 9 13.7% (−17.3: 9:0x56, new to
like-like); the full route: the Dungeon 5 triforce 30.4%, the Dungeon 7 triforce 12.5%, the Dungeon 6 triforce
3.0%, Dungeon 9 entered 1.3%, **the game ended 0 of 1000**. The planner beside ends it in 9.0% (9:0x56 again).

### 2.0.0.0 (Nov 19-21: `a5a03a7c` on `r32-routes`, tag `v2.0.0.0` at `9ee2f6a5`; rounds 32 and 33)

The second route, `d3first`, the speedrunners' order, becomes the main one: the wood sword until the magic sword,
Dungeons 3, 4, 1, 5, 2, 7, the magic sword, 6, 8, 9 (304 steps). 49 networks play it (fifteen families with a
`d3first`-only run for the wood-sword half); `d2first` stays playable with 34.

- New route: recorder warps, the blue candle, three secrets, heart rock's containers, the ladder, the raft and
  0x47, the dungeons shared with `d2first` as route blocks.
- Cheated and counted: bomb walls, the bag topped up to 8 at Dungeon 5's entrance, rupees at the shops.
- `d2first` (round 33): new wizzrobe, vire and like-like defaults.

**Results:** the owner's condition for 2.0, a golden path from console power on with the models alone reaching the
ending, met three races of three (88, 95 and 64 runs on the landed code; the first golden replay 153,308 frames).
Segments (1000 runs, `r32land-1k`): the legs 98.7-100%, Dungeon 3 12.6%, 4 6.2% (Gleeok), 1 89.6%, 5 24.0% (the
Olive Garden), 2 100%, 7 9.4% (7:0x1b), 6 35.2%, 8 37.8%, 9 48.9%; from the start the Dungeon 3 triforce 13.6% and no
run past Dungeon 5; the planner ends the game in 17.7% of 300. On `d2first` the full route ended the game for the
first time, 4 of 1000. 250 test (back-tested, `docs/runs250/backtest.md`): 0 of 250 won, the Dungeon 3 triforce in 39.

### The 2.0.0.x versions on the 250 test

Every 2.0.0.x version played back on its own tagged code and team (`docs/runs250/backtest.md`, Nov 23-24; 2.0.0.13
on from `main`): 250 runs of `d3first` from console power on, runs taking each triforce, in route order.

| version | won | D3 | D4 | D1 | D2 | D5 | D7 | D6 | D8 | D9 | golden race (speedrun time) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2.0.0.0 | 0 | 39 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 39:24.789 |
| 2.0.0.1 | 0 | 51 | 9 | 5 | 3 | 3 | 1 | 1 | 0 | 0 | 39:58.167 |
| 2.0.0.2 | 0 | 68 | 7 | 7 | 2 | 2 | 0 | 0 | 0 | 0 | 40:17.352 |
| 2.0.0.3 | 0 | 68 | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 40:01.512 |
| 2.0.0.4 | 0 | 68 | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 39:09.264 |
| 2.0.0.5 | 0 | 68 | 7 | 7 | 5 | 1 | 0 | 0 | 0 | 0 | 40:36.654 |
| 2.0.0.6 | 0 | 52 | 6 | 6 | 3 | 0 | 0 | 0 | 0 | 0 | 40:32.943 |
| 2.0.0.7 | 0 | 52 | 6 | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 39:33.524 |
| 2.0.0.8 | 0 | 71 | 33 | 29 | 28 | 15 | 0 | 0 | 0 | 0 | 42:17.188 |
| 2.0.0.9 | 0 | 71 | 33 | 32 | 31 | 13 | 7 | 0 | 0 | 0 | 39:17.784 |
| 2.0.0.10 | 0 | 94 | 57 | 54 | 53 | 23 | 9 | 0 | 0 | 0 | 38:18.564 |
| 2.0.0.11 | 1 | 94 | 57 | 54 | 53 | 23 | 9 | 2 | 1 | 1 | 37:51.060 |
| 2.0.0.12 | 0 | 94 | 57 | 54 | 53 | 23 | 9 | 2 | 2 | 0 | 38:03.922 |
| 2.0.0.13 | 1 | 94 | 57 | 54 | 53 | 27 | 15 | 2 | 2 | 1 | not raced |
| 2.0.0.14 | 0 | 94 | 57 | 54 | 53 | 27 | 12 | 3 | 2 | 0 | not raced |
| 2.0.0.15 | 1 | 104 | 61 | 58 | 57 | 28 | 13 | 3 | 3 | 1 | not raced |
| 2.0.0.16 | 1 | 104 | 61 | 58 | 57 | 28 | 13 | 3 | 3 | 1 | not raced |

Not measured: the 1.x versions (the back-test's replay stream was not ported to them).

### 2.0.0.1 (Nov 21: `35c453f2`, tag `v2.0.0.1` at `273a1ed5`; round 34)

`d3first`'s wood-sword dungeons trained segment by segment: eight new route runs, 51 networks.

- New route runs for zol, stalfos-keese-gel, darknut (Dungeon 3), vire, like-like, boss-gleeok (Dungeon 4),
  wallmaster and boss-aquamentus (Dungeon 7 and Dungeon 1's boss).
- Dungeon 4's entrance states rebuilt from chain arrivals; Dungeon 7's bag reserve; a training config may count a
  truncation (no damage, max steps, no room progress) as a failure.

**Results** (1000 runs, paired with 2.0.0.0): Dungeon 3 12.6 → 18.0%, 4 6.2 → 18.5%, 1 89.6 → 92.7%, 5 24.0 → 27.4%,
7 9.4 → 38.7%; from the start the Dungeon 3 triforce 22.7% (13.6%), Dungeon 4's 2.8%, three runs past Dungeon 5. The
golden path ends the game three of three (51, 71, 60 runs); the planner 25.0% of 300.

### 2.0.0.2 (Nov 21: `57a2ff02`, tag `v2.0.0.2` at `83d9960c`; round 34)

Two late round-34 runs promoted: darknut `r34d5-dg-s362` (the Olive Garden) and boss-digdogger `r34d7b-dig-s1`.

- Two networks replaced; no code or route data changed.

**Results** (1000 runs, paired with 2.0.0.1): Dungeon 3 18.0 → 23.2%, 5 27.4 → 33.0%, 7 38.7 → 42.3%; from the start
the Dungeon 3 triforce 23.5%, Dungeon 5's 12 of 1000; none ends the game. Golden path three of three (50, 105, 53
runs).

### 2.0.0.3 (Nov 21: `2239019b`, tag `v2.0.0.3` at `7687066f`; round 35)

The owner's checkpoint: the bag of 8 bombs at Dungeon 5's entrance removed ("The goal is a win without a cheated
bomb"); the learned guard (a second network vetoing actions that get Link hit) held back.

- Route: no grant anywhere but a required wall's missing bomb (still cheated and counted).

**Results** (1000 runs): Dungeon 5 from its entrance 33.0 → 7.0% without the bag; from the start 6 runs take Dungeon
5's triforce and **one run of 1000 ends the game, the route's first single run to the ending**
(`single-run-d3first-old-order-51-networks`). Golden path three of three in 161 runs.

### 2.0.0.4 (Nov 22: `cd1499ad`; not tagged; round 36's lab)

The lab's extensions on `main`; no network's play changed.

- Training of networks of any shape over several families, teachers, memory, auxiliary targets and the hit head's
  labels, sampling across families by need; the yardstick bench (`docs/lab.md`). Observation schema 7 (Link-relative
  geometry and contact per entity) available to new networks.

**Results:** play unchanged (the 250 test equals 2.0.0.3's: the Dungeon 3 triforce in 68 of 250).

### 2.0.0.5 (Nov 22: `e64a26da`, tag `v2.0.0.5` at `cde00236`; round 36)

The owner's corrected `d3first` becomes the route: Dungeons 3, 4, 1, 0x2c's heart, 0x2d's rupees, Dungeon 2, 0x0f's
100 rupees, Dungeon 5, two wrong warps over a dock, the arrows, Dungeon 7 with the wood sword, the magic sword,
Dungeons 6, 8, 9 (292 steps). Today's 51 networks, not retrained.

- New route: the recorder's plays found by search; the two dock warps played by the engine as a macro once Link is on
  the dock; 861 entry states.
- The program begins (the owner, Nov 21): this route, played in the end by one network (backlog Track M).

**Results** (1000 runs a segment): Dungeon 3 23.2%, 4 18.5%, 1 93.3%, the leg to Level 2 99.1%, 2 99.8%, 5 31.2%, Level
5 to Level 7 78.9%, 7 13.1%, Level 7 to Level 6 22.4%, 6 36.4%, out of Level 6 32.0%, 8 40.0%, 9 51.3%; from the start
30 runs take Dungeon 2's triforce, 6 Dungeon 5's, none ends the game. The golden race wins three of three (411 runs).

### 2.0.0.6 and 2.0.0.7 (Nov 22: `0c8def57`, tag `v2.0.0.6` at `cbc1dfa9`; `3242772d`, tag `v2.0.0.7` at `1caa6475`; rounds 37 and 38)

Two route-rule changes from the owner on the same 51 networks.

- 2.0.0.6, the owner's bomb rules (`bomb_rules:`): bombs a weapon only in dungeon rooms the route fights, none but the
  wall's in 3:0x5b, a room's bombs fought for with 7 or fewer and then taken, the 10th kill's bomb always; 2:0x5e
  crossed.
- 2.0.0.7: 0:0x2d's bomb-wall rupee cave dropped (290 steps); the states after it rebuilt.

**Results** (1000 runs): 2.0.0.6 took weapon bombs in crossings from 1.94 to 0 a run and cheated wall bombs from 0.66
to 0.30 a run, Dungeon 3 −1.5, 4 +2.6, 2 −1.4 points (the rest within noise). 2.0.0.7: to Level 2 98.3%, Dungeon 2
99.3%, Level 5 to Level 7 83.1%; from the start 28 of 1000 take Dungeon 2's triforce. The golden race still ends the
game three of three on both.

### 2.0.0.8 (Nov 22: `673a1dce`, tag `v2.0.0.8` at `d8596127`; round 38)

Hit heads: eight families play `d3first` with a supervised hit network beside the policy that lowers the logits of
actions it reads as getting Link hit (`hitshift`).

- New networks for boss-gleeok, like-like, vire, stalfos-keese-gel, darknut, boss-manhandla, zol, gibdo (route runs
  `r38head-fam-w8`/`w4`).
- Every replay kept from here (`replays/`, `/backup/triforce`).

**Results** (1000 runs paired with 2.0.0.6's): Dungeon 4 21.1 → 68.4%, Dungeon 3 21.7 → 39.2%, Dungeon 5 31.2 →
66.1%. 250 test: the Dungeon 4 triforce 6 → 33, Dungeon 5's 0 → 15.

### 2.0.0.9 (Nov 22: `1bf27323`, the tag's commit; round 38)

Goriya's hit head and Dungeon 8's three, through a `d3first`-only late pointer (`late.<route>`, so `d2first` plays
as before).

- New networks: goriya `r38ppo-aux-s38`; darknut, boss-gleeok, boss-manhandla for the steps after the magic sword.

**Results** (1000 runs, paired): Dungeon 8 39.1 → 80.9%; goriya on 2.0.0.7: Dungeon 1 92.8 → 97.7%, Dungeon 7 15.2 →
76.9%. 250 test: the Dungeon 7 triforce 0 → 7.

### 2.0.0.10 (Nov 22-23: placeholder `fa924833`, then `f1d67ff5`, the tag's commit; round 38)

The owner's diagnosis from watching the golden replays, retrained: the opening's back-and-forth came from a network
trained on `d2first`'s opening, and 8:0x4c's from a Pols Voice trained when the key was still taken. 53 networks.

- New networks: a fresh ow-start for `d3first`'s opening (`r38t-start-fresh2`), a pols-voice that leaves 8:0x4c's key
  (`r38t-pols`); 3:0x5b's wall-and-bombs order pinned by a test.

**Results:** the opening's aimless frames 661 → 4 a visit; 8:0x4c 92.2 → 100% (5,267 → 2 aimless frames). 250 test: the
Dungeon 3 triforce 71 → 94 of 250, Dungeon 4's 33 → 57, Dungeon 5's 13 → 23.

### 2.0.0.11 and 2.0.0.12 (Nov 23: `0a3e7915`, tag `v2.0.0.11`; `d2a95040`, tag `v2.0.0.12` at `484892bf`; round 38)

The overworld legs after Dungeons 7 and 6 played by networks trained on this route's rooms; new reward terms. 54
networks.

- New networks: ow-lynel `r38rw-lynel` for the leg after Dungeon 7 (0:0x50 E → S, 0x60), a late ow-lynel
  `r38d-lynel-late-s1` for the leg after Dungeon 6 (0x22's recorder out of Level 6).
- Rewards: rupees paid once a pickup by size (not every counted rupee); beam terms (a range-kill bonus, credit for a
  shot projected to meet a monster, a cost for a lined-up shot not taken), at weights that did not yet change how the
  continued networks fought.
- Beside the team, the first one network: `r38c/d2b-all-w8`, a 768-wide `hitnet` copied from the 51 on `d3first`
  states, corrected on its own states (DAgger), with the shared hit head, then fine-tuned on the legs' teachers
  (`round38-one.md`).

**Results:** the leg after Dungeon 7 24.0 → 99.0% (300 paired), the leg after Dungeon 6 33.3 → 100.0% (1000 paired).
250 test 2.0.0.11: **1 of 250 won**, the first back-tested win; the golden race 37:51.060. The one network on
2.0.0.11's code: **6 of 1000 single runs end the game** (the team's 250 test 1 of 250); on 2.0.0.12's code its golden
race wins three of three in 93 runs, the fastest 37:56.351 (211th of 463 on the Any% No Up+A board).

### 2.0.0.13 (Nov 23: `b814f953`, tag `v2.0.0.13` at `fc0ee1a6`; rounds 38 and 39)

`d3first` leaves Moldorm alive in 2:0x3e and takes 9:0x56's key instead (the owner); moldorm and like-like fine-tuned
for it. 55 networks.

- Route: 2:0x3e crossed, 9:0x56 fought for its key; the states after it set to one key fewer.
- New networks: moldorm `r39t-moldorm`, like-like `r39t-like`.

**Results** (1000 runs): Dungeon 9 with the route change alone 6.7% (like-like stuck at the key), with the
fine-tunes 51.2% (53.0% on the old route, fighting the Moldorm). The 2.0.0.13 team against the one network on every
segment (`round38-one.md`): level from the start, 2 against 2 endings of 1000, the product of the 17 segment rates
0.0176 against 0.0175 (one in 57 each); the network ahead on Dungeon 6 (+12.9), 5 (+5.6), 3 (+3.8), behind on Dungeon 4
(−16.0, Gleeok), 7 (−11.0) and 8 (−6.2). 250 test: 1 of 250 won.

### 2.0.0.14, 2.0.0.15 and 2.0.0.16 (Nov 23-24: `453f074a`, tag at `902205ec`; `2b0ccde2`; `2f73da4b`; round 40)

The last revisions of 2.0.0's team: engine and rule changes, no network retrained, while the fresh generation's
pieces were built.

- 2.0.0.14: the engine plays `d3first`'s two whirlwinds (0:0x0b out of Level 5, 0:0x22 out of Level 6) as macros.
- 2.0.0.15: Manhandla's 3:0x4d and Dodongo's 2:0x0e are bomb-weapon rooms: Link is never left without a bomb there
  (the owner).
- 2.0.0.16: a training reset writes Link's hearts as the game holds them (the owner's find playing `emu-zelda.py`: a
  whole number of hearts below full had been written with an empty partial heart, which survives one hit more; 22% of
  zol's and 15% of darknut's resets). Chains and replays carry the game's own hearts, so play is unchanged.

**Results:** 2.0.0.14 the leg out of Dungeon 5 82.3 → 89.3% (1000 paired); 2.0.0.15 Dungeon 3 39.2 → 45.7%. The
baseline the fresh generation is compared with, 2.0.0.15's team at 1000 runs a segment (`r40-2015-1k`; from the
previous triforce | from the entrance): Dungeon 3 43.2 | 45.7%, 4 45.8 | 68.4%, 1 98.5 | 98.9%, 2 93.8 | 99.8%, 5 57.8 |
66.1%, 7 42.5 | 77.3%, 6 18.2 | 35.7%, 8 88.9 | 88.6%, 9 22.6 | 51.2%; **the full route 3 of 1000 (0.3%)**. 250 test: 1 of
250 won on 2.0.0.15 and 2.0.0.16, every run identical between the two.

### 2.0.1.0 (Nov 23-27: round 40's first commit to the owner's decision `80eda5ca`; landed Nov 27, tag `v2.0.1.0`; round 40)

The first fresh generation and the first version that is one network: `gen1-one/c1-768`, a 768-wide `hitnet` that
plays every room of `d3first` from the game start to the ending. It was copied from fourteen group teachers trained
from scratch in stage 1 (decisions 2026-11-23, "2.0.1.0's team is the one network"), then corrected once on its own
states; no weight came from 2.0.0.x. The owner named it 2.0.1.0 on Nov 27 after the PPO stage lost Dungeon 3 and was
set aside as an experiment (decisions 2026-11-27; `round40.md` "Stage 2", §6-§7).

- One network in every slot instead of 55 specialists with hit heads; teachers by group (overworld, walkers, others,
  rooms) and on their own where a group could not learn a family (darknut, goriya, wizzrobe, each of the seven
  bosses), all from scratch.
- New network: `hitnet` (Link's token over the monster tokens), its hit head trained in the same pass and fed to the
  policy, 768 wide (4,960,772 parameters), chosen over 256 by held-out KL, the rooms tier and fresh-seed chains.
- New training method for the product: the teachers' play recorded with hit labels (2,088,960 rows from 102
  sources, the every-room harvest included), imitated in one pass, then one correction round (the student plays, the
  teachers label: 1,392,640 rows more). PPO with a fading teacher was tried on Dungeon 3 and not kept.
- New observations, on in every task: schema 8's `entity_threat` (range-aware contact, the shooter's threat lane, the
  bomb carrier), schema 9's `chase` and `entity_chase` (where the monsters are sent, what a grid-point walker may do
  next), schema 10's `entity_shooter` (when each shooter throws next).
- The owner's replay feedback built in: Dungeon 3 by his plan (two rooms crossed, one Darknut fought for its bombs,
  3:0x69 crossed by a line, the reserve of 5 in 3:0x59), Darknuts fought his way (`docs/owner/darknuts.md`), the
  executor's closing no-button frame removed, the docks played with no help from the engine, a cheated wall bomb only
  when the wall is the objective, no weapon bomb in a room fought for its bombs, no MOVE in a Like-Like's hold, real
  spawn layouts and drop counters only, Link's hearts as the game holds them.
- Decisions that did nothing removed: the mask offers no MOVE or CLIP the game refuses, and frames where Link cannot
  act belong to the executor (`round40.md` "Decisions that did nothing, fixed").
- Rewards: the aimless-walking penalty, the Bubble touch, the exposed-attack penalty (Goriyas and the walkers), a
  stronger block reward for the Goriyas; rupees per pickup and the beam terms trained from the start.
- Training data: start states walked from power on (one per door), curricula re-explored in the route's layout,
  harvested states audited; clips on in every task (the owner, Nov 24).

**Results** (the official 1000-run chains, seeds 0-999, every run recorded, paired by seed with 2.0.0.15's
`r40-2015-1k`; `~/triforce-runs/2.0.1.0-1k/`), each dungeon from the previous triforce | from its entrance, 2.0.0.15
in brackets: Dungeon 3 73.5 | 75.3% (43.2 | 45.7%), 4 79.9 | 88.9% (45.8 | 68.4%), 1 99.8 | 99.8% (98.5 | 98.9%), 2
99.6 | 99.9% (93.8 | 99.8%), 5 77.9 | 85.1% (57.8 | 66.1%), 7 83.2 | 83.8% (42.5 | 77.3%), 6 73.6 | 88.9% (18.2 |
35.7%), 8 99.2 | 99.6% (88.9 | 88.6%), 9 to the ending 41.6 | 53.0% (22.6 | 51.2%). Every scope is better or level
(+0.1 to +55.4 points; the largest Dungeon 6 from Dungeon 7's triforce, +55.4 ± 1.9), and hearts lost a run fall
everywhere but Dungeon 9 from the leg (+1.46). **The whole route: 133 of 1000 runs end the game (13.3%;** 2.0.0.15: 3
of 1000), median 135,961 frames, 2.88 cheated items a run; 18 runs finish inside the north star (37:00, 133,419
frames from control to Zelda; decisions 2026-11-27), and 7 wins cheat nothing. The best of those, seed 817, ends
the game in **36:49.578 with no cheated bomb, key or rupee** (`~/triforce-review/watch/2.0.1.0-zero-cheat-sub37/`).
Where runs still end most: Manhandla 3:0x4d (187 of 1000 on the whole route), Gleeok 4:0x13 (108), Digdogger 5:0x24
(61), and Dungeon 9 entered from the leg (9:0x52, 9:0x10, 9:0x42 about 100 each). **Golden race: 35:50.858** from
power on (board time; 28 runs over the nine segments). **250 test** (from power on, waits of 0, 4, 8, ... frames;
`docs/runs250/2.0.1.0.json`): **34 of 250 end the game (13.6%; 2.0.0.16: 1 of 250)**, every triforce taken by 23-32
points more runs than 2.0.0.16, median 135,763 frames to the end (2.0.0.16: 140,229).

### 2.0.1.1 (Nov 28: `9f38a680`, tag `v2.0.1.1`; round 40 §7b)

`gen1-one/ppo-d3all-man0-reh3`: 2.0.1.0 continued by PPO on Dungeon 3's six families (Ppo53's arm 8). Not the best
model: landed and tagged for comparison (decisions 2026-11-28); 2.0.1.0 stayed current until 2.0.1.2.

- The recipe (round40.md §7b, eight arms): PPO's critic re-fitting the shared trunk was what had lost Dungeon 3 when
  the teachers' pull faded (`--vf-coeff 0.05` instead of 0.5); the starts are the network's own arrivals in every room
  the six families play on the route; the teachers' pull held at full weight on every family but Manhandla's
  (`--teacher-weight boss-manhandla@d3first=0`); the other 28 keys rehearsed three times as hard (`--rehearse-coeff
  3`); 100 iterations of 16,384 steps from c1-768.
- **Results** (1000 runs a scope, seeds 0-999, paired with 2.0.1.0's): Dungeon 3 84.5 | 82.5% (+11.0 ± 1.8 | +7.2 ±
  1.8), Manhandla's 3:0x4d ending 96 runs instead of 188 from Dungeon 1's triforce; every other scope within noise,
  the later dungeons a shade lower from their entrances (D4 −2.1, D7 −2.4, D6 −2.6, D9 −3.8 ± 2.3). **The whole
  route: 132 of 1000 (2.0.1.0: 133)**; median win 135,627 frames (135,961), fastest win 36:06.299 (seed 571, 9
  cheated items), **fastest win with nothing cheated 36:36.133** (seed 919; 2.0.1.0's 36:49.578), 19 wins inside the
  north star (18). **Golden race: 35:18.860** (26 runs). **250 test** (`docs/runs250/2.0.1.1.json`): 35 of 250
  (14.0%; 2.0.1.0: 34), every triforce before Dungeon 9 taken by 10-17 points more runs, Manhandla 22 of 236 entering
  (62), 9:0x30 10 of 65 (1 of 44); median 137,073 frames to the end (135,763).

### 2.0.1.2 (Nov 28: `e5a97227`, tag `v2.0.1.2`; round 40 §7c)

`gen1-one/ppo-d9-a8-free3`: 2.0.1.1 continued by PPO on Dungeon 9 (Ppo53/Ppo55's arm 9). **The best model** from its
landing. The version also carries the fable-review fixes of Nov 28 that change play (attacks offered in the six-frame
pose after a boomerang catch; the shove, Armos, doorway, off-grid and dock mask fixes), measured with it (the frozen
worktree at `e5a97227`). The rupee-count interrupt fix and RupeeTenth's (ARROW's reserve on the purse, no 10th-kill
bomb in 9:0x62) came after its measurement and go out with the next version.

- The recipe (round40.md §7c): arm 8's (2.0.1.1's) on Dungeon 9's eight families, starting from 2.0.1.1 on its own
  Dungeon 9 arrivals; the teachers' pull taken off Ganon, Patra and the Wizzrobes (and Manhandla), held on the rest;
  critic 0.05, rehearsal ×3, 100 iterations.
- **Results** (the official 1000-run chains, seeds 0-999: each segment from its saved state, **the whole game from
  console power on on the early frame rules**, decisions 2026-11-28; `~/triforce-runs/2.0.1.2-1k/`): **Dungeon 9 61.9
  | 69.7%** from the previous triforce | its entrance (2.0.1.0 41.6 | 53.0%; +20.3 ± 2.2), Ganon's 9:0x42 ending 3.6% of
  the leg's runs (2.0.1.1 11.0%); Dungeon 3 86.8% (+13.3), Dungeon 6 78.2% (+4.6), Dungeon 5 81.5% (+3.6); **the leg from
  Dungeon 5 to Dungeon 7 down: 76.7% (2.0.1.0 83.2%, −6.5 ± 1.8; 2.0.1.1 81.1%, −4.4 ± 1.9)** at 7:0x1b and 7:0x1c, the
  next target. **The whole game from power on: 222 of 1000 (22.2%; 2.0.1.0 on the same seeds and code 139, +8.3 ±
  1.7)**, 41 wins inside the north star (20), 2 of them with nothing cheated (0); fastest win 35:32.305 (seed 50, 4
  cheated items), **fastest win with nothing cheated 36:47.348** (seed 880); median win 37:32.4 (37:42.8). **Golden
  race: 34:39.093.** **250 test** (`docs/runs250/2.0.1.2.json`): 49 of 250 (19.6%; 2.0.1.0 34), every triforce taken
  by 6-16 points more runs, median 134,752 frames to the end (135,763).

### 2.0.2.0 (Nov 28-Dec 3: round 41's code from `d3a96425`, `VERSION` at `e9a7eb01`; landed Dec 3, tag `v2.0.2.0`; round 41)

The second fresh generation, and again one network: `gen2-one/a4-dig-s2`, a 768-wide `hitnet` in every `d3first`
slot. Every weight was trained from scratch on this version's code (new actions, new inputs, re-walked states):
fourteen group teachers, one student copied from them and corrected once, then three PPO arms that each freed one
boss from a teacher that was the loss. **The best model** from its landing (the owner's yardstick for the
generation is speed first, decisions 2026-11-28: it is faster and finishes more games).

- **What the network can do** (action schema 4; decisions 2026-11-28 "What goes into 2.0.2.0"): WAIT takes a
  direction (one frame pressed: Link turns to face it) and its lengths are 0, 4, 8 and 16 frames (were 4-32, no
  direction); off the grid, a MOVE across Link's line is offered only where the game, which first carries him to a
  grid point, lets him walk that way from there (the off-grid press). A schema 3 network's WAIT heads mean something
  else, so no 2.0.1.x network loads.
- **What the network sees** (observation schema 11, "as much as a player could learn, never the game's hidden
  values"; every column justified in `docs/observation-2.0.2.0.md`): the rupee columns read the purse; where a
  running shove lands and how long it lasts; `entity_shooter` always filled, the Goriyas' and Aquamentus's timers as
  the frames since the catch or volley tell them, with `may_throw` and a `heat`; a new block `entity_wizzrobe` (a
  blue Wizzrobe's movement as a player could learn it; its own token group in the network); the chase target is a
  belief updated only by the turns a player sees; hidden positions (Ganon, red Wizzrobes) are where they were last
  seen. Existing columns changed meaning, so no older schema is read.
- **Cheated items on demand**: no bomb is primed; BOMB is offered at zero bombs only where a bomb is required and
  the bomb is added when it is chosen; a key is granted only when the door is locked, Link has none and no key of the
  room's own can still come; ARROW's rupee is added when it is chosen at Gohma and Ganon, and ARROW is masked in
  8:0x4c. **Bomb budgets**: Second Factor (3:0x59) cap 2 above a floor of 2, the Breakfast Room (4:0x32) cap 2, floor
  3, 7:0x2a and 1:0x35 cap 1, floor 3; no 10th-kill bomb in the Belfry (6:0x58); 9:0x61's key skipped.
- **Training data**: all 285 `d3first` start states re-walked on the new code; every curriculum track of the route
  built again (trajectories `261129-gen7`), the Darknut demonstrations recorded again (`r46-*`); no harvested state
  in stage 1.
- **A teacher's health** (`python -m triforce.lab.health`, decisions 2026-11-28): every shipped checkpoint is judged
  on each room's success, long tails and aimless frames, not success alone; none of the fourteen shipped collapsed
  (2.0.1.0 shipped two that had). **The preflight** (`docs/training-preflight.md`) and the ledger of training
  mistakes (`docs/training-mistakes.md`, M20-M24 found in this generation) come from it.
- **Stage 1: fourteen teachers and their fixes** (round41.md "Stage 1"): each by its gen1 recipe on the new code and
  data. The overworld was run again after two cave tracks never passed their first stage and took 89% of two
  families' time (the cave-waypoint fix; `gen2-overworld/s1b`). The first fourteen (`gen2-teachers`) ended 10.0% of
  300 whole routes against gen1's teachers' 14.0%; five were then trained "in a way that works" (Teach61, the store
  team `gen2-teachers-b`): Gleeok on lower hearts (`t61a-s1`: Dungeon 4 from Dungeon 3's triforce 48.3 → 76.3%),
  the walkers with twice the Like-Likes and the Breakfast Room's floor 3 (`t61b-s1`: 4:0x32 0.89 → 0.28 hearts lost
  at full hearts), Manhandla from scratch with the exit-health reward (`t61c-s1`: Dungeon 3 from its entrance 65.0 →
  80.3%), the Goriyas with all six alive in 7:0x1b (`t61e-s1`: Dungeon 7 from the leg 56.0 → 74.3%) and Digdogger on
  the hearts the route brings, the `chain_hp` table refitted (`t61g-s1`: with the new Goriya, Dungeon 7 from the leg
  82.7%). The five together, 300 runs on seeds 1000-1299: no scope below `gen2-teachers`, the whole route from the
  start state 23.7% (gen1's teachers 14.0%).
- **Stage 2** (round41.md "Stage 2: the run"; everything recorded again): the imitation `gen2-one/im768` (18.7% of
  300 whole routes), one correction round `gen2-one/c1-768` (20.7%; every scope within two standard errors of the
  teachers, a little under them nearly everywhere). c1-768's official measurement: **224 of 1000 whole games from
  power on** (2.0.1.2: 222), 236 on fresh seeds.
- **The PPO stage** (round41.md "The PPO stage: the run"; each arm 100 iterations from the one before, two seeds,
  critic 0.05, the other keys rehearsed ×3, two thirds of the starts the network's own arrivals). Arm 1, Dungeon 9
  with Ganon free, the rest held: seed 2 Dungeon 9 +5.1 ± 2.2 | +4.7 ± 1.9, the whole game on fresh seeds 243
  (c1-768 236). Arm 2, Dungeon 7 with every key held: out (a held key stays where it is). Arm 3, Dungeon 3 with
  Manhandla free: one seed of two; seed 2 Dungeon 3 +6.0 ± 1.6 | +6.5 ± 1.6, 263 fresh whole games. **Arm 4,
  Digdogger free, alone, a third of the games, its starts harvested from whole games from power on** (the saved
  states bring 8 bombs to 7:0x1c where the game brings 4), Ganon and Manhandla carried free: both seeds 315 fresh
  whole games (+5.2 ± 2.0 over arm 3's). Seed 2 is the version.

**Results.** The official 1000-run measurement (seeds 0-999, every run recorded: each segment from its saved state,
the whole game from console power on; `~/triforce-shared/replays/2.0.2.0/1000/`, played by the frozen `gen31`,
r41-int `173bb44d`). 2.0.1.2's 17 saved states are the old walk's and carry other bags, so the dungeons are two
rates beside each other; only the whole game is paired by seed. Each dungeon from the previous triforce | from its
entrance, 2.0.1.2 in brackets: Dungeon 3 91.1 | 91.8% (86.8 | 87.9%), 4 94.3 | 95.9% (80.7 | 87.4%), 1 99.4 | 99.8%
(99.5 | 100.0%), 2 99.9 | 100.0% (99.8 | 99.8%), 5 93.4 | 95.8% (81.5 | 86.8%), 7 84.2 | 94.1% (76.7 | 81.7%), 6 77.6 |
85.4% (78.2 | 91.2%), 8 99.2 | 99.3% (99.5 | 99.9%), 9 to the ending 66.6 | 80.9% (61.9 | 69.7%). **The whole game
from power on: 317 of 1000 (31.7%; 2.0.1.2 222, +9.5 ± 2.0 paired; c1-768 224, +9.3 ± 2.0)**; the median win 132,184
frames, 36:39.4 (37:32.4); 225 wins inside the north star of 37:00 (41); fastest win 35:15.267 (35:32.305); **fastest
win with nothing cheated 35:44.369** (seed 680; 36:47.348), 15 wins with nothing cheated (8); 3.64 cheated items a
run (2.91: runs go further; 4.70 against 4.54 a win). Those are the seeds its
three ancestors were chosen on, so the number to quote is **the whole game on fresh seeds 1000-1999: 315 of 1000
(31.5%;** c1-768 236, +7.9 ± 2.0 paired; `~/git/triforce-ppo64/target/p64/a4-dig-s2-fresh/`), 248 wins inside 37:00,
the median win 131,565 frames (36:29.1), the fastest 35:13.387, with nothing cheated 36:02.622, 7 zero-cheat wins.
Through the fresh games: Dungeon 3 passed by 921 of 1000, Dungeon 7 by 607 of the 791 that enter it (76.7%), Dungeon
6 by 485 of 607 (79.9%), Dungeon 9 by 315 of 482 (65.4%).

**Golden race: 35:47.447** (24 runs, 4 bombs cheated; 2.0.1.2 34:39.093;
`2.0.2.0_d3first_golden_single-network_129753f.tfreplay`). **The best whole run** (`triforce land`'s rule: nothing
cheated, then fewest frames) is seed 680 from power on, 35:44.202 on the board (the chain's 128,874 frames read
35:44.369 above; the board's own count is 128,864); `2.0.2.0_d3first_single-run_single-network_132258f.tfreplay`. Both
are in `~/triforce-shared/replays/2.0.2.0/best/` and git's `replays/`. **250 test** (`docs/runs250/2.0.2.0.json`,
`~/triforce-shared/replays/2.0.2.0/250/`): **71 of 250 (28.4%; 2.0.1.2 49, +8.8 ± 3.8)**, every triforce taken by more
runs (Dungeons 4, 1, 2 and 5 +19 to +26 points, Dungeon 7 +17, Dungeon 6 +7), median 132,214 frames to the end
(134,752); Gleeok's 4:0x13 lost 9 runs of 221 (46 of 211), the Wizzrobes' 6:0x3a and 6:0x2c 15 and 9 (5 and 1). Stucks
rose: 17 of 250 (7), 8 of them the bounce limit. The fresh-seed games (the 315) are not filed in the store (its
replays area has only `1000/`, `best/` and `250/`): they stay in Ppo64's
`~/git/triforce-ppo64/target/p64/a4-dig-s2-fresh/` (`chains/route-po.jsonl`, its meta and stats, `route-po/`).

**Known weaknesses.** One scope is behind 2.0.1.2: Dungeon 6 from its entrance, −5.8 ± 1.4 (the Wizzrobes' 6:0x3a
66 ends for 49 and 6:0x2c 49 for 9; no arm moved them). Dungeon 7 is won 600 frames slower than 2.0.1.2 won it
(14,168 against 13,560 from its entrance; Digdogger's 7:0x1c). Where the 1000 whole games end (seeds 0-999): Manhandla
3:0x4d 56, 6:0x3a 54, 7:0x1c 53, Gleeok 4:0x13 50, 6:0x2c 44, the Goriyas' 7:0x1b 40, Patra 9:0x52 37, 7:0x2a 27,
Ganon 9:0x42 22, 9:0x30 20. The Dungeon 7 and Dungeon 6 saved states carry bags the game never brings (8 bombs for
1.9, 6 for 0.6), so their scopes read too high (Dungeon 7 84-94% from its states, 77% of the whole games that enter
it) and the whole game from power on is the judge (training-mistakes M24). A freed key was a coin flip at 3 of 20
games (arm 3) and reliable at a third of them (arm 4); a held key did not move in two arms.

**What this code no longer plays.** Every network of an earlier version is refused by its schemas (action schema 3;
observation schemas below 11): no older team loads, and **`--route d2first` does not play**, its 34 networks being
2.0.0.x's (the store team `2.0.2.0` keeps them in its default slots; none was retrained or converted). Replays are
version 5 (META names WAIT's own lengths and its direction head); every older replay still verifies and plays, its
WAITs read as recorded. An older version is played from its own code: a worktree at its tag with its store team
(`--team 2.0.1.2`), or `triforce store view TEAM --into DIR` for a `--models-dir`.

### 2.0.3.0 (Dec 4-8: r42-int's code, `VERSION` at `079ce178`; landed Dec 8, tag `v2.0.3.0`; `docs/retrospectives/2.0.3.md`)

The third fresh generation, one network again: `gen3-one/a3-mwg-s1`, a 768-wide `hitnet` in every `d3first` slot,
every weight trained from scratch on this version's code: fourteen group teachers and three Dungeon 9
continuations, one student copied from them and corrected once, then a PPO arm that freed Manhandla, the Wizzrobes
and Ganon together. **The best model** from its landing.

- **The route** (retrospectives/2.0.3.md "The route"): no red ring (Dungeon 9's ring stretch cut, 9x16 crossed once
  W → N) and no 0x47 heart (Dungeon 9 entered with 14 containers; 275 steps, was 292); Patra 1 fought for his bombs
  only when the bag is short; the ox3f dock warp without the stray turn west; the NSU and Breakfast Rooms' bombs
  need two targets; the Blue Lagoons' bomb caps; 7x1b fought with 5 bombs or fewer.
- **What the network sees** (observation schema 12): no hidden knowledge of which Gibdo or Stalfos can't drop the
  room's bombs, and no ringleader mark; Leevers and Zoras unseen under ground or water, hidden Red Wizzrobes'
  heading unseen; the frame counter replaced by the beat since a shot (but in Ganon's room); frozen monsters read
  as frozen under the clock; the per-frame memory saved in state files (format 7, replay version 6). Every 2.0.2.x
  network is refused.
- **How it trains** (retrospectives/2.0.3.md "Training starts", "Rewards and objectives"): half the resets drawn
  from the hearts and bombs real games bring; no pre-killed starts; a task's curriculum from its own seeds only;
  clocks put down in 7.5% of fight resets; look-ahead credit settled when the weapon ends (a spoiled bomb net
  negative); the walking reward a true potential; one price for a Vire with its Keese and a Zol with its Gels;
  Manhandla's bombs paid by the hand; the owner's lines for Digdogger (7x1c), Fort Gibdo, 6x2c and Bubbles.
- **Training data**: every start state of the new walk from 0x38 on; trajectories `261205-gen11`, demonstrations
  `261204-gen6` (the store's current from the landing); the Dungeon 9 continuations' starts half from
  gen3-teachers' whole games (`261207-gen3t`, `261207-gen3t2`).
- **Stage 1** (Dec 5-7): fourteen teachers from scratch (`gen3-teachers`), 7x0d by a room slot
  (`wallmaster@d3first[7x0d]=gen3-wallmaster/s1`); Gleeok, Ganon and Manhandla continued, Aquamentus retrained on
  low-heart starts. Their whole route: 6.0% of 300 (stalled at ox4c in half, M28). **Dungeon 9
  without the ring** (D9x86): patra, wizzrobe and ganon continued on a refitted heart table with half their starts
  from real arrivals; Dungeon 9 from its entrance 28.3% → 78.0% of 300 (`gen3-teachers-d9`).
- **Stage 2** (Dec 7-8): `gen3-one/im768` (27.0% of 300 whole games from power on; the teachers 42.7%), one
  correction `gen3-one/c1-768` (33.7%; officially 341 of 1000 fresh, every win inside 37:00); a second correction
  (c2) was level and not used.
- **The PPO stage** (Dec 8; from c1-768, 100 iterations, two seeds, starts harvested from c1-768's whole games on
  seeds 0-999): a1 Manhandla free alone (Dungeon 3 +8 to +12, Dungeon 9 −8 to −10: out); a2 the Wizzrobes and Ganon
  (Dungeon 9 +10 to +14; `a2-d9-s2b` 432 of 1000 fresh); **a3 all three, seed 1: 441 of 1000 fresh** (+0.9 ± 2.3
  against a2-s2b, reaching 9x76 +6.2 ± 2.2); a3's seed 2 lost Dungeon 4 (−4.7 ± 2.2).

**Results.** The official measurement is the whole game from console power on only, 1000 runs a set, every run
recorded (`~/triforce-shared/replays/2.0.3.0/1000/`: `route-po-fresh` seeds 1000-1999, `route-po` seeds 0-999;
played by the frozen `gen46`, r42-int `6b2b6273`); no 1000-run segment chains were run. **Fresh seeds 1000-1999,
the numbers quoted: 441 of 1000 (44.1%; 2.0.2.0 315, +12.6 ± 2.1 paired)**; 9x76 reached by 655 (482, +17.3 ± 2.2),
Dungeon 9 won by 67.3% of them (65.4%, with 15 containers and the ring); 439 wins inside 37:00 (248), the median win
33:56.1 (36:29.1); 29 wins with nothing cheated (7), the best 33:05.5 (36:02.6). Seeds 0-999, the seeds PPO's starts
were harvested from: 467 (317, +15.0 ± 2.2), 29 wins with nothing cheated (15), every win inside 37:00.

**Golden race: 32:03.199, nothing cheated** (14 runs; 2.0.2.0 35:47.447, 4 bombs;
`2.0.3.0_d3first_golden_single-network_116290f.tfreplay`). **The best whole run** (`triforce land`'s rule) is seed
1227 from power on, 33:05.480 on the board, nothing cheated; `2.0.3.0_d3first_single-run_single-network_124901f.tfreplay`.
Both are in `~/triforce-shared/replays/2.0.3.0/best/` and git's `replays/`. **250 test** (`docs/runs250/2.0.3.0.json`,
`~/triforce-shared/replays/2.0.3.0/250/`): **123 of 250 (49.2%; 2.0.2.0 71, +20.8 ± 4.3)**, Dungeons 7, 6, 8 and 9
taken by 10-26 points more runs, Dungeons 3-5 by 3-5 fewer (inside noise), median 122,156 frames to the end
(132,214); stuck 8 (17).

**Known weaknesses.** Before 9x76 the fresh games end at Manhandla 3x4d 65 (2.0.2.0 44), Gleeok 4x13 37, the Darknuts'
3x5b 28, Digdogger 5x24 25; in Dungeon 9 (214 lost of 655) at the Wizzrobes' 9x30 54 and 9x10 38, Ganon 34, 9x04 22.
a2-s2b's Dungeon 9 was the stronger (72.8% won from 9x76). 9x16's one crossing hit is left (backlog).

**What this code no longer plays.** Every network before 2.0.3.0 is refused (observation schemas below 12): no older
team loads, `--route d2first` does not play. Replays are version 6 (states in format 7); every older replay still
verifies and plays. 2.0.2.0 is played from its own code: a worktree at `v2.0.2.0` (or `../triforce-gen31`) with
`--team 2.0.2.0`.

### 2.0.4.0 (Dec 8-13: r44-int's code, `VERSION` at `9d21f903` on `land-204`; landed Dec 13, tag `v2.0.4.0`; `docs/retrospectives/2.0.4.md`)

The fourth fresh generation, one network: `gen4-one/u-s1`, a 768-wide `hitnet` in every `d3first` slot, every
weight trained from scratch on this version's code: fourteen group teachers (room slots for 7x0d, 9x04, 9x30 and
9x16), one student copied from them and corrected once, then PPO arms that freed keys by road. The pick is the union
of the two arms that won, G (goriya, the Wizzrobes, Ganon) and P (Patra with 9x16), continued from G's seed 1.
**The best model** from its landing.

- **The route and rules** (retrospectives/2.0.4.md "What goes in"): 9x56's wall bombed first (R1); a cheated bomb
  selects itself, no item-screen trip (R4); Ganon's ruled recipe (the opening walk-stab, his position hidden while
  invisible); the efficacy mask, BOMB and BOOMERANG only where something can be hurt or stunned (O4), and BEAMS
  masked at a side wall from a dungeon's outer column (W7); the ladder target and path map (1x33, 1x23) and 4x31's
  clock rule; 6x39's fix.
- **What the network sees** (observation schema 13): the blue Wizzrobe's cast lane (encoding A), fireball speeds,
  a flashing monster that can't touch, the Wallmasters' exact flush, Patra's orbiters on the frames ahead. Replays
  are version 7 (controller 2 end to end). Every 2.0.3.x network is refused.
- **How it trains**: a cost for a wasted bomb (W1), the 16th-kill fairy kept (W6), the lost-beams penalty by
  `holds_beams` (W7), the cellar stall a failure, the Wallmasters' flush shaping (T2), Patra's sword through the
  orbiters (W2), 7x0d's hands from every side (T1); half the resets of every `d3first` task from real arrivals; the
  heart table and `heart_value` refitted (potential 57, a step's price capped at 20, the trap rooms' at 1) and giving
  up priced like dying (`penalty-heart-value-quit`); the stuck-curriculum rule and phase starts (T4) measured in
  five arms (the 7x0d slot is the phase-starts arm's).
- **Training data**: trajectories `261209-gen12` (the wizzrobe teacher's `261211-gen12t`), demonstrations
  `261209-gen7`, harvested arrivals `261209-gen4h` (the teachers) and `261209-gen4h2` (the student).
- **Stage 1** (Dec 9-11): fourteen teachers from scratch (`gen4-teachers`); their whole game from power on 43.7% of
  300.
- **Stage 2** (Dec 11-12): `gen4-one/im768` (34.3% of 300), one correction `gen4-one/c1-768` (42.3%; officially 425
  of 1000 fresh, 2.0.3.0 441, −1.6 ± 2.2).
- **The PPO stage** (Dec 12-13; from c1-768, two seeds an arm, starts harvested from c1-768's whole games on seeds
  0-999): G (goriya with `key_waste` 1.5, the Wizzrobes with `left_drop_penalty` 3.0, Ganon) won on both seeds (7x1b
  deaths 47 → 6 of 300); GF (G with a heart-price floor) level or worse; P (Patra and the 9x16 slot, 9x16 W priced
  at potential 20) won on both (9x16's fights 109 of 109); P+ added nothing; M (Manhandla, the Wizzrobes, Ganon) did
  not win Dungeon 3. **U, G and P together from g-s1, seed 1: 623 of 1000 fresh** (c1-768 425, +19.8 ± 2.1; p-s2
  578, +4.5 ± 2.2).

**Results.** The official measurement is the whole game from console power on, 1000 runs a set, every run recorded
(`~/triforce-shared/replays/2.0.4.0/1000/`: `route-po-fresh` seeds 1000-1999, `route-po` seeds 0-999; played by the
frozen `gen51`, r44-int `b2e4d2de`). **Fresh seeds 1000-1999, the numbers quoted: 623 of 1000 (62.3%; 2.0.3.0 441,
+18.2 ± 2.2 paired)**; 9x76 reached by 709 (655, +5.4 ± 2.0), Dungeon 9 won by 87.9% of them (67.3%); 617 wins
inside 37:00 (439); the median win 34:11.7 (33:56.1; +15.7 ± 3.6 s in the 274 games both won); 27 wins with nothing
cheated (29), the best 33:34.2 (33:05.5). Seeds 0-999: 591 (467, +12.4 ± 2.2), 36 wins with nothing cheated (29).

**Golden race: 31:45.162, 5 cheated bombs** (14 runs over nine segments; 2.0.3.0 32:03.199 with nothing cheated;
`2.0.4.0_d3first_golden_single-network_115193f.tfreplay`). **The best whole run** (`triforce land`'s rule) is seed
314 from power on, 33:09.324 on the board, nothing cheated; `2.0.4.0_d3first_single-run_single-network_121475f.tfreplay`.
Both are in `~/triforce-shared/replays/2.0.4.0/best/` and git's `replays/`. **250 test** (`docs/runs250/2.0.4.0.json`,
`~/triforce-shared/replays/2.0.4.0/250/`): **152 of 250 (60.8%; 2.0.3.0 123, +11.6 ± 4.4)**, all of it Dungeon 9
(Dungeons 3-8 level within 1.6 points; Ganon lost 0 of 152, 10 of 133), median 123,152 frames to the end
(122,156); stuck 2 (8). **Dungeon by dungeon** (segment chains of 1000 runs, seeds 0-999, paired with 2.0.3.0's;
the main checkout's `target/r56-chains/2.0.4.0-*`, retrospectives/2.0.4.md "Dungeon by dungeon"): Dungeon 9 from
its entrance 90.3% (81.7%, +8.6 ± 1.5), Dungeon 7 97.0% (93.1%, +3.9 ± 1.0), Dungeon 5 95.3% (90.9%, +4.4 ± 1.1);
Dungeon 3 84.6% (86.4%, −1.8 ± 1.6), Dungeon 6 98.4% (99.2%, −0.8 ± 0.5); the others level; the game from power on
60.7% (46.2%).

**Known weaknesses.** Before 9x76 the fresh games end at Manhandla 3x4d 50 (2.0.3.0 65), Gleeok 4x13 40 (37),
Digdogger 5x24 27 (25), and Dungeon 3's Darknut rooms 3x69 24 (14) and 3x59 22 (11); in Dungeon 9 (86 lost of 709)
at 9x10 16, 9x52 14, 9x30 13, Ganon 10. Slower than 2.0.3.0 by about 15 seconds a won game. Manhandla stayed held in
PPO (arm M did not win Dungeon 3).

**What this code no longer plays.** Every network before 2.0.4.0 is refused (observation schemas below 13): no older
team loads, `--route d2first` does not play. Replays are version 7 (states in format 7); every older replay still
verifies and plays. 2.0.3.0 is played from its own code: a worktree at `v2.0.3.0` (or `../triforce-gen46`) with
`--team 2.0.3.0`.

### 2.0.5.0 (Dec 13-18: r45-int's code at `f119adcc`, `VERSION` at `a669cbc1` on `land205`; landed Dec 18, tag `v2.0.5.0`; `docs/retrospectives/2.0.5.md`)

The fifth fresh generation, one network: `gen5-one/u2-s1`, a 768-wide `hitnet` in every `d3first` slot, every
weight trained from scratch on this version's code: sixteen group teachers (Wallmaster as two room teachers), one
student copied from them and corrected once (`gen5-one/c1-768`), then PPO arms and two unions. The pick is U2's
seed 1: goriya, Digdogger and the Wizzrobes freed together from N's seed 2. **The best model** from its landing,
and the first version whose best uncheated win is under the owner's #50 target (30:45).

- **The route without the regular boomerang** (decisions 2026-12-13): Dungeon 1's 1x44 is crossed without its Red
  Goriyas and the boomerang is never picked up, on every route; BOOMERANG masked on every `d3first` task, the
  boomerang-off memory write gone. Everything from 1x45 on was rebuilt from real play of the new route (the walk,
  2.0.4.0's team's 2,000 games on it, the harvest `261214-gen6h`, `chain_hp`, every track from 1x45 on).
- **The split swing** (action schema 5, replay version 8; decisions 2026-12-13): SWORD and BEAMS with a SPLIT form
  that turns after the first side's hit, priced 0.85 of the plain swing a side, on in this generation's tasks
  (`items: {split_swing: true}`). A family with the switch on refuses a network never trained with the split
  offered: every 2.0.4.x network is refused.
- **The heart price's one rule** (`specialists/d3first/_heart_price.yaml`, HeartScale): the 15 dungeon tasks that
  price hearts and the 10 overworld families extend one file: potential 20 (2.0.4.0's 57 priced a survived hit like
  a death), a floor `min_per_heart` 0.6, `heart_value.d3first.json` refit from 2.0.4.0's chains.
- **The key price** (decisions 2026-12-13): a wasted key costs 5 in every task (`_generation.yaml` `key_waste`).
- **The overworld's hit rooms**: every overworld step hit in 30% of visits or more by 2.0.4.0, ox17 and both dock
  warps taught better play (their own continuations `ow-start`, `ow-boulder`, and the owner's ox17 demonstrations).
- **Mined demonstrations** (decisions 2026-12-14): demonstrations from the best real room visits of 2.0.4.0's games
  (the visit index), beside the scripted builders; every group trained with them (`demos=261214-gen11`). A walkers
  twin without them (#213) never learned 4x12's push (4 of 100) and fought no less.
- **Wallmaster's two room teachers**: `wallmaster-7x0d` and `wallmaster-1x45`, each its room's slot
  (`wallmaster@d3first[7x0d]`, `[1x45]`), recorded by room in stage 2.
- **The landing** (decisions 2026-12-18): measured by its two official sets of 2,500 whole games alone; no golden
  race (Dec 13), no 250 test, no segment chains. Every statistic below is from those 5,000 games.
- **Training data**: trajectories `261214-gen14`, demonstrations `261214-gen11`, harvested arrivals `261214-gen6h`.
- **Stage 1** (Dec 14-17, `../triforce-gen61`): sixteen teachers from scratch (`gen5-teachers`); their whole game
  from power on 186 of 300 (seeds 1000-1299; `gen4-teachers` 131).
- **Stage 2** (Dec 17): `gen5-one/im768` (155 of 300), one correction `gen5-one/c1-768` (173 of 300; officially 587
  of 1000 on seeds 0-999 and 580 on fresh seeds 1000-1999).
- **The PPO stage** (Dec 17-18, `../triforce-gen63`; from c1-768, two seeds an arm, 100 iterations, starts from
  c1-768's whole games on seeds 0-999, judged on the fresh arrivals of seeds 1000-1999): G (goriya; d7 from the
  fresh arrivals +18.0 / +16.7), D (Digdogger on every bag; 5x24 at 0-3 bombs +20.1 / +20.7) and N (the
  Wizzrobes; d9 +7.0 / +8.3) won; D0 (Digdogger on the low-bomb arrivals) tripped its guard against D and K
  (darknut) gave about a point at a risk to Dungeon 3, both out (the lead). U (from g-s2) lost N's Dungeon 9; **U2
  (from n-s2) failed its D9 guard narrowly but led the whole game on both seeds** (300 games: 210 and 213 against
  c1-768's 173). On fresh seeds 1000-1999 u2-s1 won 680 of 1000 (c1-768 580, +10.0 ± 2.2), and on 1300-1999, which
  no arm was chosen on, 470 of 700 (+9.0 ± 2.6); u2-s2 694 and 481, within noise. The lead picked u2-s1 on the speed
  card: more uncheated wins (16 against 11; 10 against 5 on 1300-1999), the faster median win (31:43.0 against
  31:44.9), half u2-s2's 8x3e wrong exits (11 against 21).

**Results.** The official measurement is the whole game from console power on, 2,500 runs a set, every run
recorded (`~/triforce-shared/replays/2.0.5.0/1000/`, both sets despite the name: `route-po` seeds 0-2499,
`route-po-fresh` seeds 2500-4999; played from `land205`, r45-int `f119adcc` with the landing tool). **3,333 of 5,000
won (66.7 ± 0.7%)**: `route-po` 1,718 (68.7%), `route-po-fresh` 1,615 (64.6%), the fresh set the one no decision
touched. **Speed** (`stats/speed.md`): the median win 31:44.4 (p10 31:14.9, p90 32:20.0), 3,313 wins inside 34:00,
75 uncheated wins (median 31:41.5). The best any win 30:20.868; **the best uncheated win 30:43.714** (`route-po-fresh`
seed 3138; the best run, `2.0.5.0_d3first_single-run_single-network_124021f.tfreplay`, in `best/` and git's
`replays/`, whose record says 30:43.730 by its own board frames, 110,806). The owner on that run (Dec 18): "Aside from
spoiling bombs and not split swinging as often as they could, this is a pretty great run." **Against 2.0.4.0**,
paired by seed with its two 1000-game sets on the same seeds (`route-po`'s seeds 0-999 and 1000-1999; `triforce stats
speed --base`, jobs #8374, #8375): seeds 1000-1999 +5.7 ± 2.1 points (2.0.4.0 623), −153.0 ± 2.6 s in the 429 games
both won; seeds 0-999 +11.4 ± 2.1 (591), −147.3 ± 2.7 s in 414. Uncheated wins are fewer: −1.1 ± 0.6 and −1.9 ± 0.7
points (43 of `route-po`'s 2,500 against 2.0.4.0's 27 and 36 of 1000).
**Dungeon by dungeon** (`stats/dungeons.md`; a dungeon's games are those that entered it): Dungeon 3 92.4%, 4 99.3%,
1 and 2 100.0%, 5 91.8%, 7 94.6%, 6 98.8%, 8 97.8%, 9 86.6%. The record (`docs/runs250/2.0.5.0.json`, `test:
official-sets`), room statistics (`room-stats.json`) and kept runs (`kept/`) are in `stats/`.

**Known weaknesses.** Where the 1,667 lost games end: Manhandla 3x4d 270, the Wizzrobes 9x10 159 and 9x30 117, 7x28
96 (stuck), 8x3e 80 (Darknut wrong exits); in Dungeon 5 5x24 and 5x26 64 each, 5x65 60. Uncheated wins are few (75
of 3,333): without the boomerang the run is short of bombs, and wall bombs are cheated at 7x1a, 1x53, ox2c, 6x28, 7x19
and 4x11 (the backlog). 5x24's empty bag is made upstream at 5x65 (first-pass pick-ups), untrained here (2.0.5.1).

**What this code no longer plays.** Every network not trained with the split swing offered is refused by the
families that turn it on, so no 2.0.4.x or older team plays `d3first`. Replays are version 8; every older replay still
verifies and plays. 2.0.4.0 is played from its own code: a worktree at `v2.0.4.0` (or `../triforce-gen51`) with
`--team 2.0.4.0`.

### 2.0.6.0 (Dec 18-24: r45-int's code at `1e7dbd40`, `VERSION` at `6e8baf05` on `land-206`; landed Dec 24, tag `v2.0.6.0`; `docs/retrospectives/2.0.6.md`)

The sixth fresh generation, one network: `gen7-one/r3c1-s1`, a 768-wide `hitnet` in every `d3first` slot, every
weight trained from scratch in this generation: twenty group and room teachers (`gen7-teachers`), one student
copied from them and corrected once (`gen7-one/c1-768`), then PPO from the student. The pick is the arm `r3` at 400
iterations, seed 1. **The first version with an uncheated win under 30:00** (below, "The record run"). It was 2.0.5.1
until Dec 19 (decisions 2026-12-19): every input built for 2.0.5.1 is kept, and its one big change gave it a new number.

- **The bomb proximity** (observation schema 14, `docs/bomb-proximity.md`; decisions 2026-12-19): per monster how near
  it is to the live bomb's blast (0 for a Darknut whose shield parries it), and where the live bomb is and how long it
  has to burn. Never whether it will hit. `entity_features` 41 wide, `link` 104.
- **The swing that spoils a bomb is charged on its own step** (decisions 2026-12-20), for any monster the bomb would
  have caught had Link waited; before, the cost came when the bomb ended, 30-80 frames later.
- **The split swing's price** (the owner, Dec 15): 0.6 of a plain hit for one side, 2.0 for both (2.0.5.0's 0.85 and
  1.7).
- **The walking potential held through a gap** (decisions 2026-12-22): where Link has no way to a target the last
  potential stands, so no step's pay grows with the wait. The teachers trained before it; PPO trained on it.
- **The demonstrations rewritten** (`docs/demo-rewrite.md`): 150 visits a route step mined from 2.0.5.0's 5,000 games,
  1,790 of them with a wrong swing or a missed or spoiled bomb, 1,788 played again right. 911,257 rows, no damage in any.
- **Play:** the cave wait counted from the cave's own setup, the whirlwind's return, the dock warp's facing, Ganon's
  opening (−168 ± 19 frames a visit), a missed ox55 warp no longer skipping the meat and the arrows, and the Burn Unit
  (5x66) allowed one bomb with 4 or more in the bag and two Gibdos alive (the owner, Dec 18).
- **The dock warps taught:** a missed whirlwind at ox3f or ox55 ends the episode as a failure, and 15% of ow-zora's
  resets start on a dock's spot over the Zora's whole cycle.
- **The reset's bombs** follow 2.0.5.0's arrivals (`chain_bombs` 0.8, `bombs_share` 1.0); the Darknuts' two draws of
  their own (3x59 N, 3x5b W) are gone.
- **Room teachers:** the Olive Garden (5x05) has its own, continued from the Darknuts' network; Wallmaster's two as in
  2.0.5.0. The walkers' slots are filled from two runs by monster group (the owner, Dec 22).
- **Training data**: trajectories `261219-gen15d`, demonstrations `261219-gen14`, harvested arrivals `261219-gen7h`.
- **Stage 1** (Dec 19-22, `../triforce-gen69`, `gen70`, `gen71`): `gen7-teachers`; their whole game from power on 249 of
  300 (seeds 1000-1299; `gen5-teachers` 186).
- **Stage 2** (Dec 22, `../triforce-gen72`): `gen7-one/im768` (209 of 300), one correction `gen7-one/c1-768` (221 of 300;
  officially 753 of 1,000 on seeds 0-999 and 730 on 1000-1999, 2.0.5.0's student 587 and 580).
- **The PPO stage** (Dec 22-24, `../triforce-gen73`; two seeds an arm, starts from c1-768's whole games on seeds 0-999).
  Goriya, Digdogger and the Wizzrobes trained free in every arm. What moved the whole game was giving the rooms that end
  games their own share of the games beside them: `r3` gives 3 of 28 to Manhandla 3x4d, 3 to Reverse C 9x10 and 2 to
  3x69. And training on: at 200 iterations its two seeds win 1,604 of 2,000 fresh games (seeds 1300-2299), at 400 they
  win 1,771 (905 and 866), 7.6 ± 1.1 s faster than the best 100-iteration recipe where all won. That recipe, `r2` (9x30 and
  8x3e beside them), is level at 400: 1,758 (883 and 875). A Bubble price of 0.20 did not help (decisions 2026-12-23).
- **The pick** (decisions 2026-12-24): `r3c1-s1` and `r2c2-s2` played 2,000 more untouched games, seeds 5000-6999, under a rule
  written before them. 1,746 won against 1,777, 4.1 ± 0.9 s slower, clean wins 124 against 105: the rule picks `r3c1-s1` on its last
  clause, the clean wins, by 1.3 standard errors. Over all 3,000 games both played they are level in wins (2,651 and 2,652) and
  clean wins (176 and 172), and `r2c2-s2` is about 4 s faster.

**Results.** The official measurement is the whole game from console power on, 2,500 runs a set, every run recorded
(`~/triforce-shared/replays/2.0.6.0/1000/`: `route-po` seeds 0-2499, `route-po-fresh` seeds 2500-4999; played from
`land-206`, r45-int's code). **The headline is `route-po-fresh`: 2,200 of 2,500 (88.0 ± 0.7%)**, seeds no candidate was
trained on or chosen by. `route-po`: 2,200 (88.0 ± 0.7%); seeds 0-999 gave the training its starts, 1000-1299 were the
arms' first reads and 1300-2299 chose the network, so it could have read high, and it doesn't. Together **4,400 of 5,000
(88.0 ± 0.5%)**.
**Speed** (`stats/speed.md`): the median win 31:06.1 (p10 30:40.7, p90 31:37.5), 4,397 wins inside 34:00, 264
uncheated wins (median 31:02.3). The best any win 30:01.766; **the best uncheated win of the sets 30:21.034**
(`route-po-fresh` seed 4603; the best run, `2.0.6.0_d3first_single-run_single-network_128518f.tfreplay`, in `best/` and
git's `replays/`, whose record says 30:21.051 by its own board frames, 109,443). No win of these 5,000 is under 30:00; the
record run below is from other seeds. **Against 2.0.5.0**, paired by seed with its two sets on the same seeds (`triforce
stats speed --base`, jobs #11427, #11428): seeds 2500-4999 +23.4 ± 1.2 points, −38.3 ± 1.1 s in the 1,419 games both won;
seeds 0-2499 +19.3 ± 1.1 points, −39.7 ± 1.0 s in 1,526. Uncheated wins +4.5 ± 0.5 and +3.1 ± 0.5 points (264 against
75). **Bombs** (all 5,000 games): 1.98 ± 0.02 spoiled by a swing a game and 2.09 ± 0.02 a win
(2.0.5.0 2.76 ± 0.03 and 3.11 ± 0.03 by the same count, over its 5,000), 7.6% of the weapon bombs laid against 11.2%; 47.5
and 50.1 bombs used (43.8 and 50.1). Over all 5,000, 4.07 cheated a game (4.34) and 4.30 a win (4.83): Manhandla 3x4d
down to 3,025 from 5,017, 7x19 up to 2,895 from 1,005.
**Dungeon by dungeon** (`stats/dungeons.md`; a dungeon's games are those that entered it; 2.0.5.0 in brackets): Dungeon 3
97.3% (92.4%), 4 98.5% (99.3%), 1 99.9% (100.0%), 2 100.0% (100.0%), 5 97.5% (91.8%), 7 99.5% (94.6%), 6
99.6% (98.8%), 8 97.9% (97.8%), 9 97.2% (86.6%). The record (`docs/runs250/2.0.6.0.json`, `test:
official-sets`), room statistics (`room-stats.json`) and kept runs (`kept/`) are in `stats/`.

**The record run.** Seed 6799, from the run-off that picked the network and so outside the official sets: **29:58.155 with
nothing cheated**, the first uncheated win under 30:00 (the owner's goal of Dec 18: 108,177 frames; this one is 108,067), no
wrong exit. One game of the 3,000 the network played before the landing. The replay,
`2.0.6.0_d3first_single-run_single-network_135926f.tfreplay`, is in git's `replays/` and, with its time, source and seeds, in the
store's `best/record-uncheated-under-30/`; its META says 2.0.4.0, the version of the tree it was played from (gen73).

**Known weaknesses.** Where the 600 lost games end (494 deaths, 106 without one): 8x3e 96, 91 of them by the wrong door
(Link walks out into 8x2e, off the route, which ends the game), Manhandla 3x4d 89, 4x13 68, 9x30 35, 9x04 27, 9x10 24, 5x47
24, 5x25 22. 4x13 is worse than in 2.0.5.0, 1.4% of its visits against 0.7%, and makes Dungeon 4 the one dungeon that lost
ground beyond noise. 8x3e is no better: 2.1% against 2.0%.

**What this code no longer plays.** Every network of observation schema 13 or older is refused, so no 2.0.5.x or older
team plays; `convert-model` widens none of them. Replays stay at version 8 and every older replay still verifies and
plays. 2.0.5.0 is played from its own code: a worktree at `v2.0.5.0` with `--team 2.0.5.0`.

### 2.0.6.1 (Dec 25-26: r46-int; landed Dec 26, tag `v2.0.6.1`)

2.0.6.0's network continued, and two changes to how he plays. **The owner accepted it over the lead's bar** (decisions
2026-12-26): "if we aren't losing more and we have less cheated bombs, and it's the right behavior, why wouldn't we accept it?"

- **He goes back for dropped bombs.** `gen7-one/drops-l2-s2`: `r3c1-s1` (2.0.6.0) and 100 iterations more, in which leaving a
  Goriya's or a Digdogger's room with 4 bombs or fewer in hand while reachable bombs lie there ends the episode as a failure
  (`endings: {drops-left: soft-failure}`, `drops_left_narrow`; training only). He takes 90% of the drops in 7x1a and 7x29, 8 to 10%
  before. Seed 2 of two; each with a twin trained without the rule.
- **0x1e W to E by the screen wrap** (the owner, Dec 25; `clips: {wrap_ways}` in ow-tektite's task): blocked by our own exit rule since
  2.0.1.0. No training. 2.0.6.0's network with it, 1,000 games against its own on the same seeds: 310 ± 68 frames shorter where both won,
  879 wins against 883, 0.008 hits there against 0.306.
- **No weapon bombs in the Blue Lagoons,** 8x5e and 8x3e (the owner, Dec 26: "Yes turn it on"); the 10th kill's stays.

**Results.** Two official sets of 2,500 whole games from power on, seeds 40000-42499 (`route-po`) and 42500-44999
(`route-po-fresh`), which nobody had read, played from `../triforce-gen82` (`c3305329`), 2.0.6.0's code but for these three:
**4,458 of 5,000 (89.2 ± 0.4%)**, 2,238 and 2,220; 2.0.6.0 won 88.0 ± 0.5% on its own seeds. Median win 31:00.852 (31:06.1), p10 30:36.8,
p90 31:30.3. **362 uncheated wins (264).** 3.72 bombs cheated a game (4.07). **8x3e ends 8 games (96):** its wrong door needed the hole of his own
bomb. The lost games end at 3x4d 75, 4x13 74, 9x30 48, 9x04 37, 9x10 30, 5x25 25, 3x5b 24, 5x47 23. By dungeon: 3 97.5%, 4 98.4%, 1 and 2 100%, 5
97.8%, 7 99.6%, 6 99.4%, 8 99.6% (97.9%), 9 96.5% (97.2%). On the same seeds, 5000-5999, the network alone (no wrap, today's bombs in the Lagoons) against
2.0.6.0: 879 wins and 883, 80 clean and 60, 3.45 bombs cheated and 4.07.

**The record: 29:54.644 with nothing cheated,** seed 43129 (107,856 frames), from the official sets themselves: the best run,
`2.0.6.1_d3first_single-run_single-network_149968f.tfreplay`, in `best/` and git's `replays/`. It beats 2.0.6.0's 29:58.155 and is the only
uncheated win of the 5,000 under 30:00.

**Played as** `--team 2.0.6.1`. The replays' META says 2.0.6.0, the version of the tree they were played from.

### 2.1.0.0 (Dec 26-29: r46-int; landed Dec 29, tag `v2.1.0.0`)

The seventh fresh generation, and the first with two networks: any% (`d3first`) and the first 100% (`hundred`). It learned from 2.0.6.1's games, on the second console timing
(`docs/architecture.md`), with both routes' start states walked anew.

**Any%: `gen8-one/b-s3-it000600`.** 19 teachers (84.2% of 2,000 whole games together), copied into one network and corrected (84.6%), then 600 rounds of PPO, one of four seeds
run to 800 (decisions 2026-12-28). New in how it learned: teachers that are hit less (the hit aid in the recording, hits -13.9%), the settled reward switches, the
bomb-drop rule of 2.0.6.1 in every task, trainings about three times as fast. New rules of play: ox5f's and ox4f's ladder clips end on the screen, ox3f's dock warp exact after a hit, 7x0d's way
out under the clock.

| 5,000 official games from power on | 2.1.0.0 | 2.0.6.1 |
|---|---:|---:|
| Won | 90.58 ± 0.41% | 89.16 ± 0.44% |
| Median win | 30:21.9 | 31:00.9 |
| Fastest tenth of the wins, under | 29:58.0 | 30:36.8 |
| Uncheated wins | 428 | 362 |
| Wins under 30:00, uncheated ones | 546, 72 | 2, 1 |
| Bombs cheated a game | 3.46 | 3.72 |

Seeds 60000-64999 (2.0.6.1: 40000-44999, on the first timing; on the second and the same seeds as the pick it won 89.2% with a median of 31:00.6, and 2.1.0.0 was 39.7 ± 0.8 s faster where
both won). The lost games end at 3x4d 111 (75), 3x59 40 (16), 9x30 37 (48), 3x5b 37 (24), 4x13 32 (74), 9x52 23 (14), 9x10 20 (30), 9x61 20 (5), 9x04 15 (37): Dungeon 3 and Patra lost ground,
Gleeok, Dungeon 5 and the Wizzrobes' rooms gained. 17 games end stuck (6): seven in 1x23, four in ox55, not looked into.

**The best uncheated win of the version: 29:25.410,** seed 64577, from the official sets. Among all the candidates' games: 29:16.76, `gen8-one/a-s1-it000600`, seed 54964.

**100%, the first: `gen8-hundred-one/c1-768`.** 20 teachers, each started from this version's own one any% network, copied into one network with the wand and 100%'s items, and corrected once.
No PPO of its own. 2,500 official games from power on, seeds 72000-74499: **2,097 reach Zelda (83.9%)**, every game that reached Ganon among them; 1,216 with nothing cheated (48.6%); the median win 38:34.6, the
best 37:16.7 (seed 73862, nothing cheated); 1.25 bombs cheated a game. The lost games end at 3x4d 95, 8x3e 61, 8x1f 28, 3x59 19, 6x29 18, 5x24 17; 370 of the 403 are deaths.

**Left for 2.1.0.1,** stopped on the owner's word: any%'s second student (its teachers alone won 89.1% of 1,000 games) and 100%'s own big training (AGENTS.md "Where things stand").

**Played as** `--team 2.1.0.0`, any% by default and 100% with `--route hundred`.

## The current workflow: the fresh generation (2.0.1.0)

**Stage 1: group teachers** (`docs/lab.md` "Groups of families", `triforce/groups.yaml`). Each teacher is one
`hitnet` trained from scratch with PPO on its members' route tasks at once (`python -m triforce.lab.train --group
NAME`; the network, the hit loss and the look-ahead labels from the file). The groups: overworld (ten families),
walkers (eight), others (four), rooms (two), and teachers of their own where a group could not learn a family:
darknut (Nov 25), goriya (Nov 26), wizzrobe (Nov 27), and each of the seven bosses. A run is sized by its families
(about 3 million steps a family: 30M for darknut, goriya, wizzrobe and the overworld, 24M walkers, 12M others, 6M
rooms, 3M a boss; `scripts/experiments/r41_stage1.sh`). Seed 1 of each is judged before seeds 2 and 3 are spent (the
owner, Nov 24).

**Judging a teacher.** A quick read the moment a training finishes (a few minutes of chains from each dungeon's
entrance beside the previous team on the same starts), then chains of chosen checkpoints in their families' slots of
2.0.0.15's team (`triforce eval-batch NAME --teacher GROUP=RUN`, `triforce judge checkpoints`), from the previous
triforce and from the entrance, paired by seed against the baseline `r40-2015-1k` and its control on the generation's
new starts (`triforce judge compare`). The generation is judged from the previous triforce (the owner, Nov 24).

**Stage 2: one network from the teachers** (`docs/lab.md` "Stage 2"; round 38 made its one network this way). Record
the named teachers' play on every member's task with hit labels (`r36_merge_record.py`), cache it, imitate it into
one `hitnet` student (KL over the 352 joint actions, the value, the hit head in the same pass), correct it on its own
states (DAgger: the student plays, the teachers label). 2.0.1.0 stopped there: PPO one dungeon at a time with the
teacher's term fading (`lab.train --load ... --teacher ... --teacher-fade`) lost Dungeon 3's Darknuts and became the
2.0.1.1 experiments (held teacher, a floor, the student's own arrivals; `round40.md` §7).

**The check and landing.** The finished network gets 1000-run chains on every segment and the full route, every run
recorded as a replay and kept on local disk to be watched and mined; that check is officially 2.0.1.0, and it lands
on `main` with its 250 test and golden race like any version. Changes after it are 2.0.1.x; the next fresh retrain is
2.0.2.0 (WAIT with a direction and the backlog's other "next retrain" entries; landed Dec 3, "2.0.2.0" above:
the same two stages, a health check on every teacher, then PPO arms that free one key at a time).

**Where it stands (Nov 27; `round40.md`).** The generation is done and 2.0.1.0 landed: fourteen stage-1
teachers (seed 1 each), the student `gen1-one/im768`, one correction round `gen1-one/c1-768`, and its official 1000-run
chains (above). Before the student, the teachers' own team (2.0.0.15 with every group slot filled, 300 runs on fresh
seeds 1000-1299) ended the game in 14.0% of whole-route runs; the student copied it to within two standard errors on
every scope after the correction round (15.3% of 300 on the same seeds). Next: 2.0.1.1, PPO from `c1-768` as an
experiment, Dungeon 3 first, each arm measured alike; an arm that beats 2.0.1.0 on the chains without losing
elsewhere becomes 2.0.1.1.

## History not in this repository

**`triforce2`, the old development checkout.** This code was developed there from Nov 1 (`9f5eabae`) until Nov 12
(`5d6bed8a`, its last commit), then merged
into `main` with its whole history (`cc26b050`): every branch of `triforce2` (`main`, `better-play`, `heart-stop`,
`replays`, `zelda-asm`) is in this repository's history, and its documents differ from this repository's only by
later edits (the owner's name replaced by "the owner", disassembly citations). What git never held there (its
`models/`, `logs/`, `runs/`, `target/` and `trajectories/`) was carried over by hand: its training logs and `target/`
notes (round 17's review ledger, the Dodongo, Lynel and trap research notes, round 7's stale `todo.md`, the round 8-9
gate outputs) are in the main checkout's ignored folders; its run dirs, chain records (rounds 1-7's `chain-*.jsonl`)
and round 17's `trajectories.prev-r60` are in `/backup/triforce`. Checked for this document: every run dir there with
a checkpoint is in the backup or the shared store, and every chain record in it is in the backup's sources. Nothing
in this document's version history comes only from `triforce2`; from it come the confirmation that the pre-merge
history is complete and where its data went.

**Notes kept outside both checkouts** (on the owner's machine, not in git):

- The design documents the owner brought in: the v3 starting design (`triforce-v2-design.md`, Nov 1: specialists by
  enemy family, no vision, a runner, timed options; it calls this code "v2" and the hand-written project "v1") and
  the Rust core and environment architecture (`triforce-rust-env-architecture.md`, Nov 4: `zcore` cut down from
  TetaNES, FCEUmm as ground truth at first); the better-play plan (Nov 8; `docs/experiments/better-play-reply.md` is
  the reply). `docs/credits.md` counts them as outside documents.
- A status note of Nov 8 (`triforce2-status.md`: the Rust stack, the heart series' numbers above, round 11's retrain
  in progress, Dodongo next), a handoff of Nov 8 (work done in `triforce2` from another session), and a research
  note of Nov 13 (`triforce-next-research.md`: directions in tiers at the end of round 21, the route's 13% to the
  Dungeon 4 triforce for scale).

**Missing from every record:** the code commits of the chains that define 1.3.1.0's and 1.3.2.0's teams ("its code
commits are gone from history", the backup's index; the teams themselves are kept by checkpoint), and the 250 test of
any 1.x version.
