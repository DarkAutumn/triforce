# Training mistakes: the ledger

Mistakes we made in training that, in hindsight, we should have noticed and fixed before the run: what happened, how
it was noticed, what it cost, the fix, and the check that would have caught it. The checklist built from them is
[training-preflight.md](training-preflight.md); read it before every training stage.

**Append-only.** A new mistake goes at the bottom with the next number, the day it is found. If a preflight check
would have caught it, add or sharpen that check in the checklist and link the two. Never rewrite an entry; a later
finding about it is a dated `Later:` line under it.

**What belongs here.** A hindsight mistake in what a training consumed or how it was judged, with a real cost: a run,
hours of training, a version's numbers. Not experiment results ("this reward lost to that one"), not lessons that may
or may not hold, not code bugs a review or test caught before anything trained (those live in the reviews and the
tests), and not operations slips (the queue, the suites, the checkouts: AGENTS.md's pitfalls carry those).

Rooms are `level x room` (`7x1b`), doors `level_room side` as start states name them (`7_1bw`). Sources: `round40.md`
and `decisions.md` on r40-int; `round41.md` on r41-int; agent transcripts as `history://NAME`; the lead's check-ins
in the main checkout's `target/owner-review/`. Chain figures come from the step-1 chains as the store filed them
(`~/triforce-shared/jobs/`: `2567-*`, `2568-*`, `2602-*` for 2.0.1.0's teachers; `3378-*`, `3379-*`, `3380-*` for
2.0.2.0's; `3401-*` for Teach61's Gleeok), each with its scope: `d4` is Dungeon 4 from its entrance, `post-d3` from
Dungeon 3's triforce to Dungeon 4's, and so on (round40.md "Stage 2" §1).

---

### M1. Networks kept in the team after the route or the rules changed under them (Nov 22-24)

- **What happened:** the team kept networks trained before a route or rule change at steps that change made new.
  2.0.0.8 played `d3first`'s 0x50 with `r30e-lynel-s84`, a `d2first` run that never trained 0x50 E->S; Pols Voice
  `r78t4-pols` still took 0x4c's key that round 31 had left; darknut `r38head-fam-w8` predated round 37's bomb rules.
  On Nov 24 today's team (2.0.0.15) was compared with the new generation on Dungeon 3, where 3x5b's first pass had
  become a fight it never trained.
- **Noticed:** the round 38 Lynel arm (0x50), the owner watching golden replays (Darknut, Pols Voice), Check41 (D3).
- **Cost:** 663 of 763 visits to 0x50 left by a wrong exit, post-d7 24.0% against 99.0% once fixed (round38.md
  "Lynel"); the generation's first D3 comparison understated the teacher's gain (2.0% for today's team on the new
  route, round40.md "Found on the way").
- **Fix:** each network retrained or replaced; comparisons re-run on the new route.
- **Check:** [P10](training-preflight.md#p10-the-baseline-and-the-team-play-what-you-think) (which run plays each step
  of what you measure, and whether it trained under today's route and rules).

### M2. Harvested states from another route or an old route order (Nov 22, Nov 24)

- **What happened:** Nov 22: `StartStatePool::scan_harvested` ignored `state_routes`, so `d3first`-only tasks drew
  `d2first`'s harvested states (round 36's students, round 37's arms; round38-one.md). Nov 24: the harvested
  snapshot still held states from `d3first`'s first order (Dungeon 5 before Dungeon 2), where every exit is wrong:
  10,853 of 55,489 (20%) were invalid; all 150 Olive Garden-from-E states, goriya's Dungeon 7 at 11 containers (the
  route has 9); all 1,792 `3_5bs_h*` states at drop cycle 4 and 0 bombs (chains arrive at cycle 0); Dungeon 3's
  valid ones at fewer hearts than chains bring (3x59 from N 34% at a heart or less against 9%).
- **Noticed:** the owner watching the walkers' Darknut curve "collapsing, sometimes hitting 0%"; Harvest42's audit
  (round40.md "The state is wrong, not hard").
- **Cost:** `gen1-walkers/s1` stopped at it950 and `gen1-overworld/s1` at it986; stage 1 restarted for every teacher
  that drew harvested states; round 36-37's students and arms trained partly on the wrong route.
- **Fix:** the pool draws only its namespaces; snapshot `261124-gen2` (11,515 files out); `start_on_route` checked
  at every harvested reset; `python -m triforce.harvest_audit audit`; then harvested states retired for the teachers
  (round 43, `harvested_fraction: 0`).
- **Later (Dec 3):** harvested starts come back for 2.0.3.0 as the previous model's whole-game arrivals (the owner:
  "real states from real play"). A harvest of `python -m triforce.arrivals harvest` carries a manifest
  (`harvest.json`: the model, the games, the route's steps, the walk and the state format it was last validated
  against), and a training or a measurement that draws it is refused when the model is not the one the task names
  or the route, walk or format is no longer this checkout's (`inputs.check_harvested`, `eval-chain --arrivals`);
  `arrivals validate` checks every state against the route again.
- **Check:** [P2](training-preflight.md#p2-every-input-is-of-this-code-this-walk-and-this-route) (every data input
  of this route, order and walk), [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals) (the hearts and
  counters a start holds against what chains bring).

### M3. Data built on an old walk or an old schema (Nov 23-29)

- **What happened:** a track, a demonstration or a state is tied to the code and walk it was made on by name only.
  Nov 23-24: 419 of 479 `d3first` tracks were stale against their seed state (191 at other hearts or items, 191 in
  keys alone) and 49 named a state that was gone (round40.md "Tracks40"); 273 states held a key too many (round40.md
  "keys one lower on 273 states"). Nov 24 and 27: darknut's demonstrations held schema 8's observation (no `chase`,
  then no `entity_shooter`), so stage 2 ran `--no-task-demos`. Nov 29: all 389 `d3first` tracks of `261126-gen6`
  began in the old walk's states and played schema 3's `WAIT 32`; the rule scripts still emitted it; 29 states were
  a key short of the route's ledger (7 in Dungeon 4, where the walk opened 4x31's key door early, the old walk too;
  22 in D2, D5, D7 from segment starts), and Patra61 had hand-patched 11 more (round41.md "The data the new code
  invalidated", history://Walk58, history://Stage59).
- **Noticed:** Tracks40's audit, `lab.recipe.check_demos`, Stage59's audit, `r40_route.py check`.
- **Cost:** caught before training each time but the key-short states: 2.0.1.0's teachers and chains ran on them
  (not measured). Each rebuild took hours (explorer jobs, the re-walk, the demos).
- **Fix:** tracks re-explored (`trajectories 261129-gen7`), demos re-recorded (`261129-gen5`), demo files record
  their `action_schema` and `load_demos` refuses a mismatch (Act58), every `d3first` state re-walked from power on
  (Walk58, `3e54d426`), `r40_route.py check` extended to items, containers and taken flags (`a5285a65`).
- **Check:** [P2](training-preflight.md#p2-every-input-is-of-this-code-this-walk-and-this-route).

### M4. Clips off in five task files, and the network width left at the code's default (Nov 24)

- **What happened:** the owner's Nov 18 decision set `off_share: 0` for every clip family "from the next round that
  trains it". Five `d3first` task files kept round 22's bare `clips: true` (half the episodes with CLIP masked):
  ow-start, ow-tektite, ow-octorok, ow-peahat (inherited from `specialists/ow-peahat.yaml`) and trap-room. The lead
  missed it in review. The same review pinned the code's default width 256 for the generation without saying it was
  smaller than round 38's 768.
- **Noticed:** the owner ("Did we reduce the network size?"), then the clips audit (decisions.md 2026-11-24).
- **Cost:** the overworld teacher trained about 24% of its episodes with clips off until iteration 986 (16.2M steps;
  decisions.md:3972-3979).
- **Fix:** `254a34a4` (the five files), `40a7ca8d` (`lab.train` refuses `off_share` above 0 without
  `--allow-clips-off`), the network spec in `groups.yaml`.
- **Check:** [P3](training-preflight.md#p3-the-settings-the-task-files-carry).

### M5. Nobody counted the episodes a hard door got inside a group (Nov 24-26)

- **What happened:** a group shares its games among its families, and a hard door inside a family gets what is left;
  nobody read the per-door episode counts before reading the results. In the walkers group Darknut's eighteen doors
  shared two games of twenty: 3x59 from N got 787 room starts, the Olive Garden from E 862, 3x5b's last pass 636 in
  15.6M steps (decisions.md:3996-4004). The harvested-state draw walked its files in name order and never ended its
  warm-up, so all 1,464 harvested 3x59-from-N states were never drawn (round40.md:4053-4065). `gen1-walkers/s1r`
  gave 7x1b about one episode an iteration (1,900 in the run), success still rising at its end.
- **Noticed:** the owner ("darknuts might should just be a solo class"); Harvest42 reconstructing the draw from
  `metrics.jsonl`; the stage-1 chains (7x1b).
- **Cost:** those Darknut rooms stayed at 0.23, 0.08 and 0.36; the group's teacher got 0.7% on D3 at it684 against
  the solo run's 28.7%; D7 from its entrance 9.3% against 61.0% (−51.7 ± 3.4, round40.md:5478), 174 deaths at 7x1b
  in 300 runs.
- **Fix:** the harvested draw stratified by door; the counts per door logged apart (seed, harvested, curriculum);
  later the health check's starvation rows. (How the groups were then cut is a design choice, not this fix.)
- **Check:** [P5](training-preflight.md#p5-every-door-and-family-gets-its-episodes).

### M6. Every reset drew a spawn layout the route never brings (Nov 25)

- **What happened:** every start the project served redrew the spawn cycle `$524` uniformly from nine; real play on
  the route brings one value to almost every door (5x47 from S: 6 in 331 of 331 power-on runs). 78-89% of the resets
  of 5x47, the Olive Garden, 3x59, 3x5b and 3x69 were in a layout the route does not bring there. The seed states,
  the tracks, the Darknut fighter's demonstrations and entrance-start chains carried it too.
- **Noticed:** the owner playing 5x47 in the emulator: "That 4th replay above does NOT fit that pattern and I've
  never seen it before".
- **Cost:** all training stopped (Nov 25, 08:40) and every teacher restarted from scratch; Carrier43's arms withdrawn.
- **Fix:** one walked state per door from power on (`entry_states walk`), the reset rule draws only values some play
  brings (decisions.md:4024-4054, 2026-11-25).
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals) (any RAM a reset writes, against what
  arrivals hold).

### M7. A teacher started before the data it reads was settled (Nov 26)

- **What happened:** `gen1-overworld/s1r` started while Seeds43's `$524` table rebuild (merged with States44) was
  still to land; it moved planned values at ten overworld exits under the run (round40.md:5505-5509).
- **Noticed:** the lead.
- **Cost:** the overworld teacher stopped 50 minutes in and restarted as `s1r2`; the small teachers requeued.
- **Fix:** trainings run from frozen worktrees cut at a reviewed commit, the data they read merged first (AGENTS.md
  "Branches and worktrees").
- **Check:** [P4](training-preflight.md#p4-the-run-starts-from-a-frozen-worktree-its-data-settled).

### M8. Doors with no curriculum, and walked doors that were no task's start (Nov 26)

- **What happened:** Tracks40 had used `curriculum.untracked` as an escape hatch: 419 seed states declared
  untracked, many although the old task had tracks (wizzrobe all 19, patra 7, equipment-room 17, Dodongo's fight,
  Gohma, Ganon 9x32 and 9x42, ...). The lead accepted "untracked by design" without checking what the old
  specialists had. Separately, `ow-lynel@d3first` seeded only 0x50 and 0x60, so Death Mountain's walked Lynel doors
  (0x05 E, 0x06 E, 0x07 S, 0x22 cave and S, 0x32 W) were never a reset's start; `boss-gleeok@d3first` left out
  8x3c and `ow-tektite@d3first` 0x1e and 0x0d. The loader checks the tracks of the states a task draws, so nothing
  flagged a door no task draws.
- **Noticed:** the Dodongo teacher's 0% (round40.md §7 "The doors that trained without a track").
- **Cost:** `gen1-boss-dodongo/s1r` trained 12M steps at 0%; 24 of 100 of the overworld teacher's runs died on Death
  Mountain; every listed door trained without a curriculum until it was rebuilt.
- **Fix:** tracks for every walked door (`261126-dodongo`, `261126-gen5`), the declarations dropped;
  `tests/test_inputs.py::test_every_walked_door_is_a_seed_of_its_steps_task`.
- **Check:** [P6](training-preflight.md#p6-every-door-is-trained-and-every-track-can-be-finished).

### M9. Measurements that played something else than what they measured (Nov 24, Nov 27)

- **What happened:** Nov 24: Switch40's Pols Voice arms went into the `late.d3first` slot (steps 192 on), but Dungeon
  5's Pols Voice rooms (steps 140, 142) play the family's default run, so each arm "equals the base to the frame
  there"; the chains' metadata was not opened (round40.md "Switch40"). Nov 27: `lab.bench` built every entry from the
  bare family task, so networks trained with `obs.threat`/`chase`/`shooter` read zeros (round40.md "bench").
- **Noticed:** the lead reading Switch40's results; Stage52.
- **Cost:** the 5x27 / 5x25 chains void and the aimless-penalty question left open; every bench result made before
  `e093604c` not comparable.
- **Fix:** `runner.check_inputs` refuses a network whose inputs its play config leaves off; `bench.network_task`.
- **Check:** [P10](training-preflight.md#p10-the-baseline-and-the-team-play-what-you-think).

### M10. A job refused or dead, and nobody read it (Nov 27, Nov 30, Dec 1)

- **What happened:** Nov 27: the fresh-seed check of the chosen checkpoints was submitted with the group name
  missing; all 14 jobs were refused at start and the logs were read only at 06:30. Requeued, it failed again: all 14
  shared one `eval-batch` NAME, refused as a duplicate. Then two Wizzrobe checkpoints were named in a team before
  they were made store runs: the logs said nothing but the team. Nov 30: five Stage59 wrappers waiting in the queue
  died of "database is locked" during the weekly `fstrim`; Stage59's watcher looked only for ended trainings and
  never reported them. Dec 1: Goriya's second seed finished without a report.
- **Noticed:** the lead each time, in the job logs or `triforce job history`.
- **Cost:** hours of queue time; the fresh-seed check three times.
- **Fix:** AGENTS.md's Nov 27 pitfalls (own NAME per job, read a detached job's log when it starts, make a numbered
  checkpoint a store run first); QueueFix58 (`932f61b1`: wrappers retry through a locked database); every report
  checks `triforce job history --since 12h --agent A`.
- **Check:** [P9](training-preflight.md#p9-the-job-started).

### M11. (Withdrawn Dec 2) Suite runs whose failure did not stop a push (Nov 27-29)

An operations slip, not a training input: nothing trained from those commits. AGENTS.md's Nov 28 pitfall ("Suites on a
merge run with `--build`") and the lead's check-ins carry it.

### M12. PPO keys trained on one dungeon's starts but played in others (Nov 27-28)

- **What happened:** "PPO on Dungeon 3" (arms 4a, 4b) trained six keys on Dungeon 3's starts only; the same keys play
  D5's and D8's rooms (darknut D3/D5/D8, zol D3-D6 and D9, ...). What PPO taught the darknut key in D3 cost hits in
  D5.
- **Noticed:** arm 4b's D5 chains.
- **Cost:** Link reached Digdogger with 4.4 hearts instead of 5.2 and died there 42 times against 24; 4a's D5 −4.7
  from both starts; the arms not landed.
- **Fix:** each key trains on every room it plays (`ppo_tasks_all.py`, `ppo_tasks_levels.py`).
- **Check:** [P7](training-preflight.md#p7-a-ppo-arm-which-rooms-each-key-trains-on-and-what-it-holds-and-rehearses).

### M13. Arms and teachers judged by measures that start where training starts (Nov 22-28)

- **What happened:** round 37's bench said +1.4 points while the chains lost 4-19 in every dungeon; ppo-d3's training
  success "hardly moved (darknut 0.93-0.97)" while D3's chains fell; the tiers "start each room at full health from
  fixed states", so arm 4b's D5 loss was invisible to them (round40.md "4b loses Dungeon 5, and the tiers do not see
  it"). The same blind spot shipped Gleeok (M18).
- **Noticed:** the chains, each time.
- **Cost:** ppo-d3 D3 38.3% (−34.7 ± 3.7) and 30.0% (−45.3 ± 3.5) on the chains; time spent on arms the tiers liked.
- **Fix:** every candidate is judged on the chains of every scope its keys play.
- **Check:** [P8](training-preflight.md#p8-the-judgement-can-see-the-failure).

### M14. Teachers shipped from a collapsed final checkpoint, then held and rehearsed (Nov 27-28)

- **What happened:** "Teachers were chosen by success alone." `gen1-boss-aquamentus/s1r` collapsed at it678 of 733
  (round40.md:6900-6926: 1x35 success 0.86-0.95 to 0.0-0.4, approx_kl 0.217, rollbacks every iteration after);
  `gen1-ganon/s1r` collapsed
  in its last 12 iterations (9x42 0.90 to 0.0-0.3, the tail from about 1 to 200-500 steps, no KL warning). Stage 2
  copied both final checkpoints; arms 9-14 rehearsed cache2's labels from them; `gen1-one/ppo-d67-a9-free` and
  `-dighold` held Aquamentus to its collapsed checkpoint at weight 1 (`docs/preflight/inputs.md`), and arm 13's first
  launch did too until it was stopped (round40.md:6814-6821).
- **Noticed:** the owner asking why Link wanders in 1x35 after the kill; Aqua57's scan of every gen1 teacher.
- **Cost:** 1x35's kill-to-container median 0.4 s (2.0.0.15) to 10.0 s (2.0.1.0) and 10.5 s (2.0.1.2): 2.0.1.x
  closed with it. 9x42 on 2.0.1.0: p90 59.7 s, 14 stuck runs. Arm 13's two trainings stopped and relaunched.
- **Fix:** `triforce.lab.health` (TeacherCheck58): every run judged at its end (`health.json`), every consumer
  refuses a flagged teacher without `--allow-unhealthy-teacher`; ship the last healthy checkpoint.
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room).

### M15. Rehearsal pulled freed keys back to their teachers (Nov 28)

- **What happened:** `lab.train`'s default rehearses every key outside `--families` toward the cache's teacher
  labels at ×3. Arm a1 (`gen1-one/ppo-aqua-a9-lr3`) trained boss-aquamentus alone with that default, so it pulled
  wizzrobe, ganon, patra (freed by arm 9) and boss-manhandla (freed by arm 7) back to their teachers, Ganon's
  collapsed one included.
- **Noticed:** Aqua57's chains against arm 9 on seeds 1000-1299.
- **Cost:** a full training and its measurements: post-d8 40.0% against 62.7% (−22.7 ± 4.0), d9 −8.0 ± 3.9; not
  landed; its whole-game 1k and tiers stopped.
- **Fix:** keep a freed key a free family on its task, or name `--rehearse-keys` without it (AGENTS.md "rehearsal
  undoes freed keys"; round41.md "The PPO stage").
- **Check:** [P7](training-preflight.md#p7-a-ppo-arm-which-rooms-each-key-trains-on-and-what-it-holds-and-rehearses).

### M16. (Withdrawn Dec 2) Agents edited the main checkout (Nov 28-29)

An operations slip, not a training input: its cost was a dropped commit. AGENTS.md's Nov 28 pitfall ("edits landing
in the main checkout") carries it.

### M17. (Withdrawn Dec 2) Explorer jobs that used one core each (Nov 29)

An operations slip: it cost hours of a data rebuild, not a training. The explorer spreads its threads over the states
of one call (history://Stage59); P9 keeps "the job started", not the machine's load.

### M18. Gleeok trained above the hearts the chains bring, and its evaluation started where it trained (Nov 30-Dec 1)

- **What happened:** `boss-gleeok@d3first` kept `hp: [0.5, max]` with `full_hp: 0.5` (the owner's Nov 12 floor: "what
  we tried at the time"); every other boss trains from 0.15. At 4x13's 4 containers no reset started below 2 hearts.
  2.0.1.0's chains already brought 18% of arrivals under 2 hearts (all 19 scopes); 2.0.2.0's walkers lost more hearts
  upstream (M20) and 43% arrived under 2 (all scopes); from D4's entrance (`d4`), 106 of 275 under 2 hearts (63 at 1
  heart or less), of which s1-c3 passed 25 (job 3378). The teacher's single-room evaluation drew its own training
  starts (2-4 hearts) and scored 95 of 100, so it shipped.
- **Noticed:** Main asking why 95 of 100 in the room disagreed with 99 of 300 chain runs ending there; Stage60's
  arrival comparison (history://Stage60).
- **Cost:** D4 from D3's triforce (`post-d3`) 48.3% against 2.0.1.0's teachers' 82.7%, from its entrance (`d4`) 58.7%
  against 87.7% (jobs 3378 and 2567); stage 2's imitation held; two more Gleeok trainings (`t61a-s1`, `t61a-s2`).
- **Fix:** `hp: [0.15, max]`, `full_hp: 0.25` (Teach61, `8350f3ef`). The new teacher (`t61a-s1`, job 3401) on
  `post-d3`: arriving at 1-1.5 hearts it passed 73 of 86 against s1-c3's 28 of 87; at half a heart 20 of 36 against
  0 of 37.
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals),
  [P8](training-preflight.md#p8-the-judgement-can-see-the-failure).

### M19. Curriculum tracks that could never succeed starved two families, and the health check skipped them (Nov 30-Dec 1)

- **What happened:** in the two heart-container caves (0x2f's take-any, 0x47's) the cave waypoint took its baseline
  on the episode's first frame, so a curriculum start placed after the heart container was picked up read as "took
  the other ware": leaving was a wrong exit (−20). ow-start `0:0x2f:cave/S` and ow-zora `0:0x47:cave/S` sat at
  curriculum success 0.00 from it300 to the end at start fraction 0.89, each episode lingering to `max_steps`. The
  health check judged room starts only. Stage59 had skipped the replay proof of the new tracks (`261129-gen7`). The
  same caves' tracks had been "unfinishable" in rounds 29-30, fixed then by pulling the tracks, not the judge.
- **Noticed:** Stage60, comparing per-family episode counts with gen1 after `gen2-overworld/s2` ended.
- **Cost:** `gen2-overworld/s2`'s 30M steps (about 12 hours) and `s1`'s first 8 minutes; in it1750-1831 those two
  families played 211 and 223 episodes against gen1's 6,626 and 8,358; both reran as `s1b`/`s2b` on gen28. The bug
  was in 2.0.1.0's shipped teacher too: today's health check flags `gen1-overworld/s1r2-c2` (the continuation whose
  it350 shipped) from it250 to its end, the same two tracks at curriculum success 0.00 and ow-start and ow-zora
  starved (5.2-5.9 episodes an iteration against a floor of 20.4-20.7); its parent `s1r2` is healthy
  (`docs/preflight/inputs.md`, Dec 2).
- **Fix:** CaveFix60 (r41-int `1fd20685`): no baseline when the cave's item is already taken; the health check flags
  a track under 5% success, a start point that never moves, a family under 0.15 × the run's median episodes.
- **Check:** [P6](training-preflight.md#p6-every-door-is-trained-and-every-track-can-be-finished),
  [P5](training-preflight.md#p5-every-door-and-family-gets-its-episodes).

### M20. The walkers shipped on success while one room cost them twice the hearts (Nov 30-Dec 1)

- **What happened:** `gen2-walkers/s1` shipped as level or better everywhere on training success (4x32 W 0.80 against
  gen1's 0.77). In the chains the Breakfast Room cost 1.03 hearts a visit against gen1's 0.42 (`post-d3`; 0.99 against
  0.36 from D4's entrance), and Link reached
  Gleeok with about 2.0 hearts instead of 2.7-3.1. The like-like's share of the group was about 4 episodes an
  iteration.
- **Noticed:** Stage60's arrival comparison for Gleeok (M18).
- **Cost:** most of D4's loss upstream of Gleeok (D4 from D3's triforce 48.3%); a walkers continuation
  (`t61b-s1`, `--shares like-like@d3first=2`): 4x32 0.42 hearts a visit, D4 83.3% with it alone, 95.0% with the new
  Gleeok.
- **Fix:** the continuation; per-room hearts lost a visit in the chains read beside success before a ship.
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room).

### M21. Goriya trained 7x1b with Goriyas already dead (Dec 1-2)

- **What happened:** `goriya@d3first` stages `room_kills` `(7, 0x1b): [1, 5]` at `room_kills_share: 0.5`: half of
  7x1b's seed starts (44% of its resets: the 12% that are curriculum starts stage nothing) began with 1-5 of its six
  Blue Goriyas banked as killed. Round 26 added it because the explorer
  could not build a full-fight track for `7_1bw` ("gives the room easy starts without a full track",
  round26.md); the tracks came later and the staging stayed, in 2.0.1.0 and 2.0.2.0 alike. The route meets 7x1b once,
  all six alive (99-100% of chain arrivals).
- **Noticed:** Teach61's recipe review from Stage60's chains.
- **Cost:** 7x1b 1.58 hearts lost a visit against gen1's 0.80 on D7 from D5's triforce (`post-d5`; 1.14 against 0.67
  from D7's entrance), where the segment was 56.0% against 78.3% (46 runs end at 7x1b, 51 at 7x1c; jobs 3379 and
  2568); both gen2 Goriya seeds (5 h 57 min, round41.md; 7 h 46 min, job #3316) trained this way.
- **Fix:** 7x1b out of `room_kills` (Teach61, r41-int `141a6f0a`). 7x49 and 7x1a are still staged (Dec 2).
- **Later (Dec 3):** the owner, for 2.0.3.0: "staged kills are off by default, kept only where a from-scratch
  teacher can't learn the room otherwise, with the evidence written down." Every `d3first` task's staged kills are
  off (7x49 and 7x1a with the eleven others: `specialists/d3first/_staged_kills_off.yaml`, training-preflight.md
  P1); the loader refuses an entry without its `room_kills_evidence`, `tests/test_starts.py` holds every task to it,
  and `training_starts.py` reports one as an error, no longer a look.
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals).

### M22. The `chain_hp` table both generations drew from was made from older chains than the starts it served (Nov 20-Dec 2)

- **What happened:** `triforce/chain_hp.d3first.json` last changed on 2026-11-20 (`a711de21`), from 37 chains of the
  route's first order (Dungeon 5 before Dungeon 2, before 2.0.0.5's reorder of Nov 22) on the walk before 261125. Both
  generations' teachers drew from it unchanged: Aquamentus, Digdogger and Wallmaster on every seed start
  (`chain_hp: 1.0`), Ganon, Like-Like, Vire, Wizzrobe and Patra on half. Nobody compared it with the arrivals the
  route now brings. At two boss doors the draw sits well below them (`docs/preflight/starts.md`): Digdogger's `5_24e`
  draws half the containers or less on 66-67% of resets and full health on 0-1%, mean 3.7 hearts, where chains
  arrive at half or less 27-37%, full 13-16%, mean 5.1-5.5; Aquamentus' `1_35s` draws a heart or less on 15% and
  full on 13%, where chains arrive at a heart or less 0-1%, full 35-47%. Across r41-int's tasks the table's entries
  for a room sit a heart or 20 points of full health from 2.0.2.0's arrivals at 28 of the doors that draw from it:
  below them at 20 (1x35, 5x24, 1x45, 4x32, Vire's and Wizzrobe's rooms among them), above them at 8 (7x2a, 7x1c,
  9x32, 9x56, 7x0d, 6x78, Patra's 9x27 from N and 9x16 from S). The table is keyed by room, so a room entered from two
  sides gets one set of entries for both.
- **Noticed:** Preflight62's starts report, raised by the fable review of it (Dec 2).
- **Cost:** not measured: both generations' Aquamentus and Digdogger teachers trained on these draws. How much of
  the gap to the arrivals was meant (training the hard end more often) was never written down.
- **Fix:** refit (Teach61, Dec 2): `python -m triforce.chain_hp --route d3first` on Stage60's 18 gen2-teachers scopes
  (`s60-teachers-*`, 300 runs each, gen28); 7x1c's draw is now full 21% (was 42%), 4-8.5 hearts 64% (34%), mean 6.18
  (7.13), as the arrivals. Trainings started before it keep the old draws. The starts report flags a door that draws
  from the table far from the arrivals either way, and the inputs report prints the table's date against the last
  walk and route change.
- **Later (Dec 3):** for 2.0.3.0 (the owner: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by
  default") the table can say what it is: `python -m triforce.chain_hp --model VERSION` fits it from the named
  model's whole games only, keyed by door (9x27 from W and from N apart), each arrival's bombs beside its hearts,
  with the chain files, the route's steps and the walk it was fitted under. A task that names the model
  (`arrivals_from`, every `d3first` task since Dec 3) draws only from a table fitted from it: nothing from one of
  the old format, and one fitted from another refuses it; `training_inputs.py` and `training_starts.py` print what
  the table says and whether the route or the walk changed since. Not yet refitted: today's table is still
  Teach61's, by room, and no `d3first` task draws from it.
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals),
  [P2](training-preflight.md#p2-every-input-is-of-this-code-this-walk-and-this-route).

### M23. Ganon trained at twice the hearts the route brings to 9x42 (Nov 24-Dec 3)

- **What happened:** `ganon@d3first` draws `hp: [0.15, max]`, `full_hp: 0.5`, `chain_hp: 0.5` at 15 containers. At
  `9_42s` that is 8.2-8.5 hearts on average, a quarter of the resets at full health and 48-54% at half the containers
  or less. The route brings 4.7 hearts on average, never full, 85-87% at half or less and 19-21% at 2 hearts or less
  (`gen2-teachers`' 19 scopes and c1-768's own harvest alike). The teacher shipped on training success (9x42 0.93)
  and a healthy check; the starts report did not mark the door (the share at 2 hearts or less, which its look rule
  reads, is within 15 points: 11-14% drawn, 19-21% arriving). Both generations' Ganon teachers drew this way.
- **Noticed:** Ppo64's baseline of c1-768 beside 2.0.1.2's official files, room by room and by hearts on arrival
  (round41.md "The PPO stage: the run", Dec 3).
- **Cost:** 9x42 ends 11-13% of c1-768's visits and 11-16% of its teachers' (`gen2-teachers-b`), 1.0-1.2 hearts lost
  a visit, against 5.5% and 0.5-0.6 for 2.0.1.2, whose Ganon a PPO arm had freed on its own arrivals; arriving at
  1-1.5 hearts from Dungeon 8's triforce c1-768 passes 46 of 76, 2.0.1.2 83 of 103. In the whole game from power on
  28 of the 252 runs that reach Ganon end there (2.0.1.2: 13 of 235).
- **Fix:** none in the teacher yet. The PPO stage's arm 1 frees Ganon on the network's own arrivals (round41.md).
  A Ganon teacher trained again should draw what the route brings.
- **Later (Dec 4, Stage78):** for 2.0.3.0 the refitted table leaves every door after the route change unfitted
  (2.0.2.0's games played the red ring's stretch there), so Ganon's doors fell back to the generation's draws, this
  mistake again at 14 containers. `ganon@d3first` states its own: `hp: [0.07, 0.6]`, `full_hp: 0` (1-8.4 hearts,
  mean 4.7), with its reasons; P1 now asks for the last known arrivals at every fallback door.
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals): read the mean and the full-health
  share of a boss door's draw against the arrivals' even when no look row marks it.

### M24. Digdogger trained, and Dungeon 7 was judged and harvested, with a bag the whole game does not bring (Dec 1-3)

- **What happened:** the route lets Link use the bombs above a reserve of 2 on Digdogger at 7x1c (`routes.yaml`,
  `items: {bombs: free}` in the task). `boss-digdogger@d3first` draws `bombs: [0, 8]` at `bombs_share: 0.5` (6.0 on
  average at `7_1cw`), and both saved states that lead there (`0_0bc_0`, `7_79s_0`) hold 8 bombs: 895 of the 929
  arrivals at 7x1c from Dungeon 5's triforce carry 8. In the whole game from power on 427 of c1-768's 634 arrivals
  carry exactly 4 (two to use), and only 56 carry 8. So the teacher's training, the two Dungeon 7 scopes every teacher
  and arm is judged on and the every-room harvests an arm's keys start from (taken from the saved states' scopes)
  all saw Digdogger fought with six bombs to spend; the game mostly brings two. The same gap runs on from there: the
  whole game reaches 7x1b, the leg to Dungeon 6 and 6x78 with no bomb in 69-77% of arrivals (0.5-0.8 on average),
  the saved states and the harvest with 5-6.
- **Noticed:** Ppo64, after arm 2 (every Dungeon 7 key held on the scope harvest) moved Dungeon 7's scopes and not
  the whole game: the starts report with the whole game's chain as `--arrivals`, then 7x1c's visits by bombs on
  arrival (round41.md "The PPO stage: the run").
- **Cost:** in the whole game c1-768 loses 2.83 hearts a visit at 7x1c with 4 bombs and passes 366 of 427; with 8 it
  loses 1.75 and passes 55 of 56. 2.0.1.2 with 4 loses 1.52 and passes 359 of 388. 7x1c ends 82 of 1000 whole games
  (2.0.1.2: 33) and the hearts lost there end another 30 at 7x2a; Dungeon 7 from its saved states read 81.3% and
  93.4% while the whole game passes 67.7% of the runs that enter it. Arm 2's two trainings and their measurement
  went to a harvest that could not show it.
- **Fix:** none yet. A PPO arm's harvest for Dungeon 7 has to come from the whole game (`--power-on` with
  `--harvest-every-room`); a Digdogger teacher trained again should draw the bag the route brings; whether the two
  saved states should hold 4 bombs is the lead's.
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals): give the starts report the whole
  game's chain file as `--arrivals`, not only the scopes from saved states, and read the bombs columns as well as the
  hearts; [P8](training-preflight.md#p8-the-judgement-can-see-the-failure): a scope that starts from a saved state
  judges the room with that state's bag.

### M25. The reset rule's table was not rebuilt after a segment walk (Dec 4-5)

- **What happened:** Stage78's walk of Dungeon 9 without the red ring (Dec 4) re-made 40 doors and their tracks, and
  refitted the hearts and bombs table on it, but left `triforce/entry_rule.d3first.json` as Walk58's: every seed reset
  writes `$524` from it, the door's `planned` value on half the resets. At 13 re-walked doors (`0_27e`, `0_17s`,
  `0_07s`, `0_06e`, `0_05e`, `9_06s`, `9_05e`, `9_63c`, `9_62e`, `9_61e`, `9_20c`, `9_10s`, `9_10c`) it planned the old
  walk's value; at the five overworld ones the walk's own layout was never served at all (M6 again). The table's
  steps after 231 were the 292-step route's, and it still listed the retired 9x07. The explorer and the rules built
  `261204-gen8`'s tracks of those doors in the route's layout, so the tracks held the stale layouts too, and the track
  audit, which reads the same table, saw nothing. No check compared a walked door's own `$524` with its row.
- **Noticed:** FableData82's review of the stage-1 data (Dec 5), comparing the walk record with the table by door.
- **Cost:** caught before stage 1 trained: the table rebuilt, 24 tracks built again (explorer and rules), a new
  trajectories snapshot (`261205-gen9`), a re-pin and the freeze moved.
- **Fix:** `r43_seeds.py reach` and `rule` after the walk; `start_audit` flags `PLANNED` (a walked door whose recorded
  `$524` is not its row's planned value at the first visit, or outside its set at a later one);
  `tests/test_entry_rule.py::test_every_walked_door_is_planned_at_the_value_the_walk_brought`.
- **Check:** [P2](training-preflight.md#p2-every-input-is-of-this-code-this-walk-and-this-route): after any walk, the
  tables made from the walk (the reset rule, the hearts and bombs table) are rebuilt on it, and `start_audit` is clean.
- **Again (Dec 14):** NoPickup's walk from 1x44 on (Dec 13) left the table as it was. The suite's `PLANNED` test
  caught three overworld doors: `0_34c`, `0_44n` and `0_44c`, the last with a value outside its set. The rebuilt
  explorer tracks of those doors (`--layout route`) had been made in the old plan's layouts. The table was brought onto
  the walk with `r43_seeds.py walk`, the walk step `rule` ends with, applied to the current table. The scans were not
  redone: Seeds43's archive scans are nowhere on the machine, and a full `reach` and `rule` would give the walked doors
  exactly the walk's values while taking every other value from scans that do not depend on the walk. The three doors'
  tracks were built again.

### M26. A teacher's last checkpoint passed the training-window judge while one start had collapsed (Dec 5)

- **What happened:** `gen3-boss-aquamentus/a1` (2.0.3.0's Aquamentus retrain, 733 iterations) was judged healthy at
  its final it733 by `lab.health`, whose window read 1x35 at 0.98 over 120 training episodes (it730-733). Evaluated
  from the seed state, it733 won 37 of 100 at 1x35: at full hearts (5 of 5; 49 of the 100 starts) Link walked straight
  back out S on his first two or three decisions, 45 times out of 49. At 3-4.5 hearts he played as before. Sampling
  as training does (`--act sample`) gave the same (44 won), so the policy itself had changed, not the act mode. it450,
  it630 and it720 won 49, 49 and 98 there, full hearts included. A collapse in the last few iterations, at a start too
  rare in the window for the judge to see.
- **Noticed:** Stage78's quick read of the finished run beside 2.0.2.0's teacher on the same starts (Dec 5).
- **Cost:** none shipped: a1@it720 read again (100 a state, the 1-heart probe on it) and kept as the candidate; the
  final checkpoint dropped.
- **Fix:** before a teacher ships, the checkpoint shipped is evaluated from every seed state of its rooms (100
  episodes a state, the hearts and bombs the task draws, full hearts included) beside the previous teacher on the
  same starts; a start that reads far below its training window, or below the previous teacher, is looked at before
  shipping, and an earlier healthy checkpoint read the same way is the alternative.
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room):
  the shipped checkpoint's evaluation read across its rooms' starts, not only the training window.

### M27. "More episodes" read the same episodes again: evaluation seeds run on from the seed given (Dec 5)

- **What happened:** `triforce.evaluate` seeds episode `i` with `seed + i` (its pool's jobs, every start state's
  episodes in one run of numbers), and the 1-heart probe (`lab.health.run_probe`) does the same. Stage78 read
  "200 more a room at seed 1" after a 100-a-room quick read at seed 0, for Gleeok (it3733, it2964, and 2.0.2.0's
  t61a-s1) and Ganon (it733: "300 episodes" from seed 0's 100 and seed 1's 200), and checked Aquamentus a2@it630 "on
  fresh seeds" at seed 1. Seed 1 replays seed 0's episodes shifted by one, so the second read was mostly the first
  one again: a2's came back identical, to the episode, which is how it was noticed. The comparisons between teachers
  stood (both sides played the same starts), but the sample sizes and the "fresh" confirmation did not.
- **Noticed:** Stage78, when a2@it630's seed-1 probe and read matched seed 0's exactly (Dec 5).
- **Cost:** none shipped on it: the Ganon read and a2's confirmation done again at seed 10000 (a2: probe 67/31/2 of
  100, 178 of 200 as before; Ganon it733 at 9x42 253 of 300 against 2.0.2.0's 289); Gleeok's to be read on fresh
  seeds with its continuation.
- **Fix:** a fresh read starts past the last episode any earlier read used: `--seed` at least the earlier seed plus
  its episode count (episodes a state × start states), e.g. 10000; the probe's `seed=` likewise.
- **Check:** [P8](training-preflight.md#p8-the-judgement-can-see-the-failure),
  [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room): a second
  read, or a confirmation of a checkpoint picked out of several, starts on episodes no earlier read played.

### M28. A teacher read only from the walk's states missed the row its door is entered on (Dec 7)

- **What happened:** `gen3-overworld/s1` passed its P11 read everywhere, 0x4c from E 100 of 100 from the walk's
  `d3first_0_4ce_0`, where Link enters on row Y $85. In gen3-teachers' whole routes (300 runs, seeds 1000-1299) the
  team's own ow-moblin leaves 0x4d W on row $75, and there the octorok teacher's first decision is MOVE E with
  certainty (log-prob ≈ 0), back out the door it came in: 147 of 300 runs ended at 0x4c on the bounce limit, the whole
  route's entry to Dungeon 9 at 21.3% against 2.0.2.0's teachers' 39.3% (paired −18.0 ± 3.7). On the seeds that got
  past it the route was level (64 of 153 against 64). 2.0.2.0's teachers left 0x4d on the walk's row. From the
  harvested arrivals the teacher left 41 of 50 times by the wrong exit (the walk's state: 50 of 50 right): on row $75
  Link stands on a tile the room's grid calls a wall (the E edge's trees), off the wavefront, so `obs.target` was
  blank (no direction, distance 1.0) where the walk's row gives W; the teacher had never started without a target.
- **Noticed:** Stage85, the stage-1 team's whole-route chain (Dec 7).
- **Cost:** the stage-1 team's first route measurement; a fix of the target for a tile off the wavefront, the route
  measured again, and an overworld continuation on the team's own arrivals (`harvested_from`) if still needed.
- **Fix:** a teacher's read covers the chain arrivals at its doors, not only the walk's states: where Link stands as
  he enters (the row or column along the door's edge), beside the hearts and bombs P1 already compares; a door where
  the arrivals stand elsewhere than the walk's state is read from arrivals (`eval-chain --from` with `--arrivals`, or an
  evaluation from harvested states) before the teacher ships.
- **Check:** [P1](training-preflight.md#p1-the-starts-look-like-the-arrivals) (by position),
  [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room).
- **Later (D9x86, Dec 7):** the same gap the other way round. `gen3-ganon/c2`, trained with half its resets from
  gen3-teachers' harvested 9x42 arrivals, read 89 of 100 from the walk's `d3first_9_42s_0` (11 deaths) against
  `gen3-ganon/s1-c1`'s 100 of 100, while from the 98 harvested arrivals (`eval-chain --from 9_42s_0 --arrivals
  261207-gen3t2`, 300 runs, seeds 1300-1599) it won 230 against 202 (+9.3 ± 3.5 paired; in-sample: c2 trained on those
  states) and in the team's Dungeon 9 chains +4.0 ± 2.2 and +6.0 ± 2.6. It shipped on the chains. A read from the walk's
  state alone can fail a teacher that plays the game's arrivals better, as it passed one that played them worse: read
  both, and judge by the arrivals.

### M29. A family override measured the team it was meant to replace: `fam@route` does not reach rooms past the sword (Dec 7)

- **What happened:** `gen3-patra/c1` (patra@d3first continued alone, D9x86) was measured in Dungeon 9's chains with
  the team `gen3-teachers+patra@d3first=gen3-patra/c1`. Every Level 9 room is past `d3first`'s `own_models_until`
  (the sword), where a room is played by `family@route:late` (docs/data-layout.md "Which slot plays a room"), and that
  slot was still `gen3-others/s1b`. The 600 runs (seeds 1300-1599, from 9_76s_0 and 0_6dc_0) were s1b's: identical to
  the paired baseline run for run (85/300 and 59/300, every room's visits, deaths and hits). A `+@GROUP=` override
  fills both slots (the wizzrobe and ganon arms were right); a family override fills only the slot it names.
- **Noticed:** D9x86, the arm's chains beside the baseline: no seed differed. Nothing else flagged it: the stats
  file's flags held only `seeds-nonstandard`. `network-no-decisions` did not fire: past `own_models_until` it expects
  each step's bare family (`patra`; the room records carry no slot, only the family), so the overridden
  `patra@d3first` was expected on no step of the chain's span and never looked at.
- **Cost:** one 300+300-run chain batch (about 30 minutes of a queue place) and nearly a wrong read of the arm (no
  gain from the continuation), set aside as `void-patra-*` and run again with both slots.
- **Fix:** an override of a family on `d3first` past the sword names `fam@route:late` as well
  (`+patra@d3first=RUN+patra@d3first:late=RUN`), or the family's group (`+@GROUP=RUN` fills both);
  `experiments/r42-d9/measure.sh` does. Read a chain's provenance models for the overridden slot *and* the slot that
  plays its rooms before reading the result.
- **Check:** eval-chain refuses an override that plays no step in the chain's scope while its sibling slot does (the
  lead's, Dec 7, to be built).

### M30. The heart price was rescaled by its mean, not checked room by room (Dec 9-12)

- **What happened:** the heart table refitted from 2.0.3.0's games (`heart_value.d3first.json`) priced a hit about 25
  times lower than before, because 2.0.3.0 survives far more from every step. The lead rescaled it so the mean heart
  was worth what it had been (#86, Dec 9: `potential: 57`, mean 1.52, `cap: 20` a step) and every priced task trained
  on it. Nobody looked at what a hit, a death or a way out then cost in each room. At both ends it taught the wrong
  thing:
  - where death is near, dying cost twice what giving up did: the rooms teacher stopped trying 4x02 W and 3x4c S (0
    of 100 each; the killing blow at 4x02 cost 20 against 2.0.3.0's 1.4);
  - in Dungeon 9's middle a fight cost more than it paid: Patra 1 at 9x16 (all hearts lost cost 41.8 against 6.1)
    stalled, its critic valuing a fight's start at −2.7 against gen3's +3.4; the others teacher won 21 of 109
    fights, its patra continuation 69 (gen3 107), and PPO traded wins for hearts;
  - where survival looks safe a hit cost almost nothing (0.06-0.7 a heart in 9x30 above 9.5 hearts against gen3's
    flat ~1.2), and the teachers took more hits at the same wins in Dungeon 8 and 7x1b (the exit check's proof,
    docs/lab.md) [inference: the price is the common factor; HeartScale's study tests it].
- **Noticed:** TrapRoom's read of the rooms teacher (Dec 9, the trap rooms); FablePPO and Patra16Cause on the
  student's 9x16 (Dec 12); TrapCause's 9x30 read and TeacherCheck (Dec 11-12).
- **Cost:** the trap-room arms and a relaunch of the held priced groups from gen49 (a quit charge and `cap: 1` on
  the 15 tasks); the patra teacher shipped stalling and arm P had to price 9x16 again at `potential: 20`; 9x16 still
  +5.47 s a visit in the landed model; the more-hits rooms carried into 2.0.4.0 (the main regression cause, 2.0.4.md
  "What was learned" 1).
- **Fix:** 2.0.5.0 fixes the scale for every task (HeartScale) and keeps arm P's 9x16 price; a changed price is read
  room by room against the last one before anything trains on it.
- **Check:** [P12](training-preflight.md#p12-a-changed-price-what-a-hit-a-death-and-each-way-out-cost-room-by-room).

### M31. A re-explored track taught a route into a trap, and its checks only asked whether it replayed (Dec 9-11)

- **What happened:** for gen12 the 50 tracks holding masked throws were explored again. The checks were the exact
  replay, the proof and the track probe: valid, finishing, no first stage refused. The new 9x04 track
  (`wizzrobe/d3first_9_04c_0`) climbed to the top row at X `$C0`, beside the third trap, and walked west with it
  charging from behind; gen11's had walked west along row `$6D` first, outside the trap's band. The backward
  curriculum trains the late, top-row states first. Both gen4 wizzrobe seeds took that route on 95-100% of 300 real
  arrivals (gen3 0%) and 1.11 and 0.99 trap hits a visit (gen3 0.07), while the hit head rated the move chosen 0.70
  dangerous.
- **Noticed:** the wizzrobe teacher's quick reads (Stage1Run2: more trap hits at 9x30 and 9x04 than gen3's), then
  TrapCause's read of the route against the tracks (Dec 11); the exit check flags it too (9x04 1.61 hits a visit
  against 0.37).
- **Cost:** the wizzrobe teachers (s1, s2, c1) trained the route; a trap arm (`gen4-wiztraps/t1`, #6168) and a 9x04
  room slot to replace it in the team; a new snapshot `261211-gen12t` (gen12 with gen11's 9x04 track).
- **Fix:** a re-explored track is compared with the track it replaces, by Link's path through the room and the hits
  on it, before it goes into a snapshot; a path that moved is a question for whoever rebuilt it.
- **Check:** [P6](training-preflight.md#p6-every-door-is-trained-and-every-track-can-be-finished) (a rebuilt track's
  path).

### M32. Teachers shipped on wins and hearts while playing worse, and the student copied them (Dec 10-12)

- **What happened:** 2.0.4.0's teachers passed P11's reads: wins, deaths and hearts lost by start, beside 2.0.3.0's
  teachers. Several played worse at the same wins, and the student, copied from them, played the same:
  - zol (`gen4-walkers/s1`) walked W 32 and E 32 past 3x7b's N door (47-48% of visits with four or more reversals
    against 0%), and its training log's 3x7b linger read 8.8 frames against 191 evaluated;
  - the darknut teacher's sword fight in the Olive Garden ran longer after the bombs (p50 1,133 frames against 832);
  - the wizzrobe teacher laid every 6x38 bomb as a 10th-kill try (13.9% of offers against 2.0.3.0's 5.5%) and left
    6x78's bomb drops on the floor;
  - more hits at the same wins in Dungeon 8 (darknut) and 7x1b (goriya), and patra's stalled 9x16 fight (M30).
- **Noticed:** the owner and the lead watching the student's package (Dec 12), ReviewSlow's trace of the slow rooms to
  the teachers; then TeacherCheck's exit check, which flagged every one of them on the teachers alone (`LOOK` in
  walkers 19 of 60 rooms, darknut 8 of 12, goriya 9 of 16, wizzrobe c1 7 of 13, patra 3 of 3).
- **Cost:** in u-s1's 1000 fresh games, against 2.0.3.0: the Olive Garden +8.46 s a visit (116.9 minutes), 3x7b +4.11
  (68.5), 4x32 +4.06 (59.3); PPO freed and fixed only goriya, the Wizzrobes, Ganon and Patra (arms G and P), so the
  held teachers' habits landed.
- **Fix:** `python -m triforce.lab.teacher_check NEW --base-records OLD` before a teacher ships (docs/lab.md "A
  teacher's exit check"); each `LOOK` explained and accepted, or fixed, on the record (the run plan's `exit-<group>`
  item).
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room)
  (the exit check's card).

---

2.0.6.0's stage 1 (Dec 19-22). Sources for M33-M40: `docs/retrospectives/2.0.6.0-ledger.md` and its history (the
commit of each correction is named), Stage1Run206's notes (`~/git/triforce-gen69/target/s1run206/NOTES.md`),
`decisions.md` of Dec 20-22, and the studies under `~/zelda/research/` (`heart-drops`, `waiting`, `spoil-why`).

### M33. A sweep's summary counted one run an arrival of the two or three it had played (Dec 20-21)

- **What happened:** the late-checkpoint sweeps played each of 2.0.5.0's arrivals two or three times (`EPS` 2 or 3),
  and stage 1's summary scripts (`arrivesum.py`, `sweepsum.py` in `s1run206/`) kept only a state's first episode, so
  every such sweep was read at one run an arrival while its row said two or three.
- **Noticed:** Stage1Run206c, Dec 21 (its notes say what was wrong, not what gave it away), after three teachers had
  been settled on those sweeps.
- **Cost:** the ledger's rows for Patra (99.92%, recounted 99.96%), Digdogger's continuation (98.00%, recounted
  98.37%; 5x24 E 94.7%, 95.6%; 7x1c W 99.3%, 99.6%) and Gleeok quoted a half or a third of the runs they named, and
  the checkpoints in them had been chosen on that share (Digdogger's it275 over it175 on 300 runs a door, not 900).
  The recount changed no pick (ledger commit `03cd5ab0`).
- **Fix:** both scripts count every episode and print each cell's deaths and runs.
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room)
  (a read's runs are counted from its records before its rate is quoted).

### M34. The exit check compared two teachers from unlike starts (Dec 22)

- **What happened:** the exit check plays the new teacher and the last one from the same states, seed and hearts, but
  each side's reset draws the rest from its own checkout's task. 2.0.5.0's darknut task drew a full bag for half of
  3x5b W's resets and exactly 4 or 8 bombs at 3x59 N; 2.0.6.0's draws the door's real arrival bombs (`chain_bombs`
  0.8). The check read 3x5b W at a p50 of 835 frames against 488 for the same play.
- **Noticed:** Stage1Run206c on darknut r2's proposal: split by whether Link had to pick up bombs, the two sides are
  within 25 frames at the median, and level from real arrivals. The ledger carried "cause open" for a commit.
- **Cost:** the exit check's 3x5b W and 3x59 N rows, two of the group's hard doors, could not be used for darknut's
  pick; it was made from arrivals alone.
- **Wider than first seen** (TeacherTools, Dec 22): the check also kept each side's own `bombs_share` (0.5 in
  2.0.5.0's tasks, 1.0 in 2.0.6.0's) with `chain_bombs` off, so the two generations started with different bombs in
  every room of every family. No exit-check difference between the generations in 2.0.6.0's ledger counts.
- **Fix:** `teacher_check` gives both sides one side's reset draws or refuses, and the card says whose (Dec 22,
  `python -m triforce.lab.teacher`, docs/lab.md "Judging a teacher").
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room)
  (the two sides' reset draws, door by door, before an exit check is read).

### M35. Teacher gains were quoted across engine and rule changes (Dec 21-22)

- **What happened:** every stage-1 read sets the new teacher on its own code beside 2.0.5.0's teacher and games on
  theirs. Between the two, the play code changed (the cave wait, the whirlwind's return, the dock facing, Ganon's
  opening) and so did a rule (a missed warp at 0x3f N or 0x55 N now ends the episode as a failure). The ledger
  quoted Ganon's 9x42 S "about 190 frames faster at p50" as the teacher's, and set the overworld's dock steps beside
  rates 2.0.5.0's teacher had earned under the older rule.
- **Noticed:** the lead, Dec 22, with Stage1Run206c's caveat ("each side plays its own code, arrivals too: no time
  gain at caves, docks, 9x42 S is the teacher's alone").
- **Cost:** two settled rows amended (ledger commit `8ddce597`): Ganon's gain "part or all of which may be the
  engine's Ganon opening [...] not separated", and at the docks 2.0.5.0's teacher "was counted under the older,
  looser rule, so its rate there reads high". How much of any time gain at a cave, a dock or 9x42 S is the teacher's
  was not measured. Both picks were made among one run's checkpoints, on one code, and stand.
- **Fix:** the rows say "each on its own code"; candidates of one generation are played on one checkout (P11, "More
  than one run of a teacher").
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room)
  (the play-code and rule changes between the two sides' commits, and the steps they touch).

### M36. A pick rule on deaths alone left out speed (Dec 22)

- **What happened:** the lead's rule for darknut's continuation `c1` against `r2-it001710` was written on one
  measure: take c1 only if it at least halves the deaths at 3x59 N on 3,000 fresh runs, the other doors held. The
  owner's order since Nov 23 is that at level rates the others decide, time among them.
- **Noticed:** the lead, after the read: 12 deaths against 14, not two standard errors, so the rule settled it1710,
  while c1 was 93 frames faster at 3x59 N's p50 (862 against 955).
- **Cost:** darknut stood settled on the slower checkpoint from about 08:40 to 11:30 (Stage1Run206c's notes), and a
  second confirmation was played (#9766, every door but 5x05 on fresh seeds, 14,400 runs a side: 99.81% and a summed
  p50 of 7,582 against 99.73% and 7,689) before the row was rewritten for c1.
- **Fix:** the rule was replaced before the second read: wins within noise or better, no door two standard errors
  worse, a lower summed p50, weapon bombs not clearly more spoiled.
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room)
  (a pick rule names every measure of the owner's order before the read).

### M37. The Olive Garden's room teacher was trained from scratch, alone (Dec 20-21)

- **What happened:** 5x05 became a room teacher of its own this generation, because in 2.0.5.0's darknut group it
  was still learning when the other 17 doors had settled. `gen7-darknut-5x05/5x05` trained it from scratch on the
  room alone (8 games, 4,096 steps an update). The group had learned Darknut fighting in its easier rooms and
  carried it into 5x05; alone the room never got it.
- **Noticed:** Stage1Run206b's probe and its analysis, Dec 21: 0.06 won from E after 1,700 fights against the group's
  0.78, 30-45% of the fights stalled (the group 7-11%), and a fall from 0.32 to 0 at it550-642.
- **Cost:** the run, stopped on Dec 21 past it642 of its 2,000 and kept as the record; the room's teacher could then
  only start when darknut r2 had finished, late on Dec 21 (`gen7-darknut-5x05/c1`, continued from it).
- **Fix:** a hard room's teacher continues its group's network, trained without the room (decisions 2026-12-20, the
  Dec 21 paragraph; the same for 7x1b next generation).
- **Check:** [P13](training-preflight.md#p13-a-room-teacher-where-the-rooms-play-was-learned-before).

### M38. A reference read at 300 runs was set against a candidate read at 1,500 (Dec 22)

- **What happened:** darknut r2-it1710 read 99.0% at 3x59 N with 13 deaths in 1,500 runs. The ledger set it beside
  2.0.5.0's teacher's 99.7% with no death, a 300-run read, and called the door short.
- **Noticed:** Stage1Run206c's fair bar (#9738: 2.0.5.0's teacher on the same arrivals at 1,500 runs): 99.3%, 9
  deaths. Level (ledger commit `76e0dbca`: "its 99.7% with no deaths was a 300-run draw").
- **Cost:** a continuation was ordered on the gap before the bar was read (c1: 300 iterations with half its starts at
  3x59 N, 59 minutes, its two sweeps and its confirmations). It shipped in the end for its time, not for the deaths
  it was ordered to cut (M36).
- **Fix:** the reference played again at the candidate's runs on the same arrivals before anything is ordered.
- **Check:** [P11](training-preflight.md#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room)
  (a difference between two reads of unlike size is first a difference in size).

### M39. A reward change went to two retrains before anyone counted the steps it changes (Dec 20-22)

- **What happened:** 2.0.6.0's first teacher (`gen7-goriya/r1`) spoiled no fewer weapon bombs than 2.0.5.0's (35%
  against 33% of real arrivals). The cause was read from scripted play that swung as early as a spoil was possible:
  the spoiling swing went uncharged on its own step while its target still walked into the blast box. The charge was
  moved (`6d8a23b0`), checked for its totals over a bomb's life (unchanged in 230 of 230 plays), a second frozen
  worktree was cut (gen70), and goriya and walkers were trained again on it (r2). The teachers' own play was not
  replayed through both codes until Dec 22, and no training has shown that a network learns from the charge.
- **Noticed:** the r2 reads: goriya 34% of weapon bombs spoiled against r1's 35% (73 weapon bombs in 5,392
  arrivals), walkers 25% against r1's 19%. Then SpoilWhy's replay of both walkers runs' arrivals through both codes
  (Dec 22): under the old code walkers r1 was already charged on the swing step for 147 of its 182 spoiled weapon
  bombs; the first charged step is the same on both codes for 169 of r1's 182 and 260 of r2's 290; the charge is paid
  about 4 times in a 14,742-step iteration. "r1 against r2 cannot say whether the charge works: one run a code, and
  nearly the same charge in both."
- **Cost:** two teacher retrains (goriya r2 579 minutes, walkers r2 494) and a frozen worktree, for a change that
  moved the first charged step of 13 of walkers r1's 182 spoiled weapon bombs and 30 of r2's 290; the generation
  still has no measure of whether the charge teaches anything.
- **Fix:** none yet. SpoilWhy's proposal for the next generation: stop the swing with the existing spoil check
  instead of pricing it, and report the reward's own "spoiled" apart from a target the sword killed first.
- **Check:** [P12](training-preflight.md#p12-a-changed-price-what-a-hit-a-death-and-each-way-out-cost-room-by-room)
  (a changed reward term: the steps it changes in the last teacher's own play, before a retrain is ordered for it).

### M40. The demonstrations' fastest tenth held no hurt pickup and no fight where arrivals mostly cross (Dec 18-21)

- **What happened:** the mined demonstrations take 150 visits a door from the fastest 10% of its qualifying visits
  once that pool holds 150. With 2.0.5.0's 5,000 games most doors reached it (2.0.4.0's 1,000 games had left 7x1c W,
  5x24 E and 7x2a W at "all"). A hurt visit that takes a heart is slower than one with no drop, and a fight is slower
  than a crossing, so `261219-gen14` holds no hurt pickup at 7x1c W, 5x24 E and 1x35 S (the demonstrations before
  it: 55, 17 and 3) and no fight row at Patra's 9x16 W (before: 4,725), where 201 of 300 arrivals cross.
- **Noticed:** HeartDrops and Waiting (Dec 21), from the settled teachers: Digdogger's and Aquamentus's take 17-44%
  of the heart drops in those rooms against 2.0.5.0's teachers' 70-91%, and Patra's fight at 9x16 W stands and waits
  (a p50 of 521 and 602 frames at full and half hearts against 428 and 453).
- **Cost:** carried into 2.0.6.0 (the owner, Dec 22: "This is fine"): by the route's heart table about 0.1-0.3 points
  of whole-game survival, and 100-150 frames at 9x16 W's fight in the route states.
- **Fix:** the sampler takes each door's strata apart (the route's objective was to fight in the room or to cross
  it; Link hurt with a heart or a fairy in reach, or not), the fastest of each, as all the door's arrivals split
  (`visit_index.sample_step`, Dec 22). The share is the situation's, not what the games did in it (the lead: "sharing
  by what 2.0.5.0's games did would pass on the habit we are trying to fix"). Dry run on 2.0.5.0's index, nothing
  rendered: 9x16 W's 150 visits hold 47 fights where they held none, and 1x35 S, 5x24 E and 7x1c W hold 37, 28 and
  18 hurt pickups where they held none; the 166 doors of one stratum sample the same visits as before. Not fixed by
  it: 19 strata hold fewer qualifying visits than their share and are taken whole, marked **short** (7x1c W: 54% of
  arrivals are hurt with a drop in reach and 18 such visits qualify; 5x24 E: 28.5% and 28). A sampler cannot show
  what the games did not play.
- **Check:** [P2](training-preflight.md#p2-every-input-is-of-this-code-this-walk-and-this-route) (a new
  demonstration snapshot beside the last one, door by door: fight rows, hurt pickups and the strata marked short).

### M41. An unbounded reward term trained three generations of the 7x0d teacher unseen (Dec 4-22)

- **What happened:** 2.0.3.0's walking potential paid nothing while Link had no potential (no target he could walk
  to) and settled the stretch on the next defined step as γ^(f/8) · Φ(now) − γ^(−gap/8) · Φ(last): the held potential
  with the stretch's compound interest, × 12 after 2,000 frames, × 1.2e9 after 16,622, outside the step's clamp, and
  `ppo.py` clips no reward. Exact as a discounted sum; as a number, unbounded. In 7x0d the hands can stay out of
  reach for minutes: `gen7-wallmaster-7x0d/7x0d` has a mean `reward/reward-pbrs-movement` of 2.1e12, a
  `charts/return_mean` of 2e11 and a `losses/value_loss` of 4e24 in iteration 847, and 14 of its 1,500 iterations
  with a value loss over 1,000 (289, 357, 367, 423, 497, 575, 588, 847, 1010, 1017, 1190, 1242, 1326, 1494);
  `gen5-wallmaster-7x0d/7x0d` 8 (to 1.1e19); gen4's three wallmaster runs 5, 1 and 1 (to 1.9e7). Every overworld
  teacher has it in its first iterations (`gen7-overworld/r2` 5 and 6, `r1` five of its first 15 to 2.4e6,
  `gen6-overworld/r1` five of its first 10, `gen5-overworld/r1` six of its first 12, `gen4-overworld/s1` 5 and 10
  to 2.8e8, `gen3-overworld/s1` 8, 14, 15 and 19 to 3.1e10), and `gen3-others/s1`, `s1b` and `gen3-walkers/s1` have
  one such iteration each. No PPO arm of 2.0.5.0 shows it.
- **Noticed:** RewardHunt's table of every term over twenty of 2.0.5.0's whole games (Dec 22): one term summed to
  +293,038,424, all but 6,840 of it one SWORD step at 7x0d (`route-po-fresh/00004441-win`, frame 108297: 16,622
  frames with two hands alive and no walk to either). Then the lead read the teachers' `metrics.jsonl`, where it had
  been since 2.0.3.0's first teachers: nobody reads a teacher's value loss or its reward terms' size, and the health
  check reads success, tails and after-kill times.
- **Cost:** not measured. The value head of the 7x0d teacher met targets up to 1e12 in 14 updates of 1,500, three
  generations running (gen4, gen5, gen7); 2.0.5.0's PPO arms show no such iteration. 2.0.6.0's 7x0d teacher (it1300)
  was picked on its play and stays; the same teacher on the fixed reward next generation, beside it, is the
  measurement.
- **Fix:** PbrsFix (2.0.6.0): the last potential is held through the stretch, so every step pays a plain potential
  difference and none is larger than a potential (`docs/architecture.md` "PBRS"); `rewards::STEP_REWARD_BOUND` (100)
  refuses a larger step reward in debug builds and the Rust suite; the trainer charts `charts/reward_abs_max` (and
  `family/<key>/reward_abs_max`) every iteration.
- **Check:** [P14](training-preflight.md#p14-no-step-is-paid-more-than-a-real-step-can-be) (the largest step
  reward and the value loss of every iteration, read when the run starts and before it ships).
