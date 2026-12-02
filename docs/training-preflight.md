# Training preflight

Read before every training stage: a stage-1 teacher or its continuation, each step of stage 2 (record, imitation,
correction), a PPO arm, and a landing measurement. Each item is a place we stubbed our toe
([training-mistakes.md](training-mistakes.md), the ledger): what to check, how (the command), the reference tables
from earlier runs to compare against, and the mistakes behind it.

**This is not a recipe.** Nothing here says what value to train with. Where your run differs from the reference
tables, know why: a difference you chose for a cause is fine; the ones this checklist exists for are the differences
nobody chose (a setting inherited from an old file, a helper kept after its reason left, data made on another walk).
A "look" note from a script is a question, not a verdict.

**Keeping it.** A new mistake goes into the ledger the day it is found; when a check would have caught it, add or
sharpen the item here and link the two. Regenerate the reference tables when a version lands (the commands are under
each table).

## Which items, which stage

| stage | items |
|---|---|
| Stage-1 teacher, continuation | [P1](#p1-the-starts-look-like-the-arrivals), [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route), [P3](#p3-the-settings-the-task-files-carry), [P4](#p4-a-frozen-worktree-at-a-green-commit), [P5](#p5-every-door-and-family-gets-its-episodes), [P6](#p6-every-door-is-trained-and-every-track-can-be-finished), [P9](#p9-the-job-started-and-is-still-alive) |
| Shipping a teacher | [P11](#p11-a-teacher-ships-healthy-and-level-with-the-last-one-room-by-room), [P8](#p8-the-judgement-can-see-the-failure) |
| Stage 2 (record, imitation, correction) | [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route) (the teachers' and the harvest's data), [P3](#p3-the-settings-the-task-files-carry) (the student's inputs), [P4](#p4-a-frozen-worktree-at-a-green-commit), [P9](#p9-the-job-started-and-is-still-alive), [P11](#p11-a-teacher-ships-healthy-and-level-with-the-last-one-room-by-room) (every teacher going in) |
| PPO arm | [P1](#p1-the-starts-look-like-the-arrivals), [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route), [P3](#p3-the-settings-the-task-files-carry), [P4](#p4-a-frozen-worktree-at-a-green-commit), [P5](#p5-every-door-and-family-gets-its-episodes), [P7](#p7-a-ppo-arm-trains-each-key-where-it-plays-and-holds-what-it-should), [P8](#p8-the-judgement-can-see-the-failure), [P9](#p9-the-job-started-and-is-still-alive) |
| Landing measurement | [P8](#p8-the-judgement-can-see-the-failure), [P9](#p9-the-job-started-and-is-still-alive), [P10](#p10-the-baseline-and-the-team-play-what-you-think) |

## The scripts

Three read-only scripts under `scripts/`. Run them inside the worktree that trains (its venv, its code, its task
files) through the queue; a checkout without them runs another checkout's copy the same way
(`.venv/bin/python /path/to/triforce-X/scripts/NAME.py`), since they read only.

- `scripts/training_starts.py report`: per start door of a task, the hearts the reset draws (exactly, from the task's
  `ram_randomization` and the state's containers), the bombs, the kills `room_kills` stages, the share of the
  family's episodes the door got; beside what chain runs brought to the same door (hearts, bombs, monsters alive,
  hearts lost a visit). A "Look here" list names the rows to ask about.
- `scripts/training_inputs.py`: per run or checkout, the code, the network, clips, the start states' walk, curriculum
  tracks and declared untracked doors, harvested states, demonstrations, the `chain_hp` table's age, the health of
  the run and of every teacher it held, and the keys it rehearsed (with those an ancestor arm had freed).
- `scripts/track_probe.py`: every stage of every curriculum track played as the curriculum starts it, with the
  track's own actions; lists the stages the task's judge refuses whatever Link does.

The generated reference tables are in [`docs/preflight/`](preflight/): `starts.md`, `inputs.md`, `tracks.md`,
`tracks-gen26-caves.md`.

---

## P1. The starts look like the arrivals

**Check.** For every start door of the task: the hearts, bombs and monsters a training reset holds, against what the
route brings there in chain runs. Look hardest at the doors where runs end. A start holding something the route never
brings (Goriyas already dead, 2 hearts as the floor where a third of arrivals have 1, a spawn layout no play reaches)
trains a fight Link won't meet, and leaves out the one he will.

**How.**

```
cd ~/git/triforce-<the worktree that trains>
triforce job run --express --agent A --task T --subtask starts --desc "starts vs arrivals" --timeout 30m -- \
  .venv/bin/python scripts/training_starts.py report --preset 2.0.2.0 --train new=tree:. \
  [--family KEY ...] [--arrivals mine=PATH/*.jsonl] --out target/preflight/starts.md
```

`--preset 2.0.2.0` puts 2.0.2.0's teachers' draws and their step-1 chains beside your task files (`new=tree:.`); add
`--preset 2.0.1.0` for the generation before. For a PPO arm, whose resets are partly the student's own arrivals, add
the harvest's chain files (`--arrivals own=.../harvest-*.jsonl`): those are what its harvested starts hold. For
anything a reset writes that the script does not show (the drop cycle, the spawn layout, a counter), read it at the
reset beside a chain's arrival at that door before training (M6: `$524`).

**Reference.** [`docs/preflight/starts.md`](preflight/starts.md): every door of every 2.0.1.0 and 2.0.2.0 teacher
against its own team's step-1 chains (300 runs a scope, 19 scopes, seeds 1000-1299). The hard rooms:

| door (task) | source | starts (curriculum) / arrivals | ♥max | ≤1♥ | ≤2♥ | full | mean♥ | ♥ lost a visit | kills staged / alive on entry |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4_13w (boss-gleeok) | train 2.0.1.0 | 53% (4%) | 4 | 0% | 12% | 50% | 3.4 | | |
| | train 2.0.2.0 | 53% (1%) | 4 | 0% | 12% | 50% | 3.4 | | |
| | chains 2.0.1.0 | 799 | 4 | 9% | 29% | 28% | 2.8 | 0.44 | 2 alive |
| | chains 2.0.2.0 | 721 | 4 | 25% | 59% | 11% | 2.1 | 0.67 | 2 alive |
| 3_4dw (boss-manhandla) | train 2.0.1.0 | 57% (11%) | 3 | 20% | 40% | 50% | 2.2 | | |
| | train 2.0.2.0 | 58% (8%) | 3 | 20% | 40% | 50% | 2.2 | | |
| | chains 2.0.1.0 | 847 | 3 | 14% | 51% | 37% | 2.2 | 0.44 | |
| | chains 2.0.2.0 | 862 | 3 | 13% | 39% | 50% | 2.4 | 0.81 | |
| 7_1cw (boss-digdogger) | train 2.0.1.0 | 39% (16%) | 9 | 2% | 10% | 44% | 6.6 | | |
| | train 2.0.2.0 | 40% (1%) | 9 | 2% | 11% | 42% | 6.5 | | |
| | chains 2.0.1.0 | 716 | 9 | 1% | 4% | 26% | 6.5 | 1.23 | |
| | chains 2.0.2.0 | 601 | 9 | 1% | 5% | 22% | 6.2 | 1.98 | |
| 7_1bw (goriya) | train 2.0.1.0 | 6% (12%) | 9 | 0% | 7% | 50% | 7.0 | | 1-5 in 50% |
| | train 2.0.2.0 | 7% (12%) | 9 | 0% | 7% | 50% | 7.0 | | 1-5 in 50% |
| | chains 2.0.1.0 | 761 | 9 | 1% | 4% | 7% | 6.2 | 0.73 | 6 alive (3-6) |
| | chains 2.0.2.0 | 681 | 9 | 1% | 3% | 9% | 6.4 | 1.34 | 6 alive (0-6) |
| 4_32w (like-like, the Breakfast Room) | train 2.0.1.0 | 16% (5%) | 4 | 19% | 38% | 33% | 2.7 | | |
| | train 2.0.2.0 | 19% (1%) | 4 | 19% | 39% | 32% | 2.6 | | |
| | chains 2.0.1.0 | 842 | 4 | 0% | 5% | 54% | 3.6 | 0.40 | 4 alive |
| | chains 2.0.2.0 | 799 | 4 | 1% | 9% | 45% | 3.4 | 0.98 | 4 alive |
| 1_35s (boss-aquamentus) | train 2.0.1.0 | 53% (3%) | 5 | 15% | 38% | 13% | 2.8 | | |
| | train 2.0.2.0 | 57% (2%) | 5 | 15% | 38% | 13% | 2.8 | | |
| | chains 2.0.1.0 | 777 | 5 | 0% | 3% | 35% | 4.1 | 0.02 | |
| | chains 2.0.2.0 | 711 | 5 | 1% | 5% | 47% | 4.2 | 0.09 | |
| 9_42s (ganon) | train 2.0.1.0 | 59% (0%) | 15 | 6% | 14% | 25% | 8.4 | | |
| | train 2.0.2.0 | 60% (2%) | 15 | 5% | 14% | 25% | 8.5 | | |
| | chains 2.0.1.0 | 426 | 15 | 13% | 31% | 0% | 4.0 | 0.82 | |
| | chains 2.0.2.0 | 502 | 15 | 9% | 21% | 0% | 4.7 | 1.10 | |

How to read it: Gleeok's floor was 2 hearts in both versions (`hp: [0.5, max]` at 4 containers), and 2.0.2.0's
chains brought a quarter of arrivals in at 1 heart or less (M18). 7x1b staged kills on half its resets in both while
the route meets all six Goriyas (M21). Most of these doors train on more full-health starts than arrive (the
`full_hp` share keeps the sword beam in practice, `triforce/chain_hp.py`); Aquamentus, drawing from the `chain_hp`
table on every seed start, on fewer. The question each time is whether the low end and the room's state are covered.

**Where r41-int's task files still differ from 2.0.2.0's arrivals (Dec 2,** `training_starts.py report --preset
2.0.2.0 --train r41-int=tree:.`**):** Gleeok's 4_13w (59% of arrivals at 2 hearts or less, the new draw 43%:
Teach61's floor of 0.15 covers the low end now); Dungeon 4's rooms before Gleeok (4_01s, 4_11s, 4_02w, 4_21s, 4_31e,
4_60cave: 47-57% of 2.0.2.0's arrivals at 2 hearts or less against draws of 29-36%; 2.0.2.0's walkers lost those
hearts upstream, M20); and the doors that stage `room_kills` where the chains meet every monster alive in 96-100% of
arrivals: goriya 7_49s, 7_1aw, 7_1ac; darknut 5_05e, 5_64e, 5_64c, 8_3es, 8_5es; wizzrobe 6_38s, 6_3aw, 9_05e,
9_10s; like-like 9_14c; wallmaster 7_0dw. Those were put there on purpose in rounds 24-29, as easier starts for rooms
the explorer or a young network could not clear (the comments in each family's bare yaml); 7x1b was one of them.
Whether each still earns its place against a route that always meets the room full is the question the 7x1b fix
asked.

Regenerate: `training_starts.py report --preset 2.0.1.0 --preset 2.0.2.0 --out docs/preflight/starts.md` (from a
2.0.2.0-era worktree, r41-int; about two minutes).

**Behind it:** [M2](training-mistakes.md#m2-harvested-states-from-another-route-or-an-old-route-order-nov-22-nov-24),
[M6](training-mistakes.md#m6-every-reset-drew-a-spawn-layout-the-route-never-brings-nov-25),
[M18](training-mistakes.md#m18-gleeok-trained-above-the-hearts-the-chains-bring-and-its-evaluation-started-where-it-trained-nov-30-dec-1),
[M21](training-mistakes.md#m21-goriya-trained-7x1b-with-goriyas-already-dead-dec-1-2).

## P2. Every input is of this code, this walk and this route

**Check.** Every file the run reads was made on today's code, schema, route order and walk: the start states, the
curriculum tracks, harvested states (and the namespace they come from), demonstrations, the rehearsal cache, the
`chain_hp` profile. A track or a demo is tied to what it was made on by name only; nothing fails when it is stale.

**How.**

- `training_inputs.py --tree . --out target/preflight/inputs.md` (a queued job): every task's start states from one
  walk (one date), the curriculum folder it reads, `harvested_fraction` and its snapshot, the `chain_hp` table's date.
  Compare with the reference below; a second walk date, or a snapshot older than the last walk, is a question.
- `python scripts/experiments/r40_route.py check` (a job): every `d3first` state against the route's ledger (keys,
  items, containers, taken flags): no mismatch.
- `python scripts/experiments/r40_tracks.py audit --trajectories DIR --out FILE.json`, then `table FILE.json
  --summary` (a job): every track's first state against today's reset of its seed state: no `stale`, no `no-state`.
- `python -m triforce.harvest_audit audit --snapshot NAME --out FILE.json` whenever any start is harvested
  (`harvested_fraction` above 0, a PPO arm's own arrivals): exit 0.
- Demonstrations: `lab.train` refuses a demo file whose `action_schema` differs or is missing, and `check_demos` one
  whose observation does not match the network: read the refusal, don't work around it.
- Stage 2: the record's sources (no `entries` from a harvest of an older walk), the student's `--arch-config` from
  `groups.yaml`'s `network:` (not copied from the last generation's command), the cache's teachers (`check_cache`).

**Reference.** [`docs/preflight/inputs.md`](preflight/inputs.md) "Tasks":

| input | 2.0.1.0's fourteen teachers | 2.0.2.0's fourteen teachers |
|---|---|---|
| start states' walk | 261125 for every door (Ganon's 9_32s from the r29 Ganon rule) | 261129 for every door (9_32s from walk58's Ganon rule) |
| harvested starts | `harvested_fraction` 0.0 everywhere (snapshot 261124-gen2 on disk, not drawn) | the same |
| curriculum off | stalfos-keese-gel, ow-tektite, ow-octorok, boss-gohma, ganon | stalfos-keese-gel, ow-tektite, ow-octorok |
| declared untracked doors | boss-manhandla 1, ow-boulder 3 | ow-boulder 3 |
| demonstrations | darknut: `261125-gen4` | darknut: `261129-gen5` (r46, action schema 4, observation 11) |
| `chain_hp.d3first.json` (aquamentus, digdogger, wallmaster at 1.0; ganon, like-like, vire, wizzrobe, patra at 0.5) | 2026-11-20 `a711de21` | the same table: 37 chains of Nov 20, the route's first order (before 2.0.0.5's reorder, Nov 22) and the walk before 261125 |
| 2.0.1.x's PPO arms | own arrivals at 0.67 of resets, the arm's own harvest; walk 261125 | (not yet run) |

Every row of each version is one walk and one snapshot: a second walk date or an older snapshot in your report is
the question to ask.

Regenerate: `training_inputs.py --preset 2.0.1.0 --preset 2.0.2.0 --preset 2.0.1.x-arms --out
docs/preflight/inputs.md` (from r41-int or later; about three minutes).

**Behind it:** [M2](training-mistakes.md#m2-harvested-states-from-another-route-or-an-old-route-order-nov-22-nov-24),
[M3](training-mistakes.md#m3-data-built-on-an-old-walk-or-an-old-schema-nov-23-29).

## P3. The settings the task files carry

**Check.** Every setting the task files and the group carry, resolved, against the previous generation's run of the
same teacher: clips (`enabled`, `off_share`), the network (`arch`, `hidden_dim`, `tokens`), `harvested_fraction`,
`fresh_rooms`, items, endings, `max_steps`, the curriculum switch. A task file inherits from its family's yaml and
`_generation.yaml`; a value nobody looked at can sit in a base file for rounds.

**How.**

- `training_inputs.py --tree .` (clips and curriculum by task), and the task's resolved config:
  `python -c "from triforce.specialist import load_specialist; import json; print(json.dumps(load_specialist('specialists/d3first/FAMILY.yaml').to_dict(), indent=1))"`.
- At launch, `lab.train ... --same-recipe-as <the previous generation's run of this teacher> --except <the keys you
  mean to change>`: it refuses before the first iteration and lists every other difference. Across generations
  `code` and `data` differ by design; name them knowingly, and read P2 for the data.
- After the first iteration: `triforce manifest diff <previous run> <new run>`, read in full.

**Reference.** [`docs/preflight/inputs.md`](preflight/inputs.md): every 2.0.1.0 and 2.0.2.0 teacher trained with clips
on and `off_share 0`, but `equipment-room@d3first` (off: the owner's Nov 25 exception); the network `hitnet 768`
(2.0.1.0: tokens `type/features/rel/threat/chase`, `shooter` from the later teachers; 2.0.2.0:
`type/features/rel/threat/chase/shooter/wizzrobe`, `groups.yaml`'s `network:`).

**Behind it:** [M4](training-mistakes.md#m4-clips-off-in-five-task-files-and-the-network-width-left-at-the-codes-default-nov-24).

## P4. A frozen worktree at a green commit

**Check.** The run starts from a frozen worktree cut at a reviewed commit whose suites passed, with the data it reads
settled; nobody edits, merges or rebuilds it while a job runs from it; every edit lands in its author's own worktree.

**How.**

- `triforce job test python rust check --build --agent A --task T` on the commit; read its exit status directly
  (`...; echo $?`), never through `grep` or a pipe; compare its skip count with the last green run (a CUDA case
  skipped or out of memory because the GPU was full has not run: rerun it when the GPU is free, `nvidia-smi`).
- `triforce job setup genN --from <commit>`; train from `~/git/triforce-genN`. A data table, state set or snapshot
  still to be merged waits, or the run waits for it.
- After any agent's work: `git -C ~/git/triforce status --short` shows nothing new (main is the owner's).

**Reference.** None: a process check.

**Behind it:** [M7](training-mistakes.md#m7-a-teacher-started-before-the-data-it-reads-was-settled-a-checkout-edited-while-its-suite-ran-nov-26-28),
[M11](training-mistakes.md#m11-suite-runs-whose-failure-did-not-stop-anything-nov-27-29),
[M16](training-mistakes.md#m16-agents-edited-the-main-checkout-nov-28-29).

## P5. Every door and family gets its episodes

**Check.** In a group, every family and every hard door inside one gets episodes enough to learn it, and no
curriculum track eats a family's episodes without moving. Before the run, from the last run of the same group (the
share of starts each door got); during it, from the run's own metrics.

**How.**

- Before: the "starts" column of `training_starts.py` for the previous run of the group (the share of the family's
  episodes at each door, curriculum share in brackets). A hard room at a small share, or a curriculum share near the
  task's `curriculum.fraction` at one door, is a question.
- During, at about iteration 100-300, then at every report: `python -m triforce.lab.health RUN` (r41-int and later):
  its rows flag a family under 0.15 × the run's median episodes an iteration, a curriculum track under 5% success, a
  start point that never moves. Per door: `family/<key>/room/<door>/episodes` and `.../curriculum_episodes` in the
  run's `metrics.jsonl`.

**Reference.** The "starts" column of [`docs/preflight/starts.md`](preflight/starts.md) for every door; for the group
runs, the lowest family's episodes an iteration against the floor in `lab.health`'s report (2.0.2.0's
`gen2-overworld/s1b`: ow-boulder 48-57 against 16-19; `gen1-overworld/s1r2-c2`, 2.0.1.0's shipped continuation:
ow-start and ow-zora 5.2-5.9 against 20.4-20.7 from it250, flagged).

**Behind it:** [M5](training-mistakes.md#m5-a-hard-room-starved-inside-a-group-nov-24-26),
[M19](training-mistakes.md#m19-curriculum-tracks-that-could-never-succeed-starved-two-families-and-the-health-check-skipped-them-nov-30-dec-1).

## P6. Every door is trained, and every track can be finished

**Check.** Every walked door of the route is some task's start; every door's curriculum is there (or its absence is
declared for a reason someone checked against the last generation's tracks); every stage of every track can be
finished under the task's own judge.

**How.**

- `tests/test_inputs.py::test_every_walked_door_is_a_seed_of_its_steps_task` (in the python suite).
- `training_inputs.py --tree .`: the untracked count by task; any declared door's reason against the previous
  generation's tracks for it.
- `scripts/track_probe.py` (a job, about ten minutes for every task):

```
triforce job run --agent A --task T --subtask tracks --desc "track probe" --timeout 60m -- \
  .venv/bin/python scripts/track_probe.py [--family KEY ...] --out target/preflight/tracks.md
```

  A **refused** stage (every seed ended another way than the task's success) is a dead track: the curriculum starts
  there and never moves. **Inconclusive** stages are replays the reset's random monsters broke; many in one track are
  worth a look.
- `python scripts/experiments/r40_tracks.py proof --trajectories DIR`: every task loads its curriculum as training does.

**Reference.**

| probe (3 seeds a stage) | tracks | stages | finished | refused | refused at a track's first stage |
|---|---:|---:|---:|---:|---|
| gen26 (2.0.2.0's first code, before the cave fix): ow-start, ow-zora ([`tracks-gen26-caves.md`](preflight/tracks-gen26-caves.md)) | 37 | 245 | 182 | 10 | **`0_2fcave` and `0_47cave`, points 5-8 of 9: exit-wrong on every seed** (the two dead tracks of M19) |
| r41-int (Dec 2), every `d3first` task's 389 tracks ([`tracks.md`](preflight/tracks.md)) | 389 | 3,128 | 1,666 | 6 | none |

The refused stages in the middle of a track (r41-int: darknut `3_5bs~fighter100000~c8` point 4, ow-boulder `0_17s`
point 19, ow-zora `0_2dw` point 4 and `0_4fs` point 52, wizzrobe `9_10s~rule1004` point 245 and `9_30e~rule1002`
point 13) moved in training (today's health check flags no track in 2.0.2.0's runs of these tasks, P11's table): a
replay the reset's random numbers knocked off its line, not a judge. A refused **first** stage is the alarm: the
curriculum starts there and never moves.
Inconclusive stages (1,456 on r41-int) are fights the replay lost or died in; the curriculum's own success rows in
training read them (P5).

Regenerate: `track_probe.py --seeds 3 --out docs/preflight/tracks.md` (from r41-int; five minutes), and
`track_probe.py --family ow-start@d3first ow-zora@d3first --seeds 3 --out docs/preflight/tracks-gen26-caves.md` from
`~/git/triforce-gen26`.

**Behind it:** [M8](training-mistakes.md#m8-doors-with-no-curriculum-and-walked-doors-that-were-no-tasks-start-nov-26),
[M19](training-mistakes.md#m19-curriculum-tracks-that-could-never-succeed-starved-two-families-and-the-health-check-skipped-them-nov-30-dec-1).

## P7. A PPO arm trains each key where it plays, and holds what it should

**Check.** Every `--families` key trains on every room it plays on the route, not one dungeon's; the teachers it is
held to are healthy; the keys it rehearses are exactly the ones meant: never a key an earlier arm freed and improved,
never a key whose teacher (or cache labels) collapsed.

**How.**

- The `--families` and `--teacher` lists from `triforce-ppo53/target/p53/ppo_tasks_levels.py` (round41.md "The PPO
  stage"): every key with every room it plays.
- `--rehearse-keys` named explicitly (the default rehearses every cache key outside `--families`); list them against
  the free families of every arm in the `--load` chain. `training_inputs.py --run NAME/RUN` prints, for a run, the
  keys it rehearsed and those an ancestor had freed.
- `lab.train` prints each teacher's health and refuses a flagged one, and `check_cache` the cache's (r41-int and
  later); read the lines, never pass `--allow-unhealthy-teacher` without the lead.

**Reference.** [`docs/preflight/inputs.md`](preflight/inputs.md) "2.0.1.x arms":

| run (arm) | `--families` | rehearsal (`--rehearse-keys`) | teachers held at weight 1 |
|---|---|---|---|
| `gen1-one/ppo-aqua-a9-lr3` (a1) | boss-aquamentus | the default: 33 keys, **4 an ancestor freed (boss-manhandla, ganon, patra, wizzrobe)** | aquamentus it675: healthy |
| `gen1-one/ppo-d9-a8-free3` (arm 9, 2.0.1.2) | 9 keys, 4 free (weight 0) | the default: 25 keys, none freed before | all healthy (ganon it733, flagged, at weight 0) |
| `gen1-one/ppo-d67-a9-free`, `-dighold` | 16 keys, 6 and 5 free | the default: 18 keys | **boss-aquamentus s1r it733: FLAGGED** |
| `gen1-one/ppo-d7-a9-noaq-s1/s2` (arm 13) | 9 keys, 5 free | the default: 25 keys | all healthy (ganon it720) |
| `gen1-one/ppo-d7-a9-hold-s1b/s2` (arm 14) | 9 keys, 4 free | the default: 25 keys, none freed before | all healthy (ganon it720) |

Arms 9-14 also rehearsed cache2, whose boss-aquamentus and ganon labels came from the collapsed checkpoints (M14);
the script cannot see a cache's labelling teachers, `check_cache` can (r41-int).

**Behind it:** [M12](training-mistakes.md#m12-ppo-keys-trained-on-one-dungeons-starts-but-played-in-others-nov-27-28),
[M14](training-mistakes.md#m14-teachers-shipped-from-a-collapsed-final-checkpoint-then-held-and-rehearsed-nov-27-28),
[M15](training-mistakes.md#m15-rehearsal-pulled-freed-keys-back-to-their-teachers-nov-28).

## P8. The judgement can see the failure

**Check.** Whatever decides (a teacher's evaluation, an arm's screen, a landing) can see the failure you are guarding
against. Training success and a single-room evaluation drawn from the training starts see only what training sees;
the bench's tiers start each room at full health from fixed states.

**How.**

- A boss or hard-room teacher: evaluate from the hearts the chains bring too (the chain rows of P1's report: run the
  evaluation at those hearts, or from the step-1 harvest's arrivals), and break the result down by hearts on arrival.
- Arms: paired chains (seeds 0-299 or 1000-1299) on every scope their keys play, never training success or the tiers
  alone.
- Read hearts lost a visit and time in the room beside success (the "♥ lost" column of P1's report, the chains'
  `linger`).

**Reference.** The chains' rows of [`docs/preflight/starts.md`](preflight/starts.md) ("♥ lost", hearts on arrival)
for every door, for both versions' teachers.

**Behind it:** [M13](training-mistakes.md#m13-arms-and-teachers-judged-by-measures-that-start-where-training-starts-nov-22-28),
[M18](training-mistakes.md#m18-gleeok-trained-above-the-hearts-the-chains-bring-and-its-evaluation-started-where-it-trained-nov-30-dec-1).

## P9. The job started and is still alive

**Check.** A queued job started (a refused one says so only in its log), is still alive (a dead wrapper is a row in
the history, not a message), and keeps the cores it asked for busy.

**How.**

- Read a detached job's log the moment it starts (`triforce job wait UNIT`, or
  `~/.local/state/triforce/detached/<unit>.log`).
- At every report: `triforce job history --since 12h --agent A`: no `dead`, `failed` or `timeout` you have not
  reported.
- A minute in: `uptime` and `top -H -p PID`: busy threads near what the job asked for (`--parallel`). The explorer
  spreads its threads over the states of one call: give it many states a call, not one.

**Reference.** None: a process check.

**Behind it:** [M10](training-mistakes.md#m10-a-job-refused-or-dead-and-nobody-read-it-nov-27-nov-30-dec-1),
[M17](training-mistakes.md#m17-explorer-jobs-that-used-one-core-each-nov-29).

## P10. The baseline and the team play what you think

**Check.** Every policy slot of a measured team, and of the baseline it is compared with, is the network you think,
and each was trained under today's route and rules for the steps you measure.

**How.**

- Open each chain file's `.meta.json`: `provenance.models` names the run and checkpoint each key plays (and the
  `late` slots, by step). The steps you measure are played by the network you changed.
- For each network: its run's date and code (`run.json` `manifest.code`) against the last route or rule change of the
  steps it plays (`git log -- triforce/routes.yaml triforce/game.yaml`).
- `runner.check_inputs` refuses a network whose inputs its play config leaves off (automatic; read the refusal).

**Reference.** None: read the metadata.

**Behind it:** [M1](training-mistakes.md#m1-networks-kept-in-the-team-after-the-route-or-the-rules-changed-under-them-nov-22-24),
[M9](training-mistakes.md#m9-measurements-that-played-something-else-than-what-they-measured-nov-24-nov-27).

## P11. A teacher ships healthy, and level with the last one room by room

**Check.** The checkpoint shipped is healthy in every room (no collapse in its last iterations, no starved family, no
dead track), and in the team's chains it is level with the previous generation's teacher in every room, on hearts
lost a visit and time as well as success.

**How.**

- `python -m triforce.lab.health NAME/RUN` (r41-int and later): healthy at the shipped checkpoint, else ship the last
  healthy one.
- The team's chains with the new teacher beside the previous generation's (P1's report with `--arrivals
  new=CHAINS...` gives hearts on arrival and hearts lost a visit by door; `~/git/triforce-stage59/target/s60/arrivals.py
  SCOPE LEVEL ROOM` pairs one room's visits by seed, success by hearts on arrival). Training success is not this
  check: the walkers' 4x32 was 0.80 against 0.77 in training while it cost 0.98 hearts a visit against 0.40.

**Reference.** [`docs/preflight/inputs.md`](preflight/inputs.md), each ship judged by today's health check:

| ship | today's health check of the shipped checkpoint |
|---|---|
| 2.0.1.0: `gen1-boss-aquamentus/s1r` | **FLAGGED** (1x35 from it678) |
| 2.0.1.0: `gen1-ganon/s1r` | **FLAGGED** (9x42 from it722; it720 healthy) |
| 2.0.1.0: `gen1-overworld/s1r2-c2-it000350` | **FLAGGED** (from it250: tracks 0:0x2f:cave/S and 0:0x47:cave/S at curriculum success 0.00, ow-start and ow-zora starved; M19) |
| 2.0.1.0: the other eleven | healthy |
| 2.0.2.0: all fourteen | healthy |

Regenerate with P2's command; one ship: `python -m triforce.lab.health NAME/RUN`.

**Behind it:** [M14](training-mistakes.md#m14-teachers-shipped-from-a-collapsed-final-checkpoint-then-held-and-rehearsed-nov-27-28),
[M20](training-mistakes.md#m20-the-walkers-shipped-on-success-while-one-room-cost-them-twice-the-hearts-nov-30-dec-1).
