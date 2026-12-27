# Training preflight

Read before every training stage: a stage-1 teacher or its continuation, each step of stage 2 (record, imitation,
correction), a PPO arm, and a landing measurement. Each item is a place we stubbed our toe
([training-mistakes.md](training-mistakes.md), the ledger): what to look at, how (the command), the reference from
earlier runs to compare against, and the mistakes behind it.

**This is not a recipe.** Nothing here says what value to train with or which design to pick. Each item asks where
your run differs from the last ones, and whether you know why: a difference chosen for a cause is fine; the ones this
checklist exists for are the differences nobody chose (a setting inherited from an old file, a helper kept after its
reason left, data made on another walk). A "look" note from a script is a question, not a verdict.

**Keeping it.** A new mistake goes into the ledger the day it is found; when a check would have caught it, add or
sharpen the item here and link the two. Regenerate the reference tables when a version lands (the commands are under
each table).

## The card

Run from the worktree that will train (`cd ~/git/triforce-genN`), with its venv, through the queue (`triforce job run
--priority 1 --agent A --task T --subtask S --desc "..." --timeout 30m -- COMMAND`). The scripts only read. Then read
each report's "Look here" and the items it points to.

| stage | commands | items |
|---|---|---|
| Stage-1 teacher, continuation | `.venv/bin/python scripts/training_starts.py report --preset 2.0.2.0 --train new=tree:. --arrivals whole=whole:2.0.2.0 [--family KEY ...]`; `.venv/bin/python scripts/training_inputs.py --tree .` (both with the launch's own `--data harvested=NAME --data demos=NAME`, or they read the store's current snapshots); `.venv/bin/python scripts/track_probe.py [--family KEY ...]`; every rebuilt track's path beside the one it replaces; a new demonstration snapshot's fight rows and hurt pickups beside the last one's; a changed price read room by room, a changed reward term by the steps it changes; a room teacher's start; at launch `--same-recipe-as` the last run of the teacher; at iteration 100-300 `python -m triforce.lab.health RUN` | [P1](#p1-the-starts-look-like-the-arrivals), [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route), [P3](#p3-the-settings-the-task-files-carry), [P4](#p4-the-run-starts-from-a-frozen-worktree-its-data-settled), [P5](#p5-every-door-and-family-gets-its-episodes), [P6](#p6-every-door-is-trained-and-every-track-can-be-finished), [P9](#p9-the-job-started), [P12](#p12-a-changed-price-what-a-hit-a-death-and-each-way-out-cost-room-by-room), [P13](#p13-a-room-teacher-where-the-rooms-play-was-learned-before) |
| Shipping a teacher | `python -m triforce.lab.health NAME/RUN`; **from the previous model's arrivals** (docs/lab.md "Judging a teacher"): `python -m triforce.lab.teacher play NAME/RUN --harvest SNAPSHOT --out DIR --replays --ref OLD=DIR2 --ref games=games:FILE` (the table by door, each difference with its standard error and each column's code), `sweep` and `confirm` (the pick of its checkpoints, confirmed on seeds that did not choose it), `bombs`, `drops`, `waits`, `slots` (several runs of one teacher), `ledger`; `python -m triforce.lab.teacher_check NAME/RUN --base-records OLD` (the exit check: the same drawn starts or a refusal; every `LOOK` explained or fixed); the team's chains with it; `.venv/bin/python scripts/room_arrivals.py LEVEL ROOM --chains old=preset:2.0.2.0 --chains new=CHAINS` for the rooms that matter. A generation's launch: `python -m triforce.lab.teacher launch PLAN.yaml` (lanes by GPU memory, every read chained behind its training) | [P11](#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room), [P8](#p8-the-judgement-can-see-the-failure) |
| Stage 2 (record, imitation, correction) | `training_inputs.py --run NAME/RUN` for each teacher going in; the record's `--dry-run` | [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route), [P3](#p3-the-settings-the-task-files-carry), [P4](#p4-the-run-starts-from-a-frozen-worktree-its-data-settled), [P9](#p9-the-job-started), [P11](#p11-before-a-teacher-ships-where-it-differs-from-the-last-one-room-by-room) |
| PPO arm | `training_inputs.py --plays KEY=TASK_YAML ...` for every `--families` key; `training_starts.py report ... --arrivals own=HARVEST_CHAINS`; after the run, `training_inputs.py --run NAME/RUN` (its rehearsal line) | [P1](#p1-the-starts-look-like-the-arrivals), [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route), [P3](#p3-the-settings-the-task-files-carry), [P4](#p4-the-run-starts-from-a-frozen-worktree-its-data-settled), [P5](#p5-every-door-and-family-gets-its-episodes), [P7](#p7-a-ppo-arm-which-rooms-each-key-trains-on-and-what-it-holds-and-rehearses), [P8](#p8-the-judgement-can-see-the-failure), [P9](#p9-the-job-started) |
| Landing measurement | each chain file's `.meta.json`; `room_arrivals.py` for the rooms that moved; the segments from whole-game arrivals beside those from saved states: `python -m triforce.arrivals plan NAME --team TEAM --arrivals SET`, then `compare --dir FOLDER` | [P8](#p8-the-judgement-can-see-the-failure), [P9](#p9-the-job-started), [P10](#p10-the-baseline-and-the-team-play-what-you-think) |
| A generation's starts, once the previous version has landed | `python -m triforce.arrivals harvest --model VERSION --out DIR`; `python -m triforce.chain_hp --model VERSION` (the table `_generation.yaml`'s `arrivals_from: VERSION` and draws wait for); a task's own `harvested_fraction` for the harvest | [P1](#p1-the-starts-look-like-the-arrivals), [P2](#p2-every-input-is-of-this-code-this-walk-and-this-route) |

## The scripts

All under `scripts/`, read-only. The reference sets (each version's stage-1 ships, and the step-1 chains its
teachers played, as the store filed them under `~/triforce-shared/jobs/`) are in `scripts/preflight_presets.py`; a
chain path that matches no file stops a report instead of comparing against nothing.

- `training_starts.py report`: per start door of a task, the hearts the reset draws (exactly, from the task's
  `ram_randomization`, the fitted table and the state's containers), the bombs, the kills `room_kills` stages, the
  share of the family's episodes the door got; beside what chain runs brought to the same door (hearts, bombs,
  monsters alive, hearts lost a visit). "Look here" lists the rows to ask about; "Start rules" the errors and notes
  of the 2.0.3.0 rules for the checkout's own task files (exit 1 on an error).
- `training_inputs.py`: per run or checkout, the code, the network, clips, the start states' walk, curriculum tracks
  and declared untracked doors, harvested states, demonstrations, the fitted `chain_hp` table's age against the last
  walk and route change (and what it says it was fitted from), the health of the run and of every teacher it held,
  the keys it rehearsed (and those an ancestor arm had freed), and the start rules by task; `--plays` lists the
  rooms a key plays against the rooms its task starts in.
- `track_probe.py`: every stage of every curriculum track played as the curriculum starts it, with the track's own
  actions; lists the stages the task's judge refuses whatever Link does.
- `room_arrivals.py`: one room's visits in two sets of chains, paired by scope and seed, passes by hearts on arrival.

`training_inputs.py`'s health columns and `track_probe.py` need r41-int's code or later (`triforce.lab.health`,
schema 4). Generated references: [`docs/preflight/`](preflight/) (`starts.md`, `inputs.md`, `reference.md`,
`tracks.md`, `tracks-gen26-caves.md`); 2.1.0.0's data (Dec 26) in `starts-2.1.0.0.md`, `inputs-2.1.0.0.md` and
`tracks-2.1.0.0.md`, with 2.0.6.0's starts against the same games in `starts-2.0.6.0.md`.

---

## P1. The starts look like the arrivals

**Check.** For every start door of the task: do the hearts, bombs and monsters a training reset holds cover what the
route brings there in chain runs, and where they differ, was it meant? Look hardest at the doors where runs end. A
start holding something the route never brings (Goriyas already dead, 2 hearts as the floor where a third of
arrivals have 1, a spawn layout no play reaches, a `chain_hp` table made from older play) trains a fight Link won't
meet, and may leave out the one he will.

**How.**

```
cd ~/git/triforce-<the worktree that trains>
triforce job run --priority 1 --agent A --task T --subtask starts --desc "starts vs arrivals" --timeout 30m -- \
  .venv/bin/python scripts/training_starts.py report --preset 2.0.2.0 --train new=tree:. \
  [--family KEY ...] [--arrivals whole=whole:2.0.2.0] [--arrivals mine=PATH/*.jsonl] --out target/preflight/starts.md
```

`--preset 2.0.2.0` puts 2.0.2.0's teachers' draws and their step-1 chains beside your task files (`new=tree:.`); add
`--preset 2.0.1.0` for the generation before, and `--arrivals whole=whole:2.0.2.0` for the landed version's whole
games from power on (`<store>/replays/2.0.2.0/1000/chains/route-po.jsonl`: a scope from a saved state brings that
state's bag, the whole game the bag real play brings, M24). For a PPO arm, whose resets are partly the student's own
arrivals, add the harvest's chain files (`--arrivals own=.../harvest-*.jsonl`): those are what its harvested starts
hold. For anything a reset writes that the script does not show (the drop cycle, the spawn layout, a counter),
compare it at the reset with a chain's arrival at that door before training (M6: `$524`).

**Reference.** [`docs/preflight/starts.md`](preflight/starts.md): every door of every 2.0.1.0 and 2.0.2.0 teacher
against its own team's step-1 chains (300 runs a scope, 19 scopes, seeds 1000-1299). The rooms behind the ledger:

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
| 7_1bw (goriya) | train 2.0.1.0 | 6% (12%) | 9 | 0% | 7% | 50% | 7.0 | | 1-5 in 44% of resets |
| | train 2.0.2.0 | 7% (12%) | 9 | 0% | 7% | 50% | 7.0 | | 1-5 in 44% of resets |
| | chains 2.0.1.0 | 761 | 9 | 1% | 4% | 7% | 6.2 | 0.73 | 6 alive (3-6) |
| | chains 2.0.2.0 | 681 | 9 | 1% | 3% | 9% | 6.4 | 1.34 | 6 alive (0-6) |
| 4_32w (like-like, the Breakfast Room) | train 2.0.1.0 | 15% (7%) | 4 | 19% | 38% | 33% | 2.7 | | |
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
chains brought a quarter of arrivals in at 1 heart or less (M18). 7x1b staged kills on its seed starts in both while
the route meets all six Goriyas (M21). Aquamentus draws nearly every seed start from the `chain_hp` table, whose
entries for 1x35 average 2.8 hearts where both teams arrive with 4.1-4.2 (M22). Most of these doors train on more
full-health starts than arrive (the `full_hp` share keeps the sword beam in practice, `triforce/chain_hp.py`). In
each case: is the low end covered, is the room's state the route's, and was each gap chosen?

**Where r41-int's task files differ from 2.0.2.0's arrivals (Dec 2,** `training_starts.py report --preset 2.0.2.0
--train r41-int=tree:.`**, 46 look rows):**

- The `chain_hp` table (M22): at 28 doors drawing from it, its entries for the room sit a heart or 20 points of full
  health from the arrivals. Below them at 20: aquamentus 1_35s, digdogger 5_24e, like-like 4_32w and 6_1dc, patra
  9_16w, 9_27w and 9_61e, vire 4_71s, 4_30s, 4_31w, 6_39n and 6_2dn, wallmaster 1_45w, wizzrobe 6_3aw, 6_2ce, 9_17s,
  9_07s, 9_07c, 9_20c and 9_10s. Above them at 8: aquamentus 7_2aw, digdogger 7_1cw, ganon 9_32s, like-like 9_56s,
  patra 9_27n and 9_16s, wallmaster 7_0dw, wizzrobe 6_78e. The table is keyed by room, not by door, so a room
  entered from two sides (Patra's 9x27 from W and from N) gets one set of entries for both.
- Staged kills where the chains meet every monster alive in 96-100% of arrivals: goriya 7_49s, 7_1aw, 7_1ac; darknut
  5_05e, 5_64e, 5_64c, 8_3es, 8_5es; wizzrobe 6_38s, 6_3aw, 9_05e, 9_10s; like-like 9_14c; wallmaster 7_0dw. They
  were put there on purpose in rounds 24-29, as easier starts for rooms the explorer or a young network could not
  clear (the comments in each family's bare yaml); 7x1b was one of them. Does each still earn its place against a
  route that always meets the room full?
- Hearts: Gleeok's 4_13w (59% of arrivals at 2 hearts or less, the new draw 43%: Teach61's floor of 0.15 reaches the
  low end now); Dungeon 4's rooms before Gleeok (4_01s, 4_11s, 4_02w, 4_21s, 4_31e, 4_60cave: 47-57% of 2.0.2.0's
  arrivals at 2 hearts or less against draws of 29-36%; 2.0.2.0's walkers lost those hearts upstream, M20).

Regenerate: `training_starts.py report --preset 2.0.1.0 --preset 2.0.2.0 --out docs/preflight/starts.md` (from a
2.0.2.0-era worktree, r41-int; about two minutes).

**The start rules (2.0.3.0; the owner, Dec 3, decisions 2026-12-03 "Training starts match real play").** Three of
the gaps above are no longer questions for the task files of a checkout about to train; `training_starts.py` prints
them under "Start rules", errors first, and exits 1 while one stands (docs/lab.md "What a generation's tasks start
from"):

- **Staged kills are off.** "Staged kills are off by default, kept only where a from-scratch teacher can't learn
  the room otherwise, with the evidence written down." No `d3first` task stages a kill since Dec 3
  (`_generation.yaml`: `room_kills: null`, `room_kills_need_evidence`); an entry put back needs a
  `room_kills_evidence` entry citing the run or job in which a teacher from scratch failed the room without it, or
  the loader refuses the task. Turned off, each at half the seed resets until then
  (`specialists/d3first/_staged_kills_off.yaml` keeps the values and the reasons they were added for):

  | task | room, kills banked | doors | added |
  |---|---|---|---|
  | darknut | 3x5b from W, 1-3 | `3_5bw` | round 39, by pass in round 40 |
  | darknut | 5x05 (the Olive Garden), 1-5 | `5_05e`, `5_05c` | round 24 |
  | darknut | 5x64, 1-5 | `5_64e`, `5_64c` | round 24 |
  | darknut | 8x5e, 1-4 | `8_5es` | round 28 |
  | darknut | 8x3e, 1-5 | `8_3es` | round 28 |
  | goriya | 7x49, 1-5 | `7_49s` | round 26 |
  | goriya | 7x1a, 1-5 | `7_1aw`, `7_1ac` | round 26 |
  | like-like | 9x14, 1-4 | `9_14c` | round 29 |
  | wallmaster | 7x0d, 1-4 | `7_0dw` | round 26 |
  | wizzrobe | 6x38, 1-6 | `6_38s` | round 27 |
  | wizzrobe | 6x3a, 1-6 | `6_3aw` | round 27 |
  | wizzrobe | 9x05, 1-4 | `9_05e` | round 29 |
  | wizzrobe | 9x10, 1-4 | `9_10s`, `9_10c` | round 29 |

  (Goriya's 7x1b, 1-5 at `7_1bw`, went the day before: M21.) None is kept: no teacher has been trained from scratch
  without them, so there is no evidence either way yet. The curriculum's one staged-kill track on `d3first`,
  goriya's `d3first_7_49s_0~k4` (a curriculum start on it begins with four kills banked), has none either: goriya's
  task declares 7x49 from S untracked and no training draws a track of an untracked seed (`Curriculum::of_seeds`);
  the owner, Dec 4 (question 27): staged kills off everywhere unless a teacher fails without them, that track too.
- **A draw differs from the generation's only for a stated reason.** "The hearts and bombs draws are refitted from
  2.0.2.0's whole games by default, a task differing only for a stated reason." `_generation.yaml` states the
  default draws; a task whose resolved draw differs says why in `ram_randomization.reasons`. None is without a
  reason today: boss-manhandla's `bombs: [2, 8]` was removed (the owner, Dec 4, question 26: its bag from the
  arrivals). The default from the fitted table (`chain_hp` and `chain_bombs` 0.5 in `_generation.yaml`: the
  owner, Dec 4, question 28, "the share of resets drawn from real arrivals 0.5") waits for the refit from 2.0.2.0's
  whole games; until then a training of a task that draws it is refused at launch (`inputs.check_arrival_table`,
  P2). An override a task's own share of 1.0 hides (`hp` or `full_hp` under `chain_hp: 1.0`, `bombs` or
  `bombs_share` under `chain_bombs: 1.0`: drawn only at doors where the table falls back) is a bold note; none today.
  2.0.5.1 draws the bombs closer to the arrivals (the owner, Dec 18: "it should draw closer to 2.0.5.0"):
  `chain_bombs: 0.8`, and the rest 0-8 (`bombs_share: 1.0`: the walked state's own bag, the walk explorer's, is no
  longer drawn); `scripts/experiments/bombs_draw.py` prints every door's draw beside a fitted table's arrivals.
- **Harvested starts are a named model's whole-game arrivals.** "Teachers may also start from arrivals harvested
  from the previous model's whole games (real states from real play), the share a task setting." The share
  (`harvested_fraction`) is 0 unless a task states one; a task that draws one names the model (`arrivals_from`),
  and a harvest of another model, route or walk is an error (P2).

The report compares draws with arrivals from whichever chains it is given: give it the whole game's
(`--arrivals whole=whole:2.0.2.0`), where the bag is the one real play brings. A "look" row now also marks a door
whose drawn bombs sit two or more from the arrivals' on average (where the task may use bombs).

**Doors the table falls back at** (fewer than 5 arrivals, or after a route change: `provenance.mapping.unfitted`, the
task's `fallback_doors`) draw the generation's four draws on every seed reset, 15% of the containers up and half at
full: no arrival of the model checks them, so the report has nothing to compare there. For each such door of a
boss or a room that ends games, find the last arrivals known at that door (an older route's chains, the previous
version's files) and read their mean and full-health share against the draw; a door where they sit far apart (M23:
Ganon's 9x42, 4.7 hearts of 15 arriving, never full, against a draw of 8-9 and a quarter at full) states its own
draw with its reason. 2.0.3.0 (Stage78): every door from 0x28 to Zelda's room falls back; Ganon's states one. A task
whose every seed door falls back states no share (`chain_hp: 0`, `chain_bombs: 0`, with their reasons: ganon, lanmola,
ow-boulder, patra in 2.0.3.0): the native loader refuses a share with no arrival in any of the task's rooms, which
`inputs.check_task` does not see (the track probe did; `lab.train` would have refused at its first env).

**Where Link stands at the door** (M28): the walk saves one state a door, Link on one row (an E or W door) or column
(N or S). A previous room played by another teacher may leave him elsewhere along that edge, and a teacher that only
ever started on the walk's row may not know the room from another. Read the doors from a harvest of the team's whole
games: `scripts/experiments/r42_door_positions.py HARVEST_DIR` (the walk's state's x, y beside the arrivals' median and
spread, and the share 8 px or more off along the edge). A door where many arrivals stand off the walk's row is read
from those arrivals before the teacher ships. 2.0.3.0: gen3-overworld/s1 played 0x4c from E 100 of 100 on the walk's
row $85 and walked back out E from row $75, the row the team's moblin teacher leaves 0x4d on, in half the whole routes.

**Behind it:** [M2](training-mistakes.md#m2-harvested-states-from-another-route-or-an-old-route-order-nov-22-nov-24),
[M6](training-mistakes.md#m6-every-reset-drew-a-spawn-layout-the-route-never-brings-nov-25),
[M18](training-mistakes.md#m18-gleeok-trained-above-the-hearts-the-chains-bring-and-its-evaluation-started-where-it-trained-nov-30-dec-1),
[M21](training-mistakes.md#m21-goriya-trained-7x1b-with-goriyas-already-dead-dec-1-2),
[M22](training-mistakes.md#m22-the-chain_hp-table-both-generations-drew-from-was-made-from-older-chains-than-the-starts-it-served-nov-20-dec-2),
[M23](training-mistakes.md#m23-ganon-trained-at-twice-the-hearts-the-route-brings-to-9x42-nov-24-dec-3),
[M28](training-mistakes.md#m28-a-teacher-read-only-from-the-walks-states-missed-the-row-its-door-is-entered-on-dec-7).

## P2. Every input is of this code, this walk and this route

**Check.** Was every file the run reads made on today's code, schema, route order and walk: the start states, the
curriculum tracks, harvested states (and the namespace they come from, and the model whose games they are of),
demonstrations, the rehearsal cache, the fitted `chain_hp` table (and the model it was fitted from)? A track or a
demo is tied to what it was made on by name only; nothing fails when it is stale. A harvest of
`triforce.arrivals` and a table of `triforce.chain_hp --model` record what they were made from and under which
route and walk (2.0.3.0), and are refused when that is not what the tasks name; the older ones of each record
nothing.

**How.**

- `training_inputs.py --tree . --out target/preflight/inputs.md` (a queued job): every task's start states by walk
  date, the curriculum folder it reads, `harvested_fraction` and the harvested folder, and the `chain_hp` table's date
  against the last walk and route change of the same code. A second walk date, a snapshot older than the walk, or a
  table older than the walk or the route is a question: what made it, and does it still describe today's play?
- `python scripts/experiments/r40_route.py check` (a job): every `d3first` state against the route's ledger (keys,
  items, containers, taken flags).
- A run that starts from another network (`--load`), on tasks its parent never played: `python -m triforce.repair
  NAME/RUN_DIR --plays ROUTE` (a job) lists the inputs and codes the route's start states show that no training of the
  parent ever touched. Those weights are still their random draw: 2.0.6.0's network had 8 such item inputs and the codes of
  74 rooms on the 100% route, and they changed its best action at 15% of its doors. A run whose tasks offer the magic wand
  starts with them neutralised, or is refused where the parent's history can't tell; any other changes nothing without
  `--repair-untrained` (docs/lab.md "What the parent never saw"). `run.json`'s `repair` and `training_inputs.py --run` show
  which. A network that only plays there (no training) needs `--out FILE`.
- After any walk (a segment's too): the tables made from the walk are rebuilt on it before anything is explored or
  trained, the reset rule (`scripts/experiments/r43_seeds.py reach` then `rule`, `triforce/entry_rule.<ns>.json`) and
  the hearts and bombs table (`python -m triforce.chain_hp --model VERSION`), and `python -m triforce.start_audit`
  (a job) is clean: its `PLANNED` row is a walked door whose `$524` the rule does not plan, so the resets and every
  track explored there in the route's layout serve another walk's layout (M25).
- A route that changed after its walk (2.0.3.0: `d3first` without the red ring's stretch and 0x47's heart):
  `python -c "from triforce import entry_states as e; print(e.pending_walk('d3first'))"` names the doors that wait
  for the next walk (`rebuild`: walked on the route before the change, or to another exit than its step's now;
  `retired`: no door of the route any more). It must be empty before anything trains or is measured from those
  doors: `triforce.inputs.check_task` refuses a training task that starts from one or whose curriculum folder holds
  a track explored from one (`$TRIFORCE_ALLOW_PENDING_WALK=1` is the tests' override, not a training's), and
  `entry_states audit` flags them PENDING-WALK / RETIRED. The same change leaves `triforce/heart_value.d3first.json`
  realigned, not refitted (its `pending_refit: {from_step}`: every row from there is the old route's): refit it from
  the new route's chains before a family with a `reward.heart_value` term trains on those steps; until then
  `check_task` refuses such a task whose seeds or tracks sit there (`check_pending_refit`;
  `$TRIFORCE_ALLOW_PENDING_REFIT=1` is the tests' override). Rows no chain of the new route can fit yet may instead
  be taken out (`python -m triforce.heart_value --unfit-from STEP --why ...`: no curves there, the table's
  `unfitted`, no heart priced): 2.0.3.0's stage 1 trained so from 229 (Stage78). Read `unfitted` as a choice made
  for a reason, and refit once the route's own chains exist: `--from-step STEP` (STEP after a triforce) fits those
  rows alone from the new chains and keeps the rows before (D9x86, Dec 7: `d3first` from 229, from `gen3-teachers`'
  route, Dungeon 9 and post-Dungeon 8 chains).
- `python scripts/experiments/r40_tracks.py audit --trajectories DIR --out FILE.json`, then `table FILE.json
  --summary` (a job): every track's first state against today's reset of its seed state (`stale`, `no-state`).
- `python -m triforce.harvest_audit audit --snapshot NAME --out FILE.json` whenever a start is harvested
  (`harvested_fraction` above 0, a PPO arm's own arrivals).
- A harvest of a model's whole games (2.0.3.0, `harvested_fraction` above 0 with `arrivals_from`): `python -m
  triforce.arrivals check DIR --model NAME --route d3first` reads its `harvest.json` (exit 1 and the reason when the
  harvest is of another model or route, or was last validated against another route, walk or state format than this
  checkout's; `lab.train` refuses the same through `inputs.check_harvested`); after a route change or a re-walk,
  `python -m triforce.arrivals validate DIR` (a job) checks every state against today's route again.
- The fitted table: `training_inputs.py --tree .` prints, beside its date, what the table says it was fitted from
  and whether the route's steps or the walk have changed since (`triforce.chain_hp.table_problems`; a table of the
  old format says nothing, in bold). The generation's tasks name the model (`arrivals_from`): `triforce train` and
  `lab.train` refuse a task that draws from the table while it is missing, of the old format, of another model or
  fitted on another version of the route's steps (`inputs.check_arrival_table`, naming the refit and the overlay
  that trains without it), and list the seed doors that keep the old draws (fewer than 5 arrivals), each declared
  by the table (`provenance.mapping.unfitted`, after a route change) or the task (`ram_randomization.fallback_doors`),
  else refused. The refit keys each arrival by its own record and places it on today's route
  (`triforce.arrivals.RouteMap`): its output's `mapping` says what it left out and why.
- Demonstrations: `lab.train` refuses a demo file whose `action_schema` differs or is missing, and `check_demos` one
  whose observation does not match the network; read the refusal before working around it.
- A new demonstration snapshot, beside the one it replaces, door by door (2.0.6.0, M40): its rows by objective (a
  door where some arrivals fight holds FIGHT rows in about their share) and its hurt pickups (a heart or a fairy taken
  below full health). `python -m triforce.visit_index report`'s "The strata" lists every door's arrivals by stratum
  (fight or cross; hurt with a heart or a fairy in reach), each stratum's due and what the sample took of it. A
  stratum marked **short** has fewer qualifying visits than its due: the demonstrations show that play less often
  than arrivals meet it, and only the games can supply more. `261219-gen14` held no hurt pickup at 7x1c W, 5x24 E
  and 1x35 S and no fight row at 9x16 W, where `261214-gen11` held 55, 17, 3 and 4,725.
- Stage 2: where do the record's sources come from (an `entries` harvest of an older walk?), and are the student's
  `--arch-config` tokens `groups.yaml`'s `network:` or a copy of the last generation's command?

**Reference.** [`docs/preflight/reference.md`](preflight/reference.md) "The teachers' inputs": each version's
teachers from one walk and one snapshot; the `chain_hp` table of 2026-11-20 older than both versions' walks and
routes (M22).

**Behind it:** [M2](training-mistakes.md#m2-harvested-states-from-another-route-or-an-old-route-order-nov-22-nov-24),
[M3](training-mistakes.md#m3-data-built-on-an-old-walk-or-an-old-schema-nov-23-29),
[M22](training-mistakes.md#m22-the-chain_hp-table-both-generations-drew-from-was-made-from-older-chains-than-the-starts-it-served-nov-20-dec-2),
[M25](training-mistakes.md#m25-the-reset-rules-table-was-not-rebuilt-after-a-segment-walk-dec-4-5),
[M40](training-mistakes.md#m40-the-demonstrations-fastest-tenth-held-no-hurt-pickup-and-no-fight-where-arrivals-mostly-cross-dec-18-21).

## P3. The settings the task files carry

**Check.** Which settings, resolved, differ from the previous generation's run of the same teacher: clips
(`enabled`, `off_share`), the network (`arch`, `hidden_dim`, `tokens`), `harvested_fraction`, `fresh_rooms`, items,
endings, `max_steps`, the curriculum switch? And for each, who chose it? A task file inherits from its family's yaml
and `_generation.yaml`; a value nobody looked at can sit in a base file for rounds.

**How.**

- `training_inputs.py --tree .` (clips and curriculum by task), and a task's resolved config:
  `python -c "from triforce.specialist import load_specialist; import json; print(json.dumps(load_specialist('specialists/d3first/FAMILY.yaml').to_dict(), indent=1))"`.
- At launch, `lab.train ... --same-recipe-as <the previous generation's run of this teacher> --except <the keys you
  mean to change>`: it refuses before the first iteration and lists every other difference. Across generations
  `code` and `data` differ by design; name them knowingly, and read P2 for the data.
- After the first iteration: `triforce manifest diff <previous run> <new run>`, read in full.
- The start rules (2.0.3.0, P1): a hearts or bombs draw that differs from `_generation.yaml`'s without a reason, and
  a staged kill without evidence, are errors in `training_starts.py`'s "Start rules" and bold in
  `training_inputs.py`'s "start rules" column; `tests/test_starts.py` holds every `d3first` task to them.

**Reference.** [`docs/preflight/inputs.md`](preflight/inputs.md): every 2.0.1.0 and 2.0.2.0 teacher trained with clips
on and `off_share 0`, but `equipment-room@d3first` (off: the owner's Nov 25 exception); the network `hitnet 768`
(2.0.1.0: tokens `type/features/rel/threat/chase`, `shooter` in the later teachers; 2.0.2.0:
`type/features/rel/threat/chase/shooter/wizzrobe`, `groups.yaml`'s `network:`).

**Behind it:** [M4](training-mistakes.md#m4-clips-off-in-five-task-files-and-the-network-width-left-at-the-codes-default-nov-24).

## P4. The run starts from a frozen worktree, its data settled

**Check.** Is the run's worktree frozen at a reviewed commit (nobody merges, rebuilds or edits it while a job runs
from it), and is every table, state set and snapshot it reads already merged there, or is one still on its way?

**How.** `triforce job setup genN --from <commit>`; train from `~/git/triforce-genN`. Before queueing, ask the lead
and the agents whose branches touch the run's data (tables, states, snapshots) whether anything is still to land.

**Reference.** None.

**Behind it:** [M7](training-mistakes.md#m7-a-teacher-started-before-the-data-it-reads-was-settled-nov-26).

## P5. Every door and family gets its episodes

**Check.** In a group, how many episodes does each family and each hard door inside one get, and is any curriculum
track eating a family's episodes without moving? Before the run, from the last run of the same group (the share of
starts each door got); during it, from the run's own metrics.

**How.**

- Before: the "starts" column of `training_starts.py` for the previous run of the group (the share of the family's
  episodes at each door, curriculum share in brackets). A hard door at a small share, or a curriculum share near the
  task's `curriculum.fraction` at one door, is a question.
- During, at about iteration 100-300, then at every report: `python -m triforce.lab.health RUN` (r41-int and later):
  its rows flag a family under 0.15 × the run's median episodes an iteration, a curriculum track under 5% success, a
  start point that never moves. Per door: `family/<key>/room/<door>/episodes` and `.../curriculum_episodes` in the
  run's `metrics.jsonl`.

**Reference.** The "starts" column of [`docs/preflight/starts.md`](preflight/starts.md) for every door; for the group
runs, the lowest family's episodes an iteration against the floor in `lab.health`'s report (2.0.2.0's
`gen2-overworld/s1b`: ow-boulder 48-57 against 16-19; `gen1-overworld/s1r2-c2`, 2.0.1.0's shipped continuation:
ow-start and ow-zora 5.2-5.9 against 20.4-20.7 from it250, flagged).

**Behind it:** [M5](training-mistakes.md#m5-nobody-counted-the-episodes-a-hard-door-got-inside-a-group-nov-24-26),
[M19](training-mistakes.md#m19-curriculum-tracks-that-could-never-succeed-starved-two-families-and-the-health-check-skipped-them-nov-30-dec-1).

## P6. Every door is trained, and every track can be finished

**Check.** Is every walked door of the route some task's start? Where a door has no curriculum, was that declared
for a reason someone checked against the last generation's tracks? Can every track's first stage, where the
curriculum starts it, be finished under the task's own judge? The probe answers the last for tracks that walk; a
fight replayed from a mid-track point often dies or misses, so for fight tracks P5's curriculum rows in training are
the answer.

**How.**

- `tests/test_inputs.py::test_every_walked_door_is_a_seed_of_its_steps_task` (in the python suite).
- `training_inputs.py --tree .`: the untracked count by task; any declared door's reason against the previous
  generation's tracks for it.
- `scripts/track_probe.py` (a job, about five minutes for every task):

```
triforce job run --agent A --task T --subtask tracks --desc "track probe" --timeout 60m -- \
  .venv/bin/python scripts/track_probe.py --seeds 3 [--family KEY ...] --out target/preflight/tracks.md
```

  A **refused** stage (every seed ended by the judge without a death) at a track's first stage is a dead track: the
  curriculum starts there and never moves. **Inconclusive** stages are replays the reset's random monsters broke.
- `python scripts/experiments/r40_tracks.py proof --trajectories DIR`: every task loads its curriculum as training does.
- **A rebuilt track's path** (2.0.4.0, M31): replaying proves a track is valid, not that it teaches what the old one
  did. For every track explored again (masked actions, a changed rule, a new walk), put Link's path through the room
  beside the track it replaces: his position at each of the track's numbered states (`NNNN.state`, both snapshots),
  and the hits taken on the way. A path that moved (another row, past another trap or monster) is looked at before
  the snapshot is installed: the backward curriculum trains the track's late states first, so its route becomes the
  teacher's. The reference is 9x04: gen11's track walked west along row `$6D`; gen12's climbed to the top row at X
  `$C0` beside the third trap, and both wizzrobe seeds trained on it took 1.11 and 0.99 trap hits a visit against
  gen3's 0.07 (TrapCause; `261211-gen12t` put gen11's back).

**Reference.**

| probe (3 seeds a stage) | tracks | stages | finished | refused | refused at a track's first stage |
|---|---:|---:|---:|---:|---|
| gen26 (2.0.2.0's first code, before the cave fix): ow-start, ow-zora ([`tracks-gen26-caves.md`](preflight/tracks-gen26-caves.md)) | 37 | 245 | 182 | 10 | **`0_2fcave` and `0_47cave`, points 5-8 of 9: exit-wrong on every seed** (the two dead tracks of M19) |
| r41-int (Dec 2), every `d3first` task's 389 tracks ([`tracks.md`](preflight/tracks.md)) | 389 | 3,128 | 1,666 | 6 | none |
| 2.1.0.0's tracks (Dec 26, `261226-gen17`, on the second console timing; [`tracks-2.1.0.0.md`](preflight/tracks-2.1.0.0.md)) | 386 | 3,171 | 1,735 | 11 | none |

The six refused stages on r41-int are in the middle of their tracks: darknut `3_5bs~fighter100000~c8` point 4,
ow-boulder `0_17s` point 19, ow-zora `0_2dw` point 4 and `0_4fs` point 52, wizzrobe `9_10s~rule1004` point 245 and
`9_30e~rule1002` point 13. The two ow-zora ones end in a wrong exit on every seed on gen26 and r41-int alike.
[inferred] They moved in training: today's health check flags no track in 2.0.2.0's runs of these tasks (P11's
table), so the curriculum passed those points with play the replay did not repeat; read each track's curriculum point
in `metrics.jsonl`, or probe it with `--seeds 10`, before relying on that. Inconclusive stages: 1,456 of 3,128 (Gleeok
33 of 45, Goriya 304 of 433): fights.

Regenerate: `track_probe.py --seeds 3 --out docs/preflight/tracks.md` (from r41-int), and
`.venv/bin/python /path/to/scripts/track_probe.py --family ow-start@d3first ow-zora@d3first --seeds 3 --out
docs/preflight/tracks-gen26-caves.md` from inside `~/git/triforce-gen26` (its own venv and tasks).

**Behind it:** [M8](training-mistakes.md#m8-doors-with-no-curriculum-and-walked-doors-that-were-no-tasks-start-nov-26),
[M19](training-mistakes.md#m19-curriculum-tracks-that-could-never-succeed-starved-two-families-and-the-health-check-skipped-them-nov-30-dec-1),
[M31](training-mistakes.md#m31-a-re-explored-track-taught-a-route-into-a-trap-and-its-checks-only-asked-whether-it-replayed-dec-9-11).

## P7. A PPO arm: which rooms each key trains on, and what it holds and rehearses

**Check.** For each `--families` key: which rooms does it play on the route, and which does its task start in? Which
keys does the arm hold to which teachers, and are those checkpoints healthy? Which keys does the rehearsal pull toward
the cache's labels, and was any of them freed and improved by an earlier arm? A narrower room set, a re-held freed
key or a deliberate pull is a choice; the ones to catch are those nobody made.

**How.**

- `training_inputs.py --plays KEY=TASK_YAML ...` with the task each key will train on (a PPO arm's overlay): the
  rooms the route plays it in, its starts (seed and harvested), and the rooms it plays but never starts in.
- `--rehearse-keys`: list them (the default is every cache key outside `--families`) against the free families of
  every arm in the `--load` chain; after a run, `training_inputs.py --run NAME/RUN` prints the keys it rehearsed and
  those an ancestor had freed.
- `lab.train` prints each teacher's health and refuses a flagged one, and `check_cache` the cache's (r41-int and
  later); read the lines, and ask the lead before `--allow-unhealthy-teacher`.

**Reference.** [`docs/preflight/reference.md`](preflight/reference.md) "The 2.0.1.x arms": a1 rehearsed four keys an
ancestor had freed; `ppo-d67-a9-free` and `-dighold` held Aquamentus to its collapsed checkpoint; arm 14 neither.

**Behind it:** [M12](training-mistakes.md#m12-ppo-keys-trained-on-one-dungeons-starts-but-played-in-others-nov-27-28),
[M14](training-mistakes.md#m14-teachers-shipped-from-a-collapsed-final-checkpoint-then-held-and-rehearsed-nov-27-28),
[M15](training-mistakes.md#m15-rehearsal-pulled-freed-keys-back-to-their-teachers-nov-28).

## P8. The judgement can see the failure

**Check.** Can whatever decides (a teacher's evaluation, an arm's screen, a landing) see the failure you are guarding
against? Training success and a single-room evaluation drawn from the training starts see only what training sees;
the bench's tiers start each room at full health from fixed states. Where the judgement starts somewhere the route
doesn't, what would it miss?

**How.**

- A boss or hard-room teacher: does its evaluation also start from the hearts the chains bring (the chain rows of
  P1's report; or from the step-1 harvest's arrivals), broken down by hearts on arrival (`room_arrivals.py`)?
- An arm: which scopes do its keys play, and do paired chains (seeds 0-299 or 1000-1299) cover them?
- Hearts lost a visit and time in the room beside success: the "♥ lost" column of P1's report, the chains' `linger`.
- A second read is fresh only past the first one's episodes (M27): `triforce.evaluate` and the probe seed episode `i`
  with `seed + i`, so `--seed 1` replays `--seed 0`'s episodes shifted by one. Start a read meant to add episodes,
  or to confirm a checkpoint picked out of several, at a seed past every episode used before (e.g. `--seed 10000`).
- A segment from a saved state: play it from whole-game arrivals too, and read the two side by side (2.0.3.0): a
  saved state judges the room with that state's hearts and bag (M24: Dungeon 7 read 81.3% and 93.4% from its two
  saved states while the whole game passed 67.7% of the runs that entered it). `python -m triforce.arrivals plan
  NAME --team TEAM --arrivals SET [--segments d7,post-d5]` prints the queue command (each segment as `<segment>`
  from `--from STATE` and `<segment>-arrivals` from `--from STATE --arrivals SET`: one arrival of the named model's
  whole games at that door a run, picked by the run's seed); `python -m triforce.arrivals compare --dir FOLDER`
  prints both rates, their difference and the hearts and bombs each start held.

**Reference.** The chains' rows of [`docs/preflight/starts.md`](preflight/starts.md) ("♥ lost", hearts on arrival)
for every door, for both versions' teachers.

**Behind it:** [M13](training-mistakes.md#m13-arms-and-teachers-judged-by-measures-that-start-where-training-starts-nov-22-28),
[M18](training-mistakes.md#m18-gleeok-trained-above-the-hearts-the-chains-bring-and-its-evaluation-started-where-it-trained-nov-30-dec-1),
[M27](training-mistakes.md#m27-more-episodes-read-the-same-episodes-again-evaluation-seeds-run-on-from-the-seed-given-dec-5).

## P9. The job started

**Check.** Did the queued job start, and is it still alive? A refused one says so only in its log; a dead wrapper is
a row in the history, not a message.

**How.** Read a detached job's log the moment it starts (`triforce job wait UNIT`, or
`~/.local/state/triforce/detached/<unit>.log`); at every report, `triforce job history --since 12h --agent A`.

**Reference.** None.

**Behind it:** [M10](training-mistakes.md#m10-a-job-refused-or-dead-and-nobody-read-it-nov-27-nov-30-dec-1).

## P10. The baseline and the team play what you think

**Check.** Is every policy slot of a measured team, and of the baseline it is compared with, the network you think,
and did each train under today's route and rules for the steps you measure?

**How.**

- Open each chain file's `.meta.json`: `provenance.models` names the run and checkpoint each key plays (and the
  `late` slots, by step). Are the steps you measure played by the network you changed?
- For each network: its run's date and code (`run.json` `manifest.code`) against the last route or rule change of the
  steps it plays (`git log -- triforce/routes.yaml triforce/game.yaml`).
- `runner.check_inputs` refuses a network whose inputs its play config leaves off (automatic; read the refusal).

**Reference.** None: read the metadata.

**Behind it:** [M1](training-mistakes.md#m1-networks-kept-in-the-team-after-the-route-or-the-rules-changed-under-them-nov-22-24),
[M9](training-mistakes.md#m9-measurements-that-played-something-else-than-what-they-measured-nov-24-nov-27).

## P11. Before a teacher ships: where it differs from the last one, room by room

**Check.** Is the checkpoint shipped healthy in every room (no collapse in its last iterations, no starved family,
no dead track), and does it play every seed state of its rooms, not only the training window? The training window
judges the episodes training happened to draw; a start rare there (full hearts at 1x35, M26) can collapse in the last
iterations unseen. Room by room, where does it differ from the previous generation's teacher on the same starts and in
the team's chains, on hearts lost a visit and time as well as success, and is each difference one you know about? A
teacher that trades one room for another may be the better one; the one to catch is the room nobody looked at.

**How.**

- `python -m triforce.lab.health NAME/RUN` (r41-int and later): healthy at the shipped checkpoint, or which is the
  last healthy one.
- The shipped checkpoint's evaluation read across its rooms' starts, beside the previous teacher's: `python -m
  triforce.evaluate --specialist specialists/<route>/<KEY>.yaml --checkpoint NAME/RUN --episodes-per-state 100` for
  every member of its group (the task's own hearts and bombs draws, full hearts included), and the previous teacher
  the same way from its own frozen worktree (2.0.2.0's: gen32). Per start: won, died and the other endings, hearts on
  arrival, hearts lost on a win, time. A start far below its training window or below the previous teacher is read
  by hearts on arrival and looked at before shipping; an earlier healthy checkpoint read the same way is the
  alternative to a final one that collapsed. A checkpoint picked out of several on the same episodes is confirmed on
  fresh ones (`--seed 10000`, the probe's `seed=` too; M27) before it ships.
- **From the previous model's own arrivals, with the tool** (2.0.6.0; docs/lab.md "Judging a teacher"): `python -m
  triforce.lab.teacher play NAME/RUN --harvest SNAPSHOT --out DIR --replays --ref OLD=... --ref games=games:FILE`
  (a queue job) plays the checkpoint from every harvested arrival of its families, as the game brought each there,
  and `table` puts it beside the previous teacher from the same arrivals and the games' own visits, door by door:
  wins as counts, deaths, p50, p90, hits, each difference with its standard error. What it holds you to: every
  episode of an arrival counts; a total is the exact sum of its doors; the head names the code each column ran on and
  a time gap between two codes is marked `CODE?` (play both on one checkout where the networks load); the order is
  wins and deaths, then time, then bombs, hits and drops; `sweep` picks among a run's checkpoints and `confirm`
  refuses to confirm on the seeds that chose; WAIT is read in frames (`waits`), the bombs as wall or weapon and a
  1,000 visits, with a target killed first told from a bomb wasted (`bombs`; a difference between runs in such a
  habit is an effect only on three late checkpoints or two seeds a run, and the checkpoint-to-checkpoint spread is
  printed beside it), the drops by room (`drops`). `ledger` drafts the row. The generation's trainings and
  every read behind them are queued from one plan (`launch`: each with its `--vram`; a room teacher continues its
  group's network, fired when the group's run completes).
- The team's chains with the new teacher beside the previous generation's: P1's report with `--arrivals
  new=CHAINS...` (hearts on arrival and hearts lost a visit by door), and `scripts/room_arrivals.py LEVEL ROOM
  --chains old=preset:2.0.2.0 --chains new=CHAINS... [--scope S]` for one room paired by seed. Training success is
  not this comparison: the walkers' 4x32 was 0.80 against 0.77 in training while it cost 1.03 hearts a visit against
  0.42 (`post-d3`).
- **The exit check** (2.0.4.0, M32): `python -m triforce.lab.teacher_check NEW --base-records OLD` (or `--base OLD
  --base-code ROOT`), a queue job a group (docs/lab.md "A teacher's exit check": the command, the metrics and the
  flags). It plays both teachers on the same states, seed and fixed hearts and flags each room entry where the new
  one is worse on time, hits, hearts, dithering (reversals, WAIT), endings, bombs or drops taken, at the same wins.
  The card's verdict is `PASS` or `LOOK`; **a teacher ships when every `LOOK` is explained and accepted, or fixed, on
  the record** (the run plan's `exit-<group>` item). Wins and hearts by start are not enough, and neither is the
  training log: 2.0.4.0's walkers logged 8.8 frames of 3x7b linger over their last 300 iterations against 191
  evaluated. Since Dec 22 it refuses to compare unlike starts: each side's code says what its overlay's resets draw,
  one side's draws are pinned on the other where they differ (the card says whose), and where no pin makes them alike
  the check stops and names each draw (`--plan` shows it without playing); WAIT is judged by its frames.
- **Before a read is quoted, or a pick or a continuation ordered on it** (2.0.6.0, M33-M38):
  - *Its runs.* Count them from the read's own records (episodes over states) and quote them with the rate. A summary
    that says three runs an arrival and holds one is a third of the evidence (M33).
  - *Like against like.* The reference is read at the candidate's runs, on the same arrivals and seeds. A rate from
    300 runs beside one from 1,500 is first a difference in size: at 99% a 300-run read has a standard error of about
    0.6 points (M38).
  - *One code, or say so.* Each side on its own code is two changes at once. List the play-code and rule changes
    between the two commits and the steps they touch (2.0.6.0: the cave wait, the whirlwind's return, the dock facing,
    Ganon's opening; a missed dock warp a failure): a difference at those steps is the engine's or the rule's until
    the old teacher is played on the new code, and the row says "each on its own code" (M35).
  - *The exit check's starts.* Both sides' reset draws for every room entry compared (P1's report on each side's
    checkout: the bombs, hearts and kills each door's reset draws). An entry whose draws differ does not count until
    both sides start alike (since Dec 22 `teacher_check` pins one side's draws on the other or refuses): 2.0.6.0's darknut read 3x5b W at a p50 of 835 frames against 488, and within 25 frames at
    the median once split by whether Link had to pick up bombs (M34).
  - *The pick rule.* Written before the read, it names every measure of the owner's order (wins and deaths, then
    hearts and hits, then time, then bombs) and what decides when the first is within two standard errors. A rule
    on one measure settles the wrong checkpoint when that measure ties (M36).

- **More than one run of a teacher: fill its slots from the best of them** (the owner, Dec 22: "when you happen to
  train multiple versions of the same teacher(s) [...] pick and choose either by monster group or by room to get the
  best teachers for the training run. [...] We can cobble together the franken-teacher however we like"). A retrain, a
  continuation and their checkpoints are all candidates, and the student copies a teacher per slot, so nothing forces
  one run to play every room:
  1. **List the candidates:** every run of this generation that is healthy and whose observation schema the student
     reads, the "failed" one included (2.0.6.0's walkers r1 lost on one room, 3x4b S, and was the faster in most).
  2. **Play them all** from the same arrivals on the same fresh seeds and on one checkout, so no difference is code.
  3. **Choose by monster group first, then by room** where a group's rooms clearly disagree: wins and deaths, then
     time, then bombs, hits and drops. Clear is two standard errors on wins, or a time gap well outside what the same
     run shows on other seeds. The best number of many candidates in every room is mostly luck.
  4. **Confirm the mix** on a second block of seeds against the best single run. If it isn't better, ship the single.
  5. **Seal each run and name its slots** in the team (`+family@route=RUN`, `+'family@route[ROOM]=RUN'`), and check
     from the recording that each slot's rows carry its own teacher's labels before the student trains.

  Steps 2-4 are `python -m triforce.lab.teacher slots r1=DIR r2=DIR ... --confirm r1=DIR r2=DIR ...` (the reads
  from `play` at 2 or more an arrival; the second set on another `--seed`): it names the best single run, moves a
  family or a room only where clear, takes back each slot that does not repeat on the second block, says whether to
  ship the mix or the single, and prints the slots.

**Reference.** [`docs/preflight/reference.md`](preflight/reference.md) "The ships' health": 2.0.1.0's Aquamentus,
Ganon and overworld ships are flagged by today's check; 2.0.2.0's fourteen are healthy. The exit check on 2.0.4.0's
teachers against 2.0.3.0's (docs/lab.md, Dec 12): `LOOK` in walkers 19 of 60 rooms (3x7b's reversals 9.84 a visit
against 0.00), darknut 8 of 12 (8x5e hits 2.79 against 1.67), goriya 9 of 16 (7x1b 2.13 against 0.84), wizzrobe c1
7 of 13 (9x30, 9x04 trap hits; 6x78's bombs taken 0.12 against 0.82), patra 3 of 3 (9x16's half-hearts p90 13,169
frames against 1,412), rooms 1 of 6, the bosses none. Every one of those shipped and the student played them.

**Behind it:** [M14](training-mistakes.md#m14-teachers-shipped-from-a-collapsed-final-checkpoint-then-held-and-rehearsed-nov-27-28),
[M20](training-mistakes.md#m20-the-walkers-shipped-on-success-while-one-room-cost-them-twice-the-hearts-nov-30-dec-1),
[M26](training-mistakes.md#m26-a-teachers-last-checkpoint-passed-the-training-window-judge-while-one-start-had-collapsed-dec-5),
[M27](training-mistakes.md#m27-more-episodes-read-the-same-episodes-again-evaluation-seeds-run-on-from-the-seed-given-dec-5),
[M32](training-mistakes.md#m32-teachers-shipped-on-wins-and-hearts-while-playing-worse-and-the-student-copied-them-dec-10-12),
[M33](training-mistakes.md#m33-a-sweeps-summary-counted-one-run-an-arrival-of-the-two-or-three-it-had-played-dec-20-21),
[M34](training-mistakes.md#m34-the-exit-check-compared-two-teachers-from-unlike-starts-dec-22),
[M35](training-mistakes.md#m35-teacher-gains-were-quoted-across-engine-and-rule-changes-dec-21-22),
[M36](training-mistakes.md#m36-a-pick-rule-on-deaths-alone-left-out-speed-dec-22),
[M38](training-mistakes.md#m38-a-reference-read-at-300-runs-was-set-against-a-candidate-read-at-1500-dec-22).

## P12. A changed price: what a hit, a death and each way out cost, room by room

**Check.** When a reward's price changes (a refit table, a new potential or cap, a price put on new tasks), what does
a hit, the killing blow and each failure ending cost now in every room, against the last generation's? A price is
right or wrong per room, not on average: a scale chosen so the mean stays the same can be several times steeper in
one room and near zero in another. The ones to catch: a room where giving up (a wrong exit, `stuck`, a long stall)
now pays much better against trying and dying than it did, a fight whose hits cost more than winning pays, and a room
where a hit costs almost nothing because survival looks safe.

**How.**

- **The table, step by step.** From the route's heart table (`triforce/heart_value.<route>.json`) and each priced
  task's `reward.heart_value` (`potential`, `cap`), the price of a half heart and a whole heart at full, half and one
  heart left, and of the killing blow (capped), for every route step the task plays; the same from the last
  generation's table and settings, side by side. Read the rooms where the ratio moves far from the mean's, both ways.
- **The ways out.** From the walk's states of the rooms where it matters (trap rooms, boss rooms, Dungeon 9's
  fights), the previous teacher or the new run's first checkpoint on both settings, the same draws:
  `python -m triforce.evaluate --specialist TASK.yaml --checkpoint RUN --episodes-per-state 40 --seed 2000 --replays
  DIR --streams rewards`, then each ending's discounted return (a death, a wrong exit, `stuck`, `no-damage`; a
  bootstrapped truncation pays nothing in training), beside the last generation's. Where a death now costs far more
  against giving up than it did (or a stall less against a fight), the run learns to give up.
- **After the first iterations** (100-300): the critic's value at a fight's start, and each priced room's hits and
  time beside the last teacher's (P11's exit check on the checkpoint).
- **A changed reward term, not only a price** (2.0.6.0, M39): before a retrain is ordered for it, replay the last
  teacher's own arrival replays through the old code and the new (the training env with rewards on, from each
  replay's start state: SpoilWhy's method, `~/zelda/research/spoil-why/`) and count the steps whose terms differ, by
  room, and how often the term is paid in an iteration. A change that moves a handful of steps a rollout cannot be
  read from one run a code, and a test of its totals (the same sum over a bomb's life) does not say that a network
  learns from it.

**Reference.** 2.0.4.0's refit at `potential: 57`, `cap: 20` against 2.0.3.0's table at 20: the killing blow at 4x02
20 against 1.4 (TrapRoom; a death −37.3 against −22.5 in the same random play; the rooms teacher stopped trying);
every heart lost at 9x16 41.8 against 6.1 (Patra16Cause; the critic at a fight's start −2.7 against +3.4); a heart in
9x30 above 9.5 hearts 0.06-0.7 against a flat ~1.2 (TrapCause). With the quit charge and `cap: 1` (gen49): a death at
4x02 −23.9, a wrong exit −20.8, `stuck` −11.8 (2.0.3.0's code −22.5, −19.9, −11.2).

**Behind it:** [M30](training-mistakes.md#m30-the-heart-price-was-rescaled-by-its-mean-not-checked-room-by-room-dec-9-12),
[M39](training-mistakes.md#m39-a-reward-change-went-to-two-retrains-before-anyone-counted-the-steps-it-changes-dec-20-22).

## P13. A room teacher: where the room's play was learned before

**Check.** When a room leaves its group for a teacher of its own, where did the last teacher that plays it well learn
that play: in the room, or in the group's other rooms? A hard room is often the last to settle because it needs what
the easier rooms teach first. Does the new run start from a network that has that (the group's, trained without the
room), on the group's batch shape, or from scratch alone?

**How.**

- The room's curve in the last group run that learned it (`family/<key>/room/<door>/<entry>/success_rate` and
  `.../episodes` in its `metrics.jsonl`), by the room's own episodes: where was it after its first 1,000-2,000 fights?
- The room teacher's first checkpoints against that curve at the same number of the room's fights, with its stalls
  (`no-damage` endings) and its episodes' lengths. Far under the curve by then: stop it and continue the group's
  network.

**Reference.** 2.0.6.0's Olive Garden. From scratch alone (8 games, 4,096 steps an update): 0.06 won from E after
1,700 fights against 0.78 for 2.0.5.0's darknut group, 30-45% of its fights stalled against 7-11%, episodes of 500-600
steps against 110-130, and a fall from 0.32 to 0 at it550-642. Continued from the same generation's darknut network
(trained without the room, darknut's batch shape): the pick at it500, 99.7% from E on fresh seeds and a p50 of 1,503
frames against 2.0.5.0's teacher's 98.9% and 1,965, each on its own code.

**Behind it:** [M37](training-mistakes.md#m37-the-olive-gardens-room-teacher-was-trained-from-scratch-alone-dec-20-21).

## P14. No step is paid more than a real step can be

**Check.** Is any step of the run paid a reward no real step reaches, and does the value loss stay a number a
critic can fit? A term that grows without bound (with time, a count, a division) trains unseen: success, hearts and
the health check don't read it.

**How.** In the run's `metrics.jsonl`, every iteration: `charts/reward_abs_max` (the largest absolute reward the envs
paid one step in the rollout; `family/<key>/reward_abs_max` names the family) and `losses/value_loss`. After the
first iterations, and again before the run ships. A term's mean an episode is beside them (`reward/<term>`).

**Reference.** The largest of 93,699 steps of twenty of 2.0.5.0's whole games is 21.3 (a failure ending's −20, its
quit price and a walking term), and every term's largest payment there in one step would be 45;
`rewards::STEP_REWARD_BOUND` is 100. On the fixed walking reward `charts/reward_abs_max` was 20.0-20.25 in each of
the 7x0d teacher's first 20 iterations and 21.0-22.5 in the overworld teacher's, their value loss 0.2-5 and 4-11;
`gen7-wallmaster-7x0d/7x0d`'s iteration 847 had a value loss of 4e24 and `gen7-overworld/r2`'s sixth 46,640.

**Behind it:** [M41](training-mistakes.md#m41-an-unbounded-reward-term-trained-three-generations-of-the-7x0d-teacher-unseen-dec-4-22).
