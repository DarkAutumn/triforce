# Round 35

## Dungeon 3 on `d3first`: Manhandla at the hearts runs bring (boss-manhandla, zol, stalfos-keese-gel)

**State of this section.** Stopped at the owner's checkpoint (branch `r35-d3`): the ledger (§1) and the Manhandla analysis (§2) are done; the trainings of §3 were stopped or finished untried; nothing was selected, measured on a chain, promoted or landed. The base team is main's
2.0.0.1 team with darknut `r34d5-dg-s362` (it012716, round 34's Olive Garden continuation, promoted `--route
d3first` here); darknut's rooms are held as they are. Families: boss-manhandla (`r32d3-manh`), zol
(`r34d3-zol-s341`), stalfos-keese-gel (`r34d3-skg-s341`).

### 1. The ledger on the base team

The base team on `d3` (`--from 3_7cs_0 --stop-at step:24`, 1000 runs, seeds 0-999): **23.2%** ± 1.3 (the record
`r34land-1k-d3`, with `r34d3-dark-s341`: 18.0%); the planner over the same team (`temperature:0.5+relax:16+plan:16:1`,
seeds 0-299): **60.3%** ± 2.8. Per route step (`scripts/experiments/r35d3_ledger.py`): runs entering, runs lost (per
1000 entering), hearts on first entering, hits a visit, hearts lost a visit; the last column the models' hits a visit
over the planner's:

| Step | Room | Models | Planner | Hits ratio |
|---|---|---|---|---|
| 7 | 3:0x7b E→N (zol) | 1000, 0 (0), 3.00, 0.16, 0.11 | 300, 0 (0), 3.00, 0.07, 0.04 | 2.4 |
| 8 | 3:0x6b S→N (zol) | 1000, 1 (1), 2.89, 0.54, 0.31 | 300, 0 (0), 2.96, 0.14, 0.07 | 3.8 |
| 9 | 3:0x5b S→N (darknut) | 999, 28 (28), 2.58, 0.30, 0.29 | 300, 2 (7), 2.88, 0.11, 0.11 | 2.6 |
| 10 | 3:0x4b S→W (zol) | 971, 11 (11), 2.35, 0.22, 0.13 | 298, 1 (3), 2.79, 0.09, 0.05 | 2.5 |
| 11 | 3:0x4a E→W (stalfos-keese-gel) | 960, 9 (9), 2.25, 0.34, 0.17 | 297, 0 (0), 2.74, 0.14, 0.07 | 2.4 |
| 12 | 3:0x49 E→S (zol) | 951, 41 (43), 2.10, 0.28, 0.21 | 297, 0 (0), 2.67, 0.03, 0.01 | 10.4 |
| 13 | 3:0x59 N→S (darknut) | 910, 62 (68), 1.98, 0.35, 0.01 | 297, 3 (10), 2.66, 0.07, -0.06 | 5.2 |
| 14 | 3:0x69 N→cave (darknut) | 848, 107 (126), 2.11, 0.56, 0.54 | 294, 14 (48), 2.74, 0.43, 0.42 | 1.3 |
| 15 | 3:0x0f S→N (equipment-room) | 741, 50 (67), 1.80, 0.52, 0.26 | 280, 2 (7), 2.44, 0.14, 0.07 | 3.9 |
| 18 | 3:0x5a W→E (trap-room) | 691, 43 (62), 1.65, 0.27, 0.14 | 278, 2 (7), 2.39, 0.05, 0.03 | 5.3 |
| 19 | 3:0x5b W→E (darknut) | 648, 76 (117), 1.60, 0.42, 0.08 | 276, 5 (18), 2.38, 0.16, -0.04 | 2.6 |
| 20 | 3:0x5c W→N (darknut) | 572, 50 (87), 1.73, 0.26, 0.25 | 271, 4 (15), 2.46, 0.10, 0.10 | 2.6 |
| 21 | 3:0x4c S→E (trap-room) | 522, 32 (61), 1.62, 0.19, 0.10 | 267, 2 (7), 2.40, 0.04, 0.02 | 4.2 |
| 22 | **3:0x4d W→N (boss-manhandla)** | 490, **258 (527)**, 1.62, 1.13, 0.41 | 265, 84 (317), 2.40, 1.05, 0.24 | 1.1 |

(Steps 6, 16, 17, 23 lose nothing.) **The first three losses: Manhandla (258 runs of 1000, 527 per 1000 entering
against the planner's 317), 0x69's dash (107; 126 against 48), the last pass 0x5b W→E (76; 117 against 18)**, then
0x59 N→S (62), 0x5c and 0x0f (50 each). The last pass, round 34's first room (414 per 1000 entering), is now the
third: darknut's two continuations moved the loss to Manhandla.

**Manhandla by the hearts Link brings** (first visits; bombs on entering, placed, bomb hits on his parts, his dropped
bombs picked up, hits taken; a visit):

| | Hearts in | Entered | Won | Bombs in | Placed | Bomb hits | Picked up | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| models | ≤ 1 | 181 | 27.1% ± 3.3 | 3.80 | 1.74 | 3.04 | 0.21 | 0.73 |
| models | 1.5-2 | 204 | 56.4% ± 3.5 | 4.16 | 2.57 | 4.52 | 0.35 | 1.24 |
| models | 2.5-3 | 105 | 64.8% ± 4.7 | 3.68 | 2.59 | 4.94 | 0.39 | 1.61 |
| models | all | 490 | 47.3% ± 2.3 | 3.92 | 2.27 | 4.07 | 0.31 | 1.13 |
| planner | ≤ 1 | 31 | 35.5% ± 8.6 | 4.06 | 1.97 | 3.42 | 0.23 | 0.65 |
| planner | 1.5-2 | 67 | 58.2% ± 6.0 | 4.03 | 2.88 | 4.84 | 0.34 | 1.06 |
| planner | 2.5-3 | 167 | 78.4% ± 3.2 | 3.83 | 2.47 | 4.95 | 0.49 | 1.12 |
| planner | all | 265 | 68.3% ± 2.9 | 3.91 | 2.51 | 4.74 | 0.42 | 1.05 |

The models bring him 1.62 hearts (37% of the runs a heart or less), the planner 2.40 (63% at 2.5-3). Both bring the
same bag (3.9 bombs) and throw about as many (2.3 against 2.5). **What the route can still deliver**: the hearts
chain of round 34 (`r34d3_ledger.py`'s kernels) with every step before his room the planner's and the start the
models': 907 of 1000 runs reach him (the models 491) with **2.41 hearts** (15% at a heart or less, 63% at 2.5-3);
with his room the models' that is `d3` 53.6%. Every room before him the planner's, one at a time: 0x59 N→S +4.2,
0x6b (zol) +3.8, 0x5b W→E +3.6, 0x49 (zol) +3.5, 0x5b S→N +3.5, 0x4a (stalfos-keese-gel) +2.6, 0x69 +2.5, 0x0f +2.4,
0x4b (zol) +2.0; by family darknut +17.8, zol +8.1, stalfos-keese-gel +2.6, Manhandla's own room +0.6 (in the chain the
planner wins at his hearts about as often as the model at the low ones). The hits ratio names every zol room (0x7b
2.4, 0x6b 3.8, 0x4b 2.5, 0x49 10.4) and stalfos-keese-gel's 0x4a (2.4): all above twice the planner's.

```sh
triforce eval-batch r35d3-ledger --parallel 10 \
  --chain "base-d3: --route d3first --clips on --from 3_7cs_0 --stop-at step:24 --runs 1000 --first-seed 0 --act model --output target/r35/base-d3.jsonl" \
  --chain "plan-d3: ... --runs 300 --first-seed 0 --act temperature:0.5+relax:16+plan:16:1 --harvest target/r35/harvest-plan --output target/r35/plan-d3.jsonl" \
  --chain "harv-d3: ... --runs 1000 --first-seed 10000 --act model --harvest target/r35/harvest-models --output target/r35/harv-d3.jsonl"
python scripts/experiments/r35d3_ledger.py target/r35/base-d3.jsonl target/r35/plan-d3.jsonl
python scripts/experiments/r34d3_ledger.py target/r35/base-d3.jsonl target/r35/plan-d3.jsonl --last 23
```

### 2. Manhandla at the hearts runs bring: what the planner does that the model does not

The same entries both ways: 64 of the 478 entries into 3:0x4d of the models' harvest (seeds 10000-10999, their own
hearts and bombs, no RAM randomization; hearts in 1.52, bombs 4.17), 4 episodes each, `r32d3-manh` as the chain
plays it (`temperature:0.5+relax:16`) and the planner over it, every episode recorded with its decisions and played
frame by frame (`scripts/experiments/r35d3_manhandla.py`; Manhandla is one $3C object in five slots, a part's death
or health drop a bomb's when one of Link's bombs was exploding in the 24 frames before it; "fight" while a part
lives):

| 256 visits | won | hits a visit | hits a 1000 fight frames | fight frames a visit | parts killed (by bombs) | bombs placed / parts struck | within 16 / 32 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r32d3-manh` | 51.6% | 0.95 | 3.15 | 303 | 3.53 (3.53) | 2.38 / 4.50 | 4.1% / 23.4% |
| planner | 62.9% | 0.77 | 1.74 | 440 | 3.96 (3.94) | 2.61 / 4.83 | 4.4% / 22.9% |

| By hearts in (108 / 112 / 36 visits) | ≤ 1 | 1.5-2 | 2.5-3 |
|---|---:|---:|---:|
| won, model / planner | 38.0% / **55.6%** | 57.1% / 65.2% | 75.0% / 77.8% |
| hits a 1000 fight frames | 2.50 / 1.14 | 3.59 / 2.06 | 3.20 / 2.24 |
| fight frames a visit | 244 / 391 | 326 / 473 | 407 / 484 |
| first hit, frame median | 161 / 270 | 131 / 163 | 147 / 204 |

Both kill him with bombs (the sword kills no part; it only chips: 0.15 against 0.33 health drops a visit), place
the first bomb at the same moment (frame 90 against 93), throw as many before the first part dies (1.06 / 1.12) and
strike as many parts, stand as close for as long (within 32 px 23% of the fight). **What differs is the hits while
it does so, and the patience they buy**: the planner is hit at half the rate (1.74 a 1000 fight frames against 3.15),
so its fights last longer (440 frames against 303) and it outlasts him at a heart or less (55.6% against 38.0%). By the
decision executing at the hit: BOMB 58 of the model's 244 hits against 25 of the planner's 196 (Link standing to place
a bomb while a hand or a shot reaches him; 141 against 77 hits within 48 frames of a bomb placed), MOVE 164 / 154,
SWORD 19 / 14; by the nearest object: Manhandla's parts ($3C) 144 / 135, his shots ($56, a monster shot) 91 / 55. Where Link
spends the fight: the middle 50% against 40%, the planner more by the W/E walls (14% / 8%) and corners (7% / 3%).
Not the route's (no reserve: the bag is his, `drops_first`), not a reward habit (a hit costs its hearts; the
fight's objective is his death): foresight while bombing, which the planner's fights teach as demonstrations.

```sh
python scripts/experiments/r35d3_specs.py eval boss-manhandla 3:0x4d target/r35/manh-fight 64 target/r35/harvest-models/boss-manhandla --seed 35
export TRIFORCE_STATES_DIR=$PWD/target/r35/manh-fight/states F=$PWD/target/r35/manh-fight
ev() { echo "$1: --specialist $F/spec.yaml --checkpoint models/boss-manhandla/r32d3-manh/ckpt.pt --episodes-per-state 4 --seed 0 --clips on --act $2 --output $F/$1.json --replays $F/rep-$1 --streams decisions"; }
triforce eval-batch r35d3-manh-fight --parallel 10 --evaluate "$(ev model temperature:0.5+relax:16)" --evaluate "$(ev plan temperature:0.5+relax:16+plan:16:1)"
python scripts/experiments/r35d3_manhandla.py model=$F/rep-model:$F/model.json plan=$F/rep-plan:$F/plan.json
```

### 3. The trainings (stopped at the owner's checkpoint: nothing selected or measured on the chain)

Every training 244 iterations planned, `--parallel 8 --checkpoint-every 30 --demo-coeff 0.05 --sil-coeff 0.1
--stop-success 1.01`, from the family's `d3first` route run; harvested starts from the base team's `d3` harvest
(seeds 10000-10999) at the chains' hearts and bombs (`scripts/experiments/r35d3_specs.py`).

- **boss-manhandla** (`r35d3-manh-s351..353`, from `r32d3-manh`): every reset a harvested entry into 3:0x4d, half
  the models' (478) and half the planner's (265, twice each; `harvested_fraction` 1.0); demonstrations: the planner
  over `r32d3-manh` from 150 models' and 150 planner's entries, 2 episodes each (400 of 600 won, 17,474 rows).
  **Stopped**: s351 at iteration 58 of 244 (one checkpoint, it003694), s353 at 72 (it003694, it003724); s352 never
  started (it waited in the queue).
- **zol** (`r35d3-zol-s351`, the plain recipe) and the **hit-price arm** (`r35d3-zolhp-s351`: the zol yaml's
  existing `reward.heart_value.potential`, the price of a change of hearts in the run's odds V(step, hearts), raised
  from 20 to 40; nothing else differs): from `r34d3-zol-s341`, `harvested_fraction` 0.25 (the base team's handoffs
  into 0x4b, 0x49, 0x3d and main's zol handoffs of Dungeons 4 and 5); demonstrations: the planner from `3_6bs`,
  `3_49e`, `3_4bs`, `3_7be` (20 each) and 120 handoffs into 0x49 and 0x4b (2 each), 20,662 rows. **Both finished**
  (244 iterations, checkpoints it001730-it001940 and `last`); their selections (to 0x59's door, `--stop-at
  step:13`, seeds 2000-2999 and 3000-3999) were stopped before a chain played.
- **stalfos-keese-gel** (`r35d3-skg-s351`, from `r34d3-skg-s341`): `harvested_fraction` 0.25 (962 handoffs into 0x4a
  and main's Dungeon 1 and 4 handoffs); demonstrations: the planner from `3_4ae` (30 each, 90 of 90 won) and 90
  handoffs (2 each), 11,870 rows, with round 32's `stalfos-keese-gel.npz`. **Finished** (244 iterations,
  it002299-it002509 and `last`); its selection was stopped before a chain played.

No verdict: no run of this section was chosen or compared with its route run on a chain; `d3` and the first
milestone stand at the base team's (`d3` 23.2% on seeds 0-999), the hit-price arm has no result. Where to go on:
the Manhandla trainings from the start (the recipe above), then the shortlist in his room (every checkpoint on 160
harvested entries, 2 episodes each) and `select-checkpoint` on `d3` (`--from d3first_3_7cs_0 --stop-at step:24`);
the three finished runs' selections as queued (screen 2000-2999, confirmation 3000-3999, arrivals and hearts into
0x59), then `d3`, `d4`, `d1` and the game start to the D3 triforce on seeds 0-999 and a fresh set.
