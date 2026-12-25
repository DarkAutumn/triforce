# The spoil aid: a teacher aid at labelling time

The spoil aid is a teacher aid and a test tool, never the full model's: on a decision with a live weapon bomb, the
swings that would spoil that bomb's catch are taken out of a teacher's choices. Stage 2's recorder uses it to label
(`--spoil-aid`), and `triforce evaluate` uses it to test a teacher (`--act ...+spoil`). It plays no version's games:
`eval-chain` refuses it, and `eval-batch` refuses it in chains and allows it in `--evaluate` / `--acts` only with
`--teacher-aid`.

## Why (the lead, Dec 22)

SpoilWhy's report (Dec 22: why 2.0.6.0's teachers spoil their own bombs) found that they still swing into their own
fuses:

- The spoil charge (`docs/bomb-proximity.md` §8) lands on the right step at about −1.0, but it is paid about 4 times in
  a 14,742-step iteration.
- The demonstrations' spoil check (`SpecialistEnv::check_spoil`) fails on a swing inside 86-93% of the reward-spoiled
  bombs, and inside 1-3% of the unspoiled ones.
- At each bomb's first swing that the check fails, stepping away beats the swing in 83-88% of cases.

The owner's rule (Dec 12) is that the full model gets no engine-side corrections or masks of valid plays: "It would be
fine for teachers to have something like that". Stage 2's student copies each teacher's action distribution
(`teacher_joint`) on recorded states. So the aid edits the teacher's distribution, not the student's options:

- **The student's observation and mask are unchanged.** Every valid play is still offered.
- **The student learns the teacher's corrected preference.**

## What it does

- **When it runs.** At a decision where one of Link's live bombs is a weapon bomb and the mask offers a swing; otherwise
  nothing is played and the row is the row a recording without it would make.
  - A weapon bomb is in its fuse or blast, and its look-ahead prediction holds a target still to land, not charged
    already.
  - It was laid in reach of no shut route wall (`Prediction::wall`). Wall bombs are left alone.
- **The candidates.** Every legal SWORD and BEAMS, plain and SPLIT, and every ARROW: at most 20 joint actions, the
  touches `Credit::swung` records (`env::specialist_env::spoil_aid_actions`, `_native.SPOIL_AID_JOINTS` in the same
  order). BOMB, CANDLE, BOOMERANG, FOOD, MOVE and WAIT are never vetoed.
- **The verdict** (`SpecialistEnv::spoil_candidates` opens a decision, `spoil_judge` judges one candidate). The
  candidate is played from the decision's state and then no input until those bombs have ended (`swing_window`, as
  `check_spoil`; at most 160 frames; under `LookAhead::All`; undone). It is vetoed when either holds:
  - **Its own step carries the reward's swing-step charge** on a weapon bomb (`Credit::spoiled`, an `EarlySpoil` not
    at a wall): a target the bomb would have caught with no swing, and now misses (`Change::relook`). The lead, Dec 22:
    the aid refuses what the reward charges, by the critic's own per-target judgement, so the two can't drift apart.
    Every charged swing is vetoed (`tests/test_spoil_aid.py`, on recorded arrivals at 5x05 and 3x59).
  - **Or a weapon bomb ends spoiled by this decision's swing** (`BombEnd::spoiled_by_swing` with a spoiler at this
    step: a beam in flight that touches on a later step), and the same window from a WAIT 8 leaves that bomb
    unspoiled. The WAIT window is played once per decision, and only when needed.
  - **The bomb's own miss is not the swing's.** This is 2.0.6.0's rule, `docs/bomb-proximity.md` §8.2.
  - **A swing that kills the target is no spoil.** The bomb then hurts nothing, which `check_spoil` calls "missed"; the
    aid doesn't use that rule.
- **Only what is needed is judged** (the lead, Dec 22: judging every candidate made the Olive Garden's aided play
  about 40 times a plain one; `pool::spoil_aid`). One window a candidate:
  - **Acting:** the drawn action first. If it is vetoed, the actor's alternatives in their rank until one isn't (a
    non-candidate passes unjudged). The alternatives are ranked by the decision's own rule and keys (Gumbel noise for a
    draw), so the replacement is the draw from the teacher's distribution with the vetoed actions taken out, as
    foresight's replacement is. The outcome is the one judging every candidate gives (`tests/pool.rs`).
  - **Labels:** the candidates in descending probability under the teacher (`Actor::probabilities`) until the
    probability left on unjudged ones is under 2% of the row (`SPOIL_LEFT`; per row in `spoil_left`). The vetoed joint
    actions get `-inf` in `teacher_joint` and the rest is renormalised (`lab.record.spoil_label`); an unjudged swing
    keeps its small probability.
  - MOVE and WAIT are never vetoed, so some mass always remains however much the teacher put on the vetoed swings.
    The mass taken out is kept per row (`spoil_mass`), so stage 2 can weigh or drop rows where the teacher had little
    left.

## Where

- **Recordings:** `EnvPool.rollout(spoil_aid='act'|'label')` (train pools, no search), through `ppo.Collector` and
  `lab.collect.MultiCollector(spoil_aid=True)`.
  - The teacher acting is 'act'.
  - A student acting in a correction round is 'label': its actions are kept, its teacher's labels edited.
  - `python -m triforce.lab.record --spoil-aid` and `scripts/experiments/r36_merge_record.py --spoil-aid` write it.
- **Each shard has:**
  - `spoil_vetoed`: int32 bits over `SPOIL_AID_JOINTS`; 0 means the row is untouched.
  - `spoil_mass`: float16, the teacher's probability taken out.
  - `spoil_left`: float16, the teacher's probability on swings left unjudged (under 0.02).
  - `spoil_replaced`: bool, the actor's draw was swapped.
- **The metadata:** `dataset.json` says `spoil_aid`, and the stage-2 `meta.json` counts the rows judged, edited and
  replaced, the mass taken out, the most left unjudged on a row (`left_max`), and the frames the windows emulated.
- **Plays:** the act-mode token `+spoil` (`policy::act::ActMode::spoil`), honoured by `Pool::play`'s decisions for
  specialist envs.
  - A replay's META records the act mode.
  - Each episode's info has `spoil_aid`: decisions judged, with a veto, replaced, by what (MOVE, WAIT, other), and
    frames.
  - A chain env refuses it (`ChainRunEnv::spoil_candidates`): it keeps no record of Link's bombs.

## Cost

One window a judged candidate (at most 160 frames, to the live bombs' ends), plus one WAIT window when the bomb-level
rule needs it, only on decisions with a live weapon bomb and a swing offered. Measured at 6d5323e0 (Dec 22, stage 2's
recorder flags, `--parallel 2`, 2,048 decisions): darknut@d3first[5x05] 7.0 ms a decision plain, 9.7 aided (94
decisions judged); vire@d3first 5.2 and 4.3 (5 judged). Whole arrivals at the Olive Garden, bombs live much of the
time, cost more: 300 aided 5x05 E arrivals took 232 s at `--parallel 2`, against 127 s plain at `--parallel 4`. The
deciding test's numbers are in `docs/decisions.md`, 2026-12-22 "The spoil aid", from BombProx's report of that day.

## What it leaves: the bomb's own misses

The aid stops a swing from spoiling a bomb's catch. It does not touch the bomb's own misses: a credited target that
walks off before the blast with no swing touching it. The reward charges those at the settlement, and a WAIT window
misses them as well, so the aid has nothing to remove. In the deciding test (walkers r1-it2166 from 2.0.5.0's
arrivals at 4x31 W, Dec 22) the aid cut the swing spoils from 16 to 1, and 12 of the 13 reward-spoiled bombs left were
the bomb's own misses. Those, and where the teachers lay their bombs, are the next thing to look at. The test's table
reports the two lines apart (the reward's spoils by a swing, and its spoils with no swing).

## Tests

- **Rust** (`crates/env/tests/demo_aids.rs`, the Olive Garden):
  - The Darknut held on the bomb by the clock, struck 28 frames before the blast: SWORD E is vetoed, SWORD W is not, and
    the machine is left as it was.
  - At every decision of the fuse where SWORD E is offered, the verdict is what the swing does when played (saved,
    swung, settled, loaded back): struck early the Darknut flashes out in time and is caught (no veto), struck later
    it flashes through the blast (vetoed); both are seen.
  - The same Darknut at half a heart, killed by the swing: no veto, though `check_spoil` fails it as "missed".
- **The act mode:** `+spoil` spellings (`policy::act`).
- **Python** (`tests/test_spoil_aid.py`):
  - The label edit.
  - With no live weapon bomb, a recording with the aid has every row bit-identical to one without it.
