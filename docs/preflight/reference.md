# Preflight reference: what 2.0.1.0's and 2.0.2.0's runs consumed

The summaries [training-preflight.md](../training-preflight.md) compares against (P2, P7, P11), read off
[`inputs.md`](inputs.md). Regenerate `inputs.md` from a 2.0.2.0-era worktree (r41-int or later; about three minutes):

```
triforce job run --priority 1 --agent A --task T --subtask inputs --desc "preflight reference: inputs" --timeout 30m -- \
  .venv/bin/python scripts/training_inputs.py --preset 2.0.1.0 --preset 2.0.2.0 --preset 2.0.1.x-arms \
  --out docs/preflight/inputs.md
```

## The teachers' inputs (P2)

| input | 2.0.1.0's fourteen teachers | 2.0.2.0's fourteen teachers |
|---|---|---|
| start states' walk | 261125 for every door (Ganon's 9_32s from the r29 Ganon rule) | 261129 for every door (9_32s from walk58's Ganon rule) |
| harvested starts | `harvested_fraction` 0.0 everywhere (snapshot 261124-gen2 on disk, not drawn) | the same |
| curriculum off | stalfos-keese-gel, ow-tektite, ow-octorok, boss-gohma, ganon | stalfos-keese-gel, ow-tektite, ow-octorok |
| declared untracked doors | boss-manhandla 1, ow-boulder 3 | ow-boulder 3 |
| demonstrations | darknut: `261125-gen4` | darknut: `261129-gen5` (r46, action schema 4, observation 11) |
| `chain_hp.d3first.json` (aquamentus, digdogger, wallmaster at 1.0; ganon, like-like, vire, wizzrobe, patra at 0.5) | 2026-11-20 `a711de21`, older than its walk (2026-11-25) and route (2026-11-26) | the same table, older than its walk (2026-11-29) and route (2026-11-29): 37 chains of the route's first order (before 2.0.0.5's reorder, Nov 22) on the walk before 261125 (M22) |
| 2.0.1.x's PPO arms | own arrivals at 0.67 of resets, the arm's own harvest; walk 261125 | (not yet run) |

Every row of each version is one walk and one snapshot.

## The 2.0.1.x arms (P7)

| run (arm) | `--families` | rehearsal (`--rehearse-keys`) | teachers held at weight 1 |
|---|---|---|---|
| `gen1-one/ppo-aqua-a9-lr3` (a1) | boss-aquamentus | the default: 33 keys, **4 an ancestor freed (boss-manhandla, ganon, patra, wizzrobe)** | aquamentus it675: healthy |
| `gen1-one/ppo-d9-a8-free3` (arm 9, 2.0.1.2) | 9 keys, 4 free (weight 0) | the default: 25 keys, none freed before | all healthy (ganon it733, flagged, at weight 0) |
| `gen1-one/ppo-d67-a9-free`, `-dighold` | 16 keys, 6 and 5 free | the default: 18 keys | **boss-aquamentus s1r it733: FLAGGED** |
| `gen1-one/ppo-d7-a9-noaq-s1/s2` (arm 13) | 9 keys, 5 free | the default: 25 keys | all healthy (ganon it720) |
| `gen1-one/ppo-d7-a9-hold-s1b/s2` (arm 14) | 9 keys, 4 free | the default: 25 keys, none freed before | all healthy (ganon it720) |

Arms 9-14 also rehearsed cache2, whose boss-aquamentus and ganon labels came from the collapsed checkpoints (M14);
`training_inputs.py` cannot see a cache's labelling teachers, `check_cache` can (r41-int).

## The ships' health (P11)

| ship | today's health check of the shipped checkpoint |
|---|---|
| 2.0.1.0: `gen1-boss-aquamentus/s1r` | **FLAGGED** (1x35 from it678) |
| 2.0.1.0: `gen1-ganon/s1r` | **FLAGGED** (9x42 from it722; it720 healthy) |
| 2.0.1.0: `gen1-overworld/s1r2-c2-it000350` | **FLAGGED** (from it250: tracks 0:0x2f:cave/S and 0:0x47:cave/S at curriculum success 0.00, ow-start and ow-zora starved; M19) |
| 2.0.1.0: the other eleven | healthy |
| 2.0.2.0: all fourteen | healthy |

One ship: `python -m triforce.lab.health NAME/RUN`.
