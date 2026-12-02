# Training inputs

`scripts/training_inputs.py --preset 2.0.1.0 --preset 2.0.2.0 --preset 2.0.1.x-arms`

| run | code | network | final ckpt health | chain_hp table | demos | rehearsal |
|---|---|---|---|---|---|---|
| gen1-overworld/s1r2-c2-it000350 | gen11 b1595df1 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase/shooter | FLAGGED | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-walkers/s1r-c2-it000440 | gen10 4147d381 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-darknut/s1r | gen3 d611d444 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | 261125-gen4 | – |
| gen1-goriya/s1 | gen8 b0e67310 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-wizzrobe/s1c1368 | gen12 28337d73 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-others/s1r4 | gen7 ed5ac939 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-rooms/s1r3-c1 | gen9 a2cb9880 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-boss-manhandla/s1r | gen4 8511e429 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | – | – |
| gen1-boss-gleeok/s1r-c3 | gen7 ed5ac939 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | – |
| gen1-boss-aquamentus/s1r | gen4 8511e429 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | FLAGGED | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | – | – |
| gen1-boss-dodongo/s1r2 | gen5 f5b729a1 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | – | – |
| gen1-boss-digdogger/s1r3 | gen6 5bd3d3ed (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | – | – |
| gen1-boss-gohma/s1r | gen4 8511e429 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | – | – |
| gen1-ganon/s1r | gen3 d611d444 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase | FLAGGED | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-25)** | – | – |
| gen2-overworld/s1b | gen28 1fd20685 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-walkers/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-darknut/s1 | gen27 b1e11ff8 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | 261129-gen5 | – |
| gen2-goriya/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-wizzrobe/s2 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-others/s1-c1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-rooms/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-boss-manhandla/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-boss-gleeok/s1-c3 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-boss-aquamentus/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-boss-dodongo/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-boss-digdogger/s1-c1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-boss-gohma/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen2-ganon/s1 | gen26 d3a96425 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter/wizzrobe | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-29) and the route (2026-11-29)** | – | – |
| gen1-one/ppo-aqua-a9-lr3 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 33 keys; **rehearses keys an ancestor freed: boss-manhandla@d3first, ganon@d3first, patra@d3first, wizzrobe@d3first** |
| gen1-one/ppo-d3 | gen19 c26c8d56 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-floor3 | gen22 6b6310c1 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-hold | gen19 c26c8d56 (2.0.0.16) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-fade | gen22 6b6310c1 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-fade-vf005 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-hold | gen22 6b6310c1 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | NOT JUDGED ([Errno 2] No such file or directory: '/home/leculver/triforce-shared/runs/gen1-one/ppo-d3-own-hold/metrics.jsonl') | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-hold-b | gen22 6b6310c1 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-hold-vf005 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3-own-imitate | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3all-man0-reh3 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3all-own-fade-vf005 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×1.0, the default, every cache key outside --families: 28 keys |
| gen1-one/ppo-d67-a9-dighold | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 18 keys |
| gen1-one/ppo-d67-a9-free | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 18 keys |
| gen1-one/ppo-d7-a9-hold-s1b | gen25 e5a97227 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 25 keys |
| gen1-one/ppo-d7-a9-hold-s2 | gen25 e5a97227 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 25 keys |
| gen1-one/ppo-d7-a9-noaq-s1 | gen25 e5a97227 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 25 keys |
| gen1-one/ppo-d7-a9-noaq-s2 | gen25 e5a97227 (2.0.1.2) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 25 keys |
| gen1-one/ppo-d9-a8-free3 | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 25 keys |
| gen1-one/ppo-d9-a9-free | gen23 324fae71 (2.0.1.0) | hitnet 768 type/features/rel/threat/chase/shooter | healthy | 2026-11-20 a711de21; **older than the walk (2026-11-25) and the route (2026-11-26)** | – | target/s52/data/cache2 ×3.0, the default, every cache key outside --families: 25 keys |

## Tasks

| run | task | clips | harvested | curriculum | start states by walk |
|---|---|---|---|---|---|
| gen1-overworld/s1r2-c2-it000350 | ow-start@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 8 tracks, 0 untracked | 261125 ×8 |
| gen1-overworld/s1r2-c2-it000350 | ow-tektite@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×10 |
| gen1-overworld/s1r2-c2-it000350 | ow-leever@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 13 tracks, 0 untracked | 261125 ×12 |
| gen1-overworld/s1r2-c2-it000350 | ow-moblin@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-overworld/s1r2-c2-it000350 | ow-octorok@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×11 |
| gen1-overworld/s1r2-c2-it000350 | ow-zora@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 29 tracks, 0 untracked | 261125 ×27 |
| gen1-overworld/s1r2-c2-it000350 | ow-peahat@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-overworld/s1r2-c2-it000350 | ow-lynel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 14 tracks, 0 untracked | 261125 ×8 |
| gen1-overworld/s1r2-c2-it000350 | ow-ghini@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 5 tracks, 0 untracked | 261125 ×5 |
| gen1-overworld/s1r2-c2-it000350 | ow-boulder@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 4 tracks, 3 untracked | 261125 ×1 |
| gen1-walkers/s1r-c2-it000440 | gibdo@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 8 tracks, 0 untracked | 261125 ×8 |
| gen1-walkers/s1r-c2-it000440 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×24 |
| gen1-walkers/s1r-c2-it000440 | zol@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-walkers/s1r-c2-it000440 | like-like@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 11 tracks, 0 untracked | 261125 ×8 |
| gen1-walkers/s1r-c2-it000440 | vire@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-walkers/s1r-c2-it000440 | d2-rope@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 6 tracks, 0 untracked | 261125 ×6 |
| gen1-walkers/s1r-c2-it000440 | dodongo-crossing@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-walkers/s1r-c2-it000440 | moldorm@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 1 tracks, 0 untracked | 261125 ×1 |
| gen1-darknut/s1r | darknut@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 91 tracks, 0 untracked | 261125 ×18 |
| gen1-goriya/s1 | goriya@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-wizzrobe/s1c1368 | wizzrobe@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-others/s1r4 | wizzrobe@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-others/s1r4 | pols-voice@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-others/s1r4 | wallmaster@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-others/s1r4 | lanmola@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 3 tracks, 0 untracked | 261125 ×1 |
| gen1-others/s1r4 | patra@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-rooms/s1r3-c1 | equipment-room@d3first | OFF, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-rooms/s1r3-c1 | trap-room@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-boss-manhandla/s1r | boss-manhandla@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 1 tracks, 1 untracked | 261125 ×2 |
| gen1-boss-gleeok/s1r-c3 | boss-gleeok@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 5 tracks, 0 untracked | 261125 ×2 |
| gen1-boss-aquamentus/s1r | boss-aquamentus@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-boss-dodongo/s1r2 | boss-dodongo@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 4 tracks, 0 untracked | 261125 ×1 |
| gen1-boss-digdogger/s1r3 | boss-digdogger@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-boss-gohma/s1r | boss-gohma@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×1 |
| gen1-ganon/s1r | ganon@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×1, ganon- ×1 |
| gen2-overworld/s1b | ow-start@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 8 tracks, 0 untracked | 261129 ×8 |
| gen2-overworld/s1b | ow-tektite@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261129 ×10 |
| gen2-overworld/s1b | ow-leever@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 13 tracks, 0 untracked | 261129 ×12 |
| gen2-overworld/s1b | ow-moblin@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261129 ×18 |
| gen2-overworld/s1b | ow-octorok@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261129 ×11 |
| gen2-overworld/s1b | ow-zora@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 29 tracks, 0 untracked | 261129 ×27 |
| gen2-overworld/s1b | ow-peahat@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261129 ×7 |
| gen2-overworld/s1b | ow-lynel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 14 tracks, 0 untracked | 261129 ×8 |
| gen2-overworld/s1b | ow-ghini@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 5 tracks, 0 untracked | 261129 ×5 |
| gen2-overworld/s1b | ow-boulder@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 4 tracks, 3 untracked | 261129 ×1 |
| gen2-walkers/s1 | gibdo@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 8 tracks, 0 untracked | 261129 ×8 |
| gen2-walkers/s1 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261129 ×24 |
| gen2-walkers/s1 | zol@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261129 ×10 |
| gen2-walkers/s1 | like-like@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 11 tracks, 0 untracked | 261129 ×8 |
| gen2-walkers/s1 | vire@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261129 ×10 |
| gen2-walkers/s1 | d2-rope@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 6 tracks, 0 untracked | 261129 ×6 |
| gen2-walkers/s1 | dodongo-crossing@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261129 ×2 |
| gen2-walkers/s1 | moldorm@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 1 tracks, 0 untracked | 261129 ×1 |
| gen2-darknut/s1 | darknut@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 91 tracks, 0 untracked | 261129 ×18 |
| gen2-goriya/s1 | goriya@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 50 tracks, 0 untracked | 261129 ×18 |
| gen2-wizzrobe/s2 | wizzrobe@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 26 tracks, 0 untracked | 261129 ×19 |
| gen2-others/s1-c1 | pols-voice@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 3 tracks, 0 untracked | 261129 ×3 |
| gen2-others/s1-c1 | wallmaster@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261129 ×2 |
| gen2-others/s1-c1 | lanmola@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 3 tracks, 0 untracked | 261129 ×1 |
| gen2-others/s1-c1 | patra@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 16 tracks, 0 untracked | 261129 ×7 |
| gen2-rooms/s1 | equipment-room@d3first | OFF, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261129 ×18 |
| gen2-rooms/s1 | trap-room@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261129 ×7 |
| gen2-boss-manhandla/s1 | boss-manhandla@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261129 ×2 |
| gen2-boss-gleeok/s1-c3 | boss-gleeok@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 5 tracks, 0 untracked | 261129 ×2 |
| gen2-boss-aquamentus/s1 | boss-aquamentus@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261129 ×2 |
| gen2-boss-dodongo/s1 | boss-dodongo@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 4 tracks, 0 untracked | 261129 ×1 |
| gen2-boss-digdogger/s1-c1 | boss-digdogger@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 3 tracks, 0 untracked | 261129 ×3 |
| gen2-boss-gohma/s1 | boss-gohma@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 1 tracks, 0 untracked | 261129 ×1 |
| gen2-ganon/s1 | ganon@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 8 tracks, 0 untracked | 261129 ×1, ganon- ×1 |
| gen1-one/ppo-aqua-a9-lr3 | boss-aquamentus@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3 | boss-manhandla@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3 | darknut@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3 | equipment-room@d3first | OFF, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×1 |
| gen1-one/ppo-d3 | trap-room@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3 | zol@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-floor3 | boss-manhandla@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-floor3 | darknut@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-floor3 | equipment-room@d3first | OFF, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-floor3 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×1 |
| gen1-one/ppo-d3-floor3 | trap-room@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-floor3 | zol@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-hold | boss-manhandla@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-hold | darknut@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-hold | equipment-room@d3first | OFF, off_share 0.0 | 0.0 of 261124-gen2 | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-hold | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | off | 261125 ×1 |
| gen1-one/ppo-d3-hold | trap-room@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-hold | zol@d3first | on, off_share 0.0 | 0.0 of 261124-gen2 | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-fade | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-fade | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-fade | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-fade | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-fade | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-fade | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-fade-vf005 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-fade-vf005 | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-fade-vf005 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-fade-vf005 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-fade-vf005 | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-fade-vf005 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-fade-vf005-ent0 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-hold | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-hold | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-hold | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-hold | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-hold | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-hold | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-hold-b | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-hold-b | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-hold-b | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-hold-b | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-hold-b | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-hold-b | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-hold-vf005 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-hold-vf005 | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-hold-vf005 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-hold-vf005 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-hold-vf005 | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-hold-vf005 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3-own-imitate | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-imitate | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3-own-imitate | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d3-own-imitate | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×1 |
| gen1-one/ppo-d3-own-imitate | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3-own-imitate | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×6 |
| gen1-one/ppo-d3all-man0-reh3 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3all-man0-reh3 | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d3all-man0-reh3 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d3all-man0-reh3 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d3all-man0-reh3 | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3all-man0-reh3 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d3all-own-fade-vf005 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3all-own-fade-vf005 | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d3all-own-fade-vf005 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d3all-own-fade-vf005 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d3all-own-fade-vf005 | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3all-own-fade-vf005 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | darknut@d3first | on, off_share 0.0 | 0.67 of harvested | 91 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d3all-own-hold-man0-vf005 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d67-a9-dighold | boss-aquamentus@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-dighold | boss-digdogger@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-one/ppo-d67-a9-dighold | boss-gohma@d3first | on, off_share 0.0 | 0.67 of harvested | 1 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d67-a9-dighold | dodongo-crossing@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-dighold | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d67-a9-dighold | goriya@d3first | on, off_share 0.0 | 0.67 of harvested | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d67-a9-dighold | like-like@d3first | on, off_share 0.0 | 0.67 of harvested | 11 tracks, 0 untracked | 261125 ×8 |
| gen1-one/ppo-d67-a9-dighold | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d67-a9-dighold | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d67-a9-dighold | vire@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d67-a9-dighold | wallmaster@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-dighold | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d67-a9-dighold | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d67-a9-dighold | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d67-a9-dighold | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d67-a9-dighold | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-free | boss-aquamentus@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-free | boss-digdogger@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-one/ppo-d67-a9-free | boss-gohma@d3first | on, off_share 0.0 | 0.67 of harvested | 1 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d67-a9-free | dodongo-crossing@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-free | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d67-a9-free | goriya@d3first | on, off_share 0.0 | 0.67 of harvested | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d67-a9-free | like-like@d3first | on, off_share 0.0 | 0.67 of harvested | 11 tracks, 0 untracked | 261125 ×8 |
| gen1-one/ppo-d67-a9-free | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d67-a9-free | trap-room@d3first | on, off_share 0.0 | 0.67 of harvested | 7 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d67-a9-free | vire@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d67-a9-free | wallmaster@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d67-a9-free | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d67-a9-free | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d67-a9-free | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d67-a9-free | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d67-a9-free | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-hold-s1b | boss-digdogger@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-one/ppo-d7-a9-hold-s1b | dodongo-crossing@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-hold-s1b | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-hold-s1b | goriya@d3first | on, off_share 0.0 | 0.67 of harvested | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-hold-s1b | wallmaster@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-hold-s1b | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d7-a9-hold-s1b | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d7-a9-hold-s1b | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d7-a9-hold-s1b | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-hold-s2 | boss-digdogger@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-one/ppo-d7-a9-hold-s2 | dodongo-crossing@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-hold-s2 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-hold-s2 | goriya@d3first | on, off_share 0.0 | 0.67 of harvested | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-hold-s2 | wallmaster@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-hold-s2 | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d7-a9-hold-s2 | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d7-a9-hold-s2 | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d7-a9-hold-s2 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-noaq-s1 | boss-digdogger@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-one/ppo-d7-a9-noaq-s1 | dodongo-crossing@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-noaq-s1 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-noaq-s1 | goriya@d3first | on, off_share 0.0 | 0.67 of harvested | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-noaq-s1 | wallmaster@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-noaq-s1 | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d7-a9-noaq-s1 | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d7-a9-noaq-s1 | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d7-a9-noaq-s1 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-noaq-s2 | boss-digdogger@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×3 |
| gen1-one/ppo-d7-a9-noaq-s2 | dodongo-crossing@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-noaq-s2 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-noaq-s2 | goriya@d3first | on, off_share 0.0 | 0.67 of harvested | 50 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d7-a9-noaq-s2 | wallmaster@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d7-a9-noaq-s2 | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d7-a9-noaq-s2 | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d7-a9-noaq-s2 | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d7-a9-noaq-s2 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d9-a8-free3 | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d9-a8-free3 | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d9-a8-free3 | lanmola@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d9-a8-free3 | like-like@d3first | on, off_share 0.0 | 0.67 of harvested | 11 tracks, 0 untracked | 261125 ×8 |
| gen1-one/ppo-d9-a8-free3 | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d9-a8-free3 | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d9-a8-free3 | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d9-a8-free3 | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d9-a8-free3 | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |
| gen1-one/ppo-d9-a9-free | equipment-room@d3first | OFF, off_share 0.0 | 0.67 of harvested | 18 tracks, 0 untracked | 261125 ×18 |
| gen1-one/ppo-d9-a9-free | ganon@d3first | on, off_share 0.0 | 0.67 of harvested | 8 tracks, 0 untracked | 261125 ×1, ganon- ×1 |
| gen1-one/ppo-d9-a9-free | lanmola@d3first | on, off_share 0.0 | 0.67 of harvested | 3 tracks, 0 untracked | 261125 ×1 |
| gen1-one/ppo-d9-a9-free | like-like@d3first | on, off_share 0.0 | 0.67 of harvested | 11 tracks, 0 untracked | 261125 ×8 |
| gen1-one/ppo-d9-a9-free | patra@d3first | on, off_share 0.0 | 0.67 of harvested | 16 tracks, 0 untracked | 261125 ×7 |
| gen1-one/ppo-d9-a9-free | stalfos-keese-gel@d3first | on, off_share 0.0 | 0.67 of harvested | off | 261125 ×24 |
| gen1-one/ppo-d9-a9-free | wizzrobe@d3first | on, off_share 0.0 | 0.67 of harvested | 26 tracks, 0 untracked | 261125 ×19 |
| gen1-one/ppo-d9-a9-free | zol@d3first | on, off_share 0.0 | 0.67 of harvested | 10 tracks, 0 untracked | 261125 ×10 |
| gen1-one/ppo-d9-a9-free | boss-manhandla@d3first | on, off_share 0.0 | 0.67 of harvested | 2 tracks, 0 untracked | 261125 ×2 |

## Teachers held (the health check of the checkpoint each run held)

- gen1-one/ppo-aqua-a9-lr3: boss-aquamentus@d3first=gen1-boss-aquamentus/s1r@it675 w1: healthy
- gen1-one/ppo-d3: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-floor3: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-hold: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-fade: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-fade-vf005: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-fade-vf005-ent0: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-hold: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-hold-b: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-hold-vf005: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3-own-imitate: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3all-man0-reh3: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3all-own-fade-vf005: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w1: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d3all-own-hold-man0-vf005: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; darknut@d3first=gen1-darknut/s1r@it1831 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d67-a9-dighold: boss-aquamentus@d3first=gen1-boss-aquamentus/s1r@it733 w1: FLAGGED; boss-digdogger@d3first=gen1-boss-digdogger/s1r3@it733 w1: healthy; boss-gohma@d3first=gen1-boss-gohma/s1r@it733 w1: healthy; boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; dodongo-crossing@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it733 w0: FLAGGED; goriya@d3first=gen1-goriya/s1@it1831 w0: healthy; like-like@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; vire@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; wallmaster@d3first=gen1-others/s1r4@it1831 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d67-a9-free: boss-aquamentus@d3first=gen1-boss-aquamentus/s1r@it733 w1: FLAGGED; boss-digdogger@d3first=gen1-boss-digdogger/s1r3@it733 w0: healthy; boss-gohma@d3first=gen1-boss-gohma/s1r@it733 w1: healthy; boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; dodongo-crossing@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it733 w0: FLAGGED; goriya@d3first=gen1-goriya/s1@it1831 w0: healthy; like-like@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; trap-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; vire@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; wallmaster@d3first=gen1-others/s1r4@it1831 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d7-a9-hold-s1b: boss-digdogger@d3first=gen1-boss-digdogger/s1r3@it733 w1: healthy; boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; dodongo-crossing@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it720 w0: healthy; goriya@d3first=gen1-goriya/s1@it1831 w1: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; wallmaster@d3first=gen1-others/s1r4@it1831 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy
- gen1-one/ppo-d7-a9-hold-s2: boss-digdogger@d3first=gen1-boss-digdogger/s1r3@it733 w1: healthy; boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; dodongo-crossing@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it720 w0: healthy; goriya@d3first=gen1-goriya/s1@it1831 w1: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; wallmaster@d3first=gen1-others/s1r4@it1831 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy
- gen1-one/ppo-d7-a9-noaq-s1: boss-digdogger@d3first=gen1-boss-digdogger/s1r3@it733 w1: healthy; boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; dodongo-crossing@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it720 w0: healthy; goriya@d3first=gen1-goriya/s1@it1831 w0: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; wallmaster@d3first=gen1-others/s1r4@it1831 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy
- gen1-one/ppo-d7-a9-noaq-s2: boss-digdogger@d3first=gen1-boss-digdogger/s1r3@it733 w1: healthy; boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; dodongo-crossing@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it720 w0: healthy; goriya@d3first=gen1-goriya/s1@it1831 w0: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; wallmaster@d3first=gen1-others/s1r4@it1831 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy
- gen1-one/ppo-d9-a8-free3: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it733 w0: FLAGGED; lanmola@d3first=gen1-others/s1r4@it1831 w1: healthy; like-like@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
- gen1-one/ppo-d9-a9-free: boss-manhandla@d3first=gen1-boss-manhandla/s1r@it733 w0: healthy; equipment-room@d3first=gen1-rooms/s1r3-c1@it733 w1: healthy; ganon@d3first=gen1-ganon/s1r@it733 w0: FLAGGED; lanmola@d3first=gen1-others/s1r4@it1831 w1: healthy; like-like@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; patra@d3first=gen1-others/s1r4@it1831 w0: healthy; stalfos-keese-gel@d3first=gen1-walkers/s1r-c2@it440 w1: healthy; wizzrobe@d3first=gen1-wizzrobe/s1c1368@it1831 w0: healthy; zol@d3first=gen1-walkers/s1r-c2@it440 w1: healthy
