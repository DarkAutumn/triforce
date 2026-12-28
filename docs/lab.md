# The lab: how experimental networks are trained, played and judged (round 36)

The program since Nov 21 (`docs/experiments/backlog.md` Track M) tries networks of other shapes, sizes and
observations, trained over several families at once with today's 51 networks as teachers. This is the machinery
they all run on: `triforce/nets/` (network classes), `triforce/nets/serve.py` (how a torch network acts in the
pool), `triforce/lab/` (multi-family training, teachers, datasets, the yardstick). Today's networks and their Rust
actor are untouched: the Rust actor stays the production path, and a winner is ported to it later.

## How an experimental network acts

Today the pool's envs act with `crates/policy`, a hand-written Rust copy of the one architecture
(`docs/rust-actor.md`). A new architecture must not need a port to be tried. Three ways were weighed, measured on
this machine (Nov 21; the machine shared, load average about 30; one `ZeldaPolicy`, zol's run, 866k parameters):

| Path | What it costs | Measured |
|---|---|---|
| (a) torch in Python computes actions for the pool's envs in batches | one rendezvous per decision; Python's GIL; batches as large as the envs waiting at once | torch CPU, one thread: 357 rows/s at batch 1, 2,064 / 2,548 / 4,767 at batch 8 / 16 / 64; torch CUDA: 438 at batch 1, 3,007 / 4,445 / 10,149 at batch 8 / 16 / 64 (copy back included) |
| (b) a generic exported graph run from Rust | TorchScript: libtorch (2 GB, its ABI tied to the torch version) linked into the module through `tch`; ONNX Runtime: the `ort` crate and its shared library, and every architecture exportable (today's isn't: `EntityEncoder`'s in-place padding mask, `aten::__iand_`, fails `torch.onnx.export`) | TorchScript on CPU, one thread, batch 1: 539 rows/s (frozen, optimised); ORT not measured (the export fails) |
| (c) the Rust copy for the standard shape, a slower generic path for the rest | nothing new for today's networks; (a) or (b) for the others | the Rust copy: 1,288 rows/s, one thread, batch 1 (0.31 ms on an idle machine, `rust-actor.md`) |

In the pool, playing a key's bench rooms on 10 envs (`python -m triforce.lab.bench speed`, the same states and seeds for
each path):

| Acting path | zol (4,126 decisions) | darknut (5,272 decisions) | Against the Rust actor |
|---|---:|---:|---:|
| Rust actor (`crates/policy`) | 885 decisions/s | 832 decisions/s | 1 |
| served, torch on the GPU | 147 (before the batching fix) | 235 | 3.5× slower |
| served, torch on the CPU (4 threads) | 4 (torch's default threads, before the fix) | 31 | 27× slower |

(Wall time from the pool's start, so the Rust actor's figure is mostly start-up: its true rate in play is higher.
Each path played the same decisions to the same successes: the served network computes the Rust network's
choices within float tolerance.) **The cost of the generic path is about 3.5× the Rust actor's time on the GPU**:
a 10-minute chain batch becomes 35 minutes, a 1,000-run segment chain a few hours; fine for the cheap tier and
training, a reason to port a winner before its full tier. Serve on the GPU; the CPU path is a fallback for tests.

**By envs, precision and size** (Nov 22, `bench speed --paths rust cuda cuda-half --parallel N`, the zol entry of the
bench; the machine shared, load average 40-45 on 20 threads, so the figures are noisy and wall time includes the
pool's start-up; decisions a second):

| Network | Path | 10 envs | 32 envs | 64 envs |
|---|---|---:|---:|---:|
| today's (zol's run, 866k parameters; 4,126 decisions) | Rust actor | 580 | 1,191 | 732 |
| | served, GPU, float32 | 217 | 419 | 469 |
| | served, GPU, float16 (`cuda-half`) | 200 | 307 | 275 |
| 4× (`ZeldaPolicy` hidden 704, 3.44M parameters, random weights; 15,091 decisions) | Rust actor | 764 | 1,045 | 1,096 |
| | served, GPU, float32 | 265 | 434 | 467 |
| | served, GPU, float16 | 246 | 317 | 474 |

More envs help the served path most (bigger batches: 217 → 469 a second); it takes 1.6-2.8× the Rust actor's time
at 32-64 envs and 2.7-2.9× at 10 (the Rust figures move with the load). A network four times the size costs no
more a decision on either path at these sizes: emulation, observation and the rendezvous dominate. **Half precision
never pays** (equal or slower: autocast's casts cost more than float16 saves on batches this small) and changes
some decisions (4,400 against 4,126 on the same seeds): leave `TRIFORCE_SERVE_HALF` off.

**CUDA graphs (Nov 22, on by default on the GPU; `TRIFORCE_SERVE_GRAPHS=0` turns them off).** The eager forward of
a served network costs about 4.5 ms whatever the batch (1 to 32 rows): Python and kernel launches, not arithmetic.
A chain that served four `hitshift` networks in Dungeon 3 kept its server thread busy 99.5% of the time and its
emulators waiting, at 3-4 of its 10 cores. The server now captures each network's forward once per batch-size
bucket (1, 2, 4, ..., 64; rows padded by repeating the last) and replays it: 0.67 ms at batch 1, 0.96 at 10, 1.36
at 32 (a `hitshift` of 2.4M parameters). The answers agree with the eager forward within 2e-5 (3,000 real batches
of four networks, no top-action change); a 20-run chain logging every decision matched the eager chain decision
for decision. A graph's first three replays are checked against the eager forward; a capture that fails or a
replay that disagrees serves that network eagerly from then on, with a warning. Recurrent networks stay eager. A
capture on the server thread and a learner's own GPU work on its main thread fail each other in every capture mode
(Nov 23, a darknut continuation's first rollout, f8def785), so a recording (`lab.record`) and `triforce.train` serve
eagerly (`serve.learner_process()`), and **the lab trainer captures only while nothing else uses the GPU** (Nov 25,
`serve.learner_process(graphs=True)`, round40.md "Where a teacher's time goes"): every bucket of a network at its
first batch (the training's first rollout, while the learner waits for it), never later; each later rollout copies
the new weights into the same served copy (`Server.serve_copy`), whose graphs read them in place. Its manifest
records it (`training.serve`); `TRIFORCE_SERVE_GRAPHS=0` serves eagerly as before. Since Dec 26 the
observations travel as packed rows: a game's thread packs its own (`ObsData::pack`), the server takes a network's rows as
one block into page-locked memory, one copy brings them to the GPU and the network reads its arrays there in place. The
lab trainer's server answers no hit logits (a training never reads them, a play's records do; `TRIFORCE_SERVE_HITS=1`
keeps them). A play's hit logits become probabilities on the game's own thread (`ExternalQueue::ask`), not on the
server's. A capture that fails, out of memory included, serves that network eagerly from then on with one
warning line; the captures' memory is logged (7 graphs, about 166 MB for the generation's 768-wide `hitnet`).
With graphs the batch window dropped from 5 ms to 1 ms, and on Dec 26 it went (docs/performance.md "One process"). The
measurement of Nov 22: the 200-run `d3first` chain from `3_7cs_0` with four
`hitshift` networks (106,936 decisions, every run identical across the three):

| Serving | Wall | CPU (cores) | Decisions a second |
|---|---:|---:|---:|
| eager, 5 ms window (before) | 537 s | 20.7 (idle threads spinning) | 199 |
| graphs, 5 ms window | 134 s | 4.2 | 798 |
| graphs, 1 ms window (the default until Dec 26) | 100 s | 11.0 | 1,068 |

**One index a served network (Nov 22).** `load_model(path)[0].to_native()` in a loop (`runner.Policies`) served
each copy under the id of a temporary that died at once; the next network often had the same id and replaced the
earlier one at its index, so a chain serving two or more torch networks could play one family's rooms with
another's network (2 processes of 3 when loading four; which family, random per process). A dead network's key is
now forgotten and its index is never handed to another network while anything can still ask for it
(`tests/test_lab_nets.py`). Unaffected: one served network per process (also loaded one after another, each arm
replacing the last), networks the Rust actor plays.

**A served network is freed once nothing holds it (Nov 27).** Indices were never reused and nothing was freed: a
bench or evaluation loop that loads its checkpoint per entry (`evaluate_specialist`: `to_native()` per load) kept
every copy and its CUDA graphs, and Stage52's job #2579 (a 768-wide hitnet) grew past 12 GB and died of CUDA OOM
after 5,320 of 5,980 episodes. Each `ExternalPolicy` now holds a lease on its index, shared by every pool actor
built from it (`pool::zelda::ModelLease`; `ExternalQueue.leases(model)` counts them). Once the network's key has
died (`serve_copy`'s default key: the network object) and no lease is left, the server drops the copy, its graphs
and recurrent states, and gives the index to the next new network. An index whose key lives (a training's learner,
an explicit key, a network handed to `Server.policy` itself: held there for the server's life) is kept as before.
A collection may run again inside itself (dropping a network runs another one's finalizer): each index is taken out
of the orphans before anything is dropped and freed once. Eight loads served, played and dropped in a row: one
index, nothing left served, the GPU memory allocated the same after each, every load's answer to a recorded batch
identical bit for bit and its plays' actions the same (`tests/test_lab_nets.py`, with the pool still playing after
its policy is gone and the reentrant collection). A short bench of a 768-wide hitnet (`gen1-darknut/s1r`, one
darknut entry six times, 2 episodes each): 1 network served and 19.0 MB allocated after every entry; before the fix
1 to 6 networks, 19.0 to 115.2 MB allocated and 90 to 408 MB reserved.

**Every server closed at exit (Nov 27).** Gen18's chain job #2626 (D4 from its entrance, 100 runs) played all its
runs, then died at exit with "terminate called without an active exception": the batch marked it failed and kept
only the `.tmp` output. The server's thread is a daemon; when the interpreter finalized while it was inside a
torch op, Python 3.12 ended the thread as it took the GIL back inside torch's C++, and C++ aborted the process.
Reproduced on the CPU: a pool of 8 envs still playing a 1024-wide network served beside two others, the process
exiting after 1 s: 7 exits of 10 aborted (exit code 134) and one hung. Now an `atexit` hook
(`serve._close_servers`) closes every live server and joins its thread before the interpreter finalizes (a pool
still playing fails its waiting envs: the process is ending): 18 exits of 18 clean, and
`tests/test_lab_nets.py` runs that process three times and asks for exit code 0.

**Chosen: (c) with (a) as the generic path.** A network the Rust actor knows (`ZeldaPolicy`) plays as before, bit
for bit (100 chain runs of `d3first` from `3_7cs_0`, seeds 0-99, today's networks: every run's record identical,
field for field, between main and this branch; again at 2.0.0.5 on the corrected route, between the route's branch
before and after main's lab was merged); any other `torch.nn.Module` with the interface below is served by torch from the Python process that owns
the pool. (b) was not built: it costs a heavy native dependency, every architecture must export (recurrent state
and attention masks are where exports break), and a single row through TorchScript is still slower than the batch
of 8–16 that (a) gets from the waiting envs. The Rust copy stays the reference: a winner is ported.

**How (a) works.** A worker that decides for a served network posts its env's observation to a queue
(`pool::zelda::external::ExternalQueue`) and waits; a server thread (`nets.serve.Server`) takes the rows pending for one
network at once, runs it on them and answers with the **raw head logits** and the value. The worker then picks
the action itself in Rust from those logits (`policy::logits::Heads::act`): the masks, the forced-kind rule, heads
that don't apply, the act modes (`temperature:0.5+relax:16`, `sample`, `argmax`, `floor`, `topp`, `escape`, `low`,
...) and the keyed Gumbel noise of (job, decision) are the Rust actor's code, so a served network plays exactly like
the Rust actor given the same logits (`crates/policy/tests/policy.rs`
`acting_from_logits_is_acting_with_the_policy`; `tests/test_lab_nets.py`: serving the Rust network's own logits
plays the same runs as the Rust actor, run for run, in three modes). A served torch network computes its logits
in another order than Rust, so it plays the same seeds within float tolerance, not bit for bit (replays record
inputs and verify regardless). Batches: one env per worker thread (pools with a served network use as many threads
as envs; a waiting thread costs no CPU), the server takes what is pending, up to 64 rows, as soon as fewer than two
batches are under way on the GPU (`IN_FLIGHT`): the next one's rows gather while the card computes. With no env active
the server thread blocks until a request comes (`IDLE_SECONDS`; Nov 23: it used to wake ten times a second on a 0.1 s
timeout).
`EnvPool.play` and `EnvPool.rollout`
take Rust and served policies in one list (`HybridActor`), so a chain can play an experimental network for some
families and today's for the rest. Foresight (`guard`, `plan`) tries a served network's actions as a Rust one's
(Dec 25, for `triforce.relay`'s stopped doors). Not for served networks: search, recorded distributions and action
replays (refused when the pool starts).

**Recurrent state, per env.** Each env's actor scratch has a slot; the server keeps a recurrent network's state per
(network, slot), starts it over at a job's decision 0 or a new job, and a bootstrap value request (a truncation)
reads it without advancing it (`tests/test_lab_nets.py`). Training it: "Memory" below.

Devices: `$TRIFORCE_SERVE_DEVICE` (`cpu` | `cuda`; default cuda when present). During training the served copy
shares the learner's GPU.

## Adding a network

A network class lives in `triforce/nets/<name>.py`, subclasses `nets.base.LabNet`, and registers itself:

```python
from . import register
from .base import Heads, LabNet

@register
class MyNet(LabNet):
    arch = 'mynet'                                  # the name checkpoints carry (model_config['arch'])
    defaults = {'hidden_dim': 512}                  # every setting it takes, with its default

    def __init__(self, config: dict):
        super().__init__(config)                    # self.config: defaults + given settings + arch + obs_spec
        ...                                         # layers; self.config.obs_spec is the observation layout

    def heads(self, obs: dict, state=None):         # obs: key -> tensor [B, ...] (observation.py), on self's device
        ...
        return Heads(kind=...,       # [B, 11] logits
                     direction=...,  # [B, 11, 8]: row k = the direction head given kind k
                     duration=...,   # [B, 11, 4]: row k = the duration head given kind k
                     value=...,      # [B]
                     aux={}), None   # aux: anything for its own losses; None: the new state (no memory)

    def initial_state(self, batch):  # only a network with memory: [batch, ...]
        return None
```

and `from . import mynet` at the end of `triforce/nets/__init__.py`. That is all: masks, sampling, act modes,
log-probs, entropies, the joint distribution, `evaluate`, `get_value`, `joint_log_probs`, checkpoints
(`registry.save_checkpoint` / `load_model`), evaluation, chains, training and the bench come from `LabNet` and
the logits. Heads whose direction and duration don't depend on the kind repeat one row 11 times. The observation is
`observation.py`'s (schema 7: schema 6's keys plus the per-entity `entity_rel` and `entity_contact`, which only the
networks that ask for them read; `docs/architecture.md` "Observation").
`triforce/nets/wide.py` is the worked example (today's encoders, wider towers). Test it like
`tests/test_lab_nets.py` `test_architectures_side_by_side_save_load_and_play`.

`ZeldaPolicy` also answers `heads` (so it can be served; `tests/test_lab_nets.py` checks that its logits give
its own `evaluate` and `joint_log_probs`). A checkpoint without `model_config['arch']` is a `ZeldaPolicy`; old and
new checkpoints load side by side: the architecture is part of what decides whether a checkpoint loads
(`registry.schema_problem`, AGENTS.md "Versioning"), and a new one is a new `arch` name.

## Several families in one run

```
python -m triforce.lab.train --name zol-skg --families zol@d3first stalfos-keese-gel@d3first --state-route d3first \
    --parallel 8 --iterations 80 --load models/zol/r79b-zol --teacher-coeff 1.0 --teacher-hold 20 \
    --teacher-fade 60 --seed 36
```

- `--families KEY[=YAML]`: a family (`zol`) or a route's own run (`zol@d3first`, the wood-sword half) with its task
  yaml when it isn't the family's (`zol@d3first=path/zol.yaml`). Without one, a route part reads
  `specialists/<route>/<family>.yaml` when it exists (`lab.collect.task_yaml`): the 34 `specialists/d3first/`
  files, one a family of the route, are the generation's tasks (round40.md "The generation's tasks"); 21 began as the
  wood-sword runs' tasks rebuilt from round 34's recipe (the family's yaml with `state_routes: [d3first]`,
  `ram_randomization.chain_hp: 1.0`, `harvested_fraction: 0.3`; the files each run trained on lived in worktrees
  that are gone, and some runs also narrowed the rooms). Each yaml stays its task: rooms, start states,
  hp and item randomisation, masks, rewards, `max_steps`, curriculum (its progress in `<run>/tasks/<key>/`),
  harvested starts (`harvested_fraction`: drawn as in `triforce train`, `tests/test_lab_memory.py`).
- Every family has its own `EnvPool` and collector; `--parallel` envs are split by `--shares KEY=W` (default
  equal), at least one a family, fixed for the run. The learner trains on all rows at once (`lab.collect.BufferSet`).
- Metrics: the merged ones plus `family/<key>/<metric>` for every rollout metric, `family/<key>/rows_share`,
  `family/<key>/hits_taken_per_episode` (the decisions on which Link lost health over the episodes the rollout
  ended: the bench's hits a visit, in training) and `family/<key>/reward_abs_max` (the largest absolute reward one
  of the family's steps was paid in the rollout; `charts/reward_abs_max` over all of them: the largest real step
  seen is 22.5, and one beyond 100 is a reward term gone wrong, `docs/architecture.md` "The step bound")
  (`metrics.jsonl`; the log line prints each family's success).
- `--arch NAME --arch-config JSON` for a fresh network of another class; `--load CKPT` to start from a checkpoint.
- The run is `<models>/<name>/<run-id>`; every member family gets a link `<models>/<family>/<run-id>` to it. So
  `triforce promote zol <run>` (and `--route d3first` for a route part), `triforce evaluate` per family,
  `eval-chain`, `select-checkpoint`, `triforce list` and the run's `version` work unchanged, and `runner.Policies`
  loads a run that several keys name once.
- As in `triforce train`: `--checkpoint-every N [--checkpoint-keep K]` (numbered checkpoints `<run>/checkpoints/
  it<N>/`, `select-checkpoint FAMILY RUN` reads them through the family's link), `--demos FILE... --demo-coeff C`
  (PPO with a network without memory), `--stop-success X --stop-patience N` (every family's own `EarlyStop` must
  hold, then an evaluation of each family, `CONFIRM_EPISODES` episodes a seed state, must reach X; logged
  `family/<key>/balanced_success_rate`; without `triforce train`'s hearts and bombs plateau rules).
- Not supported in a lab run (absent): PLR, search, best-of-N, SIL, PPG, the entropy and shaping anneals, the hearts
  and bombs plateau stop rules. None of them was needed by a family trained from scratch to reach its promoted
  network in round 40's zol check (round40.md "The lab trainer for the generation's teachers").

### Groups of families (the generation's teachers)

Another route's own teachers are in `triforce/groups.<route>.yaml` (`groups.hundred.yaml`), their names starting with the
route's, by which `--group` finds the file.

`triforce/groups.yaml` names each teacher of the fresh generation (2.0.1.0) and its members, each a policy key
`family@d3first` (its task: `specialists/d3first/<family>.yaml` where there is one, else the family's), with optional
env shares by member: four groups (`overworld`, `walkers`, `others` of Pols Voice and Lanmola, `rooms`), four families
alone (`darknut`, `goriya`, `wizzrobe`, and `patra` from the generation after 2.0.6.0), the room teachers (Wallmaster's
two rooms, `wallmaster-7x0d` and `wallmaster-1x45`; the Olive Garden, `darknut-5x05`, from 2.0.6.0; 7x1b W,
`goriya-7x1b`, after it, on `experiments/r45/goriya-7x1b.yaml`: the fight for its bombs and the crossing) and the seven
bosses, one teacher each (`boss-manhandla`, `boss-gleeok`, `boss-aquamentus`, `boss-dodongo`, `boss-digdogger`,
`boss-gohma`, `ganon`). A member may be a room slot's key,
`family@d3first[ROOM]` (2.0.5.0, the owner, Dec 13: "just split out those two rooms into their own trainers. We fight
this battle every time"): the teacher trains that room alone (`lab.collect.room_task`: the task's rooms, and with them
its seed states and harvested arrivals, cut to it; its demonstrations stay the task's) and its run plays the team's
room slot. A room member may sit beside its whole family in another teacher (2.0.6.0, the owner, Dec 20: "Yes split
olive garden this run"): it takes that room from the family's teacher, which names it among its `rooms_elsewhere`
(`lab.groups`; the run's manifest records them) and trains the family's other rooms alone (`lab.train --group` hands
them to `room_task` as keys beside its own). The harvest splits by room as the seed states do: a task draws the
harvested arrivals of its rooms alone (`env::start_states::harvested_file_drawn`; every family's harvest holds only its
rooms',
so a task whose rooms are not cut draws as before). A teacher's `tasks:` gives a member a task file other than its own
(`wallmaster-7x0d` keeps 2.0.4.0's 7x0d recipe, `experiments/r44/wallmaster-7x0d.yaml`: the flush starts, hands out
of the E, N and W walls; `darknut-5x05` has none, darknut's own task exactly); `--task KEY=YAML` on the command line
overrides it. A team spec's `+@GROUP=FAMILY/RUN` fills the slots of the group's members as the file names them now (a
room member's: its room slot alone, which plays its room over the family's slots): when a family leaves a group, a run
trained with it there serves it only by its own slot (the Wizzrobes after Nov 27:
`+@others=gen1-others/s1r4+@wizzrobe=gen1-others/s1r4`; without the second, their slots keep the base team's run).
Every tool that resolves such a spec says on stderr which slots each `@GROUP` filled (`triforce: team SPEC:
@others=... fills N slots (this checkout's groups.yaml): ...`). `lab.groups.load()` reads and checks it (a member on
another route, a family in two teachers or a room in two, two members of one family in a teacher, a room the family
does not play, a share or task of no member, a name with `+` are refused); `tests/test_lab_groups.py` holds every step
`_native.route_steps('d3first')` names to exactly one teacher (the one holding its room, else its family's) and loads
every member's task with and without `--state-route d3first`.

The file also pins the network the generation trains, once for every teacher (the owner, Nov 24: 768 wide
everywhere; the lead's pins):

```yaml
network:
  arch: hitnet
  arch_config: {tokens: [type, features, rel, threat, chase], feed: true, room: true, hidden_dim: 768}
  aux: [hit=hit:0.5]
  try_others: "4:0.25"
```

(4,960,388 parameters.) A teacher may override a key with its own `network:` (`arch_config` key by key; another
`arch` takes none of the file's `arch_config`). So `--group NAME` alone trains the pinned recipe:

```
python -m triforce.lab.train --name gen-rooms --group rooms --parallel 8 --iterations 977 --checkpoint-every 61 \
    --seed 1
```

`--group NAME` is `--families <its members> --state-route <its route>` (refused beside `--families` or another
`--state-route`; `--shares` overrides a member's share) with the group's `--arch`, `--arch-config`, `--aux` and
`--try-others` (`lab.train.apply_network`). Any of those four given on the command line overrides the file
(`--arch-config` key by key over the file's, all of it for another `--arch`), and the run prints one line naming what
it changed: `[lab] --group rooms: the command line overrides the group file's arch_config.hidden_dim 768 -> 256`.
The manifest records each key's source (`networks.student.sources`: `group file`, `command line` or `default`) and
the file's block (`task.group.network`), so `triforce manifest diff` between a run from the file and one with an
override names the key. A group file without the block, and `--families` without `--group`, train as before
(`zelda`, no auxiliary target, no look-ahead unless given). `--state-route` keeps each task's curriculum settings, its
`untracked` declaration among them (until Nov 24 `route_only` dropped it and refused such a task).

A teacher is judged in chains while it still trains (round 41): each numbered checkpoint becomes a sealed run of its
own (`triforce store checkpoint gen1-walkers/s1@it228`, `<run>-it000228`; the open run is only read), which
`triforce eval-batch NAME --teacher walkers=gen1-walkers/s1@it228` (or `@latest`) plays, and `triforce judge
checkpoints walkers=gen1-walkers/s1 --dungeons d3 --runs 300 --plan` gives one short job a checkpoint and scope,
then the table by iteration when run again (`docs/architecture.md` "A teacher's numbered checkpoints judged").

### A teacher's health

Built Nov 28 (TeacherCheck58), from the owner's question that day: "Should we also be checking teachers for random
walks (aimless walking) before training the full models? I.e. not just success rate, but wasted movement may need to
be a secondary metric we check when accepting which iteration to use for a teacher." Two of 2.0.1.0's fourteen
teachers shipped a final checkpoint taken after a collapse in its last 5-8% of iterations (round40.md §7d):
`gen1-boss-aquamentus/s1r` (1x35 from it678: Link wanders ~10 s after the kill in every network since) and
`gen1-ganon/s1r` (9x42 in its last 12 iterations). Success alone hid both: Link still finished the room, slowly.

**What training logs.** Every iteration, per family and start room: success (`room/<room>/<entry>/success_rate`),
the linger tail (`linger/room/<room>/tail_frames`, frames since the last progress at the episode's end) and, new:
the measured episodes and the long ones, `linger/room/<room>/episodes` and `.../long_tail_episodes` (a tail above
`metrics.LONG_TAIL_FRAMES`, 10 s); where a boss died, the time from the kill to the episode's end and to the heart
container (`.../kill_episodes`, `.../after_kill_frames`, `.../long_after_kill_episodes` above 10 s,
`.../kill_to_item_frames`: the linger summary's kill and container times, the round40 §7d measure); and the aimless
frames an episode (`aimless/room/<room>/frames`, `.../episodes`, `.../long_episodes` above 5 s, and `aimless/frames`:
the terminal info's `aimless`, the episode's room visits' `zelda::aimless` summed, the definition the chains' and the
bench's `aimless_frames` use).

**The judge.** `python -m triforce.lab.health RUN [--window 30] [--episodes 100] [--at IT ...] [--json] [--write]`
(RUN a run dir, a store run `FAMILY/RUN` or a `ckpt.pt`; exit 1 when the final checkpoint is flagged; a run still
training is judged against its planned length, "A training's health as it trains" below). Per family and
start room, the window ending at each saved checkpoint (the numbered ones and the final) against the room's level,
**the best so far**:

- the window: the last iterations holding 100 of the room's episodes, at most 30 iterations; a room with fewer than
  20 there widens to 100 iterations, and one without 20 even then is listed as **not judged** (in `health.json`, the
  report and every consumer's line), never silently healthy. A fixed 30-iteration window reads Ganon's 12-iteration
  collapse as 0.87 success against 0.97, and the rooms teacher's trap room 4x11, which collapsed at it682-720 and was
  perfect again from it722, as 0.70 against 1.00 at it733: one size flags both or neither;
- the level: over the windows that end at the checkpoint or before and begin after the run's first 30%. Against the
  run's best over all its iterations a run still learning reads as collapsed until it peaks (digdogger, gleeok and
  rooms: 16-58% of their late iterations flagged, FableHealth's review); against the best so far only a fall from
  where the run had been is flagged;
- **rates**, Wilson-tested at z 2.5: success is flagged when the window's upper bound is more than 0.15 below the
  best lower bound; the long-episode shares (tail, after the kill, aimless) when the window's lower bound is more than
  0.15 above the best upper bound. A rate's bounds carry its own noise, so a sparse room and a heavy-tailed measure
  flag no more often than a busy one (z 2.5: binomial noise alone in a room of 3 episodes an iteration flagged none
  of five seeds' late iterations);
- **means**, for runs from before the long-episode counts (gen1's): the linger tail by room and the family's
  `waste_frames_per_episode` (the rows' aimless waste), flagged above 4 × the median so far + 600 frames (10 s). A
  windowed mean of a heavy-tailed tail moves with a few timeouts: at 3 × the lower quartile + 5 s, wallmaster 7x0d
  (success unchanged) was flagged in 84 of 550 windows.

**Curriculum tracks and starved families** (2.0.2.x, CaveFix60). `gen2-overworld/s2` trained 1831 iterations with
two curriculum tracks, `ow-start` 0:0x2f:cave/S and `ow-zora` 0:0x47:cave/S, at 0 success (a start after the take-any
cave's heart container was judged as having taken the other ware: `check_cave_waypoint`'s heart baseline), their
curriculum stuck at the last point and their families at 1/20 of the others' episodes, and the check said healthy: it
judged room starts only. Absolute flags now judge them too, each over a window of iterations that begins after the
run's first 30%:

- a **track** (family, start room and entry: `room/<room>/<entry>/curriculum_episodes` and `curriculum_success_rate`)
  with 20 curriculum starts in its last 100 iterations, flagged under 0.05 success; where the run logs
  `.../curriculum_point` (the starts' mean point / track length, logged from 2.0.2.x), flagged when no iteration of
  its last 200 has a mean point below the first's (the point never moved);
- a **starved family**: its episodes an iteration (room and curriculum starts) over the last 100 iterations under
  0.15 × the median of the run's families (a run of one family has none).

Calibrated on the gen2 runs (CaveFix60): `gen2-overworld/s2` is flagged at its 12 checkpoints from it684 (both tracks
at 0.00 of ~270 starts; both families at 0.045-0.05 × the median, a 3× margin under 0.15); no other gen2 run is
flagged by them (the nearest: boss-gleeok/s1 4:0x13/W at 0.22 success, rooms/s1-c1's equipment-room at 0.30 × the
median, others/s1's patra at 0.31, walkers/s1's like-like at 0.35, twice the line; 1/4 left them 0.05 above it). No
gen2 run logs the point yet: that row is uncalibrated.

**A run that never learns** (2.0.5.1). `gen5-ow-boulder/c1` rolled back every one of its 300 updates (PPO's KL guard,
`losses/kl_rollback`: approx_kl 0.23 against its limit, the demo coefficient 0.2), so its network never moved, and it
read **healthy** (0x17 success 1.00 of 143 episodes at it300: the room is easy). Now a share of rolled-back
iterations above 0.5 over any 20 consecutive iterations the run logged is a **COLLAPSE** (`health.ROLLBACK_WINDOW`,
`ROLLBACK_SHARE`): every checkpoint from the end of the first such window is flagged whatever its rooms say, for
every family the run trained (the run's, not a room's), the line names the iterations (`COLLAPSE (never learning):
losses/kl_rollback 1.00 > 0.5 of 20 consecutive iterations, it1-300`), and the run's verdict is `collapse` (exit 1).
Checked on the store: `gen5-ow-boulder/c1` is a collapse at it1-300; `gen5-ow-start/c1` (4 of 300 rolled back, 1.3%)
is healthy.

**A run frozen on the KL rollback** (2.0.6.0, Dec 22). A rolled-back update restores the weights and the optimizer
(`triforce/ppo.py`), so the next iteration tries the same step size from the same place, and a run can stay there:
`gen7-darknut-5x05/c1` rolled back 87 updates in a row from it514 to its end at it600 (one gradient step each moved
the policy by an approx_kl of 0.08-0.30, median 0.10, against the limit 0.08) and kept what the updates that passed
at it510 (approx_kl 0.073 after one step) and it513 had left, its fight from E fallen from 0.97 to 0.05;
`gen5-ow-boulder/c1` all 300. `health.ROLLBACK_STREAK` (10) updates in a row rolled back is **FROZEN**: every
checkpoint from the streak's
tenth iteration on is flagged for every family, the flag names the streak's first iteration and the last numbered
checkpoint before it (`FROZEN (KL rollback): 87 updates in a row rolled back, it514-600 (10 or more): the weights are
it513's; last checkpoint before it: it500`), and the run's verdict is `collapse`. Why 10: of the 256 gen1-gen7 runs
in the store, 250 never rolled back more than 5 updates in a row; the six that reached 10 are the frozen runs (300,
87 and 73 updates, until or nearly until their ends), two that thawed after 45 and 10 (`gen3-ganon/s1-c1` from it800,
`gen1-boss-aquamentus/s1` from it666) and `gen1-boss-aquamentus/s1r` (22 from it701, the teacher that collapsed
there). `~/zelda/research/genfixes/rollback_streaks.txt` has every run.

**`lab.train` stops a frozen run** the iteration it is flagged, instead of rolling back the rest of its iterations
(`gen7-darknut-5x05/c1` would have stopped at it523 of 600): it judges the run as at a checkpoint (the `HEALTH:` line
with the flag first, the job's health, `health.json`), prints `[lab] stopping at iteration N of M: FROZEN ...`,
saves its checkpoint and ends as an ended run: status `frozen` in `train_summary.json` (with the flag's text) and
the log folder's plan, judged and sealed, exit `train.EXIT_FROZEN` (4), so a job waiting on it with `--after-ok` is
skipped. Continue from the checkpoint the flag names with `--load` into a new run. `--no-frozen-stop` trains on as
every run did before (the flag is still raised, and said once in the log); the switch is no part of the compared
recipe (`manifest.RUN_PATHS`: a run from before it resumes, and is compared, without `--except`). Imitation runs
log no rollback and are never flagged. `triforce train` (one family, no health check) is unchanged.

**A lower learning rate after a rollback, off by default** (Dec 22; not measured on a real run, so no recipe uses
it). `--rollback-lr-factor F` (`PPOConfig.rollback_lr_factor`; 0.5 halves) multiplies the learning rate by F after
every rolled-back update, again after each further one, so the step that was undone comes back smaller instead of
the same: the approx_kl of one step falls with about the square of the rate, and the first rate that stays inside
the limit lets the update through and Adam's moments move again. The rate stays lowered for the rest of the run, or
with `--rollback-lr-clean K` returns to the configured one after K updates in a row that were not rolled back.
`charts/learning_rate` is the rate each update used, `charts/lr_scale` its share of the configured rate (logged
only with the flag); a checkpoint keeps the scale (`lab.lr`), so `--resume` goes on at the lowered rate. Both flags
are recipe, written only when one of them is set (`lab.recipe.WHEN_SET`, the pattern of a checkpoint's
`split_swing`): at their defaults neither `arguments` nor `training.ppo` holds them, so a run from before Dec 22 is
resumed and compared (`--same-recipe-as`) without `--except`, and a run that sets one holds both and differs from
it by them (`--except rollback_lr_factor,rollback_lr_clean`). Refused: a factor outside (0, 1], a clean count
without a factor,
either with `--mode imitate`.

A checkpoint is healthy when no judged room is flagged, unjudged when none could be judged (the run's first 30%: no
level yet); the **last healthy checkpoint** is the latest healthy one.

**Probes** (2.0.3.0; the owner, Dec 4: "the Aquamentus teacher's health includes Boss71's 1-heart probe
(`~/zelda/2.0.3.0-one-heart.md`); low-heart starts only if it hides"). A situation the training metrics never show,
played on the checkpoint (`health.PROBES`): for `boss-aquamentus@d3first`, 100 episodes from the walked seed state
`d3first_7_2aw_0`, every reset at 1 heart of its 9 containers (`hp` 1/9) with 0 bombs and no other hearts or bombs
draw, to the chain's 2000 decisions, in the project's act mode (`triforce.evaluate`; 2.0.2.0's network won 0 of 100
there, 95 with 6 bombs: Link goes back through the W door or paces in the NW corner). An episode that ends neither
won nor dead **hides** (`exit-wrong`, `max-steps`, standing still); the checkpoint hides when more than 0.25 of them
do. `lab.train` plays the probes of a run's families when it ends, on the final and the last healthy checkpoint
(`health.probe_run`, into `health.json`), and `python -m triforce.lab.health RUN --probe [--parallel 8]` (a queue
job) does the same for a run; the report and every consumer's teacher line show the result (`HIDES 97 of 100 (won
0, died 3; ...) > 0.25 at it733`, `fights ...`), or `not run`. A probe is reported and judged, never a flag: a
checkpoint that hides is not refused (2.0.2.0's network and its Aquamentus teacher both hid there: what the training
taught, not a late collapse that an earlier checkpoint undoes); it decides the owner's next step, low-heart starts
for Aquamentus.

**Automatic.** `lab.train` judges every run when it ends (completed or stopped early, its checkpoint saved): its log
prints the table and `health.json` goes into the run before a store run is sealed (and its store summary records the
verdict and the last healthy checkpoint); a failure there is printed and the run sealed all the same. A consumer of a
teacher judges the checkpoint it would use for the keys it serves (a group run's other families do not count): the
run's `health.json` when written with today's settings (`health.settings`; a sealed one from before a recalibration
is judged again), else its `metrics.jsonl`; a run without metrics is **unjudged**. An ended run judged again is
judged once: its `health.json` is read-only, so the verdicts go into the store's derived values
(`store.keep_derived`, kind `lab-health`, keyed by the run's folder, its `metrics.jsonl`'s SHA-256, its numbered
checkpoints and the settings: `health.cache_key`), a later process reads them (the line's source then says
`judged Dec 22 14:05, kept by the store`), and a metrics file or a setting that changed is another key (Dec 22: the
FROZEN flag's settings made every sealed run's file one of other settings, and stage 2's 18 teachers took 2.5
minutes to judge again in every process). The probes the run's `health.json` holds are kept either way. Every
consumer prints one line a
teacher (state, iteration, source, the first flag or why unjudged, the rooms not judged, the last healthy checkpoint's
file) and records the verdicts:

| consumer | judged | refused without `--allow-unhealthy-teacher` | recorded in |
|---|---|---|---|
| `lab.train` teacher term (`--teacher-coeff`, `--mode imitate`; a `--teacher-weight KEY=0` key is not judged) | each key's teacher | flagged, unjudged (KEY) | `run.json` `teacher_health` (beside the manifest; each resume's entry) |
| `lab.train --rehearse CACHE` | each rehearsed key's recorded teacher | flagged, unjudged (KEY) | the same |
| `lab.record` | each family's teacher | flagged (KEY) | `dataset.json` `teacher_health` |
| stage 2's recording (`r36_merge_record.py`, `--dry-run` too) | each key's teacher | flagged, unjudged (KEY) | `meta.json` `teacher_health` (and the cache's `recorded`) |
| stage 2's imitation (`r36_merge_distill.py train`) | each key's recorded run and iteration (`cache.json` `recorded` `teacher_health`; an older cache: the teacher's name as resolved today) | flagged, unjudged (KEY) | `distill.json` and the store run's data `teacher_health` |
| `r40_hit_data.py` | each key's teacher | flagged (KEY) | `dataset.json` `teacher_health` |
| `eval-batch --teacher` | the group's run at that checkpoint (`@itN`, `@latest`), before its checkpoint run is made | flagged (GROUP) | the batch's plan `teacher_health` |
| `eval-batch --with`, `r38_head.py combine` | the same | nothing: reported | the same / the log |

The override is the gate's, not the recipe's: `arguments.allow_unhealthy_teacher` is one of `manifest.RUN_PATHS`, so
a run started before the gate resumes, and the verdicts (derived; the teacher's SHA-1 in `networks.teachers` pins
it) sit beside the manifest. A refusal names the last healthy checkpoint's file (`--teacher KEY=CKPT`, `--load`,
`r36_merge_record --teacher` take it; `eval-batch` takes `FAMILY/RUN@itN`). `triforce judge checkpoints` measures
every checkpoint (its pieces pass the override) and its report ends with each one's health and the last healthy
checkpoint.

**The gen1 scan, every iteration** (the share of the iterations after each run's first 30% that are flagged, with
what flags them):

| teacher | late iterations flagged | last 10% flagged | what (all real dips unless said) |
|---|---:|---:|---|
| `gen1-boss-aquamentus/s1r` | 14.2% | 67.6% | the collapse: flagged from it684 (it678 by round40 §7d; it676-683's windows still mostly healthy), 50 of it676-733; it675 healthy; an earlier dip at it420-436 (7x2a success 0.67 against 0.95) |
| `gen1-ganon/s1r` | 1.4% | 9.5% | the collapse: flagged from it727 (it722-726 still 0.6-0.8 success over their windows), every one to it733; it720 healthy |
| `gen1-boss-gohma/s1r` | 8.4% | 0% | 6x1c's collapse around it495 (success 0.03), recovered |
| `gen1-others/s1r4` | 11.1% | 0% | wizzrobe 6x2c at 0% success for it699-804 (9.6%), recovered; 9x05's tail 8 → 639 frames at it688-721 |
| `gen1-rooms/s1r3-c1` | 6.8% | 47.3% | the joint dip of it682-720 (4x11 success 0.48, 5x04 cave 0.55), recovered by it722 |
| `gen1-wizzrobe/s1c1368` | 0.2% | 0% | 6x2c success, 3 iterations |
| digdogger, dodongo, gleeok, manhandla, darknut, goriya, overworld, walkers | 0% | 0% | |

The shipped checkpoints:

| teacher | checkpoint | verdict | what decided it | last healthy |
|---|---|---|---|---|
| `gen1-boss-aquamentus/s1r` | it733 (shipped) | **flagged** | aimless 1,215 > 654 frames; 1x35 success 0.22 (upper 0.34) < 0.74 | it675 |
| `gen1-boss-aquamentus/s1r` | it675 | healthy | 1x35 success 0.85 (upper 0.91) ≥ 0.74 | |
| `gen1-ganon/s1r` | it733 (shipped) | **flagged** | 9x42 tail 1,098 > 624 frames; success 0.43 (upper 0.55) < 0.80 (aimless 0: never calm while Ganon lives) | it720 |
| `gen1-ganon/s1r` | it720 | healthy | 9x42 success 0.95 (upper 0.98) ≥ 0.80 | |
| `gen1-boss-digdogger/s1r3` | it733 | healthy | 7x39 success 0.99 ≥ 0.80 | it733 |
| `gen1-boss-dodongo/s1r2` | it733 | healthy | 2x0e success 1.00 ≥ 0.81 | it733 |
| `gen1-boss-gleeok/s1r-c3` | it1500 | healthy | 4x13 success 0.89 (upper 0.95) ≥ 0.76 | it1500 |
| `gen1-boss-gohma/s1r` | it733 | healthy | 6x1c success 1.00 ≥ 0.82 | it733 |
| `gen1-boss-manhandla/s1r` | it733 | healthy | 3x4d success 0.67 (upper 0.77) ≥ 0.58 | it733 |
| `gen1-darknut/s1r` | it1831 | healthy | 5x05 success 0.95 (upper 0.98) ≥ 0.80 | it1831 |
| `gen1-goriya/s1` | it1831 | healthy | 7x49 success 0.92 (upper 0.97) ≥ 0.80 | it1831 |
| `gen1-others/s1r4` | it1831 | healthy | wizzrobe 9x17 success 0.80 (upper 0.89) ≥ 0.74 | it1831 |
| `gen1-overworld/s1r2-c2` | it350 | healthy, 13 rooms not judged (under 20 episodes in 100 iterations) | 0x45 success 1.00 ≥ 0.82 | it400 |
| `gen1-rooms/s1r3-c1` | it733 | healthy | 5x04 cave success 0.93 (upper 0.98) ≥ 0.79 | it733 |
| `gen1-walkers/s1r-c2` | it440 | healthy | like-like 4x32 success 0.83 (upper 0.90) ≥ 0.74 | it600 |
| `gen1-wizzrobe/s1c1368` | it1831 | healthy | 9x10 success 0.93 (upper 0.97) ≥ 0.79 | it1831 |

The long-episode rates have no gen1 data (logged since this change); they follow success's rule.

### A training's health as it trains (HealthWatch, Dec 11)

The owner, Dec 11: "Yes to a health check flag every so many iterations. Early is good [...] Should it be a regular
check in case of collapse?"  One check at every numbered checkpoint covers both, a room the run never learned and a
late collapse (`triforce.lab.watch`; its docstring has the rules and the numbers).

**In the training.** `lab.train` keeps the metrics it logs as columns (`health.Columns`: a resumed run's
`metrics.jsonl` read once) and at each numbered checkpoint judges the run (about 1 s for the overworld's 3,838
columns; the columns take 56 MB at its 1831 iterations): it prints a `HEALTH:` line in its log, reports it as the
job's `health` (`triforce job wait` says it at its first look and the moment it changes; `triforce job list` shows it,
as it does SLOW) and writes `health.json` (`lab.health`'s verdicts, judged against the planned length, and `watch`).
Nothing in it stops the training (a failure is a `HEALTH: ... not judged (...); the training goes on` line) but a
run FROZEN on the KL rollback, which is checked after every iteration ("A run frozen on the KL rollback" above).

```
HEALTH: gen4-wizzrobe/s2 it456: FLAGGED: NEVER-LEARNED wizzrobe@d3first 9:0x10/S: success 0.002 (upper 0.007) of 1762 starts (1762 room, 0 curriculum) it357-456, best window 0.05 | probe due: python -m triforce.lab.watch --probe gen4-wizzrobe/s2@it456
```

**Any run, live or finished, from any checkout** (it reads the metrics only): `python -m triforce.lab.watch RUN`
(each checkpoint's line; exit 1 when one is flagged), `--follow [--interval 60]` (each new checkpoint's line as the
run saves it, until it ends), `--json`.

**The flags from the metrics**, by (family, start room, entry), the room's entries apart:

- **NEVER-LEARNED**: from it300, the room's starts over the last 100 iterations, room and curriculum starts together
  (a room its tracks still bring in is learning), at least 100, with an upper Wilson bound (z 2.5) under 0.05, when no
  window of its room starts so far reached 0.10 (one that had is a collapse).  The line names the ending its room
  starts keep meeting where the run logs it: training logs `room/<room>/<entry>/ending/<name>` since this change.
- **COLLAPSE**: `lab.health`'s success rule (above) by entry.
- `lab.health`'s other flags at the checkpoint (long tails, aimless, after the kill, curriculum tracks, starved
  families).

A run still training is judged against the iterations it was started for (`health.planned_iterations`, `run.json`'s
`args`): its first 30% sets no level, as the finished run's `health.json` will judge it.  Judged on its rows so far
instead, healthy runs' early checkpoints read as collapsed (rooms/s2 at it184, overworld/s2 at it228); every consumer
of a teacher judges a live run the same way now (a checkpoint in its first 30% is unjudged).

When each case fires (every checkpoint of the recorded runs):

| run | checkpoints | flagged | what |
|---|---|---|---|
| `gen4-wizzrobe/s2` | every 114 | it456 and every one after | NEVER-LEARNED 9x10 S (0.002 of 1762 starts it357-456; readable by eye at it684); also COLLAPSE 6x38 S, 6x3a W, 9x05 E at it1026 (a joint dip, recovered) |
| `gen1-boss-aquamentus/s1r` | every 45 | it720, it733 | COLLAPSE 1x35 S (0.07 against 0.74); aimless; it675 healthy |
| `gen1-ganon/s1r` | every 45 | it733 | COLLAPSE 9x42 S (0.43 against 0.80), its tail; it720 healthy |
| `gen4-rooms/s1` (the cap-20 trap rooms) | every 91 | it364 on | NEVER-LEARNED 4x02 W (0 of 191 room and curriculum starts) and 3x5a W (learned at about it500); COLLAPSE 3x4c S from it1092 |
| `gen4-others/s1` | every 114 | 18 of 23 | wallmaster 7x0d W never learned (it trains in its own slot), wallmaster starved, pols-voice 8x4c cave at it1140 |
| `gen4-wallmaster/s` | every 100 | it300-500, it1200, it1500 | 1x45 W and 7x0d W not yet learned; 1x45 W's collapse (its read: 8 of 100 at it1500) |
| `gen4-darknut/s1` | every 114 | it684 | COLLAPSE 8x3f W (0.20 of 20, against 0.64), recovered at it798 |
| `gen4-boss-gohma/s1`, `gen4-overworld/s2` | | none | their collapses are the act mode's (below) |
| healthy: `gen4-overworld/s1`, `gen4-rooms/s2`, `gen4-boss-gleeok/s1`, `gen4-wizzrobe/s1`, boss-manhandla, digdogger, dodongo, aquamentus a1 and a2, ganon | | none | |

**The probe.** A collapse of the act mode does not show in training's sampled success: overworld s2's power-on
`start` read 92, 100, 39, 33, 30 over its last five checkpoints and trained at 1.00; Gohma read 88 at it720 and
trained at 0.97-1.00 (nothing else moved before it: its hits rose from 0.002 to 0.15-0.5 a visit only in its last 27
iterations, and no per-room entropy is logged).  `python -m triforce.lab.watch --probe RUN@itN [RUN@itN ...]` (a
queue job, `triforce job run --priority 1`; the lead, Dec 11, over the Nov 26 rule for this probe only) plays the
checkpoint in the project's act mode on every seed start state of the run's tasks (the yaml each trained on, as its
manifest records it; the reads' `specialists/d3first/FAMILY.yaml` for the groups), seed 2000 every time, 1000
episodes a run spread over its states (30 to 100 a state: Gohma 100, Wizzrobe 67, the overworld's 102 states 30),
files the result with the run (the store's `outputs`, kind `watch-probe`; a run outside the store `<run>/probes/`;
`--probes-dir DIR` a trial that leaves the store alone) and prints the
checkpoint's line.  **PROBE-COLLAPSE**: a state whose upper Wilson bound (z 2.0) is under the best lower bound of the
run's earlier probes.  Every `HEALTH:` line says when its checkpoint's probe is due, with the command, and the last
earlier probe's verdict (its first flag).  The waiting agent runs it through the queue, one job a checkpoint (exit 0
whatever it finds: a flag is the line's and the job's `health`, which `triforce job wait` says):

```
triforce job run --priority 1 --agent A --task T --subtask probe-it456 --desc "lab.watch probe of RUN it456" \
    --timeout 15m -- .venv/bin/python -m triforce.lab.watch --probe RUN@it456
```

What it costs (measured Dec 11, load 35-70): Gohma's 100 episodes 9-87 s a checkpoint; the overworld's 3060
(ten tasks, 102 states) 95-355 s.  At a checkpoint every 1/16 of a run that is 2-23 minutes of a short job for
a boss teacher and 25-95 for the overworld: every checkpoint by default; every second one halves it where the
queue is short.

Calibrated on the seed-2000 reads of 40 checkpoint sets (`../triforce-gen48/target/s1run/reads`, 100 a state, cut to
the probe's counts): it flags overworld s2's `start` from it1596 and Gohma at it720 (and it585, 89, a dip read back
at 100 by it630), the rooms teacher's trap rooms (cap 20) and wallmaster's 1x45 W collapses, and nothing in
rooms/s2, gleeok, digdogger, dodongo, manhandla, ganon or wizzrobe s1 and s2.  Overworld s1, listed healthy, read
97, 80, 54, 37, 83 on `start` over the same checkpoints: the probe flags its it1596 and it1710 (and it1482 at 100 a
state), a dip its final recovered from.  z 1.8 adds patra's 9x16 W and 9x52 cave at it2394 of others/s1 (66 and 45
of 100), noise or not; z 2.0 is kept.

Played (Dec 11, `--probes-dir`, nothing filed): overworld s2 at it1254-1596, healthy to it1482 (30 of 30 on `start`),
**flagged at it1596** (`start` 11 of 30, upper 0.55, against 0.88), no other of its 102 states; overworld s1 flagged at
it1596 and it1710 (`start` 16 and 12 of 30); Gohma at every checkpoint, **flagged at it585 and it720** (89 and 88 of
100, against 100), healthy at it630, it675 and the final it733 (93 of 100: upper 0.966 against the best lower bound
0.962, a hair inside); rooms/s2 (it1001-1456, 42 a state) and gleeok (it3256-4440, 100 a state) nothing.

### A teacher's exit check (TeacherCheck, Dec 12)

The owner, Dec 12: "There should be exit criteria which says 'hey this teacher is acting weird, go look at it before
calling the teacher done'."  `lab.health`, `lab.watch` and the fixed-hearts reads catch a teacher that fails,
collapses or wins less.  Every problem found in 2.0.4.0's teachers won as often and played worse: zol's walk past
3x7b's door, the Dungeon 9 Wizzrobe rooms' trap hits, Patra's stalled 9x16 fight, more hits in Dungeon 8 and 7x1b,
6x78's bomb drops left on the floor.  `python -m triforce.lab.teacher_check` (`triforce/lab/teacher_check.py`; its
docstring has the rules) plays the new teacher and the previous generation's on the same start states, seed and
fixed hearts, in the team's act mode (`temperature:0.5+relax:16`), and flags each room entry where the new one plays
outside the old one's range.  It is diagnostic only: nothing it finds changes play (AGENTS.md "The full model is
offered valid plays").

**Running it** (a queue job; `--plan` prints the start states and episodes without playing; one job a group, or one
a set of families or rooms where the group is big, keeps each at about 10 minutes):

```
triforce job run --priority 1 --agent A --task T --subtask exit-walkers --desc "Teacher exit check: walkers" \
    --timeout 20m -- .venv/bin/python -m triforce.lab.teacher_check gen5-walkers/s1 \
    --base-records gen4-walkers/s1 [--families zol,gibdo] [--rooms 3x7b,9x30]
```

- **NEW** is a store run (`FAMILY/RUN`, a sealed `RUN-itNNNNNN`, `RUN@itN`), a run dir or a `ckpt.pt`; its families
  are its run's (`run.json`), each played on the seed start states of its task (`specialists/d3first/FAMILY.yaml`)
  at each `--hearts` level (default `full,half`: `hp` fixed at 1.0 and 0.5 of max, no fitted-table draw, the
  fixed-hearts reads' overlay), 100 episodes a state (`--episodes`) from seed 2000 (`--seed`), clips on, with
  `--replays`.
- **The base, two ways.**  `--base OLD --base-code ROOT` plays OLD on its own generation's checkout (a network of an
  older observation schema doesn't load on newer code): each side's overlay extends its own checkout's task yaml with
  the same `start_states` list in the same order, so every state draws the same seeds on both; a state the base's task
  lacks is left out with a note.  `--base-records FILE|RUN` reads a stored record instead and plays NEW alone on its
  states, seed, episodes and hearts.  Every check files NEW's record with its run in the store (kind
  `teacher-check`; the base's too when it was played; `--no-file` for a trial): the next generation names that run
  in `--base-records`, which merges the run's filed records (split jobs compose) by their seed, episodes and act, and
  compares against the latest such set that holds every state asked for; when none does it refuses, naming what each
  set lacks (2.0.5.1: a newer 4x12 check at 200 episodes used to hide every older room of `gen4-walkers/s1`).
- **The same drawn starts, or no comparison** (the lead, Dec 22).  The same states, seeds and hearts are not yet the
  same starts: each side's resets are drawn by its own checkout's task.  2.0.5.0's darknut drew a full bag for half
  of 3x5b W's resets and exactly 4 or 8 bombs at 3x59 N, 2.0.6.0's follows the arrivals, and 2.0.6.0's check read 835
  frames against 488 at 3x5b W for the same play.  So before anything is played each side's own code says what its
  overlay draws (its resolved `ram_randomization`, as it bears on the rooms played).  Alike: played as they are.
  Otherwise one side's draws are pinned on the other's overlay and resolved again, the new side's where the base's
  code takes them, else the base's (`--draws new|base` names the side), and both sides play those; the card's
  "Starts" line says whose and lists what differed.  When no pin makes them alike the check is refused (exit 1) and
  names each draw that differs.  `--plan` prints all of it without playing: `gen7-darknut/c1` against
  `gen5-darknut/r1-it001710` on gen62 names `room_bombs` (3x5b W), `room_bomb_counts` (3x59 N) and, in every room,
  `bombs_share` 1.0 against 0.5.  A record keeps what its resets drew; `--base-records` of one filed before Dec 22
  is refused until `--stamp-draws RECORD.json --base-code ROOT` has written them from the checkout it was played on
  (refused when that checkout is at another commit).  Rooms whose draws cannot be made alike are judged from the
  same arrivals instead ("Judging a teacher" below: no reset draw on either side).
- Output (`--out`, default `target/teacher-check/<new>[-<rooms>][-<families>]`): `card.md`, `check.json`,
  `new.record.json`, `base.record.json`, `look/` (the flagged entries' worst visits), each side's overlays, batch
  command and logs.  Replays not kept for a flag are deleted at the end (`--keep-replays` keeps them).
  `--judge DIR` judges a folder's records again (no play).

**What it measures**, per room entry (room and entry side, the start room's first visit of each episode) and hearts
level: frames a visit (p50, p90, p99); hits and hearts lost a visit; dithering (MOVE reversals a visit: two decisions
in a row moving opposite ways, W-E, N-S or diagonal, any length; **WAIT's share of the visit's frames**, each WAIT at
the frames the replay shows it took, since Dec 22: counted by decisions, a one-frame wait for a Leever to surface at
0x0b E or a Wizzrobe to step into line at 9x05 E read like idling (Waiting, Dec 21; 0x38 W's fixture has 19 WAITs
in 33 decisions and 21 frames of them); the decisions' share is shown beside it and judged only where a side's
record has no frames; decisions a visit);
endings (wins, and each other ending's share: death, exit-wrong, no-damage, max-steps, stuck...); bombs (laid, 10th-kill
tries, cheated, a visit; from the replay's RAM, frame by frame, the bombs whose blast hurt no monster and opened no
wall, and those a Darknut parried: `ObjDir[bomb] | ObjDir[darknut]` vertical or horizontal,
asm:Damage_HandleWeaponHit@CheckDarknut, DarknutBombs' rule; **spoiled bombs** and **swings in the fuse**, SpoiledBombs'
judgement, `~/zelda/research/spoiled-bombs/report.md`: each BOMB decision's look-ahead is re-run as change.rs
`predict` does it and each hit it predicted is judged on the real frames; a bomb is spoiled when a predicted hit was
lost to the sword, the monster flashing on every blast frame it was in the box, killed first by the sword or a shot, or
shoved out of reach by a sword or shot hit; a swing in the fuse is a SWORD or BEAMS decision between the bomb's
placement and its blast; both a share of the bombs judged); and the drops of the room (bombs, hearts, rupees,
fairies) taken against dropped.  The bombs are read from the RAM wherever a start state's visits laid any (the
engine's `bomb_placed` can miss one), about 2 s a bombing replay.

**Stalls waiting on an event Link set going are not counted** (the owner, Dec 15, on gen5-overworld/r1's ox05 E,
ox42 S and ox6d N clips: "link is waiting on the bomb to go off ... for the water to drain from the pond ... for the
tree to burn", and of a kill's drop: "That's not a stall, especially if the drop is bombs it's well worth it [...]
waiting on a drop is fine"; `event_waits`).  From every visit with a WAIT or a reversal the replay's RAM finds the
events and when each came, in mode 5: a tree burned or a rock wall bombed in the overworld (the room's `WorldFlags`
bit $80 set, asm:Secret_RevealAndFlagTileObj, with a tree $64 or rock wall $63 in slot $0B the frame before), from
the frame its fire or bomb took slot $10 or $11; the recorder's pond (the same bit set as `SecretColorCycle` reaches
$C, the drained pond's stairs, asm:FluteSecret_RevealPondStairs), from `SecretColorCycle` 0 -> 1
(asm:FluteSecret_Init); a dungeon bomb wall (`TriggeredDoorCmd` set on the frame a bomb's blast ends,
asm:Bomb_TryOpenWall, open when `TriggeredDoorDir`'s bit enters `CurOpenedDoors` 8 frames later), from the bomb laid;
a kill's drop (a slot in the death sparkle, `ObjMetastate` $10-$13, the frame before holding a `DroppedItem` $60:
asm:Obj_EndMetastate turns every death into one and asm:Drop_SetUpItem destroys it on the same frame when the kill
drops nothing, which is no event), from the kill (the sparkle's first frame; about 19 frames).  A WAIT or reversal
decided from an event's start to 8 frames after it came (`EVENT_AFTER`) is taken out of the row's counts (the row's
`exempt` keeps what was taken and the events); every other stall of the visit counts, a wait after a kill that drops
nothing too.  8 frames, from the 2000 kept ox05/ox42/ox6d visits of both teachers: of the stall decisions in a visit
after its secret opened, 179 of 200 start within 8 frames of a burn and 83 of 119 of a rock wall (the step running and
the next: Link's reaction), then 1-3 a frame, thinning; after the pond's stairs none start before 19 frames.  ox6d N's
stall overshooting Level 8's stairs (the owner's clip, seed 2106) reverses first 36 frames after the burn and ox42 S's
at its stairs 20 frames after them: both count.  The play scans its replays before pruning them; `--judge DIR` scans
a folder's kept replays for records scanned before (no `exempt`, or one from before the drops; a stored
`--base-records` without replays keeps every stall it had).

**The flags.**  A metric is flagged when the new teacher is worse by at least 2.5 standard errors of the difference
**and** by a floor that matters:

| metric | worse when | floor | why the floor |
|---|---|---|---|
| frames p50 | higher | +20% and +60 frames | the owner's 20%; a second, so a 100-frame room's 20 frames don't count |
| frames p90 | higher | +50% and +120 frames | the long tail moves more by chance |
| hits a visit | higher | +0.15 | one more hit in about seven visits |
| hearts lost a visit | higher | +0.25 | |
| reversals a visit | higher | twice the base's and +1.0 | "well above": a fight reverses by itself |
| WAIT share of the frames | higher | +0.10 | the floor of the decisions' share, kept; not calibrated again on frames |
| an ending's share (each but the wins) | higher | +0.03 | |
| wins | lower | -0.03 | |
| bombs hurting nothing, parried, a visit | higher | +0.15 | |
| 10th-kill tries, cheated bombs, a visit | higher | +0.10 | |
| spoiled bombs (share of the bombs judged) | higher | +0.05, at least 20 bombs a side | SpoiledBombs' 3x59 moved 10% to 16% across three students |
| bombs with a swing in the fuse (share) | higher | +0.10, at least 20 bombs a side | |
| a drop kind taken (of dropped) | lower | -0.15, at least 10 drops a side | |

The standard errors: Welch for means, pooled for an ending's share, the ratio estimator for WAIT's share and the drops
taken, a bootstrap (400 resamples) for the frame quantiles.  A room entry needs 20 visits a side to be judged ("not
judged" otherwise).  **Why 2.5 and not 2**: a teacher has hundreds of tests (a metric, a room entry and a hearts
level each).  Calibrated on the gen48 seed-2000 fixed-hearts reads (`../triforce-gen48/target/s1run/reads`, 2.0.4.0's
and 2.0.3.0's teachers, ten pairs, 242 room entries): split each read in two halves (episodes 0-49 against 50-99, the
same network, so every flag is a false alarm) and 2.0 flags 12 of 484 room entries, 2.5 flags 4, 3.0 none; 2.0 and
2.5 both find every room of the list below, 3.0 loses 8x3e.  The same split of the check's own records (every metric,
the bombs' included, 100 a state halved) flags 4 of 532 room entries: about one false `LOOK` in 130 entries, so a
teacher of 40 entries shows one about every third check.

**Reading a card.**  The head says the verdict (`PASS`, or `LOOK` when any room is), both teachers with their code,
the act mode, seed, episodes and hearts, and how many rooms and room entries are `LOOK`.  "Rooms" lists each room's
verdict; "What to look at" one line a flagged entry: each flag with new against base, the kept replays
(`look/<room><entry>-<family>-<hearts>/<metric>-<rank>-<seed>-<ending>.tfreplay`, the 3 worst visits for each flag)
and the command to read them (`tf replay targets FILE --room L:0xRR --decisions --masks`; `play-zelda.py FILE` to
watch).  Then each flagged entry's table (every metric, new, base, z, the flags), and the rules.  **A teacher is not
done until each `LOOK` is explained and accepted, or fixed, on the record** (the run plan's `exit-<group>` item,
docs/run-plan.md): a flag is a question ("is this worse play, or a change we wanted?"), not a verdict; a teacher
trained with a new rule (a price, a mask) is expected to differ where the rule acts, and the line says where to look.

**Proved on 2.0.4.0's teachers** (Dec 12, express jobs, each on its own code: 2.0.4.0's on r44-int, 2.0.3.0's on
main; `target/teacher-check/` of the `teacher-check` worktree):

| what was known | teacher (base) | the check |
|---|---|---|
| 3x7b: zol walks W 32 / E 32 past the N door | walkers s1 (gen3 s1) | **LOOK**: full p90 1,052 against 317 frames, reversals 9.84 against 0.00 a visit; half reversals 2.37 against 0.09 |
| 9x30, 9x04 trap hits | wizzrobe s1 (gen3 c1, its stored record) | **LOOK** at both hearts: 9x30 hits 2.08 against 0.68, 9x04 1.61 against 0.37 a visit |
| | wizzrobe c1 (gen3 c1) | **LOOK**: 9x30 1.39 against 0.68, 9x04 0.99 against 0.37 |
| the trap arm fixed 9x04 | wiztraps t1 (gen3 c1's record) | 9x04's hits pass (0.58 against 0.37, 0.56 against 0.61); 9x04 LOOK on rupee drops left (0.10 against 0.75 taken); 9x30 still LOOK (hits 0.93 against 0.53 at half) |
| 9x16's stalled fight | patra c1 (gen3 c1) | **LOOK**: half p90 13,169 against 1,412, wins 0.78 against 1.00, reversals 28 against 6; also 9x52 hits, 9x61 cave frames |
| Dungeon 8: more hits at the same wins | darknut s1 (gen3 s2) | **LOOK**: 8x5e hits 2.79 against 1.67, 8x3f 0.70 against 0.12, 8x4e 0.58 against 0.26, 8x3e half 2.46 against 1.88 |
| 7x1b and Dungeon 7: more hits | goriya s1-it002508 (gen3 scout s1) | **LOOK**: 7x1b hits 2.13 against 0.84, half p50 +37%; 7x18, 7x19, 7x1a, 7x29, 7x49 hits |
| 6x78's bomb drops left | wizzrobe c1 (gen3 c1) | **LOOK**: bombs taken 0.12 against 0.82 (full), 0.20 against 0.90 (half); rupees and hearts too |
| the Olive Garden's parried bombs | darknut s1 (gen3 s2) | parried passes (1.32 against 1.29 a visit): the base teacher parries as often (ReviewSlow: 22.7% against 25.5%); the Garden is **LOOK** on its time instead (p50 +22% / +33%, half p90 5,742 against 2,788): the slower sword fight ReviewSlow found |
| 3x59's spoiled bombs, a swing in 94% of fuses | darknut s1 (gen3 s2) | passes: spoiled 0.26 against 0.23, swings 0.93 against 0.94; the base teacher already swings through its fuses (SpoiledBombs' 10% to 16% is 2.0.2.0's student against 2.0.4.0's) |
| the Blue Lagoons' spoiled bombs (20-24%) | darknut s1 (gen3 s2) | not flagged on bombs: 8x5e spoiled 0.35 against 0.25 (z 1.8), 0.41 against 0.31 (z 2.0), swings 0.96 against 0.87 (z 3.2, under the 0.10 floor); both rooms LOOK on hits |
| should pass | boss-dodongo s1, boss-gleeok s1 | **PASS** (Dodongo's 93% swings in the fuse against 18% are not judged: it spoils none) |
| | rooms s2 (gen3 s1) | 1 room of 6 LOOK (3x4c half: reversals 4.87 against 2.08) |

The checks also flag what nobody had listed, each a real difference by the null above (about one in 130 entries is
noise): WAIT shares of 0.11-0.45 against 0.00-0.08 (5x66, 3x4a, 2x2e, 7x0c, 6x2d, 4x32, 1x44, 7x1b, 7x49, 5x05 cave,
9x61 E), reversals (4x40, 4x32, 5x66, 3x5c, 5x64, 6x28, 9x04, 9x20), the Goriyas' hits in Dungeons 1, 2 and 7, vire's
bombs that hurt nothing (4x12, 4x31) and 10th-kill tries (4x31, 6x39), drops left (6x68, 2x6e, 1x23, 8x4e), swings in
the fuse where bombs get spoiled (4x21, 9x56).  Of the rooms each teacher plays, LOOK: walkers 19 of 60, wizzrobe c1 7
of 13, darknut 8 of 12, goriya 9 of 16, patra 3 of
3, rooms 1 of 6, the bosses 0.

**What it costs** (a short job's minutes, both sides played, 100 a state, full and half hearts; Dec 12 at a
load of 25-50): dodongo 2, gleeok 1, patra 3, wizzrobe c1 5-7, rooms 8, darknut 8 (the bomb rooms' replays read twice),
goriya 10, walkers 14 in three jobs of 3-8 (`--families`); a `--base-records` check of two rooms 1.  The bomb pass is
about 2 s a bombing replay on 12 processes.  Records are about 1 MB a teacher.

**Not covered**: a teacher's states harvested from whole games (only the task's seed start states are played, at
fixed hearts); rooms after the start room (a one-room task's episode has one visit); the act mode's other draws
(one seed); the spoiled bombs' look-ahead is the engine's `predict` re-run in Python (Bombs68's), not the critic's
own.  A CUDA out-of-memory in an evaluation fails the job (`eval-batch` exits 1): queue it again.

### Judging a teacher: `python -m triforce.lab.teacher` (TeacherTools, Dec 22)

The exit check plays the task's walked start states at fixed hearts.  The judgement that settled 2.0.6.0's teachers
was the other one: each checkpoint played **from the previous model's own arrivals** (the harvest snapshot: about
300 arrival states a door from its whole games, each as the game brought it there, no reset draw), beside the
previous teacher and the games themselves, door by door.  Three agents ran it for about 55 hours from untracked
scripts (`../triforce-gen69/target/s1run206/`); `triforce/lab/teacher/` is those scripts as one tested tool, with
what went wrong built in.  One CLI; the verbs that play or read replays are queue jobs, the rest read what is on
disk in seconds:

```
P="triforce job run --agent A --task T --subtask S --desc ... --timeout 60m -- .venv/bin/python -m triforce.lab.teacher"
$P play gen8-darknut/r1 --harvest 261219-gen7h --out target/s1run/reads/gen8-darknut-r1 --replays \
      --ref gen7=target/s1run/reads/g7/'*' --ref games=games:target/s1run/ref/games.json
$P games 261219-gen7h --out target/s1run/ref/games.json        # the games' own visits of the arrivals, once
$P sweep gen8-darknut/r1 --harvest 261219-gen7h --out target/s1run/sweeps/darknut --last 4 --episodes 2
$P confirm target/s1run/sweeps/darknut --seed 50000 --episodes 3
$P bombs target/s1run/reads/gen8-darknut-r1 --scan
T=".venv/bin/python -m triforce.lab.teacher"                   # no job: these read
$T table DIR --ref old=DIR2 --ref games=games:FILE [--doors 3_59,3_5b] [--only-flags] [--md F] [--json F]
$T sweep --read DIR;  $T confirm DIR --read;  $T drops new=DIR old=DIR2 --rooms 7x1c
$T bombs r1:it2166=DIR r1:it2280=DIR r1:final=DIR r2:it2280=DIR r2:it2394=DIR r2:final=DIR    # reads grouped by run
$P bombs --games OUT.jsonl DIR... --scan [--limit 500] [--procs 8]    # whole games: a line a game, appended
$T bombs --games OUT.jsonl [MORE.jsonl ...] --name LABEL [--md F]     # spoiled bombs a game and a win
$T waits DIR --ref old=DIR2;  $T slots r1=DIR r2=DIR2 --confirm r1=DIR3 r2=DIR4;  $T ledger DIR --slot darknut --ref ...
$T launch plan.yaml [--run] [--only TEACHER]
```

- **A read** (`records`, `play`) is a folder: `FAMILY.json` (the evaluation's records), `rows.json`, `read.json`
  (the run, its checkpoint's SHA-1, the code and worktree that played it, the harvest, the first seed, the runs an
  arrival).  `play` takes a run, a sealed checkpoint or `RUN@itN`; `--episodes N` an arrival from `--seed`,
  `--doors` / `--skip-doors` (the start of a door's name: `7_0d`, `5_05`), `--families`, `--replays`.  A room
  teacher's run plays its room alone and its group's run leaves that room out, by `lab.groups`.  A family's episodes
  take the seeds `seed`, `seed + 1`, ... in the order of its states, so two reads at the same seed and N pair run
  for run.  2.0.6.0's folders (`s1run206/arrive/*`, no `read.json`) and its `ref/visits.pkl` are read as they are.
- **Every episode counts.**  2.0.6.0's sweep summary kept the first episode of each arrival, so a sweep at three an
  arrival was judged on one (found Dec 21).  A row is an episode; an arrival is only the unit of chance: every
  standard error is over the arrivals (three runs of one arrival are not three trials), and a difference between two
  sides that played the same arrivals is paired by arrival (`stats`).
- **The table** (`table`): by door, each column's wins of its runs, deaths, p50 and p90 of the winning runs' frames
  and hits a visit; the first column minus each reference with its standard error; over the doors both played, the
  totals and their differences.  **Wins are counts, and a total is the exact sum of its doors**, the doors printed
  to the half frame: 2.0.6.0's darknut row said 14,373 and 14,361 wins and a p50 sum of 7,689 where the records hold
  14,372, 14,360 and 7,687 (a mean of door rates rounded to a tenth, a sum of rounded medians).  References are
  named: another read (`NAME=DIR`, several folders by a comma or a glob) or the games' own visits from the same
  arrivals (`NAME=games:FILE`).
- **Which code.**  The head names each column's run, SHA-1, code and seeds.  Where two columns ran different code,
  a door whose time differs clearly either way carries `CODE?`: 2.0.6.0's Ganon read 190 frames faster than
  2.0.5.0's teacher, each on its own code, with the engine's Ganon opening changed between them.  Where git has both
  commits and no file under `crates/` or `routes.yaml` differs, the head says so and nothing is flagged.  Other
  flags: `WINS` (clearly fewer wins than the reference), `SLOW` (p50 or p90 clearly higher, and by more than 8
  frames).  Clear is two standard errors.
- **The order** (`tables.judge`): wins and deaths; where those are within noise, time (the doors' p50 summed, then
  p90); then weapon bombs wasted, hits a visit, heart drops taken.  The lead's first rule for darknut c1 was on
  deaths alone and left out speed (Dec 22).  The bombs wasted decide only beside their checkpoint-to-checkpoint
  spread (below).
- **The sweep and its confirmation** (`sweep`, `confirm`): a run's last checkpoints and its final side by side,
  the pick in the order, and what the noise cannot tell from the pick.  The best of several on the same episodes is
  partly luck (M27), so `confirm` plays the pick and the candidates it is weighed against on other seeds and
  refuses seeds the sweep played; the pick is `CONFIRMED` when no other is clearly better there, and the fresh
  numbers are the ones to quote.
- **The bomb read** (`bombs`): wall bombs against weapon bombs (a wall bomb's swing in the fuse costs only the
  predicted kill).  2.0.6.0's tables had one column, "spoiled", and it joined two things (SpoilWhy, Dec 22,
  `~/zelda/research/spoil-why/README.md`): **target killed first** (a monster the blast would have caught was killed
  outright by the sword or a shot before it: the kill was made and the reward charges no spoil; 117 of
  gen7-walkers/r1's 278 and 121 of r2's 385 by the reward's own count) and **wasted** (the reward's spoil: the swing
  made the live bomb miss a monster it would have caught).  They are two columns now and the second is the waste; at
  2x3e (Moldorm) the old column read 52% where the reward charges 6%.  Both come from the replay's frames (an
  evaluation's replay carries no rewards), told apart by **the first touch** of the sword or a shot on each target
  the bomb lost: a touch that killed it outright is killed first; one that did not (the target then flashed through
  the blast, stood shoved out of reach, or was killed by a later swing) or that split it is the waste.  Checked
  against the env's verdict of 3,179 weapon bombs (SpoilWhy's rescoring of walkers and goriya r1 and r2; job #9976):
  the wasted bombs are the reward's 160 of 173, 264 of 275, 21 of 23 and 14 of 17, they hold 159 of the 160, 263 of
  the 270, 21 of 21 and 14 of 14 the reward charges to a swing, and 1 of the 231 killed-first bombs is one the
  reward charges.  (The frames' older order, "killed before the blast" first, filed 63 of r1's and 153 of r2's
  swing-spoiled bombs under killed first.)  A bomb's own miss with no swing, which the reward also charges, is in
  neither.  A scan from before Dec 22 shows its one figure marked `*`.  Also: a swing in the fuse, charged swings
  (decided with a predicted target inside the blast box), bombs that hurt nothing, and weapon bombs a 1,000 visits
  by room, so "100% wasted" of one bomb in 900 visits reads as that.
- **A habit is no effect on one read** (SpoilWhy's lesson).  One read's waste share is good to about a point; one
  run's late checkpoints on the same seeds read 12.8%, 22.5% and 21.2%, so walkers r1's 19% against r2's 25% said
  nothing about the code between them.  Name the reads `RUN:READ=DIR` (three late checkpoints of each run on the
  same fresh seeds; with `--seeds`, two runs of other training seeds a code) and `bombs` prints each run's reads
  with their standard errors and its checkpoint-to-checkpoint spread beside every comparison of runs, and calls a
  difference an effect only where each run has its three reads and every read of one lies beyond every read of the
  other.  With one read a column it says so.  `tables.judge` holds to the same: the bombs wasted decide between two
  sides only with that spread given and a difference beyond twice it.
- **The bomb read over whole games** (`bombs --games`, `teacher/gamebombs.py`; SpoilWhy and SpoilCount, Dec 23,
  for the owner's "How many spoiled bombs per run? [...] both spoiled bombs per game, and spoiled bombs per win"):
  the same rule (`reads.judge_bomb`, `first_touch`, `bomb_fate`) over every room visit of a game from power on.
  `replay_bombs` reads one room, up to the first room change; a whole game needed five things more, and they are the
  tool's own now: (1) the loop over the replay's room visits, the frames traced only while a bomb lives; (2) **the
  bomb's own miss** (a monster its look-ahead caught that the blast never hurt and no other weapon touched, the
  bomb played to its end), a column of its own; (3) `cut`, a bomb Link left behind or the game ended on; (4) the
  overworld's **rock walls** (ox2c, ox05), which the game state's `bomb_walls` does not hold: the room's secret
  flag set during the bomb's life makes it a wall bomb (asm:Secret_RevealAndFlagTileObj); (5) wall against weapon
  **anchored to the records**: a bomb whose blast opened a wall is a wall bomb only up to the number its visit's
  record laid at the wall, so a bomb laid to kill that also opened a wall off the route (8x3e) is a weapon bomb,
  as the records count it (the report prints what the scan's raw rule would give).  A bomb is in one class only:
  wasted by a swing (the headline: the reward's spoil), then its own miss, then target killed first.  `--scan`
  with `--games` is a job (about 35 s a game a process; 500 games took 22 to 39 minutes at 8): it appends a line a
  game to OUT.jsonl and skips a game already there or in a `--skip` file, so a stopped chunk is run again as it
  was and a set is scanned in chunks (`--limit`), one job after another; `--sample N` scans a random N.  Without
  `--scan` it prints the tables of the scan files: a game and a win with standard errors over games (bombs used
  by the records; laid, wasted, own miss, killed first, hurt nothing by the scan), their shares of the weapon
  bombs, the headline by room, the wins with nothing cheated against the others, and the scan against the
  replays' own visit records (bombs laid, wall bombs, the look-ahead).  On a one-room replay it gives
  `replay_bombs`' bombs field for field (`tests/test_lab_teacher.py`).  2.0.5.0's 5,000 games: wasted by a swing
  2.757 ± 0.026 a game and 3.114 ± 0.032 a win (11.2% of the weapon bombs), the bomb's own miss 0.571 and 0.612,
  target killed first 1.137 and 1.316; the scan lays the records' count of bombs in 4,643 of the 5,000 games.
  The headline reads about 8% above the reward's own count where the two were compared bomb by bomb (walkers r1:
  173 against the env's 160 spoils by a swing), and in 10 of 320 visits checked the scan's prediction (the game
  played on with no input) and the build's look-ahead at the lay differ: the cause is not found.
- **The drops and WAIT** (`drops`, `waits`): heart, fairy and bomb drops taken in winning visits, with the hearts
  in and out; WAIT in frames by door.
- **Several runs of one teacher** (`slots`; the owner, Dec 22; P11): the best single run first; a family, then a
  room, leaves it only where another run is clearly better there (two standard errors on wins or deaths, or a p50
  gap beyond twice the seed-to-seed spread of that gap: the spread between the blocks of seeds a read of N an
  arrival holds, so play 2 or more); `--confirm` gives the same runs on a second block of seeds, each slot that does
  not repeat goes back, and if the mix is not better than the single there it says to ship the single.  It prints the
  team's slots (`+family@route=RUN`, `'+family@route[ROOM]=RUN'`).
- **The launch plan** (`launch`; a YAML of the teachers, their `lab.train` arguments and the reads): every training
  joins the line in the plan's order and the queue runs as many side by side as the card has memory for
  (`docs/job-queue.md`; a teacher's `gpu_gb` states its need where no run is on record); every
  read `--after` its training `--after-ok`, so reads run whoever is awake; a room teacher (`continues: GROUP`:
  a hard room's teacher continues its group's network, decisions 2026-12-20) is a job that fires when the group's
  run completes and queues the continuation, since `--load` is resolved when a job is
  queued.  It prints the queue commands as a script; `--run` queues them and keeps every id in `queued.tsv`.
- **The ledger row** (`ledger`): the numbers above as one Markdown row, to edit and hand to the lead.

Checked against 2.0.6.0's stored reads (`tests/test_lab_teacher.py`, where that folder is): the rooms late sweep
picks it1274, 14,396 won of 14,400, p50 summed 11,099; darknut c1 against r2-it1710 on seeds 80000, 14,372 (99.81%)
against 14,360 (99.72%) of 14,400, p50 summed 7,581.5 against 7,687.  **Not covered:** `play` judges a slot from
arrivals of the previous model's games, not the team's chains (P11's third bullet stays); the standard errors
assume arrivals are independent draws; the time flags' 8-frame floor and the WAIT floor were not calibrated on
split halves as the exit check's were.

### The recipe on record

A lab run writes `triforce train`'s kind of manifest (`triforce.manifest`, kind `lab-train`) into `run.json`'s
`manifest` before anything trains (`lab.recipe.build`):

- `task`: the group (name, route, members, shares), the route, every task by `manifest.task` (yaml and its hash, the
  `extends` chain, the effective config and its hash; the route's folder of track links written relative to the
  checkout), the envs per task;
- `data`: per task its seed states by glob, harvested states and curriculum tracks (a folder of links is hashed
  through them), and the demonstration files with their groups;
- `networks`: `student` (architecture, settings, the observation layout's hash, parameters, the keys it reads),
  `warm_start` (a `--load`), `teachers` (each checkpoint's SHA-1; their health sits beside the manifest, `run.json`
  `teacher_health`: "A teacher's health");
- `training`: the PPO settings, the auxiliary targets, `--try-others`, the teacher term, the sampling, rehearsal,
  the stop rule; then `arguments`, `seeds` (`seed`, and `pools`, what the pools were seeded with), `job`, `code`, `rom`.

`--same-recipe-as RUN [--except KEY,...]` (RUN a run dir or a store run `NAME/RUN`) refuses to start unless this
run's manifest is RUN's but for its own identity and seeds (`manifest.RUN_PATHS`: the run id, the set name, the
seed, `--resume`, the job) and the keys named. `triforce manifest diff A B` reads two lab runs (dirs or store names):
two seeds of one recipe differ in `arguments.run_id`, `arguments.seed`, `seeds.*` and the job alone; a changed task
switch shows as `task.tasks.<key>.effective.obs.<switch>`, a changed member as `task.group.members` and the task's
entries, an architecture key as `networks.student.config.<key>` (`tests/test_lab_recipe.py`).

### Refusals

Each stops the run before the queue gives it a place (exit 2), with what to change (`lab.recipe`):

- a `--name` or `--run-id` holding `+` (a team spec splits its slots on `+`, so no `--team` could name the run;
  refused as the arguments are read): use `-` or `_`;
- a task with no `state_routes` and no `--state-route` (it would draw `d2first`'s states beside `d3first`'s):
  `--state-route d3first` (`--group` sets it), or `--all-routes` for a run meant to;
- a task of a route without a fitted arrival table or a reset rule (`inputs.check_route_tables`): build them first;
- a task's `warm_start` (the lab never loads one: `--load` names the start, and the generation trains from scratch):
  set it to null, or `--allow-warm-start` to train without it;
- tasks that set an `obs.` switch differently (one network reads one observation);
- a network that reads `obs.threat`'s or `obs.chase`'s blocks (`hitnet`'s token groups `threat`, `chase`; also inside
  a `hitshift`; `shooter` and `wizzrobe` have no switch since schema 11) while the tasks leave the switch off (it would read zeros), or tasks that
  turn one on that the network does not read (`lab.recipe.SWITCH_KEYS`; `obs.target` and `obs.objective` fill blocks
  every network reads, so only the agreement covers them; a loaded `hitnet` is widened first, "Continuing with a new
  input" below);
- demonstrations (the tasks' `demos:` and `--demos`) without a key the network reads, or with a switch's block all
  zeros where the tasks turn the switch on: the cloning term runs the network on their rows (`ppo.demo_log_prob`).
  Today's darknut files (schema 8, recorded with the switches off) hold no `chase`/`entity_chase` and a zero
  `entity_threat`: record them again, or `--no-task-demos`.

For other tools: `lab.recipe.create_network(arch, arch_config, families)` (a fresh network checked against the
tasks), `network_reads`, `check_obs_agree`, `check_network_reads`, `check_demos`, `build`; `lab.groups.load/get`;
`lab.collect.parse_families`.

### Resume

A SIGTERM (the queue's stop, `systemctl --user stop`) ends a lab run `interrupted` where it is (a TensorBoard write
finishes first, `train.interrupts_held`): it saves `ckpt.pt` (the weights as they are, counted at the last finished
iteration: an update cut midway stays partly applied, as in `triforce train`) and `train_summary.json` and exits
130; a crash saves the checkpoint too. A store run stays open. `--resume NAME/RUN` with the same command line
continues it: it refuses a recipe that differs from the recorded one (as `--same-recipe-as`, `--except` allowed),
restores the weights, the optimizer, the iteration and step counters, each task's curriculum progress
(`<run>/tasks/<key>/curriculum.json`), the need sampler's recent outcomes and the teacher term's place in its fade,
cuts `metrics.jsonl` back to the checkpoint, records the attempt under `run.json` `resumes` (with `except` and
`changed`: every recipe path `--except` let it change, as `{path, was, now}`, so the iterations after it are on
record; and `rehearse_seeds`), and trains to the same `--iterations` total (a store run is sealed then). Its pools
are seeded `seed + 1,000,003 × the iteration it resumes
at`, so it plays fresh episodes: a stopped and resumed run ends at the same iteration and step counts as one straight
through, not with the same weights (`tests/test_lab_recipe.py`). Not restored: each env's start-state badness (the
Rust pool's failure weights, in memory, as in `triforce train --resume`) and the early stop's streak. A run stopped
before its first save starts over in the same run.  A store run made with `--team` and `--load NAME/RUN` records that
run as its parent in the store (`parent_sha1`: the hash of the file loaded).

### Continuing with a new input

The owner's order (Nov 26): architecture changes are a later option, and nothing already trained is thrown away: a
trained teacher gets a new input by widening with zero weights (it plays exactly as before) and continuing. For a
`hitnet` the lab does it at `--load` (`recipe.widen_loaded`, `nets.hitnet.widen_tokens`): when the run asks for
`--arch hitnet` with `tokens` (the group file's `network:`, or `--arch-config`) naming groups the loaded network does
not read, it is rebuilt with them on today's observation layout, every weight copied, and the projections' input
columns of the new groups (the token projection's; Link's own for `chase`) zero. The log says so (`[lab] --load ...:
widened with the token group(s) shooter (their input columns zero: it acts exactly as loaded)`), `run.json`'s
`model_config` has the new tokens and `source` the checkpoint loaded. A group the run would drop, a layout that
changes another layer's shape, or a loaded parameter the rebuilt network has no place for is refused. As with every
`--load`, the optimizer starts fresh; the new columns get gradient as soon as their blocks are non-zero. `--load`
names what `triforce train`'s does (`train.resolve_warm_start`): a checkpoint or run dir, a store run `FAMILY/RUN`,
a team slot `family@route`, a family.

**What the parent never saw** (`triforce.repair`): an input no training row ever lit still has the random weights it was
drawn with, and so does the code of a room or a monster no row ever showed. The first time a new task shows one, it pushes
the network at random. What happens at `--load`:

| The run | What `--load` does |
|---|---|
| Its tasks offer the magic wand (a 100% run) | neutralises them; refuses when the history can't say whether something its tasks show was trained, unless `--accept-unjudged` |
| `--repair-untrained` | the same |
| Any other | **starts from the loaded weights bit for bit,** and says in one line which rooms, inputs and monsters its tasks show were never trained. Nothing wrong with the history can stop it |

- **How they are found,** run by run back to the first, not from a list: a column or a code equal to the parent's bit for
  bit wasn't trained in the run, one that differs was. The first run has no parent: its optimizer's record decides
  (`exp_avg_sq` 0: no gradient ever came), unless it is over 40,000 updates long, as the record fades; or the rows a
  distilled student learned from (`distill.cache`); and an input column is as long as it was drawn until it is trained.
- **What can't be judged is left random and named.** The report says what each run was judged by, and which rows are gone.
  Keep the cache of a line's first student: for 2.0.6.0's network that is `im768`'s,
  `triforce-stage2-206/target/s2-206/data/cache1`.
- **What is done:** an untrained column becomes 0 (it learns from there like any other); an untrained room's code the average
  of the trained rooms its family plays; any other untrained code the average of the trained ones. On an observation with
  none of them the network computes exactly what it did.
- **It is recorded** in `run.json` (`repair`) and in the checkpoint (`lab.repaired`), and what was neutralised once is never
  judged again: from then on it holds zeros and averages, not the random draw the witnesses know.

The overworld teacher with schema 10's `shooter` group (round40.md "Every shooter"): `triforce/groups.yaml`'s
`overworld` reads it (since Stage52 every teacher's network block does, and every generation task turns
`obs.shooter` on), so its continuation is
`python -m triforce.lab.train --name gen1-overworld --run-id RUN --group overworld --load gen1-overworld/s1r2-c1 ...`
(the dry call, `TRIFORCE_JOB_ESTIMATE`, passes every check and
widens it: 6,552,000 steps at the c1 run's 20 × 16384 × 400). **The proof that it plays as before**
(`scripts/experiments/r49_widen_proof.py`, job #2221; chains #2202 and #2204):

- 1,511 observations recorded from the ten tasks (up to eight seed states each, the source network acting; 609 with a
  shooter row filled, 212 rows with `will_throw` 1): every head, the value and the hit logits of `s1r2-c1` and its
  widened copy equal **bit for bit on the CPU** in batches of 1,511, 20 and 1, and on the GPU in whole batches; on the
  GPU in batches of 20 and 1 the widened copy differs by at most 7.9e-6 (the GPU's matrix kernels follow the inner
  width, which the three columns change), while the source itself differs by up to 1.9e-3 between those batch sizes; the
  argmax action of all 1,511 the same in every case;
- chains, store team `current+@overworld=gen1-overworld/s1r2-c1` against the same with the widened checkpoint in the
  ten `ow-*@d3first` slots (`--checkpoint`), `post-d5` and `post-d7`, 200 runs each, seeds 0-199: **identical run for
  run** (157 and 195 of 200; 2,511,024 frames), every record field but the served network's two float diagnostics
  (`act_entropy`, `surprisal`, within 1.5e-5), as two chains of the source itself differ (within 1.6e-5).

### What a lab job writes (and the training GUI)

**A job in the queue is never invisible** (the owner watches `training-gui.py` to see what the machine does; Nov 22
two lab trainings ran while it showed one queued batch). Every lab job runs under `triforce job run` (its work
announced, `jobs.announce`) with a log folder and a plan recorded in its row of the job queue, like `triforce train`
and the evaluations, so the GUI draws its progress; a job without one is still listed, from its row alone, as "no
progress data" (an old tree's command, `--no-log` evaluations, a script that reports nothing). Inside a job the
folders below are named for the job instead (`<yymmdd>_<NNN>_<agent>-<task>-<subtask>`, `jobs.label`).

- `triforce.lab.train`: `logs/<yymmdd>_<NNN>_lab-<name>/` (`--logs-dir`, `$TRIFORCE_LOGS_DIR`): `training.json`,
  kind `lab-train`, with the families, the run dir and the mode, and one run entry a family (`specialist`,
  `events`, `target_steps`, `target_iterations`; status pending, `running`, then `completed`, `early_stop`,
  `interrupted` or `error`); one stream a family, `<family>.jsonl`, in `triforce train`'s events (`lab.train.RunLog`):
  `start` (targets, steps an update, envs, arch), a `progress` an iteration (the run's iteration of N and steps,
  the same for every family, `sps`, `eta`, and in `metrics` the family's own `family/<key>/...` numbers without
  the prefix, success, balanced success, hearts, `rows_share`, `hits_taken_per_episode`, `need`, with the run's
  `teacher_coeff` (the weight the iteration trained with), `losses/teacher_kl`, `losses/aux_*` and PPO's losses),
  then `train_end` and `end`. The GUI shows the run as one group with a row a family: the iteration of N, the
  family's success and hearts, "rows 31% · hits 0.70/ep · teacher 0.80 · aux hit 0.120"; the group's time left
  is the families' (they train together). A family trains all its start rooms at once, so its success an
  iteration says mostly which rooms' few episodes finished then (others s1b's wallmaster: 1x45 at 98%, 7x0d at 3%,
  the family 21% ± 28%): its Success chart adds the success smoothed (successes over episodes, last 50
  iterations), and its Rooms tab (the web card's Rooms) a row a start room and door from the `room/...` metrics:
  success over the last 50 iterations episode-weighted, episodes and share, the seed / harvested and route / other
  layout splits, hits an episode, then each room's smoothed success over training.
- `triforce.lab.bench run` / `speed` and `triforce.lab.record`: `logs/<yymmdd>_<NNN>_lab-bench` (`-speed`,
  `-record`; `--logs-dir`), kind `eval`, one row (`events.progress_job`): the bench's episodes played of its total
  with the success so far after each key, the recorder's decisions recorded of its total.
- A script that runs as a job (an experiment) uses `events.progress_job(what, kind, total, unit=...)`
  and calls `update(done, success_rate)` as it goes: a folder and a one-line progress
  (`scripts/experiments/r36_merge_record.py`: decisions recorded).

### Sampling across families by need

`--sampling need` (`lab.collect.NeedSampler`): before each rollout, a family's **need** is how far its success over
its last `--need-window` (100) episodes of this run is below its target (`--need-target teacher`: its key's success
on the yardstick in `lab/reference.json`, "below its teacher"; or a number for every family; no episode yet: the
whole target), and its share of the rows is `(floor + need) / Σ (floor + need)` (`--need-floor` 0.05). Envs a family
stay fixed (each family's pool runs on its own threads); its **decisions an env** change instead, so the rows per
rollout stay `--steps-per-update`. A family with a large share takes longer to roll out than the others, which
then idle: the CPU time is the same, the wall time follows the largest share. Logged per iteration:
`family/<key>/need`, `family/<key>/recent_success`, `family/<key>/rows_share`.
`--need-target-for KEY=X` gives one family its own target (a part whose teacher is weak: a target above the
teacher's yardstick success).

### A family's teacher term, and rehearsal of the parts not rolled out

`--teacher-weight KEY=W` scales that family's rows in the teacher term (`ppo.joint_kl` weighted per row, divided by
all rows as before; default 1): `0` takes the teacher out for a part whose teacher is weak while the others keep it.

A lab run rolls out at least one env a family, so a run of `--parallel 8` rolls out at most 8 parts. `--rehearse
CACHE` keeps the others in the loss: a distillation cache (`scripts/experiments/r36_merge_distill.py cache`: the
teachers' rows of every key, `r36_merge_record.py`) is read once (`--rehearse-rows`, 300,000 by default, the same
number a key; `--rehearse-keys`, by default every key of the cache not in `--families`), and every PPO minibatch adds
`--rehearse-coeff` (1.0) × KL(teacher ‖ student) on as many of its rows as the minibatch has (`lab/rehearse.py`;
logged `losses/rehearse_kl`). That holds the rehearsed keys' choices, not their values: 2.0.6.0's PPO moved those by 1.24
on average, mostly up. `--rehearse-value-coeff` (0: off) adds that × ½(V − V_teacher)² on the same rows (logged
`losses/rehearse_value_gap`, the mean miss). The rehearsal does not fade. Its rows are the run's: drawn with the seed the run started
with (`--seed`, else 0), a resume's minibatch draws going on from a fresh seed. A cache whose rehearsed keys were
recorded with a switch off for a block the student reads (`cache.json` `recorded[].obs`; a cache without `recorded`
for a student reading any switched block) is refused (`recipe.check_rehearsal`), as `r36_merge_distill.py train`
refuses such sources: the student would be pulled toward the teacher's labels on inputs it reads as zeros.

`--state-route ROUTE` puts every family on one route's states alone (`lab.collect.route_only`: `state_routes:
[ROUTE]` for its start-state globs and harvested starts, the globs the route has no state for dropped, the curriculum
on the tracks explored from the route's states, linked under `target/route-tracks/`, or off when there are none).
The one network of the corrected route is trained with `--state-route d3first` (the owner, Nov 22: never on
`d2first`'s states); `r36_merge_record.py --state-route d3first` records its teachers' rows the same way.

## What a generation's tasks start from (2.0.3.0)

The owner, Dec 3 ("Training starts match real play", decisions 2026-12-03): "teachers may also start from arrivals
harvested from the previous model's whole games (real states from real play), the share a task setting, and segment
measurements are also reported from typical whole-game arrivals; staged kills are off by default, kept only where a
from-scratch teacher can't learn the room otherwise, with the evidence written down; the hearts and bombs draws are
refitted from 2.0.2.0's whole games by default, a task differing only for a stated reason." The tools and settings
are built; the numbers wait for 2.0.2.0's whole games (nothing below has been run). Until the table is refitted a
training of any `d3first` task is refused at launch (`triforce.inputs.check_arrival_table`, below; the review of Dec
3: before, the tasks silently drew nothing from the table); a PPO arm that must train before the refit says so in its
overlay (`chain_hp: 0`, `chain_bombs: 0`, with their reasons). The commit that brings the refitted table switches
every task to it, with no other edit. The share is 0.5 (the owner, Dec 4, question 28 of
`~/zelda/2.0.3.0-scout.md`: "the share of resets drawn from real arrivals 0.5"; it was 1.0, the builder's reading).

**The generation's defaults** are in `specialists/d3first/_generation.yaml`, which every `d3first` task extends: the
hearts and bombs draws (`ram_randomization`'s `chain_hp: 0.5` and `chain_bombs: 0.5`, half the seed resets from the
fitted table, and for the other half `hp`, `full_hp`, `bombs`, `bombs_share`, the draws of 2.0.1.0 and 2.0.2.0;
since 2.0.5.1 `chain_bombs: 0.8` and `bombs_share: 1.0`: four seed resets in five hold an arrival's bombs, the fifth
0-8, never the walked state's own bag), `harvested_fraction` (0: a task states its own share), `arrivals_from:
2.0.2.0` (the previous model) and the staged-kill switch. A task file states only what it draws otherwise.

- **A draw that differs needs its reason.** A task whose resolved `hp`, `full_hp`, `chain_hp`, `chain_bombs`,
  `bombs`, `bombs_share`, `room_bombs`, `room_bombs_share`, `room_bomb_counts` or `room_low_hearts` is not the
  generation's says why
  in `ram_randomization.reasons: {SETTING: 'why'}`. The loader checks the names; `triforce.starts.draw_overrides`
  finds the differences (it reads the generation's block), `tests/test_starts.py` fails on one without a reason,
  and `scripts/training_starts.py` lists it as an error. None is without one today (`AWAITING_A_REASON` in the test
  is empty): boss-manhandla's `bombs: [2, 8]` was removed, its bag now from the arrivals (the owner, Dec 4, question
  26). (boss-aquamentus and wallmaster drew `chain_hp: 1.0` without a reason; the generation's share is 0.5 now,
  so their files no longer state it.) ganon,
  patra, wizzrobe, boss-digdogger, like-like and vire stated `chain_hp: 0.5` with reasons from the old table's rounds;
  that is the generation's share since Dec 4, so they no longer state it (an idle reason is flagged).
- **Staged kills are off.** `_generation.yaml` clears what a family's own file stages (`room_kills: null`: a YAML
  null takes a map of the extended files away) and sets `room_kills_need_evidence`; the loader then refuses a
  `room_kills` entry without a `room_kills_evidence` entry of the same key, which must cite the run (`NAME/RUN`) or
  queue job (`#1234`) where a teacher trained from scratch without the staging failed the room. What was staged
  until Dec 3 (13 entries at 17 doors, and 7:0x1b's taken out the day before) is kept with its values and reasons
  in `specialists/d3first/_staged_kills_off.yaml`, which nothing loads. The families' own files
  (`specialists/<family>.yaml`, which `d2first` and the 2.0.0.x team read) are unchanged. The one staged-kill
  curriculum track on `d3first`, goriya's `d3first_7_49s_0~k4` (four kills banked at 7x49 from S), has no evidence
  either: goriya's task declares the seed untracked, and no training draws a track of a seed its task declares
  untracked (the train pool's `Curriculum::of_seeds`; `lab.collect.route_only` links none). The owner, Dec 4
  (question 27): staged kills off everywhere unless a teacher fails without them, that track too.
- **The fitted table** (`triforce/chain_hp.<route>.json`). `python -m triforce.chain_hp --model 2.0.2.0` (a queue
  job) refits it from the named model's whole games from power on (default: the landed version's
  `<store>/replays/2.0.2.0/1000/chains/route-po.jsonl`; a chain from a saved state or cut short is refused, M24):
  keyed by door (`7_1cw`, `9_27n`: a room entered from two sides has an entry a side, M22), each arrival's hearts
  and bombs together, with `provenance` (the model, the chain files by SHA-256, the code, the route's steps and the
  walk it was fitted under). An arrival's door is what its run's own record says (the room, the side Link crossed
  from the room before, the visit counted along the run; `arrivals.run_arrivals`), never the door today's route has
  at the record's step number: 2.0.2.0's games numbered the route before route65's change (292 steps; 275 after,
  every step from 0x48's shifted). `arrivals.RouteMap` files each under today's door where the two routes agree (a
  constant shift of the numbers is remapped), and from the first place they part leaves every arrival out; today's
  doors from there on (after route65: from 0x28 from S on, all of Dungeon 9) are `provenance.mapping.unfitted` with
  that reason, and the counts left out, by reason, are printed and kept. `chain_hp: p` draws the hearts and
  `chain_bombs: p` the bombs of one arrival at the start's own door in a share `p` of seed resets (one share draw
  and one arrival for both); a door with fewer than `MIN_CHAIN_SAMPLES` (5) arrivals keeps the `hp` and `bombs`
  draws. A task that names the model its arrivals come from (`arrivals_from`, every `d3first` task by the
  generation's block) draws only from a table keyed by door that says it was fitted from that model
  (`env::config::GameData::arrivals`, `check_chain_hp`; a load draws nothing from another). **At launch**
  (`triforce train`, `lab.train`) `triforce.inputs.check_arrival_table` refuses such a task while the namespace's
  table is missing, of the old format (today's: hearts by room, Teach61's refit of Dec 2), of another model, or
  fitted on another version of the route's steps, naming the refit and the overlay that trains on the old draws
  instead (`chain_hp: 0`, `chain_bombs: 0`, with reasons); with the refitted table it lists every seed door that
  falls back, and refuses one that neither the table (`unfitted`) nor the task declares
  (`ram_randomization.fallback_doors: {DOOR_GLOB: 'why'}`, read by the check only). A task that names no model
  reads the old format as before; `chain_bombs` is refused on it. `scripts/training_starts.py` warns of every
  override a task's own share of 1.0 hides (drawn only at fallback doors; none today: under the builder's 1.0 they
  were Gleeok's `full_hp: 0.25` and Manhandla's `bombs: [2, 8]`).
- **Harvested arrivals** (`python -m triforce.arrivals`, its module doc). `harvest --model 2.0.2.0 --out DIR` (a
  queue job) plays each of the model's whole-game replays once on the emulator and writes the machine before every
  room entry the route makes (`DIR/<family>/d3first_<door>_h<seed>_<n>.state`, at most 300 a door), with
  `DIR/harvest.json`: the model, the games, the code, the doors, and the route, walk and state format the states
  were last validated against. A task draws them with `harvested_fraction: SHARE` (and `harvested_states`, a path;
  or `harvested_snapshot: NAME`, a store snapshot no other task need read, 2.0.3.0; else the checkout's folder, its
  pin or the store's current snapshot). A named snapshot the store lacks is an error at the training's checks and in
  `scripts/training_starts.py` and `training_inputs.py`; the run records it as its harvested source (`run.json`
  `data`, the manifest's `sources`, the store summary), and `--data harvested=X` naming another is refused. The
  bench (`triforce.lab.bench`) and `triforce.harvest_audit` do not follow the field: they read the checkout's
  snapshot (the audit `--snapshot NAME` when passed). `inputs.check_harvested` refuses a folder
  harvested from another model than `arrivals_from`, on another route, or validated against another route, walk or
  state format (`python -m triforce.arrivals check DIR`; `validate DIR`, a queue job, checks every state against
  today's route again and moves the ones it cannot be in to `DIR/invalid/`). A reset from a harvested state keeps
  its hearts, bombs and room memory and takes only the task's room values, as before. A PPO arm that draws its own
  arrivals (a chain's `--harvest` folder, which carries no manifest) says so in its overlay with `arrivals_from:
  null`: once the generation names a model, a folder that does not say what it is of is refused otherwise.
  Since Dec 25 an arrival without the item its room can't be won without is left out (`NEEDS-FOOD`: the hungry Goriya of
  7x28; `NEEDS-ARROWS`: Gohma; `harvest_audit.needed_items`; the audit marks such a state `ITEMS`): a game can pass both
  shops by and still reach 7x28, 9 of 298 arrivals in `261219-gen7h`. Games of one team played by two builds may be
  harvested together (`played.codes`).
- **Which games training may learn from** (`scripts/training_set.py`): seeds 0-999, 5000-42999 and 45000 up. 2.0.6.0's
  official sets are seeds 0-4999 and picks were read on seeds from 1000, so a game of 1000-4999 is a measurement.
  2.0.6.1's official sets are 40000-44999: 40000-42999 teach the next version and 43000-44999 stay held out, for its
  games paired with 2.0.6.1's. The script takes the
  training seeds' games out of a set, as a set of its own (records, provenance, links to the replays) that the harvest,
  `chain_hp --model` and `visit_index build` read as any; seeds outside the rule are refused.

**The two-way segment measurement.** A segment measured from a saved state judges the room with that state's bag
(M24: Dungeon 7 read 81.3% from its saved state while the whole game passed 67.7% of the runs that entered it).
`eval-chain --from STATE --arrivals SET` starts each run from one of SET's arrivals at STATE's door instead (SET: a
harvest's folder or a harvested snapshot's name; the run's arrival by its seed alone, `_native.arrival_index`, so
two teams on the same seeds start from the same arrivals; the room's memory as saved; the output's provenance and
every replay's META name the set, its model and the door). `python -m triforce.arrivals plan NAME --team TEAM
--arrivals SET [--runs 300 --first-seed 1000 --segments d7,post-d5]` prints the queue command that plays every
saved-state segment of the route's table both ways (`<segment>` and `<segment>-arrivals`) as one `eval-batch`;
`python -m triforce.arrivals compare --dir FOLDER` (the batch's output folder: `runs/NAME`, with a store team the
job's `chain/` folder of the store) prints the two side by side: the runs that finished, the difference with its
standard error, and the hearts and bombs each start held.

**Mined demonstrations: the visit index (2.0.5.0, VisitIndex, Dec 14).** A set's whole games hold real visits good
enough to show a network: `python -m triforce.visit_index` (its module doc) plays every replay of a chain set once
on the emulator alone and judges each route visit frame by frame against the owner's criteria (no damage, judged by
Link's invincibility timer rising with the clock off as well as by health, a Bubble's touch and the whirlwind's
pickup excused; no key spent on a door off the route; the step's key taken and the room cleared where it says
`clear: true`, a Zora left in the water and Ganon once killed excused; every bomb drop in reach taken below the bomb
maximum and the room's bombs taken below the route's `treasure_below`; every heart in reach and every fairy taken
unless Link leaves at full health; the step's own exit with nothing cheated, no clip off the route's way and no
BOOMERANG; a clock taken where the route fences it), dropping a visit at its first failure. `build SET --part I/K
--jobs N` judges a slice of the games (a short job each), `merge SET` writes `<SET>.visits.jsonl.gz` beside the
records (a header with the criteria version and the code commit, then only the qualifying visits: game, step,
frames in the replay, the bag on entry, the clock, waits and reversals, the entry state) with
`<SET>.visits.summary.json` (every visit's frames per step, the failures by reason) and `<SET>.visit-states/` (each
qualifying visit's arrival, or the identical one of a harvest named instead). `sample SETS --n 150` takes N visits a
room by the owner's rule (the qualifying visits under the 10th percentile of the visits' frames, else the 20th, else
all of them; the hearts x bombs groups in proportion, the clock about 5% of a group, one visit a game, fewer waits
and reversals first), stratum by stratum since Dec 22: a room's visits are split by whether the route's objective was
to fight there, by whether a heart or a fairy lay in reach while Link was hurt, and (Dec 26) by whether a pack of bombs
fell that his bag had room for, N is shared among the strata as
all the room's visits split, failing ones included, and the rule runs in each on its own visits' frames, so a
room's fights, its hurt drops and its packs are shown as often as arrivals meet them and not lost to its fastest crossings. A
stratum with fewer qualifying visits than its share is taken whole and the rest goes to the room's others; the
sample's header and the report's "The strata" mark it **short** (the games must supply more there). An index built
before the strata gets them from the set's records when it is read. `report SETS --scripted data/demos/NAME`
writes the coverage report.
A change to a criterion bumps `CRITERIA_VERSION`, and every reader refuses an index of another version: build again.
A set of another version is judged on its own route: `--route-steps FILE` (the table its code's
`_native.route_steps` writes; `scripts/visit_index_checks.py` shows the one-liner).

**The sample as demonstrations** (2.0.5.0, MinedDemos, Dec 14): `demos SAMPLE --out DIR --part I/K --jobs N`
plays each sampled visit again through today's family task from its entry state (loaded exactly, nothing drawn),
the old network's recorded actions fed in, and writes today's observation and mask with the old action; a visit is
dropped whole where today's mask forbids one of its actions or the play leaves the replay (a decision at another
frame, another machine at a decision or at the episode's end, an episode that ends early, late or in no success).
`demos-merge SAMPLE --out DIR` writes one `mined-<door>.npz` a route step and `mined-demos.json` (per step: sampled,
converted, dropped by reason, rows; per family the task's `demos: {files, groups}`, one group a step). Check the files
with `scripts/demo_hits.py --bubbles` (a Bubble's touch is no hit, the index's rule).

**2.0.5.1's demonstrations** (the lead, Dec 18): demos snapshot `261218-gen12`, mined from 2.0.5.0's 5,000 official
games (150 qualifying visits a route step) and rewritten (`~/git/triforce-gen65/target/demo205/full/manifest-report.md`),
named on `_generation.yaml`'s data line and at launch (`--data demos=261218-gen12`: installed, not the store's
current). Every step is mined, 0x17's and 0x5d's too (2.0.5.0 kept their scripted `r59-*` pairs, which the snapshot
does not hold); every task's `demos:` block names one `mined-<door>.npz` and one group a step at a clone weight of
0.05. `tests/test_inputs.py` (`test_every_generation_tasks_demos_resolve_in_the_generations_snapshot`) resolves
every block against the snapshot, checks each file against its door in the snapshot's `mined-demos.json` and that no
file of it is left unnamed: a name the snapshot lacks would otherwise refuse the training at its launch.

**2.0.6.0's demonstrations** (Dec 19): demos snapshot `261219-gen14`, the same corpus re-rendered under observation
schema 14 (`docs/bomb-proximity.md` §9: base `261219-mined14`, then `demo_rewrite finish --rerender --as`), every
visit's choices kept; `--data demos=261219-gen14`.

**2.1.0.0's data** (Dec 26), all of it from 2.0.6.1's official games on seeds 40000-42999 (43000-44999 are held out,
`scripts/training_set.py`). None of the snapshots is the store's current one: demonstrations and tracks are pinned in
`triforce/data_pins.yaml`, a launch names the harvest (`--data harvested=261226-gen8h2`; without it it is refused).

- `harvested/261226-gen8h2`: 79,772 arrivals at 266 doors. They were played on the console's first timing and checked
  against the walk of the second.
- `demos/261226-gen17`: 150 qualifying visits a route step, their bags and hearts as arrivals bring them (the fastest alone
  held one empty bag in 150 at 7x2a, arrivals one in two), at most half of a step's rewritten, with 0x31's wrap and 9x10's
  push by script. Not to be had from these games: hurt visits with a drop where a hit nearly always follows (7x1c, 5x24,
  8x5e: the sample marks them `short`), and empty bags at 7x19 and 7x1a, where the route grants the bomb.
- `trajectories/261226-gen17`: `261219-gen15d` with 163 of its 219 stale plain tracks replaced. Of the old track and every
  search from the new walk (up to seven seeds) the best by 20 decisions a heart lost, its own decisions, and 60 for a whole way off the
  games' (the share of its points more than 24 px from every point of the door's demonstrations): on average 1.5 hearts lost
  instead of 2.1, 56 decisions instead of 70, 13% of the way off the games' instead of 24%. 9x04's now goes W along row `$6D` to X
  `$90` as every game does ([M31](training-mistakes.md)). The rules' and fighters' tracks stay.
- `triforce/chain_hp.d3first.json`: hearts and bombs from the same games.

### Two curriculum switches, off unless a task sets them (2.0.4.0, T4)

2.0.3.0's lesson (docs/retrospectives/2.0.3.md, "7x0d"): a curriculum stuck on one room holds back the family's
other rooms, and a room's part after its fight trains last and least. The owner's plan of Dec 7 (docs/decisions.md)
asked for both as task switches, each measured against its absence before it is a default. In the task's
`curriculum:` block (`env::config::CurriculumConfig`; `env::curriculum` holds the rules):

- **`stuck: {episodes: N, success: S}`**: the starts of a backward track's current stage since its point last moved
  are judged in blocks of `N`; a block won at a share under `S` retires the track as stuck (`stuck: true` in the
  run's `curriculum.json`), any other block starts the next. A retired track is never drawn again in the run (an
  episode still in flight counts nothing), so its door trains from its seed states alone and the track's share of the
  curriculum goes to the family's other tracks. The episode that retired it carries `stuck` in its terminal info
  (`curriculum/stuck`, `room/<room>/<entry>/curriculum_stuck` in `metrics.jsonl`). A continuation without the rule
  draws the track again. **Measured** (`scripts/experiments/r44_t4_stuck_measure.py`, the rule replayed on every gen2
  and gen3 teacher's `metrics.jsonl`: 86 runs, 683 room curricula): `{episodes: 300, success: 0.05}` flags six, all
  known stuck tracks: 7x0d in gen3-wallprobe A, C and D and 1x45 in E (300-iteration arms; never moved;
  gen3-others/s1's 7x0d stopped after 264 such starts), 1x45 in gen3-wallmaster/s1 (flagged at it168; its point moved
  by itself only at it702, and 7x0d turned right after) and pols-voice's 8x4c cave in gen3-others/s1b (flagged at
  it128, moved at it448). 200 starts flag eight (gen3-others/s1's 7x0d and 8x4c too), 800 only the 1x45 and 8x4c ones.
- **`phase_starts: SHARE`**: that share of the resets starts from one of the task's *phase tracks*: a one-point
  track (`<door>~phase-<kind><k>/0000.state`, its `trajectory.json` with `phase`, the kind: `clear`, `flush`, `dock` ...,
  `env::curriculum::PHASE_KINDS`) whose state is a moment inside the room, drawn a kind alike, then a door of it
  alike, then one of that door's tracks (7x0d's ~300 `flush` starts do not drown its one `clear`). It starts as a
  track point inside the room does (its bag, kill counters and drop cycle kept, the hearts drawn, its door's route
  step, the room's entry facts its `entry.state`'s, the path's first point, where it has one) and is never retired;
  the next `fraction` of the draw is the backward tracks' (the task refuses `phase_starts` + `fraction` above 1, and
  `phase_starts` without `enabled`). Phase tracks are loaded only while the share is above 0 (a task without it reads
  the folder as before) and for every seed state of the task, those it declares `untracked` too (7x0d's way: no
  backward track, starts at the clear); a share with none of them is an error. Logged apart from the curriculum
  (`phase/episodes`, `phase/success_rate`, `room/<room>/<entry>/phase_episodes` and `phase_success_rate`; none of
  the curriculum's linger or block counts), so the health check's curriculum flags read the backward tracks alone.
  The lab links every phase track of the route into the family's shared link folder, whatever a task's share.
  `scripts/phase_starts.py` writes the `clear` kind: the state at a room's clear (monsters seen, then all dead and no
  death sparkle running), for the `clear: true` route steps with a block, stairs, a treasure the route takes or the
  exit's shutter after it, from the walked door's explorer path (its track in the family's folder, an `untracked`
  door's too, or `--explore N` as the walk explores, the step's kills asked); `r40_tracks.py audit` gives such a track
  the verdict `phase` (in its seed's room) and `compose` adds it. On the store's snapshot `261205-gen11`, every
  d3first family's task: 133 phase tracks for 38 of the 269 seed doors (17 families; after the clear a treasure 43,
  the exit's shutter 37, block and stairs 31, treasure and shutter 19, block 3); 7x0d's clear is point 186 of its
  explorer track (the five Wallmasters gone, the Bubbles alive; block and stairs, 25 decisions to the end).
  Clears from real games are the same kind: `scripts/experiments/r44_6x39_clear_starts.py` (2.0.4.0, the 6x39 fix,
  `~/zelda/research/6x39.md`) takes the machine at the clear of 2.0.3.0's own 6x39 visits (each replayed in the env
  from its arrival, its RAM checked against the replay's at every decision), `d3first_6_39n_0~phase-game<seed>v<visit>`
  (not `~phase-clear*`, which `phase_starts.py` clears from its `--out`), drawn by `experiments/r44/vire-6x39.yaml`.
  The `dock` kind (2.0.5.1, `scripts/dock_starts.py`) and the `open-wall` kind (Dec 25, `scripts/open_wall_starts.py`)
  are the sections below; `wrap` and `push` (Dec 26, `scripts/taught_ways.py`) are "Two ways taught by script".
- **`phase_kinds: [KIND, ...]`** (Dec 25): only these kinds are drawn. Without it every kind the folder holds for the
  task's doors takes an equal part of the share (darknut's folder holds the walk's `clear` starts beside 8x3e's
  `open-wall` ones). A room slot whose room has none of the task's phase tracks, while its family's other rooms have
  them, draws no phase starts and says so.

**A stage-1 arm turns one on** in its task's overlay (a yaml that `extends:` the family's d3first task, mappings
merged key by key; given as `--families KEY=YAML`), e.g. `specialists/experiments/<arm>/wallmaster.yaml`:

```yaml
extends: ../../d3first/wallmaster.yaml
curriculum:
  stuck: {episodes: 300, success: 0.05}
  phase_starts: 0.2
```

and the trajectories snapshot the run reads must hold the phase tracks (`phase_starts.py --out DIR`, then
`r40_tracks.py audit` and `compose --add DIR` into a new snapshot); `--same-recipe-as` the arm without it then
differs by the `curriculum` key alone.

### 8x3e: starts with the hole open (Dec 25; off)

Blue Lagoon 2 (six Blue Darknuts, all killed for the E shutter) has a bomb wall N that is no way of the route. A weapon
bomb opens it (23% of 2.0.6.0's games), and once it is open he leaves by it in 7.9%: 91 of 5,000 games, each by a MOVE N
he chose, unshoved, the critic seeing no loss (PreFacts, `~/zelda/research/next-version/pre/1b-wrong-door-8x3e.md`). No
mask: the hole is a play the game allows, and the network is to choose for itself.

- **The starts.** `scripts/open_wall_starts.py SET.jsonl ... --out DIR` (a queue job) finds, in whole games training may
  learn from (`scripts/training_set.py`), the moments with the N wall open and Link in the N half of the room, Darknuts
  alive or dead, takes one a visit, and plays the visit's recorded decisions through the Darknut task's env up to it from
  the visit's arrival, the RAM checked before each: the start is a real game's machine, whether that game went on to win
  or left by the hole. The tracks (`darknut/d3first_8_3es_0~phase-wall<seed>v<visit>`) belong in the trajectories
  snapshot the generation names.
- **The switch.** `specialists/d3first/_open_wall_starts.yaml` draws them at 15% of the task's resets; list it last in
  `darknut.yaml`'s `extends:`. The Olive Garden's own teacher (`darknut@d3first[5x05]`) trains on the same task and draws
  none.
- **What the wrong exit pays** (checked Dec 25: seed 48's lost visit played through the task's env): the step into 8x2e
  ends the episode `exit-wrong`, a soft failure: terminated, nothing bootstrapped, -21.0 (the terminal 20 and the hearts'
  quit price of 1; the exit's own -0.25 is lost in the clamp). So a teacher's critic is paid the loss, but 2.0.6.0's
  Darknut teacher met the hole too seldom to see it: beside the open hole its value is 10.7 before an exit N and 11.2
  where he stays, and the landed network's is the same (`~/zelda/research/next-version/pre/value-by-room.md`).
- **What to read in the teacher:** `phase/success_rate`, visits left by N in under 0.5% of arrivals (2.0% in 2.0.6.0's
  games), and that he still bombs Darknuts as often: the starts teach him to stay, not to save the bomb.

**2.0.6.1 needs none of it** (Dec 26): with no weapon bombs in the Blue Lagoons, none of its 5,000 official games left 8x3e by
the hole (4,639 visits; the 8 games that ended there are deaths, no bomb laid in any). The switch stays off for 2.1.0.0.

### 7x0d: starts under the clock (2.1.0.0's second student)

A clock taken while Wallmasters are still in the wall freezes them there: the room is never clear (docs/architecture.md
"The way out of a stranded fight"). The objective is then out by the W door and in again, which no network has learnt:
2.1.0.0's stayed till its steps were over in 12 of 54 such visits.

- **The starts.** `scripts/clock_starts.py REPLAYS_DIR ... --harvest SET --out DIR` (a queue job) takes, from recorded
  runs of 7x0d from whole games' arrivals, the first decision with that objective, and plays the run's decisions through the
  Wallmaster task's env up to it, the RAM checked before each. Runs and arrivals are of training seeds alone. The tracks
  (`wallmaster/d3first_7_0dw_0~phase-clock<seed>`, kind `clock`) belong in the generation's trajectories snapshot.
- **The switch.** `specialists/d3first/_clock_starts.yaml`, on in 7x0d's own task alone (`experiments/r44/wallmaster-7x0d.yaml`
  extends it): the kinds `flush`, `clear` and `clock` at 0.45, 15% each, the first two as often as before. `wallmaster.yaml` stays
  free of it: 1x45, the 100% route and the recorder build on that file. The tracks are in `trajectories/261228-gen18` (410 of
  them, from 74 training games' arrivals; everything else as in `261226-gen17`).
- **What the way out pays.** `endings: {clock-out: success}`: leaving W ends the episode as a success where it began
  under the clock. A Link who takes the clock himself and leaves ends in a neutral `retreat`, so taking it never pays.

### Two ways taught by script: 0x31's wrap and 9x10's push (Dec 26, for 2.1.0.0)

The games hardly show either (2.0.6.1's network wraps in 0 of 1,000 visits to 0x31; 2.0.6.0 pushed 9x10's block W in 1 of 40), so
`scripts/taught_ways.py` plays them with the env's own actions, from real games' machines, and writes both starts and
demonstrations: at each decision the MOVE that leaves the shortest rest without a hit, in 9x10 a search for the shortest way
out. A Bubble's touch is allowed there: it takes no health, and the 160 frames without the sword fall into the emptied room
and the cellar behind it. Nothing is written into the machine.

- **`wrap HARVEST`**: from every harvested arrival at 0x31 from N, S along the W side, W to the edge, CLIP W, out E. Two
  starts an arrival (phase kind `wrap`): on the way S, and at the W edge on a row that offers the clip. The whole way is
  `mined-0_31n.npz`, in place of the walks across. It needs ow-ghini's `clips: {wrap_ways: true}`.
- **`push SETS`**: 9x10 from S at its last kill in a training set's games, where the whole trip's side is W and the script
  is out sooner than the game was; every third start further on, on the scripted way to the corridor (phase kind `push`). It needs wizzrobe's `reward: {push_trip: true}`.
- **`demos`**: a rewritten corpus with both ways in it: 0x31's file from `wrap`, and 9x10 from S as each visit's own fight
  and then the scripted push, where that is faster than the visit's own way out (80 of 149 visits, 430 frames against 507 from
  the last kill; with the touches refused it was 45, 456 against 503); else the fight alone.

### The dock warps: a missed whirlwind a failure, and dock starts (2.0.5.1)

The owner approved CaveEntry's proposal 2, "Teach the moment" (`~/zelda/research/cave-reentry/README.md`, "Why the
RECORDER at 0x3f fails to carry Link"). A dock warp's RECORDER freezes play for its plays (two at either dock: 302
frames), and the whirlwind then comes from the left edge at 2 pixels a frame: about 47 frames to Link at 0x3f's spot
(X `$58`), about 19 at 0x55's (X `$20`). It picks him up by the ordinary touch test, so a hit in that wait (his
invincibility timer running) lets it pass, and none comes again that visit. 2.0.5.0 plays the moment it stands on
the spot. In its 5,000 official games:

| dock warp | games reaching it | games missing it | visits | missed visits | Link hit in a missed visit | hit in a carried visit | a miss to the next try (frames, median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0x3f from N (step 189) | 3,983 | 222 (5.6%) | 4,263 | 281 (6.6%) | 279 | 500 of 3,982 (12.6%) | 1,258 |
| 0x55 from N (step 147) | 4,209 | 130 (3.1%) | 4,254 | 142 (3.3%) | 141 | 370 of 4,112 (9.0%) | 1,159 (45 misses) |

(`route-po.jsonl` and `route-po-fresh.jsonl` of `~/triforce-shared/replays/2.0.5.0/1000/chains/`; a miss is a visit
of the step that ends `retreat` or `exit-wrong`; the last column is the missed visit and the way back to the next
visit of the step. At 0x55 only 45 misses came back: after the other 97 Link went on W through 0x54 into step 155
without the meat or the arrows, and 96 of those games ended in Dungeon 7 (`goriya@d3first exceeded 2000 steps`): a
fault of the route's step choice found by this count and fixed apart, on CaveEntry's branch `WhirlwindPending`.)
Both docks miss the same way, so both are taught the same way, in ow-zora's d3first task. No mask and no forced
wait: the network sees the Zora's state, the fireball and Link's own flashing, and chooses.

**What the freeze does** (FableDockWarps' review, Dec 19, against the disassembly; the research's "the freeze stops
the world" holds for positions only). The freeze skips the play update (asm:Mode5Play_Update): nothing moves, and
Link's invincibility timer stands, so a Link flashing when he plays is flashing when the whirlwind comes. The object
timers are counted in the NMI and run through it (asm:Nmi_Isr@UpdateTimers; zelda-asm `docs/items.md` "Recorder"):
the Zora comes out of each freeze a state further on its cycle (one that had sunk is a new Zora surfacing on another
square in the wait), a fireball it holds flies at once, one in the air goes on from where it stood. So the moment
of the play decides, by what is in the air and where the Zora is in its cycle; where the next Zora surfaces is the
part nobody can see. A RECORDER played at once from 196 dock starts of each dock (built from 2.0.4.0's arrivals,
`261214-gen6h`, as a smoke of the builder; the generation's are built from 2.0.5.0's):

| the Zora at the play | 0x3f starts | missed at once | 0x55 starts | missed at once |
|---|---:|---:|---:|---:|
| sunk (its mound of 96 frames), no fireball out | 39 | 5.1% | 68 | 5.9% |
| surfaced, before its shot | 18 | 11.1% | 9 | 11.1% |
| rising (the mound of 32 frames) | 30 | 20.0% | 30 | 0.0% |
| sunk, its fireball still out | 61 | 23.0% | 33 | 15.2% |
| surfaced, after its shot | 46 | 41.3% | 51 | 19.6% |
| all (0x3f: 2 more with no Zora; 0x55: 5 with it under) | 196 | 22.4%, and 5.6% carried off elsewhere or rafted away | 196 | 10.2%, the other 176 carried |

The missed plays' hits fell 6-49 frames after the freeze at 0x3f (median 34) and 7-105 at 0x55 (median 18). A play
at a moment drawn blind misses about one time in five at 0x3f and one in ten at 0x55 (the whirlwind reaches X `$20`
in about 19 frames, X `$58` in about 47); 2.0.5.0's own moments miss 6.6% and 3.3%. The order of the Zora's states
is the same at both docks but for the rising mound. The builder's walk to 0x55's spot loses more than 0x3f's: 196
starts kept of 307 walks (85 left the room on the way through the wrap, 21 ended off the grid, 5 off the row in the
wait) against 196 of 239.

- **The ending.** `endings: {whirlwind-missed: soft-failure}`: the step on which the room's whirlwind has left the
  screen without Link ends the episode as a failure (`env::rewards::whirlwind_missed`,
  `zelda::whirlwind::missed`: summoned this visit, no whirlwind object left, Link not carried): the terminal
  penalty of 20 and, as ow-zora prices hearts, the quit charge of at most 1. Before, the episode went on to a
  neutral `retreat` through one of the room's edges, so a miss cost only the exit it did not reach. It is seldom the
  RECORDER's own step: the hit ends that step (the macro's `Damage` interrupt) with the whirlwind still crossing
  (120 frames edge to edge), and the ending comes on the later decision in which it leaves, or in which Link leaves the
  room before it (since Dec 28 the room's edges are retreats from the hit on). Opt-in by naming it, as
  `drops-left` is; evaluation ends there too (a neutral `retreat` was no success before either: the success rate
  reads the same, the failure is now named); a chain goes on (the way out and back is the route's; its reward
  record's next episode starts in the missed room, a start training never has).
- **The starts.** `curriculum: {phase_starts: 0.15}` draws 15% of ow-zora's resets from the `dock` phase tracks,
  half at each dock: Link in the water on the spot with RECORDER offered, at moments spread evenly over the Zora's
  cycle (about 195 frames: a mound 32, surfaced 65 with its one fireball 17 frames in, a mound 96). The walk from the
  raft to the spot takes the same time in every game, so until now the spot was seen at one slice of the cycle, and
  the curriculum's own dock points go as its tracks complete. ow-zora has 20 seed doors, so a dock's entry draws
  about one reset in twenty of the seed draws; the share gives each spot 7.5% of all resets.
  `scripts/dock_starts.py OUT [--snapshot HARVEST]` (a queue job; 392 starts a dock by default, every wait 8 times)
  builds them: a real arrival of the previous model at the dock's door (a harvested start: its hearts, bag and
  counters), walked by the env's own actions the way 2.0.5.0 walks (0x3f: beside the dock, X `$58`; 0x55: the wrap,
  X `$20`), then held on the spot 0-192 frames, start `i` of a door at wait `i` of a fixed round of the multiples of
  4. Nothing is written into the machine. A fireball that came during the wait has hit him: its shove is waited out
  and the start is the first decision after it, him flashing; only a Link knocked off the row or onto the raft is
  dropped, counted by wait. Each track's `trajectory.json` says what the Zora and its fireball were doing and how a
  RECORDER played at once ends (`play_now`), and `OUT/dock_starts.json` holds the table above for its build, the
  drops by wait, the flashing starts and where on the row the starts stand. A reset from one keeps its bag, draws
  the hearts and draws the RNG again, so one state has many futures.
- **Why phase starts and not a draw at the reset.** The mechanism exists (drawn by kind and door, never retired,
  logged apart as `phase/episodes`, `phase/success_rate` and per room, so a teacher's read shows the spots' success
  directly); the states are files that can be counted and audited before a training (`r40_tracks.py audit` gives
  them the verdict `phase`); the reset code is untouched. A wait drawn at the reset would need the env to walk Link
  to the spot itself or to keep the backward tracks' dock points alive, and would leave nothing to audit.
- **The data.** The tracks belong in the trajectories snapshot the generation pins (`r40_tracks.py compose --add
  OUT`), built from the harvest of 2.0.5.0's games. Until the pinned snapshot holds them at both docks, 49 or more
  each (`inputs.dock_gaps`: one round of the waits; tracks at one dock alone would take the whole share), a training
  of ow-zora is refused at launch, and `tests/test_inputs.py` expects exactly that refusal.
- **What to read in the teacher** (the review's learning-signal points; nothing built for them):
  - *Link hit in a dock visit.* A miss costs about 31-41 in all (the terminal 20, the quit charge, the success not
    earned); a half-heart hit about 0.55 and the exit's share. So "stand until the fireball lands, wait out the
    flashing, then play" is a cheap sure policy, and it costs half a heart a dock (and the beams before the magic
    sword's cave at 0x3f). 2.0.5.0's carried visits are hit in 12.6% (0x3f) and 9.0% (0x55): read the hits beside
    the misses, and if they rise, the lever is the hit's price on the spot, not the ending.
  - *Where it plays at 0x55.* RECORDER is offered anywhere in the water W of the dock; the whirlwind reaches X in
    about X / 2 frames, so the spot beside the dock (X `$78`) waits about 63 frames against 19 at X `$20`. The
    starts stand at X `$20`, where 2.0.5.0 plays (145 of its 150 demonstration visits) and its tracks lead; a
    teacher that plays at `$78` is not helped by them. (The same arithmetic says a spot further W at 0x3f would
    shorten its 47 frames, if the clip is legal there: not checked.)
- **Tests.** `crates/env/tests/specialist_env.rs` `a_missed_dock_warp_ends_whirlwind_missed_where_the_task_names_it`
  (both docks, a room with no monster: carried ends `exit-correct`; missed, by Link's invincibility timer written
  before the play, ends `whirlwind-missed` only where named); `zelda::whirlwind` `missed` on synthetic RAM;
  `tests/test_dock_starts.py` (the builder on the emulator from each dock's walked door state: every wait once, every
  part of the cycle stood at, flashing starts kept, both outcomes of a play at once, the Zora gone after a play's
  freeze where its mound had frames left, two builds byte for byte, the curriculum's draw, and from the drawn starts
  a miss of the game's own making ending on a later step than the RECORDER's, in the dock's room).

## Memory: training a recurrent network

A `LabNet` with memory returns a state from `initial_state(batch)` (`[batch, ...]`) and takes and returns it in
`heads(obs, state)`; `LabNet.recurrent` is then true and the lab trains it on sequences:

- **Acting** keeps the state per env in the server (above).
- **Readying a rollout** (`RolloutBuffer.recompute_sequence`, from `ppo.Collector.ready`): the learner's network runs
  over the rollout in order, every env at once, from the state the env's last rollout ended with (`Collector.carry`),
  the state starting over where a row starts an episode; it replaces the acting log-probs and values as for any
  network, and keeps the state at the start of every `--bptt` decisions (`chunk_states`, default 16).
- **The update** (`ppo.PPO.optimize`, and the imitation update): minibatches of whole sequences; each is unrolled from
  its stored start state (`LabNet.unroll`, resets at episode starts inside it), the gradient flowing within the
  sequence (truncated back-propagation through time). Steps per env must be a multiple of `--bptt`.
- The reference class is `nets/gru.py` (`gru`: today's encoders, a projection, a GRU cell, towers, today's heads;
  state `[B, core_dim]`). The head entropies logged after an update are computed row by row from the initial state
  (diagnostics only). Not with `--demos` (demonstration rows are no sequences).

```
python -m triforce.lab.train --name mem --families zol stalfos-keese-gel --parallel 8 --iterations 200 \
    --arch gru --arch-config '{"hidden_dim": 256, "core_dim": 256}' --bptt 16 --seed 36
```

## Auxiliary targets

**What the rollout carries.** Per decision, besides the reward and the frames: `health_lost` (hearts the action's
step lost, net of what it gained), `hits` (monster hits it dealt, as the game showed them, no look-ahead) and
`blocked` (round 38: a Bubble's touch landed during the action, `zelda::Change::bubble_touched`: the sword blocked
for 151-160 frames, Link shoved, no health lost) (`RolloutBuffer`, written by the pool from `StepInfo`). With
`--try-others K:P` (training only), on a share P of
the decisions (drawn by the decision's key) the policy's next K candidates after the action taken (the Rust actor's
ranking, `Actor::alternatives`; a served network's from its logits, `policy::logits::Heads::ranked`: a sample
without replacement from the policy) are each tried in the env (`PoolEnv::trial`, the game's own future, back to
exactly where it stood: the play is unchanged, decision for decision, `tests/test_lab_aux.py`); `tried_actions`,
`tried_lost` (1 lost health, 0 not, -1 untried), `tried_blocked` (1 a Bubble's touch landed, read from the trial's
RAM at its end; -1 untried) and `tried_frames` keep them. Cost: each trial emulates its action
from a checkpoint and back (no observation, no network), K·P trials a decision. Logged per family:
`family/<key>/frames_per_decision`, `family/<key>/tried_frames_per_decision`, `family/<key>/hits_taken_per_episode`
and `family/<key>/bubble_touches_per_episode`. Measured (Nov 22) on goriya's
`d3first` rooms (`goriya@d3first`, its route run `r32d1-goriya` training, 8 envs, 10 iterations of 4,096 decisions,
iterations 2-10; the machine at load 40-45, so the rates are noisy):

| `--try-others` | rollout decisions a second | frames a decision played | trial frames a decision | frames emulated a decision |
|---|---:|---:|---:|---:|
| none | 399 | 17.7 | 0 | 17.7 |
| `4:0.25` | 425 | 17.7 | 14.7 | 32.4 (1.8×) |
| `8:1.0` | 114 | 17.9 | 117.0 | 134.9 (7.6×) |

`4:0.25` costs nothing measurable at this load (one trial a decision on average); `8:1.0` (eight trials a decision,
and on the Rust actor a network pass a candidate to rank them) makes the rollout 3.5× slower.

**The losses.** A network returns named auxiliary outputs in `Heads.aux`; `--aux OUTPUT=TARGET:COEFF` adds
`COEFF` × a loss on that output (`lab/auxiliary.py`), in PPO and in imitation:

| target | label (per decision) | loss |
|---|---|---|
| `hit` | the action lost health | BCE on logits; a per-action output also on every tried candidate's verdict |
| `hit_or_blocked` | the action lost health, or a Bubble's touch landed (round 38: a head that learns to avoid Bubbles as it avoids damage) | as `hit`, the tried verdicts `tried_lost` or `tried_blocked` |
| `damaged` | the action dealt a monster a hit | BCE on logits |
| `hearts_lost` | hearts lost (net, ≥ 0) | ½ squared error |
| `frames` | the action's frames / 16 | ½ squared error |

An output `[B]` predicts for the action taken; `[B, 352]` one value per joint action (`kind * 32 + direction * 4 +
duration`), read at the action taken (and the tried ones). Logged: `losses/aux_<output>`,
`charts/aux_<output>_labels` (labels a row); for a per-action `hit` or `hit_or_blocked` output (against its own
labels), before each update trains on the rollout
(so held out, on the policy's own states; `lab.auxiliary.held_out`): `charts/aux_<output>_pr_taken` (precision =
recall on the actions taken, their real outcome: experiment 2's "model's own draws"), `charts/aux_<output>_pr_judged`
(with the tried candidates) and `charts/aux_<output>_lost_taken` / `_lost_judged` (the positive labels behind each,
to pool iterations by; the precision is NaN, so not logged, in a rollout without one).

**A hit head feeding the action choice** (`nets/hithead.py`, `hithead`): today's body plus a hit tower and a
per-action hit head (`aux['hit']`, 352 logits) trained only by its own loss; its probabilities, gradient stopped, are
an extra input to the policy tower (`hit_input`; off: an auxiliary target only; `detach_body`: the hit loss leaves
the encoders alone too). At play it is served like any network: it plays from the observation alone (an act mode with
foresight tries its actions as any network's: `tests/test_lab_aux.py`).

```
python -m triforce.lab.train --name hit --families darknut --parallel 8 --iterations 200 --arch hithead \
    --aux hit=hit:0.5 --try-others 4:0.25 --seed 36
```

**The hit network** (`nets/hitnet.py`, `hitnet`; round36.md "Observation v7 and the hit network"): experiment 2's
shape on observation schema 7. Link's `link` block is a token attending to the entity tokens (the type embedding,
`entity_features`, `entity_rel`, `entity_contact`, schema 8's `entity_threat` with `threat`, which needs the tasks'
`obs.threat: true`; `tokens` picks the groups), 2 layers of width 128, his final token
joining the room embedding, the grid convs and the float vectors; today's towers and heads; the hit head on its own
tower (`hit`: `joint` 352 logits, `kind_direction` 88 shared by the durations, `none`), `feed` its stopped
probabilities into the policy tower, `detach_body`, `room` (the room embedding on or off). The fresh generation's
layout (round40.md): tokens `type`, `features`, `rel`, `threat`, `feed: true`.

```
python -m triforce.lab.train --name hitnet --families goriya@d3first --parallel 8 --iterations 400 --arch hitnet \
    --arch-config '{"feed": true}' --aux hit=hit:0.5 --try-others 4:0.25 --teacher-coeff 1.0 --teacher-hold 100 \
    --teacher-fade 200 --seed 36
```


## Teachers

The teacher of a row is the network that plays its family's rooms today (`registry.policy_checkpoint(key)`: the
family's `promoted`, or `promoted.d3first` for `family@d3first`; `--teacher KEY=CKPT` overrides), on the GPU, run
once per rollout over its family's rows in batches of 4096 (`lab.collect.Teachers`).

**A room slot** (2.0.3.0, the owner, Dec 7; `docs/data-layout.md` "A team": `wallmaster@d3first[7x0d]`, that room
played by a run of its own) is a key of its own in the lab: `--families wallmaster@d3first
'wallmaster@d3first[7x0d]'` trains or records the room's key on its room alone and the family's key on its other
rooms (`lab.collect.room_task`: the task's `rooms` and start states cut to them, and with the rooms its harvested
arrivals, 2.0.6.0; its demonstrations stay the task's; a glob over both rooms becomes its states' names; the
curriculum off where every kept seed is declared untracked), so every row of 7x0d is labelled, and with `--actor
teacher` played, by the room's teacher and every row of 1x45 by the family's. The room's teacher is the team's
`room.<route>.<room>` run (`registry.policy_checkpoint`), or `--teacher 'wallmaster@d3first[7x0d]=CKPT'`. A key whose
teacher is the team's and whose family has a room slot in that team is refused without the room's key
(`lab.collect.check_room_slots`: its room's rows would be the family teacher's; a bare key without `--state-route`,
for a room slot on any route). A cave
has no room slot: the family's key keeps its caves. The yardstick (`lab.bench`) keys a manifest entry a room slot
(`team_keys` ends with them; the family's entries leave the room out) and `run --team` plays an entry in a room-slot
room by that slot's run, refusing an entry over that room and another.

- **With PPO** (`--mode ppo`): `loss += c · KL(teacher ‖ student)` over the 352 joint actions (the exact factored
  KL: kind, direction and duration together), plus `--teacher-value-coeff` · ½(V − V_teacher)² (off by default:
  teachers' values are on their own reward scales). The weight `c` is `--teacher-coeff` for `--teacher-hold`
  iterations, then falls linearly over `--teacher-fade` (0: stays) to `--teacher-floor` (0 by default), which it
  keeps (Stage52: the one network's PPO on Dungeon 3 with the teacher faded to 0 lost 45 points of D3 from its
  entrance as the term faded, round40.md §7); a floor without a fade is refused (the weight would never reach it).
  Logged: `losses/teacher_kl` (measured at weight 0 too, not trained: the drift once the term is faded out),
  `charts/teacher_coeff`; the manifest's `training.teacher` holds `floor` when one is set. The critic's own weight is
  `--vf-coeff` (PPO's ½(V − R)², 0.5 by default, 0 or more): the value tower is the network's own, but its gradient
  reaches the policy through the shared trunk (round40.md §7b).
- **Imitation alone** (`--mode imitate`): no PPO, the student minimises the KL (and the value term) over each
  rollout for `--epochs` epochs; logged `charts/teacher_agreement` (the student's most likely joint action is the
  teacher's). Its loss is the KL at weight 1, so `--teacher-coeff` (but 1), `--teacher-hold`, `--teacher-fade`,
  `--teacher-floor`, `--teacher-weight`, `--rehearse` and `--vf-coeff` are refused there (recorded, they would claim
  an effect they don't have). `--actor student` (default) collects on the student's own states: DAgger, the
  distribution it will have to play, so its errors are the ones that compound; `--actor teacher` collects on the
  teachers' states: a
  fixed distribution, which is what a capacity test wants (does a network of this size represent these policies?)
  but which over-states how well the student plays.
- **Datasets** for offline work: `python -m triforce.lab.record --families ... --actor teacher|student [--student
  CKPT] --rollouts N --out DIR` writes `DIR/shard-NNNN.npz` (every observation key as `obs/<key>`,
  `action_mask`, `action`, `teacher_joint` `[n, 352]` (`-inf` illegal), `teacher_value`, `family`) and
  `DIR/dataset.json` (families, actor, teachers, envs); `lab.record.load(DIR)` reads it back.

## Stage 2: one network from its teachers

The generation (2.0.1.0) trains group and boss teachers with `lab.train --group NAME` (above), then ONE student
learns from them; only the student is versioned and tested. Stage 2 is four commands, in order, each a job of the
queue (`triforce job run ... --`); round 38 made its one network this way (`docs/experiments/round38-one.md`), and
its numbers are the defaults and the scale below. A teacher is named per family or per group by run: a store run
`NAME/RUN`, a run dir, a `ckpt.pt` or a team slot `family@route[:late]` or `family@route[ROOM]`
(`train.resolve_warm_start`). Where a teacher has more than one run, its slots come from the best of them, by family
or by room (`docs/training-preflight.md` P11).

1. **Record the teachers' play** (`scripts/experiments/r36_merge_record.py`):

   ```
   r36_merge_record.py --out DATA --group walkers others rooms ... \
       --teacher-group walkers=walkers/RUN --teacher-group others=others/RUN ... \
       --teacher boss-gleeok=boss-gleeok/RUN ... --try-others 4:0.25 --sources resets entries [--decisions 20480]
   ```

   Reads: the keys (`--group`'s members, `--keys KEY[=YAML]`), each key's task (`specialists/d3first/<family>.yaml`,
   so the generation's observation switches; `=YAML` another), the route's start states and harvested entries (the
   group's route, `--state-route`), the named teachers. Writes `DATA/<key>/<source>/shard-NNNN.npz` (every
   observation key, the mask, the action taken, `teacher_joint`, `teacher_value`, and the hit labels:
   `health_lost`, `blocked`, `tried_actions`, `tried_lost`, `tried_blocked`; `lab.record.shard_arrays`) and
   `meta.json` (the teacher's run and checkpoint SHA-1, the task's yaml and config hashes, the observation switches,
   the start states and harvested states drawn by content, the code and ROM). `--try-others K:P` sets the hit
   labels' cost: every decision of a share P tries K candidates (`8:1.0` recorded 14 to 71 decisions a second on 4
   envs in round 40's proof; `4:0.25` is what the lab's trainings use). Refused: a key without a named teacher
   once any is named (never today's team in its place), and a teacher (or `--student`) that reads a block whose
   switch is off in the task (`lab.recipe.network_reads`: it would read zeros). Without any `--teacher` it records
   the team in use's networks (`late.<route>` over `promoted` for a bare key), as round 38 did, and the team's room
   slots on `--state-route` as keys of their own (each its room alone, its family's keys the other rooms: "A room
   slot" above). A room slot's key is recorded by its own `--keys 'family@route[ROOM]'` and named by its own
   `--teacher 'family@route[ROOM]=NET'` (a family's `--teacher` names every key of it but a room slot's); each
   `entries` state of that room goes to the room's key.
   `--sources starts --start-kinds clock` adds the phase starts of a kind for the keys whose teacher draws them (7x0d under the
   clock), on the teacher's own task; `--sources rooms --harvest DIR` adds an every-room harvest (`eval-chain --harvest DIR --harvest-every-room`):
   the room entries a chain makes from a room of the same family, which the handoff harvest never saves.
2. **Cache** (`scripts/experiments/r36_merge_distill.py cache --data DATA [DATA2...] --cache CACHE`): every shard
   into one array a field (`CACHE/<field>.npy`), each row's key, source, data dir and whether it is held out (the
   last env of each rollout: whole episodes). A field is kept when every shard has it: data recorded before round
   40 has no hit labels, and a cache that mixes it in has none.
3. **Imitate** (`r36_merge_distill.py train --cache CACHE --name NAME --run-id RUN --arch hitnet --arch-config
   '{"tokens": ["type", "features", "rel", "threat", "chase", "shooter"], "feed": true}' --aux hit=hit:C`): KL(teacher ‖
   student) over the 352 joint actions, `--value-coeff` (0.02) · ½(V − V_teacher)², and the lab's own auxiliary
   loss (`lab.auxiliary.aux_loss`: the hit head's binary cross-entropy on the action taken and the tried
   candidates) in one pass; the network from `lab.recipe.create_network` (1,609,220 parameters at 256 wide with the
   `shooter` group, the union of the teachers' inputs: every generation task fills it, `_generation.yaml`). From
   scratch it runs round 38's first pass (20 epochs, lr 1e-3); `--init NAME/RUN` (a second pass on more data, or a
   correction round's imitation) its later passes (5 epochs, lr 3e-4). Writes a normal run (`ckpt.pt`, playable
   and loadable by `lab.train --load`) and `distill.json`: per epoch the training KL, value and auxiliary losses, and
   on the held-out rows per key the KL, top-1 agreement (joint and per head), the value's error, the hit loss and
   the hit head's precision = recall on the actions taken and on every judged candidate. Refused: a student that
   reads a block a source of the cache recorded with its switch off. In a checkout that plays the store (no models
   folder) the run is a store run `NAME/RUN` (Stage52: origin `distill`, its parent the `--init` run, its data the
   cache, the recordings and their teachers; sealed after the last epoch; an existing run id refused); the
   generation's student is `gen1-one/<run>`. It plays every slot of the route as
   `$(python scripts/experiments/r52_one_team.py gen1-one/RUN)` = `current+@overworld=gen1-one/RUN+@walkers=...`,
   one `+@GROUP=` a group of `groups.yaml` (both slots of every family), for `--team` and the bench's `run --team`.
4. **Correct on the student's own states** (DAgger): step 1 with `--student NAME/RUN` (the student acts, the
   named teachers label its decisions) into a new data dir, then steps 2 and 3 with `--data DATA DAGGER --init
   NAME/RUN`. With `--sources rooms --harvest DIR`, DIR an every-room harvest of the student's own chains, it is
   round 38's correction: the rooms the student brings itself to, at the hearts it brings.

**2.0.5.0's additions** (Stage2Prep205; the runbook `~/zelda/research/s2prep-205/README.md`):

- `--teacher-team TEAM` (step 1) names every key no `--teacher`/`--teacher-group` names by the run of TEAM's slot of
  that key: `--teacher-team gen5-teachers` records exactly what the teachers' team plays, Wallmaster's two room keys
  (`wallmaster@d3first[7x0d]`, `[1x45]`) by their own slots, never a bare `wallmaster@d3first`.
- **The split swing** (action schema 5): the recordings keep it (the mask's SPLIT form and the teacher's joint
  log-probs on it, every task offering it from `_generation.yaml`); a teacher or `--student` never trained with it
  offered is refused at the plan (`registry.split_problem`). The cache records each source's `split_swing`, and the
  student is stamped `split_swing` when a source it trains on offered it (or its `--init` network was), so the
  families with the switch on play it (`registry.check_split`).
- **The teacher aids' rows** (`r36_merge_distill.py train --edited-weight W`; recordings made with `--spoil-aid` or
  `--hit-aid`, docs/rust-actor.md "In a recording"): the policy term of a row whose label an aid edited (the cache's
  `edited`; none in a recording made without one) weighs W times the others, the weights scaled so the
  average training row stays at 1; 1 (the default) is the unweighted loss. With any W, `distill.json`'s `val_edited`
  gives the held-out edited rows' KL and top-1 agreement each epoch, in total and by key.
- A family whose every room on the route is a room slot (Wallmaster) has its own keys neither loaded nor checked
  by the runner (`registry.rooms_cover`): the student's team `2.0.2.0+@GROUP=RUN...` leaves 2.0.2.0's old
  `wallmaster@d3first` in place, which no step plays.

Then PPO with a fading teacher (`lab.train --load NAME/RUN --teacher-coeff C --teacher-hold N --teacher-fade N
--teacher KEY=CKPT ... --aux hit=hit:C --try-others K:P`, above).

**Round 38's scale, and what is still a judgement.** Round 38 recorded 20,480 decisions a source (97 sources: the
resets and handoff entries of 51 keys, 1,986,560 rows; 83 minutes once it had the machine), 921,600 rows of an
every-room harvest (200 chains of each of 17 segments, 45 keys), then ONE correction round (400 chains of five
dungeons with the every-room harvest on, 20,608 arrivals, 18 keys, 737,280 rows), each a 5-epoch pass at lr 3e-4 on
all the data so far. Held-out KL went 0.118 → 0.100 with the every-room rows and → 0.089 after the correction round,
and the correction round alone closed 4 to 11 points of a dungeon's chain rate. Its student was 768 wide; the
generation's is 256 wide, so how many decisions a family needs (round 38's 20,480 a source is a start, not a
measurement), whether more than one correction round pays, which rooms the correction harvest plays (round 38 chose
them from the rooms tier and the chains), and the
hit loss's weight `C` beside the KL (the lab's examples use 0.5) are judgements the first real run makes, by the
held-out KL and the hit head's precision on held-out rows, then the rooms tier and the chains.

## The yardstick

`python -m triforce.lab.bench` (`triforce/lab/bench.py`; the cheap tier's manifest `triforce/lab/bench.json`):

- **Cheap tier.** Every policy key of today's team (51: 34 families, 17 `family@d3first`), each on 24 room entries
  as the chains bring them: the harvested pre-entry states (`triforce/states/harvested/<family>/`, untracked: copy
  them from main), `d3first_*` ones where a family has them, spread evenly over the family's rooms by a fixed hash
  order; 5 episodes each on fixed seeds (360000 + i), `temperature:0.5+relax:16`, clips on: 6,120 episodes. A
  route part plays its family's states (the harvest does not tell the two swords apart). Since 2.0.0.5 the entries
  are the corrected route's: those harvested before Dungeon 1's triforce (where both orders are one) are kept, every
  later one is from chains of the corrected route (100 runs a segment from `post-d1` to `d9`, seeds 370000 on,
  `--harvest`); the first order's later entries (3 pieces or more: its legs, and Dungeons 5, 2 and 7 at its
  hearts) are left out. Every key now has harvested entries (no seed start states stand in).
- Per key and in total: success, hearts lost per episode, hits taken per room visit, Bubble touches per room visit
  (`bubble_touches`, round 38: a touch blocks the sword and costs no health, so a hit never counts it), decisions
  per episode, bombs used per episode. Every episode is kept (state, seed), so `compare` pairs two networks episode
  by episode and gives each difference with its standard error; a metric one side lacks (a result written before
  round 38, as `reference.json`, has no `bubble_touches`) is `missing`, the rest pair as before.
- `run --team --out team.json` (today's networks), `run --network CKPT --keys zol stalfos-keese-gel --out
  student.json` (one network for some keys), `run --checkpoint KEY=CKPT ...`, `compare team.json student.json`;
  `run --act MODE` plays another act mode than the manifest's (the planner beside a result:
  `temperature:0.5+relax:16+plan:16:1`, for networks the Rust actor plays). A network that reads the generation's
  switched blocks (`runner.switched_reads`: `threat`, `chase`) plays each entry with the config its chain
  slot has (`runner.chain_config(family, route, trained=True)`: the route task's inputs and rules of play), today's
  networks on the family's own task as the references were played (`bench.network_task`); teachers and their student
  are compared on the same footing. A store team spec plays as `TRIFORCE_TEAM=SPEC ... run --team`.
- **Full tier** (`bench.json` `full`): the route's segment chains (as the landings ran them until Dec 18),
  `triforce eval-batch
  TAG --chains TAG --route d3first --runs 1000 --act model`, a candidate's networks given with `--checkpoint`; the
  `game-start` segment (`full` in outputs from before Dec 2026) is the route from the start. It is what decides; the
  cheap tier only shortlists. The tier's own key `full` is the tier's name, not a scope.
- **Rooms tier** (round 38, `bench-rooms.json`; `rooms --harvest DIR --chains ...` builds it): the cheap tier was
  blind to what killed a student's chains. Its entries are chain handoffs only (a room entry where the family
  changes), so a room entered from a room of the same family is never on it: Dungeon 8's Darknut rooms
  0x4e-0x3e-0x3f, the Olive Garden's fight (5:0x05 from 0x06; the cheap tier's two 5:0x05 entries are the cleared
  revisit from 0x04, 3 decisions), Dungeon 7's Goriya rooms (0x1b, 0x19, 0x18, 0x49), 4:0x31 from 0x30. On the
  51's own 1,000-run chains 69% (D5), 78% (D7) and 82% (D8) of the deaths are in such entries. It plays its entries
  with the family's `ram_randomization` (hearts and bombs drawn at reset), not what the chain brings. And its total
  weighs every key alike: a round-1 student 17.5 ± 3.5 points down on `darknut@d3first` (3:0x59: 13% against the
  team's 80%) still read +1.2 in total. The rooms tier takes every room entry where the team loses hearts, from an
  every-room harvest of the team's chains (`eval-chain --harvest DIR --harvest-every-room`), 12 states each, played
  as they arrived (`arrived`: no randomization), one row per room entry; `compare` lists the **losing** rows (down
  5 points or more beyond two standard errors) under the table, on both tiers. A candidate reaches the chains only
  with no losing row.

**The reference** (`triforce/lab/reference.json`: today's team, 2.0.0.3's 51 networks, on `bench.json`; played
Nov 22 on 10 envs on the corrected `d3first`'s entries): 6,120 episodes, success **92.9%**, hearts lost **0.248** an
episode, hits taken **0.675** a room visit, **33.2** decisions and **0.357** bombs used an episode; per key in the
file. In 2.0.0.7 the 20 episodes of `ow-zora` and `ow-zora@d3first` on `d3first_0_2dw_h370001_9` and
`_h370075_9` were played again (0:0x2d is crossed W → S since its cave left the route; `bench run --checkpoint`
with the two keys' networks, every other episode of the two keys identical): ow-zora 87.5% → 88.3%,
ow-zora@d3first 93.3% → 92.5%, the total's success unchanged. It replaced the first reference (Nov 21, on the first
order's entries: 5,735 episodes, success 91.9%, hearts lost 0.241, hits 0.697 a visit, 36.2 decisions, 0.524 bombs;
four keys on seed start states). What moved
most, per key on its new rooms (120 episodes): ow-lynel 97.5% → 64.2% (now the corrected route's 0x50, 0x60, 0x22,
0x32 and 0x07, among them the legs the baseline loses), boss-gleeok@d3first 67.5% → 44.2% and boss-gleeok 12.5% → 56.7% (8:0x3c
joins 4:0x13), boss-manhandla 65.8% → 81.7% (8:0x6e joins 3:0x4d), like-like 80.0% → 92.5%, ow-zora@d3first
99.2% → 93.3% (the docks' screens 0x55 and 0x3f). The two references are not paired (other entries): compare a
network with the reference of the manifest it was played on.
Every experiment is compared with it: `python -m triforce.lab.bench compare triforce/lab/reference.json NEW.json`.

**The rooms tier's reference** (`triforce/lab/reference-rooms.json`: the 51 on `bench-rooms.json`, 2.0.0.7, Nov 22;
the team before 2.0.0.8's hit heads, so a 2.0.0.8 team row differs from it by the eight promoted families):
the tier built from an every-room harvest of the 51's chains, 100 runs of each dungeon segment d1-d9 from seed
380000 (`eval-chain --route d3first --clips on --act model --from 3_7cs_0 --stop-at step:24 --runs 100
--first-seed 380000 --harvest DIR --harvest-every-room`, and so on with each segment's start and stop), then
`python -m triforce.lab.bench rooms --harvest DIR --chains <those outputs>`: 100 room entries, 12 states each, 5
episodes a state, 5,980 episodes; success **92.3%**, hearts lost **0.678** an episode, hits taken **1.003** a room
visit, **48.0** decisions and **0.417** bombs an episode. Its states are untracked like `harvested/`:
`bench rooms` copies the chosen ones to `triforce/states/harvested-rooms/<family>/`. On the first 2.0.0.5 harvest
(97 entries) it ranked four students as their chains did (round 37's -1.4 points, then -2.3, -3.6, and -8.1 for
the round-1 student the cheap tier had at +1.2 over the team). Compare a network with it:
`python -m triforce.lab.bench run --network CKPT --manifest triforce/lab/bench-rooms.json --out NEW.json`, then
`python -m triforce.lab.bench compare triforce/lab/reference-rooms.json NEW.json`.

## The first experiment through the pipeline (smoke, Nov 21)

One `ZeldaPolicy` for zol and stalfos-keese-gel, started from zol's run (`r79b-zol`), the families' default runs as
teachers (KL weight 1.0 for 20 iterations, fading to 0 over 60), 80 iterations on 8 envs (4 a family), 327,680 steps
in 13.5 minutes (`models/zol+skg/r36lab-smoke`; the command above). Training success at the end: zol 0.97,
stalfos-keese-gel 1.00. On the yardstick (240 paired episodes, the bench's seeds, used for nothing else), against
its teachers: success **+1.7 ± 1.6** points, hearts lost **−0.09 ± 0.03** an episode, hits **−0.16 ± 0.06** an
episode (zol +5.0 ± 2.6, hearts −0.16 ± 0.05; stalfos-keese-gel −1.7 ± 1.7). Against the networks that play those
rooms on `d3first` today (the `@d3first` runs, which the bench's `d3first_*` entries belong to), it is worse:
success −3.3 ± 1.3, hearts lost +0.17 ± 0.03. One run, one seed: it shows the pipeline runs and reports, and that
the teacher of a d3first room should be the `@d3first` run (`--families zol@d3first=...`), not the default one.
