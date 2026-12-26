# The job queue

Everything heavier than a few seconds on one core runs through `triforce job`: trainings, evaluations, chains, scripts,
builds, test suites, worktree setups. The jobs of the whole machine, whatever checkout they come from, wait in **one
line with one number** and share the processor, the disk and the graphics card by it. The owner's design of Dec 26, in
place of the lanes of Nov 23 to Dec 26.

The code: `triforce/jobline.py` decides who is next, `triforce/jobqueue.py` holds the database and the record,
`triforce/job.py` is the command, `triforce/jobunit.py` a job's unit and what it takes of the card, `triforce/gpu.py`
the card and a process's own limit, `triforce/jobs.py` what a tool does.

## The number

`--priority N`, a whole number from 0 up. The lowest starts first; within a number the job that joined first. No job
goes ahead because it is short, and none moves up because it waited.

| Number | For | |
|---|---|---|
| 0 | needed now | the lead and the owner alone; needs no slot |
| 1 | short, and somebody waits for it | the default of `build`, `test` and `setup`; a `run` is stopped after 30 minutes, and refused if it is expected to take longer |
| 2 | everything else, trainings too | the default |
| 3 and more | when there is room | sweeps, repeats, long read-throughs |

`triforce job priority ID N --agent A` gives a waiting job another number: your own jobs; the lead and the owner any.
In the training GUI: right click on a waiting job, "Set priority".

## Who starts

About once a second every waiting job looks at the line from the front. The first job that may start now starts:

1. **A slot is open.** Four regular slots for any job: the first is open always, the others while the load average (1
   minute) is under 50, 45 and 35. Two fast slots for jobs of priority 0 and 1: the first always, the second under 45.
   A 0 that finds no slot starts without one, unless the load is over 75.
2. **Its graphics memory fits** (below). A job that uses no card needs none.
3. **Twenty seconds have passed since the last start**, because the load average lags. A 0 doesn't wait for that.

A job that waits for its `--after` jobs is passed and keeps its place. A running job is never stopped for another one.
`triforce job list` begins with the slots, the load and the memory, then says in one line why the first job waits; each
waiting job says why it waits.

## Graphics memory

All our jobs together may take 19 GB of the card's 24. **Every job that uses the card has a need**, and before it
starts the card itself is asked too, so the player, another project and jobs that said nothing count: what is free now,
less what our running jobs asked for and have not taken yet, must be enough.

**Where the need comes from.** `--vram 6G` says it. Without it the queue takes the record: every job's peak is measured
over all its processes, and the last five runs of the same setup answer (the most they took and 5%, at least 256 MB). A
setup is everything of the recipe its memory depends on and the code that decides it (`gpu.setup`; for a lab training
`lab.train.card_setup`): the network, the games side by side, the sizes of an update, the teachers, the rows kept on
the card, the source files. Comments, seeds, rooms, weights and the number of iterations don't change it. So a record
from before a change to the update never answers for the runs after it.

- **A training without a record or `--vram` is refused.** Measure it in a minute or two: the same command with
  `--priority 1 --timeout 4m --vram 14G`. It is stopped after its first iterations, and its peak is on record. Queue
  the same command again without those three options; with `--resume NAME/RUN` it goes on from there.
- A chain, an evaluation or a batch is taken to need 1.5 GB until its setup is on record, a python suite 4.5 GB.
- Any other command that uses the card and doesn't say so gets a red flag, `card-undeclared`. The same command on the
  same commit is looked up from then on.

**A training holds itself to its need.** `lab.train` and `triforce train` limit PyTorch to it (less 640 MB for CUDA
itself, which lies outside PyTorch's count), and what they keep on the card (the rehearsal's rows, the demonstrations)
is decided by that limit, no longer by what happened to be free: one recipe is one size. A training that needs more
fails with exit code 75 and the line `asked for 6.0 GB, needed more`, and the job ends `over-budget`: queue it again
with a larger `--vram`. Nothing is killed from outside. A job of several processes on the card at once shares its need
among them with `--vram-processes N`. Other jobs are measured and flagged (`card-over`), not limited.

**A job too big for the memory that is left** is not passed for ever, and the card doesn't stand empty for it. Once the
first such job has a slot, a job behind it that uses the card starts only if it fits now and will have ended before the
big one could start, by what the running jobs report of their progress, else their estimates, else their timeouts. A
lower number always passes, and so does a job that uses no card. When only other programs hold the card, nobody knows
when it is free, and jobs that fit go ahead.

## Shares

Every job runs in a systemd unit of its own, detached or not, with a weight by its number: 50, 30, 10, and 1 for 3 and
more. A program of the owner's has 100. The kernel divides a busy processor by these weights; what nobody else wants,
any job may use. Niceness is gone: it counts only inside one unit, so it did nothing between a job and the player.

Measured on Dec 26: five programs of four busy processes each on the same two processors for 40 seconds. A plain
program got 40.8 seconds of processor time, a job of priority 0 22.9, of 1 13.6, of 2 4.5, of 3 0.3: 100 to 56 to 33 to
11 to 1.

The same weights are set for the disk, **and have no effect yet**: systemd hands a user's units the processor, the
memory and the process count to divide, not the disk, and the disks' scheduler (`mq-deadline`) knows no weights. It
takes root to change either.

## The command

```bash
triforce job run --agent A --task T --subtask S --desc "one sentence" [--priority N] [--timeout 40m] [--vram 6G] -- COMMAND...
triforce job golden|build|test|setup ...          # build, test and setup have priority 1
triforce job list                                 # the slots, the load, the memory; what runs, waits and ended
triforce job priority ID N --agent A              # another number for a waiting job
triforce job wait UNIT...                         # follow detached jobs
triforce job history [--since 24h] [--waits]      # every job that ended; --waits: how long each number waited
```

`--after JOB` is **only for a job that needs that job's result**. It is no way to take turns or to spare the card: the
line does both. With `--after-ok` the job is skipped when the other did not complete.

A command that names no tool of ours needs `--timeout`: how long it may take, and its estimate. Commands of an old
version's tree run under main's CLI from that tree's folder like any other (`TRIFORCE_NO_WAIT=1` switches the tree's
own line off; v2.0.5.0's and 2.0.6.0's trees were tried). Its trainings need `--vram`: an old tree's tools don't tell
their setup.

How a job can end: `completed`, `failed`, `timeout`, `over-budget`, `interrupted` (stopped), `skipped` (`--after-ok`),
`dead` (its wrapper was killed, or the machine went down).

## The owner's file

`~/.local/state/triforce/queues.yaml`, read again at every look, so a saved change counts within a second. Without it
the queue runs by these same numbers. A file with a mistake is ignored: the last good one stays in force, and `triforce
job list`, the waiting jobs and the GUI say which line is wrong and what is allowed.

```yaml
regular-slots: [always, 50, 45, 35]
fast-slots: [always, 45]
urgent-load: 75
start-every: 20s
graphics-memory: 19G
short-job: 30m
cpu-share: [50, 30, 10, 1]
```

The number of entries is the number of slots. Agents don't edit it.

## How it holds together

- No server. A waiting job is its wrapper alone: no model, nothing on the card, a look a second. Every decision is one
  transaction on one SQLite file, so two wrappers never start for the same slot or the same memory.
- A job is alive while its lock file is held, by its wrapper and then by its command too. The kernel drops the lock
  when they are gone, however they went; the next look marks the job `dead`. After a reboot that is every job of
  before.
- A wrapper that doesn't answer when its turn comes (suspended with Ctrl-Z) is passed after 30 seconds.
- The order goes by the job's id, so a clock that jumps changes no order and holds nobody.
- Without `nvidia-smi` the 19 GB still hold; only what other programs take is unknown.
- Every row has a priority, and the database itself refuses to add or start one without it. That is what a `triforce
  job` from before Dec 26 would do, so no old code can start jobs beside the line.

## Measured

The 4,868 jobs of Dec 12 to 25 that ran, played through `jobline.decide` as they came and with the time they took
(`scripts/experiments/queue3_sim.py`; what a job adds to the load is fitted on the recorded samples, so read the
direction, not the minute). Every short `--express` job is taken as a 1. Minutes of waiting:

| Jobs | How many | | Mean | 9 in 10 under | 99 in 100 under | Longest |
|---|---|---|---|---|---|---|
| all | 4,868 | the lanes, on record | 8 | 24 | 90 | 471 |
| | | the line | 7 | 16 | 104 | 615 |
| priority 1 | 3,164 | the lanes | 4 | 13 | 44 | 86 |
| | | the line | 2 | 6 | 20 | 54 |
| priority 2 | 1,704 | the lanes | 16 | 50 | 159 | 471 |
| | | the line | 17 | 60 | 133 | 615 |
| trainings (of these) | 196 | the lanes | 12 | 22 | 181 | 471 |
| | | the line | 27 | 72 | 560 | 615 |

- **Every job got its turn.** The four longest waits are trainings of Dec 19 and 20, behind others of 8 to 9.5 GB that
  ran for up to ten hours. Three of the four ran for minutes and have no memory on record, so they were counted at the
  usual 7.6 GB; with their real need they may well pass.
- **The load** was over 50 for 11% of the time and over 75 for 0.1%, at most 80. A start every 20 seconds makes no
  worse bunches: with a start a minute and the first design's slots the highest was 90.
- **A training beside others is slower, and over all training hours the line changes nothing about that.** On the
  recorded samples, steps a second against the usual of the same shape: 1.54 alone, 1.06 beside one job, 0.87 beside
  two, 0.74 beside three or more. It is the load that does it: at a load of 30 to 40 it is 0.87, 0.83 and 0.88 beside
  one, two and three. Over all training hours the lanes gave 1.00, the line gives 0.99.
- **The first design's numbers** (slots under 50, 35 and 20, a start a minute) made a 2 wait 53 minutes on average and
  a training 58: most of the time the first job waited for the third or fourth slot. Hence 50, 45, 35 and 20 seconds.
- If nobody called his short script a 1, a 2 would wait 21 minutes on average and a build 1.

## The cutover

Done once, by the lead, right after the change has landed on `main`:

1. `.venv/bin/python scripts/queue_cutover.py` says what it will do. `--apply` does it in a few seconds: it copies
   `queue.db`, adds the new columns and the guard against old code, writes the new `queues.yaml` (the old one stays
   beside it), writes every agent's waiting jobs as commands into `~/.local/state/triforce/requeue-AGENT.sh`, and stops
   their wrappers.
2. Restart the training GUI (`uv run training-gui.py`).
3. Tell the agents (the text below).
4. Once the last old job has ended: `scripts/queue_cutover.py --finish` drops the lanes' columns. Then the script,
   `tests/test_queue_cutover.py` and this section are deleted.

**What happens to a job of the old queue.** *One that runs* is not touched. Its wrapper has the old code in memory,
writes its progress and its end into the same file, and its id stays good for `--after`. It holds its slot if it was in
`regular-1` or `regular-2`, and its memory counts by what its training reports and by what the card says is free. *One
that waits* never starts: from the change on, the database refuses it. The script stops its wrapper as `kill` does, so
it ends `interrupted` and a `job wait` on it returns. Should the script miss one, that wrapper ends with an error the
moment its turn would have come, without having started its command.

**Between the landing and `--apply`** the new `triforce job` refuses to work on the old file and says so; the old
wrappers go on as before.

**A checkout that has not taken the change** can't queue: its `triforce job` ends with a line that says what to do.
What it runs under a job already goes on, and its tools may be queued with main's CLI.

**The history** stays in the same file and the ids go on. Old jobs have no number.

For the agents:

> The job queue has changed (docs/job-queue.md). Your waiting jobs were stopped, not your running ones. Merge main into
> your worktree. Your jobs are in `~/.local/state/triforce/requeue-<you>.sh`, as commands with their `--after`: read
> it, drop what you no longer need, set each `--priority` (1: at most 30 minutes and somebody waits for it; 2: normal;
> 3: when there is room), take out every `--after` that was only there to take turns, and run it. A training needs
> `--vram` or a measured run first; the refusal says how. `--express`, `--training` and `job top` are gone.

To go back: revert the merge, put `queues.yaml.lanes` back, and in `queue.db` drop the triggers `jobs_join` and
`jobs_start` and set `PRAGMA user_version = 0`. The added columns do the old code no harm; after `--finish`, use the
copy `queue-lanes.db`.
