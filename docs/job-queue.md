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
  `--priority 1 --timeout 4m --vram 14G`. It is stopped after its first iterations, and its peak is on record (three
  iterations are enough: 40 of our runs grew by 0.18 GB at most after their third). Queue the same command again
  without those three options; with `--resume NAME/RUN` it goes on from there.
- A chain, an evaluation or a batch is taken to need 1.5 GB until its setup is on record, a python suite 4.5 GB.
- Any other command that uses the card and doesn't say so gets a red flag, `card-undeclared`. The same command on the
  same commit is looked up from then on.

**A training holds itself to its need.** `lab.train` and `triforce train` limit PyTorch to it (less 640 MB for CUDA
itself, which lies outside PyTorch's count), and what they keep on the card (the rehearsal's rows, the demonstrations)
is decided by the recipe and that limit, no longer by what happened to be free: one recipe is one size. Rows that find
no room stay in host memory and make every update slower: the job gets the note `card-short`, and the next run of the
setup asks for that room too. A training that needs more fails with exit code 75 and the line `asked for 6.0 GB, needed
more`, and the job ends `over-budget`: queue it again with a larger `--vram`. Nothing is killed from outside. A job of
several processes on the card at once shares its need among them with `--vram-processes N`. Other jobs are measured and
flagged (`card-over`), not limited; the next run of the setup asks for what this one took.

**A job too big for the memory that is left** is not passed for ever, and the card doesn't stand empty for it. Once the
first such job has a slot, a job behind it that uses the card starts only if it fits now and will have ended before the
big one could start, by what the running jobs report of their progress, else their estimates, else their timeouts. A
lower number always passes, and so does a job that uses no card. When only other programs hold the card, nobody knows
when it is free, and jobs that fit go ahead.

## Shares

Every job runs in a systemd unit of its own, detached or not, with a weight by its number: 100 for 0, 1 and 2, as any
program has, and 10 for 3 and more. The kernel divides a busy processor by these weights; what nobody else wants, any
job may use. Niceness is gone: it counts only inside one unit, so it did nothing between a job and anything else.

**His player raises itself instead.** `play-zelda.py`, `emu-zelda.py`, `reward-play.py` and the training GUI move into
a unit of their own with the weight 1000 when they start (`jobunit.stand_out`; not inside a job; without systemd they
run as before).

Why not lower the jobs: the first design gave 50, 30, 10 and 1 against 100 for every program. But the programs at 100
are also whatever agents run in their terminals, and other projects, and a training needs its processors at once, many
times a second. Measured on Dec 26, the full-size Goriya teacher (20 games, 16,384 steps a round) beside a plain
program that wants the same 8 processors:

| Weight of the training | Seconds a round |
|---|---|
| 100, nothing beside | 6.7 |
| 100 | 7.4 |
| 50 | 11.5 |
| 30 | 17 |
| 10 | did not get to its first round in 200 seconds |

On the whole machine the same teacher at 10 went from 2.5 seconds a round to 45 while jobs at 100 ran beside it.

A program that draws 60 frames a second with 4 ms of work each, beside four jobs that want its 4 processors (a frame
has 16.7 ms):

| Weight of the jobs | Weight of the program | Half its frames done within | 99 of 100 within |
|---|---|---|---|
| 10 | 100 | 6.6 ms | 9.8 ms |
| 30 | 100 | 8.7 ms | 11.8 ms |
| 50 | 100 | 10.3 ms | 15.7 ms |
| 100 | 100 | 69 ms | 126 ms |
| 100 | 1000 | 12.9 ms | 15.9 ms |

That the weights divide the processor as they say was measured too: five programs of four busy processes each on two
processors got 100 to 56 to 33 to 11 to 1 at the weights 100, 50, 30, 10 and 1.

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
cpu-share: [100, 100, 100, 10]
```

The number of entries is the number of slots. Agents don't edit it.

## How it holds together

- No server. A waiting job is its wrapper alone: no model, nothing on the card, a look a second. Every decision is one
  transaction on one SQLite file, so two wrappers never start for the same slot or the same memory.
- A job is alive while its lock file is held, by its wrapper and then by its command too. The kernel drops the lock
  when they are gone, however they went; the next look marks the job `dead`. After a reboot that is every job of
  before.
- What outlives a wrapper that was killed with SIGKILL keeps its slot and its memory and gets the red flag `orphaned`:
  end those processes by hand.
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

Done once, by the lead: he merges and runs `--apply` back to back.

1. `.venv/bin/python scripts/queue_cutover.py` on the branch says what it will do and shows every agent's list. It
   changes nothing.
2. Merge into `main`. From then on the new `triforce job` refuses to work on the old file and says so; the old wrappers
   go on.
3. `.venv/bin/python scripts/queue_cutover.py --apply`, a few seconds: it writes every agent's waiting jobs as commands
   into `~/.local/state/triforce/requeue-AGENT.sh` and stops their wrappers. If one won't stop, it says which and has
   changed nothing else: end that one by hand and run it again (the files still hold every job). Then it copies
   `queue.db` to `queue-lanes.db`, adds the columns and the guard against old code, and writes the new `queues.yaml`
   (the old one stays beside it as `queues.yaml.lanes`).
4. Restart the training GUI (`uv run training-gui.py`).
5. Send the agents the text below.
6. Once the last old job has ended: `scripts/queue_cutover.py --finish` drops the lanes' columns. Then the script,
   `tests/test_queue_cutover.py` and this section are deleted.

**A job of the old queue that runs** goes on. Its wrapper has the old code in memory, writes its progress and its end
into the same file, and its id stays good for `--after`. It holds its slot if it is in `regular-1` or `regular-2`, and
its memory counts by what its training reports and by what the card says is free. A detached one gets the share of a
priority 2.

**One that waits** ends `interrupted`, and a `job wait` on it returns. Should an old wrapper ever be left over, the
database refuses its start, `triforce job list` shows it as "of the old queue and never starts", and the line goes on
beside it.

**A checkout that has not taken the change** can't queue: its `triforce job` ends with a line that says what to do.
What it runs under a job already goes on, and its tools may be queued with main's CLI.

**The history** stays in the same file and the ids go on. Old jobs have no number.

For the agents:

> The job queue has changed: one line, one number (docs/job-queue.md). Your running jobs go on; your waiting jobs were
> stopped and are waiting for you as commands in `~/.local/state/triforce/requeue-<your agent name>.sh` (no file: you
> had none). Do this now, in this order:
>
> 1. Merge main into your worktree. Until then its `triforce job` is refused; main's works everywhere
>    (`~/git/triforce/.venv/bin/triforce job ...` from your folder).
> 2. Open your file. Delete what you no longer need. Set each `--priority`: 1 if it takes 30 minutes at most and
>    somebody waits for it, 2 for everything else, 3 when there is room. Take out every `--after` that was only there
>    to take turns; keep it where the job needs the other's result. Where it says NEW-ID-OF-123, write the new id, from
>    whoever's job it is. Builds, suites, setups and races are comments: queue those by hand.
> 3. A job that uses the graphics card needs `--vram`. Your trainings have a number from your last ones; one of our
>    tools run directly may go without (the queue knows chains and evaluations; for a training it says how to measure
>    it in 4 minutes). A shell script that plays or trains needs it written.
> 4. Run it: `bash ~/.local/state/triforce/requeue-<you>.sh`. If a line is refused, fix it and run the file again: what
>    is queued already is left alone.
> 5. In your own scripts and notes: `--express` is now `--priority 1`, `--training` and `job top` are gone, a sweep is
>    `--priority 3`.
>
> Then `triforce job list`: it says why the first job waits, and each of yours why it does. Don't stagger your jobs by
> hand any more; the line does it.

**To go back**, before `--finish`: stop the jobs of the new line or let them end, `scripts/queue_cutover.py --undo`
(the guards, the version and the old `queues.yaml`), then revert the merge. The added columns do the old code no harm.
After `--finish` there is no way back but the copy, which lacks everything since.
