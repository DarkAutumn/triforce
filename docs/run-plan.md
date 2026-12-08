# The run plan: a whole retrain from planning to landing, as phases and work items

Design, Dec 8 (RunPlanDesign, for the owner's request of Dec 8). Nothing here is built yet; the build plan is the
last section. The next retrain, 2.0.4.0, starts once this is built and its API works, and its plan is the first one
entered.

## What it is for

The training GUI shows the job queue: what runs now. It cannot say where a retrain stands, what has to happen
before a phase can begin, or why one piece of work can't start. The owner's words (Dec 8): "The whole point is that
I should be able to tab over to that page and see 'ah, here's what we are doing before the ppo phase can begin', 'ah
we can't train gannon's teacher because these 3 work items are ahead of it, and ppo can't start because gannon is
the last leg'." And: "robust, visual, and something you and your agents can keep on top of", "very flexible".

So the run plan is:

- **one database of record** for each retrain's plan (one plan a version): its phases in order, the work items in
  each, who owns them, their state, what each waits for, and the queue jobs doing the work;
- **one rule set** that derives everything shown from that record: each item's state, what blocks an item or a phase
  (transitively), the critical path to a phase, what is ready now, what each agent is doing, ETAs where the queue
  has estimates;
- **one CLI and Python API** (`triforce plan ...`, `triforce.runplan`) that the lead and every agent use to keep it
  current, and that refuses every misuse loudly;
- **a new top-level tab in the training GUI** ("Run plan") and the same view in the web server, read-only;
- **an export** into the version's document in `docs/retrospectives/`, so the plan is in git too.

Not in scope: scheduling (the queue schedules jobs; the plan never starts one), effort tracking, or replacing the
round documents, the backlog, `docs/decisions.md` or the retrospective's prose. The plan points at them (document
links), never copies them.

## 1. The phases of a retrain

Taken from what 2.0.2.0 and 2.0.3.0 actually went through (`docs/retrospectives/2.0.2.md`, `2.0.3.md`), the
preflight card (`docs/training-preflight.md`) and AGENTS.md (versioning, landing, the 250 test, the golden race, the
store). The list is **a template**: `triforce plan new VERSION` creates it, and a plan then adds, removes, renames
and reorders phases freely. Each phase has a short key (used on the command line), a title, a description, and a
**gate**: what must be finished before any of its items may start.

| # | key | title | gate | the template's items (keys in brackets) |
|---|---|---|---|---|
| 1 | `decide` | Planning and decisions | none | the owner's change list for the version (`decisions.md`) [`changes`]; the previous version's retrospective read, carry-overs into the backlog [`carry-over`]; the scope frozen: what goes in, what waits [`scope`] |
| 2 | `build` | Build and review | none (each build item depends on the decision it builds) | the integration branch cut [`int-branch`]; every change merged by the lead, suites green with `--build` [`merged`] (depends on every build item an agent adds) |
| 3 | `data` | Data: walk, tracks, harvest, tables | none (every data item waits for `data-freeze`, and `data-freeze` for the build items the data needs, named by the lead: 2.0.3.0's data was made from `gen34` while later changes were still being built) | the frozen data worktree cut at a reviewed commit [`data-freeze`]; the walk: states re-walked, `entry_states audit` clean [`walk`]; whole-game arrivals harvested from the previous version [`harvest`]; the hearts and bombs table (`chain_hp`) [`chain-hp`]; heart values (`heart_value`) [`heart-value`]; the reset rule's table (`entry_rule`) [`entry-rule`]; tracks rebuilt and pinned [`tracks`]; demonstrations recorded [`demos`]; the preflight card for stage 1 (P1-P6) [`preflight-1`] |
| 4 | `stage1` | Stage 1: the teachers, by group | phase `data` and item `merged` (teachers train on every change) | one item a group of `triforce/groups.yaml` ("Teacher: ganon") [`teacher-<group>`] |
| 5 | `reads` | Quick reads | none (each read depends on its teacher) | one read a group, P11 (health, 100 episodes a start beside the last teacher) [`read-<group>`], depending on `teacher-<group>`; the store team `genN-teachers` [`teachers-team`], after every read; the team's chains, 300 runs a scope [`team-chains`], after the team |
| 6 | `stage2` | Stage 2: the student | phase `reads` | the recording [`record`]; the copy (imitation) [`imitate`]; the correction round [`correct`]; the student's official sets [`student-sets`] |
| 7 | `review` | The owner's review | phase `stage2` | the review package on the student [`review-package`]; the owner watched, notes into the backlog [`owner-watched`]; the PPO arms decided [`arms`] |
| 8 | `ppo` | PPO arms | phase `review` | the student's whole games harvested for the arms' starts [`ppo-harvest`]; the preflight per arm (P7) [`preflight-ppo`]; the arms themselves are added when decided |
| 9 | `pick` | Official sets and the pick | phase `ppo` | each candidate's official sets [`official-sets`]; the pick, paired against the previous version [`pick`] |
| 10 | `land` | Landing | phase `pick` | `VERSION` bump and `model-versions.md` [`bump`]; the store team [`store-team`]; the golden race [`golden`] and the 250 test [`runs250`] (both after `store-team`); replays landed (`triforce land`) [`replays`]; segment chains of 1000 runs [`segments`]; the tag pushed [`tag`] (after all of the above); the backup [`backup`]; AGENTS "Where things stand" [`agents-now`] |
| 11 | `retro` | Retrospective | phase `land` | the retrospective written [`retro`]; the training-mistakes ledger and preflight updated [`mistakes`] |

The template lives in code (`runplan.TEMPLATE`, a Python literal: phases, items, gates, the item-to-item
dependencies inside it); stage 1's and the reads' per-group items are made from `triforce/groups.yaml`'s `teachers:`
at the time `new` runs (read by the CLI, which has PyYAML; the GUI never needs the template). `new VERSION
--template none` makes an empty plan; `new VERSION --from-plan OLD` copies another plan's phases, items (titles,
descriptions, keys, estimates) and dependencies with every state reset to new and no owners, links or notes: the way
to start 2.0.5.0 from 2.0.4.0's shape.

The template's gates are its opinion of the normal order (data from frozen built code; the review before PPO, the
lesson both retrospectives name). A plan that wants overlap removes a gate (`phase gate KEY --remove ...`) or gates on
a single item instead (`--on-item`): the work is real, the order is the plan's.

## 2. The data model

### Records

- **Plan**: one per version. `version` (`2.0.4.0`, unique), `title`, `doc` (the document it exports into,
  default `docs/retrospectives/<MAJOR.MINOR.GEN>.md`, the version line's document), `status` (`active`, `landed`,
  `abandoned`; a closed plan refuses every write but `reopen`), who made it and when. Old names after a rename are
  kept (`plan_names`) so the old name gives a clear error, never "no such plan" (§7).
- **Phase**: belongs to a plan. `key` (`[a-z][a-z0-9-]{0,23}`, unique in the plan), `title`, `description`,
  `position` (its place in the order, 1..N, renumbered on every move), `removed_ts` (a removed phase is kept, hidden,
  so the history's references stay valid). Its **gate**: zero or more entries, each a phase of the same plan ("phase
  Q is finished") or an item of the same plan ("item X is done").
- **Work item**: belongs to a plan and one phase. `id` (a plain integer for the whole database, shown `#57`), an
  optional `key` (`[a-z][a-z0-9-]{0,39}`, not all digits, unique in the plan: `teacher-ganon`), `title` (1-100
  characters), `description` (free text), `owner` (an agent name, or none), the stored `state` (below), `hold` (a
  reason it is blocked from outside, or none), `estimate` (optional seconds: what the work takes from its start, given
  as `3h`, `40m`, `1h30m`: `jobqueue.seconds`), `position` in its phase, who made it and when, `started_ts`,
  `ended_ts`, and `anyway` (the reason given when a rule was overridden, below; shown as a mark).
- **Dependency**: item → item, inside one plan ("#57 needs #44 done").
- **Link**: item → something outside. Kinds: `job` (a queue id), `unit` (a detached unit, `tfjob-...`, resolved to
  its job id through the unit's log as `triforce job wait` does), `branch`, `commit`, `doc` (a path, in the repo or
  under `~/zelda`). A job link also stores the job's `name` and `queued_ts` when linked (its fingerprint, §3) and an
  `acked_ts` (§3). Links are never deleted: an unlink sets `removed_ts`.
- **Event**: the history. One row per change, written in the same transaction as the change: `ts`, `actor` (the
  agent that ran the command), the plan, the phase and item it touched, `action` (`plan-new`, `phase-add`, `add`,
  `start`, `done`, `depend`, `note`, `link`, ...) and `detail` (JSON: the fields before and after, the reason or the
  note's text). Notes are events (`note`), so an item's notes and its history are one list. The table is
  append-only (SQLite triggers abort any `UPDATE` or `DELETE` on it).

### Item states: what is stored, what is derived

Stored (`items.state`) is only what a person decided: `todo`, `doing`, `done`, `cancelled`, plus `hold`. Everything
else is derived on every read, by one function (`runplan.derive`), so no stored state can go stale:

| shown | when | set by |
|---|---|---|
| **planned** | `todo`, no hold, and something it waits for is not finished (its own dependencies or its phase's gate) | derived |
| **ready** | `todo`, no hold, everything it waits for finished | derived |
| **in progress** | `doing`, no hold, no failed job (§3) | `start` |
| **blocked** | a hold is set (`block ITEM --reason`), or its job failed, died or vanished and nobody has answered for it yet (§3) | `block`, or derived from the queue |
| **done** | `done` | `done ITEM --note` |
| **cancelled** | `cancelled` | `cancel ITEM --reason` |

"Blocked" always means *something needs a person*: an outside wait (the owner's ruling, a bug elsewhere) or a job
that ended badly. An item that is only waiting its turn behind unfinished work is *planned*, and its blockers say
which work and what state each is in. So "we can't train Ganon's teacher because these 3 items are ahead of it" is
planned with three blockers, and if one of the three is blocked the chain shows where.

Two marks ride on top of the state, never instead of it: **to check** (an item in progress whose linked jobs have
all ended `completed`: the result is in, a person must read it and check the item off, §3) and **anyway** (the item
was started or finished over a rule, with the reason given).

### Phase states (all derived)

- **empty**: no items. *An empty phase is not finished*, so it blocks whatever is gated on it, and its blockers say
  "phase ppo has no items yet". Missing is an error, never "none" (`docs/architecture.md` "Missing is an error"); a
  phase nobody filled must not let landing start.
- **waiting**: its gate is not met (nothing in it may start).
- **open**: gate met, nothing in progress yet.
- **active**: something in it in progress.
- **done**: every item done or cancelled, at least one done.
- **dropped**: items, every one cancelled. It counts as finished for gates (the plan decided that work is not
  needed) and is drawn hatched.

A phase's progress is its items by state (counts), never a percentage of effort.

### The graph

The derivation builds one directed graph per plan, edges pointing at what a node waits for:

- an item node waits for its dependencies and for its phase's **start** node;
- a phase's start node waits for its gate: other phases' **end** nodes, or items;
- a phase's end node waits for each of its items that is not cancelled.

A node is *finished* when it is an item that is done, an end node whose phase is done or dropped, or a start node
whose prerequisites are all finished. Cancelled items have no edges into them (cancel requires that, §5).

Everything the owner asks is a walk of this graph:

- **What blocks X** (an item, or a phase: its start node): every unfinished node reachable from X, as a tree with
  each item once (a later mention says "see #44 above"); each line the item's state, owner, live job and hold
  reason. Its **frontier** is the unfinished prerequisites whose own prerequisites are all finished: what someone
  can work on now to unblock X. Phase nodes are printed as "phase stage2 finished" lines with their own unfinished
  items beneath.
- **The critical path to X**: of the chains of unfinished items ending at X, the one with the most remaining time
  (§3: a running job's time left, else the item's estimate less the time since it started, else its estimate);
  items with no estimate count 0 seconds and are counted, and ties go to the chain with more such items, then more
  items. It is a longest-path pass over the DAG, memoised. The item on it nearest to X is **the last leg** ("PPO
  can't start because Ganon is the last leg").
- **Ready now**: items shown ready, grouped by phase in order.
- **What each agent is doing**: in-progress and blocked items by owner, with their live jobs; and the queue's
  running jobs of the jobs lane linked to no item of an active plan, by agent ("unplanned work": either a link is
  missing or the plan is). The tools lane (builds and suites) is left out of that list.

The graph is acyclic by construction: every write that adds an edge (`depend`, `phase gate --add`, `add --after`,
moving an item to another phase, `cancel --replace-with`, `phase remove --regate`) builds the graph with the new edge
inside its transaction and refuses a cycle, printing it: `refused: a cycle: #57 teacher-ganon → phase stage1 starts →
phase data finished → #61 tracks → #57 teacher-ganon`. Moving an item between phases is checked like a new edge: an
item of `data` moved into `ppo` while `stage1`'s gate waits for `data` and `ppo` waits for `stage1` would wait for
itself.

## 3. Live linkage to the job queue

A work item links any number of queue jobs (two seeds, a relaunch, a batch and its follow-up). Each is read live from
`queue.db` by `jobqueue`'s own functions, the same way `triforce job list` reads it: in one
`jobqueue.transaction(con, LOCKED_SECONDS)`, `jobqueue.sweep` (the dead marked dead) then `jobqueue.read_jobs` of the
linked ids. What the plan shows of a job is what the GUI's job card shows: status (`jobqueue.tags`), progress counters
(the row's `progress`), estimate, `overrun`, red flags, the SLOW mark (`speed_mark`). The plan has no copy of any of
it.

**Time left of a job** (`runplan.job_left`): running with a counter that has a total and a rate: `(total − done) /
rate`; running otherwise: `estimate − elapsed` (0 past the estimate, with the `OVERRUN` mark the queue already
gives); queued: its estimate, marked "once it starts" (the wait is the queue's and is not guessed); ended: 0.

**A unit link** (`--unit tfjob-...`): resolved on every read to its job id through the unit's log
(`jobqueue.unit_job`, moved there from `job.py`, §8). Until the wrapper has joined the queue the link shows "unit
started, not in the queue yet".

**A job's end changes no stored state.** The plan never marks an item done by itself: a finished training is not a
finished piece of work (it is read, health-checked, compared, P11; 2.0.3.0's Aquamentus shipped a numbered checkpoint
because the last one hid, M26). What the queue does change is derived:

- **completed** (exit 0): the item stays in progress and gets the **to check** mark once every job linked to it has
  ended and none is an unanswered failure. `triforce plan mine` and the GUI list it under "results in: check them
  off". The owner sees "results in" on the card, not "done".
- **failed, interrupted, timeout, dead** (any job linked to the item): the item is shown **blocked** ("job #5501
  failed, exit 1, 2h10m in"). It stays blocked until someone answers for it: links a newer job to the item (the link
  answers every earlier failed job of the item, and says so in its output and its event: "answers job #5497, failed"),
  or runs `ack ITEM --job N --note "OOM at it412; relaunched as s1b"`, or cancels, finishes or reopens the item. A
  failure is never silent and never clears by itself.
- **vanished**: the linked id is no longer in `queue.db`, or its row's `queued_ts` or `name` differ from the
  fingerprint taken at link time (the queue's file was replaced and ids were reused). Shown blocked: "job #5501 is
  not in the queue any more" / "job #5501 is another job now (Dec 9 12:00, Foo-bar-baz)". Answered the same way.
- A job whose `queue.db` cannot be read at all (locked past the patience, missing file): every job link shows
  "queue unreadable" and nothing is derived from it; the state is not guessed in either direction.

**Linking at the source.** `triforce job run|golden ... --item REF` (with `--detach` too) links the job to the item
when the wrapper joins the queue, so an agent can't forget. It is checked before the job queues (the item exists, is
in progress, its plan is active: else exit 2 at once, like a bad `--desc`; `--detach` checks it before the unit
starts); the link is one more write in the plan's database after the job's own `join` transaction, never inside the
queue's. If that write fails (the plan's database locked past its patience), the job runs anyway and the wrapper
says so in its log and on stderr with the command to link it by hand: the job matters more than its link.

**ETAs.** An item's time left is the longest of its live jobs', else its estimate less the time since `started_ts`
(0, marked "over its estimate", once past), else its estimate when not started, else unknown. A phase's time to
start is its critical path's sum. Shown as "≥ 9h20m, 3 items without an estimate" when any is unknown. These are
**lower bounds**: the path assumes the queue runs every ready job at once, which its places don't; the text says
"at the earliest".

## 4. Storage and concurrency

**SQLite, `plan.db` beside `queue.db`** (`jobqueue.queue_dir()`: `$TRIFORCE_QUEUE_DIR`, else
`$XDG_STATE_HOME/triforce`, else `~/.local/state/triforce`). Why:

- It is the queue's own answer to the same problem (many wrappers in many worktrees writing, the GUI reading,
  no daemon), proven on this machine since Nov 23, with its lessons in code: WAL, `BEGIN IMMEDIATE` decisions,
  the busy timeout and `jobqueue.begin`'s retries for a stalled disk (the Nov 30 fstrim). The plan reuses
  `jobqueue.begin`, `transaction` and `locked` as they are.
- Transactions give the rules what they need: a check and its write are one decision (two agents starting the same
  item: the second is refused with who started it; two agents adding `A→B` and `B→A` at once: the second sees the
  first's edge and is refused for the cycle).
- Crash-safe: a command killed mid-write leaves its transaction rolled back.
- No new dependency: `sqlite3` is standard library, so the GUI (a PEP 723 script that imports `jobqueue`, `jobspeed`
  and `jobload` from its checkout) imports `runplan` the same way.

**A separate file, not tables in `queue.db`**: the queue's database is the machine's hottest lock (every waiting
wrapper decides once a second); plan writes and long plan reads must never hold it, and a plan bug can't damage the
queue. The plan reads `queue.db` the way `triforce job list` does and never writes it beyond `sweep`.

**Durability settings**: WAL; `synchronous=FULL`, not the queue's `NORMAL`. The queue writes every second and chose
not to wait on a stalled disk with the lock held; the plan writes a few times an hour by hand, every write is a
record someone relies on, and a command waiting out a stalled disk costs one agent a minute. `foreign_keys=ON`. The
events table is append-only by trigger.

**Schema version**: a `meta` row `schema` (1 to start). A change adds columns in place as `jobqueue.connect` does and
bumps the number; code that finds a number above its own refuses to open the file ("plan.db is schema 2; this code
knows 1: run main's `triforce plan`"), so older code never writes what it does not understand.

**One code writes**: agents run main's CLI, `~/git/triforce/.venv/bin/triforce plan ...`, from any directory (a
worktree cut before the run plan merged has no `plan` verb; one cut after may be behind main). The GUI is started
from main. The schema guard catches what this rule misses.

**The same truth for everyone**: there is one database and one derivation (`runplan.derive`); the CLI's texts, its
`--json`, the GUI tab, the web view and the export are all renderings of `derive`'s result. Nothing caches a
derived state across reads.

**Into git: `triforce plan export`.** It writes the plan into its version's document, between two marker lines:

```
<!-- run-plan 2.0.4.0: written by `triforce plan export`; edits inside are overwritten -->
...
<!-- run-plan end -->
```

The block replaces the old one in place; the document's other text is untouched. A document without the markers gets
the block appended at its end (said so in the output); a document that does not exist is refused ("create
docs/retrospectives/2.0.4.md first, or pass --create": `--create` writes it with a `# 2.0.4.0` title line). The
block holds: the plan's state as of its last event (`as of event #812, Dec 9 14:02`; no wall-clock time, so the same
database always exports the same text), each phase in order with its gate and its items (state, owner, done date,
the done note or the cancel reason, links: branch, commit, jobs by id and name, documents), the dependencies, and
"Changes to the plan": phases added, removed or moved and items cancelled, each with who, when and why, from the
events. `export --check` exits 1 when the document's block differs from what export would write, for the lead's
merge checklist. It writes into the git checkout of the current directory (`--repo PATH` to choose); the agent commits
it. The lead exports at every phase finished and at landing; `land`'s `retro` item is checked off only after the last
export.

What is *not* backed up separately: `plan.db` itself. The exported block in git is the durable copy of record; the
database's full event history lives on the machine like the queue's history does.

## 5. The API

### The CLI: `triforce plan`

Dispatched in `triforce/cli.py` before anything needs the native module or torch (as `job` and `store` are). Every
command that writes takes `--agent A` (required: the actor in the history; the same name as `triforce job run
--agent`). `--plan VERSION` names the plan; without it, the one active plan is used, and two active plans are an error
listing them. ITEM is `#57`, `57` or a key (`teacher-ganon`); PHASE is a phase key. Read commands take `--json`.

Plans:

```
triforce plan new VERSION --agent A [--template default|none | --from-plan OLD] [--doc PATH] [--title TEXT]
triforce plan list                                       # every plan, its status and counts
triforce plan rename OLD NEW --agent A                   # e.g. 2.0.4.0 -> 2.1.0.0; the doc follows unless --doc
triforce plan close VERSION --as landed|abandoned --agent A
triforce plan reopen VERSION --agent A --reason TEXT
```

Phases:

```
triforce plan phase add KEY --title TEXT (--on-phase P... | --on-item ITEM... | --no-gate) [--before P | --after P] --agent A
triforce plan phase edit KEY [--key NEW] [--title TEXT] [--desc TEXT] --agent A
triforce plan phase move KEY (--before P | --after P) --agent A
triforce plan phase gate KEY [--add-phase P...] [--add-item ITEM...] [--remove-phase P...] [--remove-item ITEM...] --agent A
triforce plan phase remove KEY [--move-items-to P] [--regate] --agent A --reason TEXT
```

Items:

```
triforce plan add PHASE "title" --agent A [--key K] [--owner O] [--desc TEXT] [--estimate 3h] [--after ITEM...]
triforce plan edit ITEM [--title] [--desc] [--key] [--owner O|--no-owner] [--estimate D|--no-estimate] --agent A
triforce plan move ITEM --phase P [--before ITEM] --agent A
triforce plan start ITEM --agent A [--owner O] [--job ID | --unit UNIT] [--anyway REASON]
triforce plan done ITEM --note TEXT --agent A [--anyway REASON]
triforce plan cancel ITEM --reason TEXT --agent A [--release | --replace-with ITEM]
triforce plan reopen-item ITEM --reason TEXT --agent A
triforce plan block ITEM --reason TEXT --agent A
triforce plan unblock ITEM --agent A [--note TEXT]
triforce plan depend ITEM --on ITEM... --agent A
triforce plan undepend ITEM --on ITEM... --agent A --reason TEXT
triforce plan link ITEM (--job ID | --unit UNIT | --branch B | --commit C | --doc PATH)... --agent A
triforce plan unlink ITEM (--job ID | ...) --agent A --reason TEXT
triforce plan ack ITEM --job ID --note TEXT --agent A
triforce plan note (ITEM | --phase P | --on-plan) TEXT --agent A      # exactly one target
```

Reading (texts for agents; ASCII bars are allowed here, as in `triforce job list`):

```
triforce plan show [--all]          # phases in order with counts, then NOW: running, ready, blocked (and on what), results in
triforce plan ready                 # what can start now, by phase
triforce plan blockers ITEM | --phase P     # what blocks it, as a tree, with the frontier
triforce plan path ITEM | --phase P         # the critical path and its time, the last leg
triforce plan mine --agent A        # my items: in progress, blocked, results in, ready and owned by me
triforce plan who                   # every agent: what it is doing; unplanned running jobs
triforce plan item ITEM             # one item in full: fields, links with live jobs, blockers, dependents, history
triforce plan history [--since 24h] [--item ITEM] [--agent A]
triforce plan export [--check] [--repo PATH] [--create]
```

What `blockers` prints for the owner's example:

```
$ triforce plan blockers teacher-ganon
#57 Teacher: ganon (stage1, GanonScout) is PLANNED: 4 items ahead of it
  phase stage1 starts after phase data (2 of 9 items left) and #21 Every change merged
    ▶ #61 Tracks rebuilt and pinned (Stage90) IN PROGRESS · job #5501 running 62% · ~40m left
    ○ #62 Preflight card for stage 1 (Lead) planned · waits on #61
    ○ #21 Every change merged (Lead) planned · waits on #44
      ■ #44 Ganon's fixes built (GanonScout) BLOCKED: the owner's ruling on the boomerang (Dec 9)
can be worked on now to unblock it: #61 (running), #44 (blocked: needs the owner)
```

And `path --phase ppo`:

```
$ triforce plan path --phase ppo
before phase ppo: 9 items left, at the earliest 14h30m (2 items without an estimate)
  #44 Ganon's fixes built ■ → #57 Teacher: ganon ○ 6h → #70 Read: ganon ○ 1h → #74 Team chains ○ 2h
  → #80 Recording ○ … → #83 Correction ○ 3h → #86 Review package ○ → #87 Owner watched ○ → #88 Arms decided ○
the last leg: #88 Arms decided (Lead)
```

### Hard to misuse

Every refusal exits 2 with `triforce plan: error: <what> (<how to do it>)`, changes nothing and writes no event;
success prints one line saying what changed (`#57 started by GanonScout; owner GanonScout; job #5501 linked`). There
is no silent no-op: repeating a change is an error that names the earlier one.

- **Names**: an unknown item, phase or plan is refused with the closest matches (`difflib`); a renamed plan's old
  name is refused with its new name and when it changed. Keys and titles are checked (patterns above); a key may not
  be all digits (it would read as an id).
- **States**: `start` refuses an item that is in progress ("in progress since Dec 9 10:12, GanonScout"), done,
  cancelled, held (unblock it first), or not ready (lists what it waits for; `--anyway REASON` overrides, recorded
  and marked). `done` requires `--note` (what came of it: the shipped run, the number; it goes into the export),
  refuses a todo item (start it first: a done item has a start), an item with a queued or running linked job, and an
  item whose blockers are unfinished (`--anyway REASON`). `cancel` requires `--reason`. `reopen-item` takes a done
  or cancelled item back to todo (`--reason`); its old job links are acknowledged by the reopen.
- **Dependencies**: no self-dependency, no duplicate (the earlier one named), none across plans, none on a cancelled
  item, no cycle (printed). `cancel` of an item others depend on is refused, listing them, unless `--release` (those
  dependencies are removed: the dependents no longer wait for it; each removal is an event) or `--replace-with
  ITEM` (they wait for that item instead; cycle-checked). A dependency never points at a cancelled item, so "a
  cancelled dependency" can't silently unblock or silently block anything.
- **Phases**: `phase add` requires its gate to be stated (`--on-phase`, `--on-item` or `--no-gate`): an implicit
  "after the previous phase" would be a gate nobody chose. `phase remove` refuses a phase with items unless
  `--move-items-to P` (cycle-checked), and a phase other phases are gated on unless `--regate` (each such gate is
  replaced by the removed phase's own gate entries, so the order through it is kept; printed and recorded).
- **Links**: a job id must exist in the queue when linked; the item must be in progress (`start --job` does both in
  one step); a job already linked to another item is allowed (one batch can serve two items) and the output names
  the other item. A unit must have a log under `detached/`.
- **Closed plans** refuse writes; a write to a plan whose version string another plan holds is impossible (unique).
- **The record**: `--agent` is required on every write; every override's reason is in the history and on the card.

### The Python API: `triforce.runplan`

Module functions over a connection, as `jobqueue` is (no classes holding state across transactions):

```python
from triforce import runplan as rp

con = rp.connect()                                     # plan.db in jobqueue.queue_dir(); schema checked
plan = rp.plan_id(con, '2.0.4.0')                      # PlanError on unknown/renamed/ambiguous
item = rp.add_item(con, plan, 'stage1', 'Teacher: ganon', agent='Lead', key='teacher-ganon', after=['ganon-fixes'])
rp.start(con, item, agent='GanonScout', job=5501)
rp.done(con, item, agent='GanonScout', note='ships gen4-ganon/s1 it733; P11 299/300')

state = rp.load(con, plan)                             # the record: plan, phases, items, deps, gates, links, events
jobs = rp.linked_jobs(state)                           # {job id: queue row or a vanished/unreadable marker}
view = rp.derive(state, jobs, now)                     # every derived state, the graph, the marks, the ETAs
view.blockers(item) ; view.blockers_of_phase('ppo') ; view.critical_path(phase='ppo') ; view.ready() ; view.who()
rp.snapshot(view)                                      # the JSON-safe dict the GUI tab and the web view draw
rp.export_block(view)                                  # the Markdown block export writes
```

Every write function opens its own `transaction`, validates, writes, appends its events, and raises `rp.PlanError`
(a `ValueError`) with the same message the CLI prints. `derive` and everything after it are pure functions of their
inputs (the tests feed them made-up records and queue rows).

### The AGENTS.md section (text to paste)

> - **The run plan: every retrain's work, phase by phase, and you keep it current** (the owner, Dec 8: "I should be
>   able to tab over to that page and see 'here's what we are doing before the ppo phase can begin'";
>   `docs/run-plan.md`). Each version's plan (phases in order, work items, owners, dependencies, the queue jobs doing
>   the work) is in `plan.db` beside `queue.db`; the training GUI's **Run plan** tab and the web view draw it, and
>   `triforce plan export` writes it into the version's retrospective document. Run **main's** CLI from anywhere:
>   `~/git/triforce/.venv/bin/triforce plan ...` (your worktree's may be older), always with `--agent NAME` (your
>   name, as for `triforce job`). Read `triforce plan mine --agent NAME` when you start and `triforce plan show` for
>   where the retrain stands. **Your duties:** `start ITEM` before you work on it (with `--job ID` or `--unit UNIT`, or
>   queue with `triforce job run ... --item ITEM`, which links the job); `note ITEM "..."` for what the lead should
>   know (a finding, a changed plan, a number); `block ITEM --reason` the moment you wait on something outside
>   (the owner, another agent's fix) and `unblock` when it clears; `ack ITEM --job N --note` for a job that failed,
>   with what you did about it; `done ITEM --note "what came of it"` only once the result is read and checked
>   (a job that completes is *results in*, not done); `add PHASE "title"` for work you discover, with `--after`
>   for what it needs, and `depend` when you find one item needs another. Never mark another agent's item
>   done or cancelled without the lead's word; never use `--anyway` without saying why in it. The lead owns the
>   phases (add, move, gate, remove), cancels items and exports at every phase finished and at landing. A refusal
>   (exit 2) tells you what to run instead: read it, don't work around it.

### The brief snippet (the lead pastes into every agent brief)

> **Run plan.** Your items in plan VERSION: #N "title" (and any others the lead names). Use main's CLI:
> `~/git/triforce/.venv/bin/triforce plan ... --agent YOURNAME`. Start: `triforce plan start #N --agent YOURNAME`
> (link each queue job: `triforce job run ... --item #N`, or `triforce plan link #N --job ID`). As you go: `note`,
> `block --reason` when waiting on something outside you, `ack` a failed job. Finish: `triforce plan done #N --note
> "what came of it" --agent YOURNAME` after you have read the result. New work you find: `triforce plan add PHASE
> "title" --after #N --agent YOURNAME` and tell the lead.

## 6. The GUI tab and the web view

### Where

The window today is one view: the folder picker, the queues' line, the jobs on the left and the selected run's
details (Charts, Eval, Rooms, Log, Events) on the right. The plan needs the whole width, so the window gets **two
top-level tabs under its header row: "Jobs"** (everything there today, unchanged) **and "Run plan"**. The header row
(brand, machine status) stays; the Jobs-only controls (Skip startup, the folder picker, Clear finished, Open…) are
hidden while the Run plan tab is shown. The plan is read only while its tab is shown (`_when_shown`'s pattern), every
2 seconds (the scan timer): `load` + `linked_jobs` + `derive` on a plan of a hundred items is a few milliseconds.

### What it shows

```
┌ ▲ Triforce  training monitor ─────────────────────────────────────── CPU 61% · GPU 98% · load 14.2 ┐
│ [ Jobs ]  [ Run plan ]                                                                             │
├────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 2.0.4.0 ▾   active · 41 items   ████████████▒▒▒▒░░░░░░░░░░░░░░░░■■  12 done · 3 ▶ · 5 ● · 19 ○ · 2 ■  │
│ BEFORE [ PPO ▾ ]  9 items · at the earliest 14h30m (2 without an estimate) · last leg: #88 Arms decided│
├─ NOW ──────────────────────────────────────────────────────────────────────────────────────────────┤
│ ▶ RUNNING                     │ ● READY                     │ ■ BLOCKED                  │ ✓? RESULTS IN│
│ ┌#61 Tracks rebuilt ───────┐  │ #63 Heart values  (—)        │ #44 Ganon's fixes          │ #58 Teacher: │
│ │ Stage90 · job #5501       │  │ #64 Reset rule table (—)     │  the owner's ruling on the │  walkers     │
│ │ [██████████▒▒▒▒▒▒] ~40m   │  │ #12 Scope frozen (Lead)      │  boomerang · since Dec 9   │  job #5490 ✓ │
│ └───────────────────────────┘  │                              │ #66 Demos · job #5497      │              │
│ ┌#59 Ganon scout run ───────┐  │                              │  failed exit 1 · 2h10m     │              │
│ │ GanonScout · job #5503    │  │                              │                            │              │
│ │ [████▒▒▒▒▒▒▒▒▒▒▒▒] SLOW   │  │                              │ unplanned: #5510 Foo-x-y ◆ │              │
│ └───────────────────────────┘  │                              │                            │              │
├─ PHASES ─────────────────────────────────────────────────────────────────── (scrolls sideways) ────┤
│ 1 Planning ✓   2 Build          3 Data            4 Stage 1          5 Reads    6 Stage 2  … 11 Retro│
│ [██████]       [████▒▒■░]       [█▒▒░░░░░░]       [░░░░░░░░░░░░░░]   [░░░░░░]   [░░░░]        [░░]   │
│ done 6/6       7/11 ▶1 ■1       1/9 ▶1 ●2 ■1     waiting on Data    waiting     waiting     waiting │
│ ┌──────────┐   ┌──────────┐     ┌──────────┐ ─┐   ┌──────────┐ ★                                    │
│ │✓ #10 ... │   │✓ #20 ... │     │▶ #61 Trk ├──┼──▶│○ #57 Tea │━━━━━━━━━━▶ ○ #70 Read: ganon ━━▶ …  │
│ └──────────┘   └──────────┘     └──────────┘  │   │  ganon   │                                     │
│ ┌──────────┐   ┌──────────┐     ┌──────────┐  │   └──────────┘                                     │
│ │✓ #11 ... │   │■ #44 Gan ├━━━━━━━━━━━━━━━━━━━┘   ┌──────────┐                                     │
│ └──────────┘   │  fixes   │     │● #63 Hea │      │○ #58 Tea │                                     │
│                └──────────┘     └──────────┘      │  walkers │                                     │
├─ #57 Teacher: ganon ───────────────────────────────────────────────────────────────────────────────┤
│ planned · owner GanonScout · stage1 · estimate 6h · key teacher-ganon                              │
│ waits for: ▶ #61 Tracks rebuilt (job #5501 ~40m) · ○ #62 Preflight card · ■ #44 Ganon's fixes        │
│ needed by: #70 Read: ganon → … → phase ppo                                                         │
│ links: branch ganon-teacher · doc ~/zelda/research/ganon.md                                        │
│ history: Dec 9 10:02 Lead added · Dec 9 10:05 Lead: depends on #44 · Dec 9 11:40 GanonScout: note …│
└────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **The plan line**: the plan picker (active plans first), and one segmented bar of every item by state.
- **The target line**: "Before [PHASE ▾]": the phase whose blockers the board highlights (default: the earliest
  phase that is waiting), with its count of items ahead, its earliest time and its last leg. Picking a phase is view
  state only (kept for the session; the web view takes `?target=ppo`).
- **The NOW strip**, four columns: running (in-progress items with a live job: a job progress bar drawn as the job
  cards draw it, `CounterBar`/`paint_bar`, its time left, SLOW and OVERRUN marks), ready, blocked (with the hold
  reason or the job's failure, and the unplanned running jobs at the bottom), results in (to check).
  In-progress items with no live job sit in running with a plain "in progress since" line.
- **The phase board**: one column a phase, in order, horizontally scrolled. Each column's head: number, title, a
  state icon, a **segmented bar of its items by state** (a widget: one segment per item, coloured by state, hatched
  when cancelled), its counts and, when waiting, on what ("waiting on Data"). Below it, the item cards in their
  order: state icon, `#id`, title (two lines, elided), owner, and for a live job a thin progress bar. Cancelled
  items fold into one "2 cancelled" line per column (click to unfold).
- **Arrows**: drawn for the selected card (what it waits for, what waits for it) and for the critical path to the
  target phase; gates are drawn between column heads. Not every dependency at once: 40 items' worth of lines is
  noise. A toggle "all dependencies" draws them all, faint. The critical path is drawn as thick lines with the cards
  on it framed twice and starred (★); the blocked chain from the selection to a blocked item is drawn dashed in the
  "bad" colour.
- **The detail pane** (the selected card): every field, its blockers (the tree of `blockers`), what needs it, its
  links with live jobs (the queue job's own card widget, reused: `JobCard`), and its history, newest last.
- The board is one custom-painted widget (`QPainter`, as `ChainCard` and `LineChart` are), laid out by a pure
  function (`board_layout(snapshot, width)` → rectangles and connector paths) that the tests check without a
  screen.

### Colour and shape (the owner is colourblind)

Never red against green: there is no green anywhere. Each state has a colour from the window's palette **and** an
icon, so no state is told by colour alone:

| state | icon | colour |
|---|---|---|
| done | ✓ | `C.ok` blue, solid |
| in progress | ▶ (animated, as a running job's icon) | `C.ok` blue, lighter, moving hatch (`paint_fill`'s running style) |
| ready | ● | `C.warn` purple outline |
| planned | ○ | `C.idle` grey |
| blocked | ■ | `C.bad` red, solid |
| cancelled | ✕ | `C.faint`, hatched |
| results in (mark) | ✓? | `C.warn` purple badge |
| anyway (mark) | ! | `C.accent` badge with its reason in the tooltip |

The critical path is told by line weight, the double frame and the star, not by a hue. Progress is always a widget
(bars, segments, icons); numbers beside them are counts and times, never a text bar.

### The web view

The same snapshot (`rp.snapshot(view)`) is served at `/api/plan` (`?plan=2.0.4.0`, default the active plan) by the
existing server, refreshed by its snapshot thread at its own pace. The page gets the same two tabs at its top
("Jobs" / "Run plan", the hash `#plan` selecting the second) and draws the plan line, the target line, the NOW strip
and the phase board in HTML with one SVG overlay for the connectors, from the same palette (`WEB_PALETTE`). Read-only,
like the rest of the page.

### Read-only

The GUI and the web view change nothing in the plan. The plan's value is that agents keep it current through a
checked API with a history of who did what; a GUI edit path would be a second writer with weaker checks, and the
owner's need is to see, not to type. The one action is harmless: a right click on a card copies its reference and
the commands to ask about it (`triforce plan item #57`, `blockers #57`). If the owner wants to check things off or
add items from the window, that is a later, separate change through the same `runplan` functions (open question 1).

## 7. Edge cases and tests

### Edge cases, decided

- **A cycle**: refused at the write that would close it, with the cycle printed (§2, "The graph"); checked for
  `depend`, `add --after`, `phase gate --add-*`, `move`, `cancel --replace-with`, `phase remove --regate` and
  `--move-items-to`. The database can never hold one, so `derive` assumes a DAG and asserts it.
- **Deleting a phase that has items**: refused unless `--move-items-to P`; a phase others are gated on is refused
  unless `--regate`. A removed phase is hidden (`removed_ts`), not deleted, so its events stay readable; its key is
  free again for a new phase.
- **A cancelled dependency**: can't exist. `cancel` of a depended-on item needs `--release` or `--replace-with`, and
  `depend --on` a cancelled item is refused. A phase gated on an item: the same rule (the gate is listed among the
  dependents). A phase whose items are all cancelled is *dropped* and satisfies its gates; an empty phase doesn't.
- **A job that vanished**: id missing from `queue.db`, or the fingerprint differs (a reset queue reusing ids): the
  item shows blocked with the reason until a newer job is linked or the failure is acked (§3). An unreadable queue
  derives nothing.
- **Concurrent writers**: every write is one `BEGIN IMMEDIATE` transaction that re-reads what it checks; the second
  of two conflicting writes is refused against the first's result. The GUI and web view only read (WAL: readers never
  wait for writers).
- **A plan for a version that is renamed** (the owner makes 2.0.4.0 a minor bump, 2.1.0.0): `rename 2.0.4.0
  2.1.0.0` changes the version, moves `doc` to the new line's document unless `--doc` keeps it (it prints the old
  document, whose exported block the lead removes or keeps), records the old name in `plan_names` and an event; ids,
  items and history are untouched. `--plan 2.0.4.0` afterwards is an error naming 2.1.0.0. Renaming onto a name that
  another plan holds, or held, is refused.
- **Two active plans** (a 2.0.4.x arm planned while 2.0.5.0 is planned): allowed; `--plan` is then required, and the
  GUI's picker shows both. Items and dependencies never cross plans.
- **A done item reopened**: back to todo; whatever depended on it is planned again (derived); the reopen and its reason
  are in the history and the export's changes.
- **Clock and order**: events are ordered by their `id`, not their `ts`.

### Tests

`tests/test_runplan.py` (the module, the CLI, the derivation), each test with its own `$TRIFORCE_QUEUE_DIR` (both
databases in `tmp_path`, as `test_job_queue.py` does), no native module, no GPU:

- the template: `new` makes eleven phases with their gates and items, one teacher and one read per group of
  `groups.yaml` (read from a test copy); `--template none`; `--from-plan` copies the shape and resets states.
- derived states: one test per row of the state table, and the phase states (empty blocks, dropped satisfies).
- cycles: direct, through a phase gate, through moving an item, through `--replace-with`, through `--regate`; each
  refused with its cycle printed, the database unchanged, no event written.
- blockers and the critical path on a hand-built plan with known estimates and live jobs; ties; unknown estimates
  counted; the last leg; the frontier.
- phase removal: refused with items, `--move-items-to`, refused with dependents, `--regate` keeps the order.
- cancel: refused with dependents, `--release`, `--replace-with`; `depend` on a cancelled item refused.
- the queue: a linked running job's progress and time left; completed → results in, not done; failed, dead,
  interrupted, timeout → blocked; a newer link answers every earlier failure (said in its output); `ack` clears; a
  deleted row and a reused id (fingerprint)
  → vanished; an unreadable `queue.db` → nothing derived; a unit resolved through its log and before it joined.
- `triforce job run --item`: refused before queueing for a bad item; linked at join (through `test_job_queue.py`'s
  wrapper harness).
- concurrent writers: eight processes adding items and dependencies between random pairs at once; afterwards the
  graph has no cycle, every success has exactly its events and every refusal none; two processes racing `start` on
  one item: exactly one wins and the other's error names it.
- misuse: every refusal of §5's list exits 2 with its message and writes nothing; repeated changes are errors.
- rename: the old name's error, the doc moved, aliases refused as new names.
- export: the block replaced in place, the text around it untouched, the same database exports the same bytes,
  `--check` exit codes, a missing document refused and `--create`.
- the schema guard; the events table's triggers.

`tests/test_training_gui.py`: the Run plan tab builds from a test plan and redraws when it changes; `board_layout`
places columns in phase order and draws the connectors of the critical path; the NOW strip's columns; every state's
colour is one of `C.ok`, `C.warn`, `C.bad`, `C.idle`, `C.faint` with its icon; the web view's `/api/plan` returns the
snapshot and the page has the tab.

## 8. The build plan

Files:

| file | what |
|---|---|
| `triforce/runplan.py` | new, standard library only (imports `jobqueue`): the database (`connect`, schema, guard), the template, every write with its validation and events, `load`, `linked_jobs`, `derive` (the graph, states, marks, blockers, critical path, ready, who, ETAs), `snapshot`, `export_block` |
| `triforce/runplan_cli.py` | new: `triforce plan`'s argparse and texts (the shape of `job.py`: `PlanError` → exit 2) |
| `triforce/cli.py` | `plan` dispatched before the native import, beside `job`; its help line |
| `triforce/jobqueue.py` | `detached_dir`, `UNIT_JOB`, `unit_job` moved here from `job.py` (both the CLI and the GUI resolve units; the GUI may import only standard-library modules) |
| `triforce/job.py` | uses `q.unit_job`; `--item` on `run` and `golden` (checked before the job queues, linked after it joins) |
| `training-gui.py` | the two top-level tabs; `RunPlanTab` (plan line, target line, NOW strip, `PlanBoard`, detail pane); `board_layout`; `/api/plan` and the page's Run plan tab |
| `tests/test_runplan.py` | new (§7) |
| `tests/test_training_gui.py`, `tests/test_job_queue.py` | the GUI's and `--item`'s tests |
| `AGENTS.md`, `docs/architecture.md`, `README.md` | the section of §5; the modules; the command list |

The word "plan" already means a log folder's `training.json` in the GUI and the queue (`job['plan']`, `read_plan`,
`plan_alive`). The new code says `runplan` everywhere in names (`runplan.py`, `RunPlanTab`, `runplan_snapshot`) and
"Run plan" on screen; only the CLI verb is the short `triforce plan`.

Order (each step committed with its tests green before the next):

1. **`jobqueue`**: move the unit helpers; `job.py` imports them. `test_job_queue.py` unchanged and green.
2. **`runplan` storage and writes**: schema, `connect`, the guard, plans and phases and items and dependencies and
   gates and links and events, every validation, the cycle check, the template. Tests for all of it.
3. **`runplan` reads**: `load`, `linked_jobs`, `derive` and its queries, `snapshot`, `export_block`. Tests.
4. **The CLI**: `runplan_cli.py`, the dispatch, the texts and `--json`, `export` with `--check`. Tests through
   `main(argv)`.
5. **`triforce job ... --item`**. Tests.
6. **The GUI tab and the web view**. Tests.
7. **Docs**: the AGENTS.md section, architecture, README; this document's status line.
8. **The lead enters 2.0.4.0's plan** with main's CLI: `triforce plan new 2.0.4.0 --agent Lead`, then edits it to the
   generation's real work, and exports it into `docs/retrospectives/2.0.4.md`.

Nothing here changes what plays or trains: no version bump (AGENTS "Versioning": tool and GUI changes bump nothing).

## Open questions for the owner

1. **Edits from the GUI**: read-only now (§6, "Read-only"). Do you want to check items off, add items or set the
   target from the window yourself? It would go through the same checked functions, as the job queue's right click
   does.
2. **Where the tab sits**: a top-level "Run plan" tab beside "Jobs" (the whole window), not a sixth tab in the run
   details pane, which is a third of the width and changes with the selected run.
3. **A job finishing never checks an item off**: it shows "results in" until an agent reads the result and marks it
   done. Is that what you want, or should some kinds of item (a golden race, a backup) be done when their job is?

## Review

(Filled after the fable review.)
