# The run plan: a whole retrain from planning to landing, as phases and work items

Design, Dec 8 (RunPlanDesign, for the owner's request of Dec 8), reviewed twice (the last section). Built Dec 8
(RunPlanCore, branch `run-plan`): steps 1-5 of §8 and the docs; the GUI tab and the web view (step 7) are built on
"The snapshot" (§5). What the build decided where this text was silent, and where it differs, is "Build notes" (§8).
The next retrain, 2.0.4.0, is the first plan entered.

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
  (transitively), the long pole to a phase and its last leg, what is ready now, what each agent is doing, ETAs where the queue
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
| 2 | `build` | Build and review | none (each build item depends on the decision it builds) | the integration branch cut [`int-branch`]; every change merged by the lead, suites green with `--build` [`merged`] (a **closing item**, §2: it waits for every build item, including those agents add later) |
| 3 | `data` | Data: walk, tracks, harvest, tables | none (every data item waits for `data-freeze`, and `data-freeze` for the build items the data needs, named by the lead: 2.0.3.0's data was made from `gen34` while later changes were still being built) | the frozen data worktree cut at a reviewed commit [`data-freeze`]; the walk: states re-walked, `entry_states audit` clean [`walk`]; whole-game arrivals harvested from the previous version [`harvest`]; the hearts and bombs table (`chain_hp`) [`chain-hp`]; heart values (`heart_value`) [`heart-value`]; the reset rule's table (`entry_rule`) [`entry-rule`]; tracks rebuilt and pinned [`tracks`]; demonstrations recorded [`demos`]; the preflight card for stage 1 (P1-P6) [`preflight-1`] |
| 4 | `stage1` | Stage 1: the teachers, by group | phase `data` and item `merged` (teachers train on every change) | one item a group of `triforce/groups.yaml` ("Teacher: ganon") [`teacher-<group>`] |
| 5 | `reads` | Quick reads | none (each read depends on its teacher) | one read a group, P11 (health, 100 episodes a start beside the last teacher) [`read-<group>`], depending on `teacher-<group>`; one exit check a group, after its read [`exit-<group>`]: `python -m triforce.lab.teacher_check` against the last generation's teacher (docs/lab.md "A teacher's exit check"), done when its card is `PASS` or each `LOOK` is explained and accepted or fixed on the record (the owner, Dec 12: "hey this teacher is acting weird, go look at it before calling the teacher done"); the store team `genN-teachers` [`teachers-team`] (closing: after every read and exit check, a fallback teacher's included); the team's chains, 300 runs a scope [`team-chains`], after the team |
| 6 | `stage2` | Stage 2: the student | phase `reads` | the recording [`record`]; the copy (imitation) [`imitate`]; the correction round [`correct`]; the student's official sets [`student-sets`] |
| 7 | `review` | The owner's review | phase `stage2` | the review package on the student [`review-package`]; the owner watched, notes into the backlog [`owner-watched`]; the PPO arms decided [`arms`] |
| 8 | `ppo` | PPO arms | phase `review` | the student's whole games harvested for the arms' starts [`ppo-harvest`]; the preflight per arm (P7) [`preflight-ppo`]; the decided arms entered as items [`arms-entered`] (the lead's: it keeps the phase from reading done before the arms are in); the arms themselves, added when decided |
| 9 | `pick` | Official sets and the pick | phase `ppo` | each candidate's official sets [`official-sets`]; the pick, paired against the previous version [`pick`] |
| 10 | `land` | Landing | phase `pick` | `VERSION` bump and `model-versions.md` [`bump`]; the store team [`store-team`]; replays landed (`triforce land replays VERSION --runs 2500`: the two official sets of whole games from power on, their products, the dungeon table, room statistics, record, speed card and kept runs, and the best whole run; no golden race since Dec 13, no 250 test and no segment chains since Dec 18) [`replays`]; the tag pushed [`tag`] (closing: after everything else in the phase); the backup, the store's and `triforce plan backup` [`backup`], and AGENTS "Where things stand" [`agents-now`], both after the tag |
| 11 | `retro` | Retrospective | phase `land` | the retrospective written [`retro`]; the training-mistakes ledger and preflight updated [`mistakes`] |

The template lives in code (`runplan.TEMPLATE`, a Python literal: phases, items, gates, closing items, the
item-to-item dependencies inside it); stage 1's and the reads' per-group items are made from the group names the CLI
reads from `triforce/groups.yaml`'s `teachers:` when `new` runs (the CLI has PyYAML; `runplan` itself stays standard
library only, and takes the names as an argument). `new VERSION --template none` makes an empty plan.

The template's gates are its opinion of the normal order (teachers on settled data and every merged change; the
review before PPO, the lesson both retrospectives name). A plan that wants overlap removes a gate (`phase gate KEY
--remove-phase P`) or gates on a single item instead (`--add-item`): the work is real, the order is the plan's.

## 2. The data model

### Records

- **Plan**: one per version. `id` (an integer, never changes), `version` (`2.0.4.0`, unique, editable by `rename`),
  `title`, `doc` (the document it exports into, default `docs/retrospectives/<MAJOR.MINOR.GEN>.md`, the version
  line's document), `status` (`active`, `landed`, `abandoned`; a closed plan refuses every write but `reopen`), who
  made it and when. A renamed plan's old names are read from its `rename` events, so the old name gives a clear error,
  never "no such plan" (§7).
- **Phase**: belongs to a plan. `key` (`[a-z][a-z0-9-]{0,23}`, unique among the plan's phases not removed),
  `title`, `description`, `position` (its place in the order, 1..N, renumbered on every move), `removed_ts` (a
  removed phase is kept, hidden, so the history's references stay valid). Its **gate**: zero or more entries, each a
  phase of the same plan ("phase Q is finished") or an item of the same plan ("item X is finished"). A gate on a phase
  placed after it in the order is allowed and warned about (the board draws it backwards).
- **Work item**: belongs to a plan and one phase. `id` (a plain integer for the whole database, shown `#57`, typed
  `57`), an optional `key` (`[a-z][a-z0-9-]{0,39}`, not all digits, unique in the plan: `teacher-ganon`), `title`
  (1-100 characters), `description` (free text), `owner` (an agent name, or none), the stored `state` (below), `hold`
  (a reason it is blocked from outside, or none), `estimate` (optional seconds: what the work takes from its start,
  given as `3h`, `40m`, `1h30m`: `jobqueue.seconds`), `closing` (a flag, at most one item a phase: below),
  `position` in its phase, who made it and when, `started_ts`, `ended_ts`, and `anyway` (the reason given when a rule
  was overridden, below; shown as a mark).
- **Dependency**: item → item, inside one plan ("#57 needs #44 finished").
- **Link**: item → something outside. Kinds: `job` (a queue id), `branch`, `commit`, `doc` (a path, in the repo or
  under `~/zelda`). A job link also stores the job's `name` and `queued_ts` when linked (its fingerprint, §3) and
  `answered_ts` with the event that answered it (§3). A detached unit is resolved to its job id once, when linked
  (§3), and stored as a job link. Links are never deleted: an unlink sets `removed_ts`.
- **Event**: the history. One row per change, written in the same transaction as the change: `ts`, `actor` (the
  agent that ran the command), the plan, the phase and item it touched, `action` (`plan-new`, `phase-add`, `add`,
  `start`, `done`, `depend`, `note`, `link`, ...) and `detail` (JSON: the fields before and after, the reason or the
  note's text). Notes are events (`note`), so an item's notes and its history are one list. The table is
  append-only (SQLite triggers abort any `UPDATE` or `DELETE` on it). Events are ordered by `id`, not by `ts`.

**A closing item** waits for every other item of its phase that is not cancelled and does not itself wait for it,
including items added after it. "Does not wait for it" is computed over dependencies and gates only (not over other
closing edges); a loop the closing edges then close is refused by the ordinary cycle check, whose printed cycle
names the closing edge. It is how "every change merged" waits for build work an agent adds next week without anyone
remembering a `depend`. The template marks three: `merged` (build), `teachers-team` (reads) and `tag` (land;
`backup` and `agents-now` come after the tag and depend on it, so the tag does not wait for them). `edit ITEM
--closing` / `--not-closing` sets it. At most one a phase, checked on every write that can bring a second one in:
`edit --closing`, `move`, `phase remove --move-items-to`, and `reopen-item` of a cancelled closing item. `cancel
--replace-with` never carries the flag to the replacement.

### Item states: what is stored, what is derived

Stored (`items.state`) is only what a person decided: `todo`, `doing`, `done`, `cancelled`, plus `hold`. Everything
else is derived on every read, by one function (`runplan.derive`), so no stored state can go stale.

An item's **prerequisites** are its dependencies, its phase's gate, and (for a closing item) the rest of its phase.
An item is **finished** when it is `done` *and* all its prerequisites are finished. So work built on work that was
reopened, or finished over an unfinished prerequisite with `--anyway`, is not finished until what it rests on is:
in 2.0.3.0's terms, a read that is done while its teacher is reopened and continued holds its phase open again, and
stage 2 waits.

| shown | when | set by |
|---|---|---|
| **planned** | `todo`, no hold, a prerequisite not finished | derived |
| **ready** | `todo`, no hold, every prerequisite finished | derived |
| **in progress** | `doing`, no hold, no unanswered failed job (§3) | `start` |
| **blocked** | `todo` or `doing` with a hold (`block ITEM --reason`), or `doing` with a linked job that failed, died or vanished and is not answered yet (§3) | `block`, or derived from the queue |
| **done** | `done`; or `doing`, not `--manual`, its jobs since the start all ended and at least one `completed` with exit 0, the rest answered (§3: the owner, Dec 8) | `done ITEM --note`, or the jobs (stored by `settle`) |
| **cancelled** | `cancelled` | `cancel ITEM --reason` |

"Blocked" always means *something needs a person*: an outside wait (the owner's ruling) or a job that ended badly. An
item that only waits its turn behind unfinished work is *planned*, and its blockers say which work and in what state.
Waiting for another agent's fix is a dependency on that fix's item (`depend`), not a hold: the dependency is the
truthful record and shows the chain.

Three marks ride on top of the state, never instead of it:

- **results in**: only for an item marked `--manual` (§3): `doing`, at least one job linked since the current start,
  every such job ended, none an unanswered failure. A person must read the result and check the item off.
- **out of order**: `doing` or `done` with a prerequisite not finished (started or finished `--anyway`, a dependency
  added after the start, a prerequisite reopened). It names the **root**: the nearest prerequisite that is not
  `done`. An item whose own prerequisites are all `done` but rest on such a root gets the quieter **rests on #44**
  instead, so one reopen marks the work it touches and not forty cards alike.
- **anyway**: a rule was overridden for it; the reason is on the card.

**A write that un-finishes finished work says so.** Any change that turns a finished node unfinished (a reopen, a
`depend` of a done item on new work, an item added or moved into a done phase that others wait on) prints its reach
("this un-finishes #21 merged and 31 items after it") and records it in its event. Adding or moving an item into a
phase that is done and gated on, or whose closing item is done, is refused (exit 2) with the real choices: `--after
CLOSING` (it comes after the closing item, so it is outside the closing wait; the usual case: late build work after
the merge), or `--anyway REASON` (the phase really is unfinished again; the reach is printed and recorded). Late
build work during stage 1 is routine (2.0.3.0 cut gen42 to gen46 while teachers trained), so this must never happen
by accident.

### Phase states (all derived)

In this order of precedence (the first that holds is the phase's state):

1. **empty**: no items. *An empty phase is not finished*, so it blocks whatever is gated on it, and its blockers
   say "phase ppo has no items yet". Missing is an error, never "none" (`docs/architecture.md` "Missing is an
   error"); a phase nobody filled must not let landing start.
2. **dropped**: items, every one cancelled. It counts as finished for gates (the plan decided that work is not
   needed) and is drawn hatched.
3. **done**: every item that is not cancelled is finished.
4. **done, rests on #44**: every item that is not cancelled is `done`, but not all are finished (something they rest
   on was reopened or finished over); the root is named. It does not satisfy gates.
5. **active**: an item in it is in progress or blocked-while-doing (a phase whose gate is unmet with work started
   `--anyway` is active, and its gate line says "gate not met").
6. **open**: its gate is met.
7. **waiting**: its gate is not met.

A phase's state never hides its blocked items: its head always shows the counts by state (blocked among them), and
its progress is its items by state, never a percentage of effort.

The template keeps a phase from reading done before its work is entered: `ppo`'s `arms-entered` item (the lead's:
"the decided arms are entered as items") stays open until the arms are in.

### The graph

The derivation builds one directed graph per plan, edges pointing at what a node waits for:

- an item node waits for its dependencies and for its phase's **start** node; a closing item also waits for the
  other items of its phase (as defined above);
- a phase's start node waits for its gate: other phases' **end** nodes, or items;
- a phase's end node waits for each of its items that is not cancelled.

An item node is finished as above; an end node when its phase is done or dropped; a start node when its
prerequisites are all finished. Cancelled items have no edges into them (cancel requires that, §5).

Everything the owner asks is a walk of this graph, **pruned at finished nodes** (a walk never goes past a finished
node, so a ready item has no blockers and every blocker tree ends in work that can move):

- **What blocks X** (an item, or a phase: its start node): every unfinished node reachable from X, as a tree with
  each item once (a later mention says "see #44 above"); each line the item's state, marks, owner, live job and hold
  reason. Its **frontier** is the unfinished prerequisites whose own prerequisites are all finished: what someone
  can work on now to unblock X (each ready, in progress, blocked, or an empty phase). Phase nodes are printed as
  "phase data (2 of 9 left)" lines with their unfinished items beneath.
- **The long pole to X** (its critical path): of the chains of unfinished nodes ending at X, the one with the most
  remaining time (§3: a running job's time left, else the item's estimate less the time since it started, else its
  estimate); items with no estimate count 0 seconds and are counted, and ties go to the chain with more such items,
  then more items. A longest-path pass over the DAG, memoised. Its first unfinished node is **the head**: what must
  move now, with its owner and state. The head is usually an item, and may be an empty phase ("phase ppo has no
  items yet").
- **The last leg to X**: the head is the last leg when it is the only unfinished item of its phase that is not
  cancelled: "stage1: 13 of 14 done; #57 Teacher: ganon is the last". Otherwise there is no last leg yet, and the line
  says how far: "not yet: 4 left in build". It follows the board's columns, which is how the owner reads them.
- **Ready now**: items shown ready, grouped by phase in order.
- **What each agent is doing**: in-progress and blocked items by owner, with their live jobs and marks; and, while a
  plan is active, the queue's running jobs of the jobs lane linked to no item of an active plan, by agent
  ("unplanned work": either a link is missing or the plan is). The tools lane (builds and suites) is left out.

The graph is acyclic by construction: every write that adds an edge (`depend`, `add --after`, `phase gate --add-*`,
`phase add` with a gate, moving an item to another phase, `edit --closing`, `cancel --replace-with`, `phase remove
--regate` or `--move-items-to`) builds the graph with the new edge inside its transaction and refuses a cycle,
printing it: `refused: a cycle: #57 teacher-ganon → phase stage1 starts → phase data finished → #61 tracks → #57
teacher-ganon`. Moving an item between phases is checked like a new edge: an item of `data` moved into `ppo` while
`stage1`'s gate waits for `data` and `ppo` waits for `stage1` would wait for itself. `derive` checks the DAG too and,
rather than raising, returns a view that says "the record is inconsistent: <why>", which every renderer shows (the
GUI must never die on a timer).

## 3. Live linkage to the job queue

A work item links any number of queue jobs (two seeds, a relaunch, a batch and its follow-up). Their rows are read
live from `queue.db` with `jobqueue`'s own functions, **once per read of the plan, together with whatever else that
reader reads of the queue**:

- The GUI and the web view already read the queue every scan (`read_queue`: one `jobqueue.transaction` with no
  patience, `sweep`, `read_jobs` of the live and recent jobs). In that same transaction it also reads the rows of the
  plan's linked ids, and returns them **as a separate value**, never inside the jobs list (an old linked job must
  not appear under the Jobs tab's "finished"). A queue that can't be read returns a distinct "unreadable" result
  (`None`), not an empty list, so the plan shows "queue unreadable" instead of deriving every job as vanished. The
  order in each scan: `load` the plan (for the linked ids), the one queue read, then `derive`. The web view's thread
  does this every scan whatever the page shows (the server can't know which tab a browser has open). The plan adds
  no transaction on the queue's lock.
- The CLI reads the same way as `triforce job list` (sweep, then read), with a patience of 10 seconds; past it,
  every job link shows "queue unreadable" and nothing is derived from the queue (the state is not guessed in either
  direction).

What the plan shows of a job is what the queue's job card shows: status (`jobqueue.tags`), progress counters (the
row's `progress`), estimate, `overrun`, red flags, the SLOW mark (`speed_mark`). The plan keeps no copy of any of it.

**Time left of a job** (`jobqueue.time_left(job, now)`, new, and used by the GUI's `job_counters` too, so the queue's
card and the plan's agree): running, the largest time left among its counters that have a total and a rate above
zero (`(total − done) / rate`); a running job with no such counter: `estimate − elapsed` (0 past the estimate, where
the queue's `OVERRUN` mark already shows); queued: its estimate, marked "once it starts" (the wait is the queue's
and is not guessed); ended: 0. The rules move out of `training-gui.py` (`job_counters`) into `jobqueue` so one
function serves both and the standard-library-only `runplan` can call it.

**A detached unit** (`plan link|start ... --unit tfjob-...`) is resolved once, by the CLI, to its job id through the
unit's log (`jobqueue.unit_job`, moved there from `job.py`), waiting up to 30 seconds for the wrapper's `#ID` line
(a wrapper prints it within a second of joining). It is then stored as an ordinary job link with its fingerprint.
Unresolved after 30 seconds (refused at once, or still starting), the command is refused: "unit tfjob-... has not
joined the queue; link it with `--job ID` once it has, or queue with `triforce job run --detach --item ITEM`".

**A job's end checks its item off** (the owner, Dec 8, answering open question 3: "items check themselves off as
work goes"). An item in progress whose jobs linked since its current start have all ended, at least one `completed`
with exit 0 and every other one an answered failure (below), and that has no hold, **is done**: shown done (and
finished) by `derive` at once, from the queue, and stored as `done` by `triforce plan settle` (main's CLI: the
wrapper of a `--item` job runs it when its job ends, and every write of main's CLI that read the queue settles the
plan first). The stored event says it was the jobs (`done` with `auto` and the job ids; the note "job #5501
completed"). Until it is stored, the card says "done by its jobs"; the export renders the stored record only, and
`export` settles first. An item whose result must be read by a person first (a golden race that runs out of time
ends `completed`, exit 0) is marked **`--manual`** at `add` or `link`: it is never checked off by its jobs and gets
the **results in** mark instead, as the first design had for every item. Items with no job are checked off by hand,
as before.

Only the jobs linked **since the item's current start** count, for its marks and for checking it off; jobs of an
earlier round (before a `stop` or a `reopen-item`) are drawn as history.

- **completed** (exit 0): when it is the last of the item's jobs to end, the item is done (above), or, `--manual`,
  gets the **results in** mark; `triforce plan mine` and the GUI list those under "results in: read and check off".
- **failed, interrupted, timeout, dead** (any job linked since its start): the item is shown **blocked** ("job
  #5501 failed, exit 1, 2h10m in"). It stays blocked until someone answers that job deliberately: `ack ITEM --job N
  --note "OOM at it412; relaunched as s1b"`, or a link that names it (`plan link ITEM --job M --answers N`, `triforce
  job run --item ITEM --answers N`), or by stopping, cancelling, finishing or reopening the item (each records that
  it answered the failure, and says so). A plain link never answers anything: two seeds queued with `--item` must
  not have the second hide the first's failure. A link made while a failure is unanswered says so ("job #5497
  failed and is still unanswered").
- **vanished**: the linked id is no longer in `queue.db`, or its row's `queued_ts` or `name` differ from the
  fingerprint taken at link time (the queue's file was replaced and ids were reused). Shown blocked: "job #5501 is
  not in the queue any more" / "job #5501 is another job now (Dec 9 12:00, Foo-bar-baz)". Answered the same way.

**Linking at the source.** `triforce job run|golden ... --item ITEM [--answers N]` (with `--detach` too) links the job
to the item when the wrapper joins the queue, so an agent can't forget. Only main's code writes the plan (§4), and
jobs run each worktree's own `triforce`, so the wrapper never writes `plan.db` itself: it runs **main's CLI**, the
console script `.venv/bin/triforce` of the main checkout, as a subprocess. Main is found from the wrapper code's own
location (`job.main_checkout(Path(__file__).parent)`: the git common directory of the checkout the code is in),
never from the caller's directory, which may be outside any repository or in another clone.

- Before the job queues (and before a `--detach` unit starts): `triforce plan check-link ITEM --agent A [--answers
  N]`, with a 30-second limit. Two outcomes. **The item is wrong** (unknown, not in progress, closed plan, a bad
  `--answers`): exit 2, and the job is refused with that message, like a bad `--desc`. **The plan can't be reached**
  (no main CLI, `plan.db` locked past the limit, a schema waiting for `migrate`): a loud warning with the command to
  link by hand, and the job queues anyway. The job matters more than its link; an overnight launch never dies of
  bookkeeping.
- After the wrapper's `join` transaction: `triforce plan link ITEM --job ID --agent A [--answers N]`, started at once
  with `Popen` (no thread), so the wrapper's turn never waits on it. The wrapper reaps it in its waiting and running
  loops and, before it exits, waits for it (up to 30 seconds), so a job that fails in its first second is still
  linked. Its result goes to the job's log and stderr; if it fails, the line gives the command to link it by hand.
- After the job's row has its end (the wrapper's last transaction): `triforce plan settle --job ID --agent A`, waited
  for up to 30 seconds, so the item its job checked off is stored at once (§3, "A job's end checks its item off");
  a failure is a warning with the command, as for the link.
- A worktree cut before the run plan merged has no `--item`: link after the job joins, with `plan link ITEM --job ID`
  (the ID from the wrapper's first line, or `triforce job list`).

`job test` and `job build` take no `--item`; a suite's job is linked by hand when it matters (`merged`).

**ETAs.** An item's time left is the longest of its live jobs', else its estimate less the time since `started_ts`
(0, marked "over its estimate", once past), else its estimate when not started, else unknown. The time to X is the
long pole's sum. Shown as "≥ 9h20m, 3 items without an estimate" when any is unknown. These are **lower bounds**:
the pole assumes the queue runs every ready job at once, which its places don't; the text says "at the earliest".

## 4. Storage and concurrency

**SQLite, `plan.db` beside `queue.db`** (`jobqueue.queue_dir()`: `$TRIFORCE_QUEUE_DIR`, else
`$XDG_STATE_HOME/triforce`, else `~/.local/state/triforce`). Why:

- It is the queue's own answer to the same problem (many wrappers in many worktrees writing, the GUI reading,
  no daemon), proven on this machine since Nov 23, with its lessons in code: WAL, `BEGIN IMMEDIATE` decisions,
  the busy timeout and `jobqueue.begin`'s retries for a stalled disk (the Nov 30 fstrim). The plan reuses
  `jobqueue.begin`, `transaction` and `locked`; `begin` gains a `what` argument (default "the queue's database") so
  its locked notice names `plan.db` when that is the file.
- Transactions give the rules what they need: a check and its write are one decision (two agents starting the same
  item: the second is refused with who started it; two agents adding `A→B` and `B→A` at once: the second sees the
  first's edge and is refused for the cycle).
- Crash-safe: a command killed mid-write leaves its transaction rolled back.
- No new dependency: `sqlite3` is standard library, so the GUI (a PEP 723 script that imports `jobqueue`, `jobspeed`
  and `jobload` from its checkout) imports `runplan` the same way.

**A separate file, not tables in `queue.db`**: the queue's database is the machine's hottest lock (every waiting
wrapper decides once a second); plan writes and plan reads must never hold it, and a plan bug can't damage the
queue. The plan reads `queue.db` only inside reads the reader makes anyway (§3).

**Durability settings**: WAL; `synchronous=FULL`, not the queue's `NORMAL`. The queue writes every second and chose
not to wait on a stalled disk with the lock held; the plan writes a few times an hour by hand, every write is a
record someone relies on, and a command waiting out a stalled disk costs one agent a minute (the wrapper's link is a
subprocess it does not wait on before its turn, §3, so no job waits on it). `foreign_keys=ON`. The events table is
append-only by trigger.

**Reading is one snapshot**: `runplan.load` reads plans, phases, items, dependencies, gates and links inside one
deferred `BEGIN ... COMMIT`, so a writer's commit can't fall between two of its selects. It leaves the events out
(`history`, the detail pane and the export ask for them). The GUI opens `plan.db` read-only (`file:...?mode=ro`) and
never creates it.

**Schema version**: a `meta` row `schema` (1 to start). `connect` never changes the schema of an existing file: it
refuses a number other than its own ("plan.db is schema 2; this code knows 1: run main's `triforce plan`" when the
file is newer, "run `triforce plan migrate` (the lead, from main, after the merge that changed it)" when older).
Only `triforce plan migrate` changes it: added columns and tables, the number bumped, an event written. A branch
developing schema 2 tests in its own `$TRIFORCE_QUEUE_DIR` and can never upgrade the real file by running a stray
command.

**One code writes: main's.** Every write goes through main's CLI, `~/git/triforce/.venv/bin/triforce plan ...`, run
from any directory; the wrapper's link calls it too (§3). Agents read with it as well, so one `derive` is in use. It
is enforced: `plan new` on a fresh database records the writing code's checkout root in `meta` (`writer`), and every
later write is refused when the code running is from another root, with the exact command to run instead. A second
clone or a stray worktree can't pass it, and a test's database records the test's own tree, so tests need no
switch. Reads work from any checkout. The GUI is started from main.

**The same truth for everyone**: there is one database and one derivation (`runplan.derive`); the CLI's texts, its
`--json`, the GUI tab and the web view are all renderings of `derive`'s result. Nothing caches a derived state
across reads. The export renders the same record without the queue (below).

**Into git: `triforce plan export`.** It writes the plan into its version's document, between two marker lines:

```
<!-- run-plan 2.0.4.0: written by `triforce plan export`; edits inside are overwritten -->
...
<!-- run-plan 2.0.4.0 end -->
```

- **Deterministic**: the block is rendered from the stored record and the graph alone (`export_block(state)`):
  stored states, finished or not, planned or ready, the out-of-order mark. Nothing from the queue (no job status, no
  progress, no results-in or job-blocked state; jobs are listed by id and name) and no clock: the same record always
  exports the same bytes, and a job ending never makes the document stale. A note does not change the block either
  (notes are history; the export carries done notes and cancel reasons).
- **In place**: the block replaces its old one; the document's other text is untouched. The start marker is matched
  against the plan's current and former versions (a renamed plan rewrites its own block, with the new name, in
  place). Two plans of one version line in one document each have their own pair of markers. A document without the
  markers gets the block appended at its end (said so in the output); a document that does not exist is refused
  ("create docs/retrospectives/2.0.4.md first, or pass --create": `--create` writes it with a `# 2.0.4.0` title
  line).
- **Contents**: each phase in order with its gate and its items (state, owner, a hold and its reason, the done date,
  the done note or the cancel reason, links: branch, commit, jobs by id and name, documents), the dependencies, and
  "Changes to the plan": phases added, removed or moved, items cancelled or reopened, renames, each with who, when
  and why, from the events.
- **Who and where**: the lead exports, in the checkout where the document is edited (main, or the generation's
  integration branch), at every phase finished and at landing, and commits it (`--repo PATH`, default the git checkout
  of the current directory). `export --check` exits 1 when the block differs from what export would write; the
  merge checklist runs it only on the merges that carry an export (a phase finished, the landing), since any
  `start` or `done` since the last export changes the block. A merge conflict inside the markers is resolved by
  running export again, never by hand. `land`'s `retro` item is checked off only after the last export.

**Backup: `triforce plan backup`** writes a consistent copy of the whole database, history included
(`VACUUM INTO`), to `/backup/triforce/plan/plan-<yymmdd-HHMMSS>.db`, the archive `triforce-lead backup` writes the
store into. The lead runs it with every export, and the template's `backup` item names it. Restoring is copying a
file back while nothing writes; the export in git is the readable record, the backup the complete one.

## 5. The API

### The CLI: `triforce plan`

Dispatched in `triforce/cli.py` before anything needs the native module or torch (as `job` and `store` are). Every
command that writes takes `--agent A` (required: the actor in the history; the same name as `triforce job run
--agent`) and runs only from main's code (§4). `--plan VERSION` names the plan; without it, the one active plan is
used, and two active plans are an error listing them.

**ITEM is typed `57` or a key** (`teacher-ganon`), or `VERSION:57` / `VERSION:key` to name the plan with it. Texts
show `#57`, but an unquoted `#57` in a shell is a comment (`triforce plan start #57 --agent X` runs `triforce plan
start`), so every command this document, AGENTS.md and the GUI's copied text give uses the bare number. A quoted
`'#57'` is accepted. PHASE is a phase key.

Every command takes `--json`: a read prints its result, a write prints `{"ok": true, "item": 57, ...}` (the new id
of `add` among it); without `--json` a write's output starts with the id it touched (`#57 added to stage1 ...`).

Plans:

```
triforce plan new VERSION --agent A [--template default|none] [--doc PATH] [--title TEXT]
triforce plan list                                       # every plan, its status and counts
triforce plan rename OLD NEW --agent A [--doc PATH]      # e.g. 2.0.4.0 -> 2.1.0.0; the doc follows the new line
triforce plan close VERSION --as landed|abandoned --agent A
triforce plan reopen VERSION --agent A --reason TEXT
triforce plan migrate --agent A                          # the lead, from main, after a merge that changed the schema
triforce plan backup [--to DIR]                          # a full copy to /backup/triforce/plan/
```

Phases:

```
triforce plan phase add KEY --title TEXT (--on-phase P... | --on-item ITEM... | --no-gate) [--before P | --after P] --agent A
triforce plan phase edit KEY [--key NEW] [--title TEXT] [--desc TEXT] --agent A
triforce plan phase move KEY (--before P | --after P) --agent A
triforce plan phase gate KEY [--add-phase P...] [--add-item ITEM...] [--remove-phase P...] [--remove-item ITEM...] --agent A
triforce plan phase remove KEY [--move-items-to P] [--regate [--regate-to-phase P]] --agent A --reason TEXT
```

Items:

```
triforce plan add PHASE "title" --agent A [--key K] [--owner O] [--desc TEXT] [--estimate 3h] [--after ITEM...] [--closing] [--manual] [--anyway REASON]
triforce plan edit ITEM [--title] [--desc] [--key] [--owner O|--no-owner] [--estimate D|--no-estimate] [--closing|--not-closing] --agent A
triforce plan move ITEM --phase P [--before ITEM] --agent A
triforce plan start ITEM --agent A [--owner O] [--for OWNER] [--job ID | --unit UNIT] [--anyway REASON]
triforce plan stop ITEM --reason TEXT --agent A [--for OWNER] [--anyway REASON]     # back to todo: started by mistake, or put aside
triforce plan done ITEM --note TEXT --agent A [--for OWNER] [--unstarted] [--anyway REASON]
triforce plan cancel ITEM --reason TEXT --agent A [--for OWNER] [--release | --replace-with ITEM] [--anyway REASON]
triforce plan reopen-item ITEM --reason TEXT --agent A
triforce plan block ITEM --reason TEXT --agent A
triforce plan unblock ITEM --agent A [--note TEXT]
triforce plan depend ITEM --on ITEM... --agent A
triforce plan undepend ITEM --on ITEM... --agent A --reason TEXT
triforce plan link ITEM (--job ID | --unit UNIT | --branch B | --commit C | --doc PATH)... [--answers JOB...] [--manual] --agent A
triforce plan unlink ITEM (--job ID | --branch B | ...) --agent A --reason TEXT
triforce plan ack ITEM --job ID --note TEXT --agent A
triforce plan note (ITEM | --phase P | --on-plan) TEXT --agent A      # exactly one target
triforce plan check-link ITEM --agent A [--answers JOB...]            # what `triforce job run --item` asks first
triforce plan settle --agent A [--job ID]                             # stores the items their jobs checked off (§3)
```

Reading (texts for agents; ASCII bars are allowed here, as in `triforce job list`):

```
triforce plan show [--all]          # phases in order with counts, then NOW: running, in progress with no job, queued,
                                    # ready, blocked (on what), results in; ▶ a job runs, ◷ queued, ▷ no job
triforce plan ready                 # what can start now, by phase
triforce plan blockers ITEM | --phase P     # what blocks it, as a tree, with the frontier
triforce plan path ITEM | --phase P         # the long pole, its time, its head and the last leg
triforce plan mine --agent A        # my items: in progress, blocked, results in, out of order, ready and owned by me
triforce plan who                   # every agent: what it is doing; unplanned running jobs
triforce plan item ITEM             # one item in full: fields, links with live jobs, blockers, dependents, history
triforce plan history [--since 24h] [--item ITEM] [--agent A]
triforce plan export [--check] [--repo PATH] [--create]
```

What `blockers` prints for the owner's example (Dec 9, data still being made):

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

And `path --phase ppo` two days later, thirteen teachers shipped:

```
$ triforce plan path --phase ppo
before phase ppo: 11 items left, at the earliest 13h10m (3 items without an estimate)
the long pole: #57 Teacher: ganon ▶ 4h10m → #70 Read: ganon ○ 1h → #74 Store team gen4-teachers ○ → #75 Team chains ○ 2h
  → #80 Recording ○ 2h → #81 Copy ○ 1h → #83 Correction ○ 3h → #86 Review package ○ → #87 Owner watched ○ → #88 Arms decided ○
the head: #57 Teacher: ganon (GanonScout), in progress, job #5530 41% · ~4h10m left
the last leg: phase stage1, 13 of 14 done: #57 Teacher: ganon is the last
```

### Hard to misuse

A refusal exits **2** with `triforce plan: error: <what> (<how to do it>)`, changes nothing and writes no event.
Exit **3** ("already so") is only for the caller repeating **its own** change exactly: the same `--agent`, and the
same text where the command takes one (a `start` by the agent that started it, a `depend` already there, a `done`
with the note already recorded). Anything else that finds the change made is exit 2 naming who made it ("#57 was
started by GanonScout at Dec 9 10:12, not by you"; "#57 is done with another note: add yours with `note`"). So an
agent retrying a command whose output it lost can tell "mine went through" from "refused", and two agents can never
both think they own one item. Success exits 0 and prints what changed (`#57 started by GanonScout; owner
GanonScout; job #5501 linked`). There is no silent no-op: `start 57 --job J` on an item the caller already started
exits 3 *and* says the job was not linked, with the `link` command to run.

What each command does in each stored state (anything not listed is refused, exit 2, with what to run instead;
"exit 3" is under the rule above):

| command | todo | doing | done | cancelled |
|---|---|---|---|---|
| `start` | → doing; refused while held (unblock first) or while a prerequisite is unfinished (`--anyway`) | exit 3 (the starter) or 2 | reopen first | reopen first |
| `stop` | — | → todo; `started_ts` cleared; links kept as history; unanswered failures answered (said so); refused with a queued or running job (`--anyway`) | — | — |
| `done` | start first, or `done --unstarted` (a checklist item with no work to watch: `bump`, `owner-watched`; one start and one done event) | → done; refused while held, with a queued or running job, or with an unfinished prerequisite (`--anyway`) | exit 3 or 2 | — |
| `cancel` | → cancelled | → cancelled; refused with a queued or running job (`--anyway`: the job is not stopped; stop it yourself) | reopen first | exit 3 or 2 |
| `reopen-item` | — | `stop` instead | → todo; `ended_ts` cleared; unanswered failures answered; prints the done items that rested on the old result ("#70 Read: ganon was done on the earlier result: reopen it if it must be redone") | → todo |
| `block` | hold set | hold set | — | — |
| `unblock` | hold cleared | hold cleared | — | — |
| `link --job/--unit` | start first (`start --job`) | linked | — | — |
| `link --branch/--commit/--doc` | linked | linked | linked | — |
| `unlink` | removed (`removed_ts`) | removed; a job link's failure is answered by the unlink, said so | removed | — |
| `ack` | answers (a failure of an earlier round) | answers a failed or vanished job | answers | answers |
| `depend`, `edit`, `move`, `note` | yes | yes (`depend` on an unfinished item marks it out of order; the reach is printed) | yes (the same) | `note` only |

`block` on an item the caller already held with the same reason is exit 3; with another reason, or another agent's
hold, exit 2 naming it. `unblock` without a hold is exit 2.

- **Ownership**: `done`, `cancel`, `stop` and `start` of an item owned by another agent are refused unless `--for
  OWNER` names its current owner: a check against a mistyped id that sets no mark (the lead's cancels use it; it is
  not `--anyway`, which is for overriding order). `start --owner O` hands an item over; the current owner, or anyone
  with `--for` the current owner, may do it, and the event records both names.
- **Names**: an unknown item, phase or plan is refused with the closest matches (`difflib`); a renamed plan's old
  name is refused with its new name and when it changed. An agent name is matched case-insensitively against the
  plan's owners and actors and the queue's agents: `mine --agent stage90` says "no items for stage90; did you mean
  Stage90?" instead of printing nothing, and a write with a near miss of a known name says so (the write goes
  through: a new agent is a new name). Keys and titles are checked (patterns above); a key may not be all digits.
- **Dependencies**: no self-dependency, no duplicate (exit 3), none across plans, none on a cancelled item, no cycle
  (printed). `cancel` of an item others depend on (or a phase is gated on) is refused, listing them, unless
  `--release` (those dependencies and gate entries are removed: nothing waits for it any more; each removal is an
  event) or `--replace-with ITEM` (they wait for that item instead; cycle-checked). A dependency never points at a
  cancelled item, so "a cancelled dependency" can't silently unblock or silently block anything.
- **Phases**: `phase add` requires its gate to be stated (`--on-phase`, `--on-item` or `--no-gate`): an implicit
  "after the previous phase" would be a gate nobody chose. `phase remove` refuses a phase with items unless
  `--move-items-to P`, and a phase other phases are gated on unless `--regate`: each such gate is replaced by the
  removed phase's own gate entries **and** by each item it held (as item gates, or by phase P when `--regate-to-phase`
  is given), so whatever waited for that work still does. Both are cycle-checked, printed and recorded.
- **Links**: a job id must exist in the queue when linked; a job link needs the item in progress (`start --job` does
  both in one step), other links don't; a job already linked to another item is allowed (one batch can serve two
  items) and the output names the other item.
- **Closed plans** refuse writes. A rename onto a name another plan holds or held is refused; a plan may go back to
  one of its own former names.
- **The record**: `--agent` is required on every write; every override's reason is in the history and on the card.

### The Python API: `triforce.runplan`

Module functions over a connection, as `jobqueue` is (no classes holding state across transactions):

```python
from triforce import runplan as rp

con = rp.connect()                                     # plan.db in jobqueue.queue_dir(); schema checked, never migrated
plan = rp.plan_id(con, '2.0.4.0')                      # PlanError on unknown/renamed/ambiguous; None: the one active plan
item = rp.add_item(con, plan, 'stage1', 'Teacher: ganon', agent='Lead', key='teacher-ganon', after=['ganon-fixes'])
rp.start(con, item, agent='GanonScout', job=5501)
rp.done(con, item, agent='GanonScout', note='ships gen4-ganon/s1 it733; P11 299/300')

state = rp.load(con, plan)                             # the record in one read transaction; no events
jobs = rp.read_linked_jobs(state, patience=10.0)       # the CLI's queue read; the GUI passes the rows of its own read
view = rp.derive(state, jobs, now)                     # every derived state, the graph, the marks, the ETAs
view.blockers(item) ; view.blockers(phase='ppo') ; view.long_pole(phase='ppo') ; view.ready() ; view.who()
rp.snapshot(view, rp.recent_events(con, plan))         # the JSON-safe dict the GUI tab and the web view draw
rp.export_block(state, rp.events(con, plan))          # the Markdown block export writes: no queue, no clock
```

Every write function opens its own `transaction`, validates, writes, appends its events, and raises `rp.PlanError`
(a `ValueError`; `rp.AlreadySo` for exit 3) with the same message the CLI prints. `derive` and everything after it
are pure functions of their inputs (the tests feed them made-up records and queue rows); an inconsistent record gives
a view that says so, never an exception.

### The snapshot (what the GUI tab and the web view draw)

The GUI and the web view draw one JSON-safe dict, the **document**, and nothing else of the plan (they never call
`derive`'s queries themselves). Built in the scan's order (§3), all in `triforce.runplan`:

```python
con = rp.open_readonly()                  # plan.db read-only; raises rp.Unavailable(message): no plan.db yet,
                                          # a schema this code doesn't know ("restart the training GUI from main")
states = rp.load_shown(con, versions=())  # every active plan, plus the closed ones named (the picker's choice)
ids = rp.linked_job_ids(states)           # set[int]: the job ids the plans link, removed links included
rows = rp.read_linked_rows(qcon, ids)     # inside the scan's own queue transaction: {id: row of read_jobs} of the
                                          # linked ids and of every running job (for "unplanned");
                                          # None when the queue could not be read this scan
doc = rp.document(con, states, rows, now) # the dict below
doc = rp.error_document(message, now)     # the same shape for rp.Unavailable: 'error' set, 'plans' empty
```

`rp.snapshot(view, events)` is one plan's dict (`PLAN` below); `document` wraps them. Conventions: times are epoch
seconds (float), durations seconds (float) beside a `*_text` the CLI prints; ids are ints; a node of the graph is a
**ref**: `{"item": 57}`, `{"phase": "ppo", "node": "start"}` or `{"phase": "ppo", "node": "end"}`. Every list is in
the plan's order (phases by position, items by phase then position) unless said otherwise. Texts are plain (the GUI
draws icons from the state names, never from the texts).

```
DOCUMENT = {"format": 1, "now": float, "error": str | None,
            "plans": [PLAN, ...],                     # active first, by version; then the closed ones asked for
            "others": [{"id", "version", "status", "title"}, ...]}   # plans not in "plans" (the picker's rest)
PLAN = {"plan": {"id", "version", "title", "doc", "status", "created_ts", "created_by"},
        "now": float,
        "queue": "ok" | "unreadable",                 # unreadable: every job's "status" is "unreadable"
        "inconsistent": str | None,                   # derive's message; then the lists below may be empty
        "counts": COUNTS,                             # every item of the plan by shown state
        "looks": LOOKS,                               # every item of the plan by look (what the bars and icons draw)
        "default_target": str | None,                 # the earliest phase that is waiting (the target line's default)
        "phases": [PHASE, ...],
        "items": [ITEM, ...],
        "now_strip": {"running": [int], "ready": [int], "blocked": [int], "results_in": [int]},
                                                      # item ids; running = every item shown in progress, by look:
                                                      # a job running first, then no job, then queued
        "unplanned": [JOB_ROW_SUMMARY, ...],          # running jobs-lane jobs linked to no item of an active plan
        "who": [{"agent": str, "items": [int], "unplanned": [int]}, ...]}   # by agent name
COUNTS = {"planned": int, "ready": int, "in_progress": int, "blocked": int, "done": int, "cancelled": int}
LOOKS = COUNTS but "in_progress" split: {"in_progress": int (a job running, or the queue unreadable),
                                        "queued": int (its live jobs all queued), "no_job": int (none live), ...}
PHASE = {"key", "title", "description", "position": int,
         "state": "empty" | "dropped" | "done" | "done_rests" | "active" | "open" | "waiting",
         "rests_on": int | None,                      # the root item, for "done_rests"
         "gate": [{"ref": REF, "finished": bool, "backwards": bool}],   # backwards: a phase placed after it
         "gate_met": bool, "gate_text": str,          # "waiting on data, #21 Every change merged" / "gate not met" / ""
         "items": [int],                              # its items in order, cancelled ones included
         "closing": int | None,                       # its closing item
         "counts": COUNTS, "looks": LOOKS,
         "target": TARGET}                            # the answers for "Before [this phase]": its start node
TARGET = {"left": int,                                # unfinished items it waits for (transitively)
          "blockers": TREE,                           # root: the phase's start node
          "frontier": [REF],                          # can be worked on now to unblock it
          "long_pole": {"refs": [REF], "seconds": float, "unknown": int, "text": str},
                                                      # refs: items (and an empty phase) first to last
          "eta_text": str,                            # "at the earliest 13h10m (3 items without an estimate)"; "" when left is 0
          "head": REF | None, "head_text": str,
          "last_leg": {"phase": str, "item": int | None, "done": int, "total": int, "left": int, "text": str} | None}
TREE = {"ref": REF, "state": str, "text": str,        # state: an item's shown state, or a phase's
        "repeat": bool,                               # "see #44 above": no children repeated
        "children": [TREE, ...]}                      # unfinished prerequisites only (pruned at finished nodes)
ITEM = {"id": int, "key": str | None, "title", "description", "phase": str, "position": int,
        "owner": str | None, "stored": "todo" | "doing" | "done" | "cancelled",
        "state": "planned" | "ready" | "in_progress" | "blocked" | "done" | "cancelled",
        "look": the state, or for "in_progress": "in_progress" (a current job running, or the queue unreadable)
                | "queued" (its current live jobs all queued) | "no_job" (none queued or running),
        "finished": bool, "closing": bool,
        "manual": bool,                               # --manual: never checked off by its jobs; "results_in" instead
        "auto_done": bool,                            # shown done because its jobs completed, not stored yet (settle)
        "hold": {"reason", "by", "ts"} | None,
        "blocked_text": str | None,                   # the hold's reason, or the job's failure, for a blocked item
        "marks": [{"mark": "results_in" | "out_of_order" | "rests_on" | "anyway", "text": str, "root": int | None}],
        "estimate": float | None, "time_left": float | None, "time_left_text": str, "over_estimate": bool,
        "created_ts", "created_by", "started_ts", "ended_ts",
        "done_note": str | None, "cancel_reason": str | None, "anyway": str | None,
        "waits_for": [{"ref": REF, "finished": bool, "why": "depends" | "phase" | "closing"}],
        "needed_by": [{"ref": REF, "why": "depends" | "gate" | "phase" | "closing"}],
        "jobs": [JOB, ...], "links": [{"kind": "branch" | "commit" | "doc", "value": str, "ts", "by"}],
        "blockers": TREE, "frontier": [REF],
        "events": [EVENT, ...]}                       # its last ten, oldest first
JOB = {"job": int, "name": str, "linked_ts": float, "linked_by": str,
       "current": bool,                               # linked since the item's current start (counts for its marks)
       "answered": bool, "removed": bool,
       "status": "queued" | "running" | "completed" | "failed" | "interrupted" | "timeout" | "dead"
                 | "vanished" | "replaced" | "unreadable",
       "row": dict | None,                            # the queue's row as jobqueue.read_jobs gives it (job_view's input)
       "tags": str | None,                            # jobqueue.tags
       "time_left": float | None, "time_left_text": str, "once_it_starts": bool,
       "overrun": bool, "slow": str | None,           # the row's speed_mark
       "failure": str | None}                         # "job #5501 failed, exit 1, 2h10m in" / "... is another job now (...)"
JOB_ROW_SUMMARY = {"job": int, "name": str, "agent": str, "status": str, "admitted_ts": float | None}
EVENT = {"id": int, "ts": float, "actor": str, "action": str, "phase": str | None, "item": int | None,
         "detail": dict, "text": str}                 # text: "Lead added #4 to stage1"
```

An example: two phases, four items (`now` 1765300000; #1 running a job 20 minutes in with 40 left; #3 held; #4
waits on #3 and on `data`). Lists cut short with `...` are filled the same way in the real dict.

```json
{"format": 1, "now": 1765300000.0, "error": null, "others": [],
 "plans": [{
  "plan": {"id": 1, "version": "2.0.4.0", "title": "2.0.4.0", "doc": "docs/retrospectives/2.0.4.md",
           "status": "active", "created_ts": 1765200000.0, "created_by": "Lead"},
  "now": 1765300000.0, "queue": "ok", "inconsistent": null,
  "counts": {"planned": 1, "ready": 0, "in_progress": 1, "blocked": 1, "done": 1, "cancelled": 0},
  "looks": {"planned": 1, "ready": 0, "in_progress": 1, "queued": 0, "no_job": 0, "blocked": 1, "done": 1,
            "cancelled": 0},
  "default_target": "stage1",
  "phases": [
   {"key": "data", "title": "Data", "description": "", "position": 1, "state": "active", "rests_on": null,
    "gate": [], "gate_met": true, "gate_text": "", "items": [1, 2], "closing": null,
    "counts": {"planned": 0, "ready": 0, "in_progress": 1, "blocked": 0, "done": 1, "cancelled": 0},
    "looks": {"planned": 0, "ready": 0, "in_progress": 1, "queued": 0, "no_job": 0, "blocked": 0, "done": 1,
              "cancelled": 0},
    "target": {"left": 0, "blockers": {"ref": {"phase": "data", "node": "start"}, "state": "open",
               "text": "phase data can start", "repeat": false, "children": []},
               "frontier": [], "long_pole": {"refs": [], "seconds": 0.0, "unknown": 0, "text": ""},
               "eta_text": "", "head": null, "head_text": "", "last_leg": null}},
   {"key": "stage1", "title": "Stage 1", "description": "", "position": 2, "state": "waiting", "rests_on": null,
    "gate": [{"ref": {"phase": "data", "node": "end"}, "finished": false, "backwards": false}],
    "gate_met": false, "gate_text": "waiting on data", "items": [3, 4], "closing": null,
    "counts": {"planned": 1, "ready": 0, "in_progress": 0, "blocked": 1, "done": 0, "cancelled": 0},
    "looks": {"planned": 1, "ready": 0, "in_progress": 0, "queued": 0, "no_job": 0, "blocked": 1, "done": 0,
              "cancelled": 0},
    "target": {
     "left": 1,
     "blockers": {"ref": {"phase": "stage1", "node": "start"}, "state": "waiting",
                  "text": "phase stage1 starts after phase data (1 of 2 items left)", "repeat": false,
                  "children": [{"ref": {"phase": "data", "node": "end"}, "state": "active",
                                "text": "phase data (1 of 2 items left)", "repeat": false,
                                "children": [{"ref": {"item": 1}, "state": "in_progress",
                                              "text": "#1 Tracks rebuilt and pinned (Stage90) IN PROGRESS · job #5501 running 60% · ~40m left",
                                              "repeat": false, "children": []}]}]},
     "frontier": [{"item": 1}],
     "long_pole": {"refs": [{"item": 1}], "seconds": 2400.0, "unknown": 0,
                   "text": "#1 Tracks rebuilt and pinned ▶ 40m"},
     "eta_text": "at the earliest 40m",
     "head": {"item": 1}, "head_text": "#1 Tracks rebuilt and pinned (Stage90), in progress, job #5501 60% · ~40m left",
     "last_leg": {"phase": "data", "item": 1, "done": 1, "total": 2, "left": 1,
                  "text": "phase data, 1 of 2 done: #1 Tracks rebuilt and pinned is the last"}}}],
  "items": [
   {"id": 1, "key": "tracks", "title": "Tracks rebuilt and pinned", "description": "", "phase": "data",
    "position": 1, "owner": "Stage90", "stored": "doing", "state": "in_progress", "look": "in_progress",
    "finished": false,
    "closing": false, "hold": null, "blocked_text": null, "marks": [],
    "estimate": 3600.0, "time_left": 2400.0, "time_left_text": "~40m", "over_estimate": false,
    "created_ts": 1765200100.0, "created_by": "Lead", "started_ts": 1765298800.0, "ended_ts": null,
    "done_note": null, "cancel_reason": null, "anyway": null,
    "waits_for": [{"ref": {"phase": "data", "node": "start"}, "finished": true, "why": "phase"}],
    "needed_by": [{"ref": {"phase": "data", "node": "end"}, "why": "phase"}],
    "jobs": [{"job": 5501, "name": "Stage90-tracks-all", "linked_ts": 1765298810.0, "linked_by": "Stage90",
              "current": true, "answered": false, "removed": false, "status": "running",
              "row": {"id": 5501, "status": "running", "progress": {"train": {"done": 150, "total": 250, "unit": "steps", "rate": 0.0416667}}, "...": "..."},
              "tags": "RUNNING regular 20m of ~1h00m", "time_left": 2400.0, "time_left_text": "~40m",
              "once_it_starts": false, "overrun": false, "slow": null, "failure": null}],
    "links": [{"kind": "branch", "value": "tracks-2.0.4", "ts": 1765298700.0, "by": "Stage90"}],
    "blockers": {"ref": {"item": 1}, "state": "in_progress", "text": "#1 Tracks rebuilt and pinned (data, Stage90) is IN PROGRESS",
                 "repeat": false, "children": []},
    "frontier": [],
    "events": [{"id": 7, "ts": 1765298800.0, "actor": "Stage90", "action": "start", "phase": "data", "item": 1,
                "detail": {"job": 5501}, "text": "Stage90 started #1; job #5501 linked"}]},
   {"id": 2, "key": "walk", "title": "States re-walked", "phase": "data", "position": 2, "stored": "done",
    "state": "done", "finished": true, "done_note": "audit clean", "...": "..."},
   {"id": 3, "key": "ganon-fixes", "title": "Ganon's fixes built", "phase": "stage1", "position": 1,
    "owner": "GanonScout", "stored": "todo", "state": "blocked", "finished": false,
    "hold": {"reason": "the owner's ruling on the boomerang", "by": "GanonScout", "ts": 1765290000.0},
    "blocked_text": "the owner's ruling on the boomerang", "marks": [], "...": "..."},
   {"id": 4, "key": "teacher-ganon", "title": "Teacher: ganon", "phase": "stage1", "position": 2,
    "owner": "GanonScout", "stored": "todo", "state": "planned", "finished": false, "estimate": 21600.0,
    "time_left": 21600.0, "time_left_text": "6h",
    "waits_for": [{"ref": {"item": 3}, "finished": false, "why": "depends"},
                  {"ref": {"phase": "stage1", "node": "start"}, "finished": false, "why": "phase"}],
    "blockers": {"ref": {"item": 4}, "state": "planned",
                 "text": "#4 Teacher: ganon (stage1, GanonScout) is PLANNED: 2 items ahead of it", "repeat": false,
                 "children": [
                  {"ref": {"item": 3}, "state": "blocked", "text": "#3 Ganon's fixes built (GanonScout) BLOCKED: the owner's ruling on the boomerang",
                   "repeat": false, "children": [{"ref": {"phase": "stage1", "node": "start"}, "state": "waiting",
                                                  "text": "phase stage1 starts after phase data (1 of 2 items left)", "repeat": false,
                                                  "children": ["... #1, as in the phase's target ..."]}]},
                  {"ref": {"phase": "stage1", "node": "start"}, "state": "waiting", "text": "phase stage1: see above",
                   "repeat": true, "children": []}]},
    "frontier": [{"item": 1}], "...": "..."}],
  "now_strip": {"running": [1], "ready": [], "blocked": [3], "results_in": []},
  "unplanned": [{"job": 5510, "name": "Foo-x-y", "agent": "Foo", "status": "running", "admitted_ts": 1765299280.0}],
  "who": [{"agent": "Foo", "items": [], "unplanned": [5510]},
          {"agent": "GanonScout", "items": [3], "unplanned": []},
          {"agent": "Stage90", "items": [1], "unplanned": []}]}]}
```

`who` lists in-progress and blocked items by owner (§2). The blockers' `text` is what `triforce plan blockers` prints
on that line, without the icon and indent; the CLI and the GUI's detail pane render the same `TREE`.

### The AGENTS.md section (text to paste)

> - **The run plan: every retrain's work, phase by phase, and you keep it current** (the owner, Dec 8: "I should be
>   able to tab over to that page and see 'here's what we are doing before the ppo phase can begin'";
>   `docs/run-plan.md`). Each version's plan (phases in order, work items, owners, dependencies, the queue jobs doing
>   the work) is in `plan.db` beside `queue.db`; the training GUI's **Run plan** tab and the web view draw it, and
>   `triforce plan export` writes it into the version's retrospective document. Write with **main's** CLI from
>   anywhere, `~/git/triforce/.venv/bin/triforce plan ...` (a worktree's refuses to write), always with `--agent
>   NAME` (your name, as for `triforce job`). Type an item as its number or key, never `#57` (the shell drops it).
>   Read `triforce plan mine --agent NAME` when you start and `triforce plan show` for where the retrain stands.
>   **Your duties:** `start ITEM` before you work on it; link every queue job of it (`triforce job run --item ITEM
>   ...`, or `triforce plan link ITEM --job ID`); `note ITEM "..."` for what the lead should know (a finding, a
>   changed plan, a number); `depend ITEM --on OTHER` when your work needs another item (another agent's fix too);
>   `block ITEM --reason` the moment you wait on something outside the plan (the owner's ruling) and `unblock` when it
>   clears; a job of yours that failed shows your item blocked until you answer it: `ack ITEM --job N --note "what
>   you did"`, or link its relaunch with `--answers N`; an item whose linked jobs all complete (exit 0) checks
>   itself off; `done ITEM --note "what came of it"` for work without a job, and for an item marked `--manual`
>   (`add ... --manual` or `link ... --manual`: its result must be read first) once you have read it; `add PHASE
>   "title" --after ITEM` for work you discover; `stop ITEM --reason` for work you put aside. Exit 2 is a refusal
>   that says what to run instead; exit 3 means your own identical change was already made (someone else's is exit
>   2, naming them). Never use `--anyway` without the reason in it; act on another agent's item only on the lead's
>   word, with `--for OWNER`.
>   The lead owns the phases (add, move, gate, remove), cancels items, exports and backs up at every phase finished
>   and at landing, and runs `triforce plan migrate` after a merge that changes its schema.

### The brief snippet (the lead pastes into every agent brief)

> **Run plan.** Your items in plan VERSION: 57 "title" (and any others the lead names). Use main's CLI, typing items
> as numbers or keys (never `#57`): `~/git/triforce/.venv/bin/triforce plan start 57 --agent YOURNAME`. Link each
> queue job: `triforce job run --item 57 ...` (or `triforce plan link 57 --job ID --agent YOURNAME`). As you go:
> `note`, `depend` on what you need, `block --reason` when waiting on something outside the plan, `ack` (or relaunch
> with `--answers N`) a failed job. An item checks itself off when its linked jobs complete; check off by hand what
> has no job, and `--manual` items after you have read the result: `triforce plan done 57 --note "what came of it"
> --agent YOURNAME`. New work you find: `triforce plan add PHASE "title" --after 57 --agent YOURNAME`, and tell
> the lead.

## 6. The GUI tab and the web view

### Where

The window today is one view: the folder picker, the queues' line, the jobs on the left and the selected run's
details (Charts, Eval, Rooms, Log, Events) on the right; the machine's load is in its status bar. The plan needs the
whole width, so the window gets **two top-level tabs under its header row: "Jobs"** (everything there today,
unchanged) **and "Run plan"**. (Since Dec 18 the window has no header row: the owner's "the whole top bar can be
removed", with its brand, Skip startup, the folder picker, Clear finished and Open…; it opens on these two tabs.)
The tab is filled only while shown (`_when_shown`'s pattern), on the window's 2-second scan, from the queue rows that
scan already read (§3) and one
`load` of `plan.db` (read-only): a plan of a hundred items derives in a few milliseconds.

Its **empty and error states** are drawn, never raised (the GUI runs for days): no `plan.db` yet ("no run plan yet:
`triforce plan new VERSION`"), no active plan (the closed ones in the picker), a schema newer than the running GUI
("plan.db is schema 2: restart the training GUI from main"), an inconsistent record (`derive`'s message), a queue
that could not be read this scan (the job parts greyed, "queue unreadable", the rest drawn from the plan).

### What it shows

```
┌ ▲ Triforce  training monitor ──────────────────────────────────────────────────────────────────────┐
│ [ Jobs ]  [ Run plan ]                                                                             │
├────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 2.0.4.0 ▾   active · 68 items   ████████████▒▒▒▒●●●●○○○○○○○○○○○○○○○○■■  12 done · 3 ▶ · 5 ● · 46 ○ · 2 ■│
│ BEFORE [ PPO ▾ ]  51 items · at the earliest ≥ 20h (31 without an estimate)                          │
│   head: ■ #44 Ganon's fixes (GanonScout) · last leg: not yet, 4 left in Build                       │
├─ NOW ──────────────────────────────────────────────────────────────────────────────────────────────┤
│ ▶ RUNNING                     │ ● READY                     │ ■ BLOCKED                  │ ✓? RESULTS IN│
│ ┌#61 Tracks rebuilt ───────┐  │ #63 Heart values  (—)        │ #44 Ganon's fixes          │ #58 Teacher: │
│ │ Stage90 · job #5501       │  │ #64 Reset rule table (—)     │  the owner's ruling on the │  walkers     │
│ │ [██████████▒▒▒▒▒▒] ~40m   │  │ #12 Scope frozen (Lead)      │  boomerang · since Dec 9   │  job #5490 ✓ │
│ └───────────────────────────┘  │                              │ #66 Demos · job #5497      │              │
│ ┌#59 Ganon scout run ───────┐  │                              │  failed exit 1 · 2h10m     │              │
│ │ GanonScout · job #5503    │  │                              │                            │              │
│ │ [████▒▒▒▒▒▒▒▒▒▒▒▒] SLOW   │  │                              │                            │              │
│ └───────────────────────────┘  │                              │                            │              │
│ not in the plan: job #5510 Foo-x-y (running 12m)                                                    │
├─ PHASES ───────────────────────────────────────────────────────── (scrolls both ways; done folded) ─┤
│ 1 ✓ 2 Build          3 Data            4 Stage 1          5 Reads    6 Stage 2  … 11 Retro          │
│ ▕█▏ [████▒▒■○]       [█▒▒●●○○○○]       [○○○○○○○○○○○○○○]   [○○○○○○]   [○○○○]        [○○]             │
│     7/11 ▶1 ■1       1/9 ▶1 ●2 ■1     waiting on Data,   waiting     waiting     waiting           │
│                                        #21 merged                                                  │
│     ┌──────────┐     ┌──────────┐ ─┐   ┌──────────┐ ★                                              │
│     │✓ #20 ... │     │▶ #61 Trk ├──┼──▶│○ #57 Tea │━━━━━━━━━━▶ ○ #70 Read: ganon ━━▶ …            │
│     └──────────┘     └──────────┘  │   │  ganon   │                                               │
│     ┌──────────┐     ┌──────────┐  │   └──────────┘                                               │
│     │■ #44 Gan ├━━━━━━━━━━━━━━━━━━━┘   ┌──────────┐                                               │
│     │  fixes   │     │● #63 Hea │      │○ #58 Tea │                                               │
│     └──────────┘     └──────────┘      │  walkers │                                               │
├─ #57 Teacher: ganon ───────────────────────────────────────────────────────────────────────────────┤
│ planned · owner GanonScout · stage1 · estimate 6h · key teacher-ganon                              │
│ waits for: ▶ #61 Tracks rebuilt (job #5501 ~40m) · ○ #62 Preflight card · ○ #21 merged ← ■ #44     │
│ needed by: #70 Read: ganon → … → phase ppo                                                         │
│ links: branch ganon-teacher · doc ~/zelda/research/ganon.md                                        │
│ history: Dec 9 10:02 Lead added · Dec 9 10:05 Lead: depends on #44 · Dec 9 11:40 GanonScout: note …│
└────────────────────────────────────────────────────────────────────────────────────────────────────┘
  status bar: CPU 61% · GPU 98% · load 14.2 (as today)
```

- **The plan line**: the plan picker (active plans first), and one segmented bar of every item by state.
- **The target line**: "Before [PHASE ▾]": the phase whose blockers the board highlights (default: the earliest
  phase that is waiting), with its count of items ahead, its earliest time, **the head** of its long pole (what must
  move now, its owner and state) and **the last leg** once a join on the pole is down to one ("last leg: stage1 13
  of 14 done, #57 Teacher: ganon"). Picking a phase is view state only (kept for the session); picking it scrolls the
  board to its column.
- **The NOW strip**, four columns: in progress (under its head, how many run a job, have none, wait in the queue,
  each by its icon; then one compact card per in-progress item, those running a job first and the queued ones last:
  its title and owner over a `CounterBar` for each of its live jobs' counters, drawn as the queue's cards draw them
  from the same `job_view` data, with their rate and time left; SLOW and OVERRUN marked; job ids in the tooltip and
  the detail pane; a queued item says which job waits; an in-progress item with no live job says "in progress
  since"), ready, blocked (with the hold reason or the job's failure), results in. Under the strip, muted, and only
  while a plan is active: the running jobs of the jobs lane linked to no item ("not in the plan").
- **The phase board**: one column a phase, in order, scrolled both ways (fourteen teachers and fourteen reads don't
  fit 920 pixels). A done or dropped phase folds to its head (click to unfold); on opening, the board scrolls to the
  first phase that is not done. Each column's head: number, title, a state icon, a **segmented bar of its items by
  state** (a widget: one segment per item, coloured and shaped by state), its counts and, when waiting, on what
  ("waiting on Data, #21 merged"). Below it, the item cards in their order: state icon, `#id`, title (two lines,
  elided), owner, marks, and for a live job a thin progress bar in the card's bottom row, before its time left.
  Cancelled items fold into one "2 cancelled" line per column (click to unfold).
- **Arrows**: drawn for the selected card (what it waits for, what waits for it) and for the long pole to the
  target phase; gates are drawn between column heads. Not every dependency at once: 60 items' worth of lines is
  noise. The long pole is drawn as thick lines with the cards on it framed twice and starred (★); the blocked chain
  from the selection to a blocked item is drawn dashed in the "bad" colour. An arrow from a phase's start into one of
  its own items is not drawn: the column already says it. The edges come from one function,
  `runplan_board.connections`, for the window and the page alike.
- **The detail pane** (the selected card), at the board's right (as the Jobs tab's details are at its list's right),
  shown only while a card is selected (a click on the board's background clears the selection and hides it; the
  board then takes the whole width): every field, its marks with their reasons, whether its jobs checked it off
  (`auto_done`) or it opted out (`manual`), what it waits for, its blockers (the tree of `blockers`), its jobs (each
  one's state and failure, and for a live one its counters drawn with `CounterBar`), what needs it, its other links,
  and its recent history, newest last. Placed below the board, as first drawn, it left the board two rows of cards
  at the window's 920 pixels.
- The board is one custom-painted widget (`QPainter`, as `ChainCard` and `LineChart` are), laid out by a pure
  function (`triforce/runplan_board.py`, standard library only: `board_layout(plan, width)` → rectangles and
  connector paths) that the tests check without a screen. The same module holds the icon and colour table below
  (`STATES`, `MARKS`, `PHASES`), which the window and the page both draw from.

### Colour and shape (the owner is colourblind)

Never red against green: there is no green anywhere. The states keep the window's existing meanings (blue good, red
bad, purple between, gold for what is moving, as `STATUS['running']` is `C.accent` for a running job), and each state
also has its own icon, so no state is told by colour alone:

| look | icon | colour |
|---|---|---|
| done | ✓ | `C.ok` blue, solid |
| in progress, a job running | ▶ (animated, as a running job's icon) | `C.accent` gold, moving hatch (`paint_fill`'s running style) |
| in progress, queued: its live jobs all wait in the queue (by `--after` or for a place) | ◷ (a still ring with a clock's hands) | `C.accent` gold outline |
| in progress, no job running: none queued or running (worked by hand, between jobs, results in) | ▷ (a faint still ring round a hollow triangle) | `C.accent` gold, solid, still |
| ready | ● | `C.warn` purple outline |
| planned | ○ | `C.idle` grey |
| blocked | ■ | `C.bad` red, solid |
| cancelled | ✕ | `C.faint`, hatched |
| results in (mark) | ✓? | `C.warn` purple badge |
| out of order (mark) | ↯ | `C.warn` purple outline badge, the unfinished prerequisite in the tooltip |
| anyway (mark) | ! | `C.text` outline badge, its reason in the tooltip |
| rests on (mark) | ↯ | `C.muted` outline badge (the quieter out of order) |

An item's icon is its **look** (`runplan.LOOKS`, the snapshot's `look`): its state, but an item in progress split by
its current jobs, so a plan of forty queued trainings doesn't look like forty running ones (the owner, Dec 20). Only
a running job turns. While the queue can't be read, an item in progress keeps ▶. The bars and counts split the same
way (`looks`); `state` and `counts` keep the six states.

A phase's head uses the same shapes: done ✓ blue, active ▶ gold, open ● purple, waiting ○ grey, dropped ✕ hatched,
done-rests-on ↯ purple, empty ∅ purple with its "no items yet" in the bad colour (an empty phase blocks what is gated
on it).

The long pole is told by line weight, the double frame and the star, not by a hue. Progress is always a widget
(bars, segments, icons); numbers beside them are counts and times, never a text bar.

### The web view

The server's snapshot thread reads the run plan's document every scan, beside the jobs (`read_queue`, whatever the
page shows: the server can't know which tab a browser has open), and serves it at **`/api/runplan`** (not
`/api/plan`, and under its own key: the state JSON's `plans` already means the log folders' `training.json`), with
the window's own text lines for the target line, the NOW columns, the running cards, each card's details and each
job, and the board's edges (`runplan_board.connections`), so the page says what the window says; the jobs' queue rows
are replaced by their counters. The page gets the same two tabs at its top ("Jobs" / "Run plan", the hash `#runplan`
selecting the second), embeds the document for its first paint, asks for `/api/runplan` only while that tab is
shown, and draws the plan line, the target line, the NOW strip and the phase board in HTML, with one SVG overlay
for the connectors, from the same palette (`WEB_PALETTE`) and icon table. The selected card's details are drawn
under the board (the page scrolls). It shows the active plans only: the closed ones are listed in its picker,
disabled ("in the window"), since the server reads one document for every browser and the window's picker is the
one that asks for a closed plan. Read-only, like the rest of the page.

### Read-only

The GUI and the web view change nothing in the plan. The plan's value is that agents keep it current through a
checked API with a history of who did what; a GUI edit path would be a second writer with weaker checks, and the
owner's need is to see, not to type. The one action is harmless: a right click on a card copies its reference and
the commands to ask about it (`triforce plan item 57`, `triforce plan blockers 57`). If the owner wants to check
things off or add items from the window, that is a later, separate change through the same `runplan` functions (open
question 1).

## 7. Edge cases and tests

### Edge cases, decided

- **A cycle**: refused at the write that would close it, with the cycle printed (§2, "The graph"), for every write
  that adds an edge. The database can never hold one; `derive` checks anyway and reports an inconsistent record
  rather than raising.
- **Deleting a phase that has items**: refused unless `--move-items-to P`; a phase others are gated on is refused
  unless `--regate`, which carries the removed phase's gate and its moved items into each dependent gate (§5). A
  removed phase is hidden (`removed_ts`), not deleted, so its events stay readable; its key is free again.
- **A cancelled dependency**: can't exist. `cancel` of a depended-on item needs `--release` or `--replace-with`, and
  `depend --on` a cancelled item is refused. A phase gated on an item: the same rule (the gate is listed among the
  dependents). A phase whose items are all cancelled is *dropped* and satisfies its gates; an empty phase doesn't.
- **A job that vanished**: id missing from `queue.db`, or the fingerprint differs (a reset queue reusing ids): the
  item shows blocked with the reason until the job is answered (`ack`, or a link `--answers N`). A queue that can't
  be read derives nothing.
- **A job that failed while another of the item's jobs runs** (two seeds): the item is blocked until the failure is
  answered; the running seed's bar still shows. Linking the relaunch answers the failure only with `--answers`.
- **Concurrent writers**: every write is one `BEGIN IMMEDIATE` transaction that re-reads what it checks; the second
  of two conflicting writes is refused against the first's result. The GUI and web view only read, in one read
  transaction each (WAL: readers never wait for writers, and never see half a write).
- **A plan for a version that is renamed** (the owner makes 2.0.4.0 a minor bump, 2.1.0.0): `rename 2.0.4.0
  2.1.0.0` changes the version and an event records it; `doc` moves to the new line's document unless `--doc` keeps
  it (it prints the old document, whose exported block the lead removes); ids, items and history are untouched.
  `--plan 2.0.4.0` afterwards is an error naming 2.1.0.0 (from the rename events). Renaming onto a name another plan
  holds or held is refused; going back to its own former name is allowed. Within one document (2.0.4.0 → 2.0.4.1)
  the export rewrites its block in place under the new name.
- **Two active plans** (a 2.0.4.x arm planned while 2.0.5.0 is planned): allowed; `--plan` (or `VERSION:` on an item)
  is then required, and the GUI's picker shows both. Items and dependencies never cross plans.
- **A done item reopened**: back to todo. Its todo dependents are planned again; its doing and done dependents get
  the out-of-order mark and are not finished, so the phases and gates downstream wait again (§2). The reopen and its
  reason are in the history and the export's changes.
- **A phase filled later** (PPO's arms decided on the review): `arms-entered` keeps `ppo` open until the lead checks
  it off; a closing item keeps waiting for items added to its phase later.
- **A branch that changes the schema**: tests in its own queue directory; `connect` never migrates the real file;
  after the merge the lead runs `triforce plan migrate`, and a GUI started before it says to restart.

### Tests

`tests/test_runplan.py` (the module, the CLI, the derivation), each test with its own `$TRIFORCE_QUEUE_DIR` (both
databases in `tmp_path`, as `test_job_queue.py` does; a test's database records the test's tree as its writer), no
native module, no GPU:

- the template: `new` makes eleven phases with their gates, items, closing items and `arms-entered`, one teacher and
  one read per group of `groups.yaml` (read from a test copy); `--template none`.
- derived states: one test per row of the state table, each mark, and each phase state in its precedence.
- finished is recursive: done over an unfinished prerequisite (`--anyway`) is not finished; reopening a prerequisite
  of a doing and of a done item marks the root out of order and the rest "rests on", holds the downstream gate, and
  gives the phase "done, rests on #N"; the reach is printed.
- a closing item waits for an item added to its phase after it, and not for an item that depends on it; a second
  closing item arriving by `edit --closing`, `move`, `--move-items-to` or a reopen is refused; `add` into a phase
  whose closing item is done is refused, and accepted with `--after` the closing item.
- cycles: direct, through a phase gate, through moving an item, through `--closing`, through `--replace-with`,
  through `--regate`; each refused with its cycle printed, the database unchanged, no event written.
- blockers, long pole, head and last leg on a hand-built plan with known estimates and live jobs; ties; unknown
  estimates counted; the head an empty phase; the frontier; §5's `blockers` and `path` examples and §6's target line
  reproduced literally.
- a property test over random sequences of operations: ready ⇔ no blockers; the frontier is inside the blockers;
  every frontier item is ready, in progress, blocked, or an empty phase.
- phase removal: refused with items, `--move-items-to`, refused with dependents, `--regate` keeps an unfinished moved
  item in the dependent's way.
- cancel: refused with dependents, `--release`, `--replace-with`; `depend` on a cancelled item refused.
- the transition table, cell by cell, with exit codes 0, 2 and 3: exit 3 only for the caller's own identical
  change, 2 for another's (by actor and by text); `start --job` on an item already started says the job was not
  linked; ownership refusals and `--for`; `done --unstarted`.
- the queue: a linked running job's time left (`jobqueue.time_left`, also through the GUI's `job_counters`);
  completed → results in, not done; failed, dead, interrupted, timeout → blocked; a plain link does not answer a
  failure and `--answers` does; `ack`, `stop` and `unlink` answer; after `reopen-item` then `start`, no results-in
  until a new job ends; a deleted row and a reused id (fingerprint) → vanished; a locked `queue.db` → "queue
  unreadable" within the patience, not blocked; a unit resolved once, and refused when it never joins.
- the GUI's queue read: a linked job that ended two hours ago is not in the Jobs list; an unreadable queue gives
  "queue unreadable".
- `triforce job run --item`: refused before queueing for a wrong item; queued with a warning when the plan can't be
  reached (`plan.db` held locked); run from a directory outside any repository; linked at join through main's CLI
  found from the code's own checkout; a job whose command is `false` is still linked; the link failing leaves the
  job running to its end and its row correct (through `test_job_queue.py`'s wrapper harness).
- one code writes: a write from a checkout other than the database's recorded writer is refused with the command.
- concurrent writers: eight processes adding items and dependencies between random pairs at once, a ninth looping
  `load` + `derive`; afterwards the graph has no cycle, every success has exactly its events and every refusal none,
  and the reader never saw an inconsistent record; two processes racing `start` on one item: exactly one wins and
  the other exits 2 naming it.
- names: unknown item, phase, plan with suggestions; a renamed plan's old name; an agent near miss in `mine`.
- rename: the doc moved, back to a former name allowed, another plan's name refused.
- export: the block replaced in place, the text around it untouched; the same bytes after a job ends, a note, and
  a minute passing; rename then export leaves one block; two plans in one document; `--check` exit codes; a missing
  document refused and `--create`.
- the schema guard both ways, `connect` never migrating, `migrate`; the events table's triggers; `backup` writes a
  database that opens with the same record.
- every command string in this document's AGENTS text and brief parses under `bash -c` into the intended argv.

`tests/test_training_gui.py`: the Run plan tab builds from a test plan and redraws when it changes; its empty and
error states (no `plan.db`, newer schema, a locked `queue.db`) paint their message and return within a bounded time;
`board_layout` places columns in phase order, folds done phases and draws the long pole's connectors; the NOW strip's
columns; every state's colour and icon are the table's; `/api/runplan` returns the snapshot and the page has the tab.

## 8. The build plan

Files:

| file | what |
|---|---|
| `triforce/runplan.py` | new, standard library only (imports `jobqueue`): the database (`connect`, schema, guard, `migrate`, `backup`), the template, every write with its validation and events, `load`, `read_linked_jobs`, `derive` (the graph, states, marks, blockers, long pole, head, last leg, ready, who, ETAs), `snapshot`, `export_block` |
| `triforce/runplan_cli.py` | new: `triforce plan`'s argparse and texts (the shape of `job.py`: `PlanError` → exit 2, `AlreadySo` → exit 3), the writer guard (`meta.writer`) |
| `triforce/cli.py` | `plan` dispatched before the native import, beside `job`; its help line |
| `triforce/jobqueue.py` | `detached_dir`, `UNIT_JOB`, `unit_job` moved here from `job.py`; `time_left(job, now)` (the counter rule moved from the GUI's `job_counters`); `begin`'s `what` argument |
| `triforce/job.py` | uses `q.unit_job`; `--item ITEM [--answers N]` on `run` and `golden` (checked through main's CLI before the job queues; linked through it by a subprocess started after the job joins, reaped in the loops and waited for, bounded, before the wrapper exits) |
| `training-gui.py` | `job_counters` on `jobqueue.time_left`; `read_queue` also reads the plan's linked ids; the two top-level tabs; `RunPlanTab` (plan line, target line, NOW strip, `RunPlanBoard`, detail pane); `board_layout`; `/api/runplan` and the page's Run plan tab |
| `tests/test_runplan.py` | new (§7) |
| `tests/test_training_gui.py`, `tests/test_job_queue.py` | the GUI's, `time_left`'s and `--item`'s tests |
| `AGENTS.md`, `docs/architecture.md`, `README.md` | the section of §5; the modules; the command list |

The word "plan" already means a log folder's `training.json` in the GUI and the queue (`job['plan']`, `read_plan`,
`plan_alive`, the web state's `plans`). The new code says `runplan` everywhere in names (`runplan.py`, `RunPlanTab`,
`/api/runplan`) and "Run plan" on screen; only the CLI verb is the short `triforce plan`.

Order (each step committed with its tests green before the next):

1. **`jobqueue`**: move the unit helpers; `time_left` and the GUI's `job_counters` on it; `begin`'s `what`.
   `test_job_queue.py` and `test_training_gui.py` green.
2. **`runplan` storage and writes**: schema, `connect`, the guard, `migrate`, plans and phases and items and
   dependencies and gates and links and events, every validation and the transition table, the cycle check, closing
   items, the template. Tests for all of it.
3. **`runplan` reads**: `load`, `read_linked_jobs`, `derive` and its queries, `snapshot`, `export_block`, `backup`.
   Tests.
4. **The CLI**: `runplan_cli.py`, the dispatch, the texts and `--json`, the main-only guard, `export --check`. Tests
   through `main(argv)`.
5. **`triforce job ... --item`**. Tests.
6. **First merge, and the lead enters 2.0.4.0's plan** with main's CLI (`triforce plan new 2.0.4.0 --agent Lead`, then
   edits it to the generation's real work, exports it into `docs/retrospectives/2.0.4.md`, backs up). The CLI and
   its texts meet real data before the GUI is built on the snapshot; what grates is fixed in the GUI step.
7. **The GUI tab and the web view**. Tests. Second merge.
8. **Docs**: the AGENTS.md section, architecture, README (with the first merge for the CLI's parts); this document's
   status line.

Nothing here changes what plays or trains: no version bump (AGENTS "Versioning": tool and GUI changes bump nothing).

### Build notes (Dec 8)

Where the design was silent, the boring choice; where the build differs, why:

- **Exit 4**: a `plan.db` this code can't use (none yet, another schema, locked) exits 4 (`rp.Unavailable`), not 2,
  so `triforce job run --item`'s `check-link` tells "the item is wrong" (2: the job is refused) from "the plan can't
  be reached" (anything else: a warning, the job queues). Reads never create `plan.db`; only `plan new` does.
- **`move ITEM --phase P`** also takes `--after ITEM...` and `--anyway REASON`, the two ways out its refusal names
  (§2: moving into a done phase is refused like `add`).
- **`settle`** (`triforce plan settle --agent A [--job ID]`) stores the items the owner's rule checks off (§3); the
  wrapper runs it before it exits, and every write of the CLI that read the queue runs it first. Reads only show
  them done ("done by its jobs", `auto_done` in the snapshot); `export` settles first when its code is the writer.
- **The frontier's word for a held item** is "blocked: needs a person" (§5's example says "needs the owner": the
  plan does not know whom a hold waits on); the rest of §5's `blockers` example is reproduced literally by a test.
- **§5's `path` example** counts "3 items without an estimate" on a pole that shows four (#74, #86, #87, #88); the
  code counts the pole's own (the test reproduces the example with 4). The pole line wraps before a step that would
  pass 128 characters (`runplan_cli.POLE_WIDTH`), which gives the example's two lines.
- **The template's dependencies inside a phase** (§1 names only some): `scope` after `changes` and `carry-over`; every
  data item after `data-freeze`, and `preflight-1` after every other data item; stage 2's four in a chain (record,
  imitate, correct, student-sets), the review's three in a chain, `preflight-ppo` after `ppo-harvest`, `pick` after
  `official-sets`. `merged` and `arms-entered` are owned by the agent that ran `new` (the lead).
- **A cancelled item keeps its own dependencies** (reopening it restores them); those on items cancelled meanwhile are
  dropped by its `reopen-item`, each with a `release` event. A removed phase's own gate rows are deleted (recorded in
  its `phase-remove` event).
- **The snapshot's size**: every item carries its own blocker tree, so a plan of 70 items is a few hundred kilobytes
  of JSON; the web view fetches it only while its tab is shown (§6).
- **The unreachable-plan test** uses a schema waiting for `migrate`, not a held lock: in WAL a writer never blocks
  `check-link`'s read.
- **Not tested here** (the GUI's step): §6's target line, `/api/runplan`, the GUI's queue read with linked rows.

Cut from the first draft, and why: copying a plan's shape from another plan (`--from-plan`; the template is the
shape until 2.0.5.0 asks), a table of old plan names (the rename events answer the same question), a live `unit`
link kind resolved on every read (resolved once instead), and a toggle drawing every dependency at once (the
selected card's and the long pole's lines are the readable ones).

## Open questions for the owner

The owner's answers (Dec 8): 1. read-only, as designed; 2. a top-level tab, as designed; 3. **changed**: items check
themselves off as work goes (§3, "A job's end checks its item off"), `--manual` for an item a person must read first.

1. **Edits from the GUI**: read-only now (§6, "Read-only"). Do you want to check items off, add items or set the
   target from the window yourself? It would go through the same checked functions, as the job queue's right click
   does.
2. **Where the tab sits**: a top-level "Run plan" tab beside "Jobs" (the whole window), not a sixth tab in the run
   details pane, which is a third of the width and changes with the selected run.
3. **A job finishing never checks an item off**: it shows "results in" until an agent reads the result and marks it
   done. The design keeps this for every kind of item: a job's exit is not a result (a golden race that runs out of
   time ends `completed`, exit 0). Say if some kind (a backup, say) should check itself off.

## Review

**First review** (fable-reviewer `RunPlanReview`, Dec 8, on ef2f5667: "ship after fixes"). Every finding was taken;
none was rejected.

| # | finding | severity | what changed |
|---|---|---|---|
| 1 | "The last leg" as the pole's item nearest the target always named the final phase's last item ("Arms decided"), not the long pole the owner means | blocker | §2: the long pole, its **head** (what must move now) and the **last leg** (the first join on the pole down to one unfinished prerequisite: "stage1 13 of 14 done, Ganon is the last"); §5's and §6's examples redone |
| 2 | Any later link answered earlier failures, and `job run --item` links automatically, so a second seed hid the first's failure | blocker | §3: only `ack` or an explicit `--answers N` answers a failure; a plain link warns of unanswered ones |
| 3 | `#57` typed in bash is a comment | major | §5: items are typed `57` or a key (`VERSION:` prefix for two plans); every command in the doc, the AGENTS text, the brief and the GUI's copied text uses the bare number; a test parses them under `bash -c` |
| 4 | `job run --item` would make every worktree's code a writer; a branch's schema bump would upgrade `plan.db` and lock main out | major | §3, §4: writes only from main's code (enforced in the CLI); the wrapper calls main's CLI as a subprocess, before queueing and in a thread after joining; `connect` never migrates, `triforce plan migrate` does; pre-merge trees link with `plan link` |
| 5 | The export was derived from the live view and carried an event number: not deterministic, `--check` churn, rename and two-plan cases undefined | major | §4: rendered from the stored record and graph only (no queue, no clock, notes excluded); the lead exports where the document is edited; markers carry the version and match former names; conflicts re-exported |
| 6 | A phase read done before its work was entered (PPO's arms); "depends on every item an agent adds" had no mechanism | major | §2: **closing items** (`merged`, `teachers-team`, `tag`) wait for their phase's other items, later ones included; `ppo` gets `arms-entered` |
| 7 | Derived states were undefined or contradictory with `--anyway`, reopen and late dependencies; phase states not exclusive; transitions unspecified | major | §2: *finished* is recursive (done and every prerequisite finished), walks pruned at finished nodes, the **out of order** mark, phase states in precedence; §5: a transition table, `stop` added |
| 8 | The GUI read path took the queue's write lock again every 2 s on the Qt thread with an hour's patience | major | §3, §6: one queue read per scan, `read_queue` widened to the linked ids; the CLI's patience 10 s; `plan.db` opened read-only; empty and error states drawn |
| 9 | `phase remove --move-items-to --regate` dropped the wait on the moved items | major | §5: regating carries the removed phase's gate and its moved items (or `--regate-to-phase P`) |
| 10 | The `unit` link kind, resolved from a log on every read, had no fingerprint and could hang at "not yet" forever | major | cut: a unit is resolved once by the CLI (30 s), stored as a job link, refused if it never joins |
| 11 | Time left and the job card lived in the GUI script, out of reach of a standard-library `runplan`; `JobCard` isn't a bare widget | major | §3: `jobqueue.time_left` (the counter rule moved from `job_counters`, rate > 0 guarded), used by both; the plan's panes draw `CounterBar` from `job_view` |
| 12 | `load` needs one read transaction; `derive` must not assert in the GUI | major | §4: `load` in one deferred transaction without events; `derive` returns an inconsistent-record view |
| 13 | Missing `stop`; ownership unenforced; agent typos print nothing; writes return no id; repeats indistinguishable from refusals; `--item` with two plans; link rules too strict | major | §5: `stop`; ownership refused without `--anyway`; agent names matched with suggestions; `--json` and id-first output on writes; exit 3 for "already so"; `VERSION:key`; only job links need an item in progress |
| 14 | "To check" defined two ways | minor | one definition, renamed **results in** (§2, §3) |
| 15 | No restorable copy of `plan.db` | minor | §4: `triforce plan backup` (`VACUUM INTO /backup/triforce/plan/`), with every export and in the landing's `backup` item |
| 16 | In progress in a second blue broke the window's "moving is gold" convention | minor | §6: in progress `C.accent`; the anyway mark an outline `!` in `C.text`; unplanned jobs a muted line, only while a plan is active |
| 17 | The web server ignores queries; `plans` already names `training.json` plans in the state | minor | §6: `/api/runplan`, every active plan and every phase's answers in one snapshot, the page choosing; fetched only while its tab is shown |
| 18 | Scope: `plan_names`, `--from-plan`, the all-dependencies toggle; enter 2.0.4.0's plan before the GUI | minor | all three cut (§8, "Cut from the first draft"); the build order merges the CLI first and enters 2.0.4.0's plan before the GUI step |
| 19 | Nits: machine status is in the status bar; `begin`'s message names the queue; the board's height; gates on later phases; renaming back; `--unit` clash; the wrapper's synchronous commit | nit | the mock fixed; `begin(what=...)`; the board scrolls both ways and folds done phases; a backwards gate is warned; renaming back allowed; `job run` gets no `--unit`; the wrapper's link runs in a thread |
| 20 | Test gaps | — | §7's list now covers each: the link failing, auto-links not answering, a property test, reopen and out of order, closing items, export stability, GUI error states, no migration on connect, the snippets under `bash -c` |

**Second review** (the same reviewer, on a1dce7fb: "ship after fixes; no third full round needed"). 18 of the 20
resolutions held; finding 1 was still wrong against its own examples, and the changes brought new problems. All
were taken.

| # | finding | severity | what changed |
|---|---|---|---|
| F1 | The last-leg rule (first join down to one) answered "#74" and "#57" where the examples printed "#57" and "not yet": an item's phase start counts as a prerequisite, so nearly every item was a "join down to one" | major | §2: the last leg is the head when it is the only unfinished item of its phase, else "not yet: N left in <phase>"; the head may be an empty phase; §6's mock says "not yet, 4 left in Build"; §7 reproduces the examples literally |
| F2 | Recursive *finished* plus closing items: one late `add` to build after the merge un-finished every teacher silently | major | §2: a write that un-finishes finished work prints and records its reach; `add`/`move` into a done, gated-on phase or one whose closing item is done is refused unless `--after CLOSING` or `--anyway`; out of order names the root, the rest "rests on #N"; the phase state "done, rests on #N" |
| F3 | Exit 3 on another agent's `start` let two agents work one item, and dropped the caller's note or reason | major | §5: exit 3 only for the caller's own identical change; anything else is exit 2 naming who; `start --job` on an already-started item says the job was not linked; the racing test expects 2 |
| F4 | The wrapper's link in a thread is lost when a short job ends; `main_checkout(cwd)` fails outside a repository and finds another clone; an unreachable plan refused the job | major | §3: `Popen` after join, reaped and waited for (bounded) before exit; main found from the wrapper code's own checkout, the console script run; `check-link` refuses only a wrong item, and an unreachable plan is a warning while the job queues |
| F5 | Old rounds' jobs resurfaced after `stop` or `reopen-item`; a failure couldn't be answered after `stop` | major | §2, §3: marks count only jobs linked since the current start; `stop` and `unlink` answer failures; `ack` works in every state; `reopen-item` lists the done items that rested on the old result |
| F6 | Widening `read_queue` would leak old linked jobs into the Jobs list; an unreadable queue read as empty | major | §3: linked rows returned separately; unreadable is `None`; the order load, queue read, derive; the web thread every scan |
| F7 | Closing items under-specified | minor | §2: "does not wait for it" over dependencies and gates only, loops left to the cycle check; at most one checked on `move`, `--move-items-to` and reopen too; `--replace-with` never carries the flag |
| F8 | The main-only guard passed any clone's primary worktree; ownership overrides used `--anyway`, whose mark means order | minor | §4: the database records its writer's root at creation and refuses others (tests need no switch); §5: `--for OWNER` for acting on another's item, no mark; who may hand over with `start --owner` |
| F9 | `export --check` fails after any state change since the last export | minor | §4: the merge checklist runs it only on merges that carry an export; holds and their reasons are in the block |
| nits | `done` from todo costs two calls; `unlink` missing from the table; reads through main's CLI too | nit | `done --unstarted`; `unlink` in the table; §4 says agents read with main's CLI |

**The owner's override** (Dec 8, after both reviews): open question 3 answered the other way. Finding 14's single
"results in" mark stands, but only for items marked `--manual`; every other item linked to jobs is done when they
complete (§2's table, §3), stored by `triforce plan settle`.
