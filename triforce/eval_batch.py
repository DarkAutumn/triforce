"""Evaluations in one batch: one log folder, one plan, one progress bar per evaluation in the training GUI.

    triforce eval-batch NAME [--chains TAG [--act sample] [--runs 120] [--segments SPEC] [--chains-dir DIR]
                                           [--chain-args ARGS] [--no-report | --report-only]]
                             [--families all|a,b,c [--acts model[,MODE...]] [--run-id ID]
                                           [--episodes-per-state N] [--seed S] [--clips on|off|both]
                                           [--output-dir DIR]]
                             [--chain '[ENTRY:] EVAL-CHAIN ARGS' ...] [--evaluate '[ENTRY:] EVALUATE ARGS' ...]
                             [--teacher GROUP=FAMILY/RUN[@itN|@latest] ... [--base TEAM] [--dungeons dN,...]
                                           [--scopes SCOPE,...] [--runs N] [--no-report] [--plan]]
                             [--parallel N] [--eval-parallel 4] [--jobs 1] [--redo]
                             [--logs-dir DIR] [--models-dir DIR]

A batch is a named list of evaluations, in command-line order:

- ``--chain '[ENTRY:] ARGS'``: one ``triforce eval-chain`` with ARGS (everything it takes but ``--append``,
  ``--events``, ``--no-log``, ``--logs-dir``).  Its output is ARGS' ``--output``, else
  ``runs/<batch>/<entry>.jsonl``; the chain writes ``<output>.tmp`` and the batch moves it (and its ``.meta.json``)
  into place only when the chain succeeded.  A chain from a segment start (``SEGMENTS``) without ``--stop-at`` is
  also scored by its arrivals: the runs that entered the next segment's start room.
- ``--evaluate '[ENTRY:] ARGS'``: one ``triforce evaluate`` with ARGS (specialist name or YAML, run id or checkpoint,
  act mode, episodes...; not ``--events``, ``--no-log``, ``--logs-dir``); its result file is ``evaluate``'s own.
- ``--chains TAG``: the chain segments of ``scripts/experiments/r56_chains.sh`` (``--segments``, default
  ``SEGMENTS``), ``--runs`` runs each in ``--act`` mode, written as ``<chains-dir>/<TAG>-<segment>.jsonl`` with the
  console output in ``<TAG>-<segment>.log``, then the report (``scripts/yardstick.py report`` into
  ``<TAG>-yardstick.json`` and ``triforce room-stats TAG``) as the batch's last entry.
- ``--families all|a,b,c``: the evaluation of each family's promoted run (``--run-id``: that run) in each of
  ``--acts`` (default ``model``: the run's own act mode, the canonical ``eval.json``; else act mode spellings,
  docs/rust-actor.md "Act modes"); ``all`` = every specialist with a promoted run (or that run), in route order.
  ``--clips`` goes to every evaluation (default: each family's own, ``clips.default_mode``: both switch states for a
  clip family; the headline then adds ``eval_clips_on_success_rate`` / ``eval_clips_off_success_rate``).
  ``--output-dir DIR`` writes each result to ``DIR/<specialist>-<act>[-clips<mode>].json`` instead of the run dir (a
  models directory that must stay untouched).
- ``--teacher GROUP=FAMILY/RUN`` (round 40, ``triforce.judge``): a teacher of the generation judged in chains: the
  team ``--base`` (default the team of record) with the run in every slot of the group's families
  (``BASE+@GROUP=FAMILY/RUN``, ``store.group_slots``), one chain of ``--runs`` per scope a family of the group plays
  (``judge.teacher_plan``: each dungeon from the previous triforce and from its entrance, stopped at the dungeon's
  exit), written as ``<chains-dir>/<NAME>-<file>.jsonl``, then the report of the tag NAME and ``judge compare NAME``
  against round 40's baseline (``<NAME>-judge.md``).  ``--dungeons d4,d5`` judges only those dungeons' scopes,
  ``--scopes to-d3`` only those scopes; ``--no-report`` leaves out the report and the comparison (one chain a job,
  ``triforce judge checkpoints`` collects them).  ``FAMILY/RUN@it228`` (``@latest``: the newest completely written)
  plays the run's numbered checkpoint as its own sealed run ``FAMILY/RUN-it000228`` (``store.checkpoint_run``, made
  when missing at the job's turn; the run itself is only read, so it may still be training).
  ``--plan`` prints the scopes, which sealed run each checkpoint is (or would be), the team spec and the commands, and
  runs nothing.

Each evaluation runs as its own process (``python -m triforce.cli eval-chain`` / ``python -m triforce.evaluate``
with ``--events <batch folder>/<entry>.jsonl``), its console output in ``<entry>.log`` (or the chain segment's own
log).  One at a time by default: a chain plays as many games at once as its ARGS set (``--parallel``), else the
batch's ``--parallel``, else ``eval-chain``'s default; an evaluation ``--eval-parallel`` (default 4).  ``--jobs N`` runs
up to N family evaluations side by side as long as their envs fit in ``--parallel`` (default every core); chains and
the report always run alone.  The batch is one job of
the machine's queue (``triforce job run -- triforce eval-batch ...``; ``jobs.announce``: its work is every entry's)
and its evaluations run inside it at its priority; its progress is the entries done of all.

Log folder ``logs/<yymmdd>_<NNN>_<NAME>/`` (``triforce/events.py``): ``training.json`` (kind ``eval-batch``, every
entry listed up front as pending, then ``evaluating`` and its final status ``ok`` / ``failed`` / ``interrupted``
with its headline: chains ``chain_runs``, ``chain_successes``, ``chain_success_rate``, ``chain_target``,
``chain_arrived``, ``chain_arrival_rate``; evaluations ``eval_success_rate``, ``eval_episodes``,
``eval_health_change``...; both ``wall_seconds`` and ``output``), ``round.jsonl`` / ``round.log`` (the batch's own
events: ``start``, ``entry_start``, ``entry_end``, ``end``) and one ``<entry>.jsonl`` stream each (the command's
``chain_start`` / ``chain_progress`` / ``chain`` or ``eval_start`` / ``eval_progress`` / ``eval`` events, then the
batch's ``error`` and final ``end``).

A failed evaluation is marked and the batch goes on (exit 1 at the end).  One SIGTERM (or Ctrl-C) stops the running
evaluations and marks them and everything still pending ``interrupted`` (exit 130).  Running the same batch again
resumes it: a chain whose output exists is done (as ``r56_chains.sh`` skipped finished segment files); an evaluation
whose result file holds the same measurement (same weights by sha1, act mode, episodes per state, seed, code and
data versions) is done.  Done entries show as finished with their headline (``resumed``); ``--redo`` measures them
again (a chain's existing output must then be moved away first: eval-chain never overwrites one).
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .events import LOGS_DIR_ENV, EventLog, TrainingPlan, new_log_dir
from .jobs import announce, work
from .jobs import progress as job_progress

ROOT = Path(__file__).resolve().parents[1]
CORES = os.cpu_count() or 1
KIND = 'eval-batch'
EXIT_INTERRUPTED = 130
POLL_SECONDS = 0.2
TERMINATE_SECONDS = 60

# The scope, segment and chain file from the game start.  Outputs from before Dec 2026 (chain files
# ``<TAG>-full.jsonl``, room-stats files, a landing's filed ``1000/full/``) name it ``full``: ``scope_name`` and
# ``chain_file`` are the one reader of that name; nothing writes it.
GAME_START = 'game-start'
OLD_GAME_START = 'full'


def scope_name(name: str) -> str:
    """A scope, segment or chain file name as an output names it: an old output's ``full`` is ``game-start``."""
    return GAME_START if name == OLD_GAME_START else name


def chain_file(chains_dir, tag: str, file: str) -> Path:
    """``<chains_dir>/<tag>-<file>.jsonl``; for the game start an old output's ``<tag>-full.jsonl`` where only it
    exists."""
    path = Path(chains_dir) / f'{tag}-{file}.jsonl'
    old = Path(chains_dir) / f'{tag}-{OLD_GAME_START}.jsonl'
    return old if file == GAME_START and not path.is_file() and old.is_file() else path


# The chain segments (r56_chains.sh): name:start state ('start' = the game start).  Every segment plays on to the
# route's end; its arrival is the first entry into the next segment's start room (TARGETS).  Round 26: `post-d5`
# (the leg: the whirlwind, the shops, the pond) and `d7` (Dungeon 7 to its triforce).  Round 27: `post-d7` (the leg
# from Dungeon 7's triforce exit: the Lost Woods or round them, the graveyard, the magic sword) and `d6` (Dungeon 6 to
# its triforce).  Round 28: `post-d6` (the leg from Dungeon 6's triforce exit: the whirlwind out of 0x22, the walk to
# 0x6d, the burned tree) and `d8` (Dungeon 8 to its triforce).  Round 29: `post-d8` (the leg from Dungeon 8's triforce
# exit: the whirlwind out of 0x6d, 0x47's tree and heart container, the ladder over 0x17's river, the rock wall of
# 0x05) and `d9` (Dungeon 9, Ganon and Zelda: the end of the game, the route's end).  Round 31 (phase IX): Dungeon 1
# leaves by its entrance and comes back in before its triforce, so `post-d1` starts at `0_37c_v2_0` (0:0x37 out of
# the D1 triforce, the room's second entry from its mouth) and `d1` arrives at route step 64, not at the first 0:0x37.
SEGMENTS = ('game-start:start d2:2_7ds_0 post-d2:0_3cc_0 d1:1_73s_0 post-d1:0_37c_v2_0 d3:3_7cs_0 post-d3:0_74c_0 '
            'd4:4_71s_0 post-d4:0_45c_0 d5:5_76s_0 post-d5:0_0bc_0 d7:7_79s_0 post-d7:0_42c_0 d6:6_79s_0 '
            'post-d6:0_22c_0 d8:8_7es_0 post-d8:0_6dc_0 d9:9_76s_0')
# 0x0b is entered twice (into Dungeon 5 and out of it): Dungeon 5's arrival is the entry after 5:0x14, the triforce
# room (`arrival`'s ordered list); 0x42 likewise (the pond before Dungeon 7, its exit after 7:0x2b), 0x22 (Dungeon 6's
# entrance, its exit after 6:0x0c) and 0x6d (Dungeon 8's entrance, its exit after 8:0x2c).  0x37 (round 31): the
# step out of the D1 triforce, `step:64` (`d2first`'s step numbers move with the route: `_native.route_steps`).
D1_EXIT_STEP = 64
TARGETS = {'d2': '0:0x3c', 'post-d2': '1:0x73', 'd1': f'step:{D1_EXIT_STEP}', 'post-d1': '3:0x7c', 'd3': '0:0x74',
           'post-d3': '4:0x71', 'd4': '0:0x45', 'post-d4': '5:0x76', 'd5': '5:0x14,0:0x0b', 'post-d5': '7:0x79',
           'd7': '7:0x2b,0:0x42', 'post-d7': '6:0x79', 'd6': '6:0x0c,0:0x22', 'post-d6': '8:0x7e',
           'd8': '8:0x2c,0:0x6d', 'post-d8': '9:0x76'}
# The run from the game start is also reported at each milestone room, in order (yardstick ``@L:0xRR,...``).
MILESTONES = (('d2', '2:0x7d'), ('post-d2', '0:0x3c'), ('d1', '1:0x73'), ('post-d1', f'step:{D1_EXIT_STEP}'),
              ('d3', '3:0x7c'), ('post-d3', '0:0x74'), ('d4', '4:0x71'), ('post-d4', '0:0x45'), ('d5', '5:0x76'),
              ('post-d5', '5:0x14,0:0x0b'), ('d7', '7:0x79'), ('post-d7', '7:0x2b,0:0x42'), ('d6', '6:0x79'),
              ('post-d6', '6:0x0c,0:0x22'), ('d8', '8:0x7e'), ('post-d8', '8:0x2c,0:0x6d'), ('d9', '9:0x76'))
CHAIN_RESERVED = ('--append', '--events', '--no-log', '--logs-dir')
EVAL_RESERVED = ('--events', '--no-log', '--logs-dir')


@dataclass(frozen=True)
class RouteSegments:
    """A route's chain segments (``SEGMENTS``' form; start states by bare name, phase X: a route with a start-state
    namespace reads them in it), each segment's arrival (``TARGETS``) and the game start's milestones
    (``MILESTONES``)."""
    segments: str
    targets: dict
    milestones: tuple


# d3first (phase X; round 36, the owner's corrected order, docs/routes/d3first.md): the same kind of table in its own
# order, Dungeons 3, 4, 1, 2, 5, 7, 6, 8, 9, its start states in its namespace (`d3first_3_7cs_0`).  0:0x74 is entered
# twice (into Level 3, out of it), 0x45 twice (out of Level 4, the whirlwind from Level 5), 0x37 out of Dungeon 1
# after its entrance, 0x3c into Level 2 and out of it, 0x0b and 0x42 into their levels and out: an arrival or
# milestone out of a dungeon is ordered after the dungeon's triforce room.
D3FIRST_SEGMENTS = ('game-start:start d3:3_7cs_0 post-d3:0_74c_0 d4:4_71s_0 post-d4:0_45c_0 d1:1_73s_0 '
                    'post-d1:0_37c_v2_0 d2:2_7ds_0 post-d2:0_3cc_0 d5:5_76s_0 post-d5:0_0bc_0 d7:7_79s_0 '
                    'post-d7:0_42c_0 d6:6_79s_0 post-d6:0_22c_0 d8:8_7es_0 post-d8:0_6dc_0 d9:9_76s_0')
D3FIRST_TARGETS = {'d3': '3:0x3d,0:0x74', 'post-d3': '4:0x71', 'd4': '4:0x03,0:0x45', 'post-d4': '1:0x73',
                   'd1': '1:0x36,0:0x37', 'post-d1': '2:0x7d', 'd2': '2:0x0d,0:0x3c', 'post-d2': '5:0x76',
                   'd5': '5:0x14,0:0x0b', 'post-d5': '7:0x79', 'd7': '7:0x2b,0:0x42', 'post-d7': '6:0x79',
                   'd6': '6:0x0c,0:0x22', 'post-d6': '8:0x7e', 'd8': '8:0x2c,0:0x6d', 'post-d8': '9:0x76'}
D3FIRST_MILESTONES = (('d3', '3:0x7c'), ('post-d3', '3:0x3d,0:0x74'), ('d4', '4:0x71'), ('post-d4', '4:0x03,0:0x45'),
                      ('d1', '1:0x73'), ('post-d1', '1:0x36,0:0x37'), ('d2', '2:0x7d'), ('post-d2', '2:0x0d,0:0x3c'),
                      ('d5', '5:0x76'), ('post-d5', '5:0x14,0:0x0b'), ('d7', '7:0x79'), ('post-d7', '7:0x2b,0:0x42'),
                      ('d6', '6:0x79'), ('post-d6', '6:0x0c,0:0x22'), ('d8', '8:0x7e'), ('post-d8', '8:0x2c,0:0x6d'),
                      ('d9', '9:0x76'))

# Phase X: the segment table of each route (`--chains`, `--chain`'s arrivals, `select-checkpoint --segment`, the
# report).  A route without one is measured by `--chain` entries or `--segments` (no arrivals then).
ROUTE_SEGMENTS = {'d2first': RouteSegments(SEGMENTS, TARGETS, MILESTONES),
                  'd3first': RouteSegments(D3FIRST_SEGMENTS, D3FIRST_TARGETS, D3FIRST_MILESTONES)}


def route_segments(route: Optional[str] = None) -> RouteSegments:
    """``route``'s segment table (None: ``registry.MAIN_ROUTE``'s); a route without one has none (no segments,
    arrivals or milestones)."""
    if route is None:
        from .registry import MAIN_ROUTE  # pylint: disable=import-outside-toplevel
        route = MAIN_ROUTE
    return ROUTE_SEGMENTS.get(route, RouteSegments('', {}, ()))


def bare_state(name: str) -> str:
    """A start state's name without its route's namespace (``d3first_3_7cs_0`` -> ``3_7cs_0``; phase X)."""
    from ._native import state_namespace  # pylint: disable=import-outside-toplevel
    namespace = state_namespace(name)
    return name[len(namespace) + 1:] if namespace else name


def segment_starts(route: Optional[str] = None) -> dict:
    """Segment start state (bare) -> segment name (``route``'s ``RouteSegments.segments``, the game start left out)."""
    segments = route_segments(route).segments
    return {start: name for name, start in (item.split(':', 1) for item in segments.split()) if start != 'start'}


# ------------------------------------------------------------------------------------------------------ arrivals

def parse_target(target: str) -> list[tuple]:
    """'2:0x7d,0:0x3C' → [(2, 0x7d), (0, 0x3c)]; 'step:64' → [('step', 64)] (round 31: the entry into a route step);
    anything else raises ValueError."""
    rooms = []
    for room in target.split(','):
        level, sep, number = room.strip().partition(':')
        try:
            if level == 'step' and sep:
                rooms.append(('step', int(number)))
                continue
            if not sep or not number.lower().startswith('0x'):
                raise ValueError(room)
            rooms.append((int(level), int(number, 16)))
        except ValueError:
            raise ValueError(f"arrival target {room!r} is not L:0xRR or step:N (in {target!r})") from None
    return rooms


def _enters(run: dict, record: dict, place: tuple) -> bool:
    """Whether ``record`` is the entry into ``place`` (``parse_target``'s): a room outside caves, or a route step: the
    record of that step, or the run's closing milestone when the run stopped on reaching it (``--stop-at step:N``)."""
    if place[0] == 'step':
        if record.get('outcome') == 'milestone':
            return run.get('reason', '').startswith(f"reached route step {place[1]} ")
        return record.get('step') == place[1]
    return (int(record['level']), int(str(record['room']), 16)) == place and not record['in_cave']


def arrival(run: dict, target: Optional[str]):
    """The room record where ``run`` (an eval-chain output line) arrived: the first entry into ``target``
    ('L:0xRR', outside caves, or 'step:N') after its start room, or with no target the last room of a successful run;
    None if it never got there.  ``target`` may list places in order ('2:0x7d,0:0x3c'): the arrival is the entry into
    the last one after entering the others in turn."""
    if target is None:
        return run['rooms'][-1] if run['result'] == 'success' and run['rooms'] else None
    rooms = parse_target(target)
    at = 0
    for record in run['rooms'][1:]:
        if _enters(run, record, rooms[at]):
            at += 1
            if at == len(rooms):
                return record
    return None


def arrival_hearts(run: dict, record: dict) -> float:
    """Link's health on arriving, ``record`` the run's arrival (``arrival``): its ``health_in``, unless he arrived out
    of a dungeon (an overworld arrival, or the route's closing milestone record, right after a dungeon room), where
    taking the triforce refilled his hearts on the way out: then the health he entered that last dungeon room (the
    triforce room) with."""
    rooms = run['rooms']
    index = next(i for i, room in enumerate(rooms) if room is record)
    if record.get('outcome') == 'milestone' or int(record['level']) == 0:
        before = [room for room in rooms[:index] if room.get('outcome') != 'milestone']
        if before and int(before[-1]['level']) != 0:
            return float(before[-1]['health_in'])
    return float(record['health_in'])


def read_runs(path: Path) -> list[dict]:
    """The runs of an eval-chain output (JSON lines)."""
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------------ headlines

def chain_headline(summary: dict, runs: Optional[list[dict]] = None, target: Optional[str] = None) -> dict:
    """A chain entry's plan/end fields from its ``chain`` summary, plus its arrivals at ``target`` (from the output's
    ``runs``) when it has one."""
    fields = {'chain_runs': summary.get('runs'), 'chain_successes': summary.get('successes'),
              'chain_success_rate': summary.get('success_rate'), 'chain_target': target}
    if target is not None and runs is not None:
        arrived = sum(arrival(run, target) is not None for run in runs)
        fields.update(chain_arrived=arrived, chain_arrival_rate=arrived / len(runs) if runs else None)
    return fields


def eval_headline(event: dict) -> dict:
    """An evaluation entry's plan/end fields from its ``eval`` event (``evaluate.eval_event`` fields)."""
    return {'eval_success_rate': event.get('success_rate'), 'eval_episodes': event.get('episodes'),
            'eval_act': event.get('act', ('argmax' if event['deterministic'] else 'sample')
                                  if 'deterministic' in event else None),
            'eval_health': event.get('health'), 'eval_health_change': event.get('health_change'),
            'eval_health_change_total': event.get('health_change_total'),
            'eval_hearts_dropped': event.get('hearts_dropped'), 'eval_hearts_taken': event.get('hearts_taken'),
            'eval_hearts_left': event.get('hearts_left'),
            **{f'eval_clips_{switch}_success_rate': stats.get('success_rate')
               for switch, stats in (event.get('by_clips') or {}).items()}}


def _pct(value) -> str:
    return '-' if value is None else f"{value:.1%}"


def fmt_duration(seconds) -> str:
    """Seconds -> 1h 02m / 3m 05s / 42s."""
    if seconds is None:
        return '-'
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds}s"


def headline_text(fields: dict) -> str:
    """One line of an entry's result: 'arrivals 412/1000 = 41.2% at 0:0x3c · success 22.0% · 4m 19s'."""
    parts = []
    if fields.get('chain_runs') is not None:
        runs = fields['chain_runs']
        if fields.get('chain_arrived') is not None:
            parts.append(f"arrivals {fields['chain_arrived']}/{runs} = {_pct(fields.get('chain_arrival_rate'))} "
                         f"at {fields.get('chain_target')}")
        parts.append(f"success {fields.get('chain_successes')}/{runs} = {_pct(fields.get('chain_success_rate'))}")
    if fields.get('eval_success_rate') is not None:
        parts.append(f"success {_pct(fields['eval_success_rate'])} of {fields.get('eval_episodes')} episodes")
        if fields.get('eval_health_change') is not None:
            parts.append(f"health {fields['eval_health_change']:+.2f} hearts")
    if fields.get('wall_seconds') is not None:
        parts.append(fmt_duration(fields['wall_seconds']))
    return ' · '.join(parts)


# -------------------------------------------------------------------------------------------------------- entries

@dataclass
class Entry:
    """One evaluation of a batch.  ``commands`` run in turn (the first gets ``--events <stream>`` when ``events``);
    ``complete(stream events)`` turns a successful run into its headline fields and ``resume()`` returns (headline,
    events to write into its stream) when an earlier run already measured it, else None."""
    name: str
    kind: str                                   # chain | eval | report
    commands: list
    parallel: int = 1
    total: Optional[int] = None                 # runs or episodes
    output: Optional[Path] = None
    log: Optional[Path] = None                  # console output (default <batch>/<entry>.log)
    cwd: Optional[Path] = None
    events: bool = True                         # pass --events <stream> to the first command
    fields: dict = field(default_factory=dict)  # more plan fields (specialist, act, start_from, ...)
    prepare: Optional[Callable[[], None]] = None
    complete: Optional[Callable[[list], dict]] = None
    resume: Optional[Callable[[], Optional[tuple]]] = None
    builder: Optional[Callable[[], list]] = None    # computes ``commands`` at launch (the report)
    chain: Optional[argparse.Namespace] = None      # a chain entry's eval-chain arguments (``check_chain_scopes``)

    def plan_entry(self, stream: str, log: Path, log_dir: Path) -> dict:
        """The entry's ``training.json`` run (status pending)."""
        log_text = os.path.relpath(log, log_dir) if log.parent == log_dir else str(log)
        return {'name': self.name, 'kind': self.kind, 'events': stream, 'log': log_text,
                'output': None if self.output is None else str(self.output), 'total': self.total,
                'parallel': self.parallel, 'command': self.commands, **self.fields}


def _safe(name: str) -> str:
    return ''.join(c if c.isalnum() or c in '-_.' else '-' for c in name)


def _has_option(args: list[str], option: str) -> bool:
    return any(arg == option or arg.startswith(option + '=') for arg in args)


def _drop_option(args: list[str], option: str) -> list[str]:
    """``args`` without ``option VALUE`` / ``option=VALUE``."""
    kept, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg == option:
            skip = True
        elif not arg.startswith(option + '='):
            kept.append(arg)
    return kept


def _stream_events(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def _last(events: list[dict], kind: str) -> Optional[dict]:
    return next((event for event in reversed(events) if event.get('event') == kind), None)


class BatchError(ValueError):
    """A batch that can't run as given (nothing runs; exit 2)."""


@dataclass
class Options:
    """What every entry shares; ``team`` (the effective store team's name) and ``output_root`` (the job's folder in
    the store) when a store team plays: chain outputs default there and every chain is filed by the job."""
    batch: str
    cores: int
    eval_parallel: int
    models_dir: Optional[str] = None
    redo: bool = False
    team: Optional[str] = None
    output_root: Optional[Path] = None
    chain_games: Optional[int] = None       # games a chain plays at once (None: ``eval-chain``'s default)


def chain_entry(name: Optional[str], args: list[str], options: Options, *, output: Optional[Path] = None,
                log: Optional[Path] = None, target: Optional[str] = None) -> Entry:
    """A ``triforce eval-chain ARGS`` entry (``--output``/``output`` the final output, written through
    ``<output>.tmp``); ``target``: its arrival room (default: the next segment's start room for a segment start
    without ``--stop-at``)."""
    # pylint: disable=import-outside-toplevel
    from .cli import add_eval_chain_arguments, meta_path
    from .run_stats import move_chain
    from .runner import RunResult, chain_summary
    parser = argparse.ArgumentParser(prog=f'eval-batch --chain {name or ""}'.strip())
    add_eval_chain_arguments(parser)
    parsed = parser.parse_args(args)
    reserved = [option for option in CHAIN_RESERVED if _has_option(args, option)]
    if reserved:
        raise BatchError(f"chain {name or ' '.join(args)}: {', '.join(reserved)} can't be used in a batch")
    if name is None:
        name = 'chain' + (f"-from-{parsed.start_from}" if parsed.start_from else '') + (
            f"-to-{parsed.stop_at}" if parsed.stop_at else '') + ('-power-on' if parsed.power_on else '')
    starts = segment_starts(parsed.route)
    if target is None and parsed.stop_at is None and parsed.start_from and bare_state(parsed.start_from) in starts:
        target = route_segments(parsed.route).targets.get(starts[bare_state(parsed.start_from)])
    if target is not None:
        parse_target(target)
    output = Path(parsed.output) if parsed.output else (output or (options.output_root or Path('runs'))
                                                        / _safe(options.batch) / f"{_safe(name)}.jsonl")
    tmp = Path(f"{output}.tmp")
    args = _drop_option(args, '--output')
    parallel = parsed.parallel if _has_option(args, '--parallel') else options.chain_games or parsed.parallel
    if not _has_option(args, '--parallel'):
        args += ['--parallel', str(parallel)]
    prefix = [sys.executable, '-m', 'triforce.cli'] + (
        ['--models-dir', options.models_dir] if options.models_dir else [])
    # The batch checks every override against all its chains (``check_chain_scopes``): one that plays nothing in this
    # chain's segment but does in another's is the arm there, this chain's family the baseline by design.
    checked = [] if parsed.batch_checked else ['--batch-checked']
    command = [*prefix, 'eval-chain', *args, *checked, '--output', str(tmp)]

    def prepare():
        for stale in (tmp, meta_path(tmp)):         # eval-chain refuses an existing --output
            stale.unlink(missing_ok=True)

    def complete(events: list[dict]) -> dict:
        summary = _last(events, 'chain')
        if summary is None:
            raise RuntimeError("the chain ended without its summary ('chain' event)")
        if tmp.exists():
            os.replace(meta_path(tmp), meta_path(output))
            os.replace(tmp, output)
            move_chain(tmp, output)
        if options.team is not None:
            from . import store
            from .run_stats import stats_path
            stats = stats_path(output)
            summary_stats = json.loads(stats.read_text(encoding='utf-8')) if stats.is_file() else None
            store.file_output(output, 'chain', team=options.team, summary=summary_stats,
                              result={'n': summary.get('runs'), 'successes': summary.get('successes')})
            store.file_output(meta_path(output), 'chain-meta', team=options.team)
            if stats.is_file():
                store.file_output(stats, 'stats', team=options.team, summary=summary_stats)
        return chain_headline(summary, read_runs(output) if target is not None else None, target)

    def resume():
        if options.redo or not output.is_file() or output.stat().st_size == 0:
            return None
        runs = read_runs(output)
        summary = chain_summary([RunResult.from_dict(run) for run in runs])
        return chain_headline(summary, runs, target), [('chain', {**summary, 'resumed': True})]

    fields = {'route': parsed.route, 'runs': parsed.runs, 'act': parsed.act, 'start_from': parsed.start_from,
              'stop_at': parsed.stop_at, 'power_on': bool(parsed.power_on), 'target': target}
    return Entry(name, 'chain', [command], parallel=parallel, total=parsed.runs, output=output, log=log,
                 fields=fields, prepare=prepare, complete=complete, resume=resume, chain=parsed)


def check_chain_scopes(entries: list[Entry], models_dir=None, allow_unplayed: bool = False):
    """Raises ``BatchError`` before any chain of ``entries`` plays (Scope88, ``runner.scope_problems``) for an override
    (a chain's ``--checkpoint``, its team's spec: its ``--team``, else the store team in use) that plays no step of any
    chain naming it: always where its family plays there by a slot no override sets (+patra@d3first=RUN over d3first's
    segments: patra plays past own_models_until alone), else unless it is meant (``allow_unplayed``, the batch's
    ``--allow-unplayed``, or a chain naming it with its own).  An override played by one segment's chain is the arm
    there and the other segments' chains measure the baseline of its family by design (+zol@d3first=RUN over d3first's
    segments); the chains skip the check (``--batch-checked``)."""
    # pylint: disable=import-outside-toplevel
    from . import paths, registry, store
    from .cli import load_chain_route
    from .runner import RunnerError, parse_overrides, power_on_options, scope_problems
    naming, allowed, unplayed = Counter(), set(), {}
    for entry in entries:
        args = entry.chain
        if args is None:
            continue
        try:
            team = store.team_of(args.team) if args.team else registry.team_in_use(models_dir)
            checkpoints = parse_overrides(args.checkpoint)
            if not checkpoints and not (team or {}).get('overrides'):
                continue                # no override: nothing to check, no route to load
            route = load_chain_route(args.route, args.stop_at, args.start_from, power_on_options(args),
                                     clips=args.clips == 'on', clips_off_from=args.clips_off_from)
            written, problems = scope_problems(route, checkpoints, team, models_dir)
        except (RunnerError, store.StoreError, paths.MissingError) as error:
            raise BatchError(f"chain {entry.name}: {error}") from None
        naming.update(written)
        if args.allow_unplayed or allow_unplayed:
            allowed.update(written)
        for problem in problems:
            unplayed.setdefault(problem.override, []).append((entry.name, problem))
    errors = []
    for override, found in unplayed.items():
        if len(found) < naming[override]:
            continue                    # it plays in another chain of the batch
        sibling = next(((name, p) for name, p in found if p.sibling), None)
        if sibling is None and override in allowed:
            continue
        name, problem = sibling or found[0]
        others = '' if len(found) == 1 else f" (nor in the batch's {len(found) - 1} other chains naming it)"
        errors.append(f"chain {name}: {problem.text}{others}")
    if errors:
        raise BatchError('; '.join(errors))


# What makes an evaluation result the same measurement as the one an entry would make (seeded episodes play the
# same, so measuring it again would give the same numbers).
MEASUREMENT_FIELDS = ('specialist', 'act', 'episodes_per_state', 'seed', 'clips', 'checkpoint_sha1', 'code', 'data')


def same_measurement(result: dict, expected: dict) -> bool:
    """Whether an evaluation result (``evaluate_specialist``'s) holds ``expected``'s measurement: every
    ``MEASUREMENT_FIELDS`` equal (``act`` from ``registry.eval_mode``)."""
    from .registry import eval_mode  # pylint: disable=import-outside-toplevel
    found = {**{key: result.get(key) for key in MEASUREMENT_FIELDS}, 'act': eval_mode(result)}
    return all(found[key] == expected.get(key) for key in MEASUREMENT_FIELDS)


def eval_entry(name: Optional[str], args: list[str], options: Options) -> Entry:
    """A ``triforce evaluate ARGS`` entry; its result file is evaluate's (``--output`` or ``default_output``)."""
    # pylint: disable=import-outside-toplevel
    from . import registry
    from .clips import default_mode, episode_jobs
    from .evaluate import build_parser, default_output, eval_event, resolve_checkpoint
    from .provenance import code_version, data_hash
    from .specialist import load_specialist
    parser = build_parser()
    parser.prog = f'eval-batch --evaluate {name or ""}'.strip()
    parsed = parser.parse_args(args)
    reserved = [option for option in EVAL_RESERVED if _has_option(args, option)]
    if reserved:
        raise BatchError(f"evaluation {name or ' '.join(args)}: {', '.join(reserved)} can't be used in a batch")
    config = load_specialist(parsed.specialist)
    models_dir = parsed.models_dir or options.models_dir
    try:
        checkpoint = resolve_checkpoint(config.name, parsed.checkpoint, parsed.run_id, models_dir)
    except FileNotFoundError as error:
        raise BatchError(f"evaluation of {config.name}: no checkpoint ({error})") from error
    if name is None:
        name = config.name + (f"-{parsed.run_id}" if parsed.run_id else '') + (
            f"-{parsed.act}" if parsed.act != 'model' else '')
    clips = parsed.clips or default_mode(config)
    output = Path(parsed.output) if parsed.output else default_output(checkpoint, config.name, parsed.act,
                                                                      parsed.episodes_per_state, parsed.seed,
                                                                      parsed.clips)
    parallel = parsed.parallel if _has_option(args, '--parallel') else options.eval_parallel
    if not _has_option(args, '--parallel'):
        args = [*args, '--parallel', str(parallel)]
    if options.models_dir and not parsed.models_dir:
        args = [*args, '--models-dir', options.models_dir]
    command = [sys.executable, '-m', 'triforce.evaluate', *args]
    act = registry.act_mode(checkpoint) if parsed.act == 'model' else parsed.act

    def complete(events: list[dict]) -> dict:
        event = _last(events, 'eval')
        if event is None:
            raise RuntimeError("the evaluation ended without its result ('eval' event)")
        return eval_headline(event)

    def resume():
        if options.redo or not output.is_file():
            return None
        try:
            result = json.loads(output.read_text(encoding='utf-8'))
        except ValueError:
            return None
        expected = {'specialist': config.name, 'act': act, 'episodes_per_state': parsed.episodes_per_state,
                    'seed': parsed.seed, 'clips': clips, 'checkpoint_sha1': registry.checkpoint_sha1(checkpoint),
                    'code': code_version(), 'data': data_hash()}
        if not same_measurement(result, expected):
            return None
        event = eval_event(result)
        return eval_headline(event), [('eval', {**event, 'path': str(output), 'resumed': True})]

    episodes = len(episode_jobs(config, parsed.episodes_per_state, parsed.seed, clips))
    fields = {'specialist': config.name, 'run_id': checkpoint.parent.name, 'run_dir': str(checkpoint.parent),
              'act': act, 'episodes_per_state': parsed.episodes_per_state, 'seed': parsed.seed, 'clips': clips}
    return Entry(name, 'eval', [command], parallel=parallel, total=episodes,
                 output=output, fields=fields, complete=complete, resume=resume)


def chains_entries(tag: str, options: Options, *, act: str, runs: int, segments: Optional[str], chains_dir: Path,
                   chain_args: list[str], report: bool, only_report: bool, route: Optional[str] = None
                   ) -> list[Entry]:
    """The chain segments of a tag (``r56_chains.sh``) on ``route`` (None: the main route, ``registry.MAIN_ROUTE``;
    phase X: its segment table, ``ROUTE_SEGMENTS``, unless ``segments`` are given), then its report."""
    named = next((arg.split('=', 1)[1] if '=' in arg else chain_args[i + 1] for i, arg in enumerate(chain_args)
                  if arg.split('=', 1)[0] == '--route' and ('=' in arg or i + 1 < len(chain_args))), None)
    table = route_segments(route or named)
    if segments is None:
        segments = table.segments
        if not segments:
            raise BatchError(f"route {route} has no segment table (eval_batch.ROUTE_SEGMENTS): give --segments")
    if route is not None:
        if _has_option(chain_args, '--route'):
            raise BatchError("--route and --chain-args '--route ...' both name the route: give one")
        chain_args = [*chain_args, '--route', route]
    parsed = []
    for item in segments.split():
        name, sep, start = item.partition(':')
        if not sep or not name or not start:
            raise BatchError(f"--segments: {item!r} is not NAME:START (START a state or 'start')")
        parsed.append((name, start))
    entries = []
    if not only_report:
        for name, start in parsed:
            args = ['--runs', str(runs), '--act', act, *(['--from', start] if start != 'start' else []), *chain_args]
            entries.append(chain_entry(name, args, options, output=chains_dir / f"{tag}-{name}.jsonl",
                                       log=chains_dir / f"{tag}-{name}.log", target=table.targets.get(name)))
    if report or only_report:
        entries.append(report_entry(tag, [name for name, _ in parsed], chains_dir, options, table))
    return entries


def report_commands(tag: str, segments: list[str], chains_dir: Path, models_dir: Optional[str],
                    table: Optional[RouteSegments] = None) -> list[list[str]]:
    """``scripts/yardstick.py report`` over the segment outputs that exist (the game start also at every milestone of
    the route's ``table``, default the main route's), then ``triforce room-stats TAG``."""
    table = table or route_segments()
    chains = []
    for name in segments:
        out = chains_dir / f"{tag}-{name}.jsonl"
        if not out.is_file() or out.stat().st_size == 0:
            continue
        target = table.targets.get(name)
        chains += ['--chain', f"{name}={out}" + (f"@{target}" if target else '')]
        if name == GAME_START:
            sequence = ''
            for milestone, room in table.milestones:
                sequence = f"{sequence},{room}" if sequence else room
                chains += ['--chain', f"{GAME_START}→{milestone}={out}@{sequence}"]
    models = ['--models-dir', models_dir] if models_dir else []
    return [[sys.executable, str(ROOT / 'scripts' / 'yardstick.py'), 'report', '--run', 'promoted', *models, *chains,
             '--output', str(chains_dir / f"{tag}-yardstick.json")],
            [sys.executable, '-m', 'triforce.cli', *models, 'room-stats', tag, '--chains-dir', str(chains_dir)]]


def report_entry(tag: str, segments: list[str], chains_dir: Path, options: Options,
                 table: Optional[RouteSegments] = None) -> Entry:
    """The yardstick report and room statistics of a tag's chains (always run; commands built at launch)."""
    def build():
        return report_commands(tag, segments, chains_dir, options.models_dir, table)
    return Entry('report', 'report', build(), parallel=1, cwd=ROOT, events=False,
                 output=chains_dir / f"{tag}-yardstick.json", fields={'tag': tag}, complete=lambda _events: {},
                 builder=build)


def teacher_entries(tag: str, judged: list, options: Options, *, runs: int, route: str, chains_dir: Path,
                    report: bool = True) -> list[Entry]:
    """A teacher's judgement (``triforce.judge``): one chain per judged scope (``judge.Judged``: its file's start, to
    its cut), written as ``<chains_dir>/<tag>-<file>.jsonl``, then (``report``) the report of a tag
    (``report_entry``) and the comparison with the baseline (``judge compare``: ``<tag>-judge.md`` / ``.json``)."""
    entries, files = [], []
    for item in judged:
        if item.scope.file in files:
            continue
        files.append(item.scope.file)
        entries.append(chain_entry(item.scope.file, item.chain_args(runs, route), options,
                                   output=chains_dir / f"{tag}-{item.scope.file}.jsonl",
                                   log=chains_dir / f"{tag}-{item.scope.file}.log"))
    if not report:
        return entries
    entries.append(report_entry(tag, files, chains_dir, options, route_segments(route)))
    markdown, numbers = chains_dir / f"{tag}-judge.md", chains_dir / f"{tag}-judge.json"
    command = [sys.executable, '-m', 'triforce.judge', 'compare', tag, '--chains-dir', str(chains_dir), '--route',
               route, '--output', str(numbers), '--markdown', str(markdown)]
    entries.append(Entry('compare', 'report', [command], parallel=1, cwd=ROOT, events=False, output=markdown,
                         fields={'tag': tag}, complete=lambda _events: {}))
    return entries


def family_names(families: str, run_id: Optional[str], models_dir: Optional[str]) -> list[str]:
    """``all``: every specialist with a promoted run (or ``run_id``), in route order; else the listed names."""
    # pylint: disable=import-outside-toplevel
    from . import _native, registry
    from .specialist import list_specialists
    if families != 'all':
        return [name for name in families.split(',') if name]
    order = list(dict.fromkeys(step['specialist'] for step in _native.route_steps(_native.DEFAULT_ROUTE)))
    names = []
    for name in list_specialists():
        try:
            run = run_id or registry.promoted_run(name, models_dir)
        except FileNotFoundError:
            continue
        if registry.checkpoint_path(name, run, models_dir).is_file():
            names.append(name)
    return sorted(names, key=lambda n: (order.index(n) if n in order else len(order), n))


def families_entries(families: str, options: Options, *, acts: list[str], run_id: Optional[str],
                     episodes_per_state: Optional[int], seed: Optional[int],
                     clips: Optional[str] = None, output_dir: Optional[Path] = None) -> list[Entry]:
    """One evaluation per family and act mode (``clips``: every evaluation's ``--clips``, None: each family's
    default; ``output_dir``: each result to ``<output_dir>/<entry>.json`` instead of the run dir)."""
    names = family_names(families, run_id, options.models_dir)
    if not names:
        raise BatchError(f"--families {families}: no specialist with a {'run ' + run_id if run_id else 'promoted run'}")
    entries = []
    for name in names:
        for act in acts:
            args = ['--specialist', name, '--act', act, *(['--run-id', run_id] if run_id else []),
                    *(['--episodes-per-state', str(episodes_per_state)] if episodes_per_state else []),
                    *(['--seed', str(seed)] if seed is not None else []),
                    *(['--clips', clips] if clips else [])]
            suffix = f"-clips{clips}" if clips else ''
            if output_dir is not None:
                args += ['--output', str(output_dir / f"{name}-{act}{suffix}.json")]
            entries.append(eval_entry((name if acts == ['model'] else f"{name}-{act}") + suffix, args, options))
    return entries


def split_entry(spec: str) -> tuple[Optional[str], list[str]]:
    """'d3: --from 3_7cs_0 --runs 100' -> ('d3', ['--from', '3_7cs_0', '--runs', '100']); no 'NAME:' -> None."""
    tokens = shlex.split(spec)
    if tokens and tokens[0].endswith(':') and not tokens[0].startswith('-') and len(tokens[0]) > 1:
        return tokens[0][:-1], tokens[1:]
    return None, tokens


# ---------------------------------------------------------------------------------------------------------- runner

class _Running:
    """A started entry: its process, the commands still to run, its console log."""

    def __init__(self, entry: Entry, stream: Path, log: Path):
        self.entry = entry
        self.stream = stream
        self.started = time.monotonic()
        self.failures = []
        if entry.builder is not None:
            entry.commands = entry.builder()
        self.commands = [list(command) for command in entry.commands]
        if entry.events and self.commands:
            self.commands[0] += ['--events', str(stream)]
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log, 'w', encoding='utf-8')  # pylint: disable=consider-using-with
        self.process = None
        self._next()

    def _next(self):
        command = self.commands.pop(0)
        self.log.write(f"$ {shlex.join(command)}\n")
        self.log.flush()
        self.process = subprocess.Popen(  # pylint: disable=consider-using-with
            command, stdout=self.log, stderr=subprocess.STDOUT, cwd=self.entry.cwd,
            env={**os.environ, 'PYTHONUNBUFFERED': '1'})

    def poll(self) -> Optional[int]:
        """None while running; else the exit code (the first non-zero one of a command sequence; every command of
        the sequence runs)."""
        code = self.process.poll()
        if code is None:
            return None
        if code != 0:
            self.failures.append(code)
        if self.commands:
            self._next()
            return None
        self.log.close()
        return self.failures[0] if self.failures else 0

    def stop(self):
        """SIGTERM, then SIGKILL after ``TERMINATE_SECONDS``."""
        self.commands = []
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(TERMINATE_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


def _tail(path: Path, lines: int = 20) -> str:
    try:
        with open(path, encoding='utf-8', errors='replace') as file:
            return ''.join(file.readlines()[-lines:])
    except OSError:
        return ''


def _fits(entry: Entry, running: list[Entry], cores: int, jobs: int) -> bool:
    """Whether ``entry`` may start next to ``running``: only family evaluations share, up to ``jobs`` of them and
    ``cores`` envs."""
    if not running:
        return True
    if entry.kind != 'eval' or any(other.kind != 'eval' for other in running):
        return False
    return len(running) < jobs and sum(other.parallel for other in running) + entry.parallel <= cores


def batch_work(entries: list[Entry]) -> dict:
    """The batch's work (``triforce.jobs``): the sum of its entries' that an earlier run hasn't measured yet (their
    ``resume``): a chain's route steps (``runner.chain_steps``) and its shape (``runner.chain_entry``, named for the
    entry: the queue learns each from its plan entry's seconds), an evaluation's episodes; a report counts nothing."""
    # pylint: disable=import-outside-toplevel
    from ._native import DEFAULT_ROUTE
    from .runner import chain_entry as queue_chain      # this module's chain_entry builds a batch entry
    chains, episodes = [], 0
    for entry in entries:
        if entry.resume is not None and entry.resume() is not None:
            continue
        if entry.kind == 'chain':
            chains.append(queue_chain(entry.fields.get('route') or DEFAULT_ROUTE, entry.total or 0, entry.parallel,
                                      entry.fields.get('start_from'), entry.fields.get('stop_at'),
                                      bool(entry.fields.get('power_on')), name=entry.name))
        elif entry.kind == 'eval':
            episodes += entry.total or 0
    return work(chain_steps=sum(chain['runs'] * chain['steps'] for chain in chains), eval_episodes=episodes,
                chains=chains)


def batch_card(entries: list[Entry], team: Optional[str], jobs: int = 1) -> Optional[dict]:
    """What the batch's graphics memory is on record by (``gpu.serving``): the networks its evaluations play and how
    many games at once, ``jobs`` of them side by side; None for reports alone."""
    from . import gpu  # pylint: disable=import-outside-toplevel
    playing = sorted({(entry.kind, entry.parallel, str(entry.fields.get('run_dir')),
                       *sorted(getattr(entry.chain, 'checkpoint', None) or ())) for entry in entries
                      if entry.kind != 'report'})
    return gpu.serving('batch', entries=playing, team=team, jobs=jobs) if playing else None


def run_batch(name: str, entries: list[Entry], *, logs_dir=None, cores: int = 1, jobs: int = 1,
              command: Optional[list] = None, say: Callable[[str], None] = print, extra: Optional[dict] = None) -> int:
    """Runs ``entries`` under one log folder (module doc); returns 0 (all ok), 1 (any failed) or 130 (stopped)."""
    # pylint: disable=too-many-arguments, too-many-locals, too-many-statements, too-many-branches
    names = [entry.name for entry in entries]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise BatchError(f"entry names appear twice: {', '.join(duplicates)} (name them 'NAME: ARGS')")
    log_dir = new_log_dir(name, logs_dir)
    console = open(log_dir / 'round.log', 'a', encoding='utf-8')  # pylint: disable=consider-using-with

    def tell(text: str):
        say(text)
        console.write(text + '\n')
        console.flush()

    streams = [log_dir / f"{_safe(entry.name)}.jsonl" for entry in entries]
    logs = [entry.log or log_dir / f"{_safe(entry.name)}.log" for entry in entries]
    plan = TrainingPlan(log_dir, name, KIND, [entry.plan_entry(stream.name, log, log_dir)
                                              for entry, stream, log in zip(entries, streams, logs)],
                        command=command, cores=cores, jobs=jobs, events='round.jsonl',
                        log='round.log', work=batch_work(entries), **(extra or {}))
    events = EventLog(log_dir / 'round.jsonl', batch=name)
    events.emit('start', entries=names, cores=cores, jobs=jobs, log_dir=str(log_dir), pid=os.getpid())
    tell(f"[batch] {name}: {len(entries)} evaluations (logs: {log_dir})")
    statuses: dict[int, str] = {}

    def finish(index: int, status: str, fields: dict, message: Optional[str] = None, log_tail: str = ''):
        entry = entries[index]
        stream = EventLog(streams[index], entry=entry.name)
        if message and status == 'failed':
            stream.emit('error', message=message, log_tail=log_tail)
        stream.emit('end', status=status, **fields, **({'message': message} if message else {}))
        plan.update_run(index, status=status, **fields, **({'error': message} if message else {}))
        events.emit('entry_end', index=index, name=entry.name, status=status, **fields)
        statuses[index] = status
        job_progress(len(statuses), len(entries), 'entries', 'entries', force=True)
        text = headline_text(fields) or message or ''
        label = 'done earlier' if fields.get('resumed') else status
        tell(f"[batch] {entry.name}: {label}" + (f" · {text}" if text else ''))

    pending = []
    for index, entry in enumerate(entries):
        done = None
        if entry.resume is not None:
            try:
                done = entry.resume()
            except Exception as error:  # pylint: disable=broad-exception-caught
                tell(f"[batch] {entry.name}: can't read the earlier result ({type(error).__name__}: {error}); "
                     f"measuring again")
        if done is None:
            pending.append(index)
            continue
        fields, stream_events = done
        stream = EventLog(streams[index], entry=entry.name)
        for kind, event in stream_events:
            stream.emit(kind, **event)
        finish(index, 'ok', {**fields, 'resumed': True, 'output': str(entry.output)})

    running: dict[int, _Running] = {}
    previous = signal.getsignal(signal.SIGTERM)
    installed = False
    try:
        try:
            signal.signal(signal.SIGTERM, _interrupt)
            installed = True
        except ValueError:          # not the main thread
            pass
        while pending or running:
            while pending and _fits(entries[pending[0]], [running[i].entry for i in running], cores, jobs):
                index = pending.pop(0)
                entry = entries[index]
                plan.update_run(index, status='evaluating')
                events.emit('entry_start', index=index, name=entry.name, kind=entry.kind)
                try:
                    if entry.prepare is not None:
                        entry.prepare()
                    running[index] = _Running(entry, streams[index], logs[index])
                    tell(f"[batch] {entry.name}: started ({shlex.join(running[index].process.args)})")
                except Exception as error:  # pylint: disable=broad-exception-caught
                    finish(index, 'failed', {}, f"{type(error).__name__}: {error}", traceback.format_exc())
            time.sleep(POLL_SECONDS)
            for index in list(running):
                job = running[index]
                code = job.poll()
                if code is None:
                    continue
                del running[index]
                fields = {'wall_seconds': round(time.monotonic() - job.started, 1),
                          'output': None if job.entry.output is None else str(job.entry.output)}
                if code != 0:
                    finish(index, 'failed', fields, f"exit code {code} (log {logs[index]})", _tail(logs[index]))
                    continue
                try:
                    fields.update(job.entry.complete(_stream_events(streams[index])) if job.entry.complete else {})
                except Exception as error:  # pylint: disable=broad-exception-caught
                    finish(index, 'failed', fields, f"{type(error).__name__}: {error}", _tail(logs[index]))
                    continue
                finish(index, 'ok', fields)
                if job.entry.kind == 'report':
                    _print_report(logs[index], tell)
    except KeyboardInterrupt as stop:
        message = f"stopped ({stop or 'interrupt'})"
        for index, job in list(running.items()):
            job.stop()
            finish(index, 'interrupted', {'wall_seconds': round(time.monotonic() - job.started, 1)}, message)
        for index in pending:
            finish(index, 'interrupted', {}, message)
        events.emit('end', status='interrupted', message=message)
        plan.finish('interrupted')
        console.close()
        return EXIT_INTERRUPTED
    finally:
        if installed:
            signal.signal(signal.SIGTERM, previous)
    failed = [entries[i].name for i, status in sorted(statuses.items()) if status != 'ok']
    status = 'failed' if failed else 'completed'
    events.emit('end', status=status, **({'failed': failed} if failed else {}))
    plan.finish(status, **({'error': f"failed: {', '.join(failed)}"} if failed else {}))
    tell(f"[batch] {name}: {status}" + (f" ({', '.join(failed)} failed)" if failed else '') + f"  (logs: {log_dir})")
    console.close()
    return 1 if failed else 0


def _interrupt(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _print_report(log: Path, tell: Callable[[str], None]):
    """The report's chain table onward (what ``r56_chains.sh report`` printed)."""
    lines = _tail(log, 10_000).splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('| segment')), None)
    for line in lines[start:] if start is not None else []:
        if not line.startswith('$ '):
            tell(line)


# ------------------------------------------------------------------------------------------------------------- CLI

class _Ordered(argparse.Action):
    """Appends (option, value) to ``args.entries`` so explicit entries keep their command-line order."""

    def __call__(self, parser, namespace, values, option_string=None):
        items = getattr(namespace, 'entries', None) or []
        namespace.entries = [*items, (self.dest, values)]


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    from . import registry  # pylint: disable=import-outside-toplevel
    parser = argparse.ArgumentParser(prog='triforce eval-batch', description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split('\n\n', 1)[1])
    parser.add_argument('name', help="the batch's name: its log folder and the training GUI's group")
    parser.add_argument('--chain', action=_Ordered, metavar="'[ENTRY:] ARGS'", help="a triforce eval-chain entry")
    parser.add_argument('--evaluate', action=_Ordered, metavar="'[ENTRY:] ARGS'", help="a triforce evaluate entry")
    parser.add_argument('--chains', action=_Ordered, metavar='TAG', help="the chain segments of TAG, then the report")
    parser.add_argument('--families', action=_Ordered, metavar='all|a,b,c',
                        help="the evaluation of each family's promoted run (or --run-id)")
    chains = parser.add_argument_group('--chains')
    chains.add_argument('--act', type=registry.act_argument(), default=registry.MODEL_ACT,
                        help="act mode of the segments (model, the default: each model's act file; or an act mode)")
    chains.add_argument('--runs', type=int, default=120, help="runs per segment (seeds 0..N-1)")
    chains.add_argument('--route', default=None,
                        help=f"the route of the segments (default {registry.MAIN_ROUTE}, registry.MAIN_ROUTE): its "
                             "segment table and promoted runs")
    chains.add_argument('--segments', default=None,
                        help="NAME:START ... (START a state or 'start'; default the route's, ROUTE_SEGMENTS)")
    chains.add_argument('--chains-dir', type=Path, default=None, help="default <repo>/target/r56-chains")
    chains.add_argument('--chain-args', default='', help="more eval-chain arguments for every segment")
    chains.add_argument('--no-report', action='store_true', help="the segments only")
    chains.add_argument('--report-only', action='store_true', help="only the report (of the outputs that exist)")
    families = parser.add_argument_group('--families')
    families.add_argument('--acts', default='model', help=f"comma-separated: model or an {registry.ACT_HELP}")
    families.add_argument('--run-id', default=None, help="evaluate this run of every family instead of the promoted")
    families.add_argument('--episodes-per-state', type=int, default=None, help="default evaluate's (100)")
    families.add_argument('--seed', type=int, default=None, help="default evaluate's (0)")
    families.add_argument('--clips', choices=('on', 'off', 'both'), default=None,
                          help="every evaluation's clips switch states (default each family's: both for clips on)")
    families.add_argument('--output-dir', type=Path, default=None,
                          help="write each evaluation to DIR/<specialist>-<act>[-clips<mode>].json, not into the "
                               "run dir")
    parser.add_argument('--parallel', type=int, default=None,
                        help="core budget (default every core), and the games a chain plays at once unless its ARGS "
                             "set --parallel (default eval-chain's)")
    parser.add_argument('--eval-parallel', type=int, default=4,
                        help="envs of each family evaluation unless its ARGS set --parallel")
    parser.add_argument('--jobs', type=int, default=1,
                        help="family evaluations side by side (within --parallel envs); chains always run alone")
    parser.add_argument('--redo', action='store_true', help="measure entries again that an earlier run measured")
    parser.add_argument('--logs-dir', default=None, help=f"event logs root (default ${LOGS_DIR_ENV} or <repo>/logs)")
    parser.add_argument('--models-dir', default=None)
    parser.add_argument('--teacher-aid', action='store_true',
                        help="allow a teacher aid (+spoil, docs/spoil-aid.md; +hits, docs/rust-actor.md \"The hit "
                             "aid\"; test tools for teachers) in an --evaluate entry or --acts; a chain never carries one")
    parser.add_argument('--team', default=None,
                        help="the store's team every entry plays (NAME, current, NAME+SLOT=RUN...); chain outputs "
                             "default to the job's folder of the store and every chain is filed by the job")
    parser.add_argument('--allow-unplayed', action='store_true',
                        help="an override (the team's +SLOT=RUN or +@GROUP=RUN, a chain's --checkpoint) whose family "
                             "plays no step of any chain naming it is meant (eval-chain --allow-unplayed, for every "
                             "chain: a teacher batch's --with); one whose family plays there by another slot is "
                             "refused all the same")
    teacher = parser.add_argument_group('--teacher (triforce.judge)')
    teacher.add_argument('--teacher', action='append', default=[], metavar='GROUP=FAMILY/RUN[@itN|@latest]',
                         help="judge a teacher: --base with the run in every slot of the group's families, chained "
                              "(--runs each) on every scope its families play, from the previous triforce and from "
                              "the entrance, then the report and the comparison with the baseline (repeatable); "
                              "@itN / @latest: the run's numbered checkpoint as its own sealed run FAMILY/RUN-itNNNNNN "
                              "(store.checkpoint_run: made when missing, the run itself only read)")
    teacher.add_argument('--base', default=None, help="the team the teacher joins (default: current)")
    teacher.add_argument('--with', dest='with_', action='append', default=[], metavar='GROUP=FAMILY/RUN[@itN|@latest]',
                         help="another group's run in its slots too, not judged (repeatable): a teacher judged beside "
                              "the walkers' best checkpoint")
    teacher.add_argument('--dungeons', default=None, metavar='dN,...',
                         help="judge only these dungeons' scopes (default every one the group plays in)")
    teacher.add_argument('--scopes', default=None, metavar='SCOPE,...',
                         help="judge only these scopes (the plan's 'scope' column: to-d3, d3, ...); with "
                              "--no-report, one chain a job")
    teacher.add_argument('--plan', action='store_true',
                         help="print the scopes, the team spec and the chain commands; run nothing")
    teacher.add_argument('--allow-unhealthy-teacher', action='append', default=[], metavar='GROUP',
                         help="play a --teacher or --with run whose checkpoint its health check flags (taken after a "
                              "collapse, triforce.lab.health; refused otherwise); recorded in the batch's plan")
    return parser


def resolve_checkpoints(teachers: list[str], make: bool) -> tuple[list[str], list[dict]]:
    """``GROUP=FAMILY/RUN@itN`` (or ``@latest``) items as ``GROUP=FAMILY/RUN-it<NNNNNN>`` (``store.checkpoint_run``:
    made when ``make`` and missing), the others as given; returns (the items, each checkpoint's record with
    ``group`` and ``given``)."""
    from . import paths, store  # pylint: disable=import-outside-toplevel
    items, resolved = [], []
    for item in teachers:
        group, sep, run = item.partition('=')
        text, iteration = store.split_checkpoint(run) if sep else (run, None)
        if iteration is not None:
            try:
                found = store.checkpoint_run(store.parse_run(text), iteration, make=make)
            except (store.StoreError, paths.MissingError) as error:
                raise BatchError(f"--teacher {item}: {error}") from None
            resolved.append({'group': group, 'given': run, **found})
            item = f"{group}={found['run']}"
        items.append(item)
    return items, resolved


def checkpoint_text(record: dict) -> str:
    """One line for a teacher played from a numbered checkpoint (``resolve_checkpoints``' record)."""
    steps = f", {record['steps']:,} steps" if record.get('steps') is not None else ''
    state = ('exists' if record['exists'] else 'made now' if record['made'] else
             f"would be made: {record['weights']} from the {record['parent_status']} run")
    return (f"teacher {record['group']}: {record['given']} is {record['run']} (iteration {record['iteration']} of "
            f"{record['parent']}{steps}; sha1 {record['checkpoint_sha1'][:12]}; {state})")


def prepare_teacher(args):
    """``--teacher``: sets ``args.team`` (``BASE+@GROUP=FAMILY/RUN...``, ``--with``'s groups after the teacher's),
    ``args.judged`` (``judge.teacher_plan``, the teacher's groups alone), ``args.teacher_route`` and
    ``args.checkpoints`` (a run named by a numbered checkpoint: its sealed run, made here unless only planned:
    ``--plan`` or the queue's dry call); BatchError for a wrong one."""
    from . import jobs, judge  # pylint: disable=import-outside-toplevel
    args.judged, args.checkpoints, args.teacher_health = None, [], {}
    if not args.teacher:
        if args.base or args.plan or args.dungeons or args.scopes or args.with_:
            raise BatchError("--base, --dungeons, --scopes, --with and --plan go with --teacher")
        return
    if args.team:
        raise BatchError("--teacher plays --base with the teacher in its slots: give --base, not --team")
    try:
        route, groups = judge.teacher_families(args.teacher)
        if args.with_:
            with_route, with_groups = judge.teacher_families(args.with_)
            if with_route != route or set(with_groups) & set(groups):
                raise ValueError(f"--with {' '.join(args.with_)}: other groups of {route} than the teachers' "
                                 f"({', '.join(groups)})")
    except ValueError as error:
        raise BatchError(str(error)) from None
    args.judged = judge.teacher_plan(sorted({family for families in groups.values() for family in families}), route)
    try:
        args.judged = judge.select_scopes(args.judged, args.dungeons, args.scopes)
    except ValueError as error:
        raise BatchError(str(error)) from None
    if not args.judged:
        raise BatchError(f"--teacher: no family of {', '.join(groups)} plays a step of {route}")
    args.teacher_health = check_teacher_health(args, {**groups, **(with_groups if args.with_ else {})}, route)
    make = not args.plan and not os.environ.get(jobs.JOB_ESTIMATE_ENV)
    args.teacher, args.checkpoints = resolve_checkpoints(args.teacher, make=make)
    args.with_, more = resolve_checkpoints(args.with_, make=make)
    args.checkpoints += more
    args.team = judge.teacher_spec(args.base or 'current', args.teacher + args.with_)
    args.teacher_route = route


def teacher_checkpoint(run: str) -> Path:
    """The weights ``FAMILY/RUN[@itN|@latest]`` plays: the run's ``ckpt.pt``, or its numbered checkpoint's (``@latest``:
    the newest written one), read where the store keeps them (no checkpoint run made)."""
    from . import paths, store  # pylint: disable=import-outside-toplevel
    text, iteration = store.split_checkpoint(run)
    try:
        folder = Path(store.get_run(store.parse_run(text))['path'])
    except paths.MissingError as error:
        raise BatchError(f"--teacher {run}: {error}") from None
    if iteration is None:
        return folder / store.CHECKPOINT
    numbered = sorted(p for p in (folder / 'checkpoints').glob('it*') if (p / store.CHECKPOINT).is_file())
    if iteration == 'latest':
        if not numbered:
            raise BatchError(f"--teacher {run}: no numbered checkpoint in {folder / 'checkpoints'}")
        return numbered[-1] / store.CHECKPOINT
    return folder / 'checkpoints' / f'it{int(iteration):06d}' / store.CHECKPOINT


def check_teacher_health(args, groups: dict, route: str) -> dict:
    """Every ``--teacher`` and ``--with`` run's health for its group's families (``lab.health.check_teachers``,
    before any checkpoint run is made; a line each): a ``--teacher`` checkpoint taken after a collapse is refused
    (BatchError) unless ``--allow-unhealthy-teacher GROUP`` names its group (``judge checkpoints`` does for the
    checkpoints it measures); a ``--with`` run is only reported (it is played beside the judged teacher, not judged).
    The records go into the batch's plan (``teacher_health``)."""
    from .lab import health  # pylint: disable=import-outside-toplevel
    judged = dict(item.partition('=')[::2] for item in args.teacher)
    beside = dict(item.partition('=')[::2] for item in args.with_)
    families = {group: [name for family in groups[group] for name in (family, f'{family}@{route}')]
                for group in [*judged, *beside]}
    try:
        health.check_allowed(args.allow_unhealthy_teacher, judged)
        records = health.check_teachers({group: str(teacher_checkpoint(run)) for group, run in judged.items()},
                                        args.allow_unhealthy_teacher, 'eval-batch --teacher', families)
        records.update(health.check_teachers({group: str(teacher_checkpoint(run)) for group, run in beside.items()},
                                             (), 'eval-batch --with', families, refuse_flagged=False))
    except health.Unhealthy as error:
        raise BatchError(str(error)) from None
    return records


def _pending(args) -> bool:
    """A teacher's checkpoint run is not made yet (``--plan``, the queue's dry call): its team cannot resolve."""
    return any(not record['exists'] and not record['made'] for record in getattr(args, 'checkpoints', None) or [])


def print_plan(args, entries: list[Entry], tell: Callable[[str], None] = print):
    """``--plan``: the scopes, each teacher played from a numbered checkpoint (its sealed run, existing or to be
    made), the team spec (its slots changed) and each entry's commands."""
    from . import judge, store  # pylint: disable=import-outside-toplevel
    tell(f"# {args.name}: {', '.join(args.teacher)} on {args.teacher_route}, {args.runs} runs a chain\n")
    tell('\n'.join(judge.plan_text(args.judged)) + '\n')
    for record in args.checkpoints:
        tell(checkpoint_text(record))
    tell(f"team: {args.team}")
    if _pending(args):
        changed = sorted({key for item in args.teacher + args.with_
                          for key in store.group_slots(item.partition('=')[0])})
    else:
        changed = sorted(store.effective_team(args.team)['overrides'])
    tell(f"  {len(changed)} slots changed: {', '.join(changed)}\n")
    for entry in entries:
        for command in entry.commands:
            tell(f"{entry.name}: TRIFORCE_TEAM={shlex.quote(args.team)} {shlex.join(str(c) for c in command)}")


def build_entries(args, team: Optional[str] = None, output_root: Optional[Path] = None) -> list[Entry]:
    """The batch's entries in command-line order (``team`` / ``output_root``: ``Options``'); raises BatchError (or
    argparse's SystemExit) when one is wrong."""
    # pylint: disable=import-outside-toplevel
    from . import registry
    from .room_stats import CHAINS_DIR
    options = Options(args.name, args.parallel or CORES, args.eval_parallel, args.models_dir, args.redo, team,
                      output_root, chain_games=args.parallel)
    entries = []
    if getattr(args, 'judged', None):
        entries += teacher_entries(args.name, args.judged, options, runs=args.runs, route=args.teacher_route,
                                   chains_dir=Path(args.chains_dir or CHAINS_DIR).resolve(),
                                   report=not args.no_report)
    check_teacher_aids(args)
    for kind, value in getattr(args, 'entries', None) or []:
        if kind == 'chain':
            entries.append(chain_entry(*split_entry(value), options))
        elif kind == 'evaluate':
            entries.append(eval_entry(*split_entry(value), options))
        elif kind == 'chains':
            entries += chains_entries(value, options, act=args.act, runs=args.runs, segments=args.segments,
                                      chains_dir=Path(args.chains_dir or CHAINS_DIR).resolve(),
                                      chain_args=shlex.split(args.chain_args), report=not args.no_report,
                                      only_report=args.report_only, route=args.route)
        else:
            try:
                acts = [registry.parse_act(act, allow_model=True) for act in args.acts.split(',') if act]
            except ValueError as error:
                raise BatchError(f"--acts {args.acts}: {error}") from None
            if not acts:
                raise BatchError(f"--acts {args.acts}: no act mode")
            output_dir = None if args.output_dir is None else args.output_dir.resolve()
            if output_dir is not None:
                output_dir.mkdir(parents=True, exist_ok=True)
            entries += families_entries(value, options, acts=acts, run_id=args.run_id,
                                        episodes_per_state=args.episodes_per_state, seed=args.seed, clips=args.clips,
                                        output_dir=output_dir)
    if not entries:
        raise BatchError("nothing to run: give --chains, --families, --chain, --evaluate or --teacher")
    return entries


def check_teacher_aids(args):
    """The teacher aids (``+spoil``, ``+hits``) are for teachers and tests, never a version's games (the owner's rule of
    Dec 12; the lead, Dec 22; ``docs/spoil-aid.md``): a chain entry with one is refused (a chain doesn't carry it), an
    ``--evaluate`` entry or ``--acts`` with one unless ``--teacher-aid``. Raises BatchError."""
    from .registry import AID_REFUSED, teacher_aid_act  # pylint: disable=import-outside-toplevel
    if teacher_aid_act(args.act):
        raise BatchError(f"--act {args.act}: {AID_REFUSED}; a chain doesn't carry them")
    for kind, value in getattr(args, 'entries', None) or []:
        words = value.split() if isinstance(value, str) else []
        if not any(teacher_aid_act(word.split('=', 1)[-1]) for word in words):
            if not (kind == 'families' and any(teacher_aid_act(a) for a in args.acts.split(','))):
                continue
        if kind in ('chain', 'chains'):
            raise BatchError(f"--{kind} {value}: {AID_REFUSED}; a chain doesn't carry them")
        if not args.teacher_aid:
            raise BatchError(f"--{kind} {value}: {AID_REFUSED}; give --teacher-aid to evaluate a teacher with one")


def main(argv=None) -> int:
    """``triforce eval-batch``: 0 every evaluation ok, 1 any failed, 2 a batch that can't run, 130 stopped."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if min(CORES if args.parallel is None else args.parallel, args.eval_parallel, args.jobs) < 1:
        print("triforce eval-batch: error: --parallel, --eval-parallel and --jobs must be >= 1", file=sys.stderr)
        return 2
    try:
        from . import registry, store  # pylint: disable=import-outside-toplevel
        prepare_teacher(args)
        if args.plan:
            print_plan(args, build_entries(args))
            return 0
        for record in args.checkpoints:
            print(checkpoint_text(record), flush=True)
        if not _pending(args):      # pending only in the queue's dry call, which ends in announce
            registry.use_team(args.team, args.models_dir)
        entries = build_entries(args)
        if not _pending(args):
            check_chain_scopes(entries, args.models_dir, args.allow_unplayed)
        announce('batch', batch_work(entries), args.name, batch_card(entries, args.team, args.jobs))
        team = registry.team_in_use(args.models_dir)
        if team is not None:      # the job's turn has come: its folder in the store holds the outputs
            entries = build_entries(args, team['name'], store.output_dir('batches'))
        return run_batch(args.name, entries, logs_dir=args.logs_dir, cores=args.parallel or CORES, jobs=args.jobs,
                         command=[sys.executable, '-m', 'triforce.eval_batch', *argv],
                         extra={'models_dir': args.models_dir, **({'team': team['name']} if team else {}),
                                **({'teacher_health': args.teacher_health} if args.teacher_health else {})})
    except (BatchError, store.StoreError) as error:
        print(f"triforce eval-batch: error: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
