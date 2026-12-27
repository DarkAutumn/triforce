"""Whole-game arrivals of a named model (2.0.3.0; the owner, Dec 3: "teachers may also start from arrivals harvested
from the previous model's whole games (real states from real play), the share a task setting, and segment
measurements are also reported from typical whole-game arrivals").

    python -m triforce.arrivals harvest --model NAME [--replays DIR ...] --out DIR [--per-door 300] [--jobs 8]
    python -m triforce.arrivals check DIR [--model NAME] [--route d3first]
    python -m triforce.arrivals validate DIR [--jobs 8]
    python -m triforce.arrivals plan NAME --team TEAM --arrivals SET [--runs 300] [--first-seed 1000] [--segments d7,..]
    python -m triforce.arrivals compare [--dir DIR | --pair SEG=SAVED.jsonl,ARRIVALS.jsonl ...] [--out FILE.md]

**An arrival** is the machine on the last frame before a room entry, as a chain's ``--harvest`` saves it (a
pre-entry state: the game has not yet made the room's monsters), holding the hearts, bombs, keys and room memory a
whole game really brought to that door. ``harvest`` (a job of the queue) takes them from the model's recorded whole
games, playing no game again: every replay of ``--replays`` (default: the landed version NAME's official 1000-run
measurement from power on, ``<store>/replays/NAME/1000/route-po``) is played once on the emulator alone
(``_native.replay_arrivals``), and the entries by the route's own exit are written as
``DIR/<family>/[<ns>_]<door>_h<seed>_<n>.state``, the layout the training pool (``harvested_fraction``,
``harvested_states``) and a chain's ``--arrivals`` read. Only whole games from console power on are taken (M24: the
scopes from saved states brought 8 bombs to Digdogger where the whole game brings 4), and only states today's route
can be in (Link's pieces and items the route's on that step, the route's heart containers); at most ``--per-door``
a door (0: all), by a hash of seed and room index, so the choice does not depend on the order of the files. A
state is written only when its machine holds the hearts the visit's record says Link came in with: a replay this
emulator no longer plays as it was recorded writes nothing (``left_out`` REPLAY, DIVERGED), never a wrong state.

**The door** of an arrival is what the run's own record says (``run_arrivals``: the room, the side Link crossed
into it from the room before, the visit counted along the run), never the door today's route has at the step number
the record holds: the games were played on the route as it was then (2.0.2.0's had 0x47's heart and Dungeon 9's ring
stretch; route65 takes them out and every later step number shifts). ``RouteMap`` reads the games' route from their
arrivals, files each under today's door where the two routes agree, and leaves out every arrival after the first
place they part (``AFTER_THE_CHANGE``), with the other reasons, counted in the manifest's ``left_out`` and
``mapping`` (the doors so left without arrivals: ``mapping.unfitted``). ``python -m triforce.chain_hp --model``
places the fitted table's arrivals the same way.

**The manifest** ``DIR/harvest.json`` says what the states are of: the model's name, the replays (folder, count,
seeds, the networks and code that played them), the code that harvested, the doors with their counts and mean
hearts and bombs, what was left out and why, and the identity they were last validated against (the route's steps,
the walk, the state format). ``check`` (and every reader: ``inputs.check_harvested`` for a training,
``eval-chain --arrivals`` for a measurement) refuses a set whose model is not the one named, whose route is
another, or whose identity is not today's (M2, M3: a harvest outlives the route and the walk it was made on, and
nothing said so). ``validate`` (a job) checks every state against today's route again, moves the ones it cannot be
in to ``DIR/invalid/`` and writes today's identity; a state file of another format cannot be validated: harvest
again with this code.

**The two-way measurement.** ``eval-chain --from STATE --arrivals SET`` starts each run from one of SET's arrivals
at STATE's door, the run's by its seed alone (``_native.arrival_index``), instead of from the saved state; ``plan``
prints the queue command that plays every segment of the route's table both ways (``<segment>`` and
``<segment>-arrivals``), and ``compare`` reads the two files of each segment and prints them side by side: the
runs that finished from each start, the difference, and the hearts and bombs each start held.
"""

import argparse
import hashlib
import json
import math
import os
import shlex
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from typing import Optional

from . import _native, jobs, paths
from .events import write_json_atomic

MANIFEST = 'harvest.json'
FORMAT = 1
PER_DOOR = 300
INVALID = 'invalid'
WHOLE = 'route-po'              # a landed version's whole games from power on (``land.WHOLE``)
ARRIVALS_SUFFIX = '-arrivals'   # the entry of a segment played from arrivals (``plan``, ``compare``)
# What a run must have held at a door for a measurement from its arrivals to be called typical.
MIN_ARRIVALS = _native.MIN_HARVESTED_ENTRY
SIDE_OF_ENTRY = {'cave': 'c', 'recorder': 'r'}


class ArrivalsError(Exception):
    """A set of arrivals that can't be made, or that a reader must not use (the message says why)."""


# ------------------------------------------------------------------------------------------------ doors, identity

def door_name(level: int, room: int, in_cave: bool, entry: str, visit: int) -> str:
    """A door as a start state's stem names it (``env::start_states::StateName::stem``): '7_1bw', '0_2fcave',
    '0_37c_v2'; ``entry`` the side as a route step's ``entry`` names it."""
    side = 'cave' if in_cave else SIDE_OF_ENTRY.get(entry, entry.lower())
    return f"{level}_{room:02x}{side}" + (f"_v{visit}" if visit > 1 else '')


def door_of_step(step: dict) -> str:
    """A route step's door (``door_name`` of its room, entry and route visit)."""
    return door_name(step['level'], step['room'], step['in_cave'], step['entry'], step['visit'])


def route_identity(route: str) -> str:
    """What makes a route's doors and their order: the SHA-256 of every step's index, room, entry, exit, visit, way
    and family. A harvest or a fitted table made under another is of another route (a comment edit in routes.yaml
    changes nothing here)."""
    steps = [[s['index'], s['level'], s['room'], s['in_cave'], s['entry'], s['exit'], s['visit'], s['way'],
              s['specialist']] for s in _native.route_steps(route)]
    return hashlib.sha256(json.dumps(steps).encode()).hexdigest()


def walk_identity(route: str, states_dir=None) -> str:
    """The walk ``route``'s start states were made by: the SHA-256 of its entries in ``entry_states.json`` ('' without
    any). Another route's walk changes nothing here: the 100% route's landing made any%'s harvest and table stale
    while the whole file was the identity (Dec 26)."""
    path = Path(states_dir or paths.STATES_DIR) / 'entry_states.json'
    entries = json.loads(path.read_bytes()) if path.is_file() else []
    own = sorted((e for e in entries if e.get('route') == route), key=lambda e: e['file'])
    return hashlib.sha256(json.dumps(own, sort_keys=True).encode()).hexdigest() if own else ''


def state_format(data: bytes) -> Optional[int]:
    """A state file's ``TFZSTATE`` version (``zcore::state_file``: the u16 after the magic), None for other bytes."""
    return int.from_bytes(data[8:10], 'little') if data[:8] == b'TFZSTATE' and len(data) >= 10 else None


def identity(route: str, states_dir=None) -> dict:
    """Today's identity for ``route``: its steps, the walk, and the state format this code writes
    (``_native.STATE_VERSION``), not the walked start states' header: an older format this code reads decodes to the
    same machine (a version 6 start state on version 7 code), so a harvest made by this code stands beside them, and
    one made by code writing another format is refused."""
    return {'route': route, 'route_steps_sha256': route_identity(route),
            'entry_states_sha256': walk_identity(route, states_dir), 'tfzstate': _native.STATE_VERSION}


IDENTITY_WORDS = {'route_steps_sha256': "the route's steps", 'entry_states_sha256': 'the walk (entry_states.json)',
                  'tfzstate': 'the state file format'}


def stale(found: dict, today: dict) -> list[str]:
    """What of ``found`` (an identity a harvest or a table recorded) is not ``today``'s, in words."""
    return [words for key, words in IDENTITY_WORDS.items() if found.get(key) != today.get(key)]


# ------------------------------------------------------------------------------------------------ arrivals by door

# Why a room a run entered is no arrival of a fit or a harvest (``run_arrivals``, ``RouteMap.place``): the counts are
# printed and kept with what was made, so nothing is dropped without a word.
NOT_BY_THE_ROUTE = "entered by no route exit (the visit before ended otherwise: a wrong exit, a retreat)"
NO_SIDE = "a jump into the room, no side crossed (a Wallmaster's drag)"
NO_STEP = "no route step recorded"
OFF_ITS_STEP = "another room or side than most runs entered at its recorded step"
AFTER_THE_CHANGE = "after the route change (the chains' route is not today's from there on)"


def _room(record: dict) -> tuple:
    return record['level'], int(record['room'], 16), bool(record['in_cave'])


def run_arrivals(records: list) -> tuple[list[dict], Counter]:
    """One run's arrivals, keyed by what the run's own record says, never by a step number of today's route
    (``records``: its room records in order, a chain jsonl's ``rooms`` or a replay's VISIT records):
    ``{'record', 'step', 'room', 'entry', 'visit', 'door'}`` each. ``room`` is (level, room, in cave), ``entry`` the
    side Link crossed into it from the run's room before (``_native.room_entry``), ``visit`` the visit counted along
    the run (its entries into the room from that side by the route's exit so far; a return under the same step, after
    a retreat, is the same visit) and ``door`` their name (``door_name``); ``step`` is the number the run's own route
    gave its step there, which ``RouteMap`` places on today's route. An arrival is a room entered by the route's own
    exit from the room before (that visit ended ``exit-correct``); a run's first room (its start) and the milestone it
    ends on (family ``-``) are none. Also returns the rooms left out, by reason."""
    seen: dict = {}
    out, left_out = [], Counter()
    for before, record in zip(records, records[1:]):
        if record.get('specialist') == '-':
            continue
        if before.get('outcome') != 'exit-correct':
            left_out[NOT_BY_THE_ROUTE] += 1
            continue
        room = _room(record)
        entry = _native.room_entry(_room(before), room)
        if entry is None:
            left_out[NO_SIDE] += 1
            continue
        step = record.get('step')
        visits, last = seen.get((room, entry), (0, None))
        if step is None or step != last:
            visits += 1
        seen[(room, entry)] = (visits, step)
        out.append({'record': record, 'step': step, 'room': room, 'entry': entry, 'visit': visits,
                    'door': door_name(*room, entry, visits)})
    return out, left_out


class RouteMap:
    """Where the arrivals (``run_arrivals``) of chains played on a route as it was then fall on ``route`` today. The
    chains' route is read from the arrivals themselves: at each step number it gave, the room and side most of its
    runs entered there. Today's route must enter the same rooms from the same sides in the same order: the numbers may
    all be shifted by one constant (a route with steps more or fewer before the chains' first arrival; the first
    numbered door fixes it, at the nearest step of today's route entering that room from that side), and from the first
    number at which today's route enters another room or side, or none, the chains played another route (route65:
    0x47's heart and Dungeon 9's ring stretch left out, so every step from 0x48's on shifts and the hearts after it
    were lost on a road today's route no longer takes): every arrival from there on is left out
    (``AFTER_THE_CHANGE``), never filed under the door today's route has at that number, and today's doors from there
    on are ``unfitted`` with that reason. An arrival before it is filed under today's door at its place (the name
    today's start states give it)."""

    def __init__(self, route: str, arrivals: list):
        self.route, self.steps = route, _native.route_steps(route)
        votes, visits = defaultdict(Counter), defaultdict(Counter)
        for arrival in arrivals:
            if arrival['step'] is not None:
                votes[arrival['step']][(arrival['room'], arrival['entry'])] += 1
                visits[arrival['step']][arrival['visit']] += 1
        # The chains' route: its step number -> (room, side) most of its runs entered there.
        self.recorded = {step: max(sorted(counts), key=counts.__getitem__) for step, counts in votes.items()}
        base = lambda room, entry: door_name(*room, entry, 1)
        today = [base((s['level'], s['room'], s['in_cave']), s['entry']) for s in self.steps]
        self.offset, self.change, agreed = None, None, 0
        for step in sorted(self.recorded):
            door = base(*self.recorded[step])
            if self.offset is None:
                visit = visits[step].most_common(1)[0][0]
                near = sorted((abs(t - step), self.steps[t]['visit'] != visit, t)
                              for t, name in enumerate(today) if name == door)
                if near:
                    self.offset = near[0][2] - step
            at = step + (self.offset or 0)
            if self.offset is None or not 0 <= at < len(today) or today[at] != door:
                # Today's doors from the step after the last one the two routes agree on have no arrival of these
                # chains (``unfitted``).
                self.change = {'step': step, 'door': door, 'today': door_of_step(self.steps[at])
                               if self.offset is not None and 0 <= at < len(today) else None, 'from': agreed}
                break
            agreed = at + 1

    def place(self, arrival: dict) -> tuple[Optional[str], Optional[str]]:
        """(today's door, None) for an arrival filed there, else (None, why it is left out)."""
        step = arrival['step']
        if step is None:
            return None, NO_STEP
        if self.change is not None and step >= self.change['step']:
            return None, AFTER_THE_CHANGE
        if (arrival['room'], arrival['entry']) != self.recorded[step]:
            return None, OFF_ITS_STEP
        return door_of_step(self.steps[step + self.offset]), None

    def unfitted(self) -> dict:
        """Today's doors no arrival may be filed under, each with why: those the route reaches only after the change
        (all of them when the chains' first door is none of today's)."""
        if self.change is None:
            return {}
        start = self.change['from']
        before = {door_of_step(s) for s in self.steps[:start]}
        why = (f"{AFTER_THE_CHANGE}: the chains' route parts from today's at today's step {start} (at their step "
               f"{self.change['step']} they entered {self.change['door']}, where today's route enters "
               f"{self.change['today'] or 'nothing'})")
        return {door: why for door in sorted({door_of_step(s) for s in self.steps[start:]} - before)}

    def describe(self, left_out: Counter) -> dict:
        """What a fit or a harvest records of the placing: the shift, the change (None: the chains' route is today's
        all through), the arrivals left out by reason and the doors left unfitted."""
        return {'offset': self.offset, 'route_change': self.change, 'left_out': dict(sorted(left_out.items())),
                'unfitted': self.unfitted()}


# ------------------------------------------------------------------------------------------------ the manifest

def read_manifest(root) -> Optional[dict]:
    """``root/harvest.json``, None without one."""
    path = Path(root) / MANIFEST
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def harvest_model(task: dict) -> Optional[str]:
    """The model a task's harvested folder must be a harvest of (``task``: its ``to_dict()``): ``harvested_from``
    where it names one (a harvest of another model than its fitted table's), else ``arrivals_from``."""
    named = task.get('harvested_from')
    return named if named is not None else task.get('arrivals_from')


def harvest_problems(root, model: Optional[str] = None, routes: Optional[list] = None) -> list[str]:
    """Why a reader must not use the harvest in ``root``, as lines (none: use it). ``model``: the model the reader
    names as the source of its arrivals (a task's ``harvest_model``; None: not named); ``routes``: the routes whose
    states the reader draws (None: any). A folder without a manifest is refused only for a reader that names a
    model: a chain's own ``--harvest`` writes none (a PPO arm's own arrivals), and what made it is then unknown."""
    manifest = read_manifest(root)
    if manifest is None:
        if model is None:
            return []
        return [f"{root} has no {MANIFEST}: nothing says which model's games its states are of, and the task names "
                f"{model!r} (make it with `python -m triforce.arrivals harvest --model {model} --out DIR`)"]
    problems = []
    if model is not None and manifest.get('model') != model:
        problems.append(f"{root} was harvested from {manifest.get('model')!r}, and the task names {model!r} as the "
                        f"model its arrivals come from")
    route = manifest.get('route')
    if routes is not None and route not in routes:
        problems.append(f"{root} was harvested on route {route!r}, and the reader draws the states of {routes}")
    try:
        differs = stale(manifest.get('validated') or {}, identity(route))
    except _native.ConfigError as error:
        return problems + [f"{root}: {error}"]
    if differs:
        problems.append(f"{root} was last validated against another {' and '.join(differs)} than this checkout's "
                        f"(M2, M3): check every state again with `python -m triforce.arrivals validate {root}` (a "
                        f"queue job; a state file of another format cannot be: harvest again with this code)")
    return problems


def door_states(root, route: str, start_state: str) -> tuple[list[str], dict, str]:
    """The arrival states of the harvest in ``root`` at the door of ``start_state`` (a start state of ``route``, as
    ``eval-chain --from`` names it): (their paths sorted by name, the manifest, the door). Raises ``ArrivalsError``
    for a harvest a measurement must not use (``harvest_problems``; one without a manifest too: an official number
    names what it started from) or with fewer than ``MIN_ARRIVALS`` states there."""
    root = Path(root)
    if read_manifest(root) is None:
        raise ArrivalsError(f"{root} has no {MANIFEST}: a measurement from arrivals names the model and games they "
                            f"are of (`python -m triforce.arrivals harvest --model NAME --out DIR`)")
    problems = harvest_problems(root, routes=[route])
    if problems:
        raise ArrivalsError('; '.join(problems))
    named = _native.state_name(Path(start_state).stem)
    step = next((s for s in _native.route_steps(route)
                 if (s['level'], s['room'], s['in_cave'], s['entry'], s['visit']) == named), None)
    if step is None:
        raise ArrivalsError(f"--arrivals needs --from a door of route {route} (a start state's name: 7_79s_0), got "
                            f"{start_state!r}")
    door, ns = door_of_step(step), _native.route_namespace(route)
    stem = (f'{ns}_' if ns else '') + door
    files = sorted(str(p) for p in (root / step['specialist']).glob(f'{stem}_h*.state')
                   if _native.state_name(p.stem) == named)
    if len(files) < MIN_ARRIVALS:
        raise ArrivalsError(f"{root} holds {len(files)} arrivals at {door} ({step['specialist']}); a measurement "
                            f"from typical arrivals needs at least {MIN_ARRIVALS}")
    return files, read_manifest(root), door


def set_folder(name: str) -> Path:
    """Where the arrivals set ``name`` is: a folder as given, else the store's harvested snapshot of that name."""
    if Path(name).is_dir():
        return Path(name)
    try:
        return paths.data('harvested', name)
    except paths.MissingError as error:
        raise ArrivalsError(f"--arrivals {name}: no such folder, and {error}") from None


# ------------------------------------------------------------------------------------------------ the harvest

def whole_game(meta: dict) -> Optional[str]:
    """Why a replay is no whole game from console power on (None: it is one): its META ``kind``, ``source`` and
    ``chain`` (a start state, a checkpoint or a stop make it a segment)."""
    if meta.get('kind') != 'chain' or not isinstance(meta.get('chain'), dict):
        return "not a chain run's recording (META kind, chain)"
    if (meta.get('source') or {}).get('kind') != 'power-on':
        return f"it starts from {(meta.get('source') or {}).get('name') or 'a checkpoint'}, not console power on"
    chain = meta['chain']
    cut = [key for key in ('start_from', 'checkpoint', 'stop_at', 'stop_step') if chain.get(key) is not None]
    return f"a segment ({', '.join(cut)}), not the whole game" if cut else None


def list_arrivals(path: str) -> dict:
    """One replay's arrivals without playing it (its ROOM events and VISIT records): ``{'path', 'seed', 'route',
    'played', 'arrivals': [{index, step, room, entry, visit, door, family, hearts, bombs}], 'left_out': Counter}``,
    or ``{'path', 'refused': why}`` for a file that is no whole game. The arrivals are ``run_arrivals``': keyed by the
    run's own record (``door`` its own name); ``harvest`` places them on today's route (``RouteMap``)."""
    try:
        replay = _native.Replay(Path(path).read_bytes())
        meta = replay.meta
    except (OSError, _native.ReplayError) as error:
        return {'path': path, 'refused': f"unreadable: {error}"}
    why = whole_game(meta)
    if why:
        return {'path': path, 'refused': why}
    route = meta.get('route')
    try:
        _native.route_steps(route)
    except _native.ConfigError as error:
        return {'path': path, 'refused': str(error)}
    found, left_out = run_arrivals([event['record'] for event in replay.events() if event['type'] == 'visit'])
    arrivals = [{'index': a['record']['index'], 'step': a['step'], 'room': a['room'], 'entry': a['entry'],
                 'visit': a['visit'], 'door': a['door'], 'family': a['record']['specialist'],
                 'hearts': a['record']['health_in'], 'bombs': bag(a['record'])} for a in found]
    played = {'version': meta.get('triforce'), 'code': meta.get('code'), 'data': meta.get('data'),
              'models': sorted([str(m.get('name')), f"{m.get('family')}/{m.get('run')}", m.get('checkpoint_sha1')]
                               for m in meta.get('models') or [])}
    return {'path': path, 'seed': int(meta.get('seed') or 0), 'route': route, 'played': played, 'arrivals': arrivals,
            'left_out': left_out}


def chosen(candidates: list, per_door: int) -> set:
    """Of ``candidates`` ((seed, index) of one door's arrivals), at most ``per_door`` (0: all): those whose hash of
    seed and index sorts first, so the choice is the same whatever order the replays were read in."""
    if not per_door or len(candidates) <= per_door:
        return set(candidates)
    rank = lambda c: hashlib.sha256(f'{c[0]}:{c[1]}'.encode()).digest()
    return set(sorted(candidates, key=rank)[:per_door])


_CHECKERS: dict = {}


class Checker:
    """Whether a state is one ``route`` can be in at the door its name spells: Link's pieces and items the route's
    there (``_native.start_on_route``, the test a training reset applies to a harvested start), its heart containers the
    route's on a step of that door (``entry_states.RouteIndex.hearts``), and in his hands the items the room can't be
    won without (``harvest_audit.needed_items``)."""

    def __init__(self, route: str):
        from .entry_states import RouteIndex    # pylint: disable=import-outside-toplevel
        from .harvest_audit import needed_items    # pylint: disable=import-outside-toplevel
        self.route, self.game, self.index = route, _native.Game(seed=0), RouteIndex(route)
        self.needs = needed_items(route)
        self.by_door = defaultdict(list)
        for s in _native.route_steps(route):
            self.by_door[(s['level'], s['room'], s['in_cave'], s['entry'], s['visit'])].append(s['index'])

    @staticmethod
    def of(route: str) -> 'Checker':
        if route not in _CHECKERS:
            _CHECKERS[route] = Checker(route)
        return _CHECKERS[route]

    def problem(self, name: str, data: bytes, hearts: Optional[float] = None) -> Optional[str]:
        """None for a state the route can be in, else why not: FORMAT (this code cannot read the file), NAME,
        OFF-ENTRY (no step of the route enters that door), PROGRESS, CONTAINERS, NEEDS-FOOD, NEEDS-ARROWS; with
        ``hearts`` (what the run's record says Link came in with) DIVERGED when the machine holds another number."""
        from .harvest_audit import hearts_of, lacks    # pylint: disable=import-outside-toplevel
        named = _native.state_name(name)
        if named is None:
            return 'NAME'
        steps = self.by_door.get(named)
        if not steps:
            return 'OFF-ENTRY'
        try:
            state = self.game.restore(_native.Snapshot.from_state_file(data))
        except (_native.StateFormatError, ValueError):
            return 'FORMAT'
        containers, held = hearts_of(self.game.read)
        if hearts is not None and abs(held - hearts) > 1e-6:
            return 'DIVERGED'
        if not _native.start_on_route(self.route, name, state):
            return 'PROGRESS'
        if containers not in [self.index.hearts(step) for step in steps]:
            return 'CONTAINERS'
        missing = [lacks(self.game.read, self.needs[step]) for step in steps]
        return f'NEEDS-{missing[0][0].upper()}' if all(missing) else None


def harvest_replay(args) -> list[dict]:
    """One replay's chosen arrivals written under ``out`` (pass 2, one process a replay), each under the door of
    today's route ``harvest`` placed it at (``door``) and in the folder of the family today's route plays that door
    with (2.0.5.0: 0x27 and 0x28 moved from ow-zora to ow-peahat, and a replay's records name the family of its own
    day): a row an arrival, ``{door, family, file, hearts, bombs, problem}`` (``family`` today's; ``problem`` None:
    written). A replay the emulator no longer plays as recorded writes nothing: REPLAY (it stops on an edit that finds
    another byte than the recording saw) or, per state, DIVERGED (the machine holds other hearts than the visit's
    record says Link came in with)."""
    path, seed, wanted, out, route = args
    ns = _native.route_namespace(route)
    try:
        found = {entry['index']: entry for entry in _native.replay_arrivals(Path(path).read_bytes())}
    except _native.ReplayError:
        return [{**arrival, 'file': None, 'problem': 'REPLAY'} for arrival in wanted]
    checker = Checker.of(route)
    today = {door_of_step(step): step['specialist'] for step in _native.route_steps(route)}
    rows = []
    for arrival in wanted:
        row = {**arrival, 'family': today.get(arrival['door'], arrival['family']), 'file': None, 'problem': None}
        entry = found.get(arrival['index'])
        name = (f'{ns}_' if ns else '') + f"{arrival['door']}_h{seed}_{arrival['index']}.state"
        if entry is None:
            row['problem'] = 'NO-ENTRY-FRAME'       # no frame before the entry on which the room was still to be made
        elif entry['entry'] != arrival['entry'] or entry['family'] != arrival['family']:
            row['problem'] = 'NAME'                 # the replay's rooms are not the ones its records say Link entered
        else:
            row['problem'] = checker.problem(name[:-len('.state')], entry['state'], arrival['hearts'])
        if row['problem'] is None:
            folder = Path(out) / row['family']
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f'.{name}.{os.getpid()}.tmp'
            tmp.write_bytes(entry['state'])
            os.replace(tmp, folder / name)
            row['file'] = name
            row['tfzstate'] = state_format(entry['state'])
        rows.append(row)
    return rows


def replay_files(folders: list) -> list[str]:
    """Every ``*.tfreplay`` of ``folders`` (a file as given), sorted; ``ArrivalsError`` for a folder without one."""
    files = []
    for folder in folders:
        found = [str(folder)] if Path(folder).is_file() else sorted(str(p) for p in Path(folder).glob('*.tfreplay'))
        if not found:
            raise ArrivalsError(f"{folder} holds no replay (*.tfreplay)")
        files += found
    return files


def door_rows(rows: list, seen: Counter) -> dict:
    """The manifest's ``doors``: per door its family, the arrivals the replays hold there (``seen``), the states
    written and their mean hearts and bombs."""
    doors = {}
    for door in sorted(seen):
        kept = [r for r in rows if r['door'] == door and r['problem'] is None]
        doors[door] = {'family': next((r['family'] for r in rows if r['door'] == door), None), 'arrivals': seen[door],
                       'states': len(kept),
                       'hearts': round(sum(r['hearts'] for r in kept) / len(kept), 3) if kept else None,
                       'bombs': round(sum(r['bombs'] for r in kept) / len(kept), 3) if kept else None}
    return doors


def code() -> dict:
    """The code that ran: commit, description, version."""
    from .provenance import code_commit, code_version   # pylint: disable=import-outside-toplevel
    return {'commit': code_commit(), 'describe': code_version(), 'version': _native.VERSION}


def harvest(model: str, replays: list, out, per_door: int = PER_DOOR, processes: int = 1) -> dict:
    """The arrivals of ``model``'s whole games in ``replays`` (folders or files) written under ``out`` with their
    manifest (module doc); returns the manifest. ``out`` must be empty or not there."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ArrivalsError(f"{out} is not empty: a harvest is one model's, made in one go")
    files = replay_files(replays)
    listed = [list_arrivals(path) for path in files]
    refused = [entry for entry in listed if 'refused' in entry]
    if refused:
        raise ArrivalsError(f"{len(refused)} of {len(files)} replays are no whole games from power on (M24: only "
                            f"those bring the bag real play brings): "
                            + '; '.join(f"{Path(e['path']).name}: {e['refused']}" for e in refused[:5]))
    routes = {entry['route'] for entry in listed}
    played = {json.dumps({key: entry['played'][key] for key in ('data', 'models')}, sort_keys=True) for entry in listed}
    if len(routes) != 1 or len(played) != 1:
        raise ArrivalsError(f"the replays are not one model's games on one route: routes {sorted(map(str, routes))}, "
                            f"{len(played)} different teams or game data (a harvest is of one named model)")
    codes = sorted({str(entry['played']['code']) for entry in listed})
    seeds = [entry['seed'] for entry in listed]
    if len(set(seeds)) != len(seeds):
        raise ArrivalsError("two replays hold the same seed: a state is named by its run's seed")
    route = routes.pop()
    by_door, left_out, placed = defaultdict(list), Counter(), Counter()
    mapping = RouteMap(route, [arrival for entry in listed for arrival in entry['arrivals']])
    for entry in listed:
        left_out.update(entry['left_out'])
        kept = []
        for arrival in entry['arrivals']:
            door, why = mapping.place(arrival)
            if why:
                placed[why] += 1
            else:
                kept.append({**arrival, 'door': door})
                by_door[door].append((entry['seed'], arrival['index']))
        entry['arrivals'] = kept
    left_out.update(placed)
    keep = {door: chosen(candidates, per_door) for door, candidates in by_door.items()}
    work = []
    for entry in listed:
        wanted = [a for a in entry['arrivals'] if (entry['seed'], a['index']) in keep[a['door']]]
        if wanted:
            work.append((entry['path'], entry['seed'], wanted, str(out), route))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if processes > 1 and len(work) > 1:
        with get_context('spawn').Pool(processes) as pool:
            for done, replay_rows in enumerate(pool.imap_unordered(harvest_replay, work), 1):
                rows += replay_rows
                jobs.progress(done, len(work), 'replays')
    else:
        for done, item in enumerate(work, 1):
            rows += harvest_replay(item)
            jobs.progress(done, len(work), 'replays')
    left_out.update(row['problem'] for row in rows if row['problem'])
    if all(row['problem'] for row in rows):
        raise ArrivalsError(f"no arrival state was written: {dict(sorted(left_out.items())) or 'no arrival'} (REPLAY, "
                            f"DIVERGED: this emulator no longer plays the replays as they were recorded)")
    formats = {row['tfzstate'] for row in rows if row.get('tfzstate') is not None}
    today = identity(route)
    manifest = {
        'format': FORMAT, 'model': model, 'route': route, 'harvested': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'code': code(), 'played': {**listed[0]['played'], **({'codes': codes} if len(codes) > 1 else {})},
        'chains': [{'folder': str(folder), 'replays': sum(1 for f in files if Path(f).parent == Path(folder)
                                                         or f == str(folder))} for folder in replays],
        'games': {'replays': len(files), 'first_seed': min(seeds), 'last_seed': max(seeds),
                  'start': 'console power on, the whole game'},
        'per_door': per_door, 'left_out': dict(sorted(left_out.items())), 'mapping': mapping.describe(placed),
        'states': sum(1 for row in rows if row['problem'] is None),
        'validated': {**today, 'tfzstate': formats.pop() if len(formats) == 1 else today['tfzstate'],
                      'date': time.strftime('%Y-%m-%d'), 'code': code()['commit']},
        'doors': door_rows(rows, Counter({door: len(c) for door, c in by_door.items()})),
    }
    write_json_atomic(out / MANIFEST, manifest, indent=1)
    return manifest


def validate(root, processes: int = 1) -> dict:
    """Every state of the harvest in ``root`` checked against today's route (``Checker``); the ones it cannot be in
    are moved to ``root/invalid/<family>/``, and the manifest is given today's identity and the counts. Returns the
    manifest. A harvest none of whose states this code reads keeps its old identity (harvest again)."""
    root = Path(root)
    manifest = read_manifest(root)
    if manifest is None:
        raise ArrivalsError(f"{root} has no {MANIFEST}: not a harvest of `python -m triforce.arrivals harvest`")
    route = manifest['route']
    files = sorted(p for p in root.glob('*/*.state') if p.parent.name != INVALID)
    work = [(str(p), route) for p in files]
    if processes > 1 and len(work) > 1:
        with get_context('spawn').Pool(processes) as pool:
            problems = pool.map(_problem_of, work, chunksize=64)
    else:
        problems = [_problem_of(item) for item in work]
    moved = Counter()
    for path, problem in zip(files, problems):
        if problem is not None:
            target = root / INVALID / path.parent.name
            target.mkdir(parents=True, exist_ok=True)
            os.replace(path, target / path.name)
            moved[problem] += 1
    kept = len(files) - sum(moved.values())
    if files and moved.get('FORMAT') == len(files):
        raise ArrivalsError(f"none of {root}'s {len(files)} states is of the state format this code reads: harvest "
                            f"again with this code (they are now under {root / INVALID})")
    counts = Counter(_native.state_name(p.stem) for p in root.glob('*/*.state') if p.parent.name != INVALID)
    by_door = {door_of_step(s): counts.get((s['level'], s['room'], s['in_cave'], s['entry'], s['visit']), 0)
               for s in _native.route_steps(route)}
    for door, row in manifest.get('doors', {}).items():
        row['states'] = by_door.get(door, 0)
    manifest['states'] = kept
    if manifest.get('relay'):       # one begun before it said its console timing played the first
        manifest['relay'].setdefault('timing', 'V1')
    manifest['validated'] = {**identity(route), 'date': time.strftime('%Y-%m-%d'), 'code': code()['commit'],
                             'moved': dict(sorted(moved.items()))}
    write_json_atomic(root / MANIFEST, manifest, indent=1)
    return manifest


def _problem_of(args) -> Optional[str]:
    path, route = args
    return Checker.of(route).problem(Path(path).stem, Path(path).read_bytes())


# ------------------------------------------------------------------------------------------------ the measurement

def plan(name: str, team: str, arrivals: str, runs: int, first_seed: int, segments: Optional[list], route: str,
         agent: str) -> str:
    """The queue command of the two-way measurement: every segment of the route's table that starts from a saved
    state (``land.segment_chains``; ``segments``: only these), once from that state and once from ``arrivals``
    at its door, the same seeds, as one ``eval-batch``."""
    from .land import segment_chains    # pylint: disable=import-outside-toplevel
    chains = []
    for segment, args in segment_chains(route, runs):
        if '--from' not in args or (segments and segment not in segments):
            continue
        args = [*args, '--first-seed', str(first_seed)]
        chains += ['--chain', f"{segment}: {shlex.join(args)}",
                   '--chain', f"{segment}{ARRIVALS_SUFFIX}: {shlex.join([*args, '--arrivals', arrivals])}"]
    if not chains:
        raise ArrivalsError(f"no segment of route {route}'s table starts from a saved state"
                            + (f" among {segments}" if segments else ''))
    return shlex.join(['triforce', 'job', 'run', '--detach', '--agent', agent, '--task', 'Arrivals',
                       '--subtask', name, '--desc', f'{name}: segments from saved states and from arrivals',
                       '--', 'triforce', 'eval-batch', name, '--team', team, *chains])


def read_runs(path) -> list[dict]:
    with open(path, encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]


def bag(room: dict) -> int:
    """The bombs a room record says Link carried in: his own and a route grant's (``bombs_in`` is None in records
    from before round 25)."""
    return (room.get('bombs_in') or 0) + (room.get('route_bombs_in') or 0)


def start_row(runs: list[dict]) -> dict:
    """What a chain's runs did and what they started with: runs, successes, and the hearts (mean, the share at half
    the containers or less) and bombs (mean, the share with none) of each run's first room, its start."""
    starts = [run['rooms'][0] for run in runs if run.get('rooms')]
    n = len(runs)
    mean = lambda values: sum(values) / len(values) if values else None
    return {'runs': n, 'successes': sum(run.get('result') == 'success' for run in runs),
            'hearts': mean([room['health_in'] for room in starts]),
            'low': mean([room['health_in'] <= room['max_health'] / 2 for room in starts]),
            'bombs': mean([bag(room) for room in starts]), 'no_bombs': mean([bag(room) == 0 for room in starts])}


def meta_of(path) -> dict:
    """A chain output's provenance (``<output>.meta.json``), {} without the sidecar."""
    meta = Path(f'{path}.meta.json')
    return json.loads(meta.read_text(encoding='utf-8')).get('provenance', {}) if meta.is_file() else {}


def compare(pairs: list) -> str:
    """The side-by-side report of ``pairs`` ((segment, saved-state chain, arrivals chain) each): a markdown table,
    one row a segment; the difference is the arrivals' rate less the saved state's, with the standard error of two
    independent shares (the two start from different machines, so their seeds do not pair). Raises ``ArrivalsError``
    when a pair's second file was not played from arrivals, or its first was, or their teams differ."""
    pct = lambda x: '–' if x is None else f'{100 * x:.1f}%'
    num = lambda x: '–' if x is None else f'{x:.1f}'
    lines = ['# Segments from their saved states and from whole-game arrivals', '',
             'Each segment played twice by the same team on the same seeds: from the saved state at its first door '
             '(`eval-chain --from`), and from arrivals a named model\'s whole games brought to that door '
             '(`--arrivals`: one a run, picked by its seed). The difference is arrivals less saved state, ± one '
             'standard error of two independent shares. Hearts and bombs: what the runs started with (mean; the '
             'share at half the containers or less; the share with no bomb).', '',
             '| segment | from the saved state | from arrivals | difference | start ♥ saved / arrivals | ≤½ ♥ | '
             'bombs | no bombs | arrivals of |', '|---|---:|---:|---:|---|---|---|---|---|']
    for segment, saved_path, arrivals_path in pairs:
        saved_meta, arrivals_meta = meta_of(saved_path), meta_of(arrivals_path)
        source = arrivals_meta.get('arrivals')
        if arrivals_meta and not source:
            raise ArrivalsError(f"{segment}: {arrivals_path} was not played from arrivals (its provenance names none)")
        if saved_meta.get('arrivals'):
            raise ArrivalsError(f"{segment}: {saved_path} was played from arrivals, not from the saved state")
        teams = [[(m.get('name'), m.get('checkpoint_sha1')) for m in meta.get('models') or []]
                 for meta in (saved_meta, arrivals_meta)]
        if saved_meta and arrivals_meta and teams[0] != teams[1]:
            raise ArrivalsError(f"{segment}: the two chains were not played by the same networks")
        a, b = start_row(read_runs(saved_path)), start_row(read_runs(arrivals_path))
        if not a['runs'] or not b['runs']:
            raise ArrivalsError(f"{segment}: a chain file holds no run")
        pa, pb = a['successes'] / a['runs'], b['successes'] / b['runs']
        error = math.sqrt(pa * (1 - pa) / a['runs'] + pb * (1 - pb) / b['runs'])
        of = f"{source.get('model')} ({source.get('set')}, {source.get('states')} at {source.get('door')})" \
            if source else '?'
        lines.append(f"| {segment} | {a['successes']}/{a['runs']} ({pct(pa)}) | {b['successes']}/{b['runs']} "
                     f"({pct(pb)}) | {100 * (pb - pa):+.1f} ± {100 * error:.1f} | {num(a['hearts'])} / "
                     f"{num(b['hearts'])} | {pct(a['low'])} / {pct(b['low'])} | {num(a['bombs'])} / "
                     f"{num(b['bombs'])} | {pct(a['no_bombs'])} / {pct(b['no_bombs'])} | {of} |")
    return '\n'.join(lines) + '\n'


def pairs_in(folder) -> list:
    """(segment, saved, arrivals) of every ``<segment>.jsonl`` of ``folder`` with a ``<segment>-arrivals.jsonl``
    beside it (an ``eval-batch``'s outputs, ``plan``'s entries)."""
    folder = Path(folder)
    found = [(p.name[:-len(f'{ARRIVALS_SUFFIX}.jsonl')], p) for p in sorted(folder.glob(f'*{ARRIVALS_SUFFIX}.jsonl'))]
    pairs = [(segment, folder / f'{segment}.jsonl', path) for segment, path in found
             if (folder / f'{segment}.jsonl').is_file()]
    if not pairs:
        raise ArrivalsError(f"{folder} holds no <segment>.jsonl with its <segment>{ARRIVALS_SUFFIX}.jsonl")
    return pairs


# ------------------------------------------------------------------------------------------------ the command line

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.arrivals', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    h = sub.add_parser('harvest', help="a model's whole-game arrivals from its replays (a queue job)")
    h.add_argument('--model', required=True, help="the model's name: a landed version (2.0.2.0), or any name with "
                                                  "--replays; the name tasks give as arrivals_from")
    h.add_argument('--replays', action='append', default=[], metavar='DIR',
                   help=f"folders of whole-game replays from power on (default: <store>/replays/MODEL/1000/{WHOLE})")
    h.add_argument('--out', required=True, help="the harvest's folder (empty or new)")
    h.add_argument('--per-door', type=int, default=PER_DOOR, help=f"at most this many states a door (default "
                                                                  f"{PER_DOOR}; 0: every arrival)")
    h.add_argument('--jobs', type=int, default=8, help="replays played side by side")
    c = sub.add_parser('check', help="whether a reader may use a harvest (exit 1: no, and why)")
    c.add_argument('folder')
    c.add_argument('--model', default=None, help="the model the reader names (a task's arrivals_from)")
    c.add_argument('--route', default=None, help="the route whose states the reader draws")
    v = sub.add_parser('validate', help="check every state against today's route again (a queue job)")
    v.add_argument('folder')
    v.add_argument('--jobs', type=int, default=8)
    p = sub.add_parser('plan', help="print the queue command of the two-way segment measurement")
    p.add_argument('name', help="the batch's name (its outputs: runs/NAME/<segment>[-arrivals].jsonl)")
    p.add_argument('--team', required=True)
    p.add_argument('--arrivals', required=True, metavar='SET', help="a harvest's folder or harvested snapshot name")
    p.add_argument('--runs', type=int, default=300)
    p.add_argument('--first-seed', type=int, default=1000)
    p.add_argument('--segments', type=lambda s: s.split(','), default=None, help="only these (d7,post-d5)")
    p.add_argument('--route', default='d3first')
    p.add_argument('--agent', default='A')
    r = sub.add_parser('compare', help="the two starts of each segment side by side")
    r.add_argument('--dir', default=None, help="a batch's output folder: every <segment>.jsonl with its "
                                               f"<segment>{ARRIVALS_SUFFIX}.jsonl")
    r.add_argument('--pair', action='append', default=[], metavar='SEGMENT=SAVED.jsonl,ARRIVALS.jsonl')
    r.add_argument('--out', default=None, help="write the markdown here (default: stdout)")
    args = parser.parse_args(argv)
    try:
        if args.command == 'harvest':
            replays = args.replays or [paths.version_replays(args.model, '1000') / WHOLE]
            missing = [str(folder) for folder in replays if not Path(folder).exists()]
            if missing:
                raise ArrivalsError(f"no such replays: {', '.join(missing)} (--replays DIR for a model that is no "
                                    f"landed version)")
            jobs.require_job()
            manifest = harvest(args.model, replays, args.out, args.per_door, args.jobs)
            print(f"{args.out}: {manifest['states']} arrival states of {args.model} at "
                  f"{sum(1 for d in manifest['doors'].values() if d['states'])} doors from "
                  f"{manifest['games']['replays']} whole games; left out: {manifest['left_out'] or 'none'}")
            return 0
        if args.command == 'check':
            problems = harvest_problems(args.folder, args.model, [args.route] if args.route else None)
            manifest = read_manifest(args.folder)
            if manifest is None and not problems:
                problems = [f"{args.folder} has no {MANIFEST}: nothing says what its states are of"]
            for line in problems:
                print(line)
            if not problems:
                print(f"{args.folder}: {manifest['states']} states of {manifest['model']} on {manifest['route']}, "
                      f"validated {manifest['validated'].get('date')}: usable")
            return 1 if problems else 0
        if args.command == 'validate':
            jobs.require_job()
            manifest = validate(args.folder, args.jobs)
            print(f"{args.folder}: {manifest['states']} states stand on today's route; moved to {INVALID}/: "
                  f"{manifest['validated']['moved'] or 'none'}")
            return 0
        if args.command == 'plan':
            folder = set_folder(args.arrivals)
            if read_manifest(folder) is None:
                raise ArrivalsError(f"{folder} has no {MANIFEST}: not a harvest of `triforce.arrivals harvest`")
            print(plan(args.name, args.team, args.arrivals, args.runs, args.first_seed, args.segments, args.route,
                       args.agent))
            return 0
        pairs = [(spec.partition('=')[0], *spec.partition('=')[2].split(',', 1)) for spec in args.pair]
        if any(len(pair) != 3 for pair in pairs):
            raise ArrivalsError("--pair SEGMENT=SAVED.jsonl,ARRIVALS.jsonl")
        if args.dir:
            pairs += pairs_in(args.dir)
        if not pairs:
            raise ArrivalsError("compare needs --dir or --pair")
        text = compare(pairs)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text, encoding='utf-8')
            print(f"wrote {args.out}")
        else:
            sys.stdout.write(text)
        return 0
    except ArrivalsError as error:
        print(f"triforce.arrivals: error: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
