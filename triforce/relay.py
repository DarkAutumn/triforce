"""A route played as a relay: legs of whole games, each leg's games going on from the games that finished the leg before.

    python -m triforce.relay new DIR --route hundred --model NAME --network CKPT [--runs 1000]
    python -m triforce.relay go DIR [--minutes 7] [--parallel 40] [--until PIECE]
    python -m triforce.relay show DIR [--md FILE]
    python -m triforce.relay harvest DIR --out OUT [--per-door 300]
    python -m triforce.relay prove DIR --route ROUTE --network CKPT [--games 40] [--cuts STEP,...]

A route no network was trained for has no whole games, and without them no arrival table, no start states and no list
of its hard rooms. A borrowed network's plain games would hardly reach the route's end, and none would if one room
stops them all. So the route is cut at the ends of its dungeons. A game is kept whole at every step it reaches (its
machine and everything the chain knows of it: ``env::kept``), and the next leg's games go on from those that finished,
each used equally often, each game with the game's random numbers at a natural phase of its own seed. An arrival of a
leg is then one of an unbroken game from console power on, only with more of them at the late doors than plain games
would bring. ``prove`` cuts games without the redraw: the cut game is the unbroken one, byte for byte.

**The folder** is the relay: ``relay.json`` (what plays, the pieces in order, the machine time spent), and a piece's
games in ``<piece>.jsonl`` (a chain's records; those that ended in an error of the code in ``<piece>.errors.jsonl``),
who their parents were in ``<piece>.parents.json``, the kept games in ``kept/<piece>/<step>/`` (cleared of the steps
nothing starts from once the next piece is decided) and each room entry's state in ``harvest/<piece>/``. A *piece* is a
stretch of the route played from one kind of start, first a leg. ``go`` plays what is missing for ``--minutes`` and
leaves; run it again to go on (a stopped one loses the games in flight, and they are played again from their seeds; the
others of that batch count once it is whole, for the ones that end first are the short ones). It decides the next piece
by itself:

- **Parents.** A leg starts from at least ``MIN_PARENTS`` finishers; with fewer, the leg before plays on, up to
  ``MAX_RUNS`` games.
- **A way out the route doesn't take:** a game that goes on to a part of the route further on is off it from there, at the
  door it left by, until it is back: it is no finisher, and no arrival it makes there counts.
- **A door that stops him:** fewer than ``STOP_SHARE`` of at least ``STOP_TRIES`` tries got through its room; or, in a
  leg short of finishers, its worst door: at once where fewer than ``STARVE_SHARE`` got through (a room any% leaves
  another way starves all behind it), else after ``MAX_RUNS`` games. The honest planner (``registry.PLAN_ACT``)
  plays that one room from the games that reached it, up to ``MAX_RUNS`` games too; if the share is still under
  ``STOP_SHARE`` or the finishers too few, the network plays it with its choices drawn nearly evenly (``HELPERS``);
  and if they are still, the rest of the leg starts from the walk's own state behind the door, with the hearts, bombs, keys and rupees of the games that reached it.
- **Machine time:** after ``HOURS`` in all it refuses to go on.

**What counts.** Arrivals behind a walked start have no unbroken line to power on: they are left out of the arrival table
(``python -m triforce.chain_hp --relay DIR``) and of the harvest, their doors declared unfitted, and written apart as
estimates (``estimates.json``, which no loader reads). The helpers' tries at their room are counted apart too.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from . import _native, jobs
from .arrivals import (ArrivalsError, Checker, FORMAT, MANIFEST, PER_DOOR, RouteMap, bag, chosen, code, door_of_step,
                       identity, run_arrivals)
from .events import write_json_atomic
from .paths import STATES_DIR

RUNS = 1000             # games a leg
MIN_PARENTS = 50        # finishers a leg starts from
MAX_RUNS = 4000         # games a piece may take to find them
STOP_SHARE = 0.02       # a door is stopped when fewer get through ...
STARVE_SHARE = 0.6      # ... or, the worst of a leg short of finishers, when fewer than this do ...
STOP_TRIES = 200        # ... of at least this many
MAX_ERRORS = 0.05       # a piece's games that may end in an error of the code before nothing is made of it
HOURS = 12.0            # machine time of a relay, all pieces together
# Who plays a stopped door's room for the network, one after the other (a piece's ``kind``): the honest planner
# (``registry.PLAN_ACT``, None here), and the network's own choices drawn nearly evenly, for a room of few steps it is
# sure to leave another way (0:0x52 from N: one step S and the recorder, and out N in 2,000 games of 2,000).
HELPERS = {'planner': None, 'loose': 'temperature:4'}
SEEDS = 100_000         # each piece's seeds start this far after the piece's before
FIRST_BATCH_SECONDS = 240       # a job begins a piece of unknown speed only with this much of its time left
CLOCK_SECONDS = 30      # how often the machine time is written while games play
RELAY = 'relay.json'
POWER_ON = {'name': 'LINK', 'delay': None}
INV_RUPEES = 0x66D
NO_NETWORK = 'has no specialist: tag'       # how the engine ends a game in a room no family plays (``env::chain``)
AHEAD = "past a part of the route left out"
ROOM_FIELDS = ('index', 'level', 'room', 'in_cave', 'specialist', 'step', 'outcome', 'health_in', 'bombs_in',
               'route_bombs_in', 'keys_in')


class RelayError(Exception):
    """A relay that can't go on, or a folder that isn't one (the message says why)."""


def legs(route: str) -> list:
    """The route cut at the ends of its dungeons: (first step, the step that ends the leg; None: the route's end)."""
    steps = _native.route_steps(route)
    starts = [0] + [s['index'] + 1 for s in steps if s['exit'] == 'triforce' and s['index'] + 1 < len(steps)]
    return list(zip(starts, starts[1:] + [None]))


def following(route: str, step: int) -> Optional[int]:
    """The step after ``step`` on the clip way (None: ``step`` is the last)."""
    return next((s['index'] for s in _native.route_steps(route)[step + 1:] if s['way'] in (None, 'clips')), None)


def leaves_out(steps: list, before: int, after: int) -> bool:
    """Whether a game that goes from step ``before`` of the route's ``steps`` to ``after`` leaves some of it out: more
    than a stretch's other way."""
    skipped = {steps[i]['way'] for i in range(before + 1, after)}
    return None in skipped or len(skipped) > 1 or bool(skipped & {steps[before]['way'], steps[after]['way']})


def off_the_map(run: dict) -> bool:
    """Whether the game walked into a room no route plays: an error to the engine, which has no network for it."""
    return run['result'] == 'error' and NO_NETWORK in run['reason']


def course(run: dict, piece: dict, steps: list) -> dict:
    """What a game of ``piece`` did on the route of ``steps``: the room record of each route step it got to as the route
    does, first times only (its own start too, and the step that ends the piece: the steps it was kept at), and how it
    ended (``won``: it finished the piece, ``strayed``: off the route, however it ended there, ``died``, ``stuck``):
    ``{'steps': {step: record}, 'end', 'ahead'}``. A game that takes a wrong way out and comes upon the route again
    further on (0:0x1e N to E, left W: past 0x0f's cave and its hundred rupees) got to none of the steps from there on
    until it is back where it left: ``ahead`` holds the indices of its rooms there."""
    rooms, last = run['rooms'], piece['from']
    there, ahead = {last: rooms[0]}, set()
    for before, record in zip(rooms, rooms[1:]):
        step = record['step']
        if step is None or step <= last:
            continue
        if leaves_out(steps, last, step):
            ahead.add(record['index'])
            continue
        last = step
        if before['outcome'] == 'exit-correct':
            there[step] = record
    won = run['result'] == 'success'
    if won and piece['to'] is not None:
        if won := not leaves_out(steps, last, piece['to']):
            there[piece['to']] = rooms[-1]
        else:
            ahead.add(rooms[-1]['index'])
    # `missed`: the engine ended it for an item or a cave's rupees left behind, on the record of the room he left.
    lost = rooms[-1]['step'] is None or rooms[-1]['index'] in ahead or rooms[-1]['outcome'] == 'missed' or off_the_map(run)
    end = 'won' if won else 'strayed' if lost else 'died' if run['reason'].startswith('died in') else 'stuck'
    return {'steps': there, 'end': end, 'ahead': ahead}


class Relay:
    """The relay in folder ``root``."""

    def __init__(self, root):
        self.root = Path(root)
        path = self.root / RELAY
        if not path.is_file():
            raise RelayError(f"{self.root} holds no {RELAY}: make a relay with `python -m triforce.relay new`")
        self.state = json.loads(path.read_text(encoding='utf-8'))
        self.steps = _native.route_steps(self.route)
        self._read: dict = {}

    @staticmethod
    def new(root, route: str, model: str, network, runs: int = RUNS) -> 'Relay':
        """A relay of ``route`` played by the network in checkpoint ``network``, known as ``model`` in what it makes. It
        plays as ``triforce.repair`` writes it for the route's first games: what it never trained on neutralised, and
        made a 100% network where the route's tasks offer the magic wand (docs/wand-action.md)."""
        from . import registry, repair  # pylint: disable=import-outside-toplevel
        from .nets.hitnet import WAND_SHARE  # pylint: disable=import-outside-toplevel
        root = Path(root)
        if root.exists() and any(root.iterdir()):
            raise RelayError(f"{root} is not empty")
        driver = root / 'driver'
        driver.mkdir(parents=True)
        original = Path(network) if Path(network).is_file() else Path(network) / registry.CHECKPOINT_NAME
        wand = any(registry.wand_on(task) for task in repair.route_tasks(route))
        repair.main([str(network), '--plays', route, '--out', str(driver / registry.CHECKPOINT_NAME),
                     *(['--wand', str(WAND_SHARE)] if wand else [])])
        version = original.parent / registry.VERSION_NAME
        if version.is_file():
            shutil.copyfile(version, driver / registry.VERSION_NAME)
        made = registry.load_checkpoint(driver / registry.CHECKPOINT_NAME)
        return Relay.begin(root, route, model, runs, {
            'network': f"{made.get('specialist')}/{made.get('run_id')}", 'sha1': registry.checkpoint_sha1(original),
            'wand_share': WAND_SHARE if wand else None, 'repair': repair.describe(made['repair']).splitlines()})

    @staticmethod
    def begin(root, route: str, model: str, runs: int, driver: dict) -> 'Relay':
        """The folder's record, with the first leg to play; ``driver`` says what plays."""
        first, last = legs(route)[0]
        Path(root).mkdir(parents=True, exist_ok=True)
        write_json_atomic(Path(root) / RELAY, {
            'format': 1, 'route': route, 'model': model, 'runs': runs, 'code': code(), 'identity': identity(route),
            'timing': _native.ZCORE_TIMING, 'driver': driver, 'seconds': 0.0, 'finished': None,
            'pieces': [{'name': 'leg1', 'kind': 'plain', 'from': first, 'to': last, 'after': None, 'at': None,
                        'walked': None, 'behind': None, 'first_seed': 0, 'runs': runs}]}, indent=1)
        return Relay(root)

    # -------------------------------------------------------------------------------------------- the folder

    @property
    def route(self) -> str:
        return self.state['route']

    @property
    def pieces(self) -> list:
        return self.state['pieces']

    def save(self):
        write_json_atomic(self.root / RELAY, self.state, indent=1)

    def check_timing(self):
        """Refuses to go on, or to harvest, on another console timing than the relay's games were begun on: they would be
        no unbroken game of either (a relay that names none: ``V1``'s)."""
        begun = self.state.get('timing', 'V1')
        if begun != _native.ZCORE_TIMING:
            raise RelayError(f"{self.root} was begun on the console's timing {begun}, this process plays "
                             f"{_native.ZCORE_TIMING}: TRIFORCE_ZCORE_TIMING={begun.removeprefix('V')}")

    def piece(self, name: str) -> dict:
        """The piece ``name``."""
        found = next((p for p in self.pieces if p['name'] == name), None)
        if found is None:
            raise RelayError(f"{self.root} names a piece {name!r} it doesn't have")
        return found

    def games_file(self, piece: dict, errors: bool = False) -> Path:
        return self.root / f"{piece['name']}{'.errors' if errors else ''}.jsonl"

    def runs(self, piece: dict, errors: bool = False) -> dict:
        """The piece's games that ended, by seed (``errors``: those that ended in an error of the code), their rooms
        with ``ROOM_FIELDS`` alone."""
        path = self.games_file(piece, errors)
        size = path.stat().st_size if path.is_file() else 0
        if self._read.get(path, (None,))[0] != size:
            runs = {}
            if size:
                with open(path, encoding='utf-8') as file:
                    for line in file:
                        if not line.endswith('\n'):     # a job stopped while it wrote: that game is played again
                            break
                        run = json.loads(line)
                        # A record holds some 130 fields, a leg some 40,000 records: only these are asked for here.
                        run['rooms'] = [{key: room[key] for key in ROOM_FIELDS} for room in run['rooms']]
                        runs[run['seed']] = run
            self._read[path] = (size, dict(sorted(runs.items())))
        return self._read[path][1]

    def seeds(self, piece: dict) -> range:
        """Every seed the piece is to play."""
        return range(piece['first_seed'], piece['first_seed'] + piece['runs'])

    def missing(self, piece: dict) -> list:
        """The piece's seeds still to play."""
        done = self.runs(piece).keys() | self.runs(piece, errors=True).keys()
        return [seed for seed in self.seeds(piece) if seed not in done]

    def counted(self, piece: dict) -> dict:
        """The piece's games, less those of a batch not played to its end: what is there of it are its short games."""
        playing = set(piece.get('playing') or ())
        return {seed: run for seed, run in self.runs(piece).items() if seed not in playing}

    def reached(self, piece: dict, step: int) -> list:
        """The seeds of the piece's games that got to ``step``, in the order they are used as parents: by hash, so that
        no property of a game says how often it is used."""
        seeds = [seed for seed, run in self.runs(piece).items() if step in self.course(run, piece)['steps']]
        return sorted(seeds, key=lambda seed: hashlib.sha256(f"{piece['name']}:{seed}".encode()).digest())

    def finishers(self, piece: dict) -> list:
        """The seeds that finished the piece."""
        return [seed for seed, run in self.runs(piece).items() if self.course(run, piece)['end'] == 'won']

    def parents(self, piece: dict) -> dict:
        """Each seed's parent ({} from power on): a game of the piece it goes on ``after`` that got to the step ``at``,
        the first given round after round, so their counts differ by one at most. Kept in the folder; what is there
        never changes."""
        if piece['after'] is None:
            return {}
        path = self.root / f"{piece['name']}.parents.json"
        known = {int(k): v for k, v in json.loads(path.read_text())['parents'].items()} if path.is_file() else {}
        order = self.reached(self.piece(piece['after']), piece['at'])
        if not order:
            raise RelayError(f"no game of {piece['after']} got to step {piece['at']}: {piece['name']} has no parents")
        wanted = {seed: order[i % len(order)] for i, seed in enumerate(self.seeds(piece))}
        if any(wanted.get(seed) != parent for seed, parent in known.items()):
            raise RelayError(f"{path}: the games of {piece['after']} changed since {piece['name']} started from them")
        if known != wanted:
            write_json_atomic(path, {'after': piece['after'], 'at': piece['at'], 'parents': wanted}, indent=0)
        return wanted

    def course(self, run: dict, piece: dict) -> dict:
        """What the game did (:func:`course`), on this relay's route."""
        return course(run, piece, self.steps)

    # -------------------------------------------------------------------------------------------- the lineage

    def check_lineage(self) -> dict:
        """Walks every game back to where its line starts and raises ``RelayError`` at a gap: a parent that is no game of
        the piece it is named from, or never got to the step its child starts at. Returns {piece: the stopped door it is
        behind (None: every line of it goes back to console power on)}."""
        seen = {}
        for piece in self.pieces:
            name, after = piece['name'], piece['after']
            if after is None:
                if piece['from'] != 0 or piece['walked'] or piece['kind'] != 'plain':
                    raise RelayError(f"{name} starts at step {piece['from']} from nothing")
                seen[name] = None
                continue
            if after not in seen:
                raise RelayError(f"{name} goes on after {after}, which is no piece before it")
            if not piece['walked'] and piece['at'] != piece['from']:
                raise RelayError(f"{name} starts at step {piece['from']} and its parents were kept at {piece['at']}")
            there, parents = set(self.reached(self.piece(after), piece['at'])), self.parents(piece)
            strays = [seed for seed in self.runs(piece) if parents.get(seed) not in there]
            if strays:
                raise RelayError(f"{name}: {len(strays)} games have no parent among {after}'s (first seed {strays[0]})")
            if (piece['behind'] is None) != (seen[after] is None and not piece['walked']):
                raise RelayError(f"{name} and its parents disagree on whether they go back to power on")
            seen[name] = piece['behind']
        return seen

    # -------------------------------------------------------------------------------------------- what comes next

    def next_piece(self) -> Optional[dict]:
        """The piece to play now (None: the relay is finished); decides and records the next one when all are played."""
        while self.state['finished'] is None:
            piece = self.pieces[-1]
            if self.missing(piece):
                return piece
            self.check_errors(piece)
            self.follow(piece)
            self.save()
            self.clear()
        return None

    def check_errors(self, piece: dict):
        """Raises ``RelayError`` when too many of the piece's games ended in an error: they say nothing of its rooms."""
        errors = self.runs(piece, errors=True)
        if len(errors) > MAX_ERRORS * (len(errors) + len(self.runs(piece))):
            reasons = Counter(run['reason'] for run in errors.values()).most_common(3)
            raise RelayError(f"{piece['name']}: {len(errors)} games ended in an error: {reasons}; once that is mended, "
                             f"delete {self.games_file(piece, errors=True)} and they are played again")

    def clear(self):
        """Removes the kept games no piece starts from; the last piece's stay, for what follows it isn't decided."""
        used = {(piece['after'], str(piece['at'])) for piece in self.pieces}
        for piece in self.pieces if self.state['finished'] else self.pieces[:-1]:
            for folder in (self.root / 'kept' / piece['name']).glob('*'):
                if (piece['name'], folder.name) not in used:
                    shutil.rmtree(folder)

    def tries(self, piece: dict) -> dict:
        """Per route step a game of the piece stood on: ``Counter`` of tries, passed and how the others ended."""
        doors = defaultdict(Counter)
        for run in self.counted(piece).values():
            did = self.course(run, piece)
            steps = [step for step in did['steps'] if step != piece['to']]
            for step in steps:
                doors[step]['tries'] += 1
                doors[step]['passed' if step < steps[-1] or did['end'] == 'won' else did['end']] += 1
        return dict(sorted(doors.items()))

    def follow(self, piece: dict):
        """What comes after ``piece``, all of it played: more games of it, a stopped door's treatment, the next leg, or
        the end."""
        name, finished = piece['name'], len(self.finishers(piece))
        shares = {step: n['passed'] / n['tries'] for step, n in self.tries(piece).items() if n['tries'] >= STOP_TRIES}
        stopped = next((step for step, share in shares.items() if share < STOP_SHARE), None)
        few = piece['to'] is not None and finished < MIN_PARENTS
        if stopped is None and few:
            worst = min(shares, key=shares.get)         # the first step was tried by all
            # A helper is at the worst door already: what it gets through, however seldom, are games from power on.
            if shares[worst] < STARVE_SHARE and piece['kind'] not in HELPERS or piece['runs'] >= MAX_RUNS:
                stopped = worst
        if stopped is not None:
            self.stop_at(piece, stopped)
        elif piece['to'] is None:
            self.state['finished'] = f"{finished} of {piece['runs']} games of {name} reached the route's end"
        elif few:
            wanted = math.ceil(1.1 * MIN_PARENTS * piece['runs'] / max(finished, 1) / 100) * 100
            piece['runs'] = min(MAX_RUNS, max(piece['runs'] + 100, min(2 * piece['runs'], wanted)))
        else:
            self.add('plain', piece['to'], self.leg_end(piece['to']), after=name, at=piece['to'], behind=piece['behind'])

    def leg_end(self, step: int) -> Optional[int]:
        return next(end for first, end in reversed(legs(self.route)) if step >= first)

    def add(self, kind: str, first: int, last: Optional[int], *, after: str, at: int, behind: Optional[str],
            walked: Optional[str] = None):
        """Appends a piece."""
        # pylint: disable=too-many-arguments
        leg, start = next((i, start) for i, (start, _) in reversed(list(enumerate(legs(self.route), 1))) if first >= start)
        name = f'leg{leg}' if kind == 'plain' and first == start else \
            f"leg{leg}-{'from' if kind == 'plain' else kind}-{first}"
        self.pieces.append({'name': name, 'kind': kind, 'from': first, 'to': last, 'after': after, 'at': at,
                            'walked': walked, 'behind': behind, 'first_seed': self.pieces[-1]['first_seed'] + SEEDS,
                            'runs': self.state['runs']})

    def stop_at(self, piece: dict, step: int):
        """Step ``step`` stops the games of ``piece``: the next of the ``HELPERS`` plays it, from the games that got to
        it. Where the last was stopped, the leg goes on from the walk's state of the step behind, with what those games
        held."""
        # At a piece's own first step its games are its parents'.
        source = ({'after': piece['name'], 'at': step} if step > piece['from'] else
                  {'after': piece['after'], 'at': piece['at'], 'walked': piece['walked']})
        if source['after'] is None:
            raise RelayError(f"{piece['name']}: the route's first step stops the games")
        steps, behind = self.steps, following(self.route, step)
        order = [*HELPERS, None]
        helper = order[order.index(piece['kind']) + 1] if piece['kind'] in HELPERS else order[0]
        if helper:
            self.add(helper, step, behind, behind=piece['behind'], **source)
            return
        door = door_of_step(steps[step])
        if behind is None:
            self.state['finished'] = f"stopped at {door}, the route's last room"
            return
        walked = _native.route_state(self.route, f'{door_of_step(steps[behind])}_0')
        if not (Path(STATES_DIR) / f'{walked}.state').is_file():
            raise RelayError(f"{door} stops the games and the walk left no state behind it ({walked})")
        self.add('plain', behind, self.leg_end(behind), behind=piece['behind'] or door, **{**source, 'walked': walked})

    # -------------------------------------------------------------------------------------------- play

    def start_of(self, piece: dict, parent: int):
        """A game's start as the engine takes it (``Route.relay``): its parent's kept game, or the walk's state with the
        parent's half hearts, bombs, keys and rupees."""
        kept = (self.root / 'kept' / piece['after'] / str(piece['at']) / f'{parent}.state').resolve()
        if not piece['walked']:
            return str(kept)
        source = self.piece(piece['after'])
        hearts = self.course(self.runs(source)[parent], source)['steps'][piece['at']]['health_in']
        # The ledger's counts, less what a room lent (`zelda::cheats::LedgerMemory`: bombs, keys, rupees).
        held = json.loads(kept.with_suffix('.json').read_text(encoding='utf-8'))['cheats']['held'][:3]
        return piece['walked'], [round(2 * hearts), *(count - lent for count, lent, _ in held)]

    def route_of(self, piece: dict, seeds: list):
        """The ``runner.Route`` that plays ``seeds`` of the piece."""
        from .runner import Route  # pylint: disable=import-outside-toplevel
        if piece['after'] is None:
            return Route.load(self.route, stop_step=piece['to'], power_on=POWER_ON)
        parents = self.parents(piece)
        starts = {seed: self.start_of(piece, parents[seed]) for seed in seeds}
        return Route.load(self.route, stop_step=piece['to'],
                          relay={'step': piece['from'], 'randomize_rng': True, 'starts': starts})

    def play(self, runner, piece: dict, seeds: list, tick=lambda: None):
        """Plays ``seeds`` of the piece to their ends; each game is written as it ends, and ``tick`` called."""
        from . import registry  # pylint: disable=import-outside-toplevel
        from .runner import write_jsonl  # pylint: disable=import-outside-toplevel
        name = piece['name']
        runner.keep, runner.harvest = self.root / 'kept' / name, self.root / 'harvest' / name
        runner.act = HELPERS[piece['kind']] or registry.PLAN_ACT if piece['kind'] in HELPERS else registry.DEFAULT_ACT
        route = self.route_of(piece, seeds)
        write_json_atomic(self.root / f'{name}.meta.json', runner.provenance(route), indent=1)
        paths = {errors: self.games_file(piece, errors) for errors in (False, True)}
        for path in paths.values():
            whole_lines(path)
        # These games count once all of them have ended (`counted`).
        piece['playing'] = sorted({*(piece.get('playing') or ()), *seeds})
        self.save()
        total = len(self.seeds(piece))
        done = total - len(self.missing(piece))

        def add(result):
            nonlocal done
            write_jsonl(paths[result.result == 'error' and not off_the_map(vars(result))], [result], append=True)
            done += 1
            jobs.progress(done, total, 'runs', label=name)
            tick()
        runner.run_many(route, seeds, on_result=add)
        if not set(piece['playing']) & set(self.missing(piece)):
            piece['playing'] = []
        self.save()
        self.check_errors(piece)

    @contextmanager
    def clock(self):
        """One player at a time, its time on the relay's clock: yields when it began and what puts the time spent so far
        into the folder, for a job that is killed counts too."""
        with open(self.root / '.lock', 'w', encoding='utf-8') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RelayError(f"another job plays {self.root}") from None
            # What the job before it wrote, now that it has ended.
            self.state = json.loads((self.root / RELAY).read_text(encoding='utf-8'))
            began, spent, written = time.time(), self.state['seconds'], 0.0

            def tick(every: float = CLOCK_SECONDS):
                nonlocal written
                now = time.time()
                if now - written >= every:
                    written, self.state['seconds'] = now, spent + now - began
                    self.save()
            try:
                yield began, tick
            finally:
                tick(0.0)

    def go(self, minutes: float, parallel: int, until: Optional[str] = None):
        """Plays on for about ``minutes`` (whole batches, sized by the piece's rate so far); ``until``: no piece after
        this one is begun. A relay out of machine time is finished as it stands."""
        with self.clock() as (began, tick):
            self.check_timing()
            if identity(self.route) != self.state['identity']:
                raise RelayError(f"{self.root} was started on another route, walk or state format than this checkout's")
            if self.state['finished'] is None and self.state['seconds'] >= HOURS * 3600:
                self.state['finished'] = f"stopped in {self.pieces[-1]['name']} after {HOURS:g} machine hours"
            runner = None
            deadline = began + min(60 * minutes, HOURS * 3600 - self.state['seconds'])
            while True:
                piece = self.next_piece()
                if piece is None or until in [before['name'] for before in self.pieces[:-1]]:
                    break
                batch = self.batch(piece, deadline - time.time(), parallel, begun=runner is not None)
                if not batch:
                    break
                runner = runner or runner_of(self.root / 'driver', self.route, parallel)
                started = time.time()
                self.play(runner, piece, batch, tick)
                games, spent = piece.get('rate') or (0, 0.0)
                piece['rate'] = [games + len(batch), spent + time.time() - started]

    def batch(self, piece: dict, seconds: float, parallel: int, begun: bool) -> list:
        """The seeds to play now: as many as the time left takes at the piece's rate, ``parallel`` where it is not known
        yet ([]: too few would end in time; never for a job's first batch, ``begun`` False)."""
        missing = self.missing(piece)
        games, spent = piece.get('rate') or (0, 0.0)
        least = min(parallel, len(missing))
        if not begun:
            return missing[:max(least, int(seconds * games / spent) if games else 0)]
        if not games:
            return missing[:least] if seconds > FIRST_BATCH_SECONDS else []
        fits = int(seconds * games / spent)
        return missing[:fits] if fits >= least else []

    # -------------------------------------------------------------------------------------------- what it made

    def placed(self) -> tuple:
        """Every arrival of every game, each counted in the game that made it (a game's own start is its parent's
        arrival): ``run_arrivals``' rows with today's ``door`` of the route, ``seed``, ``piece`` (its name), ``line``
        (the parent it descends from, itself from power on) and ``behind`` (the stopped door its line starts at; None:
        power on); and how they were placed (``RouteMap.describe``), with those left out by reason."""
        rows, left_out = [], Counter()
        for piece in self.pieces:
            runs = self.counted(piece)
            parents = self.parents(piece) if runs else {}
            for seed, run in runs.items():
                rooms, did = run['rooms'], self.course(run, piece)
                if did['end'] == 'won' and piece['to'] is not None:
                    family = self.steps[piece['to']]['specialist']
                    rooms = [*rooms[:-1], {**rooms[-1], 'specialist': family, 'step': piece['to']}]
                found, dropped = run_arrivals(rooms)
                left_out.update(dropped)
                left_out[AHEAD] += sum(row['record']['index'] in did['ahead'] for row in found)
                found = [row for row in found if row['record']['index'] not in did['ahead']]
                line = f"{piece['after']}:{parents[seed]}" if parents else f"{piece['name']}:{seed}"
                rows += [{**row, 'seed': seed, 'piece': piece['name'], 'line': line, 'behind': piece['behind']}
                         for row in found]
        places, placed = RouteMap(self.route, rows), []
        for row in rows:
            door, why = places.place(row)
            if why:
                left_out[why] += 1
            else:
                placed.append({**row, 'door': door})
        return placed, places.describe(left_out)

    def state_file(self, row: dict) -> Path:
        """Where the machine of an arrival (:meth:`placed`) lies, if the route can be in it there (a harvest writes no
        other: ``start_on_route``)."""
        ns = _native.route_namespace(self.route)
        return (self.root / 'harvest' / row['piece'] / row['record']['specialist'] /
                f"{f'{ns}_' if ns else ''}{row['door']}_h{row['seed']}_{row['record']['index']}.state")

    def doors(self) -> list:
        """The table: a row a route step some game got to, in the route's order."""
        steps, rows = self.steps, {}
        for piece in self.pieces:
            for step, n in self.tries(piece).items():
                row = rows.setdefault(step, {'step': step, 'door': door_of_step(steps[step]),
                                             'family': steps[step]['specialist'], 'tries': 0, 'passed': 0, 'died': 0,
                                             'strayed': 0, 'stuck': 0, **dict.fromkeys(HELPERS), 'behind': None})
                if piece['kind'] in HELPERS:
                    row[piece['kind']] = {'tries': n['tries'], 'passed': n['passed'], 'died': n['died']}
                else:
                    row['behind'] = piece['behind']
                    for key in ('tries', 'passed', 'died', 'strayed', 'stuck'):
                        row[key] += n[key]
        by_step = defaultdict(list)
        for row in self.placed()[0]:
            by_step[row['step']].append(row)
        game = _native.Game(seed=0)
        for step, row in rows.items():
            found = by_step.get(step, [])
            row['arrivals'] = len(found)
            if not found:
                continue
            files = {(r['seed'], r['record']['index']): self.state_file(r) for r in found}
            there = {key for key, path in files.items() if path.is_file()}
            row['off_kit'] = len(found) - len(there)
            for name, values in (('hearts', [r['record']['health_in'] for r in found]),
                                 ('bombs', [bag(r['record']) for r in found]),
                                 ('keys', [r['record']['keys_in'] for r in found])):
                row[name] = {'median': statistics.median(values), 'mean': round(statistics.fmean(values), 2)}
            row['no_bombs'] = sum(bag(r['record']) == 0 for r in found) / len(found)
            rupees = []
            for key in chosen(sorted(there), PER_DOOR):
                game.restore(_native.Snapshot.from_state_file(files[key].read_bytes()))
                rupees.append(game.read(INV_RUPEES))
            row['rupees'] = {'median': statistics.median(rupees), 'mean': round(statistics.fmean(rupees), 1),
                             'low': min(rupees)} if rupees else None
        return [rows[step] for step in sorted(rows)]

    def estimates(self) -> dict:
        """What Link held at the doors only games behind a walked start got to: door -> hearts and bombs, one of each a
        game, and the stopped door they are behind. The walk's place with a real bag, not a real arrival."""
        placed, _ = self.placed()
        fitted = {row['door'] for row in placed if row['behind'] is None}
        doors: dict = {}
        for row in placed:
            if row['behind'] is not None and row['door'] not in fitted:
                doors.setdefault(row['door'], (row['behind'], []))[1].append(row['record'])
        steps = self.steps
        for piece in self.pieces:       # where the walk's state stands, the bag is the parents' own
            if piece['walked'] and piece['kind'] == 'plain':
                door = door_of_step(steps[piece['from']])
                if door not in fitted:
                    records = [run['rooms'][0] for run in self.counted(piece).values()]
                    doors.setdefault(door, (piece['behind'], []))[1].extend(records)
        return {door: {'estimated': f'behind door {behind}', 'hearts': [r['health_in'] for r in records],
                       'bombs': [bag(r) for r in records]} for door, (behind, records) in sorted(doors.items())}

    def show(self) -> str:
        """The relay so far and its table, as markdown."""
        self.check_lineage()
        lines = [f"# {self.route} as a relay, played by {self.state['driver']['network']}", '',
                 f"{self.state['seconds'] / 3600:.1f} of {HOURS:g} machine hours. "
                 + (f"Finished: {self.state['finished']}." if self.state['finished'] else 'Not finished.'), '',
                 '| Piece | Steps | Games | Finished | Different parents | Errors | Starts |',
                 '|---|---|---:|---:|---:|---:|---|']
        for piece in self.pieces:
            runs = self.counted(piece)
            parents = self.parents(piece) if runs else {}
            used = {parents[seed] for seed in runs if seed in parents}
            start = 'power on' if piece['after'] is None else f"{piece['after']} at step {piece['at']}"
            if piece['walked']:
                start = f"the walk's {piece['walked']}, bags of {start}"
            finished = sum(self.course(run, piece)['end'] == 'won' for run in runs.values())
            lines.append(f"| {piece['name']} | {piece['from']}-{'end' if piece['to'] is None else piece['to'] - 1} | "
                         f"{len(runs)} of {piece['runs']} | {finished} | {len(used) or ''} | "
                         f"{len(self.runs(piece, errors=True)) or ''} | {start} |")
        lines += ['', '| Step | Door | Family | Tries | Passed | Died | Strayed | Stuck | Arrivals | Hearts | Bombs | '
                  'No bombs | Rupees | Off kit | |', '|---:|---|---|' + '---:|' * 11 + '---|']
        for row in self.doors():
            share = f"{100 * row['passed'] / row['tries']:.1f}%" if row['tries'] else ''
            notes = [f"{kind} {row[kind]['passed']} of {row[kind]['tries']}" for kind in HELPERS if row[kind]]
            notes += [f"estimated: behind {row['behind']}"] if row['behind'] else []
            held = [f"{row['hearts']['median']:g}", f"{row['bombs']['mean']:.1f}", f"{100 * row['no_bombs']:.0f}%",
                    f"{row['rupees']['median']:g}" if row['rupees'] else '', str(row['off_kit'])] \
                if row['arrivals'] else [''] * 5
            lines.append(f"| {row['step']} | {row['door']} | {row['family']} | {row['tries']} | {share} | {row['died']} | "
                         f"{row['strayed']} | {row['stuck']} | {row['arrivals']} | {' | '.join(held)} | "
                         f"{'; '.join(notes)} |")
        return '\n'.join(lines) + '\n'

    def harvest(self, out, per_door: int = PER_DOOR) -> dict:
        """The arrivals of unbroken games as start states under ``out``, with the manifest a training checks
        (``triforce.arrivals``); at most ``per_door`` a door, each checked against today's route."""
        self.check_timing()
        self.check_lineage()
        out = Path(out)
        if out.exists() and any(out.iterdir()):
            raise ArrivalsError(f"{out} is not empty: a harvest is one model's, made in one go")
        placed, mapping = self.placed()
        by_door, left_out = defaultdict(dict), Counter(mapping['left_out'])
        for row in placed:
            if row['behind'] is not None:
                left_out['behind a walked start'] += 1
            elif not self.state_file(row).is_file():
                left_out["no state: not the route's items or pieces"] += 1
            else:
                by_door[row['door']][(row['seed'], row['record']['index'])] = row
        checker, doors = Checker.of(self.route), {}
        for done, (door, rows) in enumerate(sorted(by_door.items()), 1):
            kept = []
            for key in sorted(chosen(sorted(rows), per_door)):
                source = self.state_file(rows[key])
                problem = checker.problem(source.stem, source.read_bytes(), rows[key]['record']['health_in'])
                if problem is not None:
                    left_out[problem] += 1
                    continue
                target = out / source.parent.name / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                kept.append(rows[key]['record'])
            doors[door] = {'family': next(iter(rows.values()))['record']['specialist'], 'arrivals': len(rows),
                           'states': len(kept),
                           'hearts': round(statistics.fmean(r['health_in'] for r in kept), 3) if kept else None,
                           'bombs': round(statistics.fmean(bag(r) for r in kept), 3) if kept else None}
            jobs.progress(done, len(by_door), 'doors')
        today = identity(self.route)
        manifest = {'format': FORMAT, 'model': self.state['model'], 'route': self.route,
                    'harvested': time.strftime('%Y-%m-%dT%H:%M:%S'), 'code': code(), 'relay': self.provenance(),
                    'per_door': per_door, 'left_out': dict(sorted(left_out.items())),
                    'states': sum(row['states'] for row in doors.values()),
                    'validated': {**today, 'date': time.strftime('%Y-%m-%d'), 'code': code()['commit']}, 'doors': doors}
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / MANIFEST, manifest, indent=1)
        return manifest

    def provenance(self) -> dict:
        """What a table or a harvest made from the relay says of it: what played, and each piece's games by hash, with
        the lines of parents checked (:meth:`check_lineage`)."""
        behind = self.check_lineage()
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        return {'folder': self.root.name, 'driver': self.state['driver'], 'code': self.state['code'],
                'timing': self.state.get('timing', 'V1'),
                'identity': self.state['identity'], 'finished': self.state['finished'],
                'pieces': [{**{key: piece[key] for key in ('name', 'kind', 'from', 'to', 'after', 'at', 'walked')},
                            'behind': behind[piece['name']], 'games': len(self.counted(piece)),
                            'to_play': piece['runs'] - len(self.counted(piece)),
                            'finished': len(self.finishers(piece)), 'sha256': digest(self.games_file(piece)),
                            'parents_sha256': digest(self.root / f"{piece['name']}.parents.json")}
                           for piece in self.pieces]}


def runner_of(network, route: str, parallel: int):
    """A ``Runner`` with one network in every family's slot of ``route``, every room entry harvested."""
    from .runner import Runner  # pylint: disable=import-outside-toplevel
    from .specialist import list_specialists  # pylint: disable=import-outside-toplevel
    return Runner(checkpoints={family: str(network) for family in list_specialists()}, route=route, parallel=parallel,
                  threads=parallel, harvest_every_room=True)


def whole_lines(path: Path):
    """Cuts off the line a stopped job left unfinished."""
    if path.is_file():
        data = path.read_bytes()
        end = data.rfind(b'\n') + 1
        if end != len(data):
            os.truncate(path, end)


def as_played(record: dict) -> dict:
    """A room record without the two sums of the network's own odds: a served network's last bits depend on what was in
    its batch, and so do these, though not one action of 60 official games did (docs/performance.md)."""
    odds = ('surprisal', 'act_entropy')
    return {**record, 'decisions': {key: value for key, value in record['decisions'].items() if key not in odds}}


def differences(whole: Path, cut: Path, unbroken: dict, went_on: dict, step: int) -> list:
    """How games taken up at ``step`` (``went_on``, seed -> run, in folder ``cut``) differ from the ``unbroken`` ones of
    the same seeds (in ``whole``), as lines: every record from there on (``as_played``), the run's totals, and every
    file it left."""
    problems = []
    for seed, run in went_on.items():
        full = unbroken[seed]
        same = {**run, 'rooms': full['rooms'][:run['rooms'][0]['index']] + run['rooms']} if run['rooms'] else run
        different = [key for key in full if key != 'rooms' and full[key] != same[key]]
        pairs = enumerate(zip(full['rooms'], same['rooms']))
        different += [f'room {i}' for i, (a, b) in pairs if as_played(a) != as_played(b)]
        if len(full['rooms']) != len(same['rooms']):
            different.append(f"{len(same['rooms'])} rooms, not {len(full['rooms'])}")
        if different:
            problems.append(f"cut at step {step}, seed {seed}: {', '.join(different[:6])}")
    left = {str(path.relative_to(cut)): path for path in cut.rglob('*') if path.is_file()}
    expected = {f'kept/{folder.name}/{seed}.{kind}' for folder in (whole / 'kept').glob('*') if int(folder.name) > step
                for seed in went_on for kind in ('state', 'json') if (folder / f'{seed}.{kind}').is_file()}
    problems += [f'cut at step {step}: {name} was left by one side only'
                 for name in sorted(expected ^ {name for name in left if name.startswith('kept/')})]
    problems += [f'cut at step {step}: {name} differs' for name, path in sorted(left.items())
                 if not (whole / name).is_file() or (whole / name).read_bytes() != path.read_bytes()]
    return problems


def prove(root, route: str, network, games: int, parallel: int, cuts: Optional[list] = None) -> str:
    """Plays ``games`` games of the route's first two legs in one piece, then takes them up where each stood at ``cuts``
    (default: the end of the first leg and four steps spread over both) with the luck left alone, and compares: every
    record, and every machine and all kept beside it at the steps after, byte for byte. Raises ``RelayError`` at a
    difference."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    from .runner import Route  # pylint: disable=import-outside-toplevel
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise RelayError(f"{root} is not empty")
    (_, first), (_, end) = legs(route)[:2]
    runner = runner_of(network, route, parallel)

    def play(name, leg, seeds):
        runner.keep, runner.harvest = root / name / 'kept', root / name / 'harvest'
        return {result.seed: result.to_dict() for result in runner.run_many(leg, seeds)}
    whole = play('whole', Route.load(route, stop_step=end, power_on=POWER_ON), list(range(games)))
    there = {int(folder.name): sorted(int(path.stem) for path in folder.glob('*.state'))
             for folder in (root / 'whole' / 'kept').glob('*')}
    steps = sorted(step for step in there if step != end)
    cuts = cuts or sorted({first, *(steps[i * len(steps) // 5] for i in range(1, 5))})
    lines, problems = [], []
    for done, step in enumerate(cuts, 1):
        if not there.get(step):
            raise RelayError(f"none of {games} games got to step {step}: nothing is proven there")
        starts = {seed: str((root / 'whole' / 'kept' / str(step) / f'{seed}.state').resolve()) for seed in there[step]}
        leg = Route.load(route, stop_step=end, relay={'step': step, 'randomize_rng': False, 'starts': starts})
        went_on = play(f'cut-{step}', leg, there[step])
        problems += differences(root / 'whole', root / f'cut-{step}', whole, went_on, step)
        files = sum(path.is_file() for path in (root / f'cut-{step}').rglob('*'))
        lines.append(f"cut at step {step}: {len(went_on)} games went on, {sum(len(r['rooms']) for r in went_on.values())} "
                     f"rooms and {files} files equal")
        jobs.progress(done, len(cuts), 'cuts')
    if problems:
        raise RelayError(f"{len(problems)} differences:\n" + '\n'.join(problems[:20]))
    return '\n'.join([f"{games} games of {route}, steps 0-{end}, {sum(r['result'] == 'success' for r in whole.values())} "
                      f"to the end:", *lines])


def main(argv=None) -> int:
    """Command line (the module docstring)."""
    parser = argparse.ArgumentParser(prog='python -m triforce.relay', description=(__doc__ or '').split('\n\n', 1)[0])
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name, text):
        sub = commands.add_parser(name, help=text)
        sub.add_argument('folder')
        return sub
    new = command('new', 'make a relay')
    new.add_argument('--model', required=True, help="the name the table and the harvest carry, which a task's "
                                                    "arrivals_from then gives")
    new.add_argument('--runs', type=int, default=RUNS)
    proof = command('prove', 'games cut in two with their luck left alone against the unbroken ones')
    proof.add_argument('--games', type=int, default=40)
    proof.add_argument('--cuts', type=lambda text: [int(step) for step in text.split(',')], default=None,
                       metavar='STEP,...', help="where to cut (default: the first leg's end and four more)")
    for sub in (new, proof):
        sub.add_argument('--route', required=True)
        sub.add_argument('--network', required=True, help="the checkpoint that plays every room")
    go = command('go', 'play on for a while')
    go.add_argument('--minutes', type=float, default=7.0)
    go.add_argument('--until', default=None, metavar='PIECE', help="begin no piece after this one")
    for sub in (go, proof):
        sub.add_argument('--parallel', type=int, default=40)
    show = command('show', 'the relay so far and the table by door')
    show.add_argument('--md', default=None, metavar='FILE')
    harvest = command('harvest', 'the arrivals as start states for a training')
    harvest.add_argument('--out', required=True)
    harvest.add_argument('--per-door', type=int, default=PER_DOOR)
    args = parser.parse_args(argv)
    jobs.require_job()
    try:
        if args.command == 'new':
            Relay.new(args.folder, args.route, args.model, args.network, args.runs)
        elif args.command == 'prove':
            print(prove(args.folder, args.route, args.network, args.games, args.parallel, args.cuts))
        elif args.command == 'harvest':
            manifest = Relay(args.folder).harvest(args.out, args.per_door)
            print(f"{args.out}: {manifest['states']} states at {len(manifest['doors'])} doors; left out: "
                  f"{manifest['left_out']}")
        else:
            relay = Relay(args.folder)
            if args.command == 'go':
                relay.go(args.minutes, args.parallel, args.until)
                for piece in relay.pieces:
                    print(f"{piece['name']}: {len(relay.runs(piece))} of {piece['runs']} games, "
                          f"{len(relay.finishers(piece))} finished")
                print(f"{relay.state['seconds'] / 3600:.2f} machine hours"
                      + (f"; {relay.state['finished']}" if relay.state['finished'] else ''))
            else:
                table = relay.show()
                write_json_atomic(relay.root / 'doors.json', relay.doors(), indent=1)
                write_json_atomic(relay.root / 'estimates.json', relay.estimates(), indent=1)
                if args.md:
                    Path(args.md).write_text(table, encoding='utf-8')
                print(table)
    except (RelayError, ArrivalsError) as error:
        print(f"python -m triforce.relay: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
