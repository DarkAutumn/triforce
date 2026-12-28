"""A read: a checkpoint played from a harvest snapshot's arrivals, as episode rows (docs/lab.md "Judging a teacher").

**A read's folder** (``play.play`` writes it; ``load`` reads it) holds one ``FAMILY.json`` a family, the evaluation's
own summary with every episode's record (``evaluate.evaluate_specialist``), and ``read.json``, which says what was
played: the run and its checkpoint's SHA-1, the code and worktree that played it, the harvest, the act mode, the first
seed, the episodes an arrival and the doors asked for.  A folder without ``read.json`` is one of 2.0.6.0's
(``~/git/triforce-gen69/target/s1run206/arrive/*``, written by its ``arrive.py``): the same family files, their facts
read from the files themselves.

**Every episode is a row** (``episode_row``).  2.0.6.0's sweep summary kept one episode a start state
(``setdefault`` on the state's name), so a sweep at three an arrival was judged on one (Stage1Run206c, Dec 21);
nothing here is keyed by state alone, and ``tests/test_lab_teacher.py`` holds it with several episodes a state.

**The door** of a row is its start state's (``door_of``: ``d3first_3_59n_h1006_67`` is door ``3_59n``, the arrival
of game 1006's visit 67): a table groups by door, labelled with today's route step where the route has that door
(``doors``), never by a step number another record holds.

**The games' own visits** (``Games``): what the harvested games themselves did from each arrival (frames, the way
out, hits), by game seed and visit index: ``play.games`` writes ``games.json`` from the harvest's replays;
2.0.6.0's ``ref/visits.pkl`` is read as it is.  ``Games.rows`` gives one row an arrival for the arrivals a read
played, the reference "the games" of a table."""

import json
import pickle
import re
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Iterable, Optional

from .. import teacher_check as tc

MANIFEST = 'read.json'
SCHEMA = 1
KIND = 'teacher-read'
GAMES_KIND = 'teacher-games'
ROWS = 'rows.json'              # the episode rows, written beside the family files (a read loads in a second)
NOT_FAMILIES = (MANIFEST, ROWS, 'table.json', 'bombs.json', 'pick.json', 'confirm.json', 'sweep.json')
WON = ('exit-correct', 'success', 'triforce-collected')     # a game visit's outcome that passed its step

STATE = re.compile(r'^(?:(?P<ns>[a-z][a-z0-9]*)_)?(?P<door>\d_[0-9a-f]{2}[a-z]*(?:_v\d+)?)'
                   r'(?:_h(?P<seed>\d+)_(?P<index>\d+)|_(?P<n>\d+))$')
DOOR = re.compile(r'^(?P<level>\d)_(?P<room>[0-9a-f]{2})(?P<side>[a-z]*)(?:_v(?P<visit>\d+))?$')
SIDES = {'n': 'N', 's': 'S', 'w': 'W', 'e': 'E', 'c': 'cave', 'cave': '-', 'r': 'recorder'}


class ReadError(Exception):
    """A read that cannot be loaded or compared (the message says why)."""


def door_of(state: str) -> tuple[str, Optional[tuple]]:
    """(door, (game seed, visit index) of a harvested arrival or None for a walked start state) of a start state's
    name (a curriculum track's, ``<seed state>~...``, is its seed state's); a name that is neither is its own door."""
    found = STATE.match(state.partition('~')[0])
    if found is None:
        return state, None
    game = None if found.group('seed') is None else (int(found.group('seed')), int(found.group('index')))
    return found.group('door'), game


def door_label(door: str) -> dict:
    """What a door's name alone says: {'step': None, 'room': '3x59', 'entry': 'N', 'family': None}; a cave or cellar
    is ``3x0fc`` as the generation's tables write it."""
    found = DOOR.match(door)
    if found is None:
        return {'step': None, 'room': door, 'entry': '?', 'family': None}
    side = found.group('side')
    room = f"{found.group('level')}x{found.group('room')}" + ('c' if side == 'cave' else '')
    return {'step': None, 'room': room, 'entry': SIDES.get(side, side or '?'), 'family': None}


def route_doors(route: str = 'd3first') -> dict:
    """{door: {'step', 'room', 'entry', 'family'}} of today's ``route`` (``arrivals.door_of_step``); a door two steps
    share keeps the first."""
    from ... import _native, arrivals  # pylint: disable=import-outside-toplevel
    found = {}
    for step in _native.route_steps(route):
        door = arrivals.door_of_step(step)
        label = door_label(door)
        found.setdefault(door, {'step': step['index'], 'room': label['room'], 'entry': step['entry'],
                                'family': step['specialist']})
    return found


def known_doors(recorded: Optional[dict] = None, route: str = 'd3first') -> dict:
    """The doors' labels for a table: what a read recorded when it was played, else today's route, else none (the
    doors then carry their own names: no native module here, or another route)."""
    if recorded:
        return dict(recorded)
    try:
        return route_doors(route)
    except Exception:       # pylint: disable=broad-except  # labels are a courtesy: never the reason a table fails
        return {}


def episode_row(record: dict, family: str) -> dict:
    """One episode's row from an evaluation record: who and where (``state``, ``door``, ``game``, ``seed``), how it
    ended (``success``, ``ending``, ``frames``), what it cost (``hits`` over its visits, ``lost`` hearts, hearts
    at the start and end), its bombs (the start room's first visit: laid, those that hurt nothing by the engine's
    count, cheated), its drops (``dropped`` and ``taken`` by ``teacher_check.DROP_KINDS``) and its waiting
    (``wait_frames``: each WAIT decision at its length, ``teacher_check.wait_frames``; ``waits`` and ``decisions``
    counted)."""
    visits = record.get('visits') or []
    first = visits[0] if visits else {}
    door, game = door_of(record['start_state'])
    decisions, waits, _ = tc.decode((first.get('decisions') or {}).get('actions') or '')
    dropped, taken = tc._drop_counts(record, first)     # pylint: disable=protected-access
    room = record.get('room') or [None, None, False]
    return {'family': family, 'state': record['start_state'], 'door': door, 'game': game,
            'seed': int(record['seed']), 'success': bool(record['success']), 'ending': record['ending'],
            'frames': int(record['frames']), 'hits': sum(int(v.get('hits', 0)) for v in visits),
            'lost': round(sum(float(v.get('health_lost', 0.0)) for v in visits), 3),
            'start_health': record.get('start_health'), 'health': record.get('health'),
            'level': room[0], 'room': room[1], 'in_cave': bool(room[2]) if len(room) > 2 else False,
            'bombs': int(first.get('bomb_placed', 0)), 'nothing': int(first.get('bomb_misses', 0)),
            'cheated': int(first.get('cheated_bombs', 0)), 'dropped': dropped, 'taken': taken,
            'decisions': decisions, 'waits': waits,
            'wait_frames': tc.wait_frames((first.get('decisions') or {}).get('actions') or '')}


FACTS = ('checkpoint', 'checkpoint_sha1', 'code', 'version', 'seed', 'episodes_per_state', 'act')


@dataclass
class Read:
    """A side of a table: ``name`` (the column's), ``rows`` (``episode_row``; ``Games.rows`` for the games), ``facts``
    (one a source folder: the run, its checkpoint's SHA-1, the code that played it, its first seed and episodes an
    arrival), ``paths`` its folders and ``kind`` ('read' or 'games')."""
    name: str
    rows: list
    facts: list = field(default_factory=list)
    paths: list = field(default_factory=list)
    kind: str = 'read'
    doors: dict = field(default_factory=dict)       # what the read recorded of its doors (``route_doors`` then)

    def codes(self) -> list:
        """The code each of its sources ran on, distinct, in order."""
        return list(dict.fromkeys(str(f.get('code') or 'unknown') for f in self.facts)) or ['unknown']

    def seeds(self) -> set:
        """The episode seeds it played (none for the games)."""
        return {row['seed'] for row in self.rows if row.get('seed') is not None}

    def describe(self) -> str:
        """The column's line of a table's head: what played, on which code, which seeds."""
        if self.kind == 'games':
            fact = self.facts[0] if self.facts else {}
            return (f"**{self.name}**: the games' own visits from the same arrivals ({fact.get('model') or '?'}; "
                    f"code {', '.join(self.codes())}; one visit an arrival; {len(self.rows):,} visits)")
        teachers = list(dict.fromkeys(str(f.get('teacher') or f.get('checkpoint') or '?') for f in self.facts))
        shas = list(dict.fromkeys(str(f.get('checkpoint_sha1') or '?')[:12] for f in self.facts))
        seeds = self.seeds()
        each = list(dict.fromkeys(f.get('episodes_per_state') for f in self.facts))
        block = f"seeds {min(seeds)}-{max(seeds)}" if seeds else 'no seeds'
        return (f"**{self.name}**: {', '.join(teachers[:4])}{', ...' if len(teachers) > 4 else ''} "
                f"(sha1 {', '.join(shas[:4])}{', ...' if len(shas) > 4 else ''}); code {', '.join(self.codes())}; "
                f"{', '.join(str(e) for e in each)} an arrival, {block}; {len(self.rows):,} runs")

    def only(self, doors: Optional[Iterable[str]] = None, skip: Optional[Iterable[str]] = None,
             families: Optional[Iterable[str]] = None) -> 'Read':
        """The read narrowed to doors beginning with one of ``doors`` (``3_59``, ``5_05c``), without those beginning
        with one of ``skip``, and to ``families``."""
        rows = filter_rows(self.rows, doors, skip, families)
        return Read(self.name, rows, self.facts, self.paths, self.kind, self.doors)

    def at_doors(self, doors: Iterable[str]) -> 'Read':
        """The read at exactly these doors (a reference beside a candidate: the previous generation's teachers are
        one read of every door, and a table's column is the doors the candidate played), with the sources that
        played them."""
        doors = set(doors)
        rows = [row for row in self.rows if row['door'] in doors]
        families = {row['family'] for row in rows}
        facts = [fact for fact in self.facts
                 if ('family' not in fact and 'families' not in fact) or fact.get('family') in families
                 or families & set(fact.get('families') or ())] or self.facts
        return Read(self.name, rows, facts, self.paths, self.kind, self.doors)


def filter_rows(rows: list, doors=None, skip=None, families=None) -> list:
    doors, skip = tuple(doors or ()), tuple(skip or ())
    families = None if not families else set(families)
    return [row for row in rows
            if (not doors or row['door'].startswith(doors)) and not (skip and row['door'].startswith(skip))
            and (families is None or row['family'] in families)]


def family_files(folder: Path) -> list:
    """A read folder's family files (every ``*.json`` that holds episode records is one; the tool's own files and
    2.0.6.0's ``table.json`` are not)."""
    return [path for path in sorted(Path(folder).glob('*.json'))
            if path.name not in NOT_FAMILIES and not path.name.startswith('table')]


def _load_folder(folder: Path) -> tuple[list, list, dict]:
    """(rows, facts, doors) of one read folder."""
    manifest_path = folder / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else None
    cached = folder / ROWS
    if manifest is not None and cached.is_file():
        rows = json.loads(cached.read_text(encoding='utf-8'))
        for row in rows:
            row['game'] = None if row['game'] is None else tuple(row['game'])
        return rows, [manifest], manifest.get('doors') or {}
    files = family_files(folder)
    rows, facts = [], []
    for path in files:
        try:
            result = json.loads(path.read_text(encoding='utf-8'))
        except ValueError as error:
            raise ReadError(f"{path}: not JSON ({error})") from None
        if not isinstance(result, dict) or 'records' not in result:
            continue
        family = result.get('specialist') or path.stem
        rows += [episode_row(record, family) for record in result['records']]
        facts.append({**{key: result.get(key) for key in FACTS}, 'family': family, 'source': str(path)})
    if not rows:
        raise ReadError(f"{folder}: no episode records (a read's folder holds FAMILY.json files with `records`)")
    if manifest is not None:
        return rows, [manifest], manifest.get('doors') or {}
    for fact in facts:              # an old read names its run only by its checkpoint's path
        fact['teacher'] = teacher_of(fact.get('checkpoint'))
    return rows, facts, {}


def teacher_of(checkpoint: Optional[str]) -> Optional[str]:
    """A store run's name from its checkpoint's path (``.../runs/gen7-rooms/r1/checkpoints/it001274/ckpt.pt`` is
    ``gen7-rooms/r1@it1274``); the path itself otherwise."""
    if not checkpoint:
        return None
    found = re.search(r'/runs/([^/]+/[^/]+?)(?:/checkpoints/it0*(\d+))?/ckpt\.pt$', str(checkpoint))
    if found is None:
        return str(checkpoint)
    return found.group(1) + (f"@it{found.group(2)}" if found.group(2) else '')


def expand(source: str) -> list:
    """The folders a source names: ``DIR``, ``DIR1,DIR2`` or a glob (``arrive/g5/*/``)."""
    folders = []
    for part in str(source).split(','):
        part = part.strip()
        if not part:
            continue
        found = [Path(p) for p in (sorted(glob(part)) if any(c in part for c in '*?[') else [part])
                 if Path(p).is_dir()]
        if not found:
            raise ReadError(f"{part}: no such read folder")
        folders += found
    if not folders:
        raise ReadError(f"{source}: no read folder")
    return folders


def load(source, name: Optional[str] = None) -> Read:
    """The read in ``source`` (a folder, several joined by commas, or a glob: a teacher read family by family, the
    previous generation's teachers a folder each), every episode a row."""
    folders = expand(source) if not isinstance(source, (list, tuple)) else [Path(p) for p in source]
    rows, facts, doors = [], [], {}
    for folder in folders:
        found, said, known = _load_folder(folder)
        rows += found
        facts += said
        doors.update(known)
    seen = set()
    for row in rows:
        key = (row['family'], row['state'], row['seed'])
        if key in seen:
            raise ReadError(f"{source}: {row['state']} seed {row['seed']} is there twice ({row['family']}): two "
                            f"folders of one read hold the same episodes")
        seen.add(key)
    return Read(name or folders[0].name, rows, facts, [str(f) for f in folders], 'read', doors)


def parse_named(text: str) -> tuple[str, str]:
    """``NAME=SOURCE`` -> (NAME, SOURCE); a bare source is named by its last folder."""
    name, sep, source = text.partition('=')
    if not sep:
        source = text
        name = 'games' if source.startswith('games:') else Path(source.split(',')[0].rstrip('/')).name
    if not name or not source:
        raise ReadError(f"{text!r}: a column is NAME=DIR or NAME=games:FILE")
    return name, source


# ------------------------------------------------------------------------------------------------ the games

@dataclass
class Games:
    """The games' own visits by (game seed, visit index): {'frames', 'success', 'hits', 'ending'} each."""
    visits: dict
    facts: dict = field(default_factory=dict)

    def rows(self, played: Iterable[dict]) -> tuple[list, int]:
        """(one row an arrival of ``played`` rows' arrivals: what the game did from it; the arrivals it has no visit
        for)."""
        rows, missing, seen = [], 0, set()
        for row in played:
            if row['state'] in seen or row['game'] is None:
                continue
            seen.add(row['state'])
            visit = self.visits.get(row['game'])
            if visit is None:
                missing += 1
                continue
            rows.append({'family': row['family'], 'state': row['state'], 'door': row['door'], 'game': row['game'],
                         'seed': None, 'success': bool(visit['success']), 'ending': visit['ending'],
                         'frames': int(visit['frames']), 'hits': int(visit['hits'])})
        return rows, missing

    def read(self, name: str, played: Iterable[dict]) -> tuple[Read, int]:
        rows, missing = self.rows(played)
        return Read(name, rows, [self.facts], [self.facts.get('source', '')], 'games'), missing


def load_games(path) -> Games:
    """The games' visits from ``games.json`` (``play.games``) or 2.0.6.0's ``ref/visits.pkl`` ({(seed, index):
    (step, frames, passed, hits, hearts in, bombs in, hearts out, bombs out, outcome)}: a pickle, so only a file of
    ours is ever named here)."""
    path = Path(path)
    if not path.is_file():
        raise ReadError(f"{path}: no such games file")
    if path.suffix == '.pkl':
        with open(path, 'rb') as file:
            old = pickle.load(file)
        visits = {key: {'frames': v[1], 'success': bool(v[2]), 'hits': v[3], 'ending': v[8]}
                  for key, v in old.items()}
        described = path.parent / 'reference.json'
        source = json.loads(described.read_text(encoding='utf-8')).get('source') if described.is_file() else None
        return Games(visits, {'model': source or path.name, 'code': 'their own (not on record)',
                              'source': str(path)})
    found = json.loads(path.read_text(encoding='utf-8'))
    if found.get('kind') != GAMES_KIND:
        raise ReadError(f"{path}: not a games file (kind {found.get('kind')!r}; `teacher games SNAPSHOT --out FILE`)")
    visits = {}
    for key, (frames, ending, hits) in found['visits'].items():
        seed, index = key.split(':')
        visits[(int(seed), int(index))] = {'frames': frames, 'success': ending in WON, 'hits': hits,
                                           'ending': ending}
    return Games(visits, {'model': found.get('model'), 'code': (found.get('played') or {}).get('code') or 'unknown',
                          'source': str(path), 'harvest': found.get('harvest')})


def load_column(text: str, candidate: Read) -> tuple[Read, list]:
    """A reference column ``NAME=DIR`` or ``NAME=games:FILE`` beside ``candidate``: (the read, notes).  The games'
    column holds the visits of the arrivals the candidate played."""
    name, source = parse_named(text)
    if source.startswith('games:'):
        read, missing = load_games(source[len('games:'):]).read(name, candidate.rows)
        return read, ([f"{name}: {missing} of the arrivals played have no visit of the games on record"]
                      if missing else [])
    return load(source, name), []
