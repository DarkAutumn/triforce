"""The demonstration rewrite (2.0.5.1, the owner, Dec 15 and 17; ``docs/demo-rewrite.md``): a version's own
demonstrations, from its official whole games, put right in three ways and replayed with its student, so no kept
visit spoils a bomb with a swing, takes the wrong swing (plain against split), or lays a bomb that hits nothing.

    python -m triforce.demo_rewrite scan SAMPLE --name NAME [--jobs N] [--limit N] [--rooms ROOM ...]
                                     [--rewalk-left STEP ...]
    python -m triforce.demo_rewrite rewalk --name NAME --student TEAM [--jobs N] [--branches B] [--keep K]
                                       [--restarts R] [--finishers N] [--budget-frames F] [--wall S]
                                       [--segment-frames F] [--act MODE] [--limit N] [--rooms ROOM ...]
                                       [--retry REASON ...] [--trace] [--estimate]
    python -m triforce.demo_rewrite finish --name NAME --base DEMOS [--install] [--min-fixed F] [--force] [--jobs N]
                                       [--rerender [--parity-only] [--as NAME2]]
    python -m triforce.demo_rewrite status --name NAME

**The three defects** (doc §1), each judged on the very play whose rows are kept: a **wrong swing**
(``zelda::swing_check``, ``Env.judge_swing``: the swings played from the decision's state, a split where a split of
its kind hits two monsters, a plain swing where it hits one; the swings that would spoil a live bomb are never the
right one); a **missed bomb** (``Env.bombs``, ``zelda::bomb_check``: a bomb whose blast hurt no monster, opened no
route wall and caught no Dodongo); a **bomb spoiled by a swing** (the critic's spoiled bomb with an unlanded target a
swing touched).

**The aids** (doc §2, ``Aids.decide``): at every decision of the rewalk, the student's chosen action is checked
before it is played. BOMB d whose look-ahead hits nothing (``Env.check_bomb``) is masked; a swing while a bomb is
live that would spoil it (``Env.check_spoil``) is masked with the swings sweeping its way (``sweep``); the student
draws again from what is left (its act mode, the masked actions' probability zero), until an action passes (MOVE and
WAIT always do); then a swing is judged and put right (``Aids.right_swing``).

**Pass 1, scan** (one job; progress: replays inspected): every visit of the sample (``visit_index sample``, criteria
version 3) played again through today's env from its entry state with its recorded actions
(``visit_index.play_recorded``), every swing judged and every bomb followed; its defects in the ledger
(``scan.jsonl``), its rows beside it (``scan/rows/``).

**Pass 2, rewalk** (one job; progress: visits rewalked): each visit with a defect played to its first one, then a
segment-wise beam search with the student from there (``Search``), every decision through the aids; a branch hit,
failed, with a missed or spoiled bomb, or taking a refused treasure is discarded; of the first ``--finishers`` verified ones (``verify``: the replay, the visit criteria
and the defects again) the one at the median of their frames is kept, slower than the original or not (2.1.0.0, the
lead, Dec 26: the fastest of hundreds of lines is as fast as the luck it was picked for; until then the fastest).

**finish** (one job; progress: visits rechecked): every fixed visit replayed and checked again (``recheck``), then
the base demonstrations with each rewritten route step's file rebuilt and ``demo-rewrite.json`` (the manifest); with
``--install`` the demos snapshot ``NAME``.

**The work folder** of a name is ``<store>/jobs/<job>-<label>/demo-rewrite/<NAME>/`` of the job that first scanned
it, found again by name (``--work DIR`` puts it elsewhere): a stopped pass (SIGTERM) loses at most what was in flight
and runs again from its ledger.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from . import jobs, paths
from . import visit_index as V

visit_key = V.visit_key

KIND = 'demo-rewrite'
PLAN = 'plan.json'
SCAN_LEDGER = 'scan.jsonl'
REWALK_LEDGER = 'rewalk.jsonl'
SCAN_ROWS = 'scan/rows'
REWALK_ROWS = 'rewalk/rows'
TRACE = 'rewalk/trace'
CORPUS = 'corpus'
MANIFEST = 'demo-rewrite.json'
SWING_KINDS = ('SWORD', 'BEAMS')            # judged plain against split (zelda::swing_check)
SPOIL_KINDS = ('SWORD', 'BEAMS', 'ARROW')   # spoil-checked while a bomb is live (the ledger's SWING_BITS)
DEFECTS = ('wrong-swing', 'missed-bomb', 'spoiled-bomb')
# ``scan --rewalk-left STEP``: a visit of such a step that leaves the recording (a play change since the games: 9x42's
# opening macro) is no drop but a visit to rewalk from its entry state, whole (doc §3).
LEFT = 'left-recording'
LEFT_REASONS = ('frames', 'diverged', 'ending')
OPPOSITE = {'N': 'S', 'S': 'N', 'W': 'E', 'E': 'W'}
RAM_SIZE = 0x2800                   # a recorded frame: RAM then PRG-RAM (``Env.take_frames``)
# unqualified_stop: finishers failing the criteria, none passing, before a visit stops (`unqualified`); a retry round
# raises it (a drop left by every line so far may be picked up, or not dropped, on another).
DEFAULTS = {'branches': 12, 'keep': 4, 'restarts': 4, 'finishers': 8, 'budget_frames': 150_000, 'wall': 240.0,
            'segment_frames': 480, 'act': 'student', 'unqualified_stop': 8}
HOPELESS = 3                        # passes in a row with no branch surviving a segment end a visit with no finisher
EXCEPTION = 'exception'             # an item's status when it raised: done again by the next run, blocking finish
DISCARDS = ('hit', 'failed', 'bomb-missed', 'bomb-spoiled', 'refused-taken', 'stuck', 'error')


class CorpusError(Exception):
    """A refused run (the message says why)."""


# ------------------------------------------------------------------------------------------------ the work folder

def work_dir(name: str, work: Optional[str] = None, create: bool = False) -> Path:
    """The work folder of ``name``: under ``work`` when given, else the job folder that first made it (found by its
    plan), else (``create``) a new one in this job's folder."""
    if not name or '/' in name or name.startswith('.'):
        raise CorpusError(f"bad name {name!r}")
    if work is not None:
        folder = Path(work) / name
    else:
        found = sorted(p.parent for p in paths.jobs_dir().glob(f'*/{KIND}/{name}/{PLAN}'))
        if len(found) > 1:
            raise CorpusError(f"{name}: two work folders ({', '.join(map(str, found))}); name one with --work")
        if found:
            return found[0]
        if not create:
            raise CorpusError(f"{name}: no work folder (no scan made it); `scan` first")
        from . import store                                  # pylint: disable=import-outside-toplevel
        folder = store.output_dir(f'{KIND}/{name}')
    if not create and not (folder / PLAN).is_file():
        raise CorpusError(f"{folder}: no {PLAN} (no scan made it); `scan` first")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class Ledger:
    """A pass's resume ledger: one JSON line per finished item (``key``), appended and synced as each finishes, so a
    stop loses only what was in flight; a line torn by a stop mid-write is cut off when the ledger is opened."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.is_file():
            data = self.path.read_bytes()
            if data and not data.endswith(b'\n'):
                keep = data.rfind(b'\n') + 1
                with open(self.path, 'r+b') as file:
                    file.truncate(keep)

    def lines(self) -> list:
        if not self.path.is_file():
            return []
        with open(self.path) as file:
            return [json.loads(line) for line in file if line.strip()]

    def done(self) -> dict:
        return {line['key']: line for line in self.lines()}

    def append(self, line: dict) -> None:
        with open(self.path, 'a') as file:
            file.write(json.dumps(line, sort_keys=True) + '\n')
            file.flush()
            os.fsync(file.fileno())


def write_npz(path: Path, arrays: dict) -> None:
    """``arrays`` to ``path`` atomically (a stop mid-write leaves no file the ledger names)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as file:
        np.savez_compressed(file, **arrays)
    os.replace(tmp, path)


def read_plan(folder: Path) -> dict:
    return json.loads((folder / PLAN).read_text())


def write_plan(folder: Path, plan: dict) -> None:
    from .events import write_json_atomic                    # pylint: disable=import-outside-toplevel
    write_json_atomic(folder / PLAN, plan)


def sha1_file(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ the sample

def room_of(row: dict) -> str:
    """A sampled visit's room in the owner's notation (``5x65``; a cave ``0x77c``), as the index labels it."""
    return row['room']


ROOM_LABEL = re.compile(r'^[0-9]x[0-9a-f]{2}c?$')        # the index's room labels: 5x65, 0x2c, a cave 0x77c


def parse_rooms(rooms) -> Optional[set]:
    """``--rooms`` as the index's room labels (``5x65``, ``0x2c``, a cave ``0x77c``; ``store.parse_room`` reads the
    owner's other spellings of a room: ``ox2c``, ``5:0x65``)."""
    if not rooms:
        return None
    from . import store                                      # pylint: disable=import-outside-toplevel
    out = set()
    for part in (p.strip().lower() for text in rooms for p in text.split(',') if p.strip()):
        if ROOM_LABEL.match(part):
            out.add(part)
        else:
            tag = store.parse_room(part)
            out.add('0x' + tag[2:] if tag.startswith('ox') else tag)
    return out


def check_sample(header: dict, sample: Path) -> None:
    """Refuses a sample of an index built under other visit criteria than this code's (version 3: a refused
    treasure taken fails; doc §5)."""
    if header.get('criteria_version') != V.CRITERIA_VERSION:
        raise CorpusError(f"{sample}: sampled from an index of criteria version {header.get('criteria_version')}, "
                          f"this code judges version {V.CRITERIA_VERSION}: build the index again (visit_index build "
                          "+ merge), sample it again")


def sample_tasks(sample: Path, route: str, rooms: Optional[set] = None) -> list:
    """The sample's games as ``scan_game`` tasks (route, the set's folder, its visits), in (set, seed) order; with
    ``rooms``, only the visits in those rooms (and only the games that have one)."""
    header, rows = V.read_sample(sample)
    check_sample(header, sample)
    if rooms is not None:
        rows = [r for r in rows if room_of(r) in rooms]
    return [t for t in V.sample_games(header, rows, route=route) if t[2]]


def game_key(row: dict) -> str:
    return f"{row['set']}/{row['seed']}"


def rows_name(key: str) -> str:
    return key.replace('/', '-') + '.npz'


# ------------------------------------------------------------------------------------------------ the aids

def joint(action) -> int:
    """A (kind, direction, third) action's joint index (kind × 32 + direction × 4 + third)."""
    k, d, u = (int(x) for x in action)
    return k * 32 + d * 4 + u


def text_of(action) -> str:
    """A (kind, direction, third) action as text (``SWORD E SPLIT``, ``MOVE N 16``)."""
    from .actions import Action                              # pylint: disable=import-outside-toplevel
    return str(Action.from_indices(*(int(x) for x in action)))


def indices(text: str) -> tuple:
    from .demos import action_indices                        # pylint: disable=import-outside-toplevel
    return tuple(action_indices(text))


def sweep(text: str) -> list:
    """The swings masked with ``text`` when it fails the spoil check, untested (doc §2.3, from the executor's sides: a
    split ``K d SPLIT`` presses facing opposite(d) and turns to d, its beam leaves toward d): a plain ``SWORD d``
    masks the SWORD and BEAMS swings through d (``d``, ``d SPLIT``, ``opposite(d) SPLIT``: the same blade, and a beam);
    a plain ``BEAMS d`` only the BEAMS ones (its spoil may be the beam's alone); a split or an ARROW itself only."""
    parts = text.split()
    if parts[0] not in SWING_KINDS or 'SPLIT' in parts or parts[1] not in OPPOSITE:
        return [text]
    d, o = parts[1], OPPOSITE[parts[1]]
    kinds = ('SWORD', 'BEAMS') if parts[0] == 'SWORD' else ('BEAMS',)
    return [t for k in kinds for t in (f'{k} {d}', f'{k} {d} SPLIT', f'{k} {o} SPLIT')]


class Aids:
    """The checks at a decision (doc §2), each remembered by the machine (its RAM) and the action, so a later pass,
    a verification or a sibling branch meeting the same state pays nothing; ``frames`` counts what they played
    (the search's budget), ``tally`` what they did."""

    def __init__(self):
        self.memo: dict = {}
        self.frames = 0
        self.tally: Counter = Counter()

    def _remember(self, env, what: str, key, play):
        k = (hashlib.sha1(bytes(env.state.ram)).digest(), what, key)
        if k not in self.memo:
            out = play()
            self.memo[k] = out
            self.frames += self._cost(what, out)
        else:
            self.tally[f'{what}-remembered'] += 1
        return self.memo[k]

    @staticmethod
    def _cost(what: str, out) -> int:
        if out is None:
            return 0
        if what == 'judge':
            return sum(t['frames'] for t in [out['taken'], *out['tries']])
        return int(out['frames'])

    def bomb(self, env, text: str) -> Optional[dict]:
        """The bomb check (``Env.check_bomb``): None when BOMB lays no bomb."""
        return self._remember(env, 'bomb', text, lambda: env.check_bomb(text))

    def spoil(self, env, text: str) -> Optional[dict]:
        """The spoil check (``Env.check_spoil``): None with no bomb live."""
        return self._remember(env, 'spoil', text, lambda: env.check_spoil(text))

    def judge(self, env, text: str, exclude: list) -> Optional[dict]:
        return self._remember(env, 'judge', (text, tuple(exclude)),
                              lambda: env.judge_swing(text, list(exclude) or None))

    def right_swing(self, env, text: str, live: bool) -> tuple:
        """The swing judge with its exclusions found lazily (doc §1.1, §2.1): judged; a right swing named while a bomb
        is ``live`` is spoil-checked, and one that fails is excluded and the swing judged again. Right is then a
        function of the state alone, the same in the scan, the rewalk and the verification. (the last judgement,
        the right swing's text or None when ``text`` is right, the swings excluded)."""
        spoilers: list = []
        while True:
            j = self.judge(env, text, spoilers)
            if j is None or not j['wrong']:
                return j, None, spoilers
            right = j['right']
            if live:
                s = self.spoil(env, right)
                if s is not None and s['fails']:
                    spoilers.append(right)
                    self.tally['judge-spoiler'] += 1
                    continue
            return j, right, spoilers

    def decide(self, env, pick) -> tuple:
        """One decision through the aids (doc §2.1): ``pick(masked)`` gives the action to check (a joint set it must
        not be; None when nothing is left), until one passes. (the action to play or None: nothing left, the note:
        what was drawn, masked and why, put right, played)."""
        masked: set = set()
        note: dict = {'drawn': [], 'masked': []}
        live = bool(env.bombs['live'])
        while True:
            action = pick(masked)
            if action is None:
                self.tally['stuck'] += 1
                note['stuck'] = True
                return None, note
            text = text_of(action)
            note['drawn'].append(text)
            kind = text.split()[0]
            if kind == 'BOMB':
                c = self.bomb(env, text)
                if c is not None and not c['hits']:
                    masked.add(joint(action))
                    note['masked'].append([text, 'bomb-misses'])
                    self.tally['bomb-masked'] += 1
                    continue
            if live and kind in SPOIL_KINDS:
                s = self.spoil(env, text)
                if s is not None and s['fails']:
                    swept = sweep(text)
                    masked.update(joint(indices(t)) for t in swept)
                    note['masked'].append([text, f"spoils-{s['why']}", swept])
                    self.tally['spoil-masked'] += 1
                    self.tally['sweep-masked'] += len(swept) - 1
                    continue
            if kind in SWING_KINDS:
                _, right, _ = self.right_swing(env, text, live)
                if right is not None:
                    action = indices(right)
                    note['put_right'] = [text, right]
                    self.tally['swing-put-right'] += 1
            note['played'] = text_of(action)
            return tuple(action), note


def interesting(note: dict) -> bool:
    """A decision the aids changed (something masked or put right)."""
    return bool(note.get('masked') or note.get('put_right') or note.get('stuck'))


# ------------------------------------------------------------------------------------------------ pass 1: scan

def swing(text: str) -> bool:
    return text.split()[0] in SWING_KINDS


def bomb_defects(bombs: dict) -> list:
    """The record's (``Env.bombs``) missed bombs and bombs spoiled by a swing, as defects (decision: the laying BOMB,
    the first spoiling swing); a bomb still pending at the visit's end is judged by what it did so far."""
    out = []
    for b in [*bombs['ended'], *bombs['pending']]:
        if b['spoiled_by_swing']:
            out.append({'k': int(min(b['spoilers'])), 'kind': 'spoiled-bomb', 'laid': b['laid'],
                        'spoilers': b['spoilers'], 'missed': b['missed']})
        if b['missed']:
            out.append({'k': int(b['laid']), 'kind': 'missed-bomb', 'predicted': b['predicted'],
                        'cut_short': b['cut_short']})
    return out


def scan_visit(row: dict, route: str, replay: dict, game, links: Path, aids: Aids, check_ram: bool = True,
               rewalk_left: bool = False) -> tuple[dict, Optional[dict]]:
    """One visit played again with its recorded actions, every swing judged and every bomb followed: (its ledger
    record, its rows or None). The play is the converter's (``play_recorded``), its RAM check on as ``visit_index
    demos`` has it: a visit that leaves the recording (``diverged``) is dropped as the base demos drop it, never a
    rewrite candidate. ``rewalk_left`` (``scan --rewalk-left``, the visit's step's): such a visit (``LEFT_REASONS``)
    is kept instead, with no rows and one defect, ``left-recording`` at decision 0, so the rewalk plays it whole from
    its entry state; its baseline is the recording's frames from its first decision to its end. ``check_ram=False``
    is for the tests' fixture visits, which carry no whole replay."""
    from .demos import demo_arrays                           # pylint: disable=import-outside-toplevel
    from .arrivals import door_of_step                       # pylint: disable=import-outside-toplevel
    step = _route_steps(route)[row['step']]
    out = {'step': row['step'], 'index': row['index'], 'room': row['room'], 'door': door_of_step(step),
           'family': row['specialist'], 'frame_in': row['frame_in'], 'decisions': row['decisions'],
           'recorded_frames': row['frames'], 'swings': 0, 'judged': 0, 'chances': 0, 'unjudged': 0, 'refused': 0,
           'whys': Counter(), 'defects': []}
    defects = []

    def judge(env, k, text, frame):
        if not swing(text):
            return
        out['swings'] += 1
        j, right, spoilers = aids.right_swing(env, text, bool(env.bombs['live']))
        if j is None:
            out['unjudged'] += 1                             # the executor refused the recorded swing: reported
            return
        tries = [j['taken'], *j['tries']]
        out['judged'] += len(tries)
        out['refused'] += j['refused']
        out['whys'][j['why']] += 1
        out['chances'] += any(t['sides'] == (True, True) and len(t['hit']) >= 2 for t in tries)
        if right is not None:
            hit = next((t for t in tries if t['action'] == right), None)
            defects.append({'k': k, 'kind': 'wrong-swing', 'frame': frame, 'taken': text, 'why': j['why'],
                            'right': right, 'excluded': spoilers, 'taken_hits': len(j['taken']['hit']),
                            'right_hits': None if hit is None else len(hit['hit'])})

    try:
        played = V.play_recorded(row, route, replay, game, links, check_ram=check_ram, on_decision=judge)
    except V.Dropped as drop:
        if rewalk_left and drop.reason in LEFT_REASONS:
            lo = int(np.searchsorted(replay['frames'], row['frame_in']))
            # The recorded play's swings and bombs up to where it left are not the visit's: nothing of it is kept.
            out.update(status='ok', baseline=int(row['frame_out']) - int(replay['frames'][lo]), bombs=0, swings=0,
                       judged=0, chances=0, unjudged=0, refused=0, whys=Counter(),
                       defects=[{'k': 0, 'kind': LEFT, 'reason': drop.reason, 'detail': drop.detail}])
            return out, None
        out.update(status=drop.reason, detail=drop.detail)
        return out, None
    bombs = played.env.bombs
    defects += bomb_defects(bombs)
    out.update(status='ok', baseline=played.frames, bombs=len(bombs['ended']),
               defects=sorted(defects, key=lambda d: (d['k'], d['kind'])))
    return out, demo_arrays(played.observations, played.actions)


def scan_game(task: tuple) -> dict:
    """A game's sampled visits scanned (``scan_visit``), its rows written to ``rows_dir``: its ledger line. An
    unexpected exception is the visit's (``status: exception`` with the traceback; the game's other visits keep
    theirs), not the pass's: a rerun scans it again."""
    import traceback                                         # pylint: disable=import-outside-toplevel
    route, set_dir, rows, rows_dir, left = task
    started = time.time()
    rows = sorted(rows, key=lambda r: r['frame_in'])
    key = game_key(rows[0])
    visits, arrays = [], {}
    aids = Aids()

    def raised(r: dict) -> dict:
        return {'step': r['step'], 'index': r['index'], 'room': r['room'], 'family': r['specialist'],
                'frame_in': r['frame_in'], 'status': EXCEPTION, 'detail': traceback.format_exc(limit=8),
                'defects': []}

    try:
        replay, game = V.game_replay(set_dir, rows[0]['replay'])
    except Exception:                                        # noqa: BLE001  the game's, written down
        replay = None
        visits = [raised(r) for r in rows]
    if replay is not None:
        with tempfile.TemporaryDirectory(prefix='demo-rewrite-') as links:
            for row in rows:
                try:
                    record, rows_of = scan_visit(row, route, replay, game, Path(links), aids,
                                                 rewalk_left=row['step'] in left)
                except Exception:                            # noqa: BLE001  the visit's, written down
                    record, rows_of = raised(row), None
                visits.append(record)
                if rows_of is not None:
                    arrays.update({f"{row['index']}/{k}": v for k, v in rows_of.items()})
    # One file per ledger line, named by its visits: a later scan of the same game's other visits (a dry run with
    # --rooms first, a visit that raised) writes its own.
    tag = hashlib.sha1(','.join(str(r['index']) for r in rows).encode()).hexdigest()[:10]
    name = rows_name(f"{key}/{tag}") if arrays else None
    if name is not None:
        write_npz(Path(rows_dir) / name, arrays)
    return {'key': key, 'set': rows[0]['set'], 'seed': rows[0]['seed'], 'replay': rows[0]['replay'],
            'replay_sha1': sha1_file(Path(set_dir) / rows[0]['replay']), 'visits': visits, 'rows_file': name,
            'version': swing_check_version(), 'seconds': round(time.time() - started, 2),
            'aids': dict(aids.tally), 'aid_frames': aids.frames}


def scan(args) -> int:
    """Pass 1 (module doc)."""
    from . import registry                                   # pylint: disable=import-outside-toplevel
    sample = Path(args.sample).resolve()
    rooms = parse_rooms(args.rooms)
    tasks = sample_tasks(sample, args.route, rooms)
    if any(registry.wand_on(V.demo_task(s['specialist'], args.route)) for s in _route_steps(args.route)):
        raise CorpusError(f"{args.route}'s tasks offer the magic wand: the corrections know the sword's own swings alone "
                          "(``sweep``), and the corpus is written under any%'s observation schema")
    jobs.require_job()
    folder = work_dir(args.name, args.work, create=True)
    left = sorted(set(args.rewalk_left or ()))
    plan = {'kind': KIND, 'name': args.name, 'route': args.route, 'sample': str(sample),
            'sample_sha1': sha1_file(sample), 'swing_check': swing_check_version(), 'ram_check': True,
            'criteria_version': V.CRITERIA_VERSION, 'rewalk_left': left, 'code': V.code_info()}
    if (folder / PLAN).is_file():
        old = read_plan(folder)
        if (old['sample'], old['sample_sha1'], old['route']) != (plan['sample'], plan['sample_sha1'], plan['route']):
            raise CorpusError(f"{folder}: scanned from {old['sample']} ({old['route']}), not {sample}: another name")
        check_version(old)
        if old.get('rewalk_left', []) != left:
            raise CorpusError(f"{folder}: scanned with --rewalk-left {old.get('rewalk_left', [])}, not {left}: the "
                              "same steps to go on, or another name")
        plan = {**old, 'scans': old.get('scans', []) + [{'code': plan['code'], 'started': time.time()}]}
    else:
        plan['scans'] = [{'code': plan['code'], 'started': time.time()}]
    write_plan(folder, plan)
    ledger = Ledger(folder / SCAN_LEDGER)
    done = scanned_visits(ledger.lines())
    games = [(set_dir, [r for r in rows if visit_key(r) not in done]) for (_, set_dir, rows) in tasks]
    todo = [(set_dir, rows) for set_dir, rows in games if rows]
    finished = len(games) - len(todo)
    if args.limit is not None:
        todo = todo[:max(0, args.limit - finished)]
    total = finished + len(todo)
    print(f"scan {args.name}: {len(tasks)} replays with sampled visits"
          f"{' in ' + ', '.join(sorted(rooms)) if rooms else ''}, {finished} scanned already, {len(todo)} to scan "
          f"now with {args.jobs} processes; rewalked whole where they leave the recording: steps "
          f"{', '.join(map(str, left)) or 'none'}; work folder {folder}", flush=True)
    rows_dir = folder / SCAN_ROWS
    work = [(args.route, set_dir, rows, str(rows_dir), frozenset(left)) for set_dir, rows in todo]
    count = {'n': finished}
    jobs.progress(finished, total, 'replays', label='scan', force=True)
    started = time.time()

    def each(line):
        ledger.append(line)
        count['n'] += 1
        jobs.progress(count['n'], total, 'replays', label='scan')
        kinds = Counter(d['kind'] for v in line['visits'] for d in v.get('defects', []))
        needs = sum(bool(v.get('defects')) for v in line['visits'])
        print(f"{line['key']}: {len(line['visits'])} visits, {needs} to rewrite "
              f"({', '.join(f'{k} {n}' for k, n in sorted(kinds.items())) or 'no defect'}) ({count['n']}/{total}, "
              f"{time.time() - started:.0f}s)", flush=True)

    code = stoppable(scan_game, work, args.jobs, each)
    print(summary_text(folder), flush=True)
    return code


def scanned_visits(lines: list) -> set:
    """The visit keys the scan ledger's lines hold scanned (a visit that raised is scanned again)."""
    return {k for k, (_, v) in latest_visits(lines).items() if v['status'] != EXCEPTION}


def latest_visits(lines: list) -> dict:
    """Every scanned visit by its key: (its ledger line, its record), the latest line's where a visit was scanned
    again (after an error)."""
    return {f"{line['key']}/{v['index']}": (line, v) for line in lines for v in line['visits']}


def defective(folder) -> frozenset:
    """The visits a work folder's scan found a defect in (``visit_key``): what ``visit_index sample --scanned`` holds to
    half of a step's sample."""
    return frozenset(key for key, (_, v) in latest_visits(Ledger(Path(folder) / SCAN_LEDGER).lines()).items()
                     if v.get('defects'))


def check_version(plan: dict) -> None:
    """Refuses a work folder judged by another version of the swing rule (``zelda::swing_check::VERSION``) or of the
    visit criteria, scanned without the converter's RAM check (before Dec 17's issue 1), or whose sample file changed
    since it was scanned."""
    if plan.get('swing_check') != swing_check_version():
        raise CorpusError(f"{plan['name']}: scanned with swing_check version {plan.get('swing_check')}, this code's "
                          f"is {swing_check_version()}: scan again under another name")
    if plan.get('ram_check') is not True:
        raise CorpusError(f"{plan['name']}: scanned without the converter's RAM check (its visits that left the "
                          "recording kept): scan again under another name")
    if plan.get('criteria_version') != V.CRITERIA_VERSION:
        raise CorpusError(f"{plan['name']}: scanned under visit criteria {plan.get('criteria_version')}, this code's "
                          f"are {V.CRITERIA_VERSION}: scan again under another name")
    if sha1_file(plan['sample']) != plan['sample_sha1']:
        raise CorpusError(f"{plan['name']}: {plan['sample']} changed since it was scanned (SHA-1 "
                          f"{plan['sample_sha1']}): scan again under another name")


# ------------------------------------------------------------------------------------------------ the pool

class Stopped(Exception):
    """SIGTERM or SIGINT reached the pass."""


def _stop(signum, _frame):
    raise Stopped(signal.Signals(signum).name)


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def run_pool(fn, tasks: list, processes: int):
    """``fn`` over ``tasks`` in ``processes`` worker processes (in this one for 1), results as they finish; closing
    the generator stops the workers. A worker killed (the OOM killer) fails the pass loudly (``BrokenProcessPool``)
    rather than hanging it."""
    if processes <= 1:
        yield from map(fn, tasks)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed   # pylint: disable=import-outside-toplevel
    from multiprocessing import get_context                  # pylint: disable=import-outside-toplevel
    executor = ProcessPoolExecutor(processes, mp_context=get_context('spawn'), initializer=_worker_init)
    futures = []
    try:
        futures = [executor.submit(fn, task) for task in tasks]
        for future in as_completed(futures):
            yield future.result()
    finally:
        workers = list((getattr(executor, '_processes', None) or {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        for worker in workers:
            if worker.is_alive():
                worker.terminate()


def stoppable(fn, tasks: list, processes: int, each) -> int:
    """``run_pool(fn, tasks, processes)``, ``each(result)`` called as each finishes (it writes the ledger), with
    SIGTERM and SIGINT stopping it: the workers stopped, what finished kept, exit 143 (the owner's stop: one SIGTERM
    to the job, or ``systemctl --user stop UNIT``). 0 when every task finished."""
    old = {s: signal.signal(s, _stop) for s in (signal.SIGTERM, signal.SIGINT)}
    results = run_pool(fn, tasks, processes)
    try:
        for result in results:
            each(result)
    except Stopped as stop:
        print(f"stopped by {stop}: what finished is in the ledger; the same command goes on from there", flush=True)
        return 143
    finally:
        for s in old:                                        # a second signal mid-cleanup can't cut it short
            signal.signal(s, signal.SIG_IGN)
        results.close()
        for s, handler in old.items():
            signal.signal(s, handler)
    return 0


# ------------------------------------------------------------------------------------------------ the student

_STUDENTS: dict = {}
_ROUTE_STEPS: dict = {}


def _route_steps(route: str) -> list:
    from . import _native                                    # pylint: disable=import-outside-toplevel
    if route not in _ROUTE_STEPS:
        _ROUTE_STEPS[route] = _native.route_steps(route)
    return _ROUTE_STEPS[route]


_ROUTES: dict = {}


def _route(route: str):
    """``visit_index.Route`` (its routes.yaml read once a process: 0.8 s a read, once per finisher verified)."""
    if route not in _ROUTES:
        _ROUTES[route] = V.Route(route)
    return _ROUTES[route]


class TorchStudent:
    """A student network acting on one observation at a time on the CPU (a ``nets`` network, ``hitnet``, has no Rust
    copy: the pools serve it from torch): ``joint_log_probs(obs)`` as ``_native.Policy``'s, (``[1, 352]`` joint
    log-probs, ``[1]`` values)."""

    def __init__(self, network):
        import torch                                         # pylint: disable=import-outside-toplevel
        torch.set_num_threads(1)                             # one core a process: the pass runs --jobs of them
        self.torch, self.network = torch, network.to('cpu').eval()

    def joint_log_probs(self, obs: dict):
        with self.torch.no_grad():
            tensors = {k: self.torch.as_tensor(np.asarray(v)) for k, v in obs.items()}
            if hasattr(self.network, 'joint_and_value'):
                lp, value = self.network.joint_and_value(tensors)
            else:
                lp, value = self.network.joint_log_probs(tensors), self.network.get_value(tensors)
        return lp.float().numpy(), value.float().reshape(-1).numpy()


def student_policy(spec: str, route: str, step: int) -> tuple[str, object, str, str]:
    """The student team ``spec``'s network for route step ``step``, as a chain picks it (the step's room slot where
    the team has one, else the engine's key for the step, ``_native.step_policy``, over the team's view): (its policy
    key, the network (``TorchStudent``), its checkpoint file, its act mode: how the version's official games drew its
    actions). Loaded once a process, refused as a chain refuses it (``registry.check_forms`` on the family's task)."""
    from . import _native, registry, store                   # pylint: disable=import-outside-toplevel
    s = _route_steps(route)[step]
    family = s['specialist']
    view = store.team_view(spec)
    key = _native.step_policy(route, step, family)
    if not s['in_cave']:
        room = registry.room_policy(family, route, store.room_tag(s['level'], s['room']))
        if registry.room_pointer(family, view, route, store.split_room(room)[1]).is_file():
            key = room
    if (spec, key) not in _STUDENTS:
        path = registry.policy_checkpoint(key, view, route)
        network, saved = registry.load_model(path)
        registry.check_forms(saved, path, [V.demo_task(family, route)])
        _STUDENTS[(spec, key)] = (TorchStudent(network), str(store.out_of_view(path)), registry.act_mode(path))
    return (key, *_STUDENTS[(spec, key)])


# ------------------------------------------------------------------------------------------------ pass 2: rewalk

class Node:
    """A segment's start (or a branch's end): the env's state there, its observation, Link's health, the frames since
    the visit's first decision, the reward so far, the student's log-probs and value at the observation (one forward,
    kept for the branches that start here), the rows of the segment that led here (observation, action indices),
    the aids' notes of its decisions that something changed ((row index in the visit, note)) and the node before it;
    ``greedy``: on the student's own line; ``failure``: a finisher's failed criterion (``Search.finish``), else None."""

    __slots__ = ('state', 'obs', 'health', 'frames', 'reward', 'lp', 'value', 'rows', 'notes', 'parent', 'swings',
                 'overridden', 'greedy', 'failure')

    def __init__(self, state, obs, health: float, frames: int, reward: float, rows: list, parent: Optional['Node']):
        self.state, self.obs, self.health, self.frames, self.reward = state, obs, health, frames, reward
        self.rows, self.parent = rows, parent
        self.notes: list = []
        self.lp, self.value = None, 0.0
        self.swings = self.overridden = 0
        self.greedy = False
        self.failure: Optional[str] = None

    def all_rows(self) -> list:
        out, node = [], self
        while node is not None:
            out[:0] = node.rows
            node = node.parent
        return out

    def all_notes(self) -> list:
        out, node = [], self
        while node is not None:
            out[:0] = node.notes
            node = node.parent
        return out


class Search:
    """One visit's search from its first defect (module doc; docs/demo-rewrite.md §4). ``env``: the visit's env;
    ``policy``: the student; ``baseline``: the original's frames (reported, never a bound: the owner, Dec 17);
    ``verify(node)``: a finisher's failure of the visit criteria and the defects, or None; ``refuses``: the step
    refuses its room's treasure (a branch that takes it is discarded). The budget is ``budget_frames`` frames emulated
    (branches, the aids' checks and judgements, verifications; reproducible whatever the machine's load), ``wall``
    seconds a hard cap besides, from ``started`` (``time.monotonic``; default now): tested before every decision of a
    branch (a branch it stops ends ``out-of-time``), so a search overruns it by at most one decision's aids and one
    finisher's verification; ``trace``: keep every branch's end (``--trace``)."""

    def __init__(self, env, policy, act: str, baseline: int, knobs: dict, seed: int, verify, refuses: bool = False,
                 aids: Optional[Aids] = None, trace: bool = False, started: Optional[float] = None):
        self.env, self.policy, self.act, self.baseline, self.knobs = env, policy, act, baseline, knobs
        self.rng = np.random.default_rng(seed)
        self.verify, self.refuses = verify, refuses
        self.aids = aids if aids is not None else Aids()
        self.deadline = (time.monotonic() if started is None else started) + knobs['wall']
        self.finishers: list = []
        self.tally: Counter = Counter()
        self.trace: Optional[list] = [] if trace else None
        self.spent = 0
        self.taken_in = False

    def bound(self) -> Optional[int]:
        """The most frames a branch may take: twice the fastest verified finisher's (a line that lost its way); None
        before there is one."""
        return 2 * min(f.frames for f in self.finishers) if self.finishers else None

    def enough(self) -> bool:
        return len(self.finishers) >= self.knobs['finishers']

    def used(self) -> int:
        return self.spent + self.aids.frames

    def over(self) -> bool:
        """The budget is spent: frames emulated, or the wall-clock cap (``tally['over_wall']`` says which)."""
        return self.used() >= self.knobs['budget_frames'] or time.monotonic() >= self.deadline

    def given_up(self) -> bool:
        """``--unqualified-stop`` finishers failed the visit criteria and none passed (FableDemoImpl P2: each costs a
        replay, and such a line, a drop left say, is the student's habit there): stop, ``unqualified``."""
        return not self.finishers and self.tally['unqualified'] >= self.knobs['unqualified_stop']

    def forward(self, obs: dict) -> tuple[np.ndarray, float]:
        """The student's joint log-probs and value at ``obs``."""
        lp, values = self.policy.joint_log_probs({k: np.asarray(v)[None] for k, v in obs.items()})
        return np.asarray(lp[0], dtype=np.float32), float(np.asarray(values)[0])

    def choose(self, lp: np.ndarray, greedy: bool, masked=(), siblings=()) -> Optional[tuple[int, int, int]]:
        """The student's action from its log-probs ``lp`` (head indices): its most likely (``greedy``), else drawn by
        the act mode ``act`` (``_native.act_probabilities``: the student's own, as its games drew, with no stall
        count). ``masked`` (the aids', joint indices) have probability zero, hard: None when nothing is left;
        ``siblings`` (the first actions of the branches already started here) are left out while another is."""
        from . import _native                                # pylint: disable=import-outside-toplevel
        lp = lp.copy()
        if masked:
            lp[list(masked)] = -np.inf
            if not np.isfinite(lp).any():
                return None
        if siblings:
            rest = lp.copy()
            rest[list(siblings)] = -np.inf
            if np.isfinite(rest).any():
                lp = rest
        if greedy:
            j = int(np.argmax(lp))
        else:
            p = np.asarray(_native.act_probabilities(self.act, lp.tolist()), dtype=np.float64)
            j = int(self.rng.choice(len(p), p=p / p.sum()))
        return j // 32, (j // 4) % 8, j % 4

    def item_taken(self) -> bool:
        """The room's item-taken flag (a refused treasure's, ``visit_index`` criteria version 3), as the env's state
        reads it."""
        return bool(self.env.state.room['item_taken'])

    def segment(self, node: Node, greedy: bool, siblings=(), script=None, to_end: bool = False) -> tuple:
        """One branch from ``node`` to its next swing (judged, put right where wrong), the exit, or ``segment_frames``
        on (``to_end``: to the exit), every decision through the aids (``Aids.decide``): ``('survive' | 'finish',
        Node, first joint)``, or (a discard (``DISCARDS``), ``'pruned'`` or ``'out-of-time'`` (the wall), detail,
        first joint). ``script``: action indices played first while the aids let them through (the recorded tail; the
        first one masked ends it); ``siblings``: joint indices the first drawn action is not."""
        from .demos import legal                             # pylint: disable=import-outside-toplevel
        from .model import MASK_KEY                          # pylint: disable=import-outside-toplevel
        env, bound = self.env, self.bound()
        env.load(node.state)
        obs, health, frames, reward = node.obs, node.health, node.frames, node.reward
        rows, notes, swings, overridden, first, lp = [], [], 0, 0, None, node.lp
        script = list(script or ())
        ended_base = len(env.bombs['ended'])
        base = len(node.all_rows())
        while True:
            if time.monotonic() >= self.deadline:
                return 'out-of-time', f'decision {len(rows)}: the wall ({self.knobs["wall"]:g} s)', first
            if lp is None:
                lp = self.forward(obs)[0]
            scripted = tuple(script[0]) if script and legal(obs[MASK_KEY], script[0]) else None
            on_script = [scripted is not None]

            def pick(masked, lp=lp, scripted=scripted, on_script=on_script):
                if scripted is not None and on_script[0] and joint(scripted) not in masked:
                    return scripted
                on_script[0] = False
                return self.choose(lp, greedy, masked, siblings if first is None else ())

            action, note = self.aids.decide(env, pick)
            lp = None
            if script:
                if on_script[0]:
                    script.pop(0)
                else:
                    script = []
            if action is None:
                return 'stuck', f'decision {len(rows)}: the aids left nothing', first
            first = joint(action) if first is None else first
            # The segment closes at a swing the student chose (judged, and put right where wrong, whatever is played).
            swung = note['drawn'][-1].split()[0] in SWING_KINDS
            swings += swung
            overridden += 'put_right' in note
            if interesting(note):
                notes.append((base + len(rows), note))
            rows.append((obs, action))
            try:
                obs, r, terminated, truncated, info = env.step(list(action))
            except Exception as error:                       # noqa: BLE001  a refused step ends the branch
                self.spent += self.knobs['segment_frames']   # and costs budget, so a run of them ends the search
                return 'error', f'{type(error).__name__}: {error}', first
            reward += float(r)
            self.spent += int(info['total_frames']) - frames
            frames = int(info['total_frames'])
            if float(info['health']) < health:
                return 'hit', f"health {health:g} -> {float(info['health']):g} at frame {frames}", first
            health = float(info['health'])
            ended = env.bombs['ended']
            for b in ended[ended_base:]:
                if b['spoiled_by_swing']:
                    return 'bomb-spoiled', f"the bomb laid at decision {b['laid']} spoiled at frame {frames}", first
                if b['missed']:
                    return 'bomb-missed', f"the bomb laid at decision {b['laid']} hit nothing (frame {frames})", first
            ended_base = len(ended)
            if self.refuses and not self.taken_in and self.item_taken():
                return 'refused-taken', f'the refused treasure taken at frame {frames}', first
            if bound is not None and frames > bound:
                return 'pruned', f'{frames} frames, past {bound}', first
            done = terminated or truncated
            if done and info.get('outcome') != 'success':
                return 'failed', str(info.get('ending')), first
            if done and any(b['missed'] for b in env.bombs['pending']):
                return 'bomb-missed', f'a bomb still pending at the end hit nothing (frame {frames})', first
            boundary = swung or frames - node.frames >= self.knobs['segment_frames']
            if done or (boundary and not to_end):
                out = Node(None if done else env.save(), obs, health, frames, reward, rows, node)
                out.notes = notes
                out.swings, out.overridden = node.swings + swings, node.overridden + overridden
                if not done:
                    out.lp, out.value = self.forward(obs)
                return ('finish' if done else 'survive'), out, first

    def finish(self, node: Node) -> None:
        """A branch at the exit: a finisher once it passes the visit criteria and the defects (only verified
        finishers bound the search), else counted as ``unqualified``."""
        self.spent += node.frames
        failure = self.verify(node)
        if failure is None:
            self.finishers.append(node)
        else:
            node.failure = failure['reason']
            self.tally['unqualified'] += 1
            self.tally[f"unqualified:{failure['reason']}"] += 1

    def record(self, how: str, out, passes: int, rounds: int) -> None:
        """A branch's end in the trace: a finish's frames (verified, or the criterion it failed), a discard's or
        prune's detail."""
        if self.trace is not None:
            node = isinstance(out, Node)
            self.trace.append({'pass': passes, 'round': rounds, 'how': how, 'frames': out.frames if node else None,
                               'detail': out.failure if node else out,
                               'verified': node and out in self.finishers})

    def tail(self, root: Node, script: list) -> None:
        """The recorded actions from the first defect through the aids, then the student's own line, to the exit in
        one branch: where the correction changed little, a finisher near the visit's own speed for one line's cost."""
        how, out, _ = self.segment(root, True, script=script, to_end=True)
        self.tally['tail:' + how] += 1
        if how == 'finish':
            self.finish(out)
        self.record('tail:' + how, out, 0, 0)

    def run(self, root: Node, script: Optional[list] = None) -> tuple[list, Counter]:
        """Beam passes from ``root`` (each segment by segment: ``branches`` branches over the frontier, siblings'
        first actions all different, the best ``keep`` survivors by reward so far plus the student's value the next
        frontier; every branch of a segment discarded: the segment again, at most ``restarts`` times), until the
        budget is spent or ``finishers`` lines are verified; with none, until ``HOPELESS`` passes in a row in which no branch survives a
        segment (``tally['hopeless']``). The verified finishers, fewest frames first, and the tally."""
        if self.refuses:
            self.env.load(root.state)
            self.taken_in = self.item_taken()
        if script is not None:
            self.tail(root, script)
        root.greedy = True
        dead = 0
        restarting = False
        while not self.over() and not self.given_up() and not self.enough():
            if not self.finishers and dead >= HOPELESS:
                self.tally['hopeless'] = 1
                break
            frontier, alive = [root], False
            while frontier and not self.over() and not self.given_up() and not self.enough():
                per = max(1, self.knobs['branches'] // len(frontier))
                children, seen, ended = [], set(), Counter()
                for node in frontier:
                    firsts: set = set()
                    for b in range(per):
                        if self.over() or self.enough():
                            break
                        # The student's own line once a segment: a restart draws again instead.
                        greedy = node.greedy and b == 0 and not restarting
                        how, out, first = self.segment(node, greedy, () if greedy else firsts)
                        if first is not None:
                            firsts.add(first)
                        self.tally['branches'] += 1
                        self.tally[how] += 1
                        ended[how] += 1
                        if how == 'finish':
                            self.finish(out)
                            alive = True
                        elif how == 'survive':
                            alive = True
                            out.greedy = greedy
                            mark = (out.frames, hashlib.sha1(bytes(self.env.state.ram)).digest())
                            if mark not in seen:             # two branches at the same machine are one
                                seen.add(mark)
                                children.append(out)
                        if how != 'survive':
                            self.record(how, out, self.tally['passes'], self.tally['rounds'])
                self.tally['rounds'] += 1
                bound = self.bound()
                children = [c for c in children if bound is None or c.frames <= bound]
                if not children and not ended['finish'] and not ended['pruned'] and not self.over() \
                        and self.tally['restarts'] < self.knobs['restarts']:
                    self.tally['restarts'] += 1              # every branch discarded: the segment again (a visit's cap)
                    if self.trace is not None:
                        self.trace.append({'pass': self.tally['passes'], 'round': self.tally['rounds'] - 1,
                                           'how': 'restart', 'frames': None, 'detail': dict(ended),
                                           'verified': False})
                    restarting = True
                    continue
                restarting = False
                frontier = sorted(children, key=lambda c: (-(c.reward + c.value), c.frames))[:self.knobs['keep']]
            if self.trace is not None:
                self.trace.extend({'pass': self.tally['passes'], 'how': 'running-at-end', 'frames': c.frames}
                                  for c in frontier)
            root.greedy = False                              # the student's own line: the first pass only
            self.tally['passes'] += 1
            dead = 0 if alive else dead + 1
        self.tally.update({f'aid:{k}': v for k, v in self.aids.tally.items()})
        self.tally['over_budget'] = int(self.over())
        self.tally['over_wall'] = int(time.monotonic() >= self.deadline)
        self.tally['given_up'] = int(self.given_up())
        self.tally['frames_spent'] = self.used()
        self.tally['aid_frames'] = self.aids.frames
        return sorted(self.finishers, key=lambda f: f.frames), self.tally


def typical(finishers: list) -> Node:
    """The finisher kept: the one at the median of the verified lines' frames (``finishers``: fewest first; the faster of
    the middle two)."""
    return finishers[(len(finishers) - 1) // 2]


def audit_rows(env, aids: Aids) -> Optional[str]:
    """The defects of an episode played to its end (doc §4, §7): a missed bomb or one spoiled by a swing in the env's
    record (``Env.bombs``: the bombs that ended, and those still pending as if they ended now); None when there is
    none. The swings are judged as they are played (``replay_rows``)."""
    bombs = env.bombs
    ends = [*bombs['ended'], *bombs['pending']]
    if any(b['spoiled_by_swing'] for b in ends):
        return 'bomb-spoiled'
    if any(b['missed'] for b in ends):
        return 'bomb-missed'
    return None


def replay_rows(row: dict, route: str, replay: dict, game, links: Path, actions: list, frames: int, aids: Aids,
                seen: Optional[list] = None) -> tuple:
    """Rows' actions played again from the visit's entry state in a fresh episode with every frame recorded, and
    judged as the visit index judges a visit (``visit_index.record_failures`` and ``VisitJudge``: the right exit,
    nothing cheated, no hit, no drop left, ...) and for the three defects (every swing judged as it is played,
    ``Aids.right_swing``; every bomb's end, ``audit_rows``). ``seen``: the observations the search saw, which the
    replay must see too; every action must be allowed, and the episode end on ``frames``. (failure or None, the
    replay's rows as ``demos.demo_arrays`` gives them or None)."""
    from .demos import demo_arrays, legal                    # pylint: disable=import-outside-toplevel
    from .model import MASK_KEY                              # pylint: disable=import-outside-toplevel

    def fail(reason: str, detail: str) -> tuple:
        return {'criterion': 'replay', 'reason': reason, 'detail': detail, 'frame': None}, None

    lo = int(np.searchsorted(replay['frames'], row['frame_in']))
    link = V.visit_start(row, route, int(replay['frames'][lo]), game, links, replay['set_dir'])
    env = V.demo_env(row['specialist'], route, replay['timing'])
    env.record_frames(True)
    observations, info = [], {}
    try:
        env, obs = V.reset_visit(row, route, link, bool(replay['visits'][row['index']].get('clips_allowed', True)),
                                 replay['timing'])
        for k, action in enumerate(actions):
            action = tuple(int(x) for x in action)
            if seen is not None:
                want = seen[k]
                if sorted(obs) != sorted(want) or not all(np.array_equal(obs[key], want[key]) for key in obs):
                    return fail('rows-differ', f'decision {k}: the replay observes another state than the search')
            if not legal(obs[MASK_KEY], action):
                return fail('masked', f'decision {k}: {action} masked')
            text = text_of(action)
            if text.split()[0] in SWING_KINDS:
                _, right, _ = aids.right_swing(env, text, bool(env.bombs['live']))
                if right is not None:
                    return {'criterion': 'defects', 'reason': 'wrong-swing',
                            'detail': f'decision {k}: {text}, the right swing {right}', 'frame': None}, None
            observations.append(obs)
            obs, _, terminated, truncated, info = env.step(list(action))
            if (terminated or truncated) and k + 1 < len(actions):
                return fail('differs', f"decision {k} of {len(actions)} ended the episode ({info.get('ending')})")
        recorded = env.take_frames()
    finally:
        env.record_frames(False)
    if int(info.get('total_frames', -1)) != frames or info.get('outcome') != 'success':
        return fail('differs', f"played again: {info.get('total_frames')} frames, {info.get('outcome')}; the search "
                               f"saw {frames}, success")
    defect = audit_rows(env, aids)
    if defect is not None:
        return {'criterion': 'defects', 'reason': defect, 'detail': str(env.bombs['ended']), 'frame': None}, None
    ram = np.frombuffer(recorded, np.uint8).reshape(-1, RAM_SIZE)
    end = ram[-1].tobytes()
    cheated = info.get('cheated') or {}
    record = {**replay['visits'][row['index']], 'outcome': 'exit-correct', 'hits': 0, 'bombs_out': end[V.BOMBS],
              'health_out': V.health(end), 'goal_alive_out': 1,
              'clip_done': int((info.get('clips') or {}).get('done', 0)),
              **{f'cheated_{item}': int(cheated.get(item, 0)) for item in ('bombs', 'keys', 'rupees')}}
    failures = V.record_failures(record, _route(route).steps[row['step']], 0)
    if failures:
        return failures[0], None
    judge = V.VisitJudge(_route(route), row['step'], record, 0, ram[0], fail_early=True)
    b = ram[0].tobytes()
    for at in range(1, len(ram)):
        pb, b = b, ram[at].tobytes()
        judge.frame(at, pb, b, ram[at])
        if judge.done:
            break
    failure = judge.finish(len(ram) - 1)
    return (failure, None) if failure else (None, demo_arrays(observations, [tuple(a) for a in actions]))


def verify(row: dict, route: str, replay: dict, game, links: Path, rows: list, frames: int, aids: Aids) -> tuple:
    """A finisher's rows (observation, action indices) played again (``replay_rows``): the replay must see each row's
    observation as the search saw it (what makes ``Env.load`` exact a tested invariant on every fixed visit)."""
    return replay_rows(row, route, replay, game, links, [a for _, a in rows], frames, aids, seen=[o for o, _ in rows])


def corrections(notes: list) -> dict:
    """What the aids changed on a line, by kind (its decisions' notes)."""
    out: Counter = Counter()
    for _, note in notes:
        for masked in note.get('masked', []):
            out['bomb-masked' if masked[1] == 'bomb-misses' else 'spoil-masked'] += 1
        out['swing-put-right'] += 'put_right' in note
    return {k: v for k, v in out.items() if v}


def rewalk_visit(task: tuple) -> dict:
    """One visit with a defect rewalked (module doc): its ledger line, its rows (the verified replay's) written to
    ``rows_dir``; with ``trace``, every branch's end and the chosen line's decisions to ``trace_dir``. An unexpected
    exception is the line's (``status: exception`` with its traceback), not the pass's: a rerun tries it again."""
    import traceback                                         # pylint: disable=import-outside-toplevel
    route, set_dir, row, defects, baseline, spec, knobs, rows_dir, trace_dir = task
    started, clock = time.time(), time.monotonic()            # the wall counts the student's load and the prefix
    key = visit_key(row)
    first = min(defects, key=lambda d: (d['k'], d['kind']))
    out = {'key': key, 'set': row['set'], 'seed': row['seed'], 'index': row['index'], 'step': row['step'],
           'room': row['room'], 'family': row['specialist'], 'baseline': baseline, 'first': first,
           'defects': sorted({d['kind'] for d in defects}), 'knobs': knobs, 'version': swing_check_version()}
    try:
        slot, policy, checkpoint, act = student_policy(spec, route, row['step'])
        act = act if knobs['act'] == 'student' else knobs['act']
        out['student'] = {'slot': slot, 'checkpoint': checkpoint, 'act': act}
        replay, game = V.game_replay(set_dir, row['replay'])
        with tempfile.TemporaryDirectory(prefix='demo-rewrite-') as links:
            links = Path(links)
            played = V.play_recorded(row, route, replay, game, links, check_ram=False, stop=first['k'])
            env = played.env
            prefix = list(zip(played.observations, played.actions))
            root = Node(env.save(), played.obs, float(env.state.health), int(played.frames), 0.0, prefix, None)
            lo = int(np.searchsorted(replay['frames'], row['frame_in']))
            tail = [indices(V.action_text(replay['table'], replay['actions'][lo + i]))
                    for i in range(first['k'], row['decisions'])]
            aids = Aids()
            verified = {}

            def check(node):
                failure, arrays = verify(row, route, replay, game, links, node.all_rows(), node.frames, aids)
                if failure is None:
                    verified[id(node)] = arrays
                return failure

            seed = int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], 'little')
            refuses = V.treasure_rule(_route(route).steps[row['step']])[0] == 'refuse'
            search = Search(env, policy, act, baseline, knobs, seed, check, refuses=refuses, aids=aids,
                            trace=bool(trace_dir), started=clock)
            finishers, tally = search.run(root, tail)
            out['search'] = dict(tally)
            out['finishers'] = [f.frames for f in finishers]
            if finishers:
                f = typical(finishers)
                arrays = verified[id(f)]
                write_npz(Path(rows_dir) / rows_name(key), arrays)
                notes = f.all_notes()
                out.update(status='fixed', frames=f.frames, over=f.frames - baseline,
                           rows=int(len(arrays['actions'])), swings=f.swings, overridden=f.overridden,
                           corrections=corrections(notes))
            else:
                # Over budget whenever the budget ran out (the retry sweep's reason), whatever was unqualified.
                out['status'] = ('over-budget' if tally['over_budget'] else 'no-safe-branch' if tally['hopeless']
                                 else 'unqualified' if tally['unqualified'] else 'no-safe-branch')
            if trace_dir:
                chosen = typical(finishers) if finishers else None
                write_trace(Path(trace_dir) / f"{key.replace('/', '-')}.json", out, search, chosen, root)
    except V.Dropped as drop:
        out.update(status=drop.reason, detail=drop.detail)
    except Exception:                                        # noqa: BLE001  the visit's, written down
        out.update(status=EXCEPTION, detail=traceback.format_exc(limit=8))
    out['seconds'] = round(time.time() - started, 2)
    return out


def write_trace(path: Path, line: dict, search: Search, chosen: Optional[Node], root: Node) -> None:
    """``--trace``: every branch's end, every verified finisher's frames, and the chosen line's decisions from the
    first defect on (what the student drew, what the aids masked and why, what was played)."""
    from .events import write_json_atomic                    # pylint: disable=import-outside-toplevel
    decisions = []
    if chosen is not None:
        rows = chosen.all_rows()
        notes = dict(chosen.all_notes())
        for k in range(len(root.rows), len(rows)):
            decisions.append({'k': k, 'played': text_of(rows[k][1]), **notes.get(k, {})})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, {'line': line, 'branches': search.trace or [],
                             'finishers': sorted(f.frames for f in search.finishers), 'root_decision': len(root.rows),
                             'chosen': None if chosen is None else chosen.frames, 'decisions': decisions})


def swing_check_version() -> int:
    from . import _native                                    # pylint: disable=import-outside-toplevel
    return int(_native.SWING_CHECK_VERSION)


def needing(folder: Path, rooms: Optional[set] = None, families: Optional[set] = None) -> list:
    """Every scanned visit with a defect (in ``rooms``, of ``families``), as (game line, visit record), in (set, seed,
    frame) order."""
    out = [(line, v) for line, v in latest_visits(Ledger(folder / SCAN_LEDGER).lines()).values()
           if v['status'] == 'ok' and v['defects'] and (rooms is None or v['room'] in rooms)
           and (not families or v['family'] in families)]
    return sorted(out, key=lambda lv: (lv[0]['set'], lv[0]['seed'], lv[1]['frame_in']))


def estimate_text(todo: int, done: list, knobs: dict, processes: int) -> str:
    """Pass 2's time: the worst case (every visit its whole wall budget) and, from the visits rewalked so far (a
    dry run's), the mean's."""
    worst = todo * knobs['wall'] / max(1, processes) / 3600
    text = f"estimate for {todo} visits at {processes} processes: at most {worst:.1f} h (every visit its whole " \
           f"{knobs['wall']:g} s)"
    seconds = [line['seconds'] for line in done]
    if seconds:
        mean = sum(seconds) / len(seconds)
        text += f"; about {todo * mean / max(1, processes) / 3600:.1f} h at the {mean:.1f} s a visit of the " \
                f"{len(seconds)} rewalked so far"
    return text


def set_dirs(header: dict) -> dict:
    """A sample's sets by stem (what its rows' ``set`` names): their folders."""
    return {V.SetFiles(s).stem: str(V.SetFiles(s).dir) for s in header['sets']}


def rewalk(args) -> int:
    """Pass 2 (module doc)."""
    from . import registry                                   # pylint: disable=import-outside-toplevel
    folder = work_dir(args.name, args.work)
    plan = read_plan(folder)
    check_version(plan)
    knobs = {k: getattr(args, k) for k in DEFAULTS}
    rooms = parse_rooms(args.rooms)
    header, sampled = V.read_sample(plan['sample'])
    by_key = {visit_key(r): r for r in sampled}
    todo_all = needing(folder, rooms, set(args.families or ()))
    ledger = Ledger(folder / REWALK_LEDGER)
    # A visit is done unless it errored or ended in a reason given to --retry (its new line supersedes the old).
    retry = {EXCEPTION, *(args.retry or ())}
    done = {k: line for k, line in ledger.done().items() if line['status'] not in retry}
    old = plan.get('rewalk')
    if old is not None and done and old['student'] != args.student:
        raise CorpusError(f"{folder}: rewalked with --student {old['student']}, not {args.student}: the same student "
                          "to go on, or another name")
    finished = [done[k] for k in (f"{line['key']}/{v['index']}" for line, v in todo_all) if k in done]
    todo = [(line, v) for line, v in todo_all if f"{line['key']}/{v['index']}" not in done]
    if args.limit is not None:
        todo = todo[:max(0, args.limit - len(finished))]
    total = len(finished) + len(todo)
    where = f" in {', '.join(sorted(rooms))}" if rooms else ''
    kinds = Counter(d['kind'] for _, v in todo_all for d in {d['kind']: d for d in v['defects']}.values())
    print(f"rewalk {args.name}: {len(todo_all)} visits to rewrite{where} "
          f"({', '.join(f'{k} {n}' for k, n in sorted(kinds.items()))}), {len(finished)} rewalked, {len(todo)} "
          f"to rewalk now (retrying {', '.join(sorted(retry))}); student {args.student}; {knobs}", flush=True)
    print(estimate_text(len(todo), list(done.values()), knobs, args.jobs), flush=True)
    if args.estimate:
        return 0
    jobs.require_job()
    # Every network the visits need, loaded before anything runs: a refused one (a schema, the split check) stops
    # the pass here, not in a worker.
    checkpoints = {}
    for step in sorted({v['step'] for _, v in todo}):
        slot, _, path, act = student_policy(args.student, plan['route'], step)
        checkpoints[slot] = {'path': path, 'sha1': registry.checkpoint_sha1(path), 'act': act}
        known = (old or {}).get('checkpoints', {}).get(slot)
        if known is not None and known['sha1'] != checkpoints[slot]['sha1']:
            raise CorpusError(f"{args.student}: {slot} is {checkpoints[slot]['sha1']} now, {known['sha1']} when this "
                              "name was rewalked before (a team spec that moved): the same networks, or another name")
    runs = [*(old or {}).get('knobs', []), {**knobs, 'retry': sorted(retry), 'started': time.time()}]
    plan['rewalk'] = {'student': args.student, 'code': V.code_info(), 'knobs': runs,
                      'checkpoints': {**(old or {}).get('checkpoints', {}), **checkpoints}}
    write_plan(folder, plan)
    stems = set_dirs(header)
    trace_dir = str(folder / TRACE) if args.trace else None
    work = [(plan['route'], stems[line['set']], by_key[f"{line['key']}/{v['index']}"], v['defects'], v['baseline'],
             args.student, knobs, str(folder / REWALK_ROWS), trace_dir) for line, v in todo]
    count = {'n': len(finished)}
    jobs.progress(count['n'], total, 'visits', label='rewalk', force=True)
    started = time.time()

    def each(line):
        ledger.append(line)
        count['n'] += 1
        jobs.progress(count['n'], total, 'visits', label='rewalk')
        speed = f", {line['frames']} frames against the original's {line['baseline']}" \
            if line['status'] == 'fixed' else ''
        print(f"{line['key']} {line['room']} ({', '.join(line['defects'])}): {line['status']}{speed} in "
              f"{line['seconds']:.0f}s ({count['n']}/{total}, {time.time() - started:.0f}s)", flush=True)

    code = stoppable(rewalk_visit, work, args.jobs, each)
    print(summary_text(folder), flush=True)
    return code


# ------------------------------------------------------------------------------------------------ the corpus

def over_text(over: list) -> dict:
    """Fixed visits' frames against their originals: how many at or under, and the distribution above."""
    above = sorted(o for o in over if o > 0)
    pct = lambda q: above[min(len(above) - 1, int(q * len(above)))] if above else None   # noqa: E731
    return {'fixed': len(over), 'at_or_under': len(over) - len(above), 'over': len(above),
            'over_median': pct(0.5), 'over_p90': pct(0.9), 'over_max': above[-1] if above else None,
            'saved': -sum(o for o in over if o < 0)}


def room_table(folder: Path) -> dict:
    """Per route step (its room and door): visits scanned (ok), dropped by the scan, needing a rewrite (by defect),
    fixed, dropped by the rewalk (by reason), the fixed visits' frames against their originals, the corrections, the
    swings judged (by verdict), unjudged and refused swings, two-sided chances and bombs laid."""
    rewalked = Ledger(folder / REWALK_LEDGER).done()
    table = defaultdict(Counter)
    overs = defaultdict(list)
    names = {}
    for key, (line, v) in latest_visits(Ledger(folder / SCAN_LEDGER).lines()).items():
        t = table[v['step']]
        if 'door' in v:
            names[v['step']] = (v['room'], v['door'], v['family'])
        names.setdefault(v['step'], (v['room'], None, v['family']))
        t['sampled'] += 1
        if v['status'] != 'ok':
            t[f"scan-dropped:{v['status']}"] += 1
            continue
        t['scanned'] += 1
        for field in ('swings', 'chances', 'unjudged', 'refused', 'bombs'):
            t[field] += v.get(field, 0)
        t.update({f'why:{w}': n for w, n in v.get('whys', {}).items()})
        if not v['defects']:
            continue
        t['needs'] += 1
        t.update({f'defect:{k}': 1 for k in {d['kind'] for d in v['defects']}})
        r = rewalked.get(key)
        if r is None or r['status'] == EXCEPTION:
            t['pending'] += 1
        elif r['status'] == 'fixed':
            t['fixed'] += 1
            t['frames'] += r['frames']
            t['baseline'] += r['baseline']
            t.update({f'correction:{k}': n for k, n in r.get('corrections', {}).items()})
            overs[v['step']].append(r['frames'] - r['baseline'])
        else:
            t[f"dropped:{r['status']}"] += 1
    return {step: {'room': names[step][0], 'door': names[step][1], 'family': names[step][2], **dict(t),
                   'speed': over_text(overs[step])}
            for step, t in sorted(table.items())}


def summary_text(folder: Path) -> str:
    """The room table as markdown, the steps with a visit to rewrite only (and the totals)."""
    table = room_table(folder)
    head = ['step', 'room', 'door', 'family', 'scanned', 'to rewrite', 'wrong swing', 'missed bomb', 'spoiled bomb',
            'left the recording', 'fixed', 'dropped', 'pending', 'at or under', 'over (median)']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    total = Counter()
    overs = []
    for step, t in table.items():
        dropped = sum(v for k, v in t.items() if k.startswith('dropped:'))
        total.update({k: v for k, v in t.items() if isinstance(v, int)})
        if not t.get('needs'):
            continue
        s = t['speed']
        overs += [0] * s['at_or_under']
        lines.append(f"| {step} | {t['room']} | {t['door']} | {t['family']} | {t.get('scanned', 0)} | {t['needs']} | "
                     f"{t.get('defect:wrong-swing', 0)} | {t.get('defect:missed-bomb', 0)} | "
                     f"{t.get('defect:spoiled-bomb', 0)} | {t.get('defect:' + LEFT, 0)} | {t.get('fixed', 0)} | "
                     f"{dropped} | {t.get('pending', 0)} | {s['at_or_under']} | {s['over']} ({s['over_median']}) |")
    dropped = sum(v for k, v in total.items() if k.startswith('dropped:'))
    lines.append(f"| all | | | | {total['scanned']} | {total['needs']} | {total['defect:wrong-swing']} | "
                 f"{total['defect:missed-bomb']} | {total['defect:spoiled-bomb']} | {total['defect:' + LEFT]} | "
                 f"{total['fixed']} | {dropped} | {total['pending']} | | |")

    def listed(prefix: str) -> str:
        found = sorted((k[len(prefix):], v) for k, v in total.items() if k.startswith(prefix))
        return ', '.join(f'{k} {v}' for k, v in found) or 'none'

    return '\n'.join([*lines, '', f"swings judged: {listed('why:')}; unjudged {total['unjudged']}, refused tries "
                      f"{total['refused']}; bombs laid {total['bombs']}",
                      f"corrections on the fixed lines: {listed('correction:')}",
                      f"dropped by the scan: {listed('scan-dropped:')}",
                      f"dropped by the rewalk: {listed('dropped:')}"]) + '\n'


def base_folder(base: str) -> Path:
    """``--base``: a folder, else a demos snapshot of the store by name."""
    if Path(base).is_dir():
        return Path(base).resolve()
    return paths.data('demos', base)


def scan_rows(folder: Path, line: dict, v: dict) -> dict:
    """A scanned visit's rows (``scan/rows``); a visit the file doesn't hold is an error, never an empty part."""
    prefix = f"{v['index']}/"
    with np.load(folder / SCAN_ROWS / line['rows_file']) as scanned:
        rows = {k[len(prefix):]: scanned[k] for k in scanned.files if k.startswith(prefix)}
    if 'actions' not in rows:
        raise CorpusError(f"{line['rows_file']} holds no rows of visit {line['key']}/{v['index']}")
    return rows


def concat(parts: list) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def left_recording(v: dict) -> bool:
    """A scanned visit kept to be rewalked whole because it left the recording (``scan --rewalk-left``)."""
    return any(d['kind'] == LEFT for d in v.get('defects', ()))


# ``finish --rerender`` (2.0.6.0, docs/bomb-proximity.md §9): what the corpus keeps of a visit's stored rows when the
# observation changed since they were stored: its choices and what was allowed; the observations are today's.
CHOICES = ('actions', 'mask')
RERENDER_ROWS = 'rerender/rows'


def choices_differ(stored: dict, today: dict) -> tuple[Optional[str], dict]:
    """``--rerender``'s comparison of a visit's (or a step's) stored choices with today's: (what differs or None, the
    mask's widening). The actions must be the same; today's mask may only allow more than the stored one (a rule that
    offers more since the rows were stored: Inputs2051's Burn Unit put BOMB on at 5x66 after the scan, Dec 20), never
    less. The widening: ``{'rows': rows with a column newly on, 'columns': those columns}``, empty when none."""
    if 'actions' not in today or not np.array_equal(stored['actions'], today['actions']):
        return 'the actions differ', {}
    old, new = stored['mask'], today.get('mask')
    if new is None or old.shape != new.shape:
        return 'the masks differ in shape', {}
    if np.any(old & ~new):
        return f"today's mask turns off columns {np.flatnonzero((old & ~new).any(axis=0)).tolist()}", {}
    on = new & ~old
    rows = int(on.any(axis=1).sum())
    return None, ({'rows': rows, 'columns': np.flatnonzero(on.any(axis=0)).tolist()} if rows else {})


def mask_widened(scan: dict, results: list, step_of: dict) -> dict:
    """``--rerender``'s widened masks by step (the manifest's ``mask_widened``): the scan's rows of a step whose base
    file's masks parity found wider (``scan``, by step) and the kept fixed visits' (their recheck lines' ``widened``;
    ``step_of``: key -> step). Per step: rows in all, the fixed visits among them and the columns newly on."""
    out = {step: {'rows': w['rows'], 'fixed_visits': 0, 'columns': list(w['columns'])} for step, w in scan.items()}
    for r in results:
        w = r.get('widened') if r.get('ok') else None
        if not w:
            continue
        entry = out.setdefault(str(step_of[r['key']]), {'rows': 0, 'fixed_visits': 0, 'columns': []})
        entry['rows'] += w['rows']
        entry['fixed_visits'] += 1
        entry['columns'] = sorted(set(entry['columns']) | set(w['columns']))
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def parity(folder: Path, base: Path, by_step: dict, skip: set, keys: Optional[tuple] = None,
           present: bool = False, widen: bool = False) -> dict:
    """The scan's rows of every route step not in ``skip`` (one not scanned whole) against the
    base's file of it (the converter's): the steps checked and those that differ (another commit's masks, a visit the
    converter dropped and the scan kept). A visit that left the recording (``--rewalk-left``) has no scan rows, and
    the converter dropped it: it is in neither. ``keys``: only those arrays (``CHOICES`` when the base holds another
    observation than the scan); ``present``: only the steps the base has a file of (a base of a few doors);
    ``widen`` (``--rerender``): the choices compared by ``choices_differ``, a step whose base mask only allows more
    counted in ``widened`` by step."""
    checked, differ, widened = 0, [], {}
    for step, visits in sorted(by_step.items()):
        visits = [(line, v) for line, v in visits if not left_recording(v)]
        if step in skip or not visits:
            continue
        path = base / V.demos_file(visits[0][1]['door'])
        if not path.is_file():
            if not present:
                differ.append(f'{step}: no base file {path.name}')
            continue
        ours = concat([scan_rows(folder, line, v) for line, v in visits])
        with np.load(path) as theirs:
            if widen:
                why, more = choices_differ(ours, {k: theirs[k] for k in CHOICES if k in theirs.files})
                same = why is None
                if more:
                    widened[str(step)] = more
            else:
                same = all(k in theirs.files and np.array_equal(ours[k], theirs[k]) for k in keys or ours)
        checked += 1
        if not same:
            differ.append(f"{step}: {path.name} ({len(ours['actions'])} rows scanned)")
    return {'checked': checked, 'differ': differ, **({'widened': widened} if widen else {})}


def base_obs_problem(base: Path) -> Optional[str]:
    """``finish --rerender``'s base must hold today's observation (``OBS_SPEC``'s widths, every key) in every file:
    the first difference, else None."""
    from ._native import OBS_SPEC                            # pylint: disable=import-outside-toplevel
    from .model import MASK_KEY                              # pylint: disable=import-outside-toplevel
    files = sorted(base.glob('*.npz'))
    if not files:
        return f'{base} holds no demonstration file'
    for path in files:
        try:
            with np.load(path) as data:
                for key, spec in OBS_SPEC.items():
                    name = 'mask' if key == MASK_KEY else f'obs/{key}'   # ``demos.demo_arrays``' names
                    if name not in data.files:
                        return f'{path.name} has no {name}'
                    if tuple(data[name].shape[1:]) != tuple(spec['shape']):
                        return f"{path.name}'s {name} is {tuple(data[name].shape[1:])}, today's {tuple(spec['shape'])}"
        except (OSError, ValueError) as error:
            return f'{path.name} is no demonstration file ({error})'
    return None


def recheck_visit(task: tuple) -> dict:
    """A fixed visit's stored rows (``rewalk/rows``) replayed and checked again (``replay_rows``: the criteria and the
    three defects), the replay's rows equal to the stored ones array for array: its result line. With ``rerender``
    (a path), only the choices must agree (``choices_differ``: the same actions, today's mask the stored one or wider,
    its widening in the line's ``widened``), and the replay's rows are written there."""
    import traceback                                         # pylint: disable=import-outside-toplevel
    route, set_dir, row, path, frames, rerender = task
    out = {'key': visit_key(row), 'room': row['room']}
    try:
        with np.load(path) as stored:
            arrays = {k: stored[k] for k in stored.files}
        replay, game = V.game_replay(set_dir, row['replay'])
        with tempfile.TemporaryDirectory(prefix='demo-rewrite-') as links:
            failure, again = replay_rows(row, route, replay, game, Path(links), list(arrays['actions']), frames,
                                         Aids())
        if failure is not None:
            out.update(ok=False, reason=failure['reason'], detail=failure['detail'])
        elif rerender:
            why, more = choices_differ(arrays, again)
            if why is not None:
                out.update(ok=False, reason='rows-differ', detail=f"the replay's rows are not the stored rows: {why}")
            else:
                out.update(ok=True, **({'widened': more} if more else {}))
                write_npz(Path(rerender), again)
        elif sorted(again) != sorted(arrays) or not all(np.array_equal(again[k], arrays[k]) for k in arrays):
            out.update(ok=False, reason='rows-differ', detail='the replay\'s rows are not the stored rows')
        else:
            out['ok'] = True
    except Exception:                                        # noqa: BLE001  the visit's, written down
        out.update(ok=False, reason=EXCEPTION, detail=traceback.format_exc(limit=8))
    return out


def finish(args) -> int:
    """The corpus (module doc): every fixed visit rechecked, the base's files, the rewritten steps' replaced, and the
    manifest; ``--install``: the demos snapshot ``NAME`` (``--as``: another name). Refused (without ``--force``) when
    scanned visits errored, when the scan's rows of a step differ from the base's file, or when fewer than
    ``--min-fixed`` of the visits to rewrite were fixed; without ``--allow-pending`` while visits wait to be rewalked.

    ``--rerender`` (2.0.6.0, docs/bomb-proximity.md §9): the corpus under today's observation from a base the converter
    wrote under it (refused otherwise), every visit's choices kept: parity and the recheck compare ``CHOICES`` alone,
    a fixed visit's rows are its replay's, and a visit without a defect is its rows of the base's file (cut by the
    scan's row counts). ``--parity-only``: the parity of the steps the base has a file of, nothing written."""
    from .demos import write_demos                           # pylint: disable=import-outside-toplevel
    from ._native import OBS_SCHEMA_VERSION                  # pylint: disable=import-outside-toplevel
    import shutil                                            # pylint: disable=import-outside-toplevel
    folder = work_dir(args.name, args.work)
    plan = read_plan(folder)
    check_version(plan)
    base = base_folder(args.base)
    if args.parity_only and not args.rerender:
        raise CorpusError('--parity-only checks a --rerender base')
    if args.rerender and (problem := base_obs_problem(base)) is not None:
        raise CorpusError(f"--rerender needs a base under today's observation (schema {OBS_SCHEMA_VERSION}): {problem}")
    jobs.require_job()
    route = plan['route']
    scanned = latest_visits(Ledger(folder / SCAN_LEDGER).lines())
    rewalked = Ledger(folder / REWALK_LEDGER).done()
    by_step = defaultdict(list)
    for line, v in sorted(scanned.values(), key=lambda lv: (lv[0]['set'], lv[0]['seed'], lv[1]['frame_in'])):
        if v['status'] == 'ok':
            by_step[v['step']].append((line, v))
    needs = {k for k, (_, v) in scanned.items() if v['status'] == 'ok' and v['defects']}
    rewrite_steps = {scanned[k][1]['step'] for k in needs}
    errors = sorted(k for k, (_, v) in scanned.items() if v['status'] == EXCEPTION)
    pending = sorted(k for k in needs if rewalked.get(k, {}).get('status') in (None, EXCEPTION))
    fixed_keys = {k for k in needs if rewalked.get(k, {}).get('status') == 'fixed'}
    header, sampled = V.read_sample(plan['sample'])
    unscanned = [r for r in sampled if visit_key(r) not in scanned]
    checks = parity(folder, base, by_step, {r['step'] for r in unscanned}, CHOICES if args.rerender else None,
                    present=args.parity_only, widen=args.rerender)
    if args.parity_only:
        print(f"parity with {base}: {checks['checked']} steps checked, {len(checks['differ'])} differ"
              + ''.join(f"\n  differs: {d}" for d in checks['differ'])
              + ''.join(f"\n  mask widened: step {s}, {w['rows']} rows, columns {w['columns']}"
                        for s, w in checks.get('widened', {}).items()), flush=True)
        return 1 if checks['differ'] or not checks['checked'] else 0
    if pending and not args.allow_pending:
        raise CorpusError(f"{len(pending)} visits to rewrite are not rewalked yet (e.g. {pending[0]}): run "
                          "`rewalk` to the end, or --allow-pending to leave them out")
    # Every fixed visit replayed and checked again: the criteria and the three defects on the very rows kept.
    by_key = {visit_key(r): r for r in sampled}
    stems = set_dirs(header)
    work = [(route, stems[by_key[k]['set']], by_key[k], str(folder / REWALK_ROWS / rows_name(k)), rewalked[k]['frames'],
             str(folder / RERENDER_ROWS / rows_name(k)) if args.rerender else None)
            for k in sorted(fixed_keys)]
    results = []
    jobs.progress(0, len(work), 'visits', label='finish', force=True)

    def each(result):
        results.append(result)
        jobs.progress(len(results), len(work), 'visits', label='finish')
        if not result['ok']:
            print(f"{result['key']} {result['room']}: recheck failed ({result['reason']}): {result['detail'][:300]}",
                  flush=True)

    code = stoppable(recheck_visit, work, args.jobs, each)
    if code:
        return code
    failed = {r['key']: r for r in results if not r['ok']}
    kept = fixed_keys - set(failed)
    share = len(kept) / len(needs) if needs else 1.0
    print(summary_text(folder))
    print(f"fixed and rechecked {len(kept)} of {len(needs)} visits to rewrite ({share:.0%}; {len(failed)} failed "
          f"the recheck); parity with {base}: {checks['checked']} steps checked, {len(checks['differ'])} differ"
          + ''.join(f"\n  differs: {d}" for d in checks['differ']), flush=True)
    widened = mask_widened(checks.get('widened', {}), results, {k: by_key[k]['step'] for k in fixed_keys})
    for step, w in widened.items():
        print(f"  mask widened: step {step}, {w['rows']} rows ({w['fixed_visits']} fixed visits), columns "
              f"{w['columns']}", flush=True)
    problems = [*([f"{len(errors)} scanned visits errored (e.g. {errors[0]}): scan again"] if errors else []),
                *([f"the scan holds {len(sampled) - len(unscanned)} of the sample's {len(sampled)} visits (a dry "
                   "run's): scan to the end"] if unscanned else []),
                *([f"the scan's rows differ from the base in {'; '.join(checks['differ'][:5])}"]
                  if checks['differ'] else []),
                *([f"{len(failed)} fixed visits failed the recheck (e.g. {next(iter(failed))})"] if failed else []),
                *([f"only {share:.0%} of the visits to rewrite were fixed, under --min-fixed "
                   f"{args.min_fixed:.0%}: rewalk --retry the drops"] if share < args.min_fixed else [])]
    if problems and not args.force:
        raise CorpusError('; '.join(problems) + ' (--force writes it anyway, the problems in its manifest)')
    name = args.as_name or args.name
    out = folder / (CORPUS if name == args.name else f'{CORPUS}-{name}')
    from . import store                                      # pylint: disable=import-outside-toplevel
    if out.exists():
        store.make_writable(out)
        shutil.rmtree(out)
    shutil.copytree(base, out)
    store.make_writable(out)                                 # a snapshot's files are read-only, and so their copies
    steps = _route_steps(route)
    replaced = {}
    jobs.progress(0, len(rewrite_steps), 'steps', label='finish', force=True)
    for done, step in enumerate(sorted(rewrite_steps), 1):
        visits = by_step[step]
        file = V.demos_file(visits[0][1]['door'])
        based, at = {}, 0
        if args.rerender and (base / file).is_file():
            with np.load(base / file) as rows:
                based = {k: rows[k] for k in rows.files if k in CHOICES or k.startswith('obs/')}
        parts = []
        for line, v in visits:
            key = f"{line['key']}/{v['index']}"
            own = None
            if not left_recording(v):
                own = scan_rows(folder, line, v)
                if args.rerender:
                    # The base's rows of this visit: parity proved its file is the scan's visits in this order; a base
                    # that is not (a --force past parity) is refused here rather than cut wrong.
                    n = len(own['actions'])
                    cut = {k: a[at:at + n] for k, a in based.items()}
                    if not cut or len(cut['actions']) != n or not np.array_equal(cut['actions'], own['actions']):
                        raise CorpusError(f"{file}: the base's rows at {at} are not visit {key}'s ({n} scanned rows): "
                                          "--rerender cuts the base by the scan's visits")
                    own, at = cut, at + n
            if not v['defects']:
                parts.append(own)
            elif key in kept:
                with np.load(folder / (RERENDER_ROWS if args.rerender else REWALK_ROWS) / rows_name(key)) as fixed:
                    parts.append({k: fixed[k] for k in fixed.files})
        if args.rerender and based and at != len(based['actions']):
            raise CorpusError(f"{file}: the base holds {len(based['actions'])} rows, the scan's visits {at}")
        if parts:
            write_demos(out / file, concat(parts), V.task_switches(steps[step]['specialist'], route))
        elif (out / file).exists():
            (out / file).unlink()
        needed = [f"{l['key']}/{v['index']}" for l, v in visits if v['defects']]
        replaced[step] = {'file': file, 'rows': int(sum(len(p['actions']) for p in parts)), 'visits': len(parts),
                          'to_rewrite': len(needed), 'fixed': sum(k in kept for k in needed)}
        jobs.progress(done, len(rewrite_steps), 'steps', label='finish')
    rewalk_plan = plan.get('rewalk', {})
    games = {l['key']: {'set': l['set'], 'seed': l['seed'], 'replay': l['replay'], 'sha1': l['replay_sha1']}
             for l, _ in scanned.values()}
    fixed = [rewalked[k] for k in sorted(kept)]
    manifest = {
        'kind': KIND, 'name': name, 'route': route, 'code': V.code_info(), 'created': time.time(),
        'obs_schema': OBS_SCHEMA_VERSION, 'rerender': {'from': args.name} if args.rerender else None,
        # ``--rerender``: rows whose stored mask today's code widens (the same action, columns newly on), by step.
        'mask_widened': widened,
        'swing_check': plan['swing_check'], 'criteria_version': plan['criteria_version'],
        'sample': {'path': plan['sample'], 'sha1': plan['sample_sha1']},
        'base': {'path': str(base), 'name': base.name, 'parity': checks},
        'games': [games[k] for k in sorted(games)],
        'student': {'team': rewalk_plan.get('student'), 'checkpoints': rewalk_plan.get('checkpoints', {})},
        'knobs': rewalk_plan.get('knobs'), 'scans': plan.get('scans'), 'rewalk_code': rewalk_plan.get('code'),
        'forced': bool(problems), 'problems': problems,
        'to_rewrite': len(needs), 'pending': len(pending), 'replaced': replaced, 'rooms': room_table(folder),
        # Every kept fixed visit passed the visit criteria frame by frame and the three defects, twice: when the
        # rewalk verified it and when this finish replayed its rows (``recheck``).
        'fixed': len(fixed), 'hits': 0, 'recheck': {'checked': len(results), 'failed': sorted(failed)},
        'frames': {'fixed': sum(l['frames'] for l in fixed), 'baseline': sum(l['baseline'] for l in fixed),
                   **over_text([l['frames'] - l['baseline'] for l in fixed])},
    }
    from .events import write_json_atomic                    # pylint: disable=import-outside-toplevel
    write_json_atomic(out / MANIFEST, manifest)
    print(f"corpus {out}: {len(replaced)} route steps' files replaced, every other file of {base} as it was",
          flush=True)
    if args.install:
        done = store.install_snapshot('demos', name, out, note=f"demonstration rewrite of {plan['sample']} "
                                      f"(student {rewalk_plan.get('student')})"
                                      + (f", rerendered from {args.name}" if args.rerender else ''))
        print(f"installed demos snapshot {done['name']} ({done['files']} files, sha256 {done['sha256'][:12]})")
    else:
        print(f"install it: triforce-lead data install demos {name} --from {out}")
    return 0


def status(args) -> int:
    folder = work_dir(args.name, args.work)
    plan = read_plan(folder)
    print(f"{args.name}: {folder}\nsample {plan['sample']}; student {plan.get('rewalk', {}).get('student')}")
    print(summary_text(folder))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.demo_rewrite', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)

    def common(p):
        p.add_argument('--name', required=True, help="the rewrite's name: its work folder, its demos snapshot")
        p.add_argument('--work', default=None, help='the folder holding the work folder (default: the job folder '
                       'that first scanned the name)')

    p = sub.add_parser('scan', help='pass 1: judge every recorded swing and bomb of the sample')
    p.add_argument('sample', help='a visit_index sample (the version\'s official sets, criteria version 3)')
    common(p)
    p.add_argument('--route', default='d3first')
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--limit', type=int, default=None, help='scan this many replays in all (a dry run)')
    p.add_argument('--rooms', nargs='*', default=None, help='only these rooms (5x65, 0x2c, ...)')
    p.add_argument('--rewalk-left', dest='rewalk_left', nargs='*', type=int, default=None, metavar='STEP',
                   help="route steps whose visits that leave the recording (a play change since the games, as 9x42's "
                        "opening macro) are rewalked whole from their entry state instead of dropped")
    p = sub.add_parser('rewalk', help='pass 2: rewalk the visits to rewrite with the student and the aids')
    common(p)
    p.add_argument('--student', required=True, help='the student: a team spec (2.0.5.0, current+@GROUP=RUN, ...)')
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--branches', type=int, default=DEFAULTS['branches'])
    p.add_argument('--keep', type=int, default=DEFAULTS['keep'])
    p.add_argument('--restarts', type=int, default=DEFAULTS['restarts'])
    p.add_argument('--budget-frames', dest='budget_frames', type=int, default=DEFAULTS['budget_frames'],
                   help='frames emulated a visit (branches, checks, judgements, verifications): the search budget')
    p.add_argument('--wall', type=float, default=DEFAULTS['wall'], help='seconds a visit at most, whatever the budget')
    p.add_argument('--segment-frames', dest='segment_frames', type=int, default=DEFAULTS['segment_frames'])
    p.add_argument('--act', default=DEFAULTS['act'],
                   help="how branches draw the student's actions: an act mode (sample, temperature:T, ...), or "
                        "'student': each slot's own (the team's, as its official games drew)")
    p.add_argument('--finishers', type=int, default=DEFAULTS['finishers'],
                   help='verified lines before a visit stops; the one at the median of their frames is kept')
    p.add_argument('--unqualified-stop', dest='unqualified_stop', type=int, default=DEFAULTS['unqualified_stop'],
                   help='finishers failing the visit criteria, none passing, before a visit stops (unqualified)')
    p.add_argument('--limit', type=int, default=None, help='rewalk this many visits in all (a dry run)')
    p.add_argument('--estimate', action='store_true', help='print the time estimate and stop (no queue needed)')
    p.add_argument('--rooms', nargs='*', default=None)
    p.add_argument('--families', nargs='*', default=None, help='only the visits of these families (a dry run)')
    p.add_argument('--retry', nargs='*', default=None, metavar='REASON',
                   help="rewalk again the visits that ended so (over-budget, no-safe-branch, unqualified, ...), with "
                        "this run's knobs; errors are always rewalked again")
    p.add_argument('--trace', action='store_true',
                   help='write every branch\'s end and the chosen line\'s decisions to rewalk/trace/ (large)')
    p = sub.add_parser('finish', help='recheck the fixed visits, write the corpus and its manifest')
    common(p)
    p.add_argument('--base', required=True, help='the mined demonstrations of the same sample (snapshot or folder)')
    p.add_argument('--install', action='store_true', help='install it as the demos snapshot NAME')
    p.add_argument('--allow-pending', dest='allow_pending', action='store_true')
    p.add_argument('--min-fixed', dest='min_fixed', type=float, default=0.5,
                   help='the share of the visits to rewrite that must be fixed (default 0.5)')
    p.add_argument('--force', action='store_true', help='write it despite errors, a parity difference or the floor')
    p.add_argument('--jobs', type=int, default=8, help='processes rechecking the fixed visits')
    p.add_argument('--rerender', action='store_true',
                   help="the corpus under today's observation (docs/bomb-proximity.md §9): --base is the converter's "
                        "run of the same sample on this code; the stored rows keep their actions and masks")
    p.add_argument('--parity-only', dest='parity_only', action='store_true',
                   help="with --rerender: the scan's actions and masks against the steps the base holds, then stop")
    p.add_argument('--as', dest='as_name', default=None, metavar='NAME2',
                   help='write and install the corpus under this name (the work folder keeps NAME)')
    p = sub.add_parser('status', help='the room table so far')
    common(p)
    args = parser.parse_args(argv)
    try:
        return {'scan': scan, 'rewalk': rewalk, 'finish': finish, 'status': status}[args.command](args)
    except (CorpusError, V.IndexError_, paths.MissingError) as error:
        print(f"demo_rewrite: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
