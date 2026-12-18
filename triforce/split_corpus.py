"""The corrected split-swing corpus (2.0.5.1, the owner, Dec 15; ``docs/split-corpus.md``): demonstrations in which
every sword swing is the right one, built from a version's official whole games and replayed with its student.

    python -m triforce.split_corpus scan SAMPLE --name NAME [--jobs N] [--limit N] [--rooms ROOM ...]
    python -m triforce.split_corpus rewalk --name NAME --student TEAM [--jobs N] [--branches B] [--keep K]
                                       [--restarts R] [--patience P] [--budget-frames F] [--wall S]
                                       [--segment-frames F] [--act MODE] [--limit N] [--rooms ROOM ...]
                                       [--retry REASON ...] [--estimate]
    python -m triforce.split_corpus finish --name NAME --base DEMOS [--install] [--min-fixed F] [--force]
    python -m triforce.split_corpus status --name NAME

**A swing is right or wrong** by ``zelda::swing_check`` (``Env.judge_swing``): the swings are played from the
decision's state and what each hits is counted; a split where a split of its kind would hit two monsters, a plain
swing where a split would hit only one. Never by positions.

**Pass 1, scan** (one job; progress: replays inspected): every visit of the sample (``visit_index sample``: a
version's games indexed and sampled as the mined demonstrations are) is played again through today's env and task
from its entry state with its recorded actions (``visit_index.play_recorded``, without the converter's RAM check),
every recorded swing judged. Each game's visits go to the ledger (``scan.jsonl``: per visit its status, its rows'
count, its frames to the exit, its judged swings and the wrong ones) once all are done, its rows beside it
(``scan/rows/<set>-<seed>.npz``). Exact: no visit is left out for a cheap reason, only swings are judged, and a
plain swing with fewer than two counted monsters in the room is right without a try (no split can hit two).

**Pass 2, rewalk** (one job; progress: visits rewalked): each visit with a wrong swing is played again from its
entry state with its recorded actions up to the first wrong swing, the right swing is played instead, and the student
plays on in a segment-wise beam search (``search``): ``--branches`` branches from the segment's start states, each to
its next swing (judged and put right like the first) or the exit, a hit or a failed one discarded; the best
``--keep`` survivors (most reward, then fewest frames) start the next segment; all of them hit: the segment again with
other draws, at most ``--restarts`` times a visit. Branches are pruned once they pass the visit's own frames
(``baseline``: its recorded actions' frames in today's env) or the best finisher's. Within ``--wall`` seconds a visit
the fewest-frames finisher at or under the baseline wins, once it passes the visit index's criteria frame by frame
(``visit_index.VisitJudge``: no hit, hidden ones included, no drop or key left, ...); none: the visit is dropped,
never a slower or hit one (the reason in the ledger, ``rewalk.jsonl``).

**finish** writes the corpus: the base demonstrations (``--base``: a demos snapshot or folder, the mined files of
the same sample) with the file of every route step a wrong swing was found in replaced by the step's right visits'
rows (pass 1's) and its fixed visits' (pass 2's), and ``split-corpus.json`` (the manifest: the sample and every
source game's SHA-1, the student's checkpoints and their SHA-1s, the code's commit, the knobs, and per room the visits
scanned, needing a fix, fixed, dropped by reason, the frames against the baseline, hits 0); with ``--install`` it
becomes the demos snapshot ``NAME`` (immutable; making it current is the lead's).

**The work folder** of a name is ``<store>/jobs/<job>-<label>/split-corpus/<NAME>/`` of the job that first scanned
it, found again by name (``--work DIR`` puts it elsewhere): a stopped pass (SIGTERM: ``triforce job`` stopping it,
``systemctl --user stop UNIT``) loses at most the games or visits in flight, and runs again from its ledger.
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

KIND = 'split-corpus'
PLAN = 'plan.json'
SCAN_LEDGER = 'scan.jsonl'
REWALK_LEDGER = 'rewalk.jsonl'
SCAN_ROWS = 'scan/rows'
REWALK_ROWS = 'rewalk/rows'
CORPUS = 'corpus'
MANIFEST = 'split-corpus.json'
SWING_KINDS = ('SWORD', 'BEAMS')
RAM_SIZE = 0x2800                   # a recorded frame: RAM then PRG-RAM (``Env.take_frames``)
DEFAULTS = {'branches': 12, 'keep': 4, 'restarts': 4, 'patience': 2, 'budget_frames': 150_000, 'wall': 120.0,
            'segment_frames': 480, 'act': 'student'}
HOPELESS = 3                        # passes in a row with no branch surviving a segment end a visit with no finisher
EXCEPTION = 'exception'             # an item's status when it raised: done again by the next run, blocking finish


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


def sample_tasks(sample: Path, route: str, rooms: Optional[set] = None) -> list:
    """The sample's games as ``scan_game`` tasks (route, the set's folder, its visits), in (set, seed) order; with
    ``rooms``, only the visits in those rooms (and only the games that have one)."""
    header, rows = V.read_sample(sample)
    if rooms is not None:
        rows = [r for r in rows if room_of(r) in rooms]
    return [t for t in V.sample_games(header, rows, route=route) if t[2]]


def game_key(row: dict) -> str:
    return f"{row['set']}/{row['seed']}"


def visit_key(row: dict) -> str:
    return f"{row['set']}/{row['seed']}/{row['index']}"


def rows_name(key: str) -> str:
    return key.replace('/', '-') + '.npz'


# ------------------------------------------------------------------------------------------------ pass 1: scan

def swing(text: str) -> bool:
    return text.split()[0] in SWING_KINDS


def scan_visit(row: dict, route: str, replay: dict, game, links: Path) -> tuple[dict, Optional[dict]]:
    """One visit played again with its recorded actions, every swing judged: (its ledger record, its rows or None)."""
    from .demos import demo_arrays                           # pylint: disable=import-outside-toplevel
    from .arrivals import door_of_step                       # pylint: disable=import-outside-toplevel
    step = _route_steps(route)[row['step']]
    out = {'step': row['step'], 'index': row['index'], 'room': row['room'], 'door': door_of_step(step),
           'family': row['specialist'], 'frame_in': row['frame_in'], 'decisions': row['decisions'],
           'recorded_frames': row['frames'], 'swings': 0, 'judged': 0, 'chances': 0, 'unjudged': 0, 'refused': 0,
           'whys': Counter(), 'wrong': []}
    judged = []

    def judge(env, k, text, frame):
        if not swing(text):
            return
        out['swings'] += 1
        j = env.judge_swing(text)
        if j is None:
            out['unjudged'] += 1                             # the executor refused the recorded swing: reported
            return
        tries = [j['taken'], *j['tries']]
        out['judged'] += len(tries)
        out['refused'] += j['refused']
        out['whys'][j['why']] += 1
        out['chances'] += any(t['sides'] == (True, True) and len(t['hit']) >= 2 for t in tries)
        if j['wrong']:
            right = next((t for t in tries if t['action'] == j['right']), None)
            judged.append({'k': k, 'frame': frame, 'taken': text, 'why': j['why'], 'right': j['right'],
                           'taken_hits': len(j['taken']['hit']),
                           'right_hits': None if right is None else len(right['hit'])})

    try:
        played = V.play_recorded(row, route, replay, game, links, check_ram=False, on_decision=judge)
    except V.Dropped as drop:
        out.update(status=drop.reason, detail=drop.detail)
        return out, None
    out.update(status='ok', baseline=played.frames, wrong=judged)
    return out, demo_arrays(played.observations, played.actions)


def scan_game(task: tuple) -> dict:
    """A game's sampled visits scanned (``scan_visit``), its rows written to ``rows_dir``: its ledger line. An
    unexpected exception is the visit's (``status: exception`` with the traceback; the game's other visits keep
    theirs), not the pass's: a rerun scans it again."""
    import traceback                                         # pylint: disable=import-outside-toplevel
    route, set_dir, rows, rows_dir = task
    started = time.time()
    rows = sorted(rows, key=lambda r: r['frame_in'])
    key = game_key(rows[0])
    visits, arrays = [], {}

    def raised(r: dict) -> dict:
        return {'step': r['step'], 'index': r['index'], 'room': r['room'], 'family': r['specialist'],
                'frame_in': r['frame_in'], 'status': EXCEPTION, 'detail': traceback.format_exc(limit=8), 'wrong': []}

    try:
        replay, game = V.game_replay(set_dir, rows[0]['replay'])
    except Exception:                                        # noqa: BLE001  the game's, written down
        replay = None
        visits = [raised(r) for r in rows]
    if replay is not None:
        with tempfile.TemporaryDirectory(prefix='split-corpus-') as links:
            for row in rows:
                try:
                    record, rows_of = scan_visit(row, route, replay, game, Path(links))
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
            'version': swing_check_version(), 'seconds': round(time.time() - started, 2)}


def scan(args) -> int:
    """Pass 1 (module doc)."""
    sample = Path(args.sample).resolve()
    rooms = parse_rooms(args.rooms)
    tasks = sample_tasks(sample, args.route, rooms)
    jobs.require_job()
    folder = work_dir(args.name, args.work, create=True)
    plan = {'kind': KIND, 'name': args.name, 'route': args.route, 'sample': str(sample),
            'sample_sha1': sha1_file(sample), 'swing_check': swing_check_version(), 'code': V.code_info()}
    if (folder / PLAN).is_file():
        old = read_plan(folder)
        if (old['sample'], old['sample_sha1'], old['route']) != (plan['sample'], plan['sample_sha1'], plan['route']):
            raise CorpusError(f"{folder}: scanned from {old['sample']} ({old['route']}), not {sample}: another name")
        check_version(old)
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
          f"now with {args.jobs} processes; work folder {folder}", flush=True)
    rows_dir = folder / SCAN_ROWS
    work = [(args.route, set_dir, rows, str(rows_dir)) for set_dir, rows in todo]
    count = {'n': finished}
    jobs.progress(finished, total, 'replays', label='scan', force=True)
    started = time.time()

    def each(line):
        ledger.append(line)
        count['n'] += 1
        jobs.progress(count['n'], total, 'replays', label='scan')
        wrong = sum(bool(v['wrong']) for v in line['visits'])
        print(f"{line['key']}: {len(line['visits'])} visits, {wrong} with a wrong swing ({count['n']}/{total}, "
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


def check_version(plan: dict) -> None:
    """Refuses a work folder judged by another version of the swing rule (``zelda::swing_check::VERSION``), or whose
    sample file changed since it was scanned."""
    if plan.get('swing_check') != swing_check_version():
        raise CorpusError(f"{plan['name']}: scanned with swing_check version {plan.get('swing_check')}, this code's "
                          f"is {swing_check_version()}: scan again under another name")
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
    actions). Loaded once a process, refused as a chain refuses it (``registry.check_split`` on the family's task)."""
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
        registry.check_split(saved, path, [V.demo_task(family, route)])
        _STUDENTS[(spec, key)] = (TorchStudent(network), str(store.out_of_view(path)), registry.act_mode(path))
    return (key, *_STUDENTS[(spec, key)])


# ------------------------------------------------------------------------------------------------ pass 2: rewalk

class Node:
    """A segment's start (or a branch's end): the env's state there, its observation, Link's health, the frames since
    the visit's first decision, the reward so far, the student's log-probs and value at the observation (one forward,
    kept for the branches that start here), the rows of the segment that led here (observation, action indices) and
    the node before it; ``greedy``: on the student's own line."""

    __slots__ = ('state', 'obs', 'health', 'frames', 'reward', 'lp', 'value', 'rows', 'parent', 'swings',
                 'overridden', 'greedy')

    def __init__(self, state, obs, health: float, frames: int, reward: float, rows: list, parent: Optional['Node']):
        self.state, self.obs, self.health, self.frames, self.reward = state, obs, health, frames, reward
        self.rows, self.parent = rows, parent
        self.lp, self.value = None, 0.0
        self.swings = self.overridden = 0
        self.greedy = False

    def all_rows(self) -> list:
        out, node = [], self
        while node is not None:
            out[:0] = node.rows
            node = node.parent
        return out


class Search:
    """One visit's search from the corrected swing (module doc; docs/split-corpus.md §3). ``env``: the visit's env;
    ``policy``: the student; ``baseline``: the visit's own frames; ``verify(node)``: a finisher's failure of the
    visit criteria, or None; ``tail``: the recorded actions after the corrected swing (one branch plays them first).
    The budget is ``budget_frames`` frames emulated (branches, swing judgements and verifications; reproducible
    whatever the machine's load), ``wall`` seconds a hard cap besides."""

    def __init__(self, env, policy, act: str, baseline: int, knobs: dict, seed: int, swing_kinds, verify):
        self.env, self.policy, self.act, self.baseline, self.knobs = env, policy, act, baseline, knobs
        self.rng = np.random.default_rng(seed)
        self.swing_kinds, self.verify = swing_kinds, verify
        self.deadline = time.monotonic() + knobs['wall']
        self.finishers: list = []
        self.tally: Counter = Counter()
        self.judged: dict = {}
        self.spent = 0

    def bound(self) -> int:
        """The most frames a branch may take: the baseline, or one under the fastest verified finisher."""
        return min(self.baseline, min((f.frames for f in self.finishers), default=self.baseline + 1) - 1)

    def over(self) -> bool:
        return self.spent >= self.knobs['budget_frames'] or time.monotonic() >= self.deadline

    def judge(self, action) -> Optional[dict]:
        """``env.judge_swing``, remembered by the machine and the action (a later pass meets the same states)."""
        key = (hashlib.sha1(bytes(self.env.state.ram)).digest(), tuple(action))
        if key not in self.judged:
            j = self.env.judge_swing(list(action))
            self.judged[key] = j
            if j is not None:
                self.spent += sum(t['frames'] for t in [j['taken'], *j['tries']])
        else:
            self.tally['judge-remembered'] += 1
        return self.judged[key]

    def forward(self, obs: dict) -> tuple[np.ndarray, float]:
        """The student's joint log-probs and value at ``obs``."""
        lp, values = self.policy.joint_log_probs({k: np.asarray(v)[None] for k, v in obs.items()})
        return np.asarray(lp[0], dtype=np.float32), float(np.asarray(values)[0])

    def choose(self, obs: dict, greedy: bool, exclude=(), lp=None) -> tuple[tuple[int, int, int], int]:
        """The student's action at ``obs`` (head indices) and its joint index: its most likely (``greedy``), else
        drawn by the act mode ``act`` (``_native.act_probabilities``: the student's own, as its games drew, with no
        stall count), never one of ``exclude`` (joint indices) while another is legal. ``lp``: the log-probs at
        ``obs`` already computed."""
        from . import _native                                # pylint: disable=import-outside-toplevel
        lp = self.forward(obs)[0] if lp is None else lp
        if exclude:
            rest = lp.copy()
            rest[list(exclude)] = -np.inf
            if np.isfinite(rest).any():
                lp = rest
        if greedy:
            j = int(np.argmax(lp))
        else:
            p = np.asarray(_native.act_probabilities(self.act, lp.tolist()), dtype=np.float64)
            j = int(self.rng.choice(len(p), p=p / p.sum()))
        return (j // 32, (j // 4) % 8, j % 4), j

    def segment(self, node: Node, greedy: bool, exclude=(), script=None, to_end: bool = False) -> tuple:
        """One branch from ``node`` to its next swing (judged, put right where wrong), the exit, or ``segment_frames``
        on (``to_end``: to the exit): ``('survive' | 'finish', Node, first joint)``, or ``('hit' | 'failed' |
        'pruned' | 'error', detail, first joint)``. ``script``: action indices played first while the mask allows
        them (the recorded tail); ``exclude``: joint indices the first drawn action is not (its siblings')."""
        from .demos import action_indices, legal             # pylint: disable=import-outside-toplevel
        from .model import MASK_KEY                          # pylint: disable=import-outside-toplevel
        env, bound = self.env, self.bound()
        env.load(node.state)
        obs, health, frames, reward = node.obs, node.health, node.frames, node.reward
        rows, swings, overridden, first, cached = [], 0, 0, None, node.lp
        script = list(script or ())
        while True:
            if script and legal(obs[MASK_KEY], script[0]):
                action, joint = tuple(script.pop(0)), None
            else:
                script = []
                action, joint = self.choose(obs, greedy, exclude if first is None else (), cached)
            cached = None
            first = joint if first is None else first
            swung = action[0] in self.swing_kinds
            if swung:
                swings += 1
                j = self.judge(action)
                if j is not None and j['wrong']:
                    action = action_indices(j['right'])
                    overridden += 1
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
            if frames > bound:
                return 'pruned', f'{frames} frames, past {bound}', first
            ended = terminated or truncated
            if ended and info.get('outcome') != 'success':
                return 'failed', str(info.get('ending')), first
            boundary = swung or frames - node.frames >= self.knobs['segment_frames']
            if ended or (boundary and not to_end):
                out = Node(None if ended else env.save(), obs, health, frames, reward, rows, node)
                out.swings, out.overridden = node.swings + swings, node.overridden + overridden
                if not ended:
                    out.lp, out.value = self.forward(obs)
                return ('finish' if ended else 'survive'), out, first

    def finish(self, node: Node) -> None:
        """A branch at the exit: a finisher once it passes the visit criteria (only verified finishers bound the
        search), else counted as ``unqualified``."""
        self.spent += node.frames
        failure = self.verify(node)
        if failure is None:
            self.finishers.append(node)
        else:
            self.tally['unqualified'] += 1
            self.tally[f"unqualified:{failure['reason']}"] += 1

    def tail(self, root: Node, script: list) -> None:
        """The recorded actions after the corrected swing, each swing judged, then the student's own line, to the exit
        in one branch: where the correction changed little, a finisher at the visit's own speed for one line's cost."""
        how, out, _ = self.segment(root, True, script=script, to_end=True)
        self.tally['tail:' + how] += 1
        if how == 'finish':
            self.finish(out)

    def run(self, root: Node, script: Optional[list] = None) -> tuple[list, Counter]:
        """Beam passes from ``root`` (each segment by segment: ``branches`` branches over the frontier, siblings'
        first actions all different, the best ``keep`` survivors by reward so far plus the student's value the next
        frontier; every branch of a segment hit or failed: the segment again, at most ``restarts`` times), every
        branch bounded by the baseline and the fastest verified finisher, until the budget is spent or, once a
        finisher exists, ``patience`` passes in a row find none faster; with none, until ``HOPELESS`` passes in a row
        in which no branch survives a segment (``tally['hopeless']``: every line is hit or fails at once). The
        verified finishers, fewest frames first, and the tally."""
        if script is not None:
            self.tail(root, script)
        root.greedy = True
        idle = dead = 0
        while not self.over() and not (self.finishers and idle >= self.knobs['patience']):
            if not self.finishers and dead >= HOPELESS:
                self.tally['hopeless'] = 1
                break
            best, frontier, alive = self.bound(), [root], False
            while frontier and not self.over():
                per = max(1, self.knobs['branches'] // len(frontier))
                children, seen, ended = [], set(), Counter()
                for node in frontier:
                    firsts: set = set()
                    for b in range(per):
                        if self.over():
                            break
                        greedy = node.greedy and b == 0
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
                self.tally['rounds'] += 1
                children = [c for c in children if c.frames <= self.bound()]
                if not children and not ended['finish'] and not ended['pruned'] \
                        and self.tally['restarts'] < self.knobs['restarts']:
                    self.tally['restarts'] += 1              # every branch hit or failed: the segment again
                    continue
                frontier = sorted(children, key=lambda c: (-(c.reward + c.value), c.frames))[:self.knobs['keep']]
            root.greedy = False                              # the student's own line: the first pass only
            self.tally['passes'] += 1
            dead = 0 if alive else dead + 1
            if self.finishers:
                idle = 0 if self.bound() < best else idle + 1
        self.tally['over_budget'] = int(self.over())
        self.tally['frames_spent'] = self.spent
        return sorted(self.finishers, key=lambda f: f.frames), self.tally


def verify(row: dict, route: str, replay: dict, game, links: Path, rows: list, frames: int) -> tuple:
    """A finisher's rows (observation, action indices) played again from the visit's entry state in a fresh episode
    with every frame recorded, and judged as the visit index judges a visit: the record's criteria
    (``visit_index.record_failures``: the right exit, nothing cheated, no clip on a plain way, health) and every
    frame's (``visit_index.VisitJudge``: no hit, hidden ones included, no drop or key left, ...). The replay must see
    each row's observation as the search saw it, allow each action, and end on the frame the search did (what makes
    ``Env.load`` exact a tested invariant on every fixed visit). (failure or None, the replay's rows as
    ``demos.demo_arrays`` gives them or None)."""
    from .demos import demo_arrays, legal                    # pylint: disable=import-outside-toplevel
    from .model import MASK_KEY                              # pylint: disable=import-outside-toplevel

    def fail(reason: str, detail: str) -> tuple:
        return {'criterion': 'replay', 'reason': reason, 'detail': detail, 'frame': None}, None

    lo = int(np.searchsorted(replay['frames'], row['frame_in']))
    link = V.visit_start(row, route, int(replay['frames'][lo]), game, links, replay['set_dir'])
    env = V.demo_env(row['specialist'], route)
    env.record_frames(True)
    observations, info = [], {}
    try:
        env, obs = V.reset_visit(row, route, link, bool(replay['visits'][row['index']].get('clips_allowed', True)))
        for k, (seen, action) in enumerate(rows):
            if sorted(obs) != sorted(seen) or not all(np.array_equal(obs[key], seen[key]) for key in obs):
                return fail('rows-differ', f'decision {k}: the replay observes another state than the search')
            if not legal(obs[MASK_KEY], action):
                return fail('masked', f'decision {k}: {action} masked')
            observations.append(obs)
            obs, _, terminated, truncated, info = env.step(list(action))
            if (terminated or truncated) and k + 1 < len(rows):
                return fail('differs', f"decision {k} of {len(rows)} ended the episode ({info.get('ending')})")
        recorded = env.take_frames()
    finally:
        env.record_frames(False)
    if int(info.get('total_frames', -1)) != frames or info.get('outcome') != 'success':
        return fail('differs', f"played again: {info.get('total_frames')} frames, {info.get('outcome')}; the search "
                               f"saw {frames}, success")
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
    return (failure, None) if failure else (None, demo_arrays(observations, [a for _, a in rows]))


def rewalk_visit(task: tuple) -> dict:
    """One visit with a wrong swing rewalked (module doc): its ledger line, its rows (the verified replay's) written to
    ``rows_dir``. An unexpected exception is the line's (``status: exception`` with its traceback), not the pass's: a
    rerun tries it again."""
    import traceback                                         # pylint: disable=import-outside-toplevel
    from .demos import action_indices                        # pylint: disable=import-outside-toplevel
    route, set_dir, row, first, baseline, spec, knobs, rows_dir = task
    started = time.time()
    key = visit_key(row)
    out = {'key': key, 'set': row['set'], 'seed': row['seed'], 'index': row['index'], 'step': row['step'],
           'room': row['room'], 'family': row['specialist'], 'baseline': baseline, 'first_wrong': first,
           'knobs': knobs, 'version': swing_check_version()}
    swing_kinds = {action_indices('SWORD N')[0], action_indices('BEAMS N')[0]}
    try:
        slot, policy, checkpoint, act = student_policy(spec, route, row['step'])
        act = act if knobs['act'] == 'student' else knobs['act']
        out['student'] = {'slot': slot, 'checkpoint': checkpoint, 'act': act}
        replay, game = V.game_replay(set_dir, row['replay'])
        with tempfile.TemporaryDirectory(prefix='split-corpus-') as links:
            links = Path(links)
            played = V.play_recorded(row, route, replay, game, links, check_ram=False, stop=first['k'])
            env, obs = played.env, played.obs
            j = env.judge_swing(first['taken'])
            if j is None or not j['wrong']:
                raise V.Dropped('rejudged', f"the swing at decision {first['k']} judged {j and j['why']} again")
            right = action_indices(j['right'])
            health = float(env.state.health)
            obs2, r, terminated, truncated, info = env.step(list(right))
            if float(info['health']) < health or terminated or truncated:
                raise V.Dropped('right-swing', f"the right swing {j['right']} ends the visit or is hit "
                                               f"({info.get('ending')}, health {info['health']})")
            # The search counts frames by the step's `total_frames`, the baseline by the snapshot's: one count.
            if int(info['total_frames']) != int(env.snapshot().total_frames):
                raise V.Dropped('error', f"total_frames {info['total_frames']} in the step's info, "
                                         f"{env.snapshot().total_frames} in the session")
            prefix = list(zip(played.observations, played.actions)) + [(obs, right)]
            root = Node(env.save(), obs2, float(info['health']), int(info['total_frames']), float(r), prefix, None)
            root.swings = root.overridden = 1
            lo = int(np.searchsorted(replay['frames'], row['frame_in']))
            tail = [action_indices(V.action_text(replay['table'], replay['actions'][lo + i]))
                    for i in range(first['k'] + 1, row['decisions'])]
            verified = {}

            def check(node):
                failure, arrays = verify(row, route, replay, game, links, node.all_rows(), node.frames)
                if failure is None:
                    verified[id(node)] = arrays
                return failure

            seed = int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], 'little')
            finishers, tally = Search(env, policy, act, baseline, knobs, seed, swing_kinds, check).run(root, tail)
            out['search'] = dict(tally)
            out['finishers'] = [f.frames for f in finishers]
            if finishers:
                f = finishers[0]
                arrays = verified[id(f)]
                write_npz(Path(rows_dir) / rows_name(key), arrays)
                out.update(status='fixed', frames=f.frames, rows=int(len(arrays['actions'])), swings=f.swings,
                           overridden=f.overridden)
            else:
                # Over budget whenever the budget ran out (the retry sweep's reason), whatever was unqualified.
                out['status'] = ('over-budget' if tally['over_budget'] else 'no-safe-branch' if tally['hopeless']
                                 else 'unqualified' if tally['unqualified'] else 'no-safe-branch')
    except V.Dropped as drop:
        out.update(status=drop.reason, detail=drop.detail)
    except Exception:                                        # noqa: BLE001  the visit's, written down
        out.update(status=EXCEPTION, detail=traceback.format_exc(limit=8))
    out['seconds'] = round(time.time() - started, 2)
    return out


def swing_check_version() -> int:
    from . import _native                                    # pylint: disable=import-outside-toplevel
    return int(_native.SWING_CHECK_VERSION)


def wrong_visits(folder: Path, rooms: Optional[set] = None, families: Optional[set] = None) -> list:
    """Every scanned visit with a wrong swing (in ``rooms``, of ``families``), as (game line, visit record), in (set,
    seed, frame) order."""
    out = [(line, v) for line, v in latest_visits(Ledger(folder / SCAN_LEDGER).lines()).values()
           if v['status'] == 'ok' and v['wrong'] and (rooms is None or v['room'] in rooms)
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
    wrong = wrong_visits(folder, rooms, set(args.families or ()))
    ledger = Ledger(folder / REWALK_LEDGER)
    # A visit is done unless it errored or ended in a reason given to --retry (its new line supersedes the old).
    retry = {EXCEPTION, *(args.retry or ())}
    done = {k: line for k, line in ledger.done().items() if line['status'] not in retry}
    old = plan.get('rewalk')
    if old is not None and done and old['student'] != args.student:
        raise CorpusError(f"{folder}: rewalked with --student {old['student']}, not {args.student}: the same student "
                          "to go on, or another name")
    finished = [done[k] for k in (f"{line['key']}/{v['index']}" for line, v in wrong) if k in done]
    todo = [(line, v) for line, v in wrong if f"{line['key']}/{v['index']}" not in done]
    if args.limit is not None:
        todo = todo[:max(0, args.limit - len(finished))]
    total = len(finished) + len(todo)
    where = f" in {', '.join(sorted(rooms))}" if rooms else ''
    print(f"rewalk {args.name}: {len(wrong)} visits with a wrong swing{where}, {len(finished)} rewalked, {len(todo)} "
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
    work = [(plan['route'], stems[line['set']], by_key[f"{line['key']}/{v['index']}"], v['wrong'][0], v['baseline'],
             args.student, knobs, str(folder / REWALK_ROWS)) for line, v in todo]
    count = {'n': len(finished)}
    jobs.progress(count['n'], total, 'visits', label='rewalk', force=True)
    started = time.time()

    def each(line):
        ledger.append(line)
        count['n'] += 1
        jobs.progress(count['n'], total, 'visits', label='rewalk')
        saved = f", {line['baseline'] - line['frames']} frames under its {line['baseline']}" \
            if line['status'] == 'fixed' else ''
        print(f"{line['key']} {line['room']}: {line['status']}{saved} in {line['seconds']:.0f}s ({count['n']}/"
              f"{total}, {time.time() - started:.0f}s)", flush=True)

    code = stoppable(rewalk_visit, work, args.jobs, each)
    print(summary_text(folder), flush=True)
    return code


# ------------------------------------------------------------------------------------------------ the corpus

def room_table(folder: Path) -> dict:
    """Per route step (its room and door): visits scanned (ok), dropped by the scan, with a wrong swing, fixed,
    dropped by the rewalk (by reason), frames fixed against their baselines, swings judged (by verdict), swings the
    executor refused to play (``unjudged``) and two-sided chances."""
    rewalked = Ledger(folder / REWALK_LEDGER).done()
    table = defaultdict(Counter)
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
        for field in ('swings', 'chances', 'unjudged', 'refused'):
            t[field] += v.get(field, 0)
        t.update({f'why:{w}': n for w, n in v.get('whys', {}).items()})
        if not v['wrong']:
            continue
        t['wrong'] += 1
        r = rewalked.get(key)
        if r is None or r['status'] == EXCEPTION:
            t['pending'] += 1
        elif r['status'] == 'fixed':
            t['fixed'] += 1
            t['frames'] += r['frames']
            t['baseline'] += r['baseline']
        else:
            t[f"dropped:{r['status']}"] += 1
    return {step: {'room': names[step][0], 'door': names[step][1], 'family': names[step][2], **dict(t)}
            for step, t in sorted(table.items())}


def summary_text(folder: Path) -> str:
    """The room table as markdown, the steps with a wrong swing only (and the totals)."""
    table = room_table(folder)
    head = ['step', 'room', 'door', 'family', 'scanned', 'swings', 'chances', 'wrong', 'fixed', 'dropped',
            'pending', 'frames saved']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    total = Counter()
    for step, t in table.items():
        dropped = sum(v for k, v in t.items() if k.startswith('dropped:'))
        total.update({k: v for k, v in t.items() if isinstance(v, int)})
        if not t.get('wrong'):
            continue
        lines.append(f"| {step} | {t['room']} | {t['door']} | {t['family']} | {t.get('scanned', 0)} | "
                     f"{t.get('swings', 0)} | {t.get('chances', 0)} | {t['wrong']} | {t.get('fixed', 0)} | {dropped} | "
                     f"{t.get('pending', 0)} | {t.get('baseline', 0) - t.get('frames', 0)} |")
    dropped = sum(v for k, v in total.items() if k.startswith('dropped:'))
    lines.append(f"| all | | | | {total['scanned']} | {total['swings']} | {total['chances']} | {total['wrong']} | "
                 f"{total['fixed']} | {dropped} | {total['pending']} | {total['baseline'] - total['frames']} |")

    def listed(prefix: str) -> str:
        found = sorted((k[len(prefix):], v) for k, v in total.items() if k.startswith(prefix))
        return ', '.join(f'{k} {v}' for k, v in found) or 'none'

    return '\n'.join([*lines, '', f"swings judged: {listed('why:')}; unjudged {total['unjudged']}, refused tries "
                      f"{total['refused']}", f"dropped by the scan: {listed('scan-dropped:')}",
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


def parity(folder: Path, base: Path, by_step: dict, skip: set) -> dict:
    """The scan's rows of every route step not in ``skip`` (one not scanned whole) against the
    base's file of it (the converter's): the steps checked and those that differ (another commit's masks, a visit the
    converter dropped and the scan kept)."""
    checked, differ = 0, []
    for step, visits in sorted(by_step.items()):
        if step in skip or not visits:
            continue
        path = base / V.demos_file(visits[0][1]['door'])
        if not path.is_file():
            differ.append(f'{step}: no base file {path.name}')
            continue
        ours = concat([scan_rows(folder, line, v) for line, v in visits])
        with np.load(path) as theirs:
            same = all(k in theirs.files and np.array_equal(ours[k], theirs[k]) for k in ours)
        checked += 1
        if not same:
            differ.append(f"{step}: {path.name} ({len(ours['actions'])} rows scanned)")
    return {'checked': checked, 'differ': differ}


def finish(args) -> int:
    """The corpus (module doc): the base's files, the fixed steps' replaced, and the manifest; ``--install``: the
    demos snapshot ``NAME``. Refused (without ``--force``) when scanned visits errored, when the scan's rows of a step
    without a wrong swing differ from the base's file, or when fewer than ``--min-fixed`` of the visits with a wrong
    swing were fixed; without ``--allow-pending`` while visits wait to be rewalked."""
    from .demos import write_demos                           # pylint: disable=import-outside-toplevel
    import shutil                                            # pylint: disable=import-outside-toplevel
    folder = work_dir(args.name, args.work)
    plan = read_plan(folder)
    check_version(plan)
    base = base_folder(args.base)
    jobs.require_job()
    route = plan['route']
    scanned = latest_visits(Ledger(folder / SCAN_LEDGER).lines())
    rewalked = Ledger(folder / REWALK_LEDGER).done()
    by_step = defaultdict(list)
    for line, v in sorted(scanned.values(), key=lambda lv: (lv[0]['set'], lv[0]['seed'], lv[1]['frame_in'])):
        if v['status'] == 'ok':
            by_step[v['step']].append((line, v))
    wrong = {k for k, (_, v) in scanned.items() if v['status'] == 'ok' and v['wrong']}
    wrong_steps = {scanned[k][1]['step'] for k in wrong}
    errors = sorted(k for k, (_, v) in scanned.items() if v['status'] == EXCEPTION)
    pending = sorted(k for k in wrong if rewalked.get(k, {}).get('status') in (None, EXCEPTION))
    fixed_keys = {k for k in wrong if rewalked.get(k, {}).get('status') == 'fixed'}
    share = len(fixed_keys) / len(wrong) if wrong else 1.0
    _, sampled = V.read_sample(plan['sample'])
    unscanned = [r for r in sampled if visit_key(r) not in scanned]
    # Every step scanned whole, the fixed ones too: the scan's rows of all its visits (the wrong ones' recorded rows
    # included) must be the base's file, or the rebuilt file would differ from it beyond the fixes.
    checks = parity(folder, base, by_step, {r['step'] for r in unscanned})
    print(summary_text(folder))
    print(f"fixed {len(fixed_keys)} of {len(wrong)} visits with a wrong swing ({share:.0%}); parity with {base}: "
          f"{checks['checked']} steps checked, {len(checks['differ'])} differ", flush=True)
    problems = [*([f"{len(errors)} scanned visits errored (e.g. {errors[0]}): scan again"] if errors else []),
                *([f"the scan holds {len(sampled) - len(unscanned)} of the sample's {len(sampled)} visits (a dry "
                   "run's): scan to the end"] if unscanned else []),
                *([f"the scan's rows differ from the base in {'; '.join(checks['differ'][:5])}"]
                  if checks['differ'] else []),
                *([f"only {share:.0%} of the visits with a wrong swing were fixed, under --min-fixed "
                   f"{args.min_fixed:.0%}: rewalk --retry the drops"] if share < args.min_fixed else [])]
    if pending and not args.allow_pending:
        raise CorpusError(f"{len(pending)} visits with a wrong swing are not rewalked yet (e.g. {pending[0]}): run "
                          "`rewalk` to the end, or --allow-pending to leave them out")
    if problems and not args.force:
        raise CorpusError('; '.join(problems) + ' (--force writes it anyway, the problems in its manifest)')
    out = folder / CORPUS
    from . import store                                      # pylint: disable=import-outside-toplevel
    if out.exists():
        store.make_writable(out)
        shutil.rmtree(out)
    shutil.copytree(base, out)
    store.make_writable(out)                                 # a snapshot's files are read-only, and so their copies
    steps = _route_steps(route)
    replaced = {}
    for step in sorted(wrong_steps):
        visits = by_step[step]
        parts = []
        for line, v in visits:
            key = f"{line['key']}/{v['index']}"
            if not v['wrong']:
                parts.append(scan_rows(folder, line, v))
            elif key in fixed_keys:
                with np.load(folder / REWALK_ROWS / rows_name(key)) as fixed:
                    parts.append({k: fixed[k] for k in fixed.files})
        name = V.demos_file(visits[0][1]['door'])
        if parts:
            write_demos(out / name, concat(parts), V.task_switches(steps[step]['specialist'], route))
        elif (out / name).exists():
            (out / name).unlink()
        replaced[step] = {'file': name, 'rows': int(sum(len(p['actions']) for p in parts)), 'visits': len(parts),
                          'fixed': sum(f"{l['key']}/{v['index']}" in fixed_keys for l, v in visits)}
    rewalk_plan = plan.get('rewalk', {})
    games = {l['key']: {'set': l['set'], 'seed': l['seed'], 'replay': l['replay'], 'sha1': l['replay_sha1']}
             for l, _ in scanned.values()}
    fixed = [rewalked[k] for k in sorted(fixed_keys)]
    manifest = {
        'kind': KIND, 'name': args.name, 'route': route, 'code': V.code_info(), 'created': time.time(),
        'swing_check': plan['swing_check'],
        'sample': {'path': plan['sample'], 'sha1': plan['sample_sha1']},
        'base': {'path': str(base), 'name': base.name, 'parity': checks},
        'games': [games[k] for k in sorted(games)],
        'student': {'team': rewalk_plan.get('student'), 'checkpoints': rewalk_plan.get('checkpoints', {})},
        'knobs': rewalk_plan.get('knobs'), 'scans': plan.get('scans'), 'rewalk_code': rewalk_plan.get('code'),
        'forced': bool(problems), 'problems': problems,
        'wrong': len(wrong), 'pending': len(pending), 'replaced': replaced, 'rooms': room_table(folder),
        # Every fixed visit passed the visit index's criteria frame by frame (``verify``): no hit, hidden ones too.
        'fixed': len(fixed), 'hits': 0,
        'frames': {'fixed': sum(l['frames'] for l in fixed), 'baseline': sum(l['baseline'] for l in fixed)},
    }
    from .events import write_json_atomic                    # pylint: disable=import-outside-toplevel
    write_json_atomic(out / MANIFEST, manifest)
    print(summary_text(folder))
    print(f"corpus {out}: {len(replaced)} route steps' files replaced, every other file of {base} as it was",
          flush=True)
    if args.install:
        from . import store                                  # pylint: disable=import-outside-toplevel
        done = store.install_snapshot('demos', args.name, out, note=f"split corpus of {plan['sample']} "
                                      f"(student {rewalk_plan.get('student')})")
        print(f"installed demos snapshot {done['name']} ({done['files']} files, sha256 {done['sha256'][:12]})")
    else:
        print(f"install it: triforce-lead data install demos {args.name} --from {out}")
    return 0


def status(args) -> int:
    folder = work_dir(args.name, args.work)
    plan = read_plan(folder)
    print(f"{args.name}: {folder}\nsample {plan['sample']}; student {plan.get('rewalk', {}).get('student')}")
    print(summary_text(folder))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.split_corpus', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)

    def common(p):
        p.add_argument('--name', required=True, help="the corpus's name: its work folder, its demos snapshot")
        p.add_argument('--work', default=None, help='the folder holding the work folder (default: the job folder '
                       'that first scanned the name)')

    p = sub.add_parser('scan', help='pass 1: judge every recorded swing of the sample')
    p.add_argument('sample', help='a visit_index sample (the version\'s official sets)')
    common(p)
    p.add_argument('--route', default='d3first')
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--limit', type=int, default=None, help='scan this many replays in all (a dry run)')
    p.add_argument('--rooms', nargs='*', default=None, help='only these rooms (5x65, 0x2c, ...)')
    p = sub.add_parser('rewalk', help='pass 2: rewalk the visits with a wrong swing with the student')
    common(p)
    p.add_argument('--student', required=True, help='the student: a team spec (2.0.5.0, current+@GROUP=RUN, ...)')
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--branches', type=int, default=DEFAULTS['branches'])
    p.add_argument('--keep', type=int, default=DEFAULTS['keep'])
    p.add_argument('--restarts', type=int, default=DEFAULTS['restarts'])
    p.add_argument('--budget-frames', dest='budget_frames', type=int, default=DEFAULTS['budget_frames'],
                   help='frames emulated a visit (branches, swing judgements, verifications): the search budget')
    p.add_argument('--wall', type=float, default=DEFAULTS['wall'], help='seconds a visit at most, whatever the budget')
    p.add_argument('--segment-frames', dest='segment_frames', type=int, default=DEFAULTS['segment_frames'])
    p.add_argument('--act', default=DEFAULTS['act'],
                   help="how branches draw the student's actions: an act mode (sample, temperature:T, ...), or "
                        "'student': each slot's own (the team's, as its official games drew)")
    p.add_argument('--patience', type=int, default=DEFAULTS['patience'],
                   help='passes in a row with no faster finisher before a visit stops early')
    p.add_argument('--limit', type=int, default=None, help='rewalk this many visits in all (a dry run)')
    p.add_argument('--estimate', action='store_true', help='print the time estimate and stop (no queue needed)')
    p.add_argument('--rooms', nargs='*', default=None)
    p.add_argument('--families', nargs='*', default=None, help='only the visits of these families (a dry run)')
    p.add_argument('--retry', nargs='*', default=None, metavar='REASON',
                   help="rewalk again the visits that ended so (over-budget, no-safe-branch, unqualified, ...), with "
                        "this run's knobs; errors are always rewalked again")
    p = sub.add_parser('finish', help='write the corpus and its manifest')
    common(p)
    p.add_argument('--base', required=True, help='the mined demonstrations of the same sample (snapshot or folder)')
    p.add_argument('--install', action='store_true', help='install it as the demos snapshot NAME')
    p.add_argument('--allow-pending', dest='allow_pending', action='store_true')
    p.add_argument('--min-fixed', dest='min_fixed', type=float, default=0.5,
                   help='the share of the visits with a wrong swing that must be fixed (default 0.5)')
    p.add_argument('--force', action='store_true', help='write it despite errors, a parity difference or the floor')
    p = sub.add_parser('status', help='the room table so far')
    common(p)
    args = parser.parse_args(argv)
    try:
        return {'scan': scan, 'rewalk': rewalk, 'finish': finish, 'status': status}[args.command](args)
    except (CorpusError, V.IndexError_, paths.MissingError) as error:
        print(f"split_corpus: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
