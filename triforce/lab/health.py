"""A teacher's health by checkpoint (round 41, docs/lab.md "A teacher's health"): whether a checkpoint was taken after
a collapse in some room, from its training's ``metrics.jsonl`` alone.

    python -m triforce.lab.health RUN [--window 30] [--episodes 100] [--at IT ...] [--json] [--write]

RUN is a run dir, a store run ``FAMILY/RUN`` or a ``ckpt.pt``.  Two of the fourteen gen1 teachers shipped a final
checkpoint taken after such a collapse, and success alone hid it (round40.md §7d): ``gen1-boss-aquamentus/s1r``
(1x35 from iteration 678 of 733: Link wanders ~10 s after the kill) and ``gen1-ganon/s1r`` (9x42 in its last 12
iterations).  ``lab.train`` judges every run it trains when the training ends (``health.json`` in the run), and
every consumer of a teacher refuses a flagged checkpoint without an override recorded in its manifest
(``check_teachers``: ``lab.train``'s teacher term, ``lab.record``, stage 2's recording; ``check_cache``: the
rehearsal of a cache and stage 2's imitation, by each source's recorded teacher; ``eval-batch --teacher``).  A teacher
used for some keys is judged on those keys' families alone (a group run's other families do not count).

**Subjects.** Every (family, start room) of the training's per-room metrics (``triforce.metrics``): its room-entry
episodes and success (``room/<room>/<entry>/...``, the entries summed), the linger tail (``linger/room/<room>/
tail_frames``: frames since the last progress at the episode's end), where a boss died the time from the kill to the
episode's end (``linger/room/<room>/after_kill_frames``: the room's item and the exit; round 41, not in gen1's
metrics, so judged by the tail's rule uncalibrated) and the aimless frames an episode (``aimless/room/<room>/frames``,
``zelda::aimless``).  A run from before the per-room aimless frames is judged on each family's
``waste_frames_per_episode`` instead (the rows' aimless waste, family-wide: room ``*``).

**Windows.** A window ending at an iteration is the shortest run of iterations ending there that holds ``--episodes``
(100) of the subject's episodes, at most ``--window`` (30) iterations.  A fixed 30-iteration window would read Ganon's
12-iteration collapse as 0.87 success against 0.97 and the rooms teacher's trap room, recovered in its last 12
iterations, as 0.70 against 1.00: the evidence nearest the checkpoint decides, as many episodes for every room.  A
window with fewer than ``MIN_EPISODES`` (20) is not judged.

**Levels.** Over the windows that begin after the first 30% of the run's iterations (``BURN_IN``) and hold enough
episodes: the best success is the highest lower Wilson bound (``Z`` = 2.5) of a window's success; the tail's and the
aimless frames' levels are the lower quartile of the windows' values (the run's best quarter: the mean tail of a
boss room swings from 11 to 595 frames between healthy windows, so its single best window is noise).

**Flags** (justified on the 14 gen1 teachers, docs/lab.md "A teacher's health"):

- ``success``: the window's upper Wilson bound is more than ``SUCCESS_MARGIN`` (0.05) below the best success.  At
  z = 2 a room of 3 episodes an iteration at 50% (binomial noise alone) was flagged at 1.5% of its checkpoints (a
  group of 30 such rooms at a third of them); at 2.5, 0.1%;
- ``tail``, ``after_kill`` and ``aimless``: the window's value is above ``RISE`` (3) times the level plus
  ``RISE_FRAMES`` (300 frames, 5 s).

A checkpoint is healthy when none of its subjects is flagged (unjudged when none has a window to judge); the last
healthy checkpoint is the latest such one.  A dip that recovered before a checkpoint flags only the checkpoints whose
windows fall in it."""

import argparse
import functools
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

HEALTH_NAME = 'health.json'
SCHEMA = 1
WINDOW = 30
EPISODES = 100
MIN_EPISODES = 20
BURN_IN = 0.3
Z = 2.5
SUCCESS_MARGIN = 0.05
RISE = 3.0
RISE_FRAMES = 300.0
QUANTILE = 0.25
RISES = ('tail', 'aimless', 'after_kill')       # the time measures flagged by their rise
METRICS = ('success', *RISES)
FAMILY_WIDE = '*'

_ROOM = re.compile(r'^(?:family/([^/]+)/)?room/([^/]+)/[^/]+/(episodes|success_rate)$')
_LINGER = re.compile(r'^(?:family/([^/]+)/)?linger/room/([^/]+)/tail_frames$')
_KILL = re.compile(r'^(?:family/([^/]+)/)?linger/room/([^/]+)/after_kill_frames$')
_AIMLESS = re.compile(r'^(?:family/([^/]+)/)?aimless/room/([^/]+)/frames$')
_WASTE = re.compile(r'^family/([^/]+)/(waste_frames_per_episode|episodes)$')


class Unhealthy(Exception):
    """A teacher's checkpoint flagged by its health check, used without the consumer's override."""


@dataclass
class Subject:
    """One (family, room)'s numbers by iteration (aligned with ``Series.iterations``): episodes, and per metric the
    episode-weighted sum and its weight."""
    family: str
    room: str
    episodes: np.ndarray
    sums: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)


@dataclass
class Series:
    iterations: np.ndarray
    subjects: list


def read_series(path) -> Series:
    """The subjects of a training's ``metrics.jsonl`` (the module docstring).  A lab run's ``family/<key>/`` numbers
    are read, else (a single-family run) the top-level ones."""
    rows = []
    with open(path, encoding='utf-8') as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                rows.append((int(record['iteration']), {k: v for k, v in record.items()
                                                        if isinstance(v, (int, float)) and _wanted(k)}))
    rows.sort(key=lambda row: row[0])
    count = len(rows)
    episodes = defaultdict(lambda: np.zeros(count))
    sums = defaultdict(lambda: np.zeros(count))
    weights = defaultdict(lambda: np.zeros(count))
    for index, (_, values) in enumerate(rows):
        room_episodes: dict = defaultdict(float)
        for key, value in values.items():
            match = _ROOM.match(key)
            if match and match[3] == 'episodes' and value > 0:
                subject = (match[1] or '', match[2])
                rate = values.get(key[:-len('episodes')] + 'success_rate', 0.0)
                room_episodes[subject] += value
                sums[(*subject, 'success')][index] += value * rate
                weights[(*subject, 'success')][index] += value
        for subject, count_ in room_episodes.items():
            episodes[subject][index] = count_
        for key, value in values.items():
            for pattern, metric in ((_LINGER, 'tail'), (_AIMLESS, 'aimless')):
                match = pattern.match(key)
                if match:
                    subject = (match[1] or '', match[2])
                    if room_episodes.get(subject):
                        sums[(*subject, metric)][index] += value * room_episodes[subject]
                        weights[(*subject, metric)][index] += room_episodes[subject]
            match = _KILL.match(key)
            if match:
                kills = values.get(key[:-len('after_kill_frames')] + 'kill_episodes', 0.0)
                if kills > 0:
                    sums[(match[1] or '', match[2], 'after_kill')][index] += value * kills
                    weights[(match[1] or '', match[2], 'after_kill')][index] += kills
    per_room_aimless = any(key[2] == 'aimless' for key in sums)
    if not per_room_aimless:
        for index, (_, values) in enumerate(rows):
            for key, value in values.items():
                match = _WASTE.match(key)
                if match and match[2] == 'waste_frames_per_episode':
                    family_episodes = values.get(f'family/{match[1]}/episodes', 0.0)
                    if family_episodes > 0:
                        subject = (match[1], FAMILY_WIDE)
                        episodes[subject][index] = family_episodes
                        sums[(*subject, 'aimless')][index] += value * family_episodes
                        weights[(*subject, 'aimless')][index] += family_episodes
    if any(family for family, _ in episodes):     # a lab run: its families' numbers, not the run's sums of them
        for subject in [s for s in episodes if not s[0]]:
            del episodes[subject]
    subjects = []
    for family, room in sorted(episodes):
        subject = Subject(family, room, episodes[(family, room)])
        for metric in METRICS:
            if (family, room, metric) in sums:
                subject.sums[metric] = sums[(family, room, metric)]
                subject.weights[metric] = weights[(family, room, metric)]
        subjects.append(subject)
    return Series(np.array([iteration for iteration, _ in rows], dtype=np.int64), subjects)


def _wanted(key: str) -> bool:
    return 'room/' in key or key.endswith(('/waste_frames_per_episode', '/episodes'))


def wilson(successes: np.ndarray, n: np.ndarray, z: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) Wilson bounds of ``successes`` of ``n`` (n > 0; ``z`` default ``Z``)."""
    z = Z if z is None else z
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(np.maximum(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / denominator
    return center - half, center + half


@dataclass
class Windows:
    """Each iteration's window of one subject: its first index, episodes and per metric the value (NaN: none)."""
    start: np.ndarray
    episodes: np.ndarray
    values: dict
    successes: np.ndarray


def windows(subject: Subject, window: int = WINDOW, episodes: int = EPISODES) -> Windows:
    """The window ending at every iteration (the module docstring)."""
    count = len(subject.episodes)
    cumulative = np.concatenate([[0.0], np.cumsum(subject.episodes)])
    ends = np.arange(count)
    # The latest start i with episodes[i..end] >= episodes, never more than `window` iterations back.
    found = np.searchsorted(cumulative, cumulative[ends + 1] - episodes, side='right') - 1
    start = np.maximum(np.maximum(found, ends + 1 - window), 0)
    held = cumulative[ends + 1] - cumulative[start]
    values = {}
    successes = np.zeros(count)
    for metric in METRICS:
        if metric not in subject.sums:
            continue
        total = np.concatenate([[0.0], np.cumsum(subject.sums[metric])])
        weight = np.concatenate([[0.0], np.cumsum(subject.weights[metric])])
        summed, weighed = total[ends + 1] - total[start], weight[ends + 1] - weight[start]
        with np.errstate(invalid='ignore', divide='ignore'):
            values[metric] = np.where(weighed > 0, summed / weighed, np.nan)
        if metric == 'success':
            successes = summed
    return Windows(start, held, values, successes)


@dataclass
class Levels:
    """A subject's run levels: the best success's lower bound, the time measures' lower quartile."""
    success: Optional[float] = None
    tail: Optional[float] = None
    aimless: Optional[float] = None
    after_kill: Optional[float] = None


def levels(found: Windows, burn_in: float = BURN_IN, quantile: float = QUANTILE) -> Levels:
    """The subject's levels over the windows that begin after the first ``burn_in`` of the iterations and hold
    ``MIN_EPISODES`` (the module docstring); None where no window qualifies."""
    first = math.ceil(burn_in * len(found.start))
    usable = (found.start >= first) & (found.episodes >= MIN_EPISODES)
    result = Levels()
    if not usable.any():
        return result
    if 'success' in found.values:
        lower, _ = wilson(found.successes[usable], found.episodes[usable])
        result.success = float(np.max(lower))
    for metric in RISES:
        if metric in found.values:
            values = found.values[metric][usable]
            values = values[~np.isnan(values)]
            if len(values):
                setattr(result, metric, float(np.quantile(values, quantile)))
    return result


def rise_limit(level: float) -> float:
    """The time measure (tail, aimless frames, the time after a kill) above which a window is flagged."""
    return RISE * level + RISE_FRAMES


def judge_subject(subject: Subject, found: Windows, level: Levels, index: int, iterations: np.ndarray) -> list[dict]:
    """The subject's numbers in the window ending at ``index`` against its levels: one entry per metric judged
    (``metric``, ``value``, ``level``, ``limit``, ``flagged``, ``margin``: how far inside its limit, negative when
    flagged; ``episodes`` and ``window``: the first and last iteration)."""
    held = float(found.episodes[index])
    if held < MIN_EPISODES:
        return []
    base = {'family': subject.family, 'room': subject.room, 'episodes': round(held, 1),
            'window': [int(iterations[found.start[index]]), int(iterations[index])]}
    out = []
    if level.success is not None and 'success' in found.values:
        _, upper = wilson(np.array([found.successes[index]]), np.array([held]))
        limit = level.success - SUCCESS_MARGIN
        out.append({**base, 'metric': 'success', 'value': round(float(found.values['success'][index]), 4),
                    'upper': round(float(upper[0]), 4), 'level': round(level.success, 4), 'limit': round(limit, 4),
                    'flagged': bool(upper[0] < limit), 'margin': round(float(upper[0] - limit), 4)})
    for metric in RISES:
        value = found.values.get(metric)
        threshold = getattr(level, metric)
        if value is None or threshold is None or np.isnan(value[index]):
            continue
        limit = rise_limit(threshold)
        out.append({**base, 'metric': metric, 'value': round(float(value[index]), 1), 'level': round(threshold, 1),
                    'limit': round(limit, 1), 'flagged': bool(value[index] > limit),
                    'margin': round(float(1 - value[index] / limit), 4)})
    return out


def judge(series: Series, checkpoints: Iterable[int], window: int = WINDOW, episodes: int = EPISODES) -> dict:
    """Every checkpoint's verdict (``checkpoints``: iterations; one past the series' last is judged at its last):
    ``checkpoints`` (by iteration: ``healthy``, ``flags``, ``closest``: per metric the judged subject nearest its
    limit, ``judged``: the subjects with enough episodes), ``last_healthy`` and the settings."""
    iterations = series.iterations
    prepared = []
    for subject in series.subjects:
        found = windows(subject, window, episodes)
        prepared.append((subject, found, levels(found)))
    result = {}
    for checkpoint in sorted(set(int(c) for c in checkpoints)):
        index = int(np.searchsorted(iterations, checkpoint, side='right')) - 1
        if index < 0:
            result[checkpoint] = {'healthy': None, 'flags': [], 'closest': {}, 'judged': 0,
                                  'why': 'no metrics before it'}
            continue
        entries = []
        judged = 0
        for subject, found, level in prepared:
            judged_here = judge_subject(subject, found, level, index, iterations)
            judged += bool(judged_here)
            entries += judged_here
        closest = {}
        for entry in entries:
            if entry['metric'] not in closest or entry['margin'] < closest[entry['metric']]['margin']:
                closest[entry['metric']] = entry
        flags = sorted((e for e in entries if e['flagged']), key=lambda e: e['margin'])
        result[checkpoint] = {'healthy': not flags if judged else None, 'flags': flags, 'closest': closest,
                              'judged': judged, 'families': sorted({e['family'] for e in entries}),
                              'at': int(iterations[index])}
        if not judged:
            result[checkpoint]['why'] = f"no subject has {MIN_EPISODES} episodes in its window"
    healthy = [c for c, v in result.items() if v['healthy']]
    return {'checkpoints': result, 'last_healthy': max(healthy) if healthy else None,
            'settings': settings(window, episodes)}


def settings(window: int = WINDOW, episodes: int = EPISODES) -> dict:
    return {'window': window, 'episodes': episodes, 'min_episodes': MIN_EPISODES, 'burn_in': BURN_IN, 'z': Z,
            'success_margin': SUCCESS_MARGIN, 'rise': RISE, 'rise_frames': RISE_FRAMES, 'quantile': QUANTILE}


# ------------------------------------------------------------------------------------------------------ runs

def run_checkpoints(run_dir: Path, series: Optional[Series] = None) -> tuple[list[int], Optional[int]]:
    """(the iterations of a run's numbered checkpoints, its final iteration: the last one ``metrics.jsonl`` logged)."""
    numbered = sorted(int(p.name[2:]) for p in (Path(run_dir) / 'checkpoints').glob('it*')
                      if p.name[2:].isdigit() and (p / 'ckpt.pt').is_file())
    final = int(series.iterations[-1]) if series is not None and len(series.iterations) else None
    return numbered, final


def judge_run(run_dir, window: int = WINDOW, episodes: int = EPISODES, extra: Iterable[int] = ()) -> dict:
    """``health.json``'s content for a run: ``judge`` of its numbered checkpoints, its final one (``final``) and
    ``extra`` iterations, with ``verdict`` (the final checkpoint's: ``healthy``, ``flagged`` or ``unjudged``)."""
    run_dir = Path(run_dir)
    series = read_series(run_dir / 'metrics.jsonl')
    numbered, final = run_checkpoints(run_dir, series)
    if final is None:
        raise ValueError(f"{run_dir / 'metrics.jsonl'}: no iteration logged")
    result = judge(series, [*numbered, final, *extra], window, episodes)
    state = result['checkpoints'][final]['healthy']
    return {'schema': SCHEMA, 'run': str(run_dir), 'final': final, 'numbered': numbered,
            'families': sorted({s.family for s in series.subjects}),
            'verdict': 'unjudged' if state is None else 'healthy' if state else 'flagged', **result}


def write_health(run_dir, health: dict) -> Path:
    from ..events import write_json_atomic  # pylint: disable=import-outside-toplevel
    path = Path(run_dir) / HEALTH_NAME
    write_json_atomic(path, _keyed(health))
    return path


def _keyed(health: dict) -> dict:
    """JSON keys are strings: the checkpoints by ``str(iteration)``."""
    return {**health, 'checkpoints': {str(k): v for k, v in health['checkpoints'].items()}}


def read_health(run_dir) -> Optional[dict]:
    """A run's ``health.json`` (the checkpoints keyed by iteration again), None without one."""
    path = Path(run_dir) / HEALTH_NAME
    if not path.is_file():
        return None
    health = json.loads(path.read_text(encoding='utf-8'))
    health['checkpoints'] = {int(k): v for k, v in health['checkpoints'].items()}
    return health


def locate(checkpoint) -> tuple[Path, Optional[int]]:
    """(the training run whose metrics judge ``checkpoint``, its iteration; None: the run's final one) for a
    ``ckpt.pt`` or a run dir: a run's own ``ckpt.pt``, a numbered checkpoint (``checkpoints/itNNNNNN/``), or a store
    run made of one (``run.json`` ``checkpoint``: its parent and iteration, ``store.checkpoint_run``).  Links are
    followed (a team view's, a models folder's) to the store's run."""
    from .. import store  # pylint: disable=import-outside-toplevel
    path = Path(checkpoint)
    if path.is_dir():
        path = path / 'ckpt.pt'
    folder = path.resolve().parent
    if folder.parent.name == 'checkpoints' and folder.name[2:].isdigit():
        return folder.parent.parent, int(folder.name[2:])
    record_path = folder / 'run.json'
    if record_path.is_file():
        try:
            info = (json.loads(record_path.read_text(encoding='utf-8')) or {}).get('checkpoint')
        except ValueError:
            info = None
        if isinstance(info, dict) and info.get('parent') and info.get('iteration') is not None:
            parent = folder.parent / info['parent'].rsplit('/', 1)[-1]
            try:
                parent = Path(store.get_run(store.parse_run(info['parent']))['path'])
            except Exception:  # pylint: disable=broad-except
                pass
            return parent, int(info['iteration'])
    return folder, None


@functools.lru_cache(maxsize=32)
def _judged(run_dir: str, mtime: int, window: int, episodes: int, iteration: Optional[int]) -> dict:
    """``judge_run`` once a process per run, file version and iteration (a group teacher serves many keys)."""
    del mtime       # the cache's key: a metrics file written since is judged again
    return judge_run(run_dir, window, episodes, extra=[iteration] if iteration is not None else ())


def checkpoint_health(checkpoint, families: Optional[Iterable[str]] = None, window: int = WINDOW,
                      episodes: int = EPISODES) -> dict:
    """The health of the checkpoint a teacher plays from (``locate``): ``run``, ``iteration``, ``state``
    (``healthy``, ``flagged`` or ``unjudged``), ``flags``, ``last_healthy`` and ``source`` (the run's ``health.json``,
    else its ``metrics.jsonl`` judged now, else none: ``unjudged``).  ``families``: the keys the teacher is used for
    (a group teacher's other families' rooms do not count; a run that trained none of them under those names counts
    every family)."""
    run_dir, iteration = locate(checkpoint)
    record = {'checkpoint': str(checkpoint), 'run': str(run_dir), 'iteration': iteration, 'families': []}
    health = read_health(run_dir)
    if health is not None and (iteration is None or iteration in health['checkpoints']):
        source = HEALTH_NAME
    elif (run_dir / 'metrics.jsonl').is_file():
        try:
            health = _judged(str(run_dir), (run_dir / 'metrics.jsonl').stat().st_mtime_ns, window, episodes,
                             iteration)
        except (ValueError, KeyError) as error:
            return {**record, 'state': 'unjudged', 'flags': [], 'source': None, 'why': str(error)}
        source = 'metrics.jsonl'
    else:
        return {**record, 'state': 'unjudged', 'flags': [], 'source': None,
                'why': f"no {HEALTH_NAME} or metrics.jsonl in {run_dir}"}
    iteration = health['final'] if iteration is None else iteration
    wanted = set(families or ()) & set(health.get('families') or ())
    found = states(health, wanted)
    state, flags = found[iteration]
    healthy = [it for it, (state_, _) in found.items() if state_ == 'healthy']
    return {**record, 'iteration': iteration, 'state': state, 'flags': [flag_text(f) for f in flags],
            'families': sorted(wanted), 'last_healthy': max(healthy) if healthy else None, 'source': source}


def states(health: dict, families: Optional[Iterable[str]] = None) -> dict:
    """Each judged checkpoint's (state, flags) for ``families`` alone (none: every family): ``healthy``, ``flagged``
    or ``unjudged`` (none of those families had enough episodes)."""
    wanted = set(families or ())
    found = {}
    for iteration, verdict in health['checkpoints'].items():
        flags = [f for f in verdict['flags'] if not wanted or f['family'] in wanted]
        judged = [f for f in verdict.get('families', []) if not wanted or f in wanted]
        if verdict['healthy'] is None or not judged:
            found[iteration] = ('unjudged', flags)
        else:
            found[iteration] = ('flagged' if flags else 'healthy', flags)
    return found


def check_allowed(allowed: Iterable[str], names: Iterable[str]):
    """``--allow-unhealthy-teacher`` names only teachers the consumer uses (``Unhealthy`` otherwise: a typo would
    let nothing through and say nothing)."""
    names = set(names)
    unknown = sorted(set(allowed) - names)
    if unknown:
        raise Unhealthy(f"--allow-unhealthy-teacher {', '.join(unknown)}: no teacher of that name "
                        f"({', '.join(sorted(names)) or 'none used'})")


def check_teachers(teachers: dict, allowed: Iterable[str] = (), what: str = '--teacher',
                   families: Optional[dict] = None) -> dict:
    """Each teacher's ``checkpoint_health`` (``teachers``: name -> checkpoint; ``families``: name -> the keys it is
    used for, default the name itself, a policy key), with ``allowed`` (the name is in ``allowed``: its consumer's
    ``--allow-unhealthy-teacher``); raises ``Unhealthy`` naming every flagged teacher not allowed, its flags and its
    last healthy checkpoint.  The records go into the consumer's manifest."""
    allowed = set(allowed)
    records = {}
    for name, checkpoint in teachers.items():
        keys = (families or {}).get(name, [name])
        records[name] = {**checkpoint_health(checkpoint, keys), 'allowed': name in allowed}
    refuse(records, what)
    return records


def check_cache(cache, keys: Optional[Iterable[str]] = None, allowed: Iterable[str] = (), what: str = '--rehearse',
                sources: Optional[Iterable[str]] = None) -> dict:
    """The health of the teachers whose labels a distillation cache holds for ``keys`` (default every key) and
    ``sources`` (default every one): each recorded source's ``teacher`` (``cache.json`` ``recorded``: as named when
    recorded, a store run, a run dir or a checkpoint; ``train.resolve_warm_start``) judged for its key, as
    ``check_teachers`` (a key in ``allowed`` lets a flagged teacher in).  A teacher the cache does not name, or that no
    longer resolves, is unjudged."""
    from ..inputs import MissingInput  # pylint: disable=import-outside-toplevel
    from ..train import resolve_warm_start  # pylint: disable=import-outside-toplevel
    meta = json.loads((Path(cache) / 'cache.json').read_text(encoding='utf-8'))
    keys = set(meta.get('keys') or []) if keys is None else set(keys)
    named: dict = defaultdict(set)
    for entry in meta.get('recorded') or []:
        if entry.get('key') in keys and (sources is None or entry.get('source') in sources):
            named[entry['key']].add(str(entry.get('teacher')) if entry.get('teacher') else None)
    allowed = set(allowed)
    records = {}
    for key in sorted(keys):
        found = []
        for teacher in sorted(named.get(key) or {None}, key=str):
            base = {'teacher': teacher, 'allowed': key in allowed}
            if teacher is None:
                found.append({**base, 'state': 'unjudged', 'flags': [],
                              'why': f"{cache}'s cache.json names no teacher of {key}"})
                continue
            try:
                checkpoint = resolve_warm_start(teacher, None)
            except MissingInput as error:
                found.append({**base, 'state': 'unjudged', 'flags': [], 'why': str(error)})
                continue
            found.append({**base, **checkpoint_health(checkpoint, [key])})
        flagged = [r for r in found if r['state'] == 'flagged']
        records[key] = {**(flagged or found)[0], 'teachers': found} if len(found) > 1 else found[0]
    refuse(records, what)
    return records


def refuse(records: dict, what: str):
    """``Unhealthy`` naming every flagged record not allowed: its run and iteration, its first flags and its last
    healthy checkpoint."""
    refused = [name for name, record in records.items() if record['state'] == 'flagged' and not record['allowed']]
    if not refused:
        return
    lines = []
    for name in refused:
        record = records[name]
        last = record.get('last_healthy')
        lines.append(f"{name}: {record['run']} at iteration {record['iteration']} "
                     f"({'; '.join(record['flags'][:3])}{'; ...' if len(record['flags']) > 3 else ''}); "
                     f"last healthy checkpoint: {'none' if last is None else f'it{last}'}")
    raise Unhealthy(f"{what}: a teacher's checkpoint was taken after a collapse or below its run's best "
                    f"(triforce.lab.health): use its last healthy checkpoint (FAMILY/RUN@itN), or pass "
                    f"--allow-unhealthy-teacher {' '.join(refused)} (recorded with the run)\n  "
                    + '\n  '.join(lines))


# ----------------------------------------------------------------------------------------------------- report

def flag_text(entry: dict) -> str:
    """One judged metric as text: ``ganon@d3first 9:0x42 success 0.23 (upper 0.31) < 0.90, 117 episodes it722-733``."""
    where = f"{entry['family']} {entry['room']}".strip()
    span = f"{entry['episodes']:.0f} episodes it{entry['window'][0]}-{entry['window'][1]}"
    if entry['metric'] == 'success':
        sign = '<' if entry['flagged'] else '>='
        return (f"{where} success {entry['value']:.2f} (upper {entry['upper']:.2f}) {sign} {entry['limit']:.2f}, "
                f"{span}")
    sign = '>' if entry['flagged'] else '<='
    return f"{where} {entry['metric']} {entry['value']:.0f} {sign} {entry['limit']:.0f} frames, {span}"


def report(health: dict) -> str:
    """The checkpoint table: verdict, then per metric the subject nearest its limit or the flags."""
    lines = [f"{health['run']}: final it{health['final']} {health['verdict']}; last healthy checkpoint: "
             + ('none' if health['last_healthy'] is None else f"it{health['last_healthy']}")]
    for iteration, verdict in sorted(health['checkpoints'].items()):
        state = 'unjudged' if verdict['healthy'] is None else 'healthy' if verdict['healthy'] else 'FLAGGED'
        mark = ' (final)' if iteration == health['final'] else ''
        lines.append(f"  it{iteration}{mark}: {state}")
        shown = verdict['flags'][:4] if verdict['flags'] else list(verdict['closest'].values())
        for entry in shown:
            lines.append(f"      {flag_text(entry)}")
        if len(verdict['flags']) > 4:
            lines.append(f"      ... {len(verdict['flags']) - 4} more")
    return '\n'.join(lines)


def resolve_run(text: str) -> Path:
    """RUN as the CLI takes it: a run dir, a ``ckpt.pt`` or a store run ``FAMILY/RUN``."""
    path = Path(text)
    if path.exists():
        return path
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    if paths.store_exists():
        try:
            return Path(store.get_run(store.parse_run(text))['path'])
        except paths.MissingError as error:
            raise SystemExit(f"{text}: {error}") from None
    raise SystemExit(f"{text}: no such run dir, checkpoint or store run")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.lab.health', description=__doc__.split('\n\n')[0])
    parser.add_argument('run', help="a run dir, a ckpt.pt or a store run FAMILY/RUN")
    parser.add_argument('--window', type=int, default=WINDOW, help="the most iterations a window spans")
    parser.add_argument('--episodes', type=int, default=EPISODES,
                        help="the episodes a window holds (fewer iterations when they hold them)")
    parser.add_argument('--at', type=int, nargs='*', default=[], metavar='IT', help="also judge these iterations")
    parser.add_argument('--json', action='store_true', help="print health.json's content")
    parser.add_argument('--write', action='store_true', help="write health.json into the (open) run")
    args = parser.parse_args(argv)
    run_dir, _ = locate(resolve_run(args.run))
    health = judge_run(run_dir, args.window, args.episodes, extra=args.at)
    if args.write:
        print(f"wrote {write_health(run_dir, health)}", file=sys.stderr)
    print(json.dumps(_keyed(health), indent=1) if args.json else report(health))
    return 0 if health['verdict'] != 'flagged' else 1


if __name__ == '__main__':
    sys.exit(main())
