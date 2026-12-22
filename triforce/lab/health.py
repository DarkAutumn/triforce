"""A teacher's health by checkpoint (round 41, docs/lab.md "A teacher's health"): whether a checkpoint was taken after
a collapse in some room, from its training's ``metrics.jsonl`` alone; and its probes (below), played on it.

    python -m triforce.lab.health RUN [--window 30] [--episodes 100] [--at IT ...] [--json] [--write]
                                      [--probe [--parallel 8]]

RUN is a run dir, a store run ``FAMILY/RUN`` or a ``ckpt.pt``.  Two of the fourteen gen1 teachers shipped a final
checkpoint taken after such a collapse, and success alone hid it (round40.md §7d): ``gen1-boss-aquamentus/s1r``
(1x35 from iteration 678 of 733: Link wanders ~10 s after the kill) and ``gen1-ganon/s1r`` (9x42 in its last 12
iterations).  ``lab.train`` judges every run it trains when the training ends (``health.json`` in the run), and the
consumers of a teacher judge the checkpoint they would use, print a line a teacher and refuse a flagged one without
``--allow-unhealthy-teacher`` (``check_teachers``: ``lab.train``'s teacher term, ``lab.record``, stage 2's recording,
``r40_hit_data``; ``check_cache``: the rehearsal of a cache and stage 2's imitation, each source's recorded run and
iteration; ``eval-batch --teacher``); the teacher term, the rehearsal and stage 2 refuse an unjudged one too.  A
teacher used for some keys is judged on those keys' families alone (a group run's other families do not count).

**Subjects.** Every (family, start room) of the training's per-room metrics (``triforce.metrics``).  **Rates**,
Wilson-tested: success (``room/<room>/<entry>/...``, the entries summed), and the shares of long episodes, round 41:
``linger/room/<room>/long_tail_episodes`` (a tail, the frames since the last progress at the episode's end, above
``metrics.LONG_TAIL_FRAMES``, 10 s), ``.../long_after_kill_episodes`` of ``.../kill_episodes`` (a boss's kill to the
episode's end above 10 s) and ``aimless/room/<room>/long_episodes`` (``zelda::aimless`` frames above 5 s).
**Means**, for runs from before those rates (gen1's): the linger tail by room and each family's
``waste_frames_per_episode`` (the rows' aimless waste, family-wide: room ``*``).

**Windows.** A window ending at an iteration is the shortest run of iterations ending there that holds ``--episodes``
(100) of the room's episodes, at most ``--window`` (30) iterations; one with fewer than ``MIN_EPISODES`` (20) widens
until it has them, to ``MAX_WINDOW`` (100) iterations, and a room without them even then is listed as not judged.  A
fixed 30-iteration window would read Ganon's 12-iteration collapse as 0.87 success against 0.97 and the rooms
teacher's trap room, recovered in its last 12 iterations, as 0.70 against 1.00: the evidence nearest the checkpoint
decides, as many episodes for every room.

**Levels, the best so far.** At a checkpoint, over the windows that end there or before, begin after the run's first
30% (``BURN_IN``) and hold enough episodes: success's highest lower Wilson bound (``Z`` 2.5), a long-episode share's
lowest upper bound, a mean's median.  Against the run's best over all its iterations, a run still learning reads as
collapsed until it peaks (gen1's digdogger, gleeok, rooms: 16-58% of their late iterations); against the best so far
only a fall from where the run had been is flagged.  A run still training (no ``train_summary.json``) counts its
30% of the iterations it was started for (``planned_iterations``, HealthWatch): its checkpoints are judged as its
end will judge them (``lab.watch`` judges each one as the run saves it).

**Flags** (calibrated on every iteration of the 14 gen1 runs, docs/lab.md "A teacher's health"):

- a rate: the window's bound is more than ``SUCCESS_MARGIN`` / ``RATE_MARGIN`` (0.15) past its level (success's
  upper bound below, a long share's lower bound above);
- a mean: above ``RISE`` (4) × its median + ``RISE_FRAMES`` (600 frames, 10 s): a windowed mean of a heavy-tailed
  tail moves with a few timeouts (wallmaster 7x0d at 3 × the lower quartile + 5 s: flagged in 84 of 550 windows).

**Curriculum tracks and starved families** (2.0.2.0: ``gen2-overworld/s2`` trained 1831 iterations with two tracks,
``0:0x2f:cave/S`` and ``0:0x47:cave/S``, at 0 success, its curriculum stuck at their last point, and their families at
1/20 of the others' episodes), absolute flags over windows of iterations from the burn-in's end:

- a track (family, start room and entry: ``.../curriculum_episodes``, ``.../curriculum_success_rate``): its success
  over the last ``CURRICULUM_WINDOW`` (100) iterations, with ``MIN_EPISODES`` curriculum starts, under
  ``CURRICULUM_SUCCESS`` (0.05); where the run logs ``.../curriculum_point`` (2.0.2.x), its point when no iteration's
  mean of the last ``POINT_WINDOW`` (200) fell below the first's;
- a family (``family/<key>/episodes`` plus its curriculum starts) whose mean episodes an iteration over the last
  ``STARVED_WINDOW`` (100) iterations is under ``STARVED_SHARE`` (0.15) of the median of the run's families.

**A run that never learns** (2.0.5.1; ``gen5-ow-boulder/c1``: every one of its 300 updates rolled back, approx_kl
0.23 against its limit, the demo coefficient 0.2): the share of iterations whose update PPO's KL guard rolled back
(``losses/kl_rollback``, 0 or 1 an iteration) above ``ROLLBACK_SHARE`` (0.5) over any ``ROLLBACK_WINDOW`` (20)
consecutive iterations it logged is a COLLAPSE, the iterations named: every checkpoint from the first such window's
end is flagged whatever its rooms say (a healthy run rolls back rarely: ``gen5-ow-start/c1`` 4 of 300), and the run's
verdict is ``collapse``.

**A run frozen on the KL rollback** (2.0.6.0; ``gen7-darknut-5x05/c1``: 87 updates in a row rolled back from it514
to its end at it600, ``gen5-ow-boulder/c1`` all 300): a rolled-back update restores the weights and the optimizer,
so the next iteration tries the same step size from the same place, and a run can stay there for good.
``ROLLBACK_STREAK`` (10) updates in a row rolled back (of the iterations that logged ``losses/kl_rollback``) is
FROZEN: the flag names the streak's first iteration (the weights are the iteration's before it) and the last
numbered checkpoint before it, every checkpoint from the streak's tenth iteration on is flagged whatever its rooms
say, and the run's verdict is ``collapse``.  Of the 256 gen1-gen7 runs in the store on Dec 22, 250 never rolled
back more than 5 updates in a row; the six with 10 or more: 300, 87 and 73 until or nearly until their ends, 45 and
10 before the updates passed again, and 22 at the end of ``gen1-boss-aquamentus/s1r``, the teacher that collapsed
there (``~/zelda/research/genfixes/rollback_streaks.txt``).
``lab.train`` stops a run the iteration it is flagged (``--no-frozen-stop`` trains on).

A checkpoint is healthy when none of its rooms is flagged, unjudged when none could be judged; the last healthy
checkpoint is the latest healthy one.  A dip that recovered before a checkpoint flags only the checkpoints whose
windows fall in it.

**Probes** (2.0.3.0, ``PROBES``): a situation the metrics never show, played on the run's final and last healthy
checkpoints when the run trained the probe's key: Boss71's Aquamentus at 7x2a with 1 heart and no bomb
(``boss-aquamentus@d3first``, 100 episodes from ``d3first_7_2aw_0``; 2.0.2.0's network won 0 of 100, leaving by the
door or pacing in a corner).  ``lab.train`` plays them when a run ends, ``--probe`` here (a queue job); the report and
every consumer's teacher line show each result, ``hides`` when more than ``HIDE_SHARE`` (0.25) of its episodes end
neither won nor dead, or that it was not run.  A probe is no flag: the owner's rule (Dec 4) is "low-heart starts only
if it hides"."""

import argparse
import functools
import hashlib
import json
import math
import numbers
import re
import sys
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

HEALTH_NAME = 'health.json'
SCHEMA = 4      # 4: FROZEN (``ROLLBACK_STREAK``, Dec 22)
WINDOW = 30
EPISODES = 100
MIN_EPISODES = 20
MAX_WINDOW = 100
BURN_IN = 0.3
Z = 2.5
SUCCESS_MARGIN = 0.15
RATE_MARGIN = 0.15
RISE = 4.0
RISE_FRAMES = 600.0
QUANTILE = 0.5
FALLS = ('success',)                                       # rates flagged when they fall
RISES = ('long_tail', 'long_after_kill', 'long_aimless')    # rates flagged when they rise
MEANS = ('tail', 'aimless')         # means of runs without those rates (gen1's), flagged above their run's median
METRICS = (*FALLS, *RISES, *MEANS)
FAMILY_WIDE = '*'
CURRICULUM_WINDOW = 100            # iterations a curriculum track's success is judged over
CURRICULUM_SUCCESS = 0.05          # ... flagged below this share of its curriculum starts
POINT_WINDOW = 200                 # iterations a curriculum track's point must move within
STARVED_WINDOW = 100               # iterations a family's episodes an iteration are averaged over
STARVED_SHARE = 0.15               # ... flagged below this share of the run's families' median
CURRICULUM = ('curriculum_success', 'curriculum_point')
STARVED = 'starved'
ROLLBACK_KEY = 'losses/kl_rollback'  # 1 an iteration whose update the KL guard rolled back (``triforce.ppo``)
ROLLBACK_WINDOW = 20               # consecutive logged iterations a rollback share is taken over
ROLLBACK_SHARE = 0.5               # ... a COLLAPSE above this share (a run that never learns)
ROLLBACK = 'kl_rollback'
ROLLBACK_STREAK = 10               # updates in a row rolled back: FROZEN (a run stuck on the KL rollback)
FROZEN = 'kl_rollback_streak'
RUN_WIDE = (ROLLBACK, FROZEN)      # the run's flags, not a room's: every family's

_ROOM = re.compile(r'^(?:family/([^/]+)/)?room/([^/]+)/([^/]+)/(episodes|success_rate)$')
# HealthWatch (Dec 11): a start room's endings by entry, shares of its room-entry episodes (``triforce.metrics``).
_ENDING = re.compile(r'^(?:family/([^/]+)/)?room/([^/]+)/([^/]+)/ending/([^/]+)$')
# (pattern, metric, the count key's suffix, the base key's suffix): a rate's count over its own episodes.
_RATES = ((re.compile(r'^(?:family/([^/]+)/)?linger/room/([^/]+)/long_tail_episodes$'), 'long_tail',
           'long_tail_episodes', 'episodes'),
          (re.compile(r'^(?:family/([^/]+)/)?linger/room/([^/]+)/long_after_kill_episodes$'), 'long_after_kill',
           'long_after_kill_episodes', 'kill_episodes'),
          (re.compile(r'^(?:family/([^/]+)/)?aimless/room/([^/]+)/long_episodes$'), 'long_aimless',
           'long_episodes', 'episodes'))
_LINGER = re.compile(r'^(?:family/([^/]+)/)?linger/room/([^/]+)/tail_frames$')
_WASTE = re.compile(r'^family/([^/]+)/waste_frames_per_episode$')
_CURRICULUM = re.compile(r'^(?:family/([^/]+)/)?room/([^/]+/[^/]+)/curriculum_episodes$')
# A family's episodes: its room starts, its curriculum starts and (2.0.4.0, T4) its phase starts.
_FAMILY_EPISODES = re.compile(r'^family/([^/]+)/(?:curriculum/|phase/)?episodes$')


class Unhealthy(Exception):
    """A teacher's checkpoint flagged (or, where refused, unjudged) by its health check, used without the consumer's
    override."""


@dataclass
class Subject:
    """One (family, room)'s numbers by iteration (aligned with ``Series.iterations``): its room-entry episodes (the
    windows' size), and per metric a sum and its weight (a rate: its count and its episodes; a mean: the
    episode-weighted sum and the episodes)."""
    family: str
    room: str
    episodes: np.ndarray
    sums: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)


@dataclass
class Track:
    """One (family, room/entry)'s curriculum starts by iteration (``.../curriculum_episodes``): the episodes, their
    successes, and (2.0.2.x's ``.../curriculum_point``) the sum of their points over the episodes that logged one."""
    family: str
    room: str
    episodes: np.ndarray
    successes: np.ndarray
    points: np.ndarray
    pointed: np.ndarray


@dataclass
class Entry:
    """One (family, start room and entry)'s room-entry episodes by iteration (``lab.watch``'s subjects): the episodes,
    their successes, and per ending (``.../ending/<name>``, logged since HealthWatch) its episodes."""
    family: str
    room: str
    episodes: np.ndarray
    successes: np.ndarray
    endings: dict = field(default_factory=dict)


@dataclass
class Series:
    iterations: np.ndarray
    subjects: list
    tracks: list = field(default_factory=list)
    families: dict = field(default_factory=dict)     # a lab run's family -> its episodes (room and curriculum starts)
    entries: list = field(default_factory=list)      # ``Entry`` by (family, room/entry)
    rollback: Optional[np.ndarray] = None   # ``ROLLBACK_KEY`` by iteration, NaN where a row lacks it


class Columns:
    """A training's ``metrics.jsonl`` as columns: the iterations as logged and every key ``read_series`` reads, NaN
    where a row lacks it (or holds no number).  ``read`` adds the complete lines a file holds past what it read
    before (``offset``), ``add`` one iteration's metrics as the training logs them (``lab.watch``): a training's
    metrics are read once, however often it is judged."""

    def __init__(self):
        self.iterations = array('q')
        self.columns: dict = {}
        self.skipped: set = set()
        self.offset = 0

    def __len__(self) -> int:
        return len(self.iterations)

    def add(self, iteration: int, record: dict):
        count = len(self.iterations)
        for key in record:
            if key not in self.columns and key not in self.skipped:
                if _wanted(key):
                    self.columns[key] = array('d', [math.nan]) * count
                else:
                    self.skipped.add(key)
        for key, column in self.columns.items():
            value = record.get(key)
            # As ``MetricsLogger.log`` writes them: a number (numpy's too), nothing for None or a non-finite one.
            column.append(float(value) if isinstance(value, numbers.Real) and math.isfinite(value) else math.nan)
        self.iterations.append(int(iteration))

    def read(self, path) -> int:
        """Adds the complete lines of ``path`` past ``offset`` (a line still being written waits for the next call);
        returns the rows added."""
        added = 0
        with open(path, 'rb') as file:
            file.seek(self.offset)
            for line in file:
                if not line.endswith(b'\n'):
                    break
                self.offset += len(line)
                if line.strip():
                    record = json.loads(line)
                    self.add(record['iteration'], record)
                    added += 1
        return added

    def values(self, key: str, order: np.ndarray) -> Optional[np.ndarray]:
        """``key``'s column in ``order`` (NaN where absent); None without the key."""
        found = self.columns.get(key)
        return None if found is None else np.array(found, dtype=np.float64)[order]


def read_series(path) -> Series:
    """The subjects of a training's ``metrics.jsonl`` (the module docstring).  A lab run's ``family/<key>/`` numbers
    are read, else (a single-family run) the top-level ones."""
    columns = Columns()
    columns.read(path)
    return series_of(columns)


def series_of(columns: Columns) -> Series:
    """``read_series`` of the rows ``columns`` holds, in iteration order."""
    # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    logged = np.array(columns.iterations, dtype=np.int64)
    order = np.argsort(logged, kind='stable')
    count = len(order)

    def column(key: str) -> Optional[np.ndarray]:
        return columns.values(key, order)

    def known(values: Optional[np.ndarray]):
        return 0.0 if values is None else np.where(np.isnan(values), 0.0, values)

    def plus(store: dict, key, values: np.ndarray):
        store[key] = store[key] + values if key in store else values

    episodes: dict = {}
    sums: dict = {}
    weights: dict = {}
    tails: tuple = ({}, {})
    waste: tuple = ({}, {})
    curricula: dict = {}                    # (family, room/entry) -> [episodes, successes, points, pointed]
    families: dict = {}
    entries: dict = {}                      # (family, room, entry) -> [episodes, successes, {ending: episodes}]
    for key in columns.columns:
        match = _ROOM.match(key)
        if match and match[4] == 'episodes':
            values = column(key)
            played = values > 0
            if played.any():
                held = np.where(played, values, 0.0)
                won = np.where(played, values * known(column(key[:-len('episodes')] + 'success_rate')), 0.0)
                subject = (match[1] or '', match[2])
                plus(episodes, subject, held)
                plus(sums, (*subject, 'success'), won)
                plus(weights, (*subject, 'success'), held)
                found = entries.setdefault((match[1] or '', match[2], match[3]), [0.0, 0.0, {}])
                found[0] = found[0] + held
                found[1] = found[1] + won
    for key in columns.columns:
        match = _ENDING.match(key)
        if match and (match[1] or '', match[2], match[3]) in entries:
            found = entries[(match[1] or '', match[2], match[3])]
            plus(found[2], match[4], known(column(key)) * found[0])
        for pattern, metric, suffix, base in _RATES:
            match = pattern.match(key)
            if match:
                total = known(column(key[:-len(suffix)] + base))
                values = column(key)
                counted = ~np.isnan(values) & (total > 0)
                if counted.any():
                    plus(sums, (match[1] or '', match[2], metric), np.where(counted, values, 0.0))
                    plus(weights, (match[1] or '', match[2], metric), np.where(counted, total, 0.0))
        match = _LINGER.match(key)
        if match and (match[1] or '', match[2]) in episodes:
            held = episodes[(match[1] or '', match[2])]
            values = column(key)
            counted = ~np.isnan(values) & (held > 0)
            if counted.any():
                plus(tails[0], (match[1] or '', match[2]), np.where(counted, values * held, 0.0))
                plus(tails[1], (match[1] or '', match[2]), np.where(counted, held, 0.0))
        match = _WASTE.match(key)
        if match:
            held = known(column(f'family/{match[1]}/episodes'))
            values = column(key)
            counted = ~np.isnan(values) & (held > 0)
            if counted.any():
                plus(waste[0], match[1], np.where(counted, values * held, 0.0))
                plus(waste[1], match[1], np.where(counted, held, 0.0))
        match = _CURRICULUM.match(key)
        if match:
            values = column(key)
            started = values > 0
            if started.any():
                held = np.where(started, values, 0.0)
                prefix = key[:-len('episodes')]
                point = column(prefix + 'point')
                pointed = started & ~np.isnan(point) if point is not None else np.zeros(count, dtype=bool)
                track = curricula.setdefault((match[1] or '', match[2]), np.zeros((4, count)))
                track[0] += held
                track[1] += held * known(column(prefix + 'success_rate'))
                track[2] += np.where(pointed, held * known(point), 0.0)
                track[3] += np.where(pointed, held, 0.0)
        match = _FAMILY_EPISODES.match(key)
        if match:
            plus(families, match[1], known(column(key)))
    # The means judge only a run without the rates (gen1's): the linger tail by room, the rows' aimless waste by family.
    if not any(key[2] == 'long_tail' for key in sums):
        for subject in tails[0]:
            sums[(*subject, 'tail')], weights[(*subject, 'tail')] = tails[0][subject], tails[1][subject]
    if not any(key[2] == 'long_aimless' for key in sums):
        for family in waste[0]:
            episodes[(family, FAMILY_WIDE)] = waste[1][family]
            sums[(family, FAMILY_WIDE, 'aimless')] = waste[0][family]
            weights[(family, FAMILY_WIDE, 'aimless')] = waste[1][family]
    if any(family for family, _ in episodes):     # a lab run: its families' numbers, not the run's sums of them
        for subject in [s for s in episodes if not s[0]]:
            del episodes[subject]
        entries = {key: found for key, found in entries.items() if key[0]}
    subjects = []
    for family, room in sorted(episodes):
        subject = Subject(family, room, episodes[(family, room)])
        for metric in METRICS:
            if (family, room, metric) in sums:
                subject.sums[metric] = sums[(family, room, metric)]
                subject.weights[metric] = weights[(family, room, metric)]
        subjects.append(subject)
    if any(family for family, _ in curricula):
        curricula = {key: found for key, found in curricula.items() if key[0]}
    tracks = [Track(family, room, *curricula[(family, room)]) for family, room in sorted(curricula)]
    return Series(logged[order], subjects, tracks, families,
                  [Entry(family, f'{room}/{entry}', *entries[(family, room, entry)])
                   for family, room, entry in sorted(entries)], column(ROLLBACK_KEY))


def _wanted(key: str) -> bool:
    return 'room/' in key or key == ROLLBACK_KEY or key.endswith(('/waste_frames_per_episode', '/episodes'))


def wilson(successes: np.ndarray, n: np.ndarray, z: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) Wilson bounds of ``successes`` of ``n`` (n > 0; ``z`` default ``Z``)."""
    z = Z if z is None else z
    n = np.maximum(n, 1e-9)
    p = np.clip(successes / n, 0.0, 1.0)
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(np.maximum(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / denominator
    return center - half, center + half


@dataclass
class Windows:
    """Each iteration's window of one subject: its first index, its room-entry episodes, and per metric the window's
    sum and weight (a rate's count and episodes)."""
    start: np.ndarray
    episodes: np.ndarray
    sums: dict
    weights: dict

    def value(self, metric: str) -> np.ndarray:
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(self.weights[metric] > 0, self.sums[metric] / self.weights[metric], np.nan)


def windows(subject: Subject, window: int = WINDOW, episodes: int = EPISODES) -> Windows:
    """The window ending at every iteration (the module docstring): the shortest run of iterations holding
    ``episodes`` of the room's episodes, at most ``window``; one that holds fewer than ``MIN_EPISODES`` then widens
    until it does, to ``MAX_WINDOW`` iterations."""
    count = len(subject.episodes)
    cumulative = np.concatenate([[0.0], np.cumsum(subject.episodes)])
    ends = np.arange(count)

    def start_of(wanted: float, longest: int) -> np.ndarray:
        # The latest start i with episodes[i..end] >= wanted, never more than `longest` iterations back.
        found = np.searchsorted(cumulative, cumulative[ends + 1] - wanted, side='right') - 1
        return np.maximum(np.maximum(found, ends + 1 - longest), 0)

    start = start_of(episodes, window)
    held = cumulative[ends + 1] - cumulative[start]
    start = np.where(held >= MIN_EPISODES, start, start_of(MIN_EPISODES, max(window, MAX_WINDOW)))
    held = cumulative[ends + 1] - cumulative[start]
    sums, weights = {}, {}
    for metric in subject.sums:
        total = np.concatenate([[0.0], np.cumsum(subject.sums[metric])])
        weight = np.concatenate([[0.0], np.cumsum(subject.weights[metric])])
        sums[metric] = total[ends + 1] - total[start]
        weights[metric] = weight[ends + 1] - weight[start]
    return Windows(start, held, sums, weights)


def levels(found: Windows, end: int, burn_in: float = BURN_IN, quantile: float = QUANTILE,
           first: Optional[int] = None) -> dict:
    """Per metric the subject's level at the iteration ``end`` (an index): over the windows that end there or before,
    begin after the first ``burn_in`` of the run's iterations (``first``: that index, when the run's length is not its
    rows', ``judge``'s ``planned``) and hold ``MIN_EPISODES`` of the metric's episodes, a falling rate's best
    (highest) lower Wilson bound, a rising rate's best (lowest) upper bound, a mean's median (``quantile``).  The best
    so far, not the run's: a run still learning is not flagged, a collapse from where it had been is."""
    first = math.ceil(burn_in * len(found.start)) if first is None else first
    result = {}
    for metric in found.sums:
        sums, weights = found.sums[metric][:end + 1], found.weights[metric][:end + 1]
        usable = ((found.start[:end + 1] >= first) & (weights >= MIN_EPISODES)
                  & (found.episodes[:end + 1] >= MIN_EPISODES))
        if not usable.any():
            continue
        if metric in FALLS or metric in RISES:
            lower, upper = wilson(sums[usable], weights[usable])
            result[metric] = float(np.max(lower)) if metric in FALLS else float(np.min(upper))
        else:
            result[metric] = float(np.quantile(sums[usable] / weights[usable], quantile))
    return result


def rise_limit(level: float) -> float:
    """The mean (gen1's tail or aimless waste) above which a window is flagged."""
    return RISE * level + RISE_FRAMES


def judge_subject(subject: Subject, found: Windows, level: dict, index: int, iterations: np.ndarray) -> list[dict]:
    """The subject's numbers in the window ending at ``index`` against its levels: one entry per metric judged
    (``metric``, ``value``, ``level``, ``limit``, ``flagged``, ``margin``: how far inside its limit, negative when
    flagged; a rate's ``bound`` and ``n``; ``episodes`` and ``window``: the first and last iteration).  None for a
    subject without ``MIN_EPISODES`` even in its widest window (unjudged)."""
    held = float(found.episodes[index])
    if held < MIN_EPISODES:
        return None
    base = {'family': subject.family, 'room': subject.room, 'episodes': round(held, 1),
            'window': [int(iterations[found.start[index]]), int(iterations[index])]}
    out = []
    for metric, threshold in level.items():
        n = float(found.weights[metric][index])
        if n <= 0 or (metric not in MEANS and n < MIN_EPISODES):
            continue
        value = float(found.sums[metric][index] / n)
        if metric in MEANS:
            limit = rise_limit(threshold)
            out.append({**base, 'metric': metric, 'value': round(value, 1), 'level': round(threshold, 1),
                        'limit': round(limit, 1), 'flagged': value > limit, 'margin': round(1 - value / limit, 4)})
            continue
        lower, upper = (float(b[0]) for b in wilson(np.array([found.sums[metric][index]]), np.array([n])))
        if metric in FALLS:
            limit, bound = threshold - SUCCESS_MARGIN, upper
            flagged, margin = bound < limit, bound - limit
        else:
            limit, bound = threshold + RATE_MARGIN, lower
            flagged, margin = bound > limit, limit - bound
        out.append({**base, 'metric': metric, 'value': round(value, 4), 'bound': round(bound, 4), 'n': round(n, 1),
                    'level': round(threshold, 4), 'limit': round(limit, 4), 'flagged': bool(flagged),
                    'margin': round(margin, 4)})
    return out


def judge_track(track: Track, index: int, first: int, iterations: np.ndarray) -> list[dict]:
    """A curriculum track's rows at ``index`` (the module docstring), each over a window of iterations that begins
    at or after ``first`` (the burn-in's end) and holds ``MIN_EPISODES`` of its curriculum starts: its success over the
    last ``CURRICULUM_WINDOW`` iterations, flagged under ``CURRICULUM_SUCCESS``; where the run logs the point, its
    point over the last ``POINT_WINDOW`` iterations, flagged when no iteration's mean point fell below the first's."""
    out = []
    base = {'family': track.family, 'room': track.room}
    start = index + 1 - CURRICULUM_WINDOW
    held = float(track.episodes[start:index + 1].sum()) if start >= first else 0.0
    if held >= MIN_EPISODES:
        value = float(track.successes[start:index + 1].sum()) / held
        out.append({**base, 'metric': 'curriculum_success', 'value': round(value, 4), 'limit': CURRICULUM_SUCCESS,
                    'flagged': value < CURRICULUM_SUCCESS, 'margin': round(value - CURRICULUM_SUCCESS, 4),
                    'episodes': round(held, 1), 'window': [int(iterations[start]), int(iterations[index])]})
    start = index + 1 - POINT_WINDOW
    pointed = track.pointed[start:index + 1] if start >= first else np.zeros(0)
    if pointed.sum() >= MIN_EPISODES:
        played = np.flatnonzero(pointed > 0) + start
        means = track.points[played] / track.pointed[played]
        lowest, began = float(means.min()), float(means[0])
        out.append({**base, 'metric': 'curriculum_point', 'value': round(lowest, 4), 'level': round(began, 4),
                    'flagged': lowest >= began, 'margin': round(began - lowest, 4),
                    'episodes': round(float(pointed.sum()), 1),
                    'window': [int(iterations[start]), int(iterations[index])]})
    return out


def judge_families(families: dict, index: int, first: int, iterations: np.ndarray) -> list[dict]:
    """Each family's mean episodes an iteration (room and curriculum starts) over the last ``STARVED_WINDOW``
    iterations, from the burn-in's end, against the median of the run's families played by then: flagged under
    ``STARVED_SHARE`` of it (a family whose episodes stall to the step budget trains on few). None for a run of one."""
    start = index + 1 - STARVED_WINDOW
    if start < first:
        return []
    means = {family: float(found[start:index + 1].mean()) for family, found in families.items()
             if found[:index + 1].any()}
    median = float(np.median(list(means.values()))) if len(means) > 1 else 0.0
    if median <= 0:
        return []
    window = [int(iterations[start]), int(iterations[index])]
    return [{'family': family, 'room': FAMILY_WIDE, 'metric': STARVED, 'value': round(value, 1),
             'level': round(median, 1), 'limit': round(STARVED_SHARE * median, 1),
             'flagged': value < STARVED_SHARE * median, 'margin': round(value / median - STARVED_SHARE, 4),
             'episodes': round(float(families[family][start:index + 1].sum()), 1), 'window': window}
            for family, value in means.items()]


def judge(series: Series, checkpoints: Iterable[int], window: int = WINDOW, episodes: int = EPISODES,
          planned: Optional[int] = None, numbered: Iterable[int] = ()) -> dict:
    """Every checkpoint's verdict (``checkpoints``: iterations; one past the series' last is judged at its last):
    ``checkpoints`` (by iteration: ``healthy``, ``flags``, ``closest``: per metric the judged subject nearest its
    limit, ``judged``: the subjects with enough episodes, ``unjudged``: the others, ``families``), ``last_healthy``
    and the settings.  ``planned``: the iterations of a run still training (``planned_iterations``), whose first
    ``BURN_IN`` sets no level: its checkpoints are judged as its end will judge them.  ``numbered``: the iterations
    of the run's numbered checkpoints (a FROZEN flag names the last one before its streak)."""
    iterations = series.iterations
    prepared = [(subject, windows(subject, window, episodes)) for subject in series.subjects]
    first = burn_in_index(len(iterations), planned)
    rolled = rollback_windows(series)
    streaks = rollback_streaks(series)
    numbered = sorted(int(n) for n in numbered)
    result = {}
    for checkpoint in sorted(set(int(c) for c in checkpoints)):
        index = int(np.searchsorted(iterations, checkpoint, side='right')) - 1
        if index < 0:
            result[checkpoint] = {'healthy': None, 'flags': [], 'closest': {}, 'judged': 0, 'unjudged': [],
                                  'families': [], 'why': 'no metrics before it'}
            continue
        entries, judged, unjudged = [], 0, []
        for subject, found in prepared:
            if not subject.episodes[:index + 1].any():
                continue        # not played yet
            judged_here = judge_subject(subject, found, levels(found, index, first=first), index, iterations)
            if not judged_here:
                unjudged.append({'family': subject.family, 'room': subject.room,
                                 'episodes': round(float(found.episodes[index]), 1),
                                 'why': 'no level yet' if judged_here is not None else
                                 f"under {MIN_EPISODES} episodes in {MAX_WINDOW} iterations"})
                continue
            judged += 1
            entries += judged_here
        for track in series.tracks:
            judged_here = judge_track(track, index, first, iterations)
            judged += bool(judged_here)
            entries += judged_here
        entries += judge_families(series.families, index, first, iterations)
        closest = {}
        for entry in entries:
            if entry['metric'] not in closest or entry['margin'] < closest[entry['metric']]['margin']:
                closest[entry['metric']] = entry
        frozen = judge_streak(streaks, index, iterations, numbered)
        collapse = judge_rollback(rolled, index, iterations)
        flags = frozen + collapse + sorted((e for e in entries if e['flagged']), key=lambda e: e['margin'])
        result[checkpoint] = {'healthy': False if frozen or collapse else not flags if judged else None,
                              'flags': flags, 'closest': closest, 'judged': judged, 'unjudged': unjudged,
                              'families': sorted({e['family'] for e in entries}), 'at': int(iterations[index])}
        if collapse:
            result[checkpoint]['collapse'] = [e['window'] for e in collapse]
        if frozen:
            result[checkpoint]['frozen'] = [e['window'] for e in frozen]
        if not judged:
            result[checkpoint]['why'] = (f"no room has {MIN_EPISODES} episodes in its window and a level from after "
                                         f"the run's first {BURN_IN:.0%}")
    healthy = [c for c, v in result.items() if v['healthy']]
    return {'checkpoints': result, 'last_healthy': max(healthy) if healthy else None,
            'settings': settings(window, episodes)}


def rollback_windows(series: Series) -> list[tuple[int, int, float]]:
    """The windows of ``ROLLBACK_WINDOW`` consecutive iterations that logged ``ROLLBACK_KEY`` whose rolled-back share
    is above ``ROLLBACK_SHARE``: (their first and last index into ``series.iterations``, the share)."""
    if series.rollback is None:
        return []
    logged = np.flatnonzero(~np.isnan(series.rollback))
    if len(logged) < ROLLBACK_WINDOW:
        return []
    total = np.concatenate([[0.0], np.cumsum(series.rollback[logged] > 0)])
    shares = (total[ROLLBACK_WINDOW:] - total[:-ROLLBACK_WINDOW]) / ROLLBACK_WINDOW
    return [(int(logged[end - ROLLBACK_WINDOW + 1]), int(logged[end]), float(shares[end - ROLLBACK_WINDOW + 1]))
            for end in range(ROLLBACK_WINDOW - 1, len(logged)) if shares[end - ROLLBACK_WINDOW + 1] > ROLLBACK_SHARE]


def judge_rollback(found: list[tuple[int, int, float]], index: int, iterations: np.ndarray) -> list[dict]:
    """The COLLAPSE flags at ``index`` (the module docstring, "A run that never learns"): ``rollback_windows``'
    windows that end there or before, overlapping ones joined into a span (``window``: its first and last iteration;
    ``value``: the highest share of a window in it; ``windows``: how many)."""
    spans: list = []
    for start, end, share in found:
        if end > index:
            break
        if spans and start <= spans[-1][1]:
            spans[-1] = [spans[-1][0], end, max(spans[-1][2], share), spans[-1][3] + 1]
        else:
            spans.append([start, end, share, 1])
    return [{'family': '', 'room': '', 'metric': ROLLBACK, 'value': round(share, 4), 'limit': ROLLBACK_SHARE,
             'flagged': True, 'margin': round(ROLLBACK_SHARE - share, 4), 'windows': count,
             'window': [int(iterations[start]), int(iterations[end])]}
            for start, end, share, count in spans]


def rollback_streaks(series: Series) -> list[np.ndarray]:
    """The runs of ``ROLLBACK_STREAK`` or more updates in a row that were rolled back, of the iterations that logged
    ``ROLLBACK_KEY``: each the indices of its iterations into ``series.iterations``."""
    if series.rollback is None:
        return []
    logged = np.flatnonzero(~np.isnan(series.rollback))
    edges = np.diff(np.concatenate([[0], (series.rollback[logged] > 0).astype(np.int8), [0]]))
    return [logged[start:end] for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if end - start >= ROLLBACK_STREAK]


def judge_streak(found: list[np.ndarray], index: int, iterations: np.ndarray, numbered: list[int]) -> list[dict]:
    """The FROZEN flags at ``index`` (the module docstring, "A run frozen on the KL rollback"): ``rollback_streaks``'
    streaks whose ``ROLLBACK_STREAK``-th iteration is there or before (``value``: its updates rolled back by then;
    ``window``: its first iteration and its last by then; ``checkpoint``: the last of the ``numbered`` checkpoints
    before its first iteration, None without one; ``holds``: the streak runs on at ``index``)."""
    out = []
    for streak in found:
        if streak[ROLLBACK_STREAK - 1] > index:
            break
        count = int(np.searchsorted(streak, index, side='right'))
        out.append(frozen_flag(count, int(iterations[streak[0]]), int(iterations[streak[count - 1]]), numbered,
                               bool(count < len(streak) or streak[-1] == index)))
    return out


def frozen_flag(count: int, first: int, last: int, numbered: Iterable[int], holds: bool = True) -> dict:
    """A FROZEN flag: ``count`` updates in a row rolled back, iterations ``first`` to ``last`` (``judge_streak``)."""
    before = [int(n) for n in numbered if n < first]
    return {'family': '', 'room': '', 'metric': FROZEN, 'value': count, 'limit': ROLLBACK_STREAK, 'flagged': True,
            'margin': ROLLBACK_STREAK - 1 - count, 'window': [first, last],
            'checkpoint': max(before) if before else None, 'holds': holds}


def trailing_rollbacks(columns: Columns) -> tuple[int, Optional[int]]:
    """(the updates in a row rolled back at the end of the rows ``columns`` holds, of those that logged
    ``ROLLBACK_KEY``; the first of them's iteration, None without one): what ``lab.train`` asks after every
    iteration, in the rows' own order (a training logs them in order) and without building a ``Series``."""
    values = columns.columns.get(ROLLBACK_KEY)
    count, first = 0, None
    for row in range(len(values or ()) - 1, -1, -1):
        if math.isnan(values[row]):
            continue
        if values[row] <= 0:
            break
        count, first = count + 1, int(columns.iterations[row])
    return count, first


def settings(window: int = WINDOW, episodes: int = EPISODES) -> dict:
    from ..metrics import LONG_AFTER_KILL_FRAMES, LONG_AIMLESS_FRAMES, LONG_TAIL_FRAMES  # pylint: disable=C0415
    return {'schema': SCHEMA, 'window': window, 'episodes': episodes, 'min_episodes': MIN_EPISODES,
            'max_window': MAX_WINDOW, 'burn_in': BURN_IN, 'z': Z, 'success_margin': SUCCESS_MARGIN,
            'rate_margin': RATE_MARGIN, 'rise': RISE, 'rise_frames': RISE_FRAMES, 'quantile': QUANTILE,
            'long_tail_frames': LONG_TAIL_FRAMES, 'long_after_kill_frames': LONG_AFTER_KILL_FRAMES,
            'long_aimless_frames': LONG_AIMLESS_FRAMES, 'curriculum_window': CURRICULUM_WINDOW,
            'curriculum_success': CURRICULUM_SUCCESS, 'point_window': POINT_WINDOW, 'starved_window': STARVED_WINDOW,
            'starved_share': STARVED_SHARE, 'rollback_window': ROLLBACK_WINDOW, 'rollback_share': ROLLBACK_SHARE,
            'rollback_streak': ROLLBACK_STREAK}


def burn_in_index(rows: int, planned: Optional[int] = None) -> int:
    """The first index past the burn-in: ``BURN_IN`` of the run's rows, or of its ``planned`` iterations while it
    trains."""
    return math.ceil(BURN_IN * max(rows, planned or 0))


# ------------------------------------------------------------------------------------------------------ runs

def run_checkpoints(run_dir: Path, series: Optional[Series] = None) -> tuple[list[int], Optional[int]]:
    """(the iterations of a run's numbered checkpoints, its final iteration: the last one ``metrics.jsonl`` logged)."""
    numbered = sorted(int(p.name[2:]) for p in (Path(run_dir) / 'checkpoints').glob('it*')
                      if p.name[2:].isdigit() and (p / 'ckpt.pt').is_file())
    final = int(series.iterations[-1]) if series is not None and len(series.iterations) else None
    return numbered, final


def planned_iterations(run_dir) -> Optional[int]:
    """The iterations a run still training was started for (``run.json``'s ``args`` or its manifest's arguments);
    None for a run that ended (its ``train_summary.json`` written) or says nothing: its rows are its length."""
    run_dir = Path(run_dir)
    if (run_dir / 'train_summary.json').is_file() or not (run_dir / 'run.json').is_file():
        return None
    try:
        record = json.loads((run_dir / 'run.json').read_text(encoding='utf-8')) or {}
    except ValueError:
        return None
    for found in ((record.get('args') or {}).get('iterations'),
                  ((record.get('manifest') or {}).get('arguments') or {}).get('iterations')):
        if isinstance(found, int) and found > 0:
            return found
    return None


def judge_run(run_dir, window: int = WINDOW, episodes: int = EPISODES, extra: Iterable[int] = (),
              series: Optional[Series] = None) -> dict:
    """``health.json``'s content for a run: ``judge`` of its numbered checkpoints, its final one (``final``) and
    ``extra`` iterations, with ``verdict`` (the final checkpoint's: ``healthy``, ``flagged`` or ``unjudged``); a run
    still training against its planned length (``planned_iterations``).  ``series``: its metrics already read
    (``lab.watch``)."""
    run_dir = Path(run_dir)
    series = read_series(run_dir / 'metrics.jsonl') if series is None else series
    numbered, final = run_checkpoints(run_dir, series)
    if final is None:
        raise ValueError(f"{run_dir / 'metrics.jsonl'}: no iteration logged")
    planned = planned_iterations(run_dir)
    result = judge(series, [*numbered, final, *extra], window, episodes, planned, numbered)
    verdict = result['checkpoints'][final]
    state = verdict['healthy']
    return {'schema': SCHEMA, 'run': str(run_dir), 'final': final, 'numbered': numbered, 'planned': planned,
            'families': sorted({s.family for s in series.subjects}),
            'verdict': 'collapse' if run_wide(verdict) else 'unjudged' if state is None
            else 'healthy' if state else 'flagged', **result}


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


CACHE_KIND = 'lab-health'   # the store's derived values (``store.keep_derived``): an ended run's verdicts judged again


@functools.lru_cache(maxsize=1)
def source_digest() -> str:
    """The SHA-256 of this module's own source, part of ``cache_key``: any edit to the judging rules is another key,
    whether or not someone remembered to bump ``SCHEMA`` (an edit that changes no rule misses once and costs the
    judging)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def cache_key(run_dir, window: int = WINDOW, episodes: int = EPISODES) -> str:
    """The key an ended run's verdicts are kept under in the store's derived values: its folder, the SHA-256 of its
    ``metrics.jsonl``, its numbered checkpoints, the settings they are judged with (``settings``) and the judge's own
    source (``source_digest``).  A metrics file, a checkpoint, a setting or a line of this module that changed is
    another key."""
    with open(Path(run_dir) / 'metrics.jsonl', 'rb') as file:
        metrics = hashlib.file_digest(file, 'sha256').hexdigest()
    identity = {'run': str(run_dir), 'metrics_sha256': metrics, 'numbered': run_checkpoints(Path(run_dir))[0],
                'settings': settings(window, episodes), 'judge_sha256': source_digest()}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@functools.lru_cache(maxsize=64)
def _again(run_dir: str, mtime: int, window: int, episodes: int) -> tuple[dict, Optional[float]]:
    """An ended run whose ``health.json`` is of other settings (a sealed run's, read-only, from before a
    recalibration), judged from its metrics once for every process: (its ``judge_run``, when an earlier process
    judged it; None: judged now).  The verdicts are kept in the store's derived values (``store.keep_derived``, kind
    ``CACHE_KIND``, under ``cache_key``): judging ``gen7-overworld/r2`` reads 466 MB of metrics, and stage 2's
    eighteen teachers took 2.5 minutes a process (Dec 22).  A store that is missing, or cannot be read or written,
    costs the judging and nothing else."""
    del mtime       # this process's key: a metrics file written since is looked up again
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    key = kept = None
    try:
        if paths.store_exists():
            key = cache_key(run_dir, window, episodes)
            kept = store.derived(CACHE_KIND, key)
    except Exception:  # pylint: disable=broad-except
        key = kept = None
    if kept is not None:
        return {**kept['health'], 'checkpoints': {int(k): v for k, v in kept['health']['checkpoints'].items()}}, \
            kept['judged']
    judged = judge_run(run_dir, window, episodes)
    if key is not None:
        try:
            store.keep_derived(CACHE_KIND, key, {'judged': time.time(), 'health': _keyed(judged)}, source=run_dir)
        except Exception as error:  # pylint: disable=broad-except
            print(f"[health] {run_dir}: judged again, and the store did not keep it ({type(error).__name__}: "
                  f"{error})", file=sys.stderr, flush=True)
    return judged, None


def checkpoint_health(checkpoint, families: Optional[Iterable[str]] = None, window: int = WINDOW,
                      episodes: int = EPISODES) -> dict:
    """The health of the checkpoint a teacher plays from (``locate``, then ``run_health``)."""
    run_dir, iteration = locate(checkpoint)
    return {'checkpoint': str(checkpoint), **run_health(run_dir, iteration, families, window, episodes)}


def run_health(run_dir, iteration: Optional[int], families: Optional[Iterable[str]] = None, window: int = WINDOW,
               episodes: int = EPISODES) -> dict:
    """The health of ``run_dir``'s checkpoint of ``iteration`` (None: its final one): ``run``, ``iteration``,
    ``state`` (``healthy``, ``flagged`` or ``unjudged`` with ``why``), ``flags``, ``unjudged`` (the rooms without
    enough episodes or a level), ``last_healthy`` and ``last_healthy_checkpoint`` (its file), ``probes`` (the
    checkpoint's probes as text, ``probe_text``: a result, or that it was not run), and ``source``: the
    run's ``health.json`` when written with today's settings (``settings``), else its ``metrics.jsonl`` judged now
    (the probes its ``health.json`` holds are kept: they were played on the same checkpoint files, whatever the
    settings since; an ended run's verdicts of other settings are judged once and then read from the store,
    ``_again``), else none (``unjudged``).  ``families``: the keys the teacher is used for (a group teacher's other
    families' rooms do not count; a run that trained none of them under those names counts every family)."""
    run_dir = Path(run_dir)
    record = {'run': str(run_dir), 'iteration': iteration, 'families': [], 'flags': [], 'unjudged': []}
    written = health = read_health(run_dir)
    # A run still training writes health.json at each checkpoint (lab.watch): its rolling final is judged anew.
    if health is not None and health.get('settings') == settings(window, episodes) \
            and (iteration in health['checkpoints'] if iteration is not None
                 else health.get('planned') is None or (run_dir / 'train_summary.json').is_file()):
        source = HEALTH_NAME
    elif (run_dir / 'metrics.jsonl').is_file():
        stale = written is not None and written.get('settings') != settings(window, episodes)
        mtime, kept = (run_dir / 'metrics.jsonl').stat().st_mtime_ns, None
        try:
            health = None
            if stale and (run_dir / 'train_summary.json').is_file():
                health, kept = _again(str(run_dir), mtime, window, episodes)
            if health is None or (iteration is not None and iteration not in health['checkpoints']):
                health, kept = _judged(str(run_dir), mtime, window, episodes, iteration), None
        except (ValueError, KeyError) as error:
            return {**record, 'state': 'unjudged', 'source': None, 'why': f"its metrics.jsonl: {error}"}
        source = 'metrics.jsonl'
        if stale:
            when = '' if kept is None else time.strftime('; judged %b %d %H:%M, kept by the store',
                                                         time.localtime(kept))
            source += f" ({HEALTH_NAME} of other settings{when})"
        if written is not None and written.get('probes'):
            health = {**health, 'probes': written['probes']}
    else:
        return {**record, 'state': 'unjudged', 'source': None,
                'why': f"no {HEALTH_NAME} or metrics.jsonl in {run_dir} (no training metrics to judge)"}
    iteration = health['final'] if iteration is None else iteration
    wanted = set(families or ()) & set(health.get('families') or ())
    found = states(health, wanted)
    state, flags = found[iteration]
    verdict = health['checkpoints'][iteration]
    healthy = [it for it, (state_, _) in found.items() if state_ == 'healthy']
    last = max(healthy) if healthy else None
    out = {**record, 'iteration': iteration, 'state': state, 'flags': [flag_text(f) for f in flags],
           'unjudged': [f"{u['family']} {u['room']}".strip() for u in verdict.get('unjudged', [])
                        if not wanted or u['family'] in wanted],
           'families': sorted(wanted), 'last_healthy': last,
           'last_healthy_checkpoint': None if last is None else str(checkpoint_file(run_dir, last, health['final'])),
           'source': source,
           'probes': [probe_text(p) for p in checkpoint_probes(health, iteration,
                                                               wanted or set(health.get('families') or ()))]}
    if state == 'unjudged':
        out['why'] = verdict.get('why') or "none of the teacher's families had a room to judge"
    return out


def checkpoint_file(run_dir: Path, iteration: int, final: int) -> Path:
    """The file of a run's checkpoint of ``iteration``: its final ``ckpt.pt`` or a numbered one (what ``--teacher
    KEY=CKPT``, ``--load`` and ``r36_merge_record --teacher`` take; ``eval-batch`` takes ``FAMILY/RUN@itN``)."""
    return run_dir / 'ckpt.pt' if iteration == final else run_dir / 'checkpoints' / f'it{iteration:06d}' / 'ckpt.pt'


def states(health: dict, families: Optional[Iterable[str]] = None) -> dict:
    """Each judged checkpoint's (state, flags) for ``families`` alone (none: every family): ``healthy``, ``flagged``
    or ``unjudged`` (none of those families had a room to judge).  A COLLAPSE or FROZEN (``losses/kl_rollback``: the
    run's, every family's) flags the checkpoint whatever the families."""
    wanted = set(families or ())
    found = {}
    for iteration, verdict in health['checkpoints'].items():
        flags = [f for f in verdict['flags'] if not wanted or f['family'] in wanted or f['metric'] in RUN_WIDE]
        judged = [f for f in verdict.get('families', []) if not wanted or f in wanted]
        if run_wide(verdict):
            found[iteration] = ('flagged', flags)
        elif verdict['healthy'] is None or not judged:
            found[iteration] = ('unjudged', flags)
        else:
            found[iteration] = ('flagged' if flags else 'healthy', flags)
    return found


def run_wide(verdict: dict) -> bool:
    """A checkpoint's verdict holds a flag of the run, not of a room (``RUN_WIDE``: the rollback COLLAPSE, FROZEN)."""
    return bool(verdict.get('collapse') or verdict.get('frozen'))


def check_allowed(allowed: Iterable[str], names: Iterable[str]):
    """``--allow-unhealthy-teacher`` names only teachers the consumer uses (``Unhealthy`` otherwise: a typo would
    let nothing through and say nothing)."""
    names = set(names)
    unknown = sorted(set(allowed) - names)
    if unknown:
        raise Unhealthy(f"--allow-unhealthy-teacher {', '.join(unknown)}: no teacher of that name "
                        f"({', '.join(sorted(names)) or 'none used'})")


def check_teachers(teachers: dict, allowed: Iterable[str] = (), what: str = '--teacher',
                   families: Optional[dict] = None, refuse_unjudged: bool = False,
                   refuse_flagged: bool = True) -> dict:
    """Each teacher's ``checkpoint_health`` (``teachers``: name -> checkpoint; ``families``: name -> the keys it is
    used for, default the name itself, a policy key), with ``allowed`` (the name is in ``allowed``: its consumer's
    ``--allow-unhealthy-teacher``); prints a line a teacher (``teacher_line``) and raises ``Unhealthy`` naming every
    flagged teacher not allowed (and, ``refuse_unjudged``, every unjudged one; ``refuse_flagged`` False: none, a
    report), its flags and its last healthy checkpoint.  The records go into the consumer's record (``run.json``,
    ``meta.json``, ...)."""
    allowed = set(allowed)
    records = {}
    for name, checkpoint in teachers.items():
        keys = (families or {}).get(name, [name])
        records[name] = {**checkpoint_health(checkpoint, keys), 'allowed': name in allowed}
    tell(records, what)
    if refuse_flagged:
        refuse(records, what, refuse_unjudged)
    return records


def check_cache(cache, keys: Optional[Iterable[str]] = None, allowed: Iterable[str] = (), what: str = '--rehearse',
                sources: Optional[Iterable[str]] = None, refuse_unjudged: bool = False) -> dict:
    """The health of the teachers whose labels a distillation cache holds for ``keys`` (default every key) and
    ``sources`` (default every one), each recorded source judged for its key: the run and iteration its recording
    recorded (``cache.json`` ``recorded`` ``teacher_health``: the checkpoint that labelled the rows), else, for a
    cache from before that, its ``teacher`` as named then (a store run, a run dir or a checkpoint;
    ``train.resolve_warm_start``: today's resolution of the name).  A teacher the cache does not name, or that no
    longer resolves, is unjudged.  A key in ``allowed`` lets a flagged (or refused unjudged) teacher in; prints and
    refuses as ``check_teachers``."""
    from ..inputs import MissingInput  # pylint: disable=import-outside-toplevel
    from ..train import resolve_warm_start  # pylint: disable=import-outside-toplevel
    meta = json.loads((Path(cache) / 'cache.json').read_text(encoding='utf-8'))
    keys = set(meta.get('keys') or []) if keys is None else set(keys)
    named: dict = defaultdict(dict)
    for entry in meta.get('recorded') or []:
        if entry.get('key') in keys and (sources is None or entry.get('source') in sources):
            recorded = entry.get('teacher_health') or {}
            if recorded.get('run') and recorded.get('iteration') is not None:
                label = f"{recorded['run']}@it{recorded['iteration']}"
                named[entry['key']][label] = ('recorded', recorded['run'], int(recorded['iteration']))
            elif entry.get('teacher'):
                named[entry['key']][str(entry['teacher'])] = ('named', str(entry['teacher']), None)
            else:
                named[entry['key']][None] = ('none', None, None)
    allowed = set(allowed)
    records = {}
    for key in sorted(keys):
        found = []
        for label, (kind, where, iteration) in sorted((named.get(key) or {None: ('none', None, None)}).items(),
                                                      key=lambda item: str(item[0])):
            base = {'teacher': label, 'allowed': key in allowed, 'flags': [], 'unjudged': []}
            if kind == 'none':
                found.append({**base, 'state': 'unjudged', 'run': None, 'iteration': None, 'source': None,
                              'why': f"{cache}'s cache.json names no teacher of {key}"})
            elif kind == 'recorded':
                found.append({**base, **run_health(where, iteration, [key]), 'teacher': label})
            else:
                try:
                    checkpoint = resolve_warm_start(where, None)
                except MissingInput as error:
                    found.append({**base, 'state': 'unjudged', 'run': None, 'iteration': None, 'source': None,
                                  'why': str(error)})
                    continue
                found.append({**base, **checkpoint_health(checkpoint, [key]), 'teacher': label})
        worst = [r for r in found if r['state'] == 'flagged'] or [r for r in found if r['state'] == 'unjudged']
        records[key] = {**(worst or found)[0], 'teachers': found} if len(found) > 1 else found[0]
    tell(records, what)
    refuse(records, what, refuse_unjudged)
    return records


def teacher_line(name: str, record: dict) -> str:
    """One teacher's health in a line: ``ganon@d3first: flagged at it733 of <run> (health.json): <first flag>; last
    healthy <file>``, ``zol@d3first: unjudged (<why>)``, with the rooms left unjudged, the override and the
    checkpoint's probes (``probe_text``)."""
    where = (f" at it{record['iteration']} of {record['run']}" if record.get('iteration') is not None
             else f" ({record['run']})" if record.get('run') else '')
    text = f"{name}: {record['state']}{' (allowed)' if record.get('allowed') else ''}{where}"
    if record.get('source'):
        text += f" [{record['source']}]"
    if record.get('why'):
        text += f": {record['why']}"
    if record.get('flags'):
        text += f": {record['flags'][0]}" + (f" (+{len(record['flags']) - 1} more)" if len(record['flags']) > 1 else '')
    if record['state'] != 'healthy' and record.get('last_healthy_checkpoint'):
        text += f"; last healthy: it{record['last_healthy']} ({record['last_healthy_checkpoint']})"
    if record.get('unjudged'):
        shown = ', '.join(record['unjudged'][:4]) + (', ...' if len(record['unjudged']) > 4 else '')
        text += f"; {len(record['unjudged'])} room(s) not judged: {shown}"
    for probe in record.get('probes') or ():
        text += f"; {probe}"
    return text


def tell(records: dict, what: str):
    """Prints every teacher's ``teacher_line``."""
    for name, record in records.items():
        print(f"[health] {what}: teacher {teacher_line(name, record)}", flush=True)


def refuse(records: dict, what: str, refuse_unjudged: bool = False):
    """``Unhealthy`` naming every flagged record (and with ``refuse_unjudged`` every unjudged one) not allowed: its
    run and iteration, its first flags or why it is unjudged, and its last healthy checkpoint's file."""
    refused = [name for name, record in records.items() if not record['allowed'] and (
        record['state'] == 'flagged' or (refuse_unjudged and record['state'] == 'unjudged'))]
    if not refused:
        return
    lines = [teacher_line(name, records[name]) for name in refused]
    raise Unhealthy(f"{what}: a teacher's checkpoint was taken after a collapse"
                    + (", or its health cannot be judged" if refuse_unjudged else '')
                    + " (triforce.lab.health): use its last healthy checkpoint (the file named; eval-batch: "
                      f"FAMILY/RUN@itN), or pass --allow-unhealthy-teacher {' '.join(refused)} (recorded with the "
                      "run)\n  " + '\n  '.join(lines))


# ----------------------------------------------------------------------------------------------------- probes
#
# A situation the training metrics never show, played on the checkpoint (2.0.3.0; the owner, Dec 4, decisions
# "2.0.3.0's change document": "the Aquamentus teacher's health includes Boss71's 1-heart probe
# (`~/zelda/2.0.3.0-one-heart.md`); low-heart starts only if it hides"). Reported beside the measures and judged
# (``hides``), but no flag: a hiding teacher is what decides the low-heart starts, not a late collapse an earlier
# checkpoint undoes (2.0.2.0's network and its Aquamentus teacher both hid there: what the training taught).

HIDE_SHARE = 0.25       # a probe hides when more of its episodes than this end neither won nor dead
PROBE_DEATH = 'death'   # the ending of a death (``env::end_conditions::DEATH``): a lost fight, not a hide


@dataclass(frozen=True)
class Probe:
    """``episodes`` episodes of the policy ``key``'s task from the seed state ``state`` alone, every reset at
    ``hearts`` hearts (``hp`` a fraction of the state's ``containers``) and ``bombs`` bombs, no other hearts or bombs
    draw, to the chain's cap of ``max_steps`` decisions (no ``no_damage_steps``), in the project's act mode.  An
    episode that ends neither won nor dead hides (the room's door back, a stall to the cap, standing still); the
    checkpoint hides there when more than ``HIDE_SHARE`` of them do.  ``measured``: what the probe repeats."""
    key: str
    name: str
    state: str
    hearts: float
    containers: int
    bombs: int
    measured: str
    episodes: int = 100
    max_steps: int = 2000


PROBES = (
    # Boss71 (`~/zelda/2.0.3.0-one-heart.md` §2 and the arrivals table): at 7x2a with 1 heart or less and no usable bomb
    # Link goes back W through the door or paces in the NW corner; the walked seed state at 1 heart with 0 bombs won
    # 0 of 100 for 2.0.2.0's network (gen2-one/a4-dig-s2), 95 of 100 with 6 bombs. 7x2a has 9 heart containers.
    Probe('boss-aquamentus@d3first', '7x2a at 1 heart, no bomb', 'd3first_7_2aw_0', hearts=1.0, containers=9, bombs=0,
          measured="Boss71: 2.0.2.0's network won 0 of 100 (with 6 bombs 95)"),
)


def probes_for(families: Iterable[str]) -> list[Probe]:
    """The probes of the policy keys ``families`` (a run's families, or the keys a teacher is used for)."""
    wanted = set(families)
    return [probe for probe in PROBES if probe.key in wanted]


def probe_config(probe: Probe):
    """The ``SpecialistConfig`` a probe plays: ``probe.key``'s task (``lab.collect.task_yaml``) on ``probe.state``
    alone, its hearts and bombs fixed (``hp`` and ``bombs`` single values at every reset; no ``full_hp``, no fitted
    table, no ``room_bombs``, no ``room_low_hearts``), ``max_steps`` the probe's and no ``no_damage_steps``."""
    from ..specialist import load_specialist    # pylint: disable=import-outside-toplevel
    from .collect import task_yaml              # pylint: disable=import-outside-toplevel
    config = load_specialist(task_yaml(probe.key))
    share = probe.hearts / probe.containers
    spec = {**config.to_dict()['ram_randomization'], 'hp': [share, share], 'full_hp': None, 'chain_hp': None,
            'chain_bombs': None, 'bombs': [probe.bombs, probe.bombs], 'bombs_share': 1.0, 'room_bombs': {},
            'room_bombs_share': None, 'room_bomb_counts': {}, 'room_low_hearts': {}, 'reasons': {}}
    return config.replace(start_states=[probe.state], ram_randomization=spec, max_steps=probe.max_steps,
                          no_damage_steps=None)


def judge_probe(probe: Probe, records: list[dict], iteration: int, checkpoint) -> dict:
    """A probe's result from its episodes' records (``triforce.evaluate``'s: ``success``, ``ending``): the episodes
    won, died and hidden, the endings, and ``hides``."""
    won = sum(1 for r in records if r['success'])
    died = sum(1 for r in records if not r['success'] and r['ending'] == PROBE_DEATH)
    hid = len(records) - won - died
    endings: dict = defaultdict(int)
    for r in records:
        if not r['success']:
            endings[r['ending']] += 1
    return {'key': probe.key, 'name': probe.name, 'state': probe.state, 'hearts': probe.hearts, 'bombs': probe.bombs,
            'iteration': iteration, 'checkpoint': str(checkpoint), 'episodes': len(records), 'won': won,
            'died': died, 'hid': hid, 'endings': dict(sorted(endings.items())), 'limit': HIDE_SHARE,
            'hides': hid > HIDE_SHARE * len(records), 'measured': probe.measured}


def run_probe(probe: Probe, checkpoint, iteration: int, parallel: int = 8, states_dir=None, seed: int = 0) -> dict:
    """Plays ``probe`` on ``checkpoint`` (``triforce.evaluate.evaluate_specialist``, the project's act mode) and
    judges it (``judge_probe``)."""
    from .. import registry                              # pylint: disable=import-outside-toplevel
    from ..evaluate import evaluate_specialist           # pylint: disable=import-outside-toplevel
    result = evaluate_specialist(probe_config(probe), checkpoint, episodes_per_state=probe.episodes,
                                 parallel=parallel, seed=seed, act=registry.DEFAULT_ACT, states_dir=states_dir)
    return judge_probe(probe, result['records'], iteration, checkpoint)


def probe_run(run_dir, health: dict, parallel: int = 8, states_dir=None, log=print) -> dict:
    """``health`` (``judge_run``'s) with ``probes``: every probe of the run's families played on its final checkpoint
    and, when another, its last healthy one (the checkpoint a teacher would then be taken from).  A probe that
    cannot be played is logged and left out (its line then says it was not run)."""
    run_dir = Path(run_dir)
    iterations = sorted({health['final'], *([health['last_healthy']] if health['last_healthy'] is not None else [])})
    found = []
    for probe in probes_for(health.get('families') or ()):
        for iteration in iterations:
            checkpoint = checkpoint_file(run_dir, iteration, health['final'])
            try:
                found.append(run_probe(probe, checkpoint, iteration, parallel, states_dir))
            except Exception as error:  # pylint: disable=broad-except
                log(f"[health] probe {probe.key} {probe.name} at it{iteration}: not run ({type(error).__name__}: "
                    f"{error})")
                continue
            log(f"[health] {probe_text(found[-1])}")
    return {**health, 'probes': found}


def checkpoint_probes(health: dict, iteration: int, families: Iterable[str]) -> list[dict]:
    """The probes of ``families`` at a checkpoint: each its result in ``health`` (``probe_run``'s), else
    ``{'key', 'name', 'iteration', 'run': False}``."""
    results = {(p['key'], p['name']): p for p in health.get('probes') or () if p['iteration'] == iteration}
    return [results.get((probe.key, probe.name),
                        {'key': probe.key, 'name': probe.name, 'iteration': iteration, 'run': False})
            for probe in probes_for(families)]


def probe_text(result: dict) -> str:
    """A probe in a line: ``probe boss-aquamentus@d3first 7x2a at 1 heart, no bomb: HIDES 97 of 100 (won 0, died 3;
    exit-wrong 61, max-steps 36) > 0.25 at it733``, ``...: fights ...``, or ``...: not run (python -m
    triforce.lab.health RUN --probe)``."""
    head = f"probe {result['key']} {result['name']}"
    if result.get('run') is False:
        return f"{head}: not run at it{result['iteration']} (python -m triforce.lab.health RUN --probe)"
    endings = ', '.join(f"{name} {count}" for name, count in result['endings'].items())
    verdict = 'HIDES' if result['hides'] else 'fights'
    sign = '>' if result['hides'] else '<='
    return (f"{head}: {verdict} {result['hid']} of {result['episodes']} (won {result['won']}, died "
            f"{result['died']}{'; ' + endings if endings else ''}) {sign} {result['limit']:g} at "
            f"it{result['iteration']}")


# ----------------------------------------------------------------------------------------------------- report

def flag_text(entry: dict) -> str:
    """One judged metric as text: ``ganon@d3first 9:0x42 success 0.43 (upper 0.55) < 0.75, 102 episodes it723-733``,
    ``... long_tail 0.42 (lower 0.31) > 0.25 of 96, ...``, ``... tail 1098 > 640 frames, ...``, ``ow-start@d3first
    0:0x2f:cave/S curriculum_success 0.00 < 0.05, 273 curriculum episodes it1732-1831``, ``... curriculum_point 0.89
    never below 0.89, ...``, ``ow-start@d3first starved: 5.6 episodes an iteration < 17.0 (0.15 of the families'
    median 113.2), it1732-1831``, ``FROZEN (KL rollback): 87 updates in a row rolled back, it514-600 (10 or more):
    the weights are it513's; last checkpoint before it: it500``."""
    where = f"{entry['family']} {entry['room']}".strip()
    if entry['metric'] == ROLLBACK:
        return (f"COLLAPSE (never learning): {ROLLBACK_KEY} {entry['value']:.2f} > {entry['limit']:g} of "
                f"{ROLLBACK_WINDOW} consecutive iterations, it{entry['window'][0]}-{entry['window'][1]}")
    if entry['metric'] == FROZEN:
        first, last = entry['window']
        saved = ('no numbered checkpoint before it' if entry['checkpoint'] is None
                 else f"last checkpoint before it: it{entry['checkpoint']}")
        return (f"FROZEN (KL rollback): {entry['value']} updates in a row rolled back, it{first}-{last} "
                f"({entry['limit']} or more): the weights are it{first - 1}'s; {saved}")
    if entry['metric'] == STARVED:
        sign = '<' if entry['flagged'] else '>='
        return (f"{entry['family']} starved: {entry['value']:.1f} episodes an iteration {sign} {entry['limit']:.1f} "
                f"({STARVED_SHARE:g} of the families' median {entry['level']:.1f}), "
                f"it{entry['window'][0]}-{entry['window'][1]}")
    if entry['metric'] in CURRICULUM:
        span = f"{entry['episodes']:.0f} curriculum episodes it{entry['window'][0]}-{entry['window'][1]}"
        if entry['metric'] == 'curriculum_success':
            sign = '<' if entry['flagged'] else '>='
            return f"{where} curriculum_success {entry['value']:.2f} {sign} {entry['limit']:.2f}, {span}"
        moved = 'never below' if entry['flagged'] else 'moved from'
        return f"{where} curriculum_point {entry['value']:.2f} {moved} {entry['level']:.2f}, {span}"
    span = f"{entry['episodes']:.0f} episodes it{entry['window'][0]}-{entry['window'][1]}"
    if entry['metric'] in FALLS:
        sign = '<' if entry['flagged'] else '>='
        return (f"{where} {entry['metric']} {entry['value']:.2f} (upper {entry['bound']:.2f}) {sign} "
                f"{entry['limit']:.2f}, {span}")
    if entry['metric'] in RISES:
        sign = '>' if entry['flagged'] else '<='
        return (f"{where} {entry['metric']} {entry['value']:.2f} (lower {entry['bound']:.2f}) {sign} "
                f"{entry['limit']:.2f} of {entry['n']:.0f}, {span}")
    sign = '>' if entry['flagged'] else '<='
    return f"{where} {entry['metric']} {entry['value']:.0f} {sign} {entry['limit']:.0f} frames, {span}"


def report(health: dict) -> str:
    """The checkpoint table: verdict, then per metric the subject nearest its limit or the flags, the rooms not
    judged and the checkpoint's probes (the final one's also when not run)."""
    lines = [f"{health['run']}: final it{health['final']} {health['verdict']}; last healthy checkpoint: "
             + ('none' if health['last_healthy'] is None else f"it{health['last_healthy']}")]
    for iteration, verdict in sorted(health['checkpoints'].items()):
        state = ('COLLAPSE' if verdict.get('collapse') else 'FROZEN' if verdict.get('frozen')
                 else 'unjudged' if verdict['healthy'] is None else 'healthy' if verdict['healthy'] else 'FLAGGED')
        mark = ' (final)' if iteration == health['final'] else ''
        lines.append(f"  it{iteration}{mark}: {state}" + (f" ({verdict['why']})" if verdict.get('why') else ''))
        shown = verdict['flags'][:4] if verdict['flags'] else list(verdict['closest'].values())
        for entry in shown:
            lines.append(f"      {flag_text(entry)}")
        if len(verdict['flags']) > 4:
            lines.append(f"      ... {len(verdict['flags']) - 4} more")
        unjudged = verdict.get('unjudged') or []
        if unjudged:
            names = ', '.join(f"{u['family']} {u['room']} ({u['why']})".strip() for u in unjudged[:6])
            lines.append(f"      not judged ({len(unjudged)}): {names}" + (', ...' if len(unjudged) > 6 else ''))
        for result in checkpoint_probes(health, iteration, health.get('families') or ()):
            if result.get('run') is not False or iteration == health['final']:
                lines.append(f"      {probe_text(result)}")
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
    parser.add_argument('--probe', action='store_true',
                        help="play the probes of the run's families (PROBES: Aquamentus at 7x2a with 1 heart and no "
                             "bomb) on its final and last healthy checkpoints (a queue job)")
    parser.add_argument('--parallel', type=int, default=8, help="the probes' envs")
    args = parser.parse_args(argv)
    run_dir, _ = locate(resolve_run(args.run))
    health = judge_run(run_dir, args.window, args.episodes, extra=args.at)
    if args.probe:
        from ..jobs import require_job  # pylint: disable=import-outside-toplevel
        require_job()
        health = probe_run(run_dir, health, args.parallel, log=lambda text: print(text, file=sys.stderr))
    elif (written := read_health(run_dir)) is not None and written.get('probes'):
        health['probes'] = written['probes']        # played on the same checkpoint files: kept
    if args.write:
        print(f"wrote {write_health(run_dir, health)}", file=sys.stderr)
    print(json.dumps(_keyed(health), indent=1) if args.json else report(health))
    return 0 if health['verdict'] not in ('flagged', 'collapse') else 1


if __name__ == '__main__':
    sys.exit(main())
