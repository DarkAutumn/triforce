"""The numbers a teacher is judged on and how sure each is (docs/lab.md "Judging a teacher").

**Every episode counts, and an arrival is the unit of chance.**  A read plays each arrival state N times; the N runs of
one arrival share its hearts, bombs and room, so they are not N independent trials (an arrival on half a heart dies in
all three).  Every figure here is taken over all the episodes and its standard error over the arrivals (clusters):
a share or a mean by the ratio estimator over arrival totals (``ratio``), a frame quantile by a bootstrap that draws
arrivals (``quantile``).  A difference of two sides that played the same arrivals is paired by arrival
(``ratio_diff``, ``quantile_diff``: the arrivals' own spread cancels); otherwise the two errors add.

**Frames.**  ``pct`` is the quantile the generation's tables have always used (linear between the two nearest
ranks): a median of an even count can end on a half frame, a p90 on a tenth.  A total is the exact sum of the doors'
unrounded figures, and ``frames`` prints a door to that half or tenth, so a table's column adds up to its total (the
lead, Dec 22: a row once quoted 7,689 for doors that sum to 7,687)."""

import math
import zlib
from collections import defaultdict
from typing import Callable, Iterable, Optional

import numpy as np

BOOTSTRAP = 200             # draws of arrivals for a frame quantile's standard error
CLEAR = 2.0                 # standard errors of a difference before it is called clear (P11: "two standard errors")


def pct(values: Iterable[float], q: float) -> Optional[float]:
    """The ``q`` quantile, linear between the nearest ranks; None of nothing."""
    values = sorted(values)
    if not values:
        return None
    at = (len(values) - 1) * q
    low, high = int(at), min(int(at) + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (at - low)


def frames(value: Optional[float]) -> str:
    """Frames as a table prints them: whole where they are whole, else to the tenth (a median's half frame), so the
    doors of a column add up to its total."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '-'
    value = round(float(value), 1)
    return f"{value:,.0f}" if value == int(value) else f"{value:,.1f}"


def signed(value: Optional[float]) -> str:
    """A difference in frames, signed, to the tenth where it is not whole."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '-'
    value = round(float(value), 1)
    return f"{value:+,.0f}" if value == int(value) else f"{value:+,.1f}"


def clusters(rows: list, top: Callable, bottom: Callable = lambda row: 1.0) -> dict:
    """{state: [sum of top, sum of bottom]} over ``rows``."""
    found = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        cell = found[row['state']]
        cell[0] += top(row)
        cell[1] += bottom(row)
    return found


def _ratio(found: dict) -> tuple[float, float, dict]:
    """(sum of tops / sum of bottoms, its standard error over the clusters, each cluster's share of the error)."""
    total = sum(b for _, b in found.values())
    if total <= 0:
        return math.nan, math.inf, {}
    value = sum(t for t, _ in found.values()) / total
    parts = {state: (t - value * b) / total for state, (t, b) in found.items()}
    count = len(parts)
    if count < 2:
        return value, math.inf, parts
    return value, math.sqrt(count / (count - 1) * sum(p * p for p in parts.values())), parts


def ratio(rows: list, top: Callable, bottom: Callable = lambda row: 1.0) -> tuple[float, float]:
    """(sum of ``top`` / sum of ``bottom`` over the rows, its standard error over the arrivals).  A share of the
    episodes: ``ratio(rows, lambda r: r['success'])``; a share of sums (drops taken of dropped): give ``bottom``."""
    value, error, _ = _ratio(clusters(rows, top, bottom))
    return value, error


def same_arrivals(a: list, b: list) -> bool:
    """Whether two sides played the same arrival states (then their differences are paired by arrival)."""
    states = {row['state'] for row in a}
    return bool(states) and states == {row['state'] for row in b}


def ratio_diff(a: list, b: list, top: Callable, bottom: Callable = lambda row: 1.0) -> dict:
    """``a`` minus ``b``: {'a', 'b', 'diff', 'se', 'z', 'paired'}.  Paired by arrival when both played the same
    states (each arrival's two parts of the error subtract), else the two errors add."""
    (x, sx, px), (y, sy, py) = _ratio(clusters(a, top, bottom)), _ratio(clusters(b, top, bottom))
    paired = same_arrivals(a, b)
    if paired and len(px) > 1:
        count = len(px)
        error = math.sqrt(count / (count - 1) * sum((px[s] - py[s]) ** 2 for s in px))
    else:
        error = math.hypot(sx, sy)
    return _difference(x, y, error, paired)


def _difference(x: float, y: float, error: float, paired: bool) -> dict:
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (x, y)):
        return {'a': x, 'b': y, 'diff': None, 'se': None, 'z': None, 'paired': paired}
    diff = x - y
    if error > 0 and math.isfinite(error):
        z = diff / error
    else:
        z = 0.0 if diff == 0 or not math.isfinite(error) else math.copysign(math.inf, diff)
    return {'a': x, 'b': y, 'diff': diff, 'se': error if math.isfinite(error) else None, 'z': z, 'paired': paired}


class _Frames:
    """One side's winning frames at a door, by arrival, ready for the bootstrap's draws."""

    def __init__(self, rows: list, states: list):
        index = {state: i for i, state in enumerate(states)}
        won = [(row['frames'], index[row['state']]) for row in rows if row['success']]
        won.sort()
        self.values = np.array([f for f, _ in won], dtype=float)
        self.owner = np.array([s for _, s in won], dtype=int)

    def draws(self, counts: np.ndarray, q: float) -> np.ndarray:
        """The ``q`` quantile under each row of ``counts`` (how often each arrival was drawn); NaN where no drawn
        arrival won."""
        if not len(self.values):
            return np.full(len(counts), math.nan)
        weights = counts[:, self.owner].astype(float)
        running = weights.cumsum(axis=1)
        total = running[:, -1]
        at = (running >= (q * total)[:, None]).argmax(axis=1)
        return np.where(total > 0, self.values[at], math.nan)


def _draws(states: list, key: str) -> np.ndarray:
    """``BOOTSTRAP`` draws of ``len(states)`` arrivals with replacement, as counts; the same for the same ``key``."""
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return rng.multinomial(len(states), np.full(len(states), 1.0 / len(states)), size=BOOTSTRAP)


def _spread(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    return float(values.std(ddof=1)) if len(values) > 1 else math.inf


def quantile(rows: list, q: float, key: str = '') -> tuple[Optional[float], float]:
    """(the ``q`` quantile of the winning runs' frames, its standard error by a bootstrap over the arrivals)."""
    value = pct([row['frames'] for row in rows if row['success']], q)
    states = sorted({row['state'] for row in rows})
    if value is None or len(states) < 2:
        return value, math.inf
    return value, _spread(_Frames(rows, states).draws(_draws(states, key), q))


def quantile_diff(a: list, b: list, q: float, key: str = '') -> dict:
    """``a``'s quantile minus ``b``'s, as ``ratio_diff``: paired sides share each draw of arrivals."""
    x, y = (pct([row['frames'] for row in rows if row['success']], q) for rows in (a, b))
    paired = same_arrivals(a, b)
    if x is None or y is None:
        return _difference(x if x is not None else math.nan, y if y is not None else math.nan, math.inf, paired)
    if paired:
        states = sorted({row['state'] for row in a})
        if len(states) < 2:
            return _difference(x, y, math.inf, paired)
        counts = _draws(states, key)
        error = _spread(_Frames(a, states).draws(counts, q) - _Frames(b, states).draws(counts, q))
    else:
        error = math.hypot(quantile(a, q, key + ':a')[1], quantile(b, q, key + ':b')[1])
    return _difference(x, y, error, paired)


def add(parts: Iterable[dict]) -> dict:
    """The sum of independent differences (the doors of a table: other arrivals each): the differences add, the
    errors add in quadrature.  A part without a figure (a side that never won at a door) is left out and counted in
    ``missing``."""
    parts = list(parts)
    held = [p for p in parts if p.get('diff') is not None]
    error = math.sqrt(sum((p['se'] or 0.0) ** 2 for p in held))
    out = _difference(sum(p['a'] for p in held), sum(p['b'] for p in held), error if held else math.inf,
                      bool(held) and all(p['paired'] for p in held))
    out['missing'] = len(parts) - len(held)
    return out


def clear(found: dict, floor: float = 0.0) -> int:
    """+1 / -1 when a difference is clear (at least ``CLEAR`` standard errors and more than ``floor``), else 0."""
    if found.get('diff') is None or found.get('z') is None:
        return 0
    if abs(found['diff']) <= floor or abs(found['z']) < CLEAR:
        return 0
    return 1 if found['diff'] > 0 else -1
