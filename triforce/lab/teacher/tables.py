"""A teacher's table by door against named references, and the order a judgement goes in (docs/lab.md "Judging a
teacher").

**The table** (``table``, ``markdown``): for each door (route step) the candidate's runs, wins, deaths, p50 and p90
of the winning runs' frames and hits a visit, the same for each reference (another run, the previous generation's
teacher, the games' own visits from the same arrivals), and the candidate's difference from each with its standard
error (``stats``: paired by arrival where both played the same arrivals).  Wins are printed as counts, never as a rate
alone (2.0.6.0's darknut row quoted 14,373 wins of 14,400 from door rates rounded to a tenth: the records hold
14,372).  A total is the exact sum of its doors.

**Which code.**  The head names, for every column, the run, its checkpoint's SHA-1, the code that played it and its
seeds.  Each side of 2.0.6.0's tables played its own generation's code, so the engine's faster Ganon opening read as
the teacher's gain (the lead, Dec 22).  Where the candidate and a reference ran different code, every door whose time
differs clearly either way carries ``CODE?``: the gap is the teacher's or the code's, and the table cannot say which
(``engine_changes`` lists the engine's files that differ when git has both commits; none: no flag).

**The flags** of a door, against each reference: ``WINS`` (the candidate wins less, by ``stats.CLEAR`` standard
errors), ``SLOW`` (its p50 or p90 is higher by as much and by more than ``JITTER`` frames, a door's scroll jitter),
``CODE?``.

**The order** (``judge``, ``rank``; the owner, Nov 23, and the lead's correction of Dec 22: a rule on deaths alone
left out speed): wins and deaths first; where they are within noise, time (the doors' p50 summed, then p90); then
weapon bombs wasted, hits a visit and drops taken.  A later measure never redeems a clearly worse earlier one.  The
bombs wasted are a habit that drifts from checkpoint to checkpoint by more than one read's error (SpoilWhy, Dec 22:
one run's late checkpoints read 12.8%, 22.5% and 21.2%), so they decide only where the caller gives that spread
(``reads.habit``) and the difference is beyond twice it."""

import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from . import stats
from .records import Read, door_label, known_doors

JITTER = 8.0                # frames a door's time moves by scroll alone: no time flag or verdict under it
ENGINE_PATHS = ('crates', 'triforce/routes.yaml')
ORDER = "wins and deaths, then time (p50 summed, then p90), then weapon bombs wasted, hits a visit and drops taken"

won = lambda row: 1.0 if row['success'] else 0.0            # noqa: E731
died = lambda row: 1.0 if row['ending'] == 'death' else 0.0  # noqa: E731
hits = lambda row: float(row.get('hits') or 0)              # noqa: E731


def by_door(rows: list) -> dict:
    found = defaultdict(list)
    for row in rows:
        found[row['door']].append(row)
    return found


def cell(rows: list, key: str = '') -> dict:
    """One column's numbers at a door (or over any rows of one door)."""
    rate, rate_se = stats.ratio(rows, won)
    p50, p50_se = stats.quantile(rows, 0.5, key)
    p90, p90_se = stats.quantile(rows, 0.9, key)
    mean_hits, hits_se = stats.ratio(rows, hits)
    endings = Counter(row['ending'] for row in rows if not row['success'])
    return {'runs': len(rows), 'arrivals': len({row['state'] for row in rows}),
            'won': sum(row['success'] for row in rows), 'deaths': endings.get('death', 0),
            'rate': rate, 'rate_se': _finite(rate_se), 'p50': p50, 'p50_se': _finite(p50_se), 'p90': p90,
            'p90_se': _finite(p90_se), 'hits': mean_hits, 'hits_se': _finite(hits_se), 'endings': dict(endings)}


def _finite(value: float) -> Optional[float]:
    return value if value is not None and math.isfinite(value) else None


def differences(a: list, b: list, key: str = '') -> dict:
    """The candidate's rows minus a reference's at one door: wins, deaths, p50, p90, hits (``stats`` differences)."""
    return {'wins': stats.ratio_diff(a, b, won), 'deaths': stats.ratio_diff(a, b, died),
            'p50': stats.quantile_diff(a, b, 0.5, key), 'p90': stats.quantile_diff(a, b, 0.9, key),
            'hits': stats.ratio_diff(a, b, hits)}


def total(rows: list) -> dict:
    """A column's total over its doors: runs, wins, deaths, the doors' p50 and p90 summed exactly, hits a visit."""
    doors = by_door(rows)
    p50 = [stats.pct([r['frames'] for r in found if r['success']], 0.5) for found in doors.values()]
    p90 = [stats.pct([r['frames'] for r in found if r['success']], 0.9) for found in doors.values()]
    rate, rate_se = stats.ratio(rows, won) if rows else (math.nan, math.inf)
    return {'doors': len(doors), 'runs': len(rows), 'won': sum(r['success'] for r in rows),
            'deaths': sum(r['ending'] == 'death' for r in rows), 'rate': rate, 'rate_se': _finite(rate_se),
            'p50_sum': sum(v for v in p50 if v is not None), 'p90_sum': sum(v for v in p90 if v is not None),
            'never_won': sum(v is None for v in p50),
            'hits': stats.ratio(rows, hits)[0] if rows else math.nan}


def total_differences(a: list, b: list) -> dict:
    """The candidate minus a reference over the doors both played: wins and deaths over the runs, the doors' p50 and
    p90 differences added (their errors in quadrature), hits; with both sides' totals over those doors."""
    da, db = by_door(a), by_door(b)
    doors = sorted(set(da) & set(db))
    rows_a = [r for d in doors for r in da[d]]
    rows_b = [r for d in doors for r in db[d]]
    if not doors:
        return {'doors': 0}
    return {'doors': len(doors), 'a': total(rows_a), 'b': total(rows_b),
            'wins': stats.ratio_diff(rows_a, rows_b, won), 'deaths': stats.ratio_diff(rows_a, rows_b, died),
            'p50': stats.add(stats.quantile_diff(da[d], db[d], 0.5, d) for d in doors),
            'p90': stats.add(stats.quantile_diff(da[d], db[d], 0.9, d) for d in doors),
            'hits': stats.ratio_diff(rows_a, rows_b, hits)}


# ------------------------------------------------------------------------------------------------ the code

def commit_of(code: str) -> Optional[str]:
    """The commit a ``git describe`` names (``v2.0.4.0-213-g6d8a23b0[-dirty]`` -> ``6d8a23b0``; a bare hash too)."""
    code = re.sub(r'-dirty$', '', str(code or ''))
    found = re.search(r'-g([0-9a-f]{7,40})$', code) or re.fullmatch(r'([0-9a-f]{7,40})', code)
    return found.group(1) if found else None


def engine_changes(code_a: str, code_b: str, repo: Optional[Path] = None) -> Optional[list]:
    """The engine's files (``ENGINE_PATHS``) that differ between two codes, None when git cannot say (a code that
    names no commit, a commit this repository lacks, a dirty tree)."""
    a, b = commit_of(code_a), commit_of(code_b)
    if a is None or b is None or 'dirty' in f"{code_a}{code_b}":
        return None
    if a == b:
        return []
    try:
        done = subprocess.run(['git', 'diff', '--name-only', a, b, '--', *ENGINE_PATHS], cwd=repo or Path.cwd(),
                              capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None if done.returncode != 0 else [line for line in done.stdout.splitlines() if line.strip()]


def code_note(candidate: Read, reference: Read, repo: Optional[Path] = None) -> tuple[bool, Optional[str]]:
    """(whether a time gap between the two may be the code's, the head's note).  The same code: (False, None)."""
    a, b = candidate.codes(), reference.codes()
    if set(a) == set(b):
        return False, None
    if reference.kind == 'games':
        return True, (f"{reference.name} is the games as they were played (code {', '.join(b)}), {candidate.name} ran "
                      f"{', '.join(a)}: a time gap at a door may be the code's (`CODE?`)")
    changed, unknown = [], False
    for x in a:
        for y in b:
            found = engine_changes(x, y, repo)
            if found is None:
                unknown = True
            else:
                changed += found
    changed = sorted(set(changed))
    if not unknown and not changed:
        return False, (f"{candidate.name} ran {', '.join(a)} and {reference.name} {', '.join(b)}: no engine file "
                       f"({', '.join(ENGINE_PATHS)}) differs between them, so a time gap is the teacher's")
    what = (f"{len(changed)} engine files differ ({', '.join(changed[:4])}{', ...' if len(changed) > 4 else ''})"
            if changed and not unknown else "git cannot compare them here")
    return True, (f"{candidate.name} ran {', '.join(a)} and {reference.name} {', '.join(b)} ({what}): a time gap at "
                  f"a door may be the code's, not the teacher's (`CODE?`)")


# ------------------------------------------------------------------------------------------------ the table

def door_flags(name: str, diff: dict, code_differs: bool) -> list:
    flags = []
    if stats.clear(diff['wins']) < 0:
        flags.append(f"{name}: WINS {100 * diff['wins']['diff']:+.1f} points")
    slow = [f"{q} {stats.signed(diff[q]['diff'])}" for q in ('p50', 'p90') if stats.clear(diff[q], JITTER) > 0]
    if slow:
        flags.append(f"{name}: SLOW {', '.join(slow)}")
    if code_differs:
        moved = [f"{q} {stats.signed(diff[q]['diff'])}" for q in ('p50', 'p90') if stats.clear(diff[q], JITTER)]
        if moved:
            flags.append(f"{name}: CODE? {', '.join(moved)}")
    return flags


def table(candidate: Read, references: list, doors: Optional[dict] = None, repo: Optional[Path] = None,
          notes: Optional[list] = None) -> dict:
    """The candidate by door beside each reference: {'columns', 'rows', 'totals', 'against', 'notes'}.  ``doors``:
    {door: {'step', 'room', 'entry', 'family'}} (default what the candidate recorded, else today's route where it can
    be read, else the door's own name)."""
    notes = list(notes or [])
    if doors is None:
        doors = known_doors(candidate.doors)
    cand = by_door(candidate.rows)
    references = [ref.at_doors(cand) for ref in references]
    refs = [(ref, by_door(ref.rows)) for ref in references]
    codes = {}
    for ref, _ in refs:
        codes[ref.name], note = code_note(candidate, ref, repo)
        if note:
            notes.append(note)
        if ref.kind == 'read' and ref.seeds() and candidate.seeds() and not stats.same_arrivals(
                candidate.rows, [r for r in ref.rows if r['door'] in cand]):
            notes.append(f"{ref.name} did not play the same arrivals as {candidate.name}: its differences are "
                         f"two-sample, not paired")
    rows = []
    order = sorted(cand, key=lambda d: ((doors.get(d) or {}).get('step') is None,
                                        (doors.get(d) or {}).get('step') or 0, d))
    for door in order:
        info = {**door_label(door), **{k: v for k, v in (doors.get(door) or {}).items() if v is not None}}
        if info.get('family') is None:
            info['family'] = cand[door][0]['family']
        row = {'door': door, **info, 'arrivals': len({r['state'] for r in cand[door]}),
               'cells': {candidate.name: cell(cand[door], door)}, 'diffs': {}, 'flags': []}
        for ref, found in refs:
            if door not in found:
                continue
            row['cells'][ref.name] = cell(found[door], door)
            row['diffs'][ref.name] = differences(cand[door], found[door], door)
            row['flags'] += door_flags(ref.name, row['diffs'][ref.name], codes[ref.name])
        rows.append(row)
    return {'candidate': candidate.name,
            'columns': [{'name': side.name, 'kind': side.kind, 'codes': side.codes(), 'describe': side.describe(),
                         'paths': side.paths} for side in [candidate] + references],
            'rows': rows, 'totals': {side.name: total(side.rows) for side in [candidate] + references},
            'against': {ref.name: total_differences(candidate.rows, ref.rows) for ref in references},
            'notes': notes}


def _pm(found: dict, scale: float = 1.0, digits: int = 1, frames: bool = False) -> str:
    if found.get('diff') is None:
        return '-'
    error = found.get('se')
    if frames:
        return f"{stats.signed(found['diff'])}" + ('' if error is None else f" ± {error:.0f}")
    return f"{scale * found['diff']:+.{digits}f}" + ('' if error is None else f" ± {scale * error:.{digits}f}")


def _cell_text(c: Optional[dict]) -> str:
    if c is None:
        return '-'
    return (f"{c['won']:,}/{c['runs']:,} ({c['rate']:.1%}) d{c['deaths']} p50 {stats.frames(c['p50'])} "
            f"p90 {stats.frames(c['p90'])} hits {c['hits']:.2f}")


def _total_text(t: dict) -> str:
    return (f"{t['won']:,}/{t['runs']:,} ({t['rate']:.2%}) d{t['deaths']} p50 {stats.frames(t['p50_sum'])} "
            f"p90 {stats.frames(t['p90_sum'])} hits {t['hits']:.2f}")


def against_line(name: str, other: str, found: dict) -> str:
    """One line: the candidate against a reference over the doors both played."""
    if not found.get('doors'):
        return f"- {name} against {other}: no door in common."
    a, b = found['a'], found['b']
    z = found['wins']['z']
    pairing = 'paired by arrival' if found['wins']['paired'] else 'two-sample'
    return (f"- {name} against {other} ({found['doors']} doors, {pairing}): wins {a['won']:,} of {a['runs']:,} "
            f"({a['rate']:.2%}) against {b['won']:,} of {b['runs']:,} ({b['rate']:.2%}), "
            f"{_pm(found['wins'], 100, 2)} points" + ('' if z is None else f" (z {z:+.2f})")
            + f"; deaths {a['deaths']} against {b['deaths']}; p50 summed {stats.frames(a['p50_sum'])} against "
            f"{stats.frames(b['p50_sum'])} ({_pm(found['p50'], frames=True)}); p90 summed "
            f"{stats.frames(a['p90_sum'])} against {stats.frames(b['p90_sum'])} ({_pm(found['p90'], frames=True)}); "
            f"hits a visit {a['hits']:.2f} against {b['hits']:.2f} ({_pm(found['hits'], 1, 2)})")


def markdown(found: dict, only_flags: bool = False) -> str:
    """The table in Markdown: the head (each column's run, code and seeds; the candidate against each reference over
    their common doors; the notes), then a row a door."""
    names = [c['name'] for c in found['columns']]
    cand, refs = names[0], names[1:]
    flagged = sum(bool(r['flags']) for r in found['rows'])
    lines = [f"{cand}: {found['totals'][cand]['runs']:,} runs at {len(found['rows'])} doors; "
             f"{_total_text(found['totals'][cand])}; {flagged} doors flagged.", '',
             "Columns (which run, on which code, which seeds):"]
    lines += [f"- {c['describe']}" for c in found['columns']]
    if refs:
        lines += ['', "Differences are the first column minus the reference, ± one standard error over the arrivals:"]
        lines += [against_line(cand, ref, found['against'][ref]) for ref in refs]
    lines += [f"- Note: {note}" for note in found['notes']]
    head = ['step', 'room', 'from', 'family', 'arrivals'] + [f"{n}: won/runs, deaths, p50, p90, hits" for n in names]
    head += [f"Δ {ref}: wins (points), p50, p90, hits" for ref in refs] + ['flags']
    lines += ['', '| ' + ' | '.join(head) + ' |',
              '|---:|---|---|---|---:|' + '---|' * (len(names) + len(refs) + 1)]
    for row in found['rows']:
        if only_flags and not row['flags']:
            continue
        cells = [_cell_text(row['cells'].get(n)) for n in names]
        diffs = []
        for ref in refs:
            d = row['diffs'].get(ref)
            diffs.append('-' if d is None else f"{_pm(d['wins'], 100, 1)}, {_pm(d['p50'], frames=True)}, "
                                               f"{_pm(d['p90'], frames=True)}, {_pm(d['hits'], 1, 2)}")
        step = '-' if row.get('step') is None else str(row['step'])
        lines.append(f"| {step} | {row['room']} | {row['entry']} | {row['family']} | {row['arrivals']} | "
                     + ' | '.join(cells + diffs) + f" | {'; '.join(row['flags'])} |")
    totals = [_total_text(found['totals'][n]) for n in names]
    lines.append('| all | | | | | ' + ' | '.join(totals + [''] * len(refs)) + ' | |')
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ the order

def judge(a: list, b: list, bombs: Optional[tuple] = None, bomb_spread: Optional[float] = None) -> dict:
    """``a`` against ``b`` (episode rows) over the doors both played, in the order: {'better': 'a' | 'b' | None,
    'by': the measure that decided, 'steps': each measure looked at with both figures, the difference, its standard
    error and whether it was clear}.  ``bombs``: ((weapon bombs, wasted) of a, the same of b) from the bomb read,
    where there is one (``reads.weapon_totals``); they are shown, and decide only with ``bomb_spread`` (the runs'
    checkpoint-to-checkpoint spread of that share, ``reads.habit``): beyond twice it.  None: level within noise on
    every measure."""
    da, db = by_door(a), by_door(b)
    doors = sorted(set(da) & set(db))
    rows_a = [r for d in doors for r in da[d]]
    rows_b = [r for d in doors for r in db[d]]
    steps = []

    def look(name: str, found: dict, lower_is_better: bool, floor: float = 0.0) -> Optional[str]:
        sign = stats.clear(found, floor)
        steps.append({'measure': name, **found, 'clear': bool(sign)})
        if not sign:
            return None
        return 'a' if (sign < 0) == lower_is_better else 'b'

    if not doors:
        return {'better': None, 'by': None, 'steps': [], 'doors': 0}
    measures = [
        ('wins', lambda: stats.ratio_diff(rows_a, rows_b, won), False, 0.0),
        ('deaths', lambda: stats.ratio_diff(rows_a, rows_b, died), True, 0.0),
        ('p50 summed', lambda: stats.add(stats.quantile_diff(da[d], db[d], 0.5, d) for d in doors), True, JITTER),
        ('p90 summed', lambda: stats.add(stats.quantile_diff(da[d], db[d], 0.9, d) for d in doors), True, JITTER),
    ]
    if bombs is not None:
        measures.append(('weapon bombs wasted', lambda: share_diff(*bombs[0], *bombs[1]), True,
                         math.inf if bomb_spread is None else 2 * bomb_spread))
    measures += [
        ('hits a visit', lambda: stats.ratio_diff(rows_a, rows_b, hits), True, 0.0),
        ('heart drops taken', lambda: stats.ratio_diff(rows_a, rows_b, lambda r: (r.get('taken') or {}).get(
            'hearts', 0), lambda r: (r.get('dropped') or {}).get('hearts', 0)), False, 0.0),
    ]
    for name, make, lower, floor in measures:
        better = look(name, make(), lower, floor)
        if better is not None:
            return {'better': better, 'by': name, 'steps': steps, 'doors': len(doors)}
    return {'better': None, 'by': None, 'steps': steps, 'doors': len(doors)}


def share_diff(n_a: int, k_a: int, n_b: int, k_b: int) -> dict:
    """Two shares of counts (``k`` of ``n``), a minus b, with the two-sample standard error."""
    if not n_a or not n_b:
        return {'a': math.nan, 'b': math.nan, 'diff': None, 'se': None, 'z': None, 'paired': False}
    x, y = k_a / n_a, k_b / n_b
    error = math.sqrt(x * (1 - x) / n_a + y * (1 - y) / n_b)
    return stats._difference(x, y, error, False)        # pylint: disable=protected-access


def points(rows: list) -> tuple:
    """A side's own figures in the order, for telling apart what the noise cannot: fewer failures, fewer deaths,
    the lower p50 summed, the lower p90 summed, fewer hits."""
    t = total(rows)
    return (t['runs'] - t['won'], t['deaths'], t['p50_sum'], t['p90_sum'], t['hits'])


def rank(candidates: dict, bombs: Optional[dict] = None, bomb_spread: Optional[float] = None) -> dict:
    """The pick of several candidates ({name: rows}) that played the same doors, in the order: those clearly behind
    the best on wins or deaths go out first, of the rest those clearly slower than the fastest, then those clearly
    worse on bombs (``judge``'s ``bombs`` and ``bomb_spread``), hits or drops; the pick is the best of what is left
    by ``points``.  {'pick', 'out': {name: why}, 'level': the others the noise cannot tell from the pick (confirm the
    pick against them on fresh seeds), 'totals'}.  The best of many is partly luck: ``level`` empty still means
    "confirm"."""
    if not candidates:
        raise ValueError("no candidates")
    names = list(candidates)
    out, pool = {}, list(names)

    def cut(tiers: tuple, leader_key) -> None:
        nonlocal pool
        leader = min(pool, key=leader_key)
        kept = []
        for name in pool:
            if name == leader:
                kept.append(name)
                continue
            found = judge(candidates[name], candidates[leader],
                          None if not bombs or name not in bombs or leader not in bombs
                          else (bombs[name], bombs[leader]), bomb_spread)
            lost = next((s for s in found['steps'] if s['clear'] and s['measure'] in tiers), None)
            first = next((s for s in found['steps'] if s['clear']), None)
            if lost is not None and found['better'] == 'b' and first is lost:
                z = lost.get('z')
                out[name] = (f"behind {leader} on {lost['measure']} ("
                             + (f"{100 * lost['diff']:+.2f} points" if lost['measure'] in ('wins', 'deaths')
                                else stats.signed(lost['diff']) if 'summed' in lost['measure']
                                else f"{lost['diff']:+.2f}")
                             + ('' if z is None else f", z {z:+.1f}") + ')')
            else:
                kept.append(name)
        pool = kept

    cut(('wins', 'deaths'), lambda n: points(candidates[n])[:2])
    cut(('p50 summed', 'p90 summed'), lambda n: points(candidates[n])[2:4])
    cut(('weapon bombs wasted', 'hits a visit', 'heart drops taken'), lambda n: points(candidates[n])[4:])
    pick = min(pool, key=lambda n: points(candidates[n]))
    return {'pick': pick, 'out': out, 'level': [n for n in pool if n != pick],
            'totals': {n: total(candidates[n]) for n in names}}
