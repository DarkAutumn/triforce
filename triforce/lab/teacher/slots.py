"""Several runs of one teacher: its slots filled from the best of them, by family and by room (the owner, Dec 22;
docs/training-preflight.md P11 "More than one run of a teacher"; docs/lab.md "Judging a teacher").

A retrain, a continuation and their checkpoints are all candidates, and the student copies a teacher per slot, so
nothing forces one run to play every room.  But the best number of many candidates in every room is mostly luck, so a
slot leaves the best single run only where the difference is clear, and the mix is then confirmed on other seeds:

1. **The best single run** (``tables.rank`` over every door all candidates played): the run the team takes if
   nothing is clear, and what the mix must beat.
2. **By family** (``choose``): a family goes to another run only where that run is clearly better there
   (``clearly``): its wins or deaths differ by ``stats.CLEAR`` standard errors, or, with those level, its summed p50
   is lower by more than ``SPREADS`` times the seed-to-seed spread of that gap and more than a door's scroll jitter.
3. **Then by room**, within a family, the same test at one room against the family's run.
4. **Confirmed on a second block of seeds** (``confirm``; seeds the choice never saw, ``sweep.check_fresh``): a
   slot that is not ahead of the best single run there, on the measure that chose it, goes back to the single; the
   mix that is left is weighed against the single over every door.  If it isn't better, ship the single.

**The seed-to-seed spread** (``door_spread``): what the same run's p50 at a door moves by between blocks of seeds.
A read of N runs an arrival is N blocks (the k-th episode of every arrival: the same arrivals, other seeds); the
spread of a door is the blocks' standard deviation, pooled over the candidates.  One run an arrival has no blocks:
the time test then falls back to the bootstrap's error over the arrivals (``stats.quantile_diff``), and says so.

``slots`` prints the team's slots (``+family@route=RUN``, ``+'family@route[ROOM]=RUN'``)."""

import math
import re
from collections import defaultdict
from typing import Optional

from . import stats, tables
from .reads import room_of
from .sweep import SweepError, check_fresh, same_doors

SPREADS = 2.0               # a time gap is clear beyond this many seed-to-seed spreads of the gap


def blocks(rows: list) -> dict:
    """{k: rows}: the k-th episode (by seed) of every arrival, a block of seeds over the same arrivals."""
    by_state = defaultdict(list)
    for row in rows:
        by_state[row['state']].append(row)
    found = defaultdict(list)
    for episodes in by_state.values():
        for k, row in enumerate(sorted(episodes, key=lambda r: r['seed'])):
            found[k].append(row)
    full = max((len(v) for v in found.values()), default=0)
    return {k: v for k, v in found.items() if len(v) == full}      # a block is every arrival once


def door_spread(candidates: dict) -> dict:
    """{door: (the standard deviation of one seed block's p50 there, pooled over the candidates; the blocks a read
    holds)} for the doors where some candidate has two blocks or more."""
    variances, counts = defaultdict(list), {}
    for rows in candidates.values():
        for door, found in tables.by_door(rows).items():
            medians = [stats.pct([r['frames'] for r in block if r['success']], 0.5) for block in blocks(found).values()]
            medians = [m for m in medians if m is not None]
            counts[door] = max(counts.get(door, 0), len(medians))
            if len(medians) >= 2:
                mean = sum(medians) / len(medians)
                variances[door].append(sum((m - mean) ** 2 for m in medians) / (len(medians) - 1))
    return {door: (math.sqrt(sum(found) / len(found)), counts[door]) for door, found in variances.items()}


def clearly(a: list, b: list, spread: dict) -> dict:
    """Whether ``a`` is clearly better or worse than ``b`` over the doors both played: {'better': 'a' | 'b' | None,
    'by': 'wins' | 'deaths' | 'p50 summed' | None, 'text'}.  Wins and deaths by their standard error; with those level,
    the summed p50 against the seed-to-seed spread of the gap."""
    da, db = tables.by_door(a), tables.by_door(b)
    doors = sorted(set(da) & set(db))
    rows_a = [r for d in doors for r in da[d]]
    rows_b = [r for d in doors for r in db[d]]
    if not doors:
        return {'better': None, 'by': None, 'text': 'no door in common'}
    for name, pick, higher in (('wins', tables.won, True), ('deaths', tables.died, False)):
        found = stats.ratio_diff(rows_a, rows_b, pick)
        sign = stats.clear(found)
        if sign:
            better = 'a' if (sign > 0) == higher else 'b'
            return {'better': better, 'by': name,
                    'text': f"{name} {100 * found['a']:.2f}% against {100 * found['b']:.2f}% "
                            f"({100 * found['diff']:+.2f} ± {100 * found['se']:.2f} points)"}
    gap, variance, how = 0.0, 0.0, 'the seed-to-seed spread'
    for door in doors:
        diff = stats.quantile_diff(da[door], db[door], 0.5, door)
        if diff['diff'] is None:
            continue
        gap += diff['diff']
        if door in spread and spread[door][1] >= 2:
            variance += 2 * spread[door][0] ** 2 / spread[door][1]
        else:
            variance += (diff['se'] or 0.0) ** 2
            how = "the arrivals' bootstrap (one run an arrival: no seed blocks)"
    noise = math.sqrt(variance)
    text = f"p50 summed {stats.signed(gap)} against a spread of {noise:.1f} ({how})"
    if abs(gap) > SPREADS * noise and abs(gap) > tables.JITTER:
        return {'better': 'a' if gap < 0 else 'b', 'by': 'p50 summed', 'text': text, 'gap': gap, 'noise': noise}
    return {'better': None, 'by': None, 'text': f"level: {text}", 'gap': gap, 'noise': noise}


def _best_of(names: list, rows: dict) -> str:
    return tables.rank({name: rows[name] for name in names})['pick']


def choose(candidates: dict) -> dict:
    """The slots of ``candidates`` ({name: Read}, the same arrivals and seeds): {'single' (the best single run),
    'rank' (its ``tables.rank``), 'families': {family: {'run', 'why'}}, 'rooms': {(family, room): {'run', 'why'}},
    'spread', 'notes'}."""
    shared = same_doors(candidates)
    rows, notes = shared['rows'], []
    if shared['left_out']:
        notes.append(f"doors not played by every candidate, left out: {', '.join(shared['left_out'])}")
    blocks_of = {name: (min(read.seeds()), max(read.seeds())) for name, read in candidates.items() if read.seeds()}
    if len(set(blocks_of.values())) > 1:
        notes.append("the candidates did not play the same seeds: "
                     + ', '.join(f"{name} {low}-{high}" for name, (low, high) in blocks_of.items()))
    ranked = tables.rank(rows)
    single = ranked['pick']
    spread = door_spread(rows)
    if not spread:
        notes.append("one run an arrival: no seed blocks, so a time gap is tested against the arrivals' bootstrap "
                     "(play 2 or more an arrival for the seed-to-seed spread)")
    families = sorted({row['family'] for row in rows[single]})
    by_family = {name: defaultdict(list) for name in rows}
    for name, found in rows.items():
        for row in found:
            by_family[name][row['family']].append(row)
    chosen_families, chosen_rooms = {}, {}
    for family in families:
        ahead = {}
        for name in rows:
            if name == single:
                continue
            found = clearly(by_family[name][family], by_family[single][family], spread)
            if found['better'] == 'a':
                ahead[name] = found
        if ahead:
            run = _best_of(list(ahead), {name: by_family[name][family] for name in ahead})
            chosen_families[family] = {'run': run, 'by': ahead[run]['by'],
                                       'why': f"clearly better than {single}: {ahead[run]['text']}"}
        else:
            chosen_families[family] = {'run': single, 'by': None, 'why': f"no run is clearly better than {single}"}
        base = chosen_families[family]['run']
        by_room = {name: defaultdict(list) for name in rows}
        for name in rows:
            for row in by_family[name][family]:
                by_room[name][room_of(row)].append(row)
        if len(by_room[base]) < 2:
            continue
        for room in sorted(by_room[base]):
            ahead = {}
            for name in rows:
                if name == base:
                    continue
                found = clearly(by_room[name][room], by_room[base][room], spread)
                if found['better'] == 'a':
                    ahead[name] = found
            if ahead:
                run = _best_of(list(ahead), {name: by_room[name][room] for name in ahead})
                chosen_rooms[(family, room)] = {'run': run, 'by': ahead[run]['by'],
                                                'why': f"clearly better than {base} there: {ahead[run]['text']}"}
    return {'single': single, 'rank': ranked, 'families': chosen_families, 'rooms': chosen_rooms,
            'spread': {door: {'sd': sd, 'blocks': count} for door, (sd, count) in spread.items()}, 'notes': notes}


def run_of(choice: dict, family: str, room: str) -> str:
    """The run a door's slot is filled from: its room's, else its family's."""
    found = choice['rooms'].get((family, room))
    return found['run'] if found else choice['families'][family]['run']


def mix_rows(choice: dict, rows: dict) -> list:
    """The mix's episodes: at every door the rows of the run its slot is filled from."""
    mixed = []
    for name, found in rows.items():
        mixed += [row for row in found if row['family'] in choice['families']
                  and run_of(choice, row['family'], room_of(row)) == name]
    return mixed


def confirm(choice: dict, fresh: dict, chosen_on: Optional[dict] = None) -> dict:
    """The choice on a second block of seeds (``fresh``: {name: Read} of the same candidates): each slot that left
    the best single run is kept only where its run is still ahead of the single there on the measure that chose it and
    not clearly behind on anything before it; then the mix against the single over every door.  {'choice' (the slots
    that held), 'reverted': {slot: why}, 'mix', 'single' (their totals), 'judge', 'verdict': 'MIX' | 'SINGLE'}."""
    single = choice['single']
    needed = {single} | {f['run'] for f in choice['families'].values()} | {r['run'] for r in choice['rooms'].values()}
    missing = sorted(needed - set(fresh))
    if missing:
        raise SweepError(f"the confirmation lacks a fresh-seed read of {', '.join(missing)}")
    if chosen_on is not None:
        check_fresh(chosen_on, fresh)
    shared = same_doors({name: fresh[name] for name in needed})
    rows = shared['rows']
    spread = door_spread(rows)
    held = {'single': single, 'families': {}, 'rooms': {}}
    reverted = {}

    def holds(slot_rows_run: list, slot_rows_base: list, by: str) -> tuple[bool, str]:
        found = clearly(slot_rows_run, slot_rows_base, spread)
        if found['better'] == 'b':
            return False, f"clearly behind on fresh seeds ({found['text']})"
        a, b = tables.total(slot_rows_run), tables.total(slot_rows_base)
        if by == 'wins' and a['rate'] <= b['rate']:
            return False, f"its wins did not repeat ({a['won']:,} of {a['runs']:,} against {b['won']:,})"
        if by == 'deaths' and a['deaths'] >= b['deaths']:
            return False, f"its deaths did not repeat ({a['deaths']} against {b['deaths']})"
        if by == 'p50 summed' and a['p50_sum'] >= b['p50_sum']:
            return False, (f"its time did not repeat (p50 summed {stats.frames(a['p50_sum'])} against "
                           f"{stats.frames(b['p50_sum'])})")
        return True, found['text']

    for family, found in choice['families'].items():
        base_rows = [r for r in rows[single] if r['family'] == family]
        if found['run'] == single:
            held['families'][family] = dict(found)
            continue
        ok, why = holds([r for r in rows[found['run']] if r['family'] == family], base_rows, found['by'])
        if ok:
            held['families'][family] = {**found, 'fresh': why}
        else:
            reverted[family] = f"{found['run']} {why}: back to {single}"
            held['families'][family] = {'run': single, 'by': None, 'why': reverted[family]}
    for (family, room), found in choice['rooms'].items():
        base = held['families'][family]['run']
        if found['run'] == base:
            continue                        # its family went back to the run this room was taken from
        pick = lambda name: [r for r in rows[name] if r['family'] == family and room_of(r) == room]   # noqa: E731
        ok, why = holds(pick(found['run']), pick(base), found['by'])
        if ok:
            held['rooms'][(family, room)] = {**found, 'fresh': why}
        else:
            reverted[f"{family}[{room}]"] = f"{found['run']} {why}: back to {base}"
    mixed, alone = mix_rows(held, rows), rows[single]
    judged = tables.judge(mixed, alone)
    changed = any(f['run'] != single for f in held['families'].values()) or bool(held['rooms'])
    better = judged['better']
    if better is None and changed:          # level within noise: the order on their own figures
        better = 'a' if tables.points(mixed) < tables.points(alone) else 'b'
    verdict = 'MIX' if changed and better == 'a' else 'SINGLE'
    return {'choice': held, 'reverted': reverted, 'mix': tables.total(mixed), 'single': tables.total(alone),
            'judge': judged, 'verdict': verdict, 'left_out': shared['left_out'],
            'seeds': {name: [min(read.seeds()), max(read.seeds())] for name, read in fresh.items() if read.seeds()}}


def sealed(teacher: str) -> str:
    """A candidate's run as a team slot names it (``gen7-walkers/r1@it2166`` -> ``gen7-walkers/r1-it002166``)."""
    found = re.fullmatch(r'(.+)@it0*(\d+)', teacher)
    return teacher if found is None else f"{found.group(1)}-it{int(found.group(2)):06d}"


def run_name(read) -> str:
    """The store run a candidate's slots name: its one teacher, sealed; its label when its reads name several."""
    teachers = list(dict.fromkeys(str(f.get('teacher')) for f in read.facts if f.get('teacher')))
    return sealed(teachers[0]) if len(teachers) == 1 else read.name


def slots(choice: dict, candidates: dict, route: str = 'd3first') -> list:
    """The team's slots of a choice, a family's first, then its rooms' (quoted: ``[``)."""
    lines = []
    for family, found in sorted(choice['families'].items()):
        lines.append(f"+{family}@{route}={run_name(candidates[found['run']])}")
        for (owner, room), taken in sorted(choice['rooms'].items()):
            if owner == family:
                lines.append(f"'+{family}@{route}[{room}]={run_name(candidates[taken['run']])}'")
    return lines


def markdown(choice: dict, candidates: dict, confirmed: Optional[dict] = None, route: str = 'd3first') -> str:
    single = choice['single']
    lines = [f"**The best single run: {single}** ({run_name(candidates[single])}; {tables.ORDER})."]
    lines += [f"- out: {name}, {why}" for name, why in choice['rank']['out'].items()]
    if choice['rank']['level']:
        lines.append(f"- level with it within noise: {', '.join(choice['rank']['level'])}")
    lines += [f"- Note: {note}" for note in choice['notes']]
    lines += ['', '| family | run | why |', '|---|---|---|']
    for family, found in sorted(choice['families'].items()):
        lines.append(f"| {family} | {found['run']} | {found['why']} |")
        for (owner, room), taken in sorted(choice['rooms'].items()):
            if owner == family:
                lines.append(f"| {family}[{room}] | {taken['run']} | {taken['why']} |")
    final = choice
    if confirmed is None:
        lines += ['', "Not confirmed yet: play every run named above on a second block of seeds and give them with "
                      "`--confirm` (the best of several is partly luck)."]
    else:
        final = confirmed['choice']
        mix, alone = confirmed['mix'], confirmed['single']
        lines += ['', f"**On the second block of seeds: ship the {confirmed['verdict']}.**"]
        lines += [f"- reverted: {slot}: {why}" for slot, why in confirmed['reverted'].items()]
        for name, t in (('the mix', mix), (f'the single ({single})', alone)):
            lines.append(f"- {name}: {t['won']:,} of {t['runs']:,} ({t['rate']:.2%}), {t['deaths']} deaths, p50 summed "
                         f"{stats.frames(t['p50_sum'])}, p90 summed {stats.frames(t['p90_sum'])}, hits {t['hits']:.2f}")
        decided = next((s for s in confirmed['judge']['steps'] if s['clear']), None)
        lines.append("- the mix against the single: " + ("level within noise on every measure" if decided is None else
                                                         f"decided on {decided['measure']} (z {decided['z']:+.1f})"))
        if confirmed['verdict'] == 'SINGLE':
            final = {'single': single, 'rooms': {},
                     'families': {family: {'run': single} for family in choice['families']}}
    lines += ['', "The team's slots:", '', '```'] + slots(final, candidates, route) + ['```']
    return '\n'.join(lines)
