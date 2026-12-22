"""A ledger row drafted from a teacher's results (docs/lab.md "Judging a teacher"; the lead's ledger,
``docs/retrospectives/<version>-ledger.md`` "Stage 1: the teachers": Teacher, State, Notes).

``row`` writes the Notes from what the tool measured, in the order a teacher is judged: wins and deaths as counts
(with the rate), then time (the doors' p50 and p90 summed exactly, the difference with its standard error), hits;
the doors flagged; which code each side ran where they differ; then the bomb read (weapon bombs spoiled, a 1,000
visits), the drops, WAIT in frames and the exit check.  A draft: the agent adds what the numbers do not say (why
this checkpoint, what to watch) and the lead settles it."""

import json
import time
from pathlib import Path
from typing import Optional

from . import reads, stats

HEAD = '| Teacher | State | Notes |\n|---|---|---|'
MIN_DROPS = 10          # a room's drops are quoted from this many dropped on either side


def _side(t: dict) -> str:
    return f"{t['won']:,} of {t['runs']:,} ({t['rate']:.2%}), {t['deaths']} deaths"


def arrivals_text(found: dict) -> str:
    """The table's sentences: the candidate's totals, then against each reference over the doors both played."""
    names = [c['name'] for c in found['columns']]
    cand = names[0]
    t = found['totals'][cand]
    column = found['columns'][0]['describe']
    seeds = column.split('; ')[2] if column.count('; ') >= 2 else ''
    parts = [f"from the arrivals ({t['runs']:,} runs at {t['doors']} doors; {seeds}): {_side(t)}, p50 summed "
             f"{stats.frames(t['p50_sum'])}, p90 summed {stats.frames(t['p90_sum'])}, hits {t['hits']:.2f} a visit"]
    for ref in names[1:]:
        a = found['against'][ref]
        if not a.get('doors'):
            continue
        same = a['doors'] == t['doors']
        mine = '' if same else f" (over the {a['doors']} doors both played: {_side(a['a'])})"
        z = a['wins']['z']
        p50, p90 = a['p50'], a['p90']
        parts.append(
            f"against {ref}{mine}: {_side(a['b'])}"
            + ('' if z is None else f", wins {100 * a['wins']['diff']:+.2f} points (z {z:+.2f})")
            + f"; p50 summed {stats.frames(a['b']['p50_sum'])} ({stats.signed(p50['diff'])}"
            + ('' if p50['se'] is None else f" ± {p50['se']:.0f}") + f"), p90 summed "
            f"{stats.frames(a['b']['p90_sum'])} ({stats.signed(p90['diff'])}"
            + ('' if p90['se'] is None else f" ± {p90['se']:.0f}") + f"); hits {a['b']['hits']:.2f}")
    flagged = [row for row in found['rows'] if row['flags']]
    if flagged:
        shown = '; '.join(f"{row['room']} {row['entry']} ({', '.join(row['flags'])})" for row in flagged[:8])
        parts.append(f"doors flagged {len(flagged)} of {len(found['rows'])}: {shown}"
                     + (', ...' if len(flagged) > 8 else ''))
    else:
        parts.append("no door flagged")
    codes = {c['name']: ', '.join(c['codes']) for c in found['columns']}
    if len(set(codes.values())) > 1:
        parts.append("each side on its own code (" + '; '.join(f"{n} {c}" for n, c in codes.items())
                     + "): a time gap marked CODE? may be the engine's, not the teacher's")
    return '. '.join(parts)


def bombs_text(columns: dict) -> Optional[str]:
    """Weapon and wall bombs spoiled and weapon bombs a 1,000 visits, the candidate first then each other column
    in brackets ({label: {'bombs', 'rows'}})."""
    said = []
    for index, (name, column) in enumerate(columns.items()):
        counts = reads.bomb_counts(column['bombs'])
        weapon, wall = counts.get(('all', 'weapon')), counts.get(('all', 'wall'))
        visits = len(column.get('rows') or [])
        bits = []
        if weapon:
            rate = f", {1000 * weapon['bombs'] / visits:,.0f} a 1,000 visits" if visits else ''
            bits.append(f"weapon bombs {weapon['bombs']:,}{rate}, spoiled {weapon.get('spoiled', 0)} "
                        f"({weapon.get('spoiled', 0) / weapon['bombs']:.0%})")
        else:
            bits.append("no weapon bombs")
        if wall:
            bits.append(f"wall bombs {wall['bombs']:,}, spoiled {wall.get('spoiled', 0) / wall['bombs']:.0%}")
        said.append(('; '.join(bits)) if index == 0 else f"{name}: {'; '.join(bits)}")
    if not said:
        return None
    return "Bombs: " + said[0] + (f" ({' | '.join(said[1:])})" if said[1:] else '')


def drops_text(columns: dict) -> Optional[str]:
    """The rooms where a column dropped ``MIN_DROPS`` hearts or more in its winning visits: taken of dropped, the
    candidate first ({label: rows})."""
    found = {name: reads.drops(rows) for name, rows in columns.items()}
    rooms = sorted({room for cells in found.values() for room, c in cells.items() if c['hearts_dropped'] >= MIN_DROPS})
    said = []
    for room in rooms:
        cells = []
        for name in columns:
            c = found[name].get(room)
            if c and c['hearts_dropped']:
                cells.append(f"{name} {c['hearts_taken']:.0f} of {c['hearts_dropped']:.0f} "
                             f"({c['hearts_taken'] / c['hearts_dropped']:.0%})")
        said.append(f"{room} " + ', '.join(cells))
    return None if not said else "Heart drops taken in winning visits: " + '; '.join(said)


def waits_text(found: dict) -> Optional[str]:
    """WAIT's share of the frames over all doors, and the doors flagged against a reference."""
    names = found['columns']
    totals = ', '.join(f"{name} {found['totals'][name]['share']:.1%}" for name in names)
    flagged = [f"{row['room']} {row['entry']} ({'; '.join(row['flags'])})" for row in found['rows'] if row['flags']]
    return (f"WAIT, share of the frames: {totals}"
            + (f"; flagged: {'; '.join(flagged[:6])}" + (', ...' if len(flagged) > 6 else '') if flagged else
               '; no door flagged'))


def exit_text(folders: list) -> Optional[str]:
    """The exit checks' cards in a sentence each (``teacher_check``'s ``check.json``)."""
    said = []
    for folder in folders:
        path = Path(folder) / 'check.json'
        if not path.is_file():
            said.append(f"{Path(folder).name}: no check.json")
            continue
        check = json.loads(path.read_text(encoding='utf-8'))
        looks = [e for e in check['entries'] if e['verdict'] == 'LOOK']
        wins = [0.0, 0, 0.0, 0]
        for entry in check['entries']:
            for metric in entry['metrics']:
                if metric['name'] == 'wins':
                    wins[0] += metric['new'] * metric['n'][0]
                    wins[1] += metric['n'][0]
                    wins[2] += metric['base'] * metric['n'][1]
                    wins[3] += metric['n'][1]
        shown = '; '.join(e['label'] + ' (' + ', '.join(e['flags']) + ')' for e in looks[:6])
        said.append(f"{check['verdict']} against {check['base'].get('teacher')} (code {check['new'].get('code')} "
                    f"against {check['base'].get('code')}): wins {wins[0]:,.0f} of {wins[1]:,} against "
                    f"{wins[2]:,.0f} of {wins[3]:,}; LOOK {len(looks)} of {len(check['entries'])} entries"
                    + (f": {shown}" + (', ...' if len(looks) > 6 else '') if looks else ''))
    return None if not said else "Exit check: " + ' | '.join(said)


def row(slot: str, run: str, found: dict, state: str = 'proposed', bombs: Optional[dict] = None,
        drops: Optional[dict] = None, waits: Optional[dict] = None, exits: Optional[list] = None,
        confirmed: Optional[str] = None) -> str:
    """One ledger row: ``| slot | **state** DATE: `run` | notes |``."""
    notes = [arrivals_text(found)]
    if confirmed:
        notes.append(confirmed)
    for text in (exit_text(exits) if exits else None, bombs_text(bombs) if bombs else None,
                 drops_text(drops) if drops else None, waits_text(waits) if waits else None):
        if text:
            notes.append(text)
    cell = '. '.join(note.rstrip('.') for note in notes).replace('|', '/').replace('\n', ' ') + '.'
    return f"| {slot} | **{state}** {time.strftime('%b %-d')}: `{run}` | {cell} |"


def draft(*rows: str) -> str:
    return HEAD + '\n' + '\n'.join(rows) + '\n'
