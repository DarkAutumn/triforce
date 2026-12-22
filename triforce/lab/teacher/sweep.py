"""A run's checkpoints side by side from the same arrivals, the pick, and its confirmation on fresh seeds (docs/lab.md
"Judging a teacher").

**The sweep** (``checkpoints``, ``load``, ``markdown``): a folder with one read a candidate (``it001274/``, ...,
``final/``; any reads of the same arrivals, two runs of one teacher too), by door: each candidate's wins of its runs,
deaths, p50, p90 and hits, every episode counted (``records``), and its total, the doors summed exactly.

**The pick** (``tables.rank``): in the order, wins and deaths, then time, then the rest; it names the candidates the
noise cannot tell from the pick.

**The confirmation** (``confirm``).  The best of many checkpoints on one set of episodes is partly luck (M27; AGENTS.md
"a number measured on seeds that were not used to choose it"), so the pick and the candidates it is weighed against
(the final, the runners-up) are played again on seeds that took no part in choosing: ``check_fresh`` refuses a
confirmation whose seeds overlap the sweep's.  The pick is ``CONFIRMED`` when no other candidate is clearly better on
the fresh seeds (in the order); the fresh numbers are the ones to quote."""

from pathlib import Path
from typing import Optional

from . import records, stats, tables

CONFIRM = 'confirm'             # a sweep's folder of fresh-seed reads


class SweepError(Exception):
    """A sweep or confirmation that cannot be read as one (the message says why)."""


def checkpoints(run_dir: Path, iterations: Optional[list] = None, last: Optional[int] = None,
                final: bool = True) -> list:
    """[(label, ckpt.pt)] of a run's numbered checkpoints: ``iterations`` (those numbers), else its ``last`` K, else
    all of them; with ``final`` the run's own ``ckpt.pt`` too."""
    run_dir = Path(run_dir)
    found = sorted((int(p.name[2:]), p / 'ckpt.pt') for p in (run_dir / 'checkpoints').glob('it*')
                   if p.name[2:].isdigit() and (p / 'ckpt.pt').is_file())
    if iterations:
        have = dict(found)
        missing = [i for i in iterations if i not in have]
        if missing:
            raise SweepError(f"{run_dir}: no checkpoint of it{', it'.join(str(i) for i in missing)} "
                             f"(it has {', '.join(str(i) for i, _ in found) or 'none'})")
        found = [(i, have[i]) for i in iterations]
    elif last:
        found = found[-last:]
    out = [(f"it{iteration:06d}", path) for iteration, path in found]
    if final:
        if not (run_dir / 'ckpt.pt').is_file():
            raise SweepError(f"{run_dir}: no ckpt.pt (the run's final checkpoint)")
        out.append(('final', run_dir / 'ckpt.pt'))
    if not out:
        raise SweepError(f"{run_dir}: no checkpoint to sweep")
    return out


def load(folder: Path, only: Optional[list] = None) -> dict:
    """{label: Read} of a sweep's folder: every subfolder that holds a read (``confirm/`` is not one)."""
    folder = Path(folder)
    found = {}
    for sub in sorted(p for p in folder.iterdir() if p.is_dir() and p.name != CONFIRM):
        if only and sub.name not in only:
            continue
        if (sub / records.MANIFEST).is_file() or records.family_files(sub):
            try:
                found[sub.name] = records.load(sub, sub.name)
            except records.ReadError:
                continue
    if not found:
        raise SweepError(f"{folder}: no candidate's read (a sweep is a folder of reads, one a candidate)")
    return found


def same_doors(candidates: dict) -> dict:
    """The candidates' rows narrowed to the doors every one of them played, with what was left out."""
    doors = None
    for read in candidates.values():
        have = {row['door'] for row in read.rows}
        doors = have if doors is None else doors & have
    rows = {name: [row for row in read.rows if row['door'] in doors] for name, read in candidates.items()}
    left = sorted({row['door'] for read in candidates.values() for row in read.rows} - doors)
    return {'rows': rows, 'doors': sorted(doors), 'left_out': left}


def sweep(candidates: dict, references: Optional[list] = None, doors: Optional[dict] = None,
          bombs: Optional[dict] = None) -> dict:
    """The candidates side by side: {'candidates' (each a column's line), 'rows' (a door: each candidate's cell),
    'totals', 'pick' (``tables.rank`` over the doors all played), 'notes'}.  ``references``: reads shown beside them
    (the previous teacher, the games), not ranked."""
    references = references or []
    if doors is None:
        doors = records.known_doors(next((read.doors for read in candidates.values() if read.doors), None))
    shared = same_doors(candidates)
    played = {row['door'] for read in candidates.values() for row in read.rows}
    references = [ref.at_doors(played) for ref in references]
    notes = []
    if shared['left_out']:
        notes.append(f"doors not played by every candidate, left out of the pick: {', '.join(shared['left_out'])}")
    blocks = {name: (min(read.seeds()), max(read.seeds())) for name, read in candidates.items() if read.seeds()}
    if len(set(blocks.values())) > 1:
        notes.append("the candidates did not play the same seeds: "
                     + ', '.join(f"{name} {low}-{high}" for name, (low, high) in blocks.items()))
    cells = {name: tables.by_door(read.rows) for name, read in list(candidates.items())
             + [(ref.name, ref) for ref in references]}
    every = sorted({door for found in cells.values() for door in found},
                   key=lambda d: ((doors.get(d) or {}).get('step') is None, (doors.get(d) or {}).get('step') or 0, d))
    rows = []
    for door in every:
        info = {**records.door_label(door), **{k: v for k, v in (doors.get(door) or {}).items() if v is not None}}
        rows.append({'door': door, **info,
                     'cells': {name: tables.cell(found[door], door) for name, found in cells.items()
                               if door in found}})
    return {'candidates': {name: read.describe() for name, read in candidates.items()},
            'references': {ref.name: ref.describe() for ref in references},
            'rows': rows,
            'totals': {name: tables.total(read.rows) for name, read in list(candidates.items())
                       + [(ref.name, ref) for ref in references]},
            'pick': tables.rank(shared['rows'], bombs), 'notes': notes}


def _cell(c: Optional[dict]) -> str:
    if c is None:
        return '-'
    return (f"{c['won']:,}/{c['runs']:,} ({c['rate']:.1%}) d{c['deaths']} {stats.frames(c['p50'])} "
            f"{stats.frames(c['p90'])} {c['hits']:.2f}")


def pick_text(pick: dict) -> list:
    lines = [f"**The pick: {pick['pick']}** ({tables.ORDER})."]
    lines += [f"- out: {name}, {why}" for name, why in pick['out'].items()]
    if pick['level']:
        lines.append(f"- level with the pick within noise: {', '.join(pick['level'])} (it leads them only by its own "
                     f"figures)")
    lines.append("- The best of several on the same episodes is partly luck: confirm it on fresh seeds "
                 "(`teacher confirm`) before it is quoted or shipped.")
    return lines


def markdown(found: dict) -> str:
    names = list(found['candidates']) + list(found['references'])
    lines = ["Each cell: won/runs (rate), deaths, p50, p90 of the winning runs' frames, hits a visit; every episode "
             "counted; a total's p50 and p90 are the doors' summed exactly.", '']
    lines += [f"- {text}" for text in list(found['candidates'].values()) + list(found['references'].values())]
    lines += [f"- Note: {note}" for note in found['notes']]
    lines += ['', '| step | room | from | ' + ' | '.join(names) + ' |', '|---:|---|---|' + '---|' * len(names)]
    for row in found['rows']:
        step = '-' if row.get('step') is None else str(row['step'])
        lines.append(f"| {step} | {row['room']} | {row['entry']} | "
                     + ' | '.join(_cell(row['cells'].get(name)) for name in names) + ' |')
    totals = []
    for name in names:
        t = found['totals'][name]
        totals.append(f"{t['won']:,}/{t['runs']:,} ({t['rate']:.2%}) d{t['deaths']} p50 sum "
                      f"{stats.frames(t['p50_sum'])} p90 sum {stats.frames(t['p90_sum'])} hits {t['hits']:.2f}")
    lines.append('| all | | | ' + ' | '.join(totals) + ' |')
    lines += [''] + pick_text(found['pick'])
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ the confirmation

def check_fresh(chosen_on: dict, fresh: dict):
    """Raises ``SweepError`` unless every fresh read's seeds are disjoint from every seed the choice was made on
    ({name: Read} each): a confirmation on the choosing seeds reads the same episodes again."""
    used = set()
    for read in chosen_on.values():
        used |= read.seeds()
    for name, read in fresh.items():
        seeds = read.seeds()
        again = seeds & used
        if again:
            raise SweepError(f"{name}'s confirmation played seeds {min(again)}-{max(again)} ({len(again):,} of its "
                             f"{len(seeds):,}), which the choice was made on ({min(used)}-{max(used)}): a pick is "
                             f"confirmed on seeds that played no part in choosing it; play it again from another "
                             f"--seed")


def confirm(pick: str, fresh: dict, chosen_on: Optional[dict] = None, bombs: Optional[dict] = None) -> dict:
    """The pick against each other candidate on fresh seeds ({name: Read}): {'pick', 'verdict' ('CONFIRMED' when no
    other is clearly better in the order, else 'NOT CONFIRMED'), 'against': {name: {'standing': 'ahead' | 'level' |
    'behind', 'by', 'judge'}}, 'totals'}.  ``chosen_on``: the reads the pick was chosen on, checked disjoint."""
    if pick not in fresh:
        raise SweepError(f"the pick {pick} has no fresh-seed read (have {', '.join(fresh)})")
    if len(fresh) < 2:
        raise SweepError("a confirmation needs the pick and at least one other candidate on the same fresh seeds")
    if chosen_on is not None:
        check_fresh(chosen_on, fresh)
    shared = same_doors(fresh)
    rows = shared['rows']
    against = {}
    for name in fresh:
        if name == pick:
            continue
        found = tables.judge(rows[pick], rows[name],
                             None if not bombs or pick not in bombs or name not in bombs
                             else (bombs[pick], bombs[name]))
        standing = {'a': 'ahead', 'b': 'behind', None: 'level'}[found['better']]
        against[name] = {'standing': standing, 'by': found['by'], 'judge': found}
    verdict = 'NOT CONFIRMED' if any(a['standing'] == 'behind' for a in against.values()) else 'CONFIRMED'
    return {'pick': pick, 'verdict': verdict, 'against': against, 'doors': len(shared['doors']),
            'left_out': shared['left_out'], 'totals': {name: tables.total(rows[name]) for name in fresh},
            'seeds': {name: [min(read.seeds()), max(read.seeds())] for name, read in fresh.items() if read.seeds()}}


def confirm_markdown(found: dict) -> str:
    pick = found['pick']
    t = found['totals'][pick]
    lines = [f"**{pick}: {found['verdict']}** on fresh seeds ({found['doors']} doors; "
             + ', '.join(f"{name} {low}-{high}" for name, (low, high) in found['seeds'].items()) + ').', '',
             f"- {pick}: {t['won']:,} of {t['runs']:,} ({t['rate']:.2%}), {t['deaths']} deaths, p50 summed "
             f"{stats.frames(t['p50_sum'])}, p90 summed {stats.frames(t['p90_sum'])}, hits {t['hits']:.2f} "
             f"(the numbers to quote)"]
    for name, a in found['against'].items():
        o = found['totals'][name]
        decided = next((s for s in a['judge']['steps'] if s['clear']), None)
        how = 'level within noise on every measure' if decided is None else (
            f"{a['standing']} on {decided['measure']} (z {decided['z']:+.1f})")
        lines.append(f"- against {name}: {o['won']:,} of {o['runs']:,} ({o['rate']:.2%}), {o['deaths']} deaths, p50 "
                     f"summed {stats.frames(o['p50_sum'])}, p90 summed {stats.frames(o['p90_sum'])}, hits "
                     f"{o['hits']:.2f}: the pick is {how}")
    if found['verdict'] == 'NOT CONFIRMED':
        lines.append("- The sweep's margin did not hold on other seeds: take the candidate that is ahead here, or "
                     "the run's final.")
    if found['left_out']:
        lines.append(f"- Note: doors not played by every side, left out: {', '.join(found['left_out'])}")
    return '\n'.join(lines)
