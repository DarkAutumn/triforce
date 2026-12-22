"""The bomb read, the drops read and WAIT in frames (docs/lab.md "Judging a teacher").

**The bomb read** (``scan``, ``bomb_tables``; 2.0.6.0's ``bombsplit.py`` and ``bombrate.py``).  Every bomb of a
read's replays is judged as the exit check judges it (``teacher_check.bomb_fates``: SpoiledBombs' rule, the same
helpers) and split in two kinds: a **wall** bomb (the game's own ``bomb_walls`` of the room held fewer walls when its
slot was freed than when it was laid: a swing in its fuse costs only the predicted kill) and a **weapon** bomb (laid
to kill: spoiled is a real waste).  Each bomb: ``spoiled`` (a hit its look-ahead predicted was lost to the sword),
``swing`` (a SWORD or BEAMS decision in its fuse), ``swings`` (those decisions) and ``charged`` (those made with a
predicted target inside the blast box at the step's start: the swing 2.0.6.0 charges), ``nothing`` (it hurt nothing
and opened no wall).  The tables: by room and kind (bombs, spoiled, a swing in the fuse, hurt nothing); the weapon
bombs' swings (charged, and spoiled with a charged swing against without); and **weapon bombs a 1,000 visits** by
room, so a spoil rate on a handful of bombs shows as one.

**The drops read** (``drops``; ``dropsum.py``): a room's winning visits, the hearts dropped and taken, fairies, the
hearts Link came in and left with.

**WAIT in frames** (``waits``): by door, the frames a visit spends in WAIT decisions and their share of the visit's
frames (``teacher_check.wait_frames``), against each reference with the difference's standard error.  Counted by
decisions, a one-frame wait for a Leever to surface read like idling (Waiting, Dec 21)."""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

from . import stats
from .records import Read, door_label, known_doors

BOMBS = 'bombs.json'
WALLS = re.compile(r"bomb_walls=\[([^\]]*)\]")
WAIT_FLOOR = 0.10           # a WAIT share this much over a reference's (and clear) is flagged (the exit check's floor)


def room_of(row: dict) -> str:
    """A row's room in the owner's notation (``3x59``)."""
    if row.get('level') is not None and row.get('room') is not None:
        return f"{row['level']}x{row['room']:02x}"
    return door_label(row['door'])['room'].rstrip('c')


# ------------------------------------------------------------------------------------------------ the bombs

def replay_bombs(path: str) -> list:
    """One evaluation replay's bombs: {'room', 'wall', 'spoiled', 'swing', 'swings', 'charged', 'predicted',
    'landed', 'nothing'} each (the module's rule; ``teacher_check.bomb_fates``' frames and helpers)."""
    # pylint: disable=too-many-locals, too-many-branches, import-outside-toplevel
    from ... import _native
    from ..teacher_check import BLAST_REACH, BOMB_SLOTS, SWINGS, _by, _drops, _overlaps, _predict, _row
    data = Path(path).read_bytes()
    replay = _native.Replay(data)
    decisions = replay.decisions() if callable(replay.decisions) else replay.decisions
    frames = [int(f) for f in decisions['frame']]
    labels = [c['chosen'][0] for c in replay.choices(1)]
    events = replay.events() if callable(replay.events) else replay.events
    left = next((e['frame'] for e in events if e['type'] == 'room'), None)
    last = min(left, replay.frames) if left is not None else replay.frames
    steps = [(f, frames[i + 1] if i + 1 < len(frames) else last, label)
             for i, (f, label) in enumerate(zip(frames, labels)) if f < last]
    need = sorted({end for _, end, label in steps if label.startswith('BOMB') and end < last})
    if not steps or not need:
        return []
    f0 = steps[0][0]
    player = _native.ReplayPlayer(data)
    player.seek(f0)
    trace = [_row(player.ram())]
    for _ in range(f0, last):
        player.step(1, False)
        trace.append(_row(player.ram()))
    row = lambda f: trace[min(f, last) - f0]     # noqa: E731
    bombs = []
    for index, (frame, end, label) in enumerate(steps):
        if not label.startswith('BOMB') or end not in need:
            continue
        a, b = row(frame), row(end)
        placed = [s for s in BOMB_SLOTS if a['st'][s] not in (0x11, 0x12) and b['st'][s] in (0x11, 0x12)]
        if not placed:
            continue
        slot, blast, blast_end, freed = placed[0], None, None, None
        for f in range(end, last + 1):
            state = row(f)['st'][slot]
            if blast is None and state == 0x13:
                blast = f
            if blast is not None and blast_end is None and state == 0x14:
                blast_end = f
            if (blast is not None and state not in (0x13, 0x14)) or (blast is None and state not in (0x11, 0x12)):
                freed = f
                break
        bombs.append({'index': index, 'frame': frame, 'end': end, 'slot': slot, 'blast': blast,
                      'blast_end': blast_end, 'stop': freed or last})
    if not bombs:
        return []
    cuts = sorted({x['end'] for x in bombs} | {min(x['stop'], last - 1) for x in bombs})
    states = {frame: found[0] for frame, found in _native.replay_cut_states(data, cuts).items()}
    game = _native.Game(look_ahead=False)

    def walls(frame):
        if frame not in states:
            return None
        game.restore(_native.Snapshot.from_state_file(states[frame]))
        found = WALLS.search(game.describe_state())
        at = _row(game.ram())
        return (at['level'], at['room']), (len([w for w in found.group(1).split(',') if w.strip()]) if found else 0)

    out = []
    start = row(f0)
    room = f"{start['level']}x{start['room']:02x}"
    for x in bombs:
        frame, end, slot, blast, blast_end, stop = (x['frame'], x['end'], x['slot'], x['blast'], x['blast_end'],
                                                    x['stop'])
        real = [(f, s, killed, _by(row(f - 1), row(f), s, damage, killed))
                for f in range(frame + 1, stop + 1) for s, damage, killed in _drops(row(f - 1), row(f))]
        spoiled = False
        predicted = _predict(_native, game, states[end], slot) if end in states else []
        landed = 0
        for s in predicted:
            if any(h[1] == s and 'bomb' in h[3] and h[0] > end for h in real):
                landed += 1
                continue
            window = blast_end or stop
            kind = row(end)['type'][s]
            dead = [h for h in real if h[1] == s and h[2] and h[0] > end]
            overlap = ([f for f in range(blast, window + 1) if _overlaps(row(f), slot, s) and row(f)['type'][s] == kind]
                       if blast else [])
            if dead and dead[0][0] <= window and (blast is None or dead[0][0] < blast or not overlap):
                spoiled |= 'bomb' not in dead[0][3]
            elif overlap and all(row(f)['inv'][s] for f in overlap):
                spoiled = True
            elif not overlap:
                spoiled |= any(h[1] == s and h[0] > end and ('sword' in h[3] or 'shot' in h[3]) and h[0] <= window
                               for h in real)
        fuse_end = blast or stop
        swing_frames = [f for f, _, other in steps[x['index'] + 1:]
                        if other.split()[0] in SWINGS and end <= f < fuse_end]

        def inside(at, s, slot=slot):   # _overlaps' box (asm:Bomb_CheckBombOrFireVsMonster) without its blast state
            mx, my = at['x'][s] + (4 if at['attr'][s] & 0x40 else 8), at['y'][s] + 8
            return abs(at['x'][slot] + 8 - mx) < BLAST_REACH and abs(at['y'][slot] + 8 - my) < BLAST_REACH
        charged = sum(any(inside(row(f), s) for s in predicted) for f in swing_frames)
        w0, w1 = walls(end), walls(min(stop, last - 1))
        wall = bool(w0 and w1 and w0[0] == w1[0] and w1[1] < w0[1])
        hit_any = any('bomb' in h[3] and h[0] > end for h in real)
        out.append({'room': room, 'wall': wall, 'spoiled': bool(spoiled), 'swing': bool(swing_frames),
                    'predicted': len(predicted), 'landed': landed, 'nothing': not hit_any and not wall,
                    'swings': len(swing_frames), 'charged': charged})
    return out


def _work(path: str):
    try:
        return path, replay_bombs(path), None
    except Exception as error:      # pylint: disable=broad-except  # a broken replay is counted, not fatal
        return path, [], repr(error)


def scan(folder: Path, out: Optional[Path] = None, procs: int = 12, log=print) -> dict:
    """Judges every bomb of the replays under ``folder`` (a read's ``replays/``) and writes ``out`` (default the
    read's ``bombs.json``): {'replays', 'bombs': {replay: [bomb, ...]}, 'errors'}.  A job: about 2 s a bombing
    replay."""
    import multiprocessing                      # pylint: disable=import-outside-toplevel
    from ...events import write_json_atomic     # pylint: disable=import-outside-toplevel
    from ...jobs import progress                # pylint: disable=import-outside-toplevel
    folder = Path(folder)
    paths = sorted(str(p) for p in folder.rglob('*.tfreplay'))
    if not paths:
        raise FileNotFoundError(f"{folder}: no replays (play the read with --replays)")
    found = {'replays': len(paths), 'bombs': {}, 'errors': {}}
    with multiprocessing.Pool(max(1, min(procs, len(paths)))) as pool:
        for done, (path, bombs, error) in enumerate(pool.imap_unordered(_work, paths, chunksize=8), 1):
            if error:
                found['errors'][path] = error
            elif bombs:
                found['bombs'][path] = bombs
            if done % 200 == 0:
                progress(done, len(paths), unit='replays')
    out = Path(out) if out is not None else folder / BOMBS
    write_json_atomic(out, found)
    log(f"[teacher bombs] {out}: {len(paths):,} replays, {sum(len(v) for v in found['bombs'].values()):,} bombs, "
        f"{len(found['errors'])} errors")
    return found


def load_bombs(path: Path) -> list:
    """The bombs of a scan's file (a read's ``bombs.json``, or 2.0.6.0's ``bombs/LABEL-arrive.json``), one list."""
    path = Path(path)
    path = path / BOMBS if path.is_dir() else path
    found = json.loads(path.read_text(encoding='utf-8'))
    return [bomb for bombs in found['bombs'].values() for bomb in bombs]


def weapon_totals(bombs: list) -> tuple[int, int]:
    """(weapon bombs, those spoiled): the bomb figure of ``tables.judge``."""
    weapon = [b for b in bombs if not b['wall']]
    return len(weapon), sum(bool(b['spoiled']) for b in weapon)


def bomb_counts(bombs: list) -> dict:
    """{(room, 'wall' | 'weapon'): counts} with the 'all' rows: bombs, spoiled, with a swing in the fuse, those that
    hurt nothing; for the weapon bombs their swing decisions, the charged ones, and the bombs spoiled with a charged
    swing in the fuse and without."""
    found = defaultdict(lambda: defaultdict(int))
    for bomb in bombs:
        kind = 'wall' if bomb['wall'] else 'weapon'
        for room in (bomb['room'], 'all'):
            cell = found[(room, kind)]
            cell['bombs'] += 1
            cell['spoiled'] += bool(bomb['spoiled'])
            cell['swing'] += bool(bomb['swing'])
            cell['nothing'] += bool(bomb['nothing'])
            if 'swings' in bomb:                # a scan from before Dec 20 has no swing counts
                cell['counted'] += 1
                cell['swings'] += bomb['swings']
                cell['charged'] += bomb['charged']
                which = 'with' if bomb['charged'] else 'without'
                cell[f'{which}_charged'] += 1
                cell[f'spoiled_{which}_charged'] += bool(bomb['spoiled'])
    return {key: dict(cell) for key, cell in found.items()}


def visits_by_room(rows: list) -> dict:
    found = defaultdict(int)
    for row in rows:
        found[room_of(row)] += 1
    return dict(found)


def _share(top: int, bottom: int) -> str:
    return '-' if not bottom else f"{top} of {bottom} ({top / bottom:.0%})"


def bomb_tables(columns: dict) -> str:
    """The bomb read's three tables for ``columns`` ({label: {'bombs': [bomb], 'rows': the read's episode rows or
    None}}), side by side."""
    names = list(columns)
    counts = {name: bomb_counts(column['bombs']) for name, column in columns.items()}
    keys = sorted({key for found in counts.values() for key in found}, key=lambda k: (k[0] == 'all', k))
    lines = ["Bombs by room and kind (wall: its blast opened a bombable wall; weapon: laid to kill):", '',
             '| room | kind | ' + ' | '.join(f"{n}: bombs, spoiled, a swing in the fuse, hurt nothing" for n in names)
             + ' |', '|---|---|' + '---|' * len(names)]
    for room, kind in keys:
        cells = []
        for name in names:
            c = counts[name].get((room, kind))
            if not c:
                cells.append('-')
                continue
            spoiled, laid = c.get('spoiled', 0), c['bombs']
            cells.append(f"{laid}, {spoiled} ({spoiled / laid:.0%}), {c.get('swing', 0) / laid:.0%}, "
                         f"{c.get('nothing', 0) / laid:.0%}")
        lines.append(f"| {room} | {kind} | " + ' | '.join(cells) + ' |')
    lines += ['', "Weapon bombs' swings (charged: a swing decided with a predicted target inside the blast box):", '',
              '| room | ' + ' | '.join(f"{n}: weapon bombs, with a swing, swing decisions, charged, spoiled with a "
                                       f"charged swing, spoiled without" for n in names) + ' |',
              '|---|' + '---|' * len(names)]
    for room, kind in keys:
        if kind != 'weapon':
            continue
        cells = []
        for name in names:
            c = counts[name].get((room, kind))
            if not c or not c.get('counted'):
                cells.append('-')
                continue
            cells.append(f"{c['counted']}, {c.get('swing', 0)}, {c.get('swings', 0)}, "
                         f"{_share(c.get('charged', 0), c.get('swings', 0))}, "
                         f"{_share(c.get('spoiled_with_charged', 0), c.get('with_charged', 0))}, "
                         f"{_share(c.get('spoiled_without_charged', 0), c.get('without_charged', 0))}")
        lines.append(f"| {room} | " + ' | '.join(cells) + ' |')
    rated = [name for name in names if columns[name].get('rows')]
    if rated:
        visits = {name: visits_by_room(columns[name]['rows']) for name in rated}
        rooms = sorted({room for name in rated for room in visits[name]}
                       | {room for name in rated for room, kind in counts[name] if kind == 'weapon' and room != 'all'})
        lines += ['', "Weapon bombs a 1,000 visits (a share of a handful of bombs is a handful):", '',
                  '| room | ' + ' | '.join(f"{n}: visits, weapon bombs, a 1,000 visits, spoiled" for n in rated) + ' |',
                  '|---|' + '---|' * len(rated)]
        totals = {name: [0, 0, 0] for name in rated}
        for room in rooms:
            cells = []
            for name in rated:
                seen = visits[name].get(room, 0)
                c = counts[name].get((room, 'weapon')) or {}
                laid, spoiled = c.get('bombs', 0), c.get('spoiled', 0)
                for i, value in enumerate((seen, laid, spoiled)):
                    totals[name][i] += value
                cells.append(_rate(seen, laid, spoiled))
            lines.append(f"| {room} | " + ' | '.join(cells) + ' |')
        lines.append('| all | ' + ' | '.join(_rate(*totals[name]) for name in rated) + ' |')
    return '\n'.join(lines)


def _rate(visits: int, laid: int, spoiled: int) -> str:
    per = f"{1000 * laid / visits:,.0f}" if visits else '-'
    return f"{visits:,}, {laid:,}, {per}, " + (f"{spoiled} ({spoiled / laid:.0%})" if laid else '-')


# ------------------------------------------------------------------------------------------------ the drops

def drops(rows: list, rooms: Optional[list] = None) -> dict:
    """{room: the winning visits' drops}: visits, hearts dropped and taken, fairies dropped and taken, bombs dropped
    and taken, mean hearts at entry and at the exit.  ``rooms``: only these (``7x1c``)."""
    found = defaultdict(lambda: defaultdict(float))
    for row in rows:
        room = room_of(row)
        if not row['success'] or (rooms and room not in rooms) or 'dropped' not in row:
            continue
        cell = found[room]
        cell['visits'] += 1
        for kind in ('hearts', 'fairies', 'bombs'):
            cell[f'{kind}_dropped'] += row['dropped'].get(kind, 0)
            cell[f'{kind}_taken'] += row['taken'].get(kind, 0)
        cell['entry'] += row.get('start_health') or 0.0
        cell['exit'] += row.get('health') or 0.0
    return {room: dict(cell) for room, cell in found.items()}


def drops_table(columns: dict, rooms: Optional[list] = None) -> str:
    """The drops read for ``columns`` ({label: episode rows}): a row a room that dropped anything, a line a column."""
    found = {name: drops(rows, rooms) for name, rows in columns.items()}
    every = sorted({room for cells in found.values() for room, c in cells.items()
                    if rooms or c['hearts_dropped'] or c['fairies_dropped'] or c['bombs_dropped']})
    lines = ['| room | read | winning visits | hearts dropped | taken | fairies dropped | taken | bombs dropped | '
             'taken | hearts at entry | at the exit |', '|---|---|---:|---:|---|---:|---|---:|---|---:|---:|']
    for room in every:
        for name in columns:
            c = found[name].get(room)
            if not c:
                lines.append(f"| {room} | {name} | 0 | | | | | | | | |")
                continue

            def taken(kind, c=c):
                dropped = c[f'{kind}_dropped']
                return f"{c[f'{kind}_taken']:.0f} ({c[f'{kind}_taken'] / dropped:.0%})" if dropped else '-'

            lines.append(f"| {room} | {name} | {c['visits']:.0f} | {c['hearts_dropped']:.0f} | {taken('hearts')} | "
                         f"{c['fairies_dropped']:.0f} | {taken('fairies')} | {c['bombs_dropped']:.0f} | "
                         f"{taken('bombs')} | {c['entry'] / c['visits']:.2f} | {c['exit'] / c['visits']:.2f} |")
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ WAIT

wait_top = lambda row: float(row.get('wait_frames') or 0)       # noqa: E731
wait_bottom = lambda row: float(row['frames'])                  # noqa: E731


def waits(candidate: Read, references: list, doors: Optional[dict] = None) -> dict:
    """WAIT in frames by door: {'rows': [{'door', labels, 'cells': {name: {'runs', 'frames' (WAIT frames a visit),
    'share' (of the visit's frames), 'se', 'decisions' (WAIT decisions a visit)}}, 'diffs': {reference: the share's
    difference}, 'flags'}], 'totals'}.  A reference without WAIT on record (the games) has no cell."""
    doors = known_doors(candidate.doors) if doors is None else doors
    sides = [candidate] + [ref for ref in references if any('wait_frames' in row for row in ref.rows)]
    by = {side.name: _by_door(side.rows) for side in sides}
    order = sorted(by[candidate.name], key=lambda d: ((doors.get(d) or {}).get('step') is None,
                                                      (doors.get(d) or {}).get('step') or 0, d))
    rows = []
    for door in order:
        info = {**door_label(door), **{k: v for k, v in (doors.get(door) or {}).items() if v is not None}}
        row = {'door': door, **info, 'cells': {}, 'diffs': {}, 'flags': []}
        for side in sides:
            found = by[side.name].get(door)
            if not found:
                continue
            row['cells'][side.name] = _wait_cell(found)
            if side is not candidate:
                diff = stats.ratio_diff(by[candidate.name][door], found, wait_top, wait_bottom)
                row['diffs'][side.name] = diff
                if stats.clear(diff, WAIT_FLOOR) > 0:
                    row['flags'].append(f"{side.name}: WAIT {diff['a']:.2f} of the frames against {diff['b']:.2f}")
        rows.append(row)
    return {'columns': [side.name for side in sides], 'rows': rows,
            'totals': {side.name: _wait_cell(side.rows) for side in sides}}


def _by_door(rows: list) -> dict:
    found = defaultdict(list)
    for row in rows:
        found[row['door']].append(row)
    return found


def _wait_cell(rows: list) -> dict:
    share, error = stats.ratio(rows, wait_top, wait_bottom)
    count = len(rows)
    return {'runs': count, 'frames': sum(wait_top(r) for r in rows) / count, 'share': share,
            'se': error if error != float('inf') else None,
            'decisions': sum(r.get('waits') or 0 for r in rows) / count}


def waits_table(found: dict, only_flags: bool = False) -> str:
    names = found['columns']
    lines = ["WAIT in frames: each cell the WAIT frames a visit, their share of the visit's frames, and the WAIT "
             "decisions a visit.", '',
             '| step | room | from | ' + ' | '.join(names) + ' | ' +
             ' | '.join(f"Δ share {n}" for n in names[1:]) + (' | ' if names[1:] else '') + 'flags |',
             '|---:|---|---|' + '---|' * (2 * len(names))]

    def cell(c):
        return '-' if c is None else f"{c['frames']:.1f} frames, {c['share']:.1%}, {c['decisions']:.2f}"

    for row in found['rows']:
        if only_flags and not row['flags']:
            continue
        diffs = []
        for name in names[1:]:
            d = row['diffs'].get(name)
            diffs.append('-' if d is None or d['diff'] is None else
                         f"{100 * d['diff']:+.1f}" + ('' if d['se'] is None else f" ± {100 * d['se']:.1f}") + ' points')
        step = '-' if row.get('step') is None else str(row['step'])
        lines.append(f"| {step} | {row['room']} | {row['entry']} | "
                     + ' | '.join([cell(row['cells'].get(n)) for n in names] + diffs)
                     + f" | {'; '.join(row['flags'])} |")
    lines.append('| all | | | ' + ' | '.join([cell(found['totals'][n]) for n in names] + [''] * (len(names) - 1))
                 + ' | |')
    return '\n'.join(lines)
