"""The bomb read, the drops read and WAIT in frames (docs/lab.md "Judging a teacher").

**The bomb read** (``scan``, ``bomb_tables``; 2.0.6.0's ``bombsplit.py`` and ``bombrate.py``).  Every bomb of a
read's replays is judged as the exit check judges it (``teacher_check.bomb_fates``: SpoiledBombs' rule, the same
helpers) and split in two kinds: a **wall** bomb (the game's own ``bomb_walls`` of the room held fewer walls when its
slot was freed than when it was laid: a swing in its fuse costs only the predicted kill) and a **weapon** bomb (laid
to kill).  2.0.6.0's tables called a bomb ``spoiled`` when a hit its look-ahead predicted was lost to the sword, and
that joined two things (SpoilWhy, Dec 22: 117 of gen7-walkers/r1's 278 "spoiled" weapon bombs and 121 of r2's 385
were the first): a target **killed first** (the sword or a shot killed it outright before the blast: the kill was
made, the reward charges no spoil) and a bomb **wasted** (what the reward charges as spoiled: the swing made a live
bomb miss a monster it would have caught, which was hit and then flashed through every blast frame it stood in,
stood shoved out of reach, was killed only by a later swing, or split under the sword).  Each bomb carries
``killed_first`` and ``wasted`` (``bomb_fate``, by the first touch of the sword on each target the bomb lost,
``first_touch``; ``lost`` counts the targets by how), ``spoiled`` (either: the old column), ``swing`` (a SWORD or
BEAMS decision in its fuse), ``swings`` (those decisions) and ``charged`` (those made with a predicted target inside
the blast box at the step's start), ``nothing`` (it hurt nothing and opened no wall).  Both are read from the
replay's frames, not the env's ledger, and were checked against it bomb by bomb (``first_touch``): a bomb's own
miss with no swing (its target walked off), which the reward also charges at the bomb's end, is in neither.  The
tables: by room and kind (bombs, killed first, wasted, a swing in the fuse, hurt nothing); the
weapon bombs' swings (charged, and wasted with a charged swing against without); and **weapon bombs a 1,000
visits** by room, so a rate on a handful of bombs shows as one.

**A habit is no effect on one read** (``habit``; SpoilWhy, Dec 22).  One read's waste share is good to about a
point at 1,500 bombs; gen7-walkers/r1's late checkpoints on the same fresh seeds read 12.8%, 22.5% and 21.2%.  So
19% against 25% between two runs was inside one run's drift.  Reads are grouped by run (``RUN:READ`` labels: three
late checkpoints on the same seeds, or two seed blocks), each run's checkpoint-to-checkpoint spread is printed
beside every comparison of runs, and a difference is called an effect only where every read of one run lies beyond
every read of the other, each run read three times (or twice on other seeds).

**The drops read** (``drops``; ``dropsum.py``): a room's winning visits, the hearts dropped and taken, fairies, the
hearts Link came in and left with.

**WAIT in frames** (``waits``): by door, the frames a visit spends in WAIT decisions and their share of the visit's
frames (``teacher_check.wait_frames``), against each reference with the difference's standard error.  Counted by
decisions, a one-frame wait for a Leever to surface read like idling (Waiting, Dec 21)."""

import json
import math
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
    """One evaluation replay's bombs: {'room', 'wall', 'spoiled', 'killed_first', 'wasted', 'lost', 'swing', 'swings',
    'charged', 'predicted', 'landed', 'nothing'} each (the module's rule; ``teacher_check.bomb_fates``' frames and
    helpers; the split by how a target was lost: SpoilWhy's ``load.mechanism``)."""
    # pylint: disable=too-many-locals, import-outside-toplevel
    from ... import _native
    from ..teacher_check import BOMB_SLOTS, _predict, _row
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
        end, stop = x['end'], x['stop']
        predicted = _predict(_native, game, states[end], x['slot']) if end in states else []
        w0, w1 = walls(end), walls(min(stop, last - 1))
        wall = bool(w0 and w1 and w0[0] == w1[0] and w1[1] < w0[1])
        out.append(judge_bomb(row, steps, x, predicted, room, wall)[0])
    return out


def judge_bomb(row, steps: list, bomb: dict, predicted: list, room: str, wall: bool) -> tuple[dict, int]:
    """One laid bomb judged from the frames (the module's rule): (``replay_bombs``' dict, the predicted targets that
    were the bomb's **own miss**: the blast played to its end and never hurt them, and no other weapon touched them).
    ``row(frame)``: the frame's ``teacher_check._row``; ``steps``: the visit's decisions (frame, end, label);
    ``bomb``: {'index' (its BOMB step in ``steps``), 'frame', 'end', 'slot', 'blast', 'blast_end', 'stop'};
    ``predicted``: the slots its look-ahead caught; ``wall``: its blast opened a wall."""
    # pylint: disable=too-many-locals, too-many-branches, too-many-arguments, too-many-positional-arguments
    # pylint: disable=import-outside-toplevel
    from ..teacher_check import BLAST_REACH, SWINGS, _by, _drops, _dying, _monster, _overlaps
    frame, end, slot, blast, blast_end, stop = (bomb['frame'], bomb['end'], bomb['slot'], bomb['blast'],
                                                bomb['blast_end'], bomb['stop'])
    real = []
    for f in range(frame + 1, stop + 1):
        before, after = row(f - 1), row(f)
        for s, damage, killed in _drops(before, after):
            # a kill that leaves another monster in the slot is a split (a Vire's Keese, a Zol's Gels)
            split = (killed and after['type'][s] != before['type'][s] and _monster(after['type'][s])
                     and not _dying(before, s))
            real.append((f, s, killed, _by(before, after, s, damage, killed), split))
    landed = own = 0
    lost = dict.fromkeys(LOST, 0)
    for s in predicted:
        if any(h[1] == s and 'bomb' in h[3] and h[0] > end for h in real):
            landed += 1
            continue
        window = blast_end or stop
        kind = row(end)['type'][s]
        dead = [h for h in real if h[1] == s and h[2] and h[0] > end]
        overlap = ([f for f in range(blast, window + 1) if _overlaps(row(f), slot, s) and row(f)['type'][s] == kind]
                   if blast else [])
        how = None                          # the rule the tables always had: whether the target was lost at all
        if dead and dead[0][0] <= window and (blast is None or dead[0][0] < blast or not overlap):
            if 'bomb' not in dead[0][3]:
                how = 'split' if dead[0][4] else 'killed first'
        elif overlap and all(row(f)['inv'][s] for f in overlap):
            how = 'flash'
        elif not overlap and any(h[1] == s and h[0] > end and ('sword' in h[3] or 'shot' in h[3])
                                 and h[0] <= window for h in real):
            how = 'shoved'
        touches = [h for h in real if h[1] == s and h[0] > end and 'bomb' not in h[3] and h[0] <= window]
        if how is None:
            own += blast_end is not None and not touches
            continue
        # which of the two: by the first touch of another weapon on it after the bomb was laid
        lost[first_touch(how, None if not touches else (touches[0][2], touches[0][4]))] += 1
    killed_first, wasted = bomb_fate(lost)
    fuse_end = blast or stop
    swing_frames = [f for f, _, other in steps[bomb['index'] + 1:]
                    if other.split()[0] in SWINGS and end <= f < fuse_end]

    def inside(at, s):          # _overlaps' box (asm:Bomb_CheckBombOrFireVsMonster) without its blast state
        mx, my = at['x'][s] + (4 if at['attr'][s] & 0x40 else 8), at['y'][s] + 8
        return abs(at['x'][slot] + 8 - mx) < BLAST_REACH and abs(at['y'][slot] + 8 - my) < BLAST_REACH
    charged = sum(any(inside(row(f), s) for s in predicted) for f in swing_frames)
    hit_any = any('bomb' in h[3] and h[0] > end for h in real)
    return {'room': room, 'wall': wall, 'spoiled': killed_first or wasted, 'killed_first': killed_first,
            'wasted': wasted, 'lost': {how: count for how, count in lost.items() if count},
            'swing': bool(swing_frames), 'predicted': len(predicted), 'landed': landed,
            'nothing': not hit_any and not wall, 'swings': len(swing_frames), 'charged': charged}, own


LOST = ('killed first', 'split', 'flash', 'shoved', 'hit, killed later')


def first_touch(how: str, touch: Optional[tuple]) -> str:
    """How a predicted target was lost, by the first touch of the sword or a shot on it after the bomb was laid
    (``touch``: (it killed, it split), None without one): ``killed first`` only where that touch killed it outright;
    a split is ``split``; a touch that did not kill keeps what the frames then showed (``flash``, ``shoved``) or,
    where the target was killed by a later swing, is ``hit, killed later``.  ``how``: what the frames showed alone
    (the tables' rule), kept where no touch is on record.

    Checked against the env's own verdict of every weapon bomb of gen7-walkers r1 and r2 and gen7-goriya r1 and r2
    (SpoilWhy's rescoring through the training env, ``~/zelda/research/spoil-why/data``; job #9976, 3,179 bombs,
    ``spoiled`` equal to 2.0.6.0's stored flag on every one).  By the frames' order alone ("killed before the blast"
    first: SpoilWhy's ``load.mechanism``) 63 of r1's 176 killed-first bombs and 153 of r2's 267 are bombs the reward
    charges to a swing: the swing hit, the target flashed or moved, a later swing killed it.  By the first touch:

        run          weapon   reward: spoiled /   wasted            its swing        killed first
                     bombs    by a swing          (the reward's)    spoils found     (the reward's)
        walkers r1   1,492    182 / 160           173 (160)         159 of 160       105 (1)
        walkers r2   1,525    290 / 270           275 (264)         263 of 270       110 (0)
        goriya r1       89     21 / 21             23 (21)           21 of 21          8 (0)
        goriya r2       73     14 / 14             17 (14)           14 of 14          8 (0)

    The reward's spoils in neither column (21, 26, 0, 0) are mostly the bomb's own misses with no swing."""
    if touch is None:
        return how
    killed, split = touch
    if split:
        return 'split'
    if killed:
        return 'killed first'
    return 'hit, killed later' if how == 'killed first' else how


def bomb_fate(lost: dict) -> tuple[bool, bool]:
    """(killed first, wasted) of a bomb from how its predicted targets were lost ({``LOST``: targets}): **wasted**
    where a swing made the live bomb miss a monster it would have caught (it split under the sword, flashed through
    the blast, was shoved out of reach, or was hit and then killed by a later swing: what the reward charges as
    spoiled); **killed first** where the only losses were clean kills by the sword or a shot (the kill was made: no
    spoil by the reward's rule).  Never both: the waste is the one to count."""
    wasted = any(lost.get(how) for how in LOST if how != 'killed first')
    return bool(lost.get('killed first')) and not wasted, wasted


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


def load_scan(path: Path) -> dict:
    """A scan's file (a read's ``bombs.json``, or 2.0.6.0's ``bombs/LABEL-arrive.json``): {'bombs': {replay: [bomb]}}."""
    path = Path(path)
    path = path / BOMBS if path.is_dir() else path
    return json.loads(path.read_text(encoding='utf-8'))


def load_bombs(path: Path) -> list:
    """The bombs of a scan's file, one list."""
    return [bomb for bombs in load_scan(path)['bombs'].values() for bomb in bombs]


def told_apart(bombs: list) -> bool:
    """Whether a scan tells a target killed first from a bomb wasted (a scan from before Dec 22 has ``spoiled``
    alone, both joined)."""
    return all('wasted' in bomb for bomb in bombs)


def waste(bomb: dict) -> bool:
    """A bomb's waste: ``wasted``; of a scan that does not tell them apart, ``spoiled`` (the kills-first too)."""
    return bool(bomb['wasted'] if 'wasted' in bomb else bomb['spoiled'])


def weapon_totals(bombs: list) -> tuple[int, int]:
    """(weapon bombs, those wasted): the bomb figure of ``tables.judge``."""
    weapon = [b for b in bombs if not b['wall']]
    return len(weapon), sum(waste(b) for b in weapon)


def bomb_counts(bombs: list) -> dict:
    """{(room, 'wall' | 'weapon'): counts} with the 'all' rows: bombs, those with a target killed first, those
    wasted, ``told`` (the bombs whose scan tells the two apart; the others' ``spoiled`` is in ``wasted``), with a
    swing in the fuse, those that hurt nothing; for the weapon bombs their swing decisions, the charged ones, and the
    bombs wasted with a charged swing in the fuse and without."""
    found = defaultdict(lambda: defaultdict(int))
    for bomb in bombs:
        kind = 'wall' if bomb['wall'] else 'weapon'
        for room in (bomb['room'], 'all'):
            cell = found[(room, kind)]
            cell['bombs'] += 1
            cell['spoiled'] += bool(bomb['spoiled'])
            cell['told'] += 'wasted' in bomb
            cell['killed_first'] += bool(bomb.get('killed_first'))
            cell['wasted'] += waste(bomb)
            cell['swing'] += bool(bomb['swing'])
            cell['nothing'] += bool(bomb['nothing'])
            if 'swings' in bomb:                # a scan from before Dec 20 has no swing counts
                cell['counted'] += 1
                cell['swings'] += bomb['swings']
                cell['charged'] += bomb['charged']
                which = 'with' if bomb['charged'] else 'without'
                cell[f'{which}_charged'] += 1
                cell[f'wasted_{which}_charged'] += waste(bomb)
    return {key: dict(cell) for key, cell in found.items()}


def visits_by_room(rows: list) -> dict:
    found = defaultdict(int)
    for row in rows:
        found[room_of(row)] += 1
    return dict(found)


def _share(top: int, bottom: int) -> str:
    return '-' if not bottom else f"{top} of {bottom} ({top / bottom:.0%})"


OLD_SCAN = ("\\* a scan from before Dec 22: a target killed first and a bomb wasted are not told apart, the figure is "
            "both (scan the replays again: `teacher bombs DIR --scan`).")


def bomb_tables(columns: dict, min_reads: int = 3) -> str:
    """The bomb read's tables for ``columns`` ({label: {'bombs': [bomb], 'rows': the read's episode rows or None,
    'by_replay': {replay: [bomb]} or None}}), side by side, and the habit's spread by run (``habit_lines``)."""
    names = list(columns)
    counts = {name: bomb_counts(column['bombs']) for name, column in columns.items()}
    old = {name for name, column in columns.items() if not told_apart(column['bombs'])}
    keys = sorted({key for found in counts.values() for key in found}, key=lambda k: (k[0] == 'all', k))
    lines = ["Bombs by room and kind (wall: its blast opened a bombable wall; weapon: laid to kill).  Killed first: a "
             "target its blast would have caught was killed by the sword or a shot before it (no waste: the kill was "
             "made).  Wasted: the swing made the live bomb miss a monster it would have caught (it split, flashed "
             "through the blast or was shoved out of reach): what the reward charges as spoiled.", '',
             '| room | kind | ' + ' | '.join(f"{n}: bombs, target killed first, wasted, a swing in the fuse, hurt "
                                             f"nothing" for n in names) + ' |', '|---|---|' + '---|' * len(names)]
    for room, kind in keys:
        cells = []
        for name in names:
            c = counts[name].get((room, kind))
            if not c:
                cells.append('-')
                continue
            laid, wasted = c['bombs'], c.get('wasted', 0)
            first = '?' if name in old else f"{c.get('killed_first', 0)} ({c.get('killed_first', 0) / laid:.0%})"
            cells.append(f"{laid}, {first}, {wasted} ({wasted / laid:.0%}){'\\*' if name in old else ''}, "
                         f"{c.get('swing', 0) / laid:.0%}, {c.get('nothing', 0) / laid:.0%}")
        lines.append(f"| {room} | {kind} | " + ' | '.join(cells) + ' |')
    lines += ['', "Weapon bombs' swings (charged: a swing decided with a predicted target inside the blast box):", '',
              '| room | ' + ' | '.join(f"{n}: weapon bombs, with a swing, swing decisions, charged, wasted with a "
                                       f"charged swing, wasted without" for n in names) + ' |',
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
                         f"{_share(c.get('wasted_with_charged', 0), c.get('with_charged', 0))}, "
                         f"{_share(c.get('wasted_without_charged', 0), c.get('without_charged', 0))}"
                         + ('\\*' if name in old else ''))
        lines.append(f"| {room} | " + ' | '.join(cells) + ' |')
    rated = [name for name in names if columns[name].get('rows')]
    if rated:
        visits = {name: visits_by_room(columns[name]['rows']) for name in rated}
        rooms = sorted({room for name in rated for room in visits[name]}
                       | {room for name in rated for room, kind in counts[name] if kind == 'weapon' and room != 'all'})
        lines += ['', "Weapon bombs a 1,000 visits (a share of a handful of bombs is a handful):", '',
                  '| room | ' + ' | '.join(f"{n}: visits, weapon bombs, a 1,000 visits, wasted" for n in rated) + ' |',
                  '|---|' + '---|' * len(rated)]
        totals = {name: [0, 0, 0] for name in rated}
        for room in rooms:
            cells = []
            for name in rated:
                seen = visits[name].get(room, 0)
                c = counts[name].get((room, 'weapon')) or {}
                laid, wasted = c.get('bombs', 0), c.get('wasted', 0)
                for i, value in enumerate((seen, laid, wasted)):
                    totals[name][i] += value
                cells.append(_rate(seen, laid, wasted) + ('\\*' if name in old and laid else ''))
            lines.append(f"| {room} | " + ' | '.join(cells) + ' |')
        lines.append('| all | ' + ' | '.join(_rate(*totals[name]) + ('\\*' if name in old else '')
                                             for name in rated) + ' |')
    if old:
        lines += ['', OLD_SCAN]
    if len(names) > 1:
        lines += [''] + habit_lines(habit(columns, min_reads))
    return '\n'.join(lines)


def _rate(visits: int, laid: int, wasted: int) -> str:
    per = f"{1000 * laid / visits:,.0f}" if visits else '-'
    return f"{visits:,}, {laid:,}, {per}, " + (f"{wasted} ({wasted / laid:.0%})" if laid else '-')


# ------------------------------------------------------------------------------------------------ a habit's spread

def waste_share(column: dict) -> dict:
    """A read's weapon bombs wasted: {'bombs', 'wasted', 'killed_first', 'share', 'se'}; the standard error over the
    replays (the ratio estimator: a visit's bombs are not independent) where the scan is by replay, else binomial."""
    weapon = [b for b in column['bombs'] if not b['wall']]
    laid, wasted = len(weapon), sum(waste(b) for b in weapon)
    share = wasted / laid if laid else math.nan
    by_replay = column.get('by_replay')
    if not laid:
        error = math.inf
    elif by_replay:
        parts = []
        for bombs in by_replay.values():
            mine = [b for b in bombs if not b['wall']]
            if mine:
                parts.append((sum(waste(b) for b in mine) - share * len(mine)) / laid)
        count = len(parts)
        error = math.sqrt(count / (count - 1) * sum(p * p for p in parts)) if count > 1 else math.inf
    else:
        error = math.sqrt(share * (1 - share) / laid)
    return {'bombs': laid, 'wasted': wasted, 'killed_first': sum(bool(b.get('killed_first')) for b in weapon),
            'share': share, 'se': error if math.isfinite(error) else None}


def habit(columns: dict, min_reads: int = 3) -> dict:
    """Whether a difference between runs in the weapon bombs they waste is an effect (SpoilWhy, Dec 22: a habit is
    read on three late checkpoints a run, or two seeds a code, before a difference is called one).  ``columns``:
    {label: column}; a label ``RUN:READ`` puts the read under RUN (its checkpoints on the same seeds, or the runs of
    one code), a bare label is a run of one read.  {'runs': {run: {'reads': {read: ``waste_share``}, 'low', 'high',
    'mean', 'enough'}}, 'pairs': [{'a', 'b', 'diff', 'effect', 'why'}], 'min_reads'}: an effect only where both runs
    have ``min_reads`` reads (3: checkpoints; 2 where the reads are seeds) and every read of one lies beyond every
    read of the other by more than two standard errors of the two nearest."""
    runs: dict = {}
    for label, column in columns.items():
        run, _, read = label.partition(':')
        runs.setdefault(run, {'reads': {}})['reads'][read or 'the read'] = waste_share(column)
    for found in runs.values():
        shares = [r['share'] for r in found['reads'].values() if r['bombs']]
        found.update(low=min(shares, default=math.nan), high=max(shares, default=math.nan),
                     mean=sum(shares) / len(shares) if shares else math.nan, enough=len(shares) >= min_reads)
    pairs, names = [], list(runs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = runs[a], runs[b]
            if math.isnan(x['mean']) or math.isnan(y['mean']):
                continue
            lower, upper = (x, y) if x['mean'] <= y['mean'] else (y, x)
            gap = upper['low'] - lower['high']
            near = [r['se'] or 0.0 for found, edge in ((lower, lower['high']), (upper, upper['low']))
                    for r in found['reads'].values() if r['bombs'] and r['share'] == edge]
            apart = gap > 2 * math.hypot(*near[:2]) if len(near) >= 2 else gap > 0
            if not (x['enough'] and y['enough']):
                why = (f"{a} has {len(x['reads'])} read(s), {b} {len(y['reads'])}: a habit is read on "
                       f"{min_reads} a run before a difference is called an effect")
            elif not apart:
                why = "the runs' reads overlap: the difference is inside the checkpoint-to-checkpoint spread"
            else:
                why = f"every read of one run lies beyond every read of the other (by {100 * gap:.1f} points)"
            pairs.append({'a': a, 'b': b, 'diff': y['mean'] - x['mean'],
                          'effect': bool(x['enough'] and y['enough'] and apart), 'why': why})
    return {'runs': runs, 'pairs': pairs, 'min_reads': min_reads}


def habit_lines(found: dict) -> list:
    """The habit's lines for a table's foot: each run's reads with their standard errors and its spread, then each
    pair of runs: an effect, or not shown and why."""
    what = "checkpoints" if found['min_reads'] >= 3 else "seeds"
    lines = [f"Weapon bombs wasted, read by read (a habit: no difference between runs is an effect on one read; "
             f"{found['min_reads']} {what} a run, labels `RUN:READ=DIR`):"]
    for run, info in found['runs'].items():
        reads = ', '.join(f"{read} {r['share']:.1%}" + ('' if r['se'] is None else f" ± {r['se']:.1%}")
                          + f" of {r['bombs']:,}" for read, r in info['reads'].items() if r['bombs'])
        spread = ('one read, no spread' if len(info['reads']) < 2 else
                  f"spread {info['low']:.1%} to {info['high']:.1%} ({100 * (info['high'] - info['low']):.1f} points)")
        lines.append(f"- {run}: {reads or 'no weapon bombs'}; {spread}")
    for pair in found['pairs']:
        lines.append(f"- {pair['b']} against {pair['a']}: {100 * pair['diff']:+.1f} points; "
                     + ("**an effect**: " if pair['effect'] else "**not shown to be an effect**: ") + pair['why'])
    return lines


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
