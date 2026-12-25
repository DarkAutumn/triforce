"""The bomb read over whole games: spoiled bombs a game and a win (docs/lab.md "The bomb read over whole games").

``reads.replay_bombs`` judges an evaluation replay: one room, up to the first room change.  ``game_bombs`` runs the
same rule (``reads.judge_bomb``, ``first_touch``, ``bomb_fate``) over every room visit of a game from power on, and
adds what a whole game needs (SpoilWhy and SpoilCount, Dec 23: the count of 2.0.5.0's 5,000 games):

1. **the loop over the room visits** (the replay's own ``room`` events), the frames traced only while a bomb lives;
2. **the bomb's own miss** (``own_miss``): a monster its look-ahead caught that the blast never hurt and no other
   weapon touched, the bomb played to its end, and the bomb not wasted by a swing;
3. **cut** (``cut``): Link left the room or the game ended before the blast did;
4. **the overworld's rock walls** (``rock``): they are not in the game state's ``bomb_walls``, so the room's secret
   flag set during the bomb's life tells them (asm:Secret_RevealAndFlagTileObj), and such a bomb is a wall bomb;
5. **wall against weapon anchored to the records** (``split_walls``, in the report): a bomb whose blast opened a
   wall is a wall bomb only up to the number its visit's record laid at the wall, so a bomb laid to kill that also
   opened a wall off the route (8x3e) stays a weapon bomb, as the records count it.

A bomb is in one class only: wasted first, then its own miss, then target killed first.  On a one-room replay
``game_bombs`` gives ``replay_bombs``' bombs field for field (tests/test_lab_teacher.py).  ``scan`` writes a line a
game and appends, so a stopped scan is run again as it was; ``report`` makes the tables, with every figure's
standard error over games."""

import json
import math
import random
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Optional

from . import reads

AHEAD_BLIND = {'2x0e', '5x24', '7x1c'}      # Dodongo's and Digdogger's rooms: the look-ahead sees no target there
VISIT_KEYS = ('index', 'step', 'level', 'room', 'in_cave', 'bombs_in', 'bombs_out', 'bombs_used', 'cheated_bombs',
              'bomb_placed', 'bomb_hits', 'bomb_misses', 'wall_bomb_laid', 'wall_bomb_opened', 'wall_bomb_hits',
              'boss_eats')
_KEY = {key: index for index, key in enumerate(VISIT_KEYS)}
SEED = 20261223                             # the sample's seed (the first count's)


def _call(value):
    return value() if callable(value) else value


def game_bombs(path: str, visits: bool = True) -> dict:
    """One replay's bombs, every room visit: {'path', 'seed', 'ending', 'frames', 'cheats', 'bombs': [bomb],
    'visits': [the replay's own visit records that used or were granted a bomb, as ``VISIT_KEYS``]}.  A bomb is
    ``replay_bombs``' dict (its ``wall`` true for a rock wall too) plus 'rock', 'own_miss', 'own' (the targets of
    its own miss), 'cut', 'frame', 'visit', 'step', 'cave', 'walls' (the room's shut bomb walls at the lay and at
    the end)."""
    # pylint: disable=too-many-locals, too-many-branches, too-many-statements, import-outside-toplevel
    from ... import _native
    from ..teacher_check import BOMB_SLOTS, SECRET_FOUND, WORLD_FLAGS, _predict, _row
    data = Path(path).read_bytes()
    replay = _native.Replay(data)
    frames = [int(f) for f in _call(replay.decisions)['frame']]
    labels = [c['chosen'][0] for c in replay.choices(1)]
    events = _call(replay.events)
    total = replay.frames
    out = {'path': path, 'ending': str(_call(replay.ending)), 'frames': total, 'bombs': [], 'visits': []}
    name = Path(path).stem.split('-')[0]
    out['seed'] = int(name) if name.isdigit() else None
    out['cheats'] = {}
    for cheat in _call(replay.cheats):
        out['cheats'][str(cheat[1])] = out['cheats'].get(str(cheat[1]), 0) + int(cheat[2])
    if visits:
        for event in events:
            if event['type'] == 'visit':
                record = event['record']
                if (record.get('bombs_used') or record.get('bomb_placed') or record.get('cheated_bombs')
                        or record.get('wall_bomb_laid')):
                    out['visits'].append([record.get(key) for key in VISIT_KEYS])
    if not frames or not any(label.startswith('BOMB') for label in labels):
        return out
    # the room visits: from each `room` event to the next (a one-room replay has none before it leaves)
    rooms = [e for e in events if e['type'] == 'room' and e['frame'] > frames[0]]
    first = [e for e in events if e['type'] == 'room' and e['frame'] <= frames[0]]
    bounds = [frames[0]] + [e['frame'] for e in rooms] + [total]
    marks = ([first[-1]] if first else [None]) + rooms
    segments = []
    i = 0
    for k, mark in enumerate(marks):
        a, last = bounds[k], bounds[k + 1]
        steps = []
        while i < len(frames) and frames[i] < last:
            if frames[i] >= a:
                steps.append((frames[i], frames[i + 1] if i + 1 < len(frames) else last, labels[i]))
            i += 1
        need = sorted({end for _, end, label in steps if label.startswith('BOMB') and end < last})
        if steps and need:
            segments.append((k, mark, last, steps, need))
    if not segments:
        return out
    player = _native.ReplayPlayer(data)
    game = _native.Game(look_ahead=False)

    def traced(ram):            # replay_bombs' row, with the overworld's room flags beside it
        found = _row(ram)
        found['ow'] = bytes(ram[WORLD_FLAGS:WORLD_FLAGS + 0x80])
        return found

    def to(frame):
        if player.frame < frame:
            player.step(frame - player.frame, False)

    for k, mark, last, steps, need in segments:
        f0 = steps[0][0]
        todo = [(index, frame, end) for index, (frame, end, label) in enumerate(steps)
                if label.startswith('BOMB') and end in need]
        rows, states = {}, {}
        to(f0)
        rows[f0] = traced(player.ram())
        pending = []            # bombs laid and not freed yet: traced frame by frame
        bombs = []
        while todo or pending:
            if not pending:                         # jump to the next BOMB decision
                to(todo[0][1])
                rows[player.frame] = traced(player.ram())
            f = player.frame
            while todo and todo[0][1] <= f:         # BOMB steps starting here
                index, frame, end = todo.pop(0)
                pending.append({'index': index, 'frame': frame, 'end': end, 'slot': None, 'blast': None,
                                'blast_end': None, 'stop': None})
            for x in pending:
                if x['end'] == f and f not in states:
                    states[f] = bytes(player.save_state())
                if x['slot'] is None and f == x['end']:
                    a, b = rows[x['frame']], rows[f]
                    placed = [s for s in BOMB_SLOTS if a['st'][s] not in (0x11, 0x12) and b['st'][s] in (0x11, 0x12)]
                    if not placed:
                        x['stop'] = -1          # no bomb was laid: dropped, as replay_bombs does
                        continue
                    x['slot'] = placed[0]
                if x['slot'] is not None and x['stop'] is None and f >= x['end']:
                    state = rows[f]['st'][x['slot']]
                    if x['blast'] is None and state == 0x13:
                        x['blast'] = f
                    if x['blast'] is not None and x['blast_end'] is None and state == 0x14:
                        x['blast_end'] = f
                    if ((x['blast'] is not None and state not in (0x13, 0x14))
                            or (x['blast'] is None and state not in (0x11, 0x12))):
                        x['stop'] = f
                    elif f >= last:
                        x['stop'] = last
                    if (x['stop'] is not None or f == last - 1) and f not in states:
                        states[f] = bytes(player.save_state())
            done = [x for x in pending if x['stop'] is not None]
            pending = [x for x in pending if x['stop'] is None]
            bombs += [x for x in done if x['stop'] >= 0]
            if (pending or (todo and todo[0][1] <= f + 1)) and f < last:
                player.step(1, False)
                rows[player.frame] = traced(player.ram())
            elif pending:                           # the visit ended with the bomb still there
                for x in pending:
                    x['stop'] = last
                bombs += pending
                pending = []
        if not bombs:
            continue
        bombs.sort(key=lambda x: x['index'])
        top = max(rows)
        row = lambda f, rows=rows, top=top, last=last: rows[min(f, last, top)]     # noqa: E731

        def walls(frame, states=states):
            if frame not in states:
                return None
            game.restore(_native.Snapshot.from_state_file(states[frame]))
            found = reads.WALLS.search(game.describe_state())
            at = _row(game.ram())
            return (at['level'], at['room']), (len([w for w in found.group(1).split(',') if w.strip()]) if found else 0)

        start = rows[f0]
        room = f"{start['level']}x{start['room']:02x}"
        for x in bombs:
            end, stop = x['end'], x['stop']
            predicted = _predict(_native, game, states[end], x['slot']) if end in states else []
            w0, w1 = walls(end), walls(min(stop, last - 1))
            wall = bool(w0 and w1 and w0[0] == w1[0] and w1[1] < w0[1])
            # An overworld rock wall it opened: read from the frames, since Link may be through the hole before the
            # bomb's slot is freed (Level 9's door at ox05).
            laid = row(end)
            at = laid['room'] & 0x7F
            rock = (laid['level'] == 0 and not laid['ow'][at] & SECRET_FOUND
                    and any(row(f)['ow'][at] & SECRET_FOUND for f in range(end + 1, stop + 1)))
            bomb, own = reads.judge_bomb(row, steps, x, predicted, room, wall or rock)
            out['bombs'].append({
                **bomb, 'rock': rock, 'own_miss': bool(own) and not bomb['wasted'], 'own': own,
                'cut': x['blast_end'] is None, 'frame': x['frame'],
                'visit': k if mark is None else mark.get('visit', k), 'step': None if mark is None else mark.get('step'),
                'cave': bool(mark and mark.get('in_cave')), 'walls': [w0[1] if w0 else None, w1[1] if w1 else None]})
    return out


def _work(path: str) -> dict:
    try:
        return game_bombs(path)
    except Exception as error:      # pylint: disable=broad-except  # a broken replay is counted, not fatal
        return {'path': path, 'error': repr(error), 'trace': traceback.format_exc()[-1200:]}


def replays_of(sources: list) -> list:
    """The replays of folders (searched to any depth) and of lists (a text file, a path a line)."""
    paths = []
    for source in sources:
        source = Path(source)
        if source.is_dir():
            paths += sorted(str(p) for p in source.rglob('*.tfreplay'))
        else:
            paths += [line.strip() for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    return paths


def scanned(files: list) -> set:
    """The paths of the games in scan files that exist."""
    done = set()
    for file in files:
        if Path(file).exists():
            with open(file, encoding='utf-8') as lines:
                done |= {json.loads(line)['path'] for line in lines if line.strip()}
    return done


def scan(out: Path, sources: list, sample: Optional[int] = None, seed: int = SEED, skip: Optional[list] = None,
         limit: Optional[int] = None, procs: int = 8, log=print) -> int:
    """Judges every bomb of the whole-game replays of ``sources`` and appends a line a game to ``out``; a game
    already in ``out`` or in a ``skip`` file is not scanned again, ``sample`` scans a random N (by ``seed``) and
    ``limit`` at most N this call.  Returns the replays that could not be read.  A job: about 35 s a game a
    process; ``procs`` 1 scans in this process."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, import-outside-toplevel
    import multiprocessing
    from ...jobs import progress
    paths = replays_of(sources)
    whole = len(paths)
    if not paths:
        raise FileNotFoundError(f"{', '.join(str(s) for s in sources)}: no replays")
    if sample:
        paths = sorted(random.Random(seed).sample(paths, min(sample, len(paths))))
    done = scanned([out] + list(skip or []))
    left = [p for p in paths if p not in done]
    todo = left[:limit]
    log(f"[teacher bombs] {whole:,} replays, {len(paths):,} chosen, {len(paths) - len(left):,} already scanned, "
        f"{len(todo):,} to do, {procs} processes")
    bad = 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(procs, len(todo) or 1))
    pool = multiprocessing.Pool(workers) if workers > 1 else None
    with open(out, 'a', encoding='utf-8') as file:
        for n, found in enumerate(pool.imap_unordered(_work, todo, chunksize=1) if pool else map(_work, todo), 1):
            if found.get('error'):
                bad += 1
                log(f"[teacher bombs] ERROR {found['path']}: {found['error']}")
            else:
                file.write(json.dumps(found) + '\n')
                file.flush()
            if n % 25 == 0 or n == len(todo):
                progress(n, len(todo), unit='games')
    if pool:
        pool.close()
        pool.join()
    log(f"[teacher bombs] done: {len(todo) - bad:,} games written to {out}, {bad} errors")
    return bad


# ------------------------------------------------------------------------------------------------ the report

def load_games(files: list) -> list:
    """The games of scan files, each once."""
    games, seen = [], set()
    for file in files:
        with open(file, encoding='utf-8') as lines:
            for line in lines:
                if line.strip():
                    game = json.loads(line)
                    if game['path'] not in seen:
                        seen.add(game['path'])
                        games.append(game)
    return games


def mean_se(values: list) -> tuple:
    """(mean, its standard error)."""
    n = len(values)
    if not n:
        return float('nan'), float('nan')
    m = sum(values) / n
    if n < 2:
        return m, float('nan')
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n)


def ratio_se(top: list, bottom: list) -> tuple:
    """A share over games (sum of top / sum of bottom) with its standard error by the games (the ratio's
    linearization)."""
    n, b = len(top), sum(bottom)
    if not n or not b:
        return float('nan'), float('nan')
    r = sum(top) / b
    if n < 2:
        return r, float('nan')
    resid = [t - r * x for t, x in zip(top, bottom)]
    return r, math.sqrt(n / (n - 1) * sum(e * e for e in resid)) / b


def record_counts(game: dict) -> dict:
    """A game's bombs by the replay's own visit records: ``used`` = the larger of the bag's falls and the bombs
    placed a visit (a bomb Dodongo swallows in the step it is laid is used, not placed); ``wall`` = those laid at
    the visit's wall; ``weapon`` the rest; ``granted`` = the cheated ones; ``own`` = used less granted."""
    counts = defaultdict(int)
    for visit in game['visits']:
        used = max(visit[_KEY['bombs_used']] or 0, visit[_KEY['bomb_placed']] or 0)
        wall = min(visit[_KEY['wall_bomb_laid']] or 0, used)
        granted = visit[_KEY['cheated_bombs']] or 0
        counts['used'] += used
        counts['wall'] += wall
        counts['weapon'] += used - wall
        counts['granted'] += granted
        counts['own'] += used - granted
        counts['placed'] += visit[_KEY['bomb_placed']] or 0
    return counts


def won(game: dict) -> bool:
    return game['ending'] in ('win', 'success') or '-win' in Path(game['path']).name


def _fmt(pair: tuple, digits: int = 2) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def _pct(pair: tuple) -> str:
    return f"{100 * pair[0]:.1f}% ± {100 * pair[1]:.1f}"


def split_walls(games: list) -> int:
    """Marks every bomb ``as_wall``, as the records split them: a wall bomb is one whose blast opened a wall, up to
    the number the visit's record laid at its wall.  A bomb laid to kill that also opened a wall off the route
    (8x3e) is a weapon bomb, as the records count it.  Returns how many of the scan's wall bombs that makes weapon
    bombs."""
    moved = 0
    for game in games:
        allowed = {v[_KEY['index']]: min(v[_KEY['wall_bomb_laid']] or 0,
                                         max(v[_KEY['bombs_used']] or 0, v[_KEY['bomb_placed']] or 0))
                   for v in game['visits']}
        seen = defaultdict(int)
        for bomb in sorted(game['bombs'], key=lambda b: b['frame']):
            bomb['as_wall'] = False
            if bomb['wall']:
                seen[bomb['visit']] += 1
                bomb['as_wall'] = seen[bomb['visit']] <= allowed.get(bomb['visit'], 0)
                moved += not bomb['as_wall']
    return moved


def report(games: list, name: str, top: int = 10) -> str:
    """The tables of scanned games (Markdown): a game and a win, bombs used by the records, bombs laid by the scan,
    weapon bombs wasted by a swing (the headline), the bomb's own miss, target killed first, their shares of the
    weapon bombs, the headline by room, the wins with nothing cheated against the others, and the scan against the
    replays' own visit records."""
    # pylint: disable=too-many-locals, too-many-statements
    sets = [('all games', games), ('wins', [g for g in games if won(g)])]
    rec = {g['path']: record_counts(g) for g in games}
    lines = []
    P = lines.append        # pylint: disable=invalid-name
    P(f"## {name}: {len(games):,} games scanned, {len(sets[1][1]):,} won\n")
    P('| a game (mean ± SE) | ' + ' | '.join(f'{label} ({len(sel):,})' for label, sel in sets) + ' |')
    P('|---|' + '---:|' * len(sets))

    def line(label, value, digits=2):
        P(f'| {label} | ' + ' | '.join(_fmt(mean_se([value(g) for g in sel]), digits) for _, sel in sets) + ' |')

    moved = split_walls(games)

    def weapon(game):
        return [b for b in game['bombs'] if not b['as_wall']]
    line('bombs used (the records)', lambda g: rec[g['path']]['used'])
    line('· weapon bombs (the records)', lambda g: rec[g['path']]['weapon'])
    line('· wall bombs (the records)', lambda g: rec[g['path']]['wall'])
    line("· Link's own (the records)", lambda g: rec[g['path']]['own'])
    line('· granted (the records)', lambda g: rec[g['path']]['granted'])
    line('bombs laid (the scan)', lambda g: len(g['bombs']))
    line('· weapon bombs (the scan)', lambda g: len(weapon(g)))
    line("· wall bombs (the scan: the blast opened the visit's wall)", lambda g: len(g['bombs']) - len(weapon(g)))
    line('**weapon bombs wasted by a swing**', lambda g: sum(b['wasted'] for b in weapon(g)), 3)
    line("weapon bombs: the bomb's own miss", lambda g: sum(b['own_miss'] for b in weapon(g)), 3)
    line('weapon bombs: target killed first', lambda g: sum(b['killed_first'] for b in weapon(g)), 3)
    line('weapon bombs that hurt nothing', lambda g: sum(b['nothing'] for b in weapon(g)), 3)
    line('(wall bombs whose predicted kill a swing took: not in the headline)',
         lambda g: sum(b['wasted'] for b in g['bombs'] if b['as_wall']), 3)
    P('')
    wasted_all = sum(b['wasted'] for g in games for b in weapon(g))
    if sets[1][1]:
        P(f"Every game's wasted weapon bombs over the wins alone: {wasted_all:,} / {len(sets[1][1]):,} = "
          f"{wasted_all / len(sets[1][1]):.3f} a win bought.\n")
    P('| share of the weapon bombs laid (± SE by games) | ' + ' | '.join(label for label, _ in sets) + ' |')
    P('|---|' + '---:|' * len(sets))
    for label, key in (('**wasted by a swing**', 'wasted'), ("the bomb's own miss", 'own_miss'),
                       ('target killed first', 'killed_first'), ('hurt nothing', 'nothing')):
        P(f'| {label} | ' + ' | '.join(_pct(ratio_se([sum(b[key] for b in weapon(g)) for g in sel],
                                                      [len(weapon(g)) for g in sel])) for _, sel in sets) + ' |')
    P('')
    for label, sel in sets:             # the headline by room
        by = defaultdict(lambda: defaultdict(int))
        for game in sel:
            for bomb in weapon(game):
                by[bomb['room']]['bombs'] += 1
                by[bomb['room']]['wasted'] += bomb['wasted']
        rooms = sorted(by, key=lambda r, by=by: -by[r]['wasted'])[:top]
        P(f'**Wasted by a swing, by room, {label}** (the {top} rooms with the most a game):\n')
        P('| room | wasted a game ± SE | weapon bombs a game | wasted share |')
        P('|---|---:|---:|---:|')
        for room in rooms:
            per = [sum(b['wasted'] for b in weapon(g) if b['room'] == room) for g in sel]
            laid = by[room]['bombs']
            P(f"| {room} | {_fmt(mean_se(per), 3)} | {laid / len(sel):.2f} | {by[room]['wasted'] / laid:.0%} |")
        rest = sum(c['wasted'] for r, c in by.items() if r not in rooms)
        P(f"| every other room | {rest / max(len(sel), 1):.3f} | | |\n")
    wins = sets[1][1]                   # wins with nothing cheated
    clean = [g for g in wins if not g['cheats'] and rec[g['path']]['granted'] == 0]
    other = [g for g in wins if g not in clean]

    def waste(sel):
        return _fmt(mean_se([sum(b['wasted'] for b in weapon(g)) for g in sel]), 3)
    P(f"**Wins with nothing cheated** ({len(clean):,}): wasted by a swing {waste(clean)} a win, weapon bombs "
      f"{_fmt(mean_se([len(weapon(g)) for g in clean]))}; **the other wins** ({len(other):,}): {waste(other)}, "
      f"{_fmt(mean_se([len(weapon(g)) for g in other]))}.\n")
    # the scan against the records
    same = sum(len(g['bombs']) == rec[g['path']]['placed'] for g in games)
    visits = laid_same = wall_same = compared = ahead_same = none_scan = none_rec = 0
    for game in games:
        by = defaultdict(lambda: [0, 0, 0])
        for bomb in game['bombs']:
            by[bomb['visit']][0] += 1
            by[bomb['visit']][1] += bomb['wall']
            by[bomb['visit']][2] += bomb['predicted'] == 0
        seen = set()
        for v in game['visits']:
            placed = v[_KEY['bomb_placed']] or 0
            used = max(v[_KEY['bombs_used']] or 0, placed)
            s = by.get(v[_KEY['index']], [0, 0, 0])
            seen.add(v[_KEY['index']])
            visits += 1
            laid_same += placed == s[0]
            wall_same += min(v[_KEY['wall_bomb_laid']] or 0, used) == s[1]
            room = f"{v[_KEY['level']]}x{str(v[_KEY['room']])[2:]}"
            if placed and placed == s[0] and room not in AHEAD_BLIND:
                compared += 1
                ahead_same += (v[_KEY['bomb_misses']] or 0) == s[2]
                none_scan += s[2]
                none_rec += v[_KEY['bomb_misses']] or 0
        visits += len([i for i in by if i not in seen])
    scan_wall = sum(b['wall'] for g in games for b in g['bombs'])
    tool_wasted = sum(b['wasted'] for g in games for b in g['bombs'] if not b['wall'])
    P("**The scan against the replays' own visit records:**\n")
    P(f"- Bombs laid: the same count in {same:,} of {len(games):,} games; scan {sum(len(g['bombs']) for g in games):,}, "
      f"records placed {sum(rec[g['path']]['placed'] for g in games):,}, records used "
      f"{sum(rec[g['path']]['used'] for g in games):,} (a bomb Dodongo swallows in the step it is laid is used, not "
      f"placed). By visit: {laid_same:,} of {visits:,} visits with a bomb agree.")
    P(f"- Wall bombs: scan {scan_wall:,} (the blast opened a wall), records {sum(rec[g['path']]['wall'] for g in games):,} "
      f"(laid at the visit's wall); the same in {wall_same:,} of {visits:,} visits. {moved:,} bombs whose blast "
      f"opened a wall beyond the record's count are counted as weapon bombs here (the tool's own rule calls them wall "
      f"bombs; by it the headline would be {tool_wasted / max(len(games), 1):.3f} a game instead of "
      f"{sum(b['wasted'] for g in games for b in weapon(g)) / max(len(games), 1):.3f}).")
    P(f"- The look-ahead: bombs that caught nothing by the scan's prediction {none_scan:,}, by the build's own look-ahead "
      f"at the lay {none_rec:,}; the same number in {ahead_same:,} of {compared:,} visits (Dodongo's and Digdogger's "
      f"rooms left out: the look-ahead is blind there).")
    return '\n'.join(lines) + '\n'
