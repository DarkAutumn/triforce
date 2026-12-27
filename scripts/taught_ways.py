#!/usr/bin/env python3
"""Two ways the last version's games hardly show, taught by script (Dec 26, for 2.1.0.0): 0x31's screen wrap and 9x10's block pushed
from the corridor. Starts on the way itself, and the way played out as demonstrations; both from real games' machines.

**Why.** 0:0x31 from N to E (step 194) is shorter by the screen wrap: S along the W side to Y ``$75``, CLIP W, out E. The
task's `clips: {wrap_ways: true}` offers it and the network never took it (0 of 1,000 runs from its own arrivals): every
demonstration of that step walks across, and he never stands where CLIP W is offered. 9:0x10 (the Reverse C, step 256)
is left by the stairs its block reveals. Pushed E from inside the C, the nearest side, the block shuts the corridor to
the stairs; pushed W from the corridor the way is straight, about 50 frames shorter. `reward.push_trip` aims at the
shorter trip's side; he finds the W push in 1 visit of 40 (~/zelda/research/handoff/Ox1e.md).

    taught_ways.py wrap HARVEST --out DIR [--jobs 8]
    taught_ways.py push SET.jsonl [SET.jsonl ...] --out DIR [--starts 400] [--part I/K] [--jobs 8]
    taught_ways.py demos --work WORK --name NAME --wrap DIR --out DIR [--jobs 8]

**wrap**: every harvested arrival at 0x31 from N is reset exactly in ow-ghini's task and walked. Two starts an arrival,
phase kind ``wrap``: a decision on the way S along the W side, and one at the W edge on a drawn row of those that offer
CLIP W (Y ``$75`` to ``$9D``), so he meets the wrap early. The whole way (S, W, CLIP W, E) without a hit is a
demonstration: ``DIR/mined-0_31n.npz``, in place of the walks across.

**push**: games of a training set that cleared 9x10 are played by their recorded decisions through the wizzrobe task,
the RAM checked before each, up to the first decision after the last kill with the block unpushed; kept where the whole
trip's side is W and the script is out by the stairs in fewer frames than the game was. Phase kind ``push``: that moment, and in a third of the games a
decision on its way before the push (the corridor among them).

**demos**: the finished corpus of a rewrite (``triforce.demo_rewrite finish``, WORK/NAME) copied to ``--out`` with both
ways in it: ``mined-0_31n.npz`` from ``--wrap`` (a ``wrap`` build), and ``mined-9_10s.npz`` made again: each kept visit's
own decisions to the last kill, and on while a drop he will take still lies, then the scripted trip to the stairs. Where
the visit's own way out was as fast, or the script finds none, the fight alone is kept, and a visit whose shorter side is E is kept whole.
``mined-demos.json`` says so in the two steps' rows (``taught``).

**The script** plays the env's own actions, each tried and taken back first (``Env.save``, ``Env.load``): of the MOVEs the one
that leaves the shortest rest (frames spent and the walk still to go at 1.5 pixels a frame) without a hit; in 9x10, whose
Bubbles stay, a search over the moves and waits for the shortest way without a hit. A Bubble's touch is allowed there and
costs what it costs in frames: it takes no health, and the sword it blocks for 160 frames has nothing to do in the
emptied room, in the cellar with the silver arrow behind it, or on the way back. Nothing is written into the
machine.

The starts are phase tracks (``env::curriculum`` "Phase starts"; ``<DIR>/<family>/<door>~phase-<kind><...>``), an input of
a trajectories snapshot (``scripts/experiments/r40_tracks.py audit`` and ``compose --add``). Each says in ``source``
which game or arrival it comes from and which console timing played it."""
import argparse
import collections
import heapq
import json
import random
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

ROUTE = 'd3first'
LINK_X, LINK_Y, INVINCIBLE, CURSE_LONG, CURSE = 0x70, 0x84, 0x4F0, 0x4C, 0x52E
BLOCK_X, BLOCK_Y, BLOCK_TYPE, BLOCK_STATE, BLOCK_DIR, WEST = 0x7B, 0x8F, 0x35A, 0xB7, 0xA3, 2   # the push block's slot, $0B
ALL_DEAD, PUSHABLE = 0x34D, 0x68
HEARTS, PARTIAL = 0x66F, 0x670
BOMBS, BOMB_MAX = 0x658, 0x67C
STEPS = {'N': (0, -1), 'S': (0, 1), 'E': (1, 0), 'W': (-1, 0)}
DURATIONS = (32, 16, 8, 4)
STRIDES = [f'MOVE {d} {n}' for n in (16, 8) for d in 'NSWE'] + ['WAIT N 8', 'WAIT N 16']
SHUFFLES = [f'MOVE {d} 4' for d in 'NSWE'] + ['MOVE W 32']
SPEED = 1.5                             # pixels a frame
SLACK = 3                               # frames a decision more is worth
NEAR = 40                               # frames: this near its goal a search takes the short steps too
PRESS = 16                              # frames of pressing before a push block moves
GAMES_A_START = 1.9                     # games read for a start: in 1 of 7 E is the shorter side, in 2 of 5 the script no faster
EXPANSIONS = 1200                       # states a search looks on from
WRAP_FAMILY, WRAP_DOOR, WRAP_ROWS = 'ow-ghini', '0_31n', (0x75, 0x7D, 0x85, 0x8D, 0x95, 0x9D)
OPEN_X = 0x20                           # 0x31: the trees begin a tile E of Link here, the way S is open
PUSH_FAMILY, PUSH_DOOR, PUSH_STEP, PUSH_ROOM = 'wizzrobe', '9_10s', 256, (9, 0x10, False)
STAIRS = (26, 4)                        # the tile the pushed block's stairs come up on


class Off(Exception):
    """A way that could not be played (the message says why)."""


def at(ram) -> tuple:
    return int(ram[LINK_X]), int(ram[LINK_Y])


def hurt(before, after, health: float, now: float) -> bool:
    """A hit or a Bubble's touch between two machines."""
    return now < health or any(after[a] > before[a] for a in (INVINCIBLE, CURSE_LONG, CURSE))


def harmed(before, after) -> bool:
    """Health lost between two machines; a Bubble's touch takes none."""
    held = lambda ram: ((ram[HEARTS] & 0x0F) << 8) + ram[PARTIAL]
    return held(after) < held(before)


class Way:
    """An episode being scripted: the env, the observation of its next decision and the decisions so far (observation,
    action text)."""

    def __init__(self, env, obs: dict):
        self.env, self.obs, self.rows, self.info, self.ended = env, obs, [], {}, False

    def play(self, text: str) -> None:
        self.rows.append((self.obs, text))
        self.obs, _, terminated, truncated, self.info = self.env.step(text)
        self.ended = terminated or truncated

    def step(self, texts: list, rest) -> None:
        """Plays the action of ``texts`` that leaves the least to do: its own frames and ``rest(ram)``, the frames still
        to walk after it (None: not this one); the longest of those within ``SLACK`` frames of the least, as a player
        walks. One that ends the episode counts only as a success."""
        from triforce.demos import action_indices, legal    # pylint: disable=import-outside-toplevel
        env = self.env
        saved, before, health = env.save(), bytes(env.state.ram), float(env.state.health)
        start, safe = int(env.snapshot().total_frames), []
        for text in [t for t in texts if legal(env.mask, action_indices(t))]:
            _, _, terminated, truncated, info = env.step(text)
            ram = bytes(env.state.ram)
            ended = terminated or truncated
            left = rest(ram) if not ended else 0 if info.get('outcome') == 'success' else None
            if left is not None and not hurt(before, ram, health, float(env.state.health)):
                # The way out's frames hold the change of rooms: it is taken as soon as it is there.
                frames = 0 if ended else int(env.snapshot().total_frames) - start
                safe.append((frames + left, frames, text))
            env.load(saved)
        if not safe:
            raise Off(f'no safe step at {at(before)}')
        least = min(safe)[0]
        self.play(max((s for s in safe if s[0] <= least + SLACK), key=lambda s: s[1])[2])

    def success(self) -> bool:
        return self.ended and self.info.get('outcome') == 'success'


def moves(ways: str) -> list:
    return [f'MOVE {d} {n}' for n in DURATIONS for d in ways]


# ------------------------------------------------------------------------------------------------ 0x31's wrap

def down_to(way: Way, row: int, before_each=None) -> None:
    """S along the W side to about Y ``row``, then W, the turn taking him onto the nearest row, to the edge where CLIP W is
    legal."""
    from triforce.demos import action_indices, legal        # pylint: disable=import-outside-toplevel
    clip, down = action_indices('CLIP W'), False
    for _ in range(60):
        x, y = at(way.env.state.ram)
        down = down or row - y <= 6
        if down and legal(way.env.mask, clip):
            return
        if before_each is not None:
            before_each(way)
        if down:
            way.step(moves('W'), lambda ram, x=x: at(ram)[0] / SPEED if at(ram)[0] < x and at(ram)[1] in WRAP_ROWS else None)
        else:
            try:
                way.step(moves('S'), lambda ram, y=y: (row - at(ram)[1]) / SPEED if y < at(ram)[1] <= row else None)
            except Off:         # over the first column of trees, where 2.0.6.1 comes in: W beside it, then on S
                way.step(moves('W'), lambda ram, x=x: (at(ram)[0] - OPEN_X) / SPEED if OPEN_X <= at(ram)[0] < x else None)
        if way.ended:
            raise Off(f"ended on the way down ({way.info.get('ending')})")
    raise Off('never at the edge')


def wrap_out(way: Way) -> None:
    """CLIP W and out by the E edge."""
    way.step(['CLIP W'], lambda ram: 0 if at(ram)[0] >= 0x80 else None)
    for _ in range(12):
        if way.ended:
            break
        way.step(moves('E'), lambda ram: (0x100 - at(ram)[0]) / SPEED)
    if not way.success():
        raise Off(f"the wrap did not go out E ({way.info.get('ending')})")


def exact_env(family: str, timing: str = ''):
    """The family's task as training plays it, its states loaded exactly and nothing drawn; on the console timing of
    today (``_native.ZCORE_TIMING``), or on ``timing``, a recording's, where its own decisions are played first."""
    from triforce import _native                            # pylint: disable=import-outside-toplevel
    from triforce.visit_index import demo_env              # pylint: disable=import-outside-toplevel
    env = demo_env(family, ROUTE, timing or _native.ZCORE_TIMING)
    env.set_clips_allowed(True)
    return env


def write_start(folder: Path, name: str, door: str, kind: str, point, entry, source: dict, crafted: str) -> None:
    from triforce import _native                            # pylint: disable=import-outside-toplevel
    track = folder / name
    track.mkdir(parents=True)                               # one start, one folder: never written over
    (track / '0000.state').write_bytes(point.state_file())
    (track / 'entry.state').write_bytes(entry.state_file())
    game = _native.Game(seed=0)
    health = float(game.restore(point).health)
    (track / 'trajectory.json').write_text(json.dumps({
        'start_state': f'{ROUTE}_{door}_0', 'success': True, 'phase': kind, 'ending': None, 'steps': 1, 'actions': [],
        'health': health, 'source': {'timing': _native.ZCORE_TIMING, **source}, 'crafted': crafted}, indent=1),
        encoding='utf-8')


def _wrap(task: tuple) -> dict:
    """One arrival: its starts written, its whole way's rows."""
    path, out, draw = task
    try:
        rng = random.Random(f'{draw}:{path.name}')
        env = exact_env(WRAP_FAMILY)
        begin = lambda: Way(env, env.reset(seed=0, options={'start_state': str(path)})[0])
        way = begin()
        entry, points = env.snapshot(), []
        down_to(way, WRAP_ROWS[0], lambda w: points.append((env.snapshot(), at(env.state.ram))))
        decisions = len(way.rows)
        wrap_out(way)
        rows, frames = way.rows, int(env.snapshot().total_frames)
        row = rng.choice(WRAP_ROWS)
        edge = begin()
        down_to(edge, row)
        starts = [('edge', env.snapshot(), at(env.state.ram)), ('side', *rng.choice(points[1:] or points))]
        seed = path.stem.rsplit('_h', 1)[1]
        for where, point, spot in starts:
            write_start(Path(out) / WRAP_FAMILY, f'{ROUTE}_{WRAP_DOOR}_0~phase-wrap-{where}-{seed}', WRAP_DOOR, 'wrap', point,
                        entry, {'arrival': path.name, 'where': where, 'link': spot},
                        f'0x31 from N, Link on the way to the screen wrap (scripts/taught_ways.py wrap): {path.name} reset '
                        f'exactly and walked by the env\'s own actions; nothing written after the reset')
        return {'arrival': path.name, 'rows': rows, 'frames': frames, 'to_the_edge': decisions, 'row': starts[0][2][1]}
    except (Off, ValueError) as why:
        return {'arrival': path.name, 'dropped': str(why)}


def save_rows(path: Path, ways: list, family: str) -> int:
    from triforce.demos import action_indices, demo_arrays, write_demos    # pylint: disable=import-outside-toplevel
    from triforce.visit_index import task_switches          # pylint: disable=import-outside-toplevel
    rows = [row for rows in ways for row in rows]
    write_demos(path, demo_arrays([obs for obs, _ in rows], [action_indices(text) for _, text in rows]),
                task_switches(family, ROUTE))
    return len(rows)


def pooled(fn, tasks: list, processes: int, unit: str) -> list:
    from triforce import jobs                               # pylint: disable=import-outside-toplevel
    done = []
    with Pool(processes) as pool:
        for row in pool.imap(fn, tasks):
            done.append(row)
            jobs.progress(len(done), len(tasks), unit)
    return done


def report(out: Path, name: str, summary: dict, rows: list) -> int:
    from triforce.provenance import code_commit             # pylint: disable=import-outside-toplevel
    summary = {**summary, 'commit': code_commit(), 'dropped': dict(collections.Counter(
        r['dropped'] for r in rows if 'dropped' in r).most_common())}
    (out / name).write_text(json.dumps({**summary, 'each': rows}, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))
    return 0


def wrap(args) -> int:
    paths = sorted(args.harvest.glob(f'{WRAP_FAMILY}/{ROUTE}_{WRAP_DOOR}_h*.state'))
    if not paths:
        raise SystemExit(f'{args.harvest} holds no arrival at {WRAP_DOOR}')
    done = pooled(_wrap, [(p, args.out, args.seed) for p in paths], args.jobs, 'arrivals')
    ways = [r.pop('rows') for r in done if 'rows' in r]
    rows = save_rows(args.out / f'mined-{WRAP_DOOR}.npz', ways, WRAP_FAMILY)
    frames = [r['frames'] for r in done if 'frames' in r]
    return report(args.out, 'wrap.json', {
        'arrivals': len(paths), 'visits': len(ways), 'rows': rows, 'mean_frames': sum(frames) / max(1, len(frames)),
        'edge_rows': dict(sorted(collections.Counter(hex(r['row']) for r in done if 'row' in r).items()))}, done)


# ------------------------------------------------------------------------------------------------ 9x10's push

def grid(ram) -> list:
    return [bytearray(ram[0xD30 + c * 22:0xD30 + c * 22 + 22]) for c in range(32)]


def field(tiles: list, goal: tuple) -> dict:
    """Tiles to walk to ``goal`` from every tile of the floor (Link's corner; his feet are the lower row)."""
    free = lambda c, r: 4 <= c <= 26 and 3 <= r <= 16 and tiles[c][r + 1] < 0x78 and tiles[c + 1][r + 1] < 0x78
    dist, queue = {goal: 0}, collections.deque([goal])
    while queue:
        c, r = queue.popleft()
        for dx, dy in STEPS.values():
            to = (c + dx, r + dy)
            if to not in dist and free(*to):
                dist[to] = dist[(c, r)] + 1
                queue.append(to)
    return dist


class Block:
    """9x10's unpushed block: the spot of each push, the floor before it and after it."""

    def __init__(self, ram):
        self.tiles = grid(ram)
        self.c, self.r = ram[BLOCK_X] // 8, (ram[BLOCK_Y] - 0x40) // 8
        self.me = round(ram[LINK_X] / 8), round((ram[LINK_Y] - 0x3D) / 8)

    def spot(self, way: str) -> tuple:
        return {'N': (self.c, self.r + 1), 'S': (self.c, self.r - 2), 'E': (self.c - 2, self.r), 'W': (self.c + 2, self.r)}[way]

    def after(self, way: str) -> list:
        dx, dy = STEPS[way]
        tiles, square = [bytearray(t) for t in self.tiles], [(i, j) for i in (0, 1) for j in (0, 1)]
        for i, j in square:
            tiles[self.c + i][self.r + j] = 0x74
        for i, j in square:
            tiles[self.c + 2 * dx + i][self.r + 2 * dy + j] = 0xB0
        return tiles

    def trips(self) -> dict:
        """The whole trip in tiles by each side: the walk, the press (3) and the longer of the block's slide (6) and the
        walk to the stairs, as `zelda::objectives` `shortest_push` counts it."""
        out = {}
        for way in STEPS:
            to = field(self.tiles, self.spot(way)).get(self.me)
            on = field(self.after(way), STAIRS).get(self.spot(way))
            if to is not None and on is not None:
                out[way] = to + 3 + max(on, 6)
        return out


def cleared(ram) -> bool:
    """Every monster of 9x10 dead and its block unpushed."""
    return ram[0x12] == 5 and ram[ALL_DEAD] != 0 and ram[BLOCK_TYPE] == PUSHABLE and ram[BLOCK_STATE] == 0


def tiles_left(dist: dict, ram) -> Optional[float]:
    """The tiles from Link's corner, between grid points too, to ``dist``'s goal; None off its floor."""
    x, y = ram[LINK_X] / 8, (ram[LINK_Y] - 0x3D) / 8
    near = [(int(x) + i, int(y) + j) for i in (0, 1) for j in (0, 1)]
    return min((dist[t] + abs(x - t[0]) + abs(y - t[1]) for t in near
                if t in dist and abs(x - t[0]) < 1 and abs(y - t[1]) < 1), default=None)


def moved(ram) -> bool:
    """The block pushed, sliding or arrived."""
    return ram[BLOCK_TYPE] != PUSHABLE or ram[BLOCK_STATE] != 0


def search(way: Way, rest, arrived) -> None:
    """Plays the shortest safe way to where ``arrived(ram)`` or out of the room: a search over the env's own steps (weighted
    A*, ``rest(ram)`` the frames still to walk, None where the way may not lead), since the Bubbles left in the room shove
    him about."""
    from triforce.demos import action_indices, legal        # pylint: disable=import-outside-toplevel
    env, begin = way.env, way.env.save()
    zero = int(env.snapshot().total_frames)
    # (estimate, order, path, the state its last step is played from, whether it is there)
    heap, seen, order = [(0, 0, (), begin, False)], set(), 0
    for _ in range(EXPANSIONS):
        if not heap:
            break
        _, _, path, saved, there = heapq.heappop(heap)
        if there:
            env.load(begin)
            for text in path:
                way.play(text)
            return
        env.load(saved)
        if path:
            env.step(path[-1])
            saved = env.save()
        before, start = bytes(env.state.ram), int(env.snapshot().total_frames)
        for text in STRIDES + (SHUFFLES if (rest(before) or 0) < NEAR else []):
            if not legal(env.mask, action_indices(text)):
                continue
            _, _, terminated, truncated, info = env.step(text)
            ram, frames = bytes(env.state.ram), int(env.snapshot().total_frames)
            env.load(saved)
            ended = terminated or truncated
            left = rest(ram) if not ended else 0 if info.get('outcome') == 'success' else None
            key = (ram[LINK_X] // 8, ram[LINK_Y] // 8, frames // 12, ended)
            if left is None or harmed(before, ram) or key in seen:
                continue
            seen.add(key)
            order += 1
            # The way out's own frames hold the change of rooms: it is as long as the way to it.
            estimate = (start if ended else frames) - zero + 1.2 * left + SLACK * (len(path) + 1)
            heapq.heappush(heap, (estimate, order, (*path, text), saved, ended or arrived(ram)))
    env.load(begin)
    raise Off('no safe way found')


def push_west(way: Way) -> None:
    """To the corridor's side of the block, the push W, and on to the stairs."""
    block = Block(way.env.state.ram)
    to, on = field(block.tiles, block.spot('W')), field(block.after('W'), STAIRS)

    def before_it(ram):
        if moved(ram):
            return 0 if ram[BLOCK_DIR] == WEST else None
        left = tiles_left(to, ram)
        return None if left is None else left * 8 / SPEED + PRESS

    def after_it(ram):
        left = tiles_left(on, ram)
        return None if left is None else left * 8 / SPEED

    search(way, before_it, moved)
    search(way, after_it, lambda ram: False)
    if not way.success():
        raise Off(f"not out by the stairs ({way.info.get('ending')})")


def own_frames(env, actions) -> int:
    """The frames ``actions``, the game's own decisions from here, take to the way out; the env is put back."""
    saved, begun = env.save(), int(env.snapshot().total_frames)
    for action in actions:
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    frames = int(env.snapshot().total_frames) - begun
    if not (terminated or truncated) or info.get('outcome') != 'success':
        raise Off(f"the game's own way out does not end in one ({info.get('ending')})")
    env.load(saved)
    return frames


def _push(task: tuple) -> dict:
    """One game: its last kill's moment in 9x10, the scripted push from it, and the start."""
    from open_wall_starts import recorded                   # pylint: disable=import-outside-toplevel,import-error
    from triforce import _native                            # pylint: disable=import-outside-toplevel
    path, seed, index, out, draw, corridor = task
    row = {'seed': seed, 'visit': index}
    try:
        data = path.read_bytes()
        replay = _native.Replay(data)
        _, record, _, decisions = recorded(replay, index)
        arrival = next((a for a in _native.replay_arrivals(data) if a['index'] == index), None)
        if arrival is None or arrival['entry'] != 'S':
            raise Off('no arrival of the visit from S')
        player, env = _native.ReplayPlayer(data), exact_env(PUSH_FAMILY, replay.meta.get('timing', 'V1'))
        player.seek(decisions[0][0])
        with tempfile.TemporaryDirectory(prefix='push-') as folder:
            start = Path(folder) / f'{ROUTE}_{PUSH_DOOR}_h{seed}_{index}.state'
            start.write_bytes(arrival['state'])
            obs, _ = env.reset(seed=1, options={'start_state': str(start)})
        entry = env.snapshot()
        for k, (frame, action) in enumerate(decisions):
            player.step(frame - player.frame)
            ram = bytes(env.state.ram)
            if ram != bytes(player.ram()):
                raise Off('left the recording')
            if cleared(ram):
                break
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                raise Off('ended before the last kill was over')
        else:
            raise Off('never cleared')
        trips = Block(ram).trips()
        row.update(link=at(ram), trips=trips, decision=k, outcome=record['outcome'])
        if not trips or min(trips, key=trips.get) != 'W':
            raise Off('W is not the shorter trip')
        moment, begun = env.snapshot(), int(env.snapshot().total_frames)
        row['own'] = own_frames(env, [action for _, action in decisions[k:]])
        way, saved = Way(env, obs), env.save()
        where, point, spot = 'clear', moment, at(ram)
        push_west(way)
        row['frames'] = int(env.snapshot().total_frames) - begun
        if row['frames'] >= row['own']:
            raise Off('his own way out is as fast')
        if corridor:        # the same script again, up to a drawn decision before the push
            env.load(saved)
            before = []
            for _, text in way.rows:
                env.step(text)
                if env.done or moved(env.state.ram):
                    break
                before.append((env.snapshot(), at(env.state.ram)))
            if before:
                where, (point, spot) = 'way', random.Random(f'{draw}:{seed}').choice(before)
        write_start(Path(out) / PUSH_FAMILY, f'{ROUTE}_{PUSH_DOOR}_0~phase-push-{where}-{seed}v{index}', PUSH_DOOR, 'push', point,
                    entry, {'timing': replay.meta.get('timing', 'V1'), 'replay': path.name, 'seed': seed, 'visit': index,
                            'decision': k, 'where': where, 'link': spot, 'trips': trips, 'frames': row['frames'], 'own': row['own']},
                    f'9x10 after its last kill, the block unpushed (scripts/taught_ways.py push): game {seed}, its arrival '
                    f'reset exactly and its {k} recorded decisions replayed, the RAM checked before each'
                    + (', then scripted moves toward the corridor' if where == 'way' else ''))
        return {**row, 'where': where, 'written': True}
    except Off as why:
        return {**row, 'dropped': str(why)}


def push(args) -> int:
    from training_set import allowed                        # pylint: disable=import-outside-toplevel,import-error
    from triforce.visit_index import SetFiles               # pylint: disable=import-outside-toplevel
    from triforce.arrivals import run_arrivals              # pylint: disable=import-outside-toplevel
    work = []
    for records in args.sets:
        files = SetFiles(records)
        for run in files.runs():
            seed = int(run['seed'])
            if not allowed(seed):
                raise SystemExit(f'{records} holds seed {seed}, a measured game (scripts/training_set.py)')
            work += [(files.replay(seed), seed, a['record']['index']) for a in run_arrivals(run['rooms'])[0]
                     if a['step'] == PUSH_STEP and a['room'] == PUSH_ROOM and a['record']['outcome'] == 'exit-correct']
    random.Random(args.seed).shuffle(work)
    part, parts = (int(x) for x in args.part.split('/'))
    work = work[:int(args.starts * GAMES_A_START)][part::parts]
    done = pooled(_push, [(*w, args.out, args.seed, i % 3 == 2) for i, w in enumerate(work)], args.jobs, 'games')
    written = [r for r in done if 'written' in r]
    mean = lambda key: sum(r[key] for r in written) / max(1, len(written))
    return report(args.out, 'push.json', {
        'games': len(work), 'written': len(written), 'where': dict(collections.Counter(r['where'] for r in written)), 'mean_frames': mean('frames'),
        'mean_own_frames': mean('own')}, done)


def wanted_drop(env) -> bool:
    """A drop he takes lies in the room: bombs with room in the bag, a heart or a fairy while hurt."""
    ram = env.state.ram
    lying = {item['id'] for item in env.state.items}
    hurt_now = float(env.state.health) < env.state.max_health
    return (0x00 in lying and ram[BOMBS] < ram[BOMB_MAX]) or (hurt_now and bool(lying & {0x22, 0x23}))


def _push_demo(task: tuple) -> dict:
    """One visit of a rewritten corpus: its own decisions to the last kill, then the scripted push."""
    from triforce import demo_rewrite as D, visit_index as V    # pylint: disable=import-outside-toplevel
    row, set_dir, actions = task
    out = {'key': D.visit_key(row), 'was': len(actions)}
    try:
        replay, game = V.game_replay(set_dir, row['replay'])
        first = next(f for f in replay['frames'] if f >= row['frame_in'])
        with tempfile.TemporaryDirectory(prefix='push-demo-') as links:
            link = V.visit_start(row, ROUTE, int(first), game, Path(links), Path(set_dir))
            env, obs = V.reset_visit(row, ROUTE, link, True, replay['timing'])
        way = Way(env, obs)
        for action in actions:
            if (cleared(env.state.ram) and not wanted_drop(env)) or (env.state.ram[ALL_DEAD] and moved(env.state.ram)):
                break
            way.play(D.text_of(tuple(int(a) for a in action)))
            if way.ended:
                raise Off('over before a scripted push')
        fight = list(way.rows)
        trips = {} if moved(env.state.ram) else Block(env.state.ram).trips()
        if trips and min(trips, key=trips.get) != 'W':
            for action in actions[len(fight):]:             # deep in the C: his own push E is the shorter trip
                way.play(D.text_of(tuple(int(a) for a in action)))
            return {**out, 'rows': way.rows, 'kept': 'whole, E the shorter side'}
        if not trips:
            return {**out, 'rows': fight, 'kept': 'the fight alone', 'why': 'pushed already'}
        begun = int(env.snapshot().total_frames)
        own = own_frames(env, [tuple(int(a) for a in action) for action in actions[len(fight):]])
        try:
            push_west(way)
        except Off as why:
            return {**out, 'rows': fight, 'kept': 'the fight alone', 'why': str(why), 'own_frames': own}
        frames = {'push_frames': int(env.snapshot().total_frames) - begun, 'own_frames': own}
        if frames['push_frames'] >= own:
            return {**out, 'rows': fight, 'kept': 'the fight alone', 'why': 'his own way out is as fast', **frames}
        return {**out, 'rows': way.rows, 'kept': 'the fight and the scripted push', **frames}
    except (Off, V.Dropped) as why:
        return {**out, 'dropped': str(why)}


def demos(args) -> int:
    import shutil                                           # pylint: disable=import-outside-toplevel
    import numpy as np                                      # pylint: disable=import-outside-toplevel
    from triforce import demo_rewrite as D, visit_index as V    # pylint: disable=import-outside-toplevel
    folder = D.work_dir(args.name, args.work)
    header, sampled = V.read_sample(D.read_plan(folder)['sample'])
    rows, dirs = {D.visit_key(r): r for r in sampled}, D.set_dirs(header)
    rewalked, tasks = D.Ledger(folder / D.REWALK_LEDGER).done(), []
    for key, (line, visit) in sorted(D.latest_visits(D.Ledger(folder / D.SCAN_LEDGER).lines()).items()):
        if visit.get('step') != PUSH_STEP or visit['status'] != 'ok':
            continue
        if not visit['defects']:
            actions = D.scan_rows(folder, line, visit)['actions']
        elif rewalked.get(key, {}).get('status') == 'fixed':
            with np.load(folder / D.REWALK_ROWS / D.rows_name(key)) as fixed:
                actions = fixed['actions']
        else:
            continue
        tasks.append((rows[key], dirs[rows[key]['set']], actions))
    done = pooled(_push_demo, tasks, args.jobs, 'visits')
    ways = [r.pop('rows') for r in done if 'rows' in r]
    shutil.copytree(folder / D.CORPUS, args.out, dirs_exist_ok=True)
    pushed = args.out / V.demos_file(PUSH_DOOR)
    total = save_rows(pushed, ways, PUSH_FAMILY)
    wrapped = json.loads((args.wrap / 'wrap.json').read_text(encoding='utf-8'))
    shutil.copyfile(args.wrap / V.demos_file(WRAP_DOOR), args.out / V.demos_file(WRAP_DOOR))
    tally = json.loads((args.out / V.DEMOS_TALLY).read_text(encoding='utf-8'))
    taught = {WRAP_DOOR: (wrapped['visits'], wrapped['rows'], 'the screen wrap from real arrivals, scripted'),
              PUSH_DOOR: (len(ways), total, 'real fights to the last kill, then the push W from the corridor, scripted')}
    for step in tally['steps']:
        if step['door'] in taught:
            step['converted'], step['rows'], step['taught'] = taught[step['door']]
    for step in tally['steps']:                              # the rewritten steps' tally is the base's
        if step['file']:
            with np.load(args.out / step['file']) as rows:
                step['rows'] = len(rows['actions'])
    (args.out / V.DEMOS_TALLY).write_text(json.dumps(tally), encoding='utf-8')
    kept = [r for r in done if r.get('kept') == 'the fight and the scripted push']
    mean = lambda key: sum(r[key] for r in kept) / max(1, len(kept))
    return report(args.out, 'taught-ways.json', {
        'corpus': str(folder / D.CORPUS), 'visits': len(tasks), 'kept': len(ways), 'rows': total,
        'kept_as': dict(collections.Counter(r['kept'] for r in done if 'kept' in r)),
        'why': dict(collections.Counter(r['why'] for r in done if 'why' in r)),
        'mean_push_frames': mean('push_frames'), 'mean_own_frames': mean('own_frames'), 'wrap': {k: wrapped[k] for k in ('visits', 'rows', 'mean_frames')}},
        done)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    commands = parser.add_subparsers(dest='command', required=True)
    wraps, pushes, corpus = (commands.add_parser(name) for name in ('wrap', 'push', 'demos'))
    wraps.add_argument('harvest', type=Path)
    pushes.add_argument('sets', nargs='+', type=Path, metavar='SET.jsonl')
    pushes.add_argument('--starts', type=int, default=400)
    pushes.add_argument('--part', default='0/1', metavar='I/K', help="every K-th of the games from the I-th, a folder a part")
    corpus.add_argument('--work', required=True)
    corpus.add_argument('--name', required=True)
    corpus.add_argument('--wrap', required=True, type=Path)
    for command in (wraps, pushes):
        command.add_argument('--seed', type=int, default=3110, help="draws the rows and the moments")
    for command in (wraps, pushes, corpus):
        command.add_argument('--out', required=True, type=Path)
        command.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args(argv)
    from triforce import jobs                               # pylint: disable=import-outside-toplevel
    jobs.require_job()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f'{args.out} is not empty: a build is made in one go')
    args.out.mkdir(parents=True, exist_ok=True)
    return {'wrap': wrap, 'push': push, 'demos': demos}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
