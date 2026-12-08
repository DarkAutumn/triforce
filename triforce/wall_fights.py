"""Bomb-wall rooms that are also fights (2.0.3.0; the owner, Nov 30: "Rooms where we need to bomb a wall to go
through AND kill enemies we should try to train the bomb drop to kill more enemies instead of clearing the room then
dropping the bomb"; docs/experiments/wall-fights.md).

    python -m triforce.wall_fights rooms [--route d3first] [--all] [--json]
    python -m triforce.wall_fights records RUNS.jsonl... [--route d3first] [--label NAME] [--json OUT]
    python -m triforce.wall_fights passes FILE|DIR... [--route d3first] [--room 1x53 ...] [--workers N]

``rooms`` is the finder: every step of the route that opens a bomb wall and fights the room on the same visit
(``_native.wall_fight_steps``, ``crates/zelda/src/wall_fights.rs``: route data alone, read in a second); ``--all``
lists every step through a wall a bomb opens with what it is instead (the wall open already, no monster on the
visit, a crossing).

``records`` reads chain records (``eval-chain``'s JSON lines, or ``scripts/full_runs.py report --from-replays``'s)
and prints one row a fight room: the visits and how many left by the right door, the median frames of those, the
hearts lost and the bombs used a visit, the share of visits where a bomb hit a monster, and, from records that hold
them (``wall_bomb_*``, 2.0.3.0), when the wall's bomb went down and what it caught.  It reads files only.

``passes`` reads replays frame by frame (the owner's takes, a team's chain replays): each visit of a fight room with
its bombs (when and where each went down, the wall it reaches, the monsters inside its blast and those it hurt) and
the frame the wall opened, from RAM alone, so a take and a chain are measured alike.  Many replays: a queue job
(``triforce job run ... -- .venv/bin/python -m triforce.wall_fights passes ...``).

The game's rules ``passes`` reads by (zelda-asm ``src/bank7/bomb.asm``, ``src/bank1/sword-bomb-arrow-collision.asm``,
``src/bank5/update-doors.asm``): a bomb is an object in slot ``$10`` or ``$11`` whose ``ObjState`` runs ``$12`` (fuse,
``$30`` frames), ``$13`` (blast, ``$18`` frames), ``$14`` (clouds) (asm:Bomb_StateTimes); only the blast hurts, a
monster whose position is under ``$18`` pixels from the bomb's on both axes (asm:Bomb_CheckBombOrFireVsMonster: the
two middles, each 8 pixels in); a dungeon wall opens for a bomb under ``$18`` pixels from its hotspot on both axes
(asm:Bomb_TryOpenWall, asm:Bomb_WallHotspotsX), 80 frames after it went down, when its side enters
``CurOpenedDoors`` (``$EE``, asm:Door_Update).
"""

import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Optional

from . import _native
from .solved_rooms import FRAMES_A_SECOND, read_passes as read_room_passes, room_text

DEFAULT_ROUTE = 'd3first'   # the route the owner's item is about (``_native.DEFAULT_ROUTE`` is `d2first`)
OBJ_X, OBJ_Y, OBJ_STATE = 0x70, 0x84, 0xAC
BOMB_SLOTS = (0x10, 0x11)
PLACED, FUSE, BLAST, CLOUDS = 0x11, 0x12, 0x13, 0x14
CUR_OPENED_DOORS = 0xEE
REACH = 0x18                # the blast's and the wall test's: under this many pixels on both axes
FUSE_TO_OPEN = 80           # frames from a bomb to its wall's hole (asm:Bomb_StateTimes $30 + $18, asm:Door_Update 8)
# asm:Bomb_WallHotspotsX / asm:Bomb_WallHotspotsY, in the order asm:Bomb_TryOpenWall searches them (the first in
# reach counts), with each side's bit in CurOpenedDoors.
HOTSPOTS = (('E', 0xD0, 0x8D, 1), ('W', 0x20, 0x8D, 2), ('S', 0x78, 0xBD, 4), ('N', 0x78, 0x5D, 8))


# ------------------------------------------------------------------------------------------------------ the finder

def wall_steps(route: str = DEFAULT_ROUTE) -> list:
    """Every step of ``route`` leaving through a wall a bomb opens (``_native.wall_fight_steps``)."""
    return _native.wall_fight_steps(route)


def fight_steps(route: str = DEFAULT_ROUTE) -> list:
    """The steps that open a bomb wall and fight the room on the same visit."""
    return [row for row in wall_steps(route) if row['kind'] == 'fight']


def step_text(row: dict) -> str:
    """``1x53 S -> N``, with the way where the row is one way's."""
    way = f" ({row['way']} way)" if row['way'] else ''
    return f"{room_text(row['level'], row['room'])} {row['entry']} -> {row['exit']}{way}"


def describe(row: dict, rows: Iterable = ()) -> str:
    """What the step is, in words."""
    if row['kind'] == 'fight':
        return f"fight: {row['kills']} of {row['monsters']} monsters ({row['why']})"
    if row['kind'] == 'open':
        by = next((r for r in rows if r['index'] == row['opened_by']), None)
        return f"the wall is open: step {row['opened_by']}" + (f", {step_text(by)}" if by else '')
    if row['kind'] == 'empty':
        return "no monster on this visit"
    return f"a crossing: none of {row['monsters']} monsters killed"


def format_rooms(rows: list, everything: bool = False) -> str:
    shown = rows if everything else [row for row in rows if row['kind'] == 'fight']
    lines = [f"{'step':>4}  {'room':<26}  {'listed':<6}  what"]
    for row in shown:
        lines.append(f"{row['index']:>4}  {step_text(row):<26}  {'yes' if row['listed'] else 'no':<6}  "
                     f"{describe(row, rows)}")
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------- chain records, tabulated

def _median(values: list) -> Optional[float]:
    return statistics.median(values) if values else None


def _share(n: int, d: int) -> Optional[float]:
    return n / d if d else None


def record_rows(paths: Iterable, route: str = DEFAULT_ROUTE) -> list:
    """One row a fight step from the chain records in ``paths`` (JSON lines of runs with ``rooms``): a visit is a
    room record on the step (``step``; on the step's way when the row is one way's, the record's ``clips_allowed``).
    ``out``: the visits that left by the right door (``exit-correct``), which the frames are the median of; the
    hearts, bombs and shares are over every visit.  The ``wall_*`` values are None for records without them."""
    steps = fight_steps(route)
    visits = {(row['index'], row['way']): [] for row in steps}
    for path in paths:
        with open(path, encoding='utf-8') as lines:
            for line in lines:
                if not line.strip():
                    continue
                for room in json.loads(line).get('rooms', ()):
                    for row in steps:
                        on_way = row['way'] is None or (row['way'] == 'clips') == bool(room.get('clips_allowed', True))
                        if (room.get('step') == row['index'] and on_way
                                and (room['level'], int(room['room'], 0)) == (row['level'], row['room'])):
                            visits[(row['index'], row['way'])].append(room)
    out = []
    for row in steps:
        seen = visits[(row['index'], row['way'])]
        left = [v for v in seen if v['outcome'] == 'exit-correct']
        with_wall = [v for v in seen if v.get('wall_bomb_laid') is not None]
        laid = [v for v in with_wall if v['wall_bomb_laid']]
        lost = [max(0.0, v['health_in'] - v['health_out'] + v.get('hearts_healed', 0.0)) for v in seen]
        out.append({
            'step': row['index'], 'room': step_text(row), 'visits': len(seen), 'out': len(left),
            'deaths': sum(v['outcome'] == 'death' for v in seen),
            'frames': _median([v['frames'] for v in left]),
            'hearts_lost': statistics.fmean(lost) if lost else None,
            'hurt': _share(sum(v.get('hits', 0) > 0 for v in seen), len(seen)),
            'bombs': statistics.fmean(v.get('bombs_used', 0) for v in seen) if seen else None,
            'cheated_bombs': statistics.fmean(v.get('cheated_bombs', 0) for v in seen) if seen else None,
            'bomb_hit': _share(sum(v.get('bomb_hits', 0) > 0 for v in seen), len(seen)),
            'empty_bag': _share(sum(v.get('bombs_in', 0) == 0 for v in seen), len(seen)),
            'alive_out': statistics.fmean(v.get('goal_alive_out', 0) for v in left) if left else None,
            'wall_records': len(with_wall),
            'wall_laid': _share(len(laid), len(with_wall)),
            # The owner's goal (Dec 3): the wall's bomb laid while monsters live.
            'wall_goal': _share(sum(v['wall_bomb_laid_alive'] >= 1 for v in laid), len(with_wall)),
            'wall_laid_frame': _median([v['wall_bomb_laid_frame'] for v in laid]),
            'wall_laid_alive': statistics.fmean(v['wall_bomb_laid_alive'] for v in laid) if laid else None,
            'wall_hit': _share(sum(v['wall_bomb_hits'] > 0 for v in laid), len(with_wall)),
            'wall_kills': statistics.fmean(v['wall_bomb_kills'] for v in with_wall) if with_wall else None,
            'wall_open_frame': _median([v['wall_bomb_open_frame'] for v in with_wall if v['wall_bomb_opened']]),
        })
    return out


def _cell(value, form: str = '{:.2f}') -> str:
    return '-' if value is None else form.format(value)


def format_records(label: str, rows: list) -> str:
    """The table of ``record_rows``: frames are the median of the visits out; "wall bomb" columns are the visits'
    bombs at the wall the step leaves through (the share of visits that laid one while monsters lived: the owner's
    goal, Dec 3; frame it went down, monsters alive then, share of visits it hit a monster, kills a visit, frame the
    wall opened), blank for records made before 2.0.3.0."""
    head = (f"{label}\n{'room':<26} {'visits':>6} {'out':>5} {'frames':>6} {'sec':>5} {'hearts':>6} {'hurt':>5} "
            f"{'bombs':>5} {'cheat':>5} {'hit':>5} {'0 bag':>5} {'left':>5} | {'live':>5} {'laid at':>7} {'alive':>5} "
            f"{'hit':>5} {'kills':>5} {'open at':>7}")
    lines = [head]
    for r in rows:
        seconds = None if r['frames'] is None else r['frames'] / FRAMES_A_SECOND
        lines.append(
            f"{r['room']:<26} {r['visits']:>6} {r['out']:>5} {_cell(r['frames'], '{:.0f}'):>6} "
            f"{_cell(seconds, '{:.1f}'):>5} {_cell(r['hearts_lost']):>6} {_cell(r['hurt'], '{:.0%}'):>5} "
            f"{_cell(r['bombs']):>5} {_cell(r['cheated_bombs']):>5} {_cell(r['bomb_hit'], '{:.0%}'):>5} "
            f"{_cell(r['empty_bag'], '{:.0%}'):>5} {_cell(r['alive_out']):>5} | "
            f"{_cell(r['wall_goal'], '{:.0%}'):>5} {_cell(r['wall_laid_frame'], '{:.0f}'):>7} "
            f"{_cell(r['wall_laid_alive'], '{:.1f}'):>5} {_cell(r['wall_hit'], '{:.0%}'):>5} "
            f"{_cell(r['wall_kills']):>5} {_cell(r['wall_open_frame'], '{:.0f}'):>7}")
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------- a pass read frame by frame

def wall_in_reach(x: int, y: int) -> Optional[str]:
    """The wall a bomb lying at (``x``, ``y``) opens, were it a bomb wall (asm:Bomb_TryOpenWall: the first hotspot
    under ``$18`` pixels away on both axes, searched right, left, down, up)."""
    return next((side for side, hx, hy, _bit in HOTSPOTS if abs(hx - x) < REACH and abs(hy - y) < REACH), None)


def in_blast(bomb: tuple, monster: dict) -> bool:
    """The monster stands inside the bomb's blast (asm:Bomb_CheckBombOrFireVsMonster)."""
    return abs(monster['x'] - bomb[0]) < REACH and abs(monster['y'] - bomb[1]) < REACH


@dataclass
class Bomb:
    """One bomb of a pass."""
    frame: int                              # frames into the pass when it went down
    x: int
    y: int
    wall: Optional[str]                     # the wall it reaches (``wall_in_reach``), None: a bomb in the open
    alive: int                              # living monsters when it went down
    caught: list = field(default_factory=list)   # monster slots inside its blast on some blast frame
    hurt: list = field(default_factory=list)     # of those, the slots that lost health or began to die in it
    killed: list = field(default_factory=list)   # of those, the slots that began to die in it


@dataclass
class WallPass:
    """One visit of a room with its bombs (``BombWatch``) and the pass's own facts (``solved_rooms.Pass``)."""
    source: str
    room: str
    entry: Optional[str]
    exit: Optional[str]
    frames: int
    hearts_lost: float
    alive_in: int
    alive_out: int
    bombs: list
    wall: Optional[str]                     # the wall that opened in the pass
    wall_open: Optional[int]                # frames into the pass when it opened
    cut: bool = False

    def wall_bomb(self) -> Optional[Bomb]:
        """The first bomb that reached the wall that opened, else the first that reached the wall Link left by."""
        side = self.wall or self.exit
        return next((b for b in self.bombs if b.wall is not None and b.wall == side), None)

    def summary(self) -> dict:
        bomb = self.wall_bomb()
        return {'source': self.source, 'room': self.room, 'entry': self.entry, 'exit': self.exit,
                'frames': self.frames, 'hearts_lost': self.hearts_lost, 'alive_in': self.alive_in,
                'alive_out': self.alive_out, 'bombs': [asdict(b) for b in self.bombs], 'wall': self.wall,
                'wall_open': self.wall_open, 'wall_bomb_frame': bomb.frame if bomb else None,
                'wall_bomb_alive': bomb.alive if bomb else None,
                'wall_bomb_caught': len(bomb.caught) if bomb else None,
                'wall_bomb_hurt': len(bomb.hurt) if bomb else None,
                'wall_bomb_killed': len(bomb.killed) if bomb else None, 'cut': self.cut}


def living(monsters: Iterable) -> list:
    return [m for m in monsters if not m.get('dying')]


class BombWatch:
    """Follows one pass frame by frame (``frame``): the bombs that go down, what stands in each blast and what it
    hurts, the wall that opens, the hearts lost.  It reads plain values, so a test feeds it without an emulator:
    ``bombs`` is ``{slot: (ObjState, x, y)}`` of the bomb slots, ``monsters`` the room's monsters as dicts (``index``,
    ``x``, ``y``, ``health``, ``dying``), ``doors`` ``CurOpenedDoors``, ``health`` Link's hearts.

    A monster is **caught** by a bomb when it is alive inside the blast on a blast frame, and **hurt** by it when
    its health fell or it began to die on a frame it was caught on (the blast's hit lands on such a frame; a sword
    hit landing on the same frame is counted to the bomb)."""

    def __init__(self):
        self.bombs: list = []
        self.wall: Optional[str] = None
        self.wall_open: Optional[int] = None
        self.hearts_lost = 0.0
        self.alive_in: Optional[int] = None
        self.alive_out = 0
        self._slots: dict = {}              # slot -> (ObjState, x, y, the Bomb) while a bomb lies there
        self._monsters: dict = {}           # index -> the monster on the last frame
        self._doors: Optional[int] = None
        self._health: Optional[float] = None

    def frame(self, at: int, bombs: dict, monsters: Iterable, doors: int, health: float):
        monsters = list(monsters)
        alive = living(monsters)
        if self.alive_in is None:
            self.alive_in = len(alive)
        self.alive_out = len(alive)
        for slot, (state, x, y) in bombs.items():
            held = self._slots.get(slot)
            lies = PLACED <= state <= CLOUDS
            if lies and (held is None or state < held[0] or (x, y) != held[1:3]):
                bomb = Bomb(at, x, y, wall_in_reach(x, y), len(alive))
                self.bombs.append(bomb)
                held = (state, x, y, bomb)
            self._slots[slot] = (state, x, y, held[3]) if lies and held else None
            if state == BLAST and held:
                self._blast(held[3], (x, y), monsters)
        if self._doors is not None and self.wall is None:
            for side, _hx, _hy, bit in HOTSPOTS:
                opened = doors & bit and not self._doors & bit
                if opened and any(b.wall == side for b in self.bombs):
                    self.wall, self.wall_open = side, at
                    break
        self._doors = doors
        if self._health is not None and health < self._health:
            self.hearts_lost += self._health - health
        self._health = health
        self._monsters = {m['index']: m for m in monsters}

    def _blast(self, bomb: Bomb, at: tuple, monsters: list):
        for m in monsters:
            before = self._monsters.get(m['index'])
            inside = in_blast(at, m) or (before is not None and in_blast(at, before))
            if not inside or before is None or before.get('dying'):
                continue
            if m['index'] not in bomb.caught:
                bomb.caught.append(m['index'])
            died = bool(m.get('dying'))
            if (died or m['health'] < before['health']) and m['index'] not in bomb.hurt:
                bomb.hurt.append(m['index'])
            if died and m['index'] not in bomb.killed:
                bomb.killed.append(m['index'])


def bomb_slots(ram) -> dict:
    """``{slot: (ObjState, x, y)}`` of the two bomb slots from RAM (a fire's state, ``$2x``, is no bomb's)."""
    return {slot: (int(ram[OBJ_STATE + slot]), int(ram[OBJ_X + slot]), int(ram[OBJ_Y + slot])) for slot in BOMB_SLOTS}


def read_passes(data: bytes, source: str = '', route: str = DEFAULT_ROUTE, rooms: Optional[Iterable] = None) -> list:
    """Every visit of a fight room of ``route`` (or of ``rooms``, (level, room) pairs) in a replay's bytes, as
    ``WallPass``es."""
    if rooms is None:
        rooms = {(row['level'], row['room']) for row in fight_steps(route)}
    wanted = [SimpleNamespace(level=level, room=room) for level, room in sorted(rooms)]
    watches: dict = {}

    def watch(current, frame, ram, state):
        watcher = watches.setdefault(current.start, BombWatch())
        watcher.frame(frame - current.start, bomb_slots(ram), state.enemies, int(ram[CUR_OPENED_DOORS]), state.health)

    out = []
    for p in read_room_passes(data, source, wanted, watch=watch):
        w = watches.get(p.start, BombWatch())
        out.append(WallPass(p.source, room_text(p.level, p.room), p.entry, p.exit, p.frames, w.hearts_lost,
                            w.alive_in or 0, w.alive_out, w.bombs, w.wall, w.wall_open, p.cut))
    return out


def _passes_of_file(args) -> list:
    path, route, rooms = args
    return read_passes(Path(path).read_bytes(), str(path), route, rooms)


def parse_room(text: str) -> tuple:
    """``1x53`` (the owner's notation) or ``1:0x53`` as (level, room)."""
    level, _, room = text.replace(':0x', 'x').partition('x')
    return int(level), int(room, 16)


def replay_files(paths: Iterable) -> list:
    """The ``.tfreplay`` files named, a folder's found below it."""
    out = []
    for path in map(Path, paths):
        out += sorted(path.rglob('*.tfreplay')) if path.is_dir() else [path]
    return out


# ---------------------------------------------------------------------------------------------------------- the CLI

def _cmd_rooms(args) -> int:
    rows = wall_steps(args.route)
    if args.json:
        print(json.dumps(rows if args.all else [row for row in rows if row['kind'] == 'fight'], indent=1))
    else:
        print(format_rooms(rows, args.all))
    return 0


def _cmd_records(args) -> int:
    rows = record_rows(args.paths, args.route)
    print(format_records(args.label or ', '.join(Path(p).name for p in args.paths), rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1) + '\n')
    return 0


def _cmd_passes(args) -> int:
    from . import jobs  # pylint: disable=import-outside-toplevel
    jobs.require_job()
    rooms = {parse_room(text) for text in args.room} if args.room else None
    work = [(path, args.route, rooms) for path in replay_files(args.paths)]
    if args.workers == 1 or len(work) < 2:
        batches = map(_passes_of_file, work)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            batches = list(pool.map(_passes_of_file, work))
    for batch in batches:
        for p in batch:
            print(json.dumps(p.summary()))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.wall_fights', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    rooms = sub.add_parser('rooms', help="the steps that open a bomb wall and fight the room (route data)")
    rooms.add_argument('--all', action='store_true', help="every step through a wall a bomb opens, with what it is")
    rooms.add_argument('--json', action='store_true')
    records = sub.add_parser('records', help="the fight rooms' table from chain records (JSON lines)")
    records.add_argument('paths', nargs='+')
    records.add_argument('--label')
    records.add_argument('--json', help="also write the rows as JSON here")
    passes = sub.add_parser('passes', help="each visit of a fight room in replays, read frame by frame (JSON lines)")
    passes.add_argument('paths', nargs='+')
    passes.add_argument('--room', action='append', help="a room (1x53); default the route's fight rooms")
    passes.add_argument('--workers', type=int, default=None)
    for command in (rooms, records, passes):
        command.add_argument('--route', default=DEFAULT_ROUTE)
    args = parser.parse_args(argv)
    return {'rooms': _cmd_rooms, 'records': _cmd_records, 'passes': _cmd_passes}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
