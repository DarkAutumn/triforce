"""2.0.2.0's backtest of the items offered on demand (the owner, Nov 28: "BOMB legal at zero bombs only where a
bomb is required to progress"; decisions 2026-11-28 "What goes into 2.0.2.0", ``zelda::cheats``): every decision of
recorded runs whose mask held BOMB with an empty bag, or ARROW with no rupee, is checked against the rule, from the
replays alone.  Run it once at the end of 2.0.2.0's training on its saved chain replays.

    triforce job run --agent A --task 2.0.2.0 --desc 'on-demand backtest' -- \\
        .venv/bin/python scripts/on_demand_backtest.py PATH... [--parallel N] [--show N]

PATH: replays, or folders of them (``*.tfreplay``, searched recursively).  Each replay is walked once in the
emulator (``_native.ReplayPlayer``); at every decision (``Replay.decisions()``) whose mask (``Replay.masks()``, the
last record at or before it) holds BOMB, Link's bombs (``InvBombs``, $658) are read, and at every one holding ARROW
his rupees (``InvRupees``, $66D, what the game itself checks: asm:Arrow_Wield).  A decision with BOMB legal at 0
bombs is right only

- in a room whose bomb opens something (game.yaml ``requires_bombs`` with a dungeon bomb wall or an overworld
  ``bomb_secret``) while the objective (``Replay.targets()``, the last record at or before it) targets a bomb wall,
  or the cave behind the room's rock wall while that is shut (room flag $80 clear), or
- in a ``bomb_weapon`` room (Dodongo's 2:0x0e, Manhandla's 3:0x4d) while its boss lives (object type $31, $32 or
  $3C in slots 1-11);

and a decision with ARROW legal at 0 rupees only in an ``arrow_weapon`` room (Gohma's 6:0x1c, Ganon's 9:0x42) while
its boss lives ($33/$34, $3E).  Every such decision must also carry the mask's ``on-demand`` rule (MASKS
``blocked``), and every decision carrying it must be one of them.  Anything else is a leak: listed (``--show``
of each kind) and the exit code is 1.  The summary counts the checked decisions by room, and the units returned
(``CheatLedger::returned``: granted, never used, taken back on leaving a room; a key granted on need, an on-demand
bomb or rupee whose press the game dropped): every EDITS write that lowers $658, $66E or $66D after the first
decision (the ledger's take-back; nothing else writes those counts down).
"""
import argparse
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from triforce import _native

REPO = Path(__file__).resolve().parents[1]
BOMBS, KEYS, RUPEES = 0x658, 0x66E, 0x66D
COUNTS = {BOMBS: 'bombs', KEYS: 'keys', RUPEES: 'rupees'}
OBJ_TYPE = 0x34F
ROOM_FLAGS_OW = 0x67F
WEAPON_BOSSES = {0x31, 0x32, 0x3C}
ARROW_BOSSES = {0x33, 0x34, 0x3E}


def load_rooms() -> dict:
    """(level, room, in_cave) -> the game.yaml flags the rule reads, any entry of the room (shared or a route's)."""
    rooms = defaultdict(dict)
    data = yaml.safe_load((REPO / 'triforce' / 'game.yaml').read_text())
    for entry in data['rooms'] if isinstance(data, dict) else data:
        if not isinstance(entry, dict) or 'level' not in entry:
            continue
        key = (entry['level'], int(str(entry['location']), 16), bool(entry.get('in_cave')))
        flags = rooms[key]
        exits = entry.get('exits') or {}
        flags['requires_bombs'] = flags.get('requires_bombs', False) or bool(entry.get('requires_bombs'))
        flags['bomb_weapon'] = flags.get('bomb_weapon', False) or bool(entry.get('bomb_weapon'))
        flags['arrow_weapon'] = flags.get('arrow_weapon', False) or bool(entry.get('arrow_weapon'))
        flags['rock'] = flags.get('rock', False) or entry.get('bomb_secret') is not None
        flags['wall'] = flags.get('wall', False) or any((e or {}).get('bomb_wall') for e in exits.values()) \
            or bool(entry.get('bomb_walls'))
    return dict(rooms)


def last_at(changes: list, frame: int, index: list):
    """The last of `changes` (sorted by frame) at or before `frame`, None before the first."""
    lo, hi = 0, len(index)
    while lo < hi:
        mid = (lo + hi) // 2
        if index[mid] <= frame:
            lo = mid + 1
        else:
            hi = mid
    return changes[lo - 1] if lo else None


def name(room: tuple) -> str:
    level, value, cave = room
    return f"{'o' if level == 0 else level}x{value:02x}{'cave' if cave else ''}"


def check(path: str, rooms: dict) -> dict:
    """The replay's checked decisions: counts by (kind, room), the leaks as (kind, frame, room, why), and the units
    returned by item (module doc)."""
    data = Path(path).read_bytes()
    replay = _native.Replay(data)
    masks, targets = replay.masks(), replay.targets()
    mask_frames, target_frames = [m['frame'] for m in masks], [t['frame'] for t in targets]
    room_events = [e for e in replay.events() if e['type'] == 'room']
    room_frames = [e['frame'] for e in room_events]
    frames = [int(f) for f in replay.decisions()['frame']]
    player = _native.ReplayPlayer(data)
    counts, leaks, returned = Counter(), [], Counter()
    first = frames[0] if frames else 0
    for frame, addr, prev, value in replay.edits().tolist():
        if frame >= first and addr in COUNTS and value < prev:
            returned[COUNTS[addr]] += prev - value
    for frame in frames:
        mask = last_at(masks, frame, mask_frames)
        if mask is None:
            continue
        bomb, arrow = 'BOMB' in mask['kinds'], 'ARROW' in mask['kinds']
        blocked = mask.get('blocked') or {}
        demand = {kind for kind in ('BOMB', 'ARROW') if 'on-demand' in blocked.get(kind, ())}
        if not (bomb or arrow or demand):
            continue
        event = last_at(room_events, frame, room_frames)
        if event is None:
            continue
        room = (event['level'], event['room'], bool(event['in_cave']))
        flags = rooms.get(room, {})
        player.seek(frame)
        ram = player.ram()
        alive = {int(ram[OBJ_TYPE + slot]) for slot in range(1, 12)}
        target = last_at(targets, frame, target_frames)
        roles = {t['role'] for t in (target or {}).get('targets', ())}
        if bomb and int(ram[BOMBS]) == 0:
            counts[('BOMB', name(room))] += 1
            rock_shut = room[0] == 0 and flags.get('rock') and not ram[ROOM_FLAGS_OW + (room[1] & 0x7F)] & 0x80
            at_wall = flags.get('requires_bombs') and not flags.get('bomb_weapon') and (
                'bomb-wall' in roles or (rock_shut and 'cave' in roles))
            weapon = flags.get('bomb_weapon') and alive & WEAPON_BOSSES
            if not (at_wall or weapon):
                leaks.append(('BOMB', frame, name(room), f"0 bombs, objective roles {sorted(roles)}"))
            elif 'BOMB' not in demand:
                leaks.append(('BOMB', frame, name(room), "0 bombs but the mask names no on-demand"))
        elif 'BOMB' in demand:
            leaks.append(('BOMB', frame, name(room), f"on-demand with {int(ram[BOMBS])} bombs"))
        if arrow and int(ram[RUPEES]) == 0:
            counts[('ARROW', name(room))] += 1
            if not (flags.get('arrow_weapon') and alive & ARROW_BOSSES):
                leaks.append(('ARROW', frame, name(room), "0 rupees off an arrow boss"))
            elif 'ARROW' not in demand:
                leaks.append(('ARROW', frame, name(room), "0 rupees but the mask names no on-demand"))
        elif 'ARROW' in demand and not (flags.get('arrow_weapon') and alive & ARROW_BOSSES):
            leaks.append(('ARROW', frame, name(room), "on-demand off an arrow boss"))
    return {'path': path, 'counts': counts, 'leaks': leaks, 'returned': returned}


def replays(paths: list) -> list:
    out = []
    for p in map(Path, paths):
        out.extend(sorted(p.rglob('*.tfreplay')) if p.is_dir() else [p])
    return [str(p) for p in out]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('paths', nargs='+', help='replays or folders of them')
    parser.add_argument('--parallel', type=int, default=8, help='processes (default 8)')
    parser.add_argument('--show', type=int, default=20, help='leaks listed of each kind (default 20)')
    args = parser.parse_args(argv)
    files = replays(args.paths)
    if not files:
        print('no replay found', file=sys.stderr)
        return 2
    rooms = load_rooms()
    counts, leaks, failed, returned = Counter(), [], [], Counter()
    with ProcessPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = {pool.submit(check, f, rooms): f for f in files}
        for future, path in futures.items():
            try:
                result = future.result()
            except Exception as e:  # pylint: disable=broad-except
                failed.append((path, repr(e)))
                continue
            counts.update(result['counts'])
            leaks.extend((path, *leak) for leak in result['leaks'])
            returned.update(result['returned'])
    print(f"{len(files)} replays, {len(failed)} unreadable")
    given_back = ', '.join(f"{item} {returned[item]}" for item in COUNTS.values())
    print(f"returned (granted, never used, taken back): {given_back}")
    for kind in ('BOMB', 'ARROW'):
        by_room = {room: n for (k, room), n in counts.items() if k == kind}
        total = sum(by_room.values())
        what = 'BOMB legal at 0 bombs' if kind == 'BOMB' else 'ARROW legal at 0 rupees'
        print(f"{what}: {total} decisions" + (': ' + ', '.join(f"{r} {n}" for r, n in sorted(by_room.items())) if total else ''))
        mine = [leak for leak in leaks if leak[1] == kind]
        print(f"  leaks: {len(mine)}")
        for path, _, frame, room, why in mine[:args.show]:
            print(f"    {Path(path).name} frame {frame} {room}: {why}")
    for path, error in failed:
        print(f"unreadable: {path}: {error}")
    return 1 if leaks or failed else 0


if __name__ == '__main__':
    sys.exit(main())
