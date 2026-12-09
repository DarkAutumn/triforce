"""2.0.4.0 T1 (Wall7x0d, Dec 8): 7x0d's Wallmaster hands against Link's fire, the baseline on 2.0.3.0's official
replays (the owner, Dec 8: "link always shoots fire south, even when he's been knocked into a position that means the
wallmasters are coming from the east instead of the south").

Each replay that visits 7:0x0d is played frame by frame on the emulator (``_native.ReplayPlayer``) through each visit
(a chain replay's VISIT events: the frames (end - record frames, end]; an evaluation's replay, which has none: from
its start until Link leaves the room), RAM read every frame:

- a hand comes out: a live Wallmaster (ObjType ``$27``, ObjMetastate under ``$10``) slot's ObjState going 0 -> 1
  (asm:Wallmaster_Update), or its trip begun again (``Wallmaster_ObjTilesCrossed`` back to 0); its wall from its trip,
  ``Wallmaster_ObjStep`` (``$412``) bits 4-5 (asm:Wallmaster_CalcStartPosition: ``$00`` left, ``$10`` right,
  ``$20`` top, ``$30`` bottom), and the side it comes at Link from by the trip's ``Steps_OtherWay`` (bit 3: N along a
  side wall, W along the top or bottom; else S or E). The hands already out where the visit begins count as come
  out (the env's visit starts with them, ``HandStats::entering``);
- a fire: slot ``$10`` or ``$11`` taking ObjState ``$21`` or ``$22`` (asm:Candle_Wield) while a Wallmaster lives in
  the room, its direction its ObjDir (1 E, 2 W, 4 S, 8 N), with Link's position and the hands out the frame before
  (their offsets from Link, a hand inside its wall taken at the wall's line); toward a near hand when its direction
  is the side (the longer axis) of one within ``REACH`` on both axes;
- a hand killed: a hand out (state 1) dying (ObjMetastate `$10` and up) or gone, in play (not Link's death).

The same rules as the env's per-step counters (``crates/zelda/src/hands.rs``, the records' ``hand_*``), read every
frame: ``verify`` holds the two against each other. Where they cannot agree: the env counts a fire with the hands
that came out during its step (it does not see their order), the scan only with those out the frame before; and the
step that leaves the room counts nothing in the env, while the scan reads its frames up to the room change (on the
final rules, eval 100 visits: hands, sides, kills and fires all equal, fires with a hand out 9 visits off by one;
chain 106 visits: 3 off at the visit's edge).

    python scripts/experiments/r44_7x0d_hands.py scan OUT.jsonl REPLAY_DIR... [--parallel N]   (a job)
    python scripts/experiments/r44_7x0d_hands.py tables OUT.jsonl
    python scripts/experiments/r44_7x0d_hands.py verify EVAL.json REPLAY_DIR                    (a job)

``scan`` writes a line per visit (seed, visit number, outcome, frames, hands, fires, kills: each a list of events);
``tables`` reads them."""
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LEVEL, ROOM = 7, '0x0d'
OBJ_META, DYING, TILES = 0x405, 0x10, 0x41F
WALLMASTER, OBJ_TYPE, OBJ_STATE, OBJ_DIR, OBJ_X, OBJ_Y, OBJ_STEP = 0x27, 0x34F, 0xAC, 0x98, 0x70, 0x84, 0x412
GAME_MODE, PLAY = 0x12, 5
FIRE_SLOTS, FIRE = (0x10, 0x11), (0x21, 0x22)
WALLS = ('W', 'E', 'N', 'S')                        # Wallmaster_ObjStep >> 4
DIRS = {1: 'E', 2: 'W', 4: 'S', 8: 'N'}
REACH = 0x40                                        # zelda::hands::REACH


def trip_side(step: int) -> str:
    """The side a hand on trip ``step`` comes at Link from (``zelda::hands::trip_side``): ``Steps_OtherWay`` (bit 3)
    set, N along a side wall and W along the top or bottom; else S or E."""
    other_way = bool(step & 0x08)
    if WALLS[(step >> 4) & 3] in ('W', 'E'):
        return 'N' if other_way else 'S'
    return 'W' if other_way else 'E'


def side_of(dx: int, dy: int) -> str:
    """The side something ``(dx, dy)`` pixels from Link is on, by the longer axis ('' on a diagonal or on him):
    ``zelda::hands::side_of``."""
    if abs(dx) > abs(dy):
        return 'E' if dx > 0 else 'W'
    if abs(dy) > abs(dx):
        return 'S' if dy > 0 else 'N'
    return ''


def near_sides(out_hands: list) -> set:
    """The sides of the out hands (``(wall, dx, dy)``, a hand inside its wall at the wall's line) within ``REACH`` of
    Link on both axes."""
    return {side_of(dx, dy) for _, dx, dy in out_hands if abs(dx) <= REACH and abs(dy) <= REACH} - {''}


def hand_offset(ram: bytes, s: int) -> tuple:
    """Slot ``s``'s offset from Link, a hand still inside its wall taken at the wall's line
    (``zelda::hands::hand_offset``)."""
    x, y, wall = ram[OBJ_X + s], ram[OBJ_Y + s], WALLS[(ram[OBJ_STEP + s] >> 4) & 3]
    x = max(x, 0x20) if wall == 'W' else min(x, 0xD0) if wall == 'E' else x
    y = max(y, 0x5D) if wall == 'N' else min(y, 0xBD) if wall == 'S' else y
    return x - ram[OBJ_X], y - ram[OBJ_Y]


def scan_replay(path: str) -> list:
    from triforce import _native   # pylint: disable=import-outside-toplevel
    data = Path(path).read_bytes()
    replay = _native.Replay(data)
    windows, visits = [], False
    for e in replay.events():
        r = e.get('record') or {}
        visits |= e['type'] == 'visit'
        if e['type'] == 'visit' and r.get('level') == LEVEL and r.get('room') == ROOM and not r.get('in_cave'):
            windows.append((e['frame'] - int(r['frames']), e['frame'], r))
    if not windows and visits:
        return []                   # a chain's game that never entered 7:0x0d
    if not windows:
        # An evaluation's replay (no VISIT events): from its start, in 7:0x0d, until Link leaves it.
        windows = [(0, replay.frames, {'outcome': replay.ending})]
    seed = int(Path(path).name.split('-')[0].split('#')[-1])
    player = _native.ReplayPlayer(data)
    out = []
    for n, (entry, exit_, record) in enumerate(windows, 1):
        if player.frame < entry:
            player.step(entry - player.frame)
        ram = player.ram()
        prev = bytes(ram)
        v = {'seed': seed, 'visit': n, 'outcome': record.get('outcome'), 'frames': exit_ - entry,
             'health_in': record.get('health_in'), 'hands': [], 'fires': [], 'kills': []}
        for s in range(1, 0x0C):
            if prev[OBJ_TYPE + s] == WALLMASTER and prev[OBJ_META + s] < DYING and prev[OBJ_STATE + s] == 1:
                v['hands'].append({'f': 0, 'slot': s, 'wall': WALLS[(prev[OBJ_STEP + s] >> 4) & 3],
                                   'link': (prev[OBJ_X], prev[OBJ_Y]), 'at': (prev[OBJ_X + s], prev[OBJ_Y + s]),
                                   'step': prev[OBJ_STEP + s], 'from': trip_side(prev[OBJ_STEP + s]),
                                   'start': True})
        while player.frame < exit_ and player.step(1):
            ram = bytes(player.ram())
            if (ram[0x10], ram[0xEB]) != (7, 0x0D):
                break               # a capture's carry, the stairs: the visit is over
            f = player.frame - entry
            link = (ram[OBJ_X], ram[OBJ_Y])
            alive = lambda m, s: m[OBJ_TYPE + s] == WALLMASTER and m[OBJ_META + s] < DYING  # noqa: E731
            for s in range(1, 0x0C):
                if not alive(prev, s):
                    continue
                # Out of the wall (or back out at once after a trip: one frame in state 0 between, never skipped
                # here, but its squares crossed back to 0 all the same).
                if alive(ram, s) and ram[OBJ_STATE + s] == 1 and (prev[OBJ_STATE + s] == 0
                                                                   or ram[TILES + s] < prev[TILES + s]):
                    v['hands'].append({'f': f, 'slot': s, 'wall': WALLS[(ram[OBJ_STEP + s] >> 4) & 3], 'link': link,
                                       'at': (ram[OBJ_X + s], ram[OBJ_Y + s]), 'step': ram[OBJ_STEP + s],
                                       'from': trip_side(ram[OBJ_STEP + s])})
                elif not alive(ram, s) and prev[OBJ_STATE + s] == 1 and ram[GAME_MODE] == PLAY:
                    v['kills'].append({'f': f, 'slot': s, 'wall': WALLS[(prev[OBJ_STEP + s] >> 4) & 3]})
            for s in FIRE_SLOTS:
                if (ram[OBJ_STATE + s] in FIRE and prev[OBJ_STATE + s] not in FIRE
                        and any(alive(prev, h) for h in range(1, 0x0C))):
                    d = DIRS.get(ram[OBJ_DIR + s], '?')
                    out_hands = [(WALLS[(prev[OBJ_STEP + h] >> 4) & 3], *hand_offset(prev, h)) for h in range(1, 0x0C)
                                 if alive(prev, h) and prev[OBJ_STATE + h] == 1]
                    v['fires'].append({'f': f, 'dir': d, 'link': link, 'out': out_hands,
                                       'toward': d in near_sides(out_hands)})
            prev = ram
        out.append(v)
    return out


def scan(dest: Path, folders: list, parallel: int):
    files = sorted(str(p) for d in folders for p in Path(d).glob('*.tfreplay'))
    print(f"{len(files)} replays", flush=True)
    t0 = time.time()
    tmp = dest.with_name(dest.name + '.tmp')
    n = 0
    with open(tmp, 'w', encoding='utf-8') as fh, ProcessPoolExecutor(parallel) as pool:
        for i, visits in enumerate(pool.map(scan_replay, files, chunksize=4)):
            for v in visits:
                fh.write(json.dumps(v) + '\n')
                n += 1
            if i % 100 == 0:
                print(f"  {i} replays, {n} visits, {time.time() - t0:.0f} s", flush=True)
    os.replace(tmp, dest)
    print(f"{n} visits in {time.time() - t0:.0f} s", flush=True)


def hand_side(h: dict) -> str:
    """A scanned hand's side: its trip's (a line without the step, from an older scan: where it and Link stood)."""
    if 'step' in h:
        return trip_side(h['step'])
    return side_of(h['at'][0] - h['link'][0], h['at'][1] - h['link'][1])


def fire_toward(f: dict) -> bool:
    return f['dir'] in near_sides(f['out'])


def tables(path: Path):
    rows = [json.loads(line) for line in open(path, encoding='utf-8')]
    # A line of an older scan for a chain's game that never entered the room (a window with no record, nothing read).
    rows = [v for v in rows if v.get('health_in') is not None or v['hands'] or v['fires'] or v['kills']]
    walls, sides, fires, kills, toward = Counter(), Counter(), Counter(), Counter(), Counter()
    pair = Counter()            # (a near out hand's side, the fire's direction)
    n_out = n_none = 0
    visits_with, covered = Counter(), [0, 0]
    for v in rows:
        for w in {h['wall'] for h in v['hands']}:
            visits_with[w] += 1
        walls.update(h['wall'] for h in v['hands'])
        sides.update(hand_side(h) for h in v['hands'])
        fires.update(f['dir'] for f in v['fires'])
        kills.update(k['wall'] for k in v['kills'])
        for f in v['fires']:
            if not f['out']:
                n_none += 1
                continue
            n_out += 1
            if fire_toward(f):
                toward[f['dir']] += 1
            for side in near_sides(f['out']):
                pair[(side, f['dir'])] += 1
        came = {hand_side(h) for h in v['hands']} - {''}
        if came:
            covered[1] += 1
            covered[0] += came <= {f['dir'] for f in v['fires'] if fire_toward(f)}
    print(f"{len(rows)} visits of 7x0d ({len({v['seed'] for v in rows})} games); outcomes "
          f"{dict(Counter(v['outcome'] for v in rows))}")
    print("hands out by wall:", dict(walls), "; visits with a hand from each wall:", dict(visits_with))
    print("hands by the side they come at Link from:", dict(sides))
    print("hands killed by wall:", dict(kills))
    print("fires by direction:", dict(fires))
    print(f"fires with a hand out: {n_out}, of them toward a near hand's side: {sum(toward.values())} "
          f"({dict(toward)}); with none out: {n_none}")
    print(f"visits a hand came out in: {covered[1]}, of them with a fire toward every side one came from: "
          f"{covered[0]}")
    print("fires with a hand near, by its side (rows) and the fire's direction (columns N S W E):")
    for side in 'NSWE':
        print(f"  from {side}: " + "  ".join(f"{pair[(side, d)]:5d}" for d in 'NSWE'))


def scanned_fields(v: dict) -> dict:
    """A scanned visit as the record's ``hand_*`` fields (``crates/zelda/src/hands.rs`` HandStats)."""
    out = {}
    toward = [f for f in v['fires'] if fire_toward(f)]
    for group, events in (('out', [h['wall'] for h in v['hands']]), ('from', [hand_side(h) for h in v['hands']]),
                          ('killed', [k['wall'] for k in v['kills']]), ('fires', [f['dir'] for f in v['fires']]),
                          ('toward', [f['dir'] for f in toward])):
        counts = Counter(events)
        out.update({f'hand_{group}_{side.lower()}': counts[side] for side in 'NSWE'})
    out['hand_fires_hand_out'] = sum(1 for f in v['fires'] if f['out'])
    out['hand_fires_hand_near'] = sum(1 for f in v['fires'] if near_sides(f['out']))
    return out


def verify(records_path: Path, replays: Path, parallel: int):
    """The env's per-step counters against the frame-by-frame scan of the same games' replays, field by field: an
    evaluation's json (each episode's first 7x0d visit; its replays `<seed>-<ending>.tfreplay`) or a chain's jsonl
    (each run's 7x0d room records, matched with the replay's VISIT windows in order)."""
    if records_path.suffix == '.jsonl':
        runs = [json.loads(line) for line in open(records_path, encoding='utf-8')]
        visits = {int(r['seed']): [v for v in r.get('rooms') or () if (v['level'], v['room'], v.get('in_cave'))
                                   == (LEVEL, ROOM, False) and v.get('outcome') != 'milestone'] for r in runs}
    else:
        records = json.loads(records_path.read_text())['records']
        visits = {int(r['seed']): [v for v in r.get('visits') or () if (v['level'], v['room']) == (LEVEL, 0x0D)][:1]
                  for r in records}
    files = {int(p.name.split('-')[0].split('#')[-1]): str(p) for p in replays.glob('*.tfreplay')}
    files = {seed: path for seed, path in files.items() if visits.get(seed)}
    with ProcessPoolExecutor(parallel) as pool:
        scanned = dict(zip(files, pool.map(scan_replay, files.values())))
    totals, diffs, n = Counter(), Counter(), 0
    for seed, scans in sorted(scanned.items()):
        for k, (visit, scan_visit) in enumerate(zip(visits[seed], scans)):
            n += 1
            for name, value in scanned_fields(scan_visit).items():
                totals[name] += value
                if visit.get(name) != value:
                    diffs[name] += 1
                    print(f"  seed {seed} visit {k + 1}: {name} env {visit.get(name)} scan {value}", flush=True)
    print(f"{n} visits compared; scanned totals {dict(totals)}")
    print(f"fields that differ (visits): {dict(diffs) or 'none'}")


def main():
    if sys.argv[1] == 'scan':
        args = sys.argv[2:]
        parallel = 8
        if '--parallel' in args:
            i = args.index('--parallel')
            parallel = int(args[i + 1])
            del args[i:i + 2]
        from triforce.jobs import require_job   # pylint: disable=import-outside-toplevel
        require_job()
        scan(Path(args[0]), args[1:], parallel)
    elif sys.argv[1] == 'verify':
        from triforce.jobs import require_job   # pylint: disable=import-outside-toplevel
        require_job()
        verify(Path(sys.argv[2]), Path(sys.argv[3]), 16)
    else:
        tables(Path(sys.argv[2]))


if __name__ == '__main__':
    main()
