"""2.0.4.0 T1 (Wall7x0d, Dec 8): 7x0d's flush starts, Link walked from real arrivals to where the hands come from the
E, W and N walls (the owner, Dec 8: "this room needs to also show link how to kill wallmasters coming from the
east/west (even north) positions"; docs/retrospectives/2.0.4.md "Teachers and training", T1).

The room (zelda-asm `docs/enemies.md` "# Wallmaster", `c/bank4/wallmaster.c`): its walkable ring is the wall line,
one square wide (Link at X `$20` the W column, `$D0` the E column, Y `$5D` the top row, `$BD` the bottom row), round
a C of blocks open to the W door. A hand comes out of the wall Link stands flush with (outside the corners: Y
`$6D-$B4` on a side wall, X `$29-$C7` on the top or bottom), one every `$60` frames, `$24`/`$32` pixels along the
wall from him, on the side he faces when that is up (side walls) or left (top and bottom), else the other side, and
comes 2 squares out and 3 along the wall toward where he stood. So where Link stands decides the wall and his facing
the side the hand comes at him from.

**Build.** Each start is one walk: a real arrival at the W door (a 7x0d arrival file of a harvested snapshot, drawn
as the training draws a harvested start: its hearts, bag and counters kept; of the reset's writes only the room's
own reset rule, the RNG redraw and the entry rule, and the room values a task lists for a harvested start, none for
7x0d), then the env's own MOVE and WAIT actions round the ring to a target spot on one wall (the E column
`$6D-$AD`, the top row `$30-$C0`, the W column `$6D-$AD`), from either way round, or past it and back, so Link
arrives facing either way along the wall (every wall alike, each facing alike: a walk ending with the other facing
is dropped); a random pause now and then (the Bubbles, the hands and the shared timer in other phases). Nothing is
written into the machine after the reset: the hands, the Bubbles, the timer and Link are where the walk left them.
A walk that leaves the room (a capture, the W door), dies, or takes too long is dropped, and so is an arrival with
an out hand touching Link (within 16 pixels on both axes), Link held by one or knocked back.

**Kept** as T4's phase tracks (`scripts/phase_starts.py`): one point each,
`<OUT>/wallmaster/d3first_7_0dw_0~phase-flush<WALL><NNN>/0000.state` (the snapshot with its watch), `entry.state`
(the arrival as the reset left it: the room's entry facts, the bag and the treasure flag, for the env) and its
`trajectory.json` (`start_state` the door's seed state, `success: true`, `phase: "flush"`, `steps: 1`, `actions: []`,
`source` the arrival and the walk), drawn by a task's `curriculum: {phase_starts: SHARE}` like a mid-room track point
(its bag and counters kept, the hearts drawn) and never retired. `<OUT>/flush_starts.json`: what was built from
what. The folder is an input of a trajectories snapshot (`r40_tracks.py compose --add`), never `triforce/states`.

    python scripts/experiments/r44_7x0d_flush_starts.py OUT [--per-wall N] [--seed S] [--arrivals DIR]
        [--snapshot NAME]        (a job; --arrivals: a folder of 7x0d arrival states; --snapshot: a store harvested
                                  snapshot's wallmaster folder; default: the store's current harvested snapshot)
"""
import argparse
import json
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from triforce import _native, paths
from triforce.jobs import require_job
from triforce.lab.collect import task_yaml
from triforce.provenance import code_commit
from triforce.specialist import load_specialist

FAMILY, DOOR = 'wallmaster', 'd3first_7_0dw_0'
ARRIVALS = 'd3first_7_0dw_h*.state'
LEVEL, ROOM = 0x10, 0xEB                         # CurLevel, RoomId
LINK_X, LINK_Y, LINK_DIR, LINK_STATE, GAME_MODE, SHARED_TIMER = 0x70, 0x84, 0x98, 0xAC, 0x12, 0x29
HALTED, PLAY = 0x40, 5
SHOVE_DIR = 0xC0                                  # ObjShoveDir: Link's knockback under way
OBJ_TYPE, OBJ_STATE, OBJ_X, OBJ_Y, OBJ_META, OBJ_STEP = 0x34F, 0xAC, 0x70, 0x84, 0x405, 0x412
WALLMASTER = 0x27
W, E, N, S = 0x20, 0xD0, 0x5D, 0xBD               # the ring: W and E columns, top and bottom rows
SIDE_YS = range(0x6D, 0xAE, 8)                    # side-wall spots a hand comes to ($6D-$B4), on Link's 8-pixel grid
TOP_XS = range(0x30, 0xC1, 8)                     # top-row spots ($29-$C7)
DIRS = {1: 'E', 2: 'W', 4: 'S', 8: 'N'}
WALL_NAMES = ('W', 'E', 'N', 'S')                 # Wallmaster_ObjStep >> 4
TOUCH = 16
MAX_STEPS = 160
PAUSE = 0.1


def ram(env) -> bytes:
    return bytes(env.state.ram)


def hands_out(r: bytes) -> list:
    """(wall, x, y) of every live hand out of the wall."""
    return [(WALL_NAMES[(r[OBJ_STEP + s] >> 4) & 3], r[OBJ_X + s], r[OBJ_Y + s]) for s in range(1, 0x0C)
            if r[OBJ_TYPE + s] == WALLMASTER and r[OBJ_META + s] < 0x10 and r[OBJ_STATE + s] == 1]


def hands_alive(r: bytes) -> int:
    return sum(1 for s in range(1, 0x0C) if r[OBJ_TYPE + s] == WALLMASTER and r[OBJ_META + s] < 0x10)


def route(wall: str, spot: int, way: str) -> list:
    """Waypoints round the ring from the W door to the spot: `way` 'cw'/'ccw' round the ring, 'back' past the spot and
    back (Link arrives facing the other way along the wall)."""
    if wall == 'E':
        if way == 'top':
            return [(W, N), (E, N), (E, spot)]
        if way == 'bottom':
            return [(W, S), (E, S), (E, spot)]
        past = spot + 0x18 if spot + 0x18 <= 0xAD else spot - 0x18
        return [(W, N), (E, N), (E, past), (E, spot)] if past > spot else [(W, S), (E, S), (E, past), (E, spot)]
    if wall == 'N':
        if way == 'west':
            return [(W, N), (spot, N)]
        if way == 'east':
            return [(W, S), (E, S), (E, N), (spot, N)]
        return [(W, N), (min(spot + 0x18, 0xC0), N), (spot, N)]
    # The W column: straight from the door (facing away from it), or past it above or below and back.
    if way == 'out':
        return [(W, spot)]
    past = spot - 0x18 if way == 'back-n' else spot + 0x18
    return [(W, min(max(past, 0x65), 0xB5)), (W, spot)]


ALONG = {'E': 'NS', 'N': 'EW', 'W': 'NS'}
WAYS = {'E': ('top', 'bottom', 'back'), 'N': ('west', 'east', 'back'), 'W': ('out', 'back-n', 'back-s')}


def action(x: int, y: int, tx: int, ty: int) -> str:
    """One MOVE toward (tx, ty) along the ring: across only on the top or bottom row (or the target's), else along."""
    if x != tx and (y in (N, S) or y == ty):
        d = abs(tx - x)
        return f"MOVE {'E' if tx > x else 'W'} {16 if d >= 24 else 8 if d >= 12 else 4}"
    d = abs(ty - y)
    return f"MOVE {'S' if ty > y else 'N'} {16 if d >= 24 else 8 if d >= 12 else 4}"


def walk(env, points: list, rng: random.Random) -> tuple:
    """(how it ended, actions): 'there' with Link on the last waypoint."""
    actions, i = [], 0
    while len(actions) < MAX_STEPS:
        r = ram(env)
        if (r[LEVEL], r[ROOM]) != (7, 0x0D) or r[GAME_MODE] != PLAY:
            return 'left', actions
        x, y = r[LINK_X], r[LINK_Y]
        if (x, y) == points[i]:
            i += 1
            if i == len(points):
                return 'there', actions
            continue
        a = f'WAIT {rng.choice((4, 8, 16))}' if rng.random() < PAUSE else action(x, y, *points[i])
        actions.append(a)
        _, _, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            return info.get('ending') or 'ended', actions
    return 'slow', actions


def acceptable(r: bytes) -> bool:
    """Link standing in the room, not held or knocked back, alive, a hand still to come, no out hand touching him."""
    x, y = r[LINK_X], r[LINK_Y]
    return ((r[LEVEL], r[ROOM]) == (7, 0x0D) and r[GAME_MODE] == PLAY and r[LINK_STATE] != HALTED
            and r[SHOVE_DIR] == 0
            and hands_alive(r) > 0
            and not any(abs(hx - x) < TOUCH and abs(hy - y) < TOUCH for _, hx, hy in hands_out(r)))


def builder_config(arrivals: Path):
    """The family's task (`specialists/d3first/wallmaster.yaml`) with `arrivals` as its harvested states, no
    curriculum: an env with a start-state pool (no `explicit_starts`) takes a reset named by one of the folder's
    files as a harvested start (`StartStatePool::is_harvested`), keeping the hearts, bag and counters the arrival
    holds; a seed start would write the task's `ram_randomization` draws."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'builder.yaml'
        path.write_text(json.dumps({'extends': task_yaml(f'{FAMILY}@d3first'), 'start_states': ['7_0d*_[0-9]'],
                                    'harvested_states': str(arrivals), 'harvested_fraction': 1.0,
                                    'curriculum': {'enabled': False}}))
        return load_specialist(str(path))


def hearts(r: bytes) -> float:
    return (r[0x66F] & 0x0F) + (1.0 if r[0x670] >= 0x80 else 0.5 if r[0x670] else 0.0)


# What a seed start's draws would write and a harvested start keeps: hearts, bombs, the kill streak, the help drop
# counters, the drop cycle.
KEPT = (0x66F, 0x670, 0x658, 0x627, 0x50, 0x51, 0x52A)


def check_harvested(env, files: list, checked: int = 5):
    """Refuses to build unless the env takes the arrivals as harvested starts: their kept bytes after its reset equal
    the file's own (loaded exactly, with no draw). A path that does not name the pool's harvested folder (a symlink,
    a relative path) would make them seed starts with the task's draws written in."""
    fields = json.loads(json.dumps(env.config.to_dict()))
    fields.update(ram_randomization={}, harvested_states=None, harvested_fraction=0.0)
    exact = _native.Env(_native.SpecialistConfig.from_json(json.dumps(fields)), strict_actions=False,
                        explicit_starts=True, exact_starts=True)
    for arrival in files[:checked]:
        try:
            env.reset(seed=1, options={'start_state': str(arrival)})
        except _native.StartStateError:
            continue                    # refused by the route check: the main loop drops it
        exact.reset(seed=1, options={'start_state': str(arrival)})
        a, e = ram(env), ram(exact)
        if any(a[k] != e[k] for k in KEPT):
            raise SystemExit(f"{arrival} was not taken as a harvested start (its hearts, bag or counters were drawn); "
                             f"pass the harvested folder as the pool names it")


def build(out: Path, arrivals: Path, per_wall: int, seed: int) -> dict:
    files = sorted(arrivals.glob(ARRIVALS))
    if not files:
        raise SystemExit(f"no 7x0d arrival ({ARRIVALS}) in {arrivals}")
    config = builder_config(arrivals)
    env = _native.Env(config, strict_actions=False)
    check_harvested(env, files)
    rng = random.Random(seed)
    kept, tried, endings = Counter(), Counter(), Counter()
    facing = Counter()
    tracks = out / FAMILY
    tracks.mkdir(parents=True, exist_ok=True)
    # Every wall alike, and on each Link facing either way along it alike (the side the hand comes at him from); the
    # way round drawn, a walk ending with the other facing dropped (the short steps' last correction decides it).
    order = [(w, ALONG[w][i % 2]) for i in range(per_wall) for w in ('E', 'N', 'W')]
    attempt = 0
    t0 = time.time()
    for wall, want in order:
        while True:
            attempt += 1
            if attempt > 40 * len(order):
                raise SystemExit(f"too many failed walks ({dict(endings)})")
            arrival = rng.choice(files)
            spot = rng.choice(SIDE_YS if wall in 'EW' else TOP_XS)
            way = rng.choice(WAYS[wall])
            tried[wall] += 1
            try:
                env.reset(seed=rng.randrange(1 << 31), options={'start_state': str(arrival)})
            except _native.StartStateError as error:      # not a state of the route as it stands
                print(f"  {arrival.name} refused: {error}", flush=True)
                files.remove(arrival)
                endings['refused'] += 1
                if not files:
                    raise SystemExit("every arrival was refused") from error
                continue
            entry = env.snapshot()
            ending, actions = walk(env, route(wall, spot, way), rng)
            r = ram(env)
            if ending == 'there' and not acceptable(r):
                ending = 'unsafe'
            elif ending == 'there' and DIRS.get(r[LINK_DIR]) != want:
                ending = 'other facing'
            endings[ending] += 1
            if ending != 'there':
                continue
            n = kept[wall]
            kept[wall] += 1
            face = DIRS.get(r[LINK_DIR], '?')
            facing[(wall, face)] += 1
            track = tracks / f'{DOOR}~phase-flush{wall}{n:03d}'
            track.mkdir(parents=True, exist_ok=True)
            (track / '0000.state').write_bytes(env.snapshot().state_file())
            (track / 'entry.state').write_bytes(entry.state_file())
            source = {'arrival': arrival.name, 'wall': wall, 'spot': [r[LINK_X], r[LINK_Y]], 'way': way,
                      'facing': face, 'walk': actions, 'shared_timer': r[SHARED_TIMER], 'hands_out': hands_out(r),
                      'hands_alive': hands_alive(r)}
            (track / 'trajectory.json').write_text(json.dumps({
                'start_state': DOOR, 'success': True, 'phase': 'flush', 'ending': None, 'steps': 1, 'actions': [],
                'health': hearts(r), 'source': source,
                'crafted': (f"2.0.4.0 T1 (the owner, Dec 8: hands from every side): Link walked from the real 7x0d "
                            f"arrival {arrival.name} (a harvested start: the room's reset rule only) "
                            f"({len(actions)} actions, {way}) to the {wall} wall at ({r[LINK_X]:02X},{r[LINK_Y]:02X}) "
                            f"facing {face}; nothing written after the reset "
                            f"(scripts/experiments/r44_7x0d_flush_starts.py)")}, indent=1))
            break
        if sum(kept.values()) % 30 == 0:
            print(f"  {dict(kept)} kept of {dict(tried)} walks; endings {dict(endings)}; {time.time() - t0:.0f} s",
                  flush=True)
    return {'kept': dict(kept), 'tried': dict(tried), 'endings': dict(endings),
            'facing': {f'{w}:{f}': n for (w, f), n in sorted(facing.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--per-wall', type=int, default=100)
    parser.add_argument('--seed', type=int, default=4401)
    parser.add_argument('--arrivals', type=Path)
    parser.add_argument('--snapshot')
    args = parser.parse_args()
    require_job()
    if args.arrivals is None:
        args.snapshot = args.snapshot or paths.current_name('harvested')
        args.arrivals = paths.data('harvested', args.snapshot) / FAMILY
    args.out.mkdir(parents=True, exist_ok=True)
    summary = build(args.out, args.arrivals.resolve(), args.per_wall, args.seed)
    summary.update({'arrivals': str(args.arrivals.resolve()), 'snapshot': args.snapshot, 'seed': args.seed,
                    'per_wall': args.per_wall, 'commit': code_commit(), 'door': DOOR, 'family': FAMILY})
    (args.out / 'flush_starts.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    sys.exit(main())
