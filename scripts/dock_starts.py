#!/usr/bin/env python3
"""2.0.5.1 (the owner, Dec 18; CaveEntry's proposal 2, "Teach the moment"): dock starts, Link in the water on a dock
warp's spot with RECORDER offered, at moments spread over the Zora's cycle, for the two dock warps of ``d3first``
(0:0x3f from N, 0:0x55 from N; ow-zora's task draws them at ``curriculum.phase_starts``).

**Why** (``~/zelda/research/cave-reentry/README.md`` "Why the RECORDER at 0x3f fails to carry Link"). The dock warp's
RECORDER freezes the game for the plays (about 305 frames), then the whirlwind needs about 47 more to reach Link. A
whirlwind picks him up by the ordinary touch test (asm:Whirlwind_Update_Full@CheckCollision), so a hit in those 47
frames (his invincibility timer running) lets it go by, and none comes again in that visit. What hits him is what was
already coming when he played: the freeze stops the Zora and its fireball and lets them go on into the window. Every
miss in the replays is so, and the same play started 4-44 frames later carried every time. 2.0.5.0 plays at the first
chance on arriving: its walk from the raft to the spot takes the same time in every game, so in training it stood on
the spot at one slice of the Zora's cycle and never saw what a play into a surfaced Zora costs.

**The Zora** (zelda-asm ``docs/enemies.md`` "Zora", asm:Burrower_Update, asm:Zora_Update): it never moves; a cycle of
about 195 frames: state 1 a mound (32 frames), states 2-4 surfaced (15 + 34 + 16; the one fireball on the third frame
of state 3, 17 frames after it surfaces, aimed once at Link, held 15 frames and then flown at 1.25-1.75 pixels a
frame), state 5 a mound (96), then a new Zora on another random water square. Only the magic shield stops the fireball.

**Build.** Each start is one walk: a real arrival at the dock's door (an arrival file of a harvested snapshot, taken
as the training takes a harvested start: its hearts, bag and counters kept, the reset's draw of the room's spawn
values and the RNG), then the env's own MOVE, CLIP and WAIT actions along the way 2.0.5.0 walks to its spot (0x3f:
off the dock S, W below it, CLIP N beside the dock at X ``$58``, 149 of its 150 demonstration visits; 0x55: off the
dock S, E below it to the screen's edge, the wrap, CLIP N at X ``$20``, 145 of 150), then a wait on the spot: start
``i`` of a door waits ``OFFSETS[i % len]`` frames (every multiple of 4 below ``--span``, a little over one cycle, each
alike often), so the starts stand at every part of the cycle however the walk's own timing falls. Nothing is written
into the machine after the reset: the Zora, its fireball, the other monsters and Link are where the walk and the wait
left them (a fireball that came during the wait has hit him: those starts hold him flashing, as waiting does). A walk
that leaves the room, ends the episode or does not reach the spot is dropped, and so is a wait after which RECORDER is
not offered (Link knocked off the spot).

**Kept** as phase tracks (``env::curriculum`` "Phase starts", kind ``dock``): one point each,
``<OUT>/ow-zora/<door>~phase-dock<NNN>/0000.state`` (the snapshot with its watch), ``entry.state`` (the arrival as the
reset left it: the room's entry facts for the env) and ``trajectory.json`` (``start_state`` the door's seed state,
``success: true``, ``phase: "dock"``, ``steps: 1``, ``actions: []``, ``source``: the arrival, the walk, the wait, what
the Zora and its fireball were doing, and ``play_now``: how a RECORDER played at once from the start ends, ``carried``
or ``missed``, played here and taken back). ``<OUT>/dock_starts.json``: what was built from what, each door's starts
by the Zora's state and by ``play_now``. The folder is an input of a trajectories snapshot (``r40_tracks.py compose
--add``), never ``triforce/states``. A task draws them with ``curriculum: {phase_starts: SHARE}``: a start is a moment
inside the room (its bag and counters kept, the hearts drawn, the RNG drawn again), never retired.

    triforce job run --agent A --task T --subtask dock-starts --desc 'dock starts' --timeout 30m -- \\
        .venv/bin/python scripts/dock_starts.py OUT [--per-door N] [--seed S] [--span FRAMES] [--docks 0x3f 0x55] \\
        [--arrivals DIR | --snapshot NAME]
                 (--arrivals: a harvested snapshot's ow-zora folder; --snapshot: a store harvested snapshot's name;
                  default: the store's current harvested snapshot)
"""
import argparse
import json
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

FAMILY, ROUTE, PHASE = 'ow-zora', 'd3first', 'dock'
LEVEL, ROOM, GAME_MODE, PLAY = 0x10, 0xEB, 0x12, 5
OBJ_X, OBJ_Y, OBJ_TIMER, OBJ_STATE, OBJ_TYPE = 0x70, 0x84, 0x28, 0xAC, 0x34F
LINK_INVINCIBLE = 0x4F0                 # ObjInvincibilityTimer, Link's slot: $18 on a hit, about 48 frames
ZORA, FIREBALL = 0x11, 0x55             # object types (asm:Zora_Update, asm:Fireball_Shoot)
ZORA_STATES = {0: 'under', 1: 'mound-rising', 2: 'surfaced-before-shot', 3: 'surfaced', 4: 'surfaced-sinking',
               5: 'mound-sunk'}
SHOT_TIMER = 0xFD                       # state 3 starts at $FF; the Zora shoots on $FD and cuts the timer to $20
CYCLE = 195                             # frames from mound to mound (enemies.md "Zora", trace)
SPAN = 196                              # the waits' range: the multiples of 4 below it cover a cycle
MAX_WALK, MAX_PLAY = 120, 120           # decisions a walk to the spot, a RECORDER's episode may take
MOVES = [f'MOVE {d} {n}' for n in (4, 8, 16, 32) for d in 'NSWE']
# What a seed start's draws would write and a harvested start keeps: hearts, bombs, the kill streak, the help drop
# counters, the drop cycle.
KEPT = (0x66F, 0x670, 0x658, 0x627, 0x50, 0x51, 0x52A)

# room -> (door's entry side, the way to the spot, the spot's X); the route step is the room's `exit: recorder` one.
DOCKS = {0x3f: ('N', 'beside', 0x58), 0x55: ('N', 'wrap', 0x20)}
# 0x55, the models' way: the land below the dock to the screen's E edge (the wrap leaves from its upper lane).
WRAP_LANE = [(128, 157), (208, 157), (208, 133)]


def ram(env) -> bytes:
    return bytes(env.state.ram)


def hearts(r: bytes) -> float:
    return (r[0x66F] & 0x0F) + (1.0 if r[0x670] >= 0x80 else 0.5 if r[0x670] else 0.0)


def ok_of(obs):
    """``ok(text)``: whether the observation's mask offers the action."""
    from triforce.demos import action_indices, facing_of, legal   # pylint: disable=import-outside-toplevel
    mask, facing = obs['action_mask'], facing_of(obs)

    def ok(step):
        try:
            return legal(mask, action_indices(step, facing if step.split()[0] == 'WAIT' else None))
        except ValueError:
            return False
    return ok


def zora(r: bytes) -> dict:
    """What the room's Zora and its fireball are doing: ``state`` (``ZORA_STATES``; ``under`` with no Zora object: the
    frame between two, or a killed one), ``timer`` (the state's frames left), ``shot`` (it has fired this surfacing),
    ``fireballs`` (each fireball's position), ``at`` (the Zora's)."""
    found = {'state': ZORA_STATES[0], 'timer': 0, 'shot': False, 'at': None,
             'fireballs': [[r[OBJ_X + s], r[OBJ_Y + s]] for s in range(1, 12) if r[OBJ_TYPE + s] == FIREBALL]}
    for slot in range(1, 12):
        if r[OBJ_TYPE + slot] == ZORA:
            state, timer = r[OBJ_STATE + slot], r[OBJ_TIMER + slot]
            shot = state == 4 or (state == 3 and timer < SHOT_TIMER)
            name = 'surfaced-before-shot' if state == 3 and not shot else ZORA_STATES.get(state, f'state-{state}')
            found.update(state=name, timer=timer, shot=shot, at=[r[OBJ_X + slot], r[OBJ_Y + slot]])
    return found


def moment(z: dict) -> str:
    """The stratum a start is counted in: the Zora's state, and for the mounds and the gap whether a fireball of the
    last surfacing is still out."""
    if z['state'].startswith('surfaced'):
        return 'surfaced-after-shot' if z['shot'] else 'surfaced-before-shot'
    return f"{z['state']}{'+fireball' if z['fireballs'] else ''}"


def toward(ok, x: int, y: int, tx: int, ty: int, row_first: bool) -> str:
    """One MOVE of a leg toward (tx, ty): onto the leg's line first, then along it."""
    dx, dy = tx - x, ty - y
    legs = [('S' if dy > 0 else 'N', abs(dy)), ('E' if dx > 0 else 'W', abs(dx))]
    for letter, far in legs if row_first else legs[::-1]:
        if far >= 4:
            return next((s for s in ((f'MOVE {letter} 8',) if far >= 14 else ()) + (f'MOVE {letter} 4',) if ok(s)),
                        'WAIT 4')
    return 'WAIT 4'


class Way:
    """The way from the raft's end to the water spot (r59_ow_hits.dock_rule's ways without its look-ahead): `beside`
    (0x3f) S off the dock, W along the land below it until the clip N is offered; `wrap` (0x55) S off the dock, E
    along `WRAP_LANE` to the screen's edge, CLIP E (the wrap onto the room's W part), then onto `spot_x`'s column
    ([`aligning`]) and CLIP N. None once the column was missed too often (the walk is dropped)."""

    def __init__(self, kind: str, spot_x: int):
        self.kind, self.spot_x, self.leg, self.unaligned = kind, spot_x, 0, 0

    def __call__(self, env, obs):
        ok, r = ok_of(obs), ram(env)
        x, y = r[OBJ_X], r[OBJ_Y]
        if ok('MOVE S 4') and not ok('MOVE W 4'):                   # on the dock below its trigger
            return 'MOVE S 4'
        if self.kind == 'beside':
            return 'CLIP N' if ok('CLIP N') else next((s for s in ('MOVE W 4', 'MOVE S 4') if ok(s)), 'WAIT 4')
        if x < 64:                                                  # past the wrap, on the W part
            if x == self.spot_x and ok('CLIP N'):
                return 'CLIP N'
            if x < self.spot_x - 24:
                return 'MOVE E 4' if ok('MOVE E 4') else 'WAIT 4'
            step = aligning(env, obs, self.spot_x)
            if step is None:                # a step toward the column: another fraction of a pixel, and again
                self.unaligned += 1
                toward_it = 'MOVE E 4' if x < self.spot_x else 'MOVE W 4' if x > self.spot_x else 'WAIT 4'
                step = toward_it if ok(toward_it) else 'WAIT 4'
            return step if self.unaligned <= 12 else None
        if x >= 224 and ok('CLIP E'):
            return 'CLIP E'
        while self.leg < len(WRAP_LANE):
            tx, ty = WRAP_LANE[self.leg]
            if abs(tx - x) < 4 and abs(ty - y) < 4:
                self.leg += 1
                continue
            return toward(ok, x, y, tx, ty, row_first=self.leg != 1)
        # Along the upper lane to the screen's edge: a MOVE of 8 frames is about 11 pixels, and past X 240 Link walks
        # out E, so the last steps are the short ones.
        return next((s for s in (('MOVE E 8',) if x < 216 else ()) + ('MOVE E 4',) if ok(s)), 'WAIT 4')


ALIGN = [f'MOVE {d} {n}' for d in 'EW' for n in (4, 8, 16, 32)]


def aligning(env, obs, spot_x: int):
    """Past 0x55's wrap: the first MOVE of the shortest way along the row (one MOVE, else two) that leaves Link on the
    spot's column with the clip N offered, tried here and taken back; None when there is none. A MOVE's length is in
    frames (4 frames about 5 or 6 pixels) and Link's X after the wrap or a hit is off the 8-pixel grid, so walking at
    the column alone steps over it."""
    saved = env.save()

    def lands(steps: list) -> bool:
        """Plays `steps` from the saved point: whether Link ends on the column with the clip offered."""
        after, good = obs, True
        for step in steps:
            if not ok_of(after)(step):
                good = False
                break
            after, _, terminated, truncated, _ = env.step(step)
            if terminated or truncated or ram(env)[OBJ_X] >= 64:
                good = False
                break
        good = good and ram(env)[OBJ_X] == spot_x and ok_of(after)('CLIP N')
        env.load(saved)
        return good

    for steps in [[a] for a in ALIGN] + [[a, b] for a in ALIGN for b in ALIGN]:
        if lands(steps):
            return steps[0]
    return None


def walk(env, obs, way: Way, room: int):
    """(how it ended, the last observation, the actions): 'there' with RECORDER offered (Link on the water spot)."""
    actions = []
    while len(actions) < MAX_WALK:
        r = ram(env)
        if (r[LEVEL], r[ROOM]) != (0, room):
            return 'left', obs, actions
        if r[GAME_MODE] == PLAY and ok_of(obs)('RECORDER'):
            return 'there', obs, actions
        step = way(env, obs)
        if step is None:
            return 'unaligned', obs, actions
        actions.append(step)
        obs, _, terminated, truncated, info = env.step(step)
        if terminated or truncated:
            return info.get('ending') or 'ended', obs, actions
    return 'slow', obs, actions


def wait(env, obs, frames: int):
    """Waits on the spot for `frames` frames (WAIT 4; a shove's own MOVE while one runs, the mask's only action
    then): (how it ended, the last observation, the frames waited)."""
    waited = 0
    while waited < frames:
        ok = ok_of(obs)
        step = 'WAIT 4' if ok('WAIT 4') else next((m for m in MOVES if ok(m)), None)
        if step is None:
            return 'no wait offered', obs, waited
        obs, _, terminated, truncated, info = env.step(step)
        if terminated or truncated:
            return info.get('ending') or 'ended', obs, waited
        waited += int(info.get('frames', 4))
    return 'there', obs, waited


def play_now(env) -> dict:
    """How a RECORDER played at once ends, played here and taken back: ``carried`` (the task's success), ``missed``
    (the whirlwind gone by: `whirlwind-missed`), else the ending's name (a wrong landing after a hit between the
    plays: `exit-wrong`); with the frames it took. RECORDER again wherever it is offered (a hit cut the plays short),
    else a wait."""
    saved, frames = env.save(), 0
    ending, outcome = 'unfinished', None
    step = 'RECORDER'
    for _ in range(MAX_PLAY):
        obs, _, terminated, truncated, info = env.step(step)
        frames += int(info.get('frames', 0)) + int(info.get('menu_frames', 0))
        if terminated or truncated:
            ending, outcome = info.get('ending'), info.get('outcome')
            break
        ok = ok_of(obs)
        step = next((s for s in ('RECORDER', 'WAIT 4', *MOVES) if ok(s)), 'WAIT 4')
    env.load(saved)
    result = 'carried' if outcome == 'success' else 'missed' if ending == 'whirlwind-missed' else str(ending)
    return {'result': result, 'frames': frames}


def builder_config(arrivals: Path):
    """The family's task (`specialists/d3first/ow-zora.yaml`) with `arrivals` as its harvested states, no curriculum:
    an env with a start-state pool takes a reset named by one of the folder's files as a harvested start
    (`StartStatePool::is_harvested`), keeping the hearts, bag and counters the arrival holds; a seed start would
    write the task's `ram_randomization` draws."""
    from triforce.lab.collect import task_yaml             # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist        # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'builder.yaml'
        path.write_text(json.dumps({'extends': task_yaml(f'{FAMILY}@{ROUTE}'),
                                    'start_states': [f'0_{room:02x}*_[0-9]' for room in DOCKS],
                                    'harvested_states': str(arrivals), 'harvested_fraction': 1.0,
                                    'curriculum': {'enabled': False, 'phase_starts': 0.0}}))
        return load_specialist(str(path))


def check_harvested(env, files: list, checked: int = 5):
    """Refuses to build unless the env takes the arrivals as harvested starts: their kept bytes after its reset equal
    the file's own (loaded exactly, with no draw). A path that does not name the pool's harvested folder (a symlink,
    a relative path) would make them seed starts with the task's draws written in."""
    from triforce import _native                            # pylint: disable=import-outside-toplevel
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


def doors() -> dict:
    """room -> (the door's seed state stem `d3first_0_3fn_0`, its route step's index, way, spot X), checked against
    the route as it stands: each dock room has one `exit: recorder` step, entered from the side `DOCKS` says."""
    from triforce import entry_states                       # pylint: disable=import-outside-toplevel
    found = {}
    steps = entry_states.route_steps(ROUTE)
    chain = entry_states.route_chains(ROUTE)[0]
    for room, (entry, way, spot_x) in DOCKS.items():
        match = [s for s in steps if (s.level, s.room, s.in_cave, s.exit) == (0, room, False, 'recorder')]
        if len(match) != 1 or match[0].entry != entry or match[0].specialist != FAMILY:
            raise SystemExit(f"{ROUTE} has no one dock warp step of {FAMILY} in 0:0x{room:02x} from {entry}: "
                             f"{[(s.index, s.entry, s.specialist) for s in match]}")
        found[room] = (match[0].filename(chain)[:-len('.state')], match[0].index, way, spot_x)
    return found


def offsets(span: int) -> list:
    """The waits of a door's starts in order: every multiple of 4 below `span`, each once in `span // 4` starts, far
    apart from one start to the next (so the first few starts of a door already stand all over the cycle)."""
    count = max(1, span // 4)
    stride = next(s for s in range(max(1, round(count * 0.382)), count + 1) if _coprime(s, count))
    return [(i * stride % count) * 4 for i in range(count)]


def _coprime(a: int, b: int) -> bool:
    while b:
        a, b = b, a % b
    return a == 1


def build(out: Path, arrivals: Path, per_door: int, seed: int, span: int = SPAN, rooms=None) -> dict:
    from triforce import _native                            # pylint: disable=import-outside-toplevel
    config = builder_config(arrivals)
    env = _native.Env(config, strict_actions=False)
    rng = random.Random(seed)
    waits = offsets(span)
    tracks = out / FAMILY
    tracks.mkdir(parents=True, exist_ok=True)
    summary = {}
    t0 = time.time()
    for room, (door, step, way_kind, spot_x) in doors().items():
        if rooms is not None and room not in rooms:
            continue
        stem = door.rsplit('_', 1)[0]
        files = sorted(arrivals.glob(f'{stem}_h*.state'))
        if not files:
            raise SystemExit(f"no arrival of 0:0x{room:02x} ({stem}_h*.state) in {arrivals}")
        check_harvested(env, files)
        for old in tracks.glob(f'{door}~phase-{PHASE}*'):
            for file in old.iterdir():
                file.unlink()
            old.rmdir()
        endings, moments, plays, by_moment = Counter(), Counter(), Counter(), {}
        kept = attempt = 0
        while kept < per_door:
            attempt += 1
            if attempt > 20 * per_door + 40:
                raise SystemExit(f"0:0x{room:02x}: too many dropped walks ({dict(endings)})")
            arrival, frames = rng.choice(files), waits[kept % len(waits)]
            try:
                obs, _ = env.reset(seed=rng.randrange(1 << 31), options={'start_state': str(arrival)})
            except _native.StartStateError as error:      # not a state of the route as it stands
                print(f"  {arrival.name} refused: {error}", flush=True)
                files.remove(arrival)
                endings['refused'] += 1
                if not files:
                    raise SystemExit(f"0:0x{room:02x}: every arrival was refused") from error
                continue
            entry = env.snapshot()
            ending, obs, actions = walk(env, obs, Way(way_kind, spot_x), room)
            if ending == 'there':
                ending, obs, waited = wait(env, obs, frames)
            r = ram(env)
            if ending == 'there' and not ((r[LEVEL], r[ROOM]) == (0, room) and ok_of(obs)('RECORDER')):
                ending = 'off the spot'
            if ending == 'there' and r[OBJ_X] != spot_x:
                ending = 'another spot'
            endings[ending] += 1
            if ending != 'there':
                continue
            snapshot = env.snapshot()
            z, now = zora(r), play_now(env)
            when = moment(z)
            moments[when] += 1
            plays[now['result']] += 1
            by_moment.setdefault(when, Counter())[now['result']] += 1
            track = tracks / f'{door}~phase-{PHASE}{kept:03d}'
            track.mkdir(parents=True)
            (track / '0000.state').write_bytes(snapshot.state_file())
            (track / 'entry.state').write_bytes(entry.state_file())
            source = {'arrival': arrival.name, 'route_step': step, 'way': way_kind, 'walk': actions,
                      'wait': frames, 'waited': waited, 'spot': [r[OBJ_X], r[OBJ_Y]],
                      'invincible': r[LINK_INVINCIBLE], 'zora': z, 'moment': when, 'play_now': now}
            (track / 'trajectory.json').write_text(json.dumps({
                'start_state': door, 'success': True, 'phase': PHASE, 'ending': None, 'steps': 1, 'actions': [],
                'health': hearts(r), 'source': source,
                'crafted': (f"2.0.5.1 dock start (scripts/dock_starts.py): Link walked from the real arrival "
                            f"{arrival.name} (a harvested start) to 0:0x{room:02x}'s water spot at "
                            f"({r[OBJ_X]:02X},{r[OBJ_Y]:02X}) ({len(actions)} actions, the {way_kind} way), then "
                            f"{waited} frames waited; the Zora {z['state']}, {len(z['fireballs'])} fireball(s) out; "
                            f"a RECORDER at once: {now['result']}; nothing written after the reset")}, indent=1))
            kept += 1
            if kept % 50 == 0:
                print(f"  0:0x{room:02x}: {kept} kept of {attempt} walks; {dict(endings)}; {time.time() - t0:.0f} s",
                      flush=True)
        summary[f'0x{room:02x}'] = {
            'door': door, 'route_step': step, 'way': way_kind, 'spot_x': spot_x, 'arrivals': len(files),
            'kept': kept, 'walks': attempt, 'endings': dict(endings), 'moments': dict(sorted(moments.items())),
            'play_now': dict(plays),
            'play_now_by_moment': {when: dict(counts) for when, counts in sorted(by_moment.items())}}
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--per-door', type=int, default=392,
                        help="starts a dock (default 392: every wait of the span 8 times)")
    parser.add_argument('--seed', type=int, default=2051)
    parser.add_argument('--span', type=int, default=SPAN, help=f"the waits' range in frames (default {SPAN})")
    parser.add_argument('--docks', nargs='+', default=None, metavar='ROOM', help="only these rooms (0x3f, 0x55)")
    parser.add_argument('--arrivals', type=Path, help="a harvested snapshot's ow-zora folder")
    parser.add_argument('--snapshot', help="a store harvested snapshot's name")
    args = parser.parse_args(argv)
    from triforce import paths                              # pylint: disable=import-outside-toplevel
    from triforce.jobs import require_job                   # pylint: disable=import-outside-toplevel
    from triforce.provenance import code_commit             # pylint: disable=import-outside-toplevel
    require_job()
    if args.arrivals is None:
        args.snapshot = args.snapshot or paths.current_name('harvested')
        args.arrivals = paths.data('harvested', args.snapshot) / FAMILY
    rooms = None if args.docks is None else {int(room, 16) for room in args.docks}
    if rooms is not None and not rooms <= set(DOCKS):
        parser.error(f"--docks: the dock rooms are {', '.join(f'0x{room:02x}' for room in DOCKS)}")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {'kind': 'dock-starts', 'family': FAMILY, 'route': ROUTE, 'phase': PHASE,
               'arrivals': str(args.arrivals.resolve()), 'snapshot': args.snapshot, 'seed': args.seed,
               'per_door': args.per_door, 'span': args.span, 'commit': code_commit(),
               'docks': build(args.out, args.arrivals.resolve(), args.per_door, args.seed, args.span, rooms)}
    (args.out / 'dock_starts.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'docks'}, indent=1))
    for room, dock in summary['docks'].items():
        total = sum(dock['play_now'].values())
        print(f"0:{room}: {dock['kept']} starts of {dock['walks']} walks ({dock['endings']}); a RECORDER at once: "
              f"{dock['play_now']} ({100 * dock['play_now'].get('missed', 0) / max(1, total):.1f}% missed)")
        for when, counts in dock['play_now_by_moment'].items():
            n = sum(counts.values())
            print(f"    {when:28s} {n:4d} starts, {100 * counts.get('missed', 0) / n:5.1f}% missed at once")
    return 0


if __name__ == '__main__':
    sys.exit(main())
