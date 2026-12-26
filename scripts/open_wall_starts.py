#!/usr/bin/env python3
"""8x3e's starts with its own hole open (Dec 25, for the generation after 2.0.6.0): the room with its N bomb wall open and
Link in its N half, each a moment of a real game.

**Why.** 8:0x3e (Blue Lagoon 2: six Blue Darknuts, all to be killed for the E shutter) has a bomb wall N that is no way of
the route. A weapon bomb laid near it opens it, and 91 of 2.0.6.0's 5,000 official games ended through that hole in 8x2e:
each time his own bomb had opened it and he chose MOVE N, nobody shoved him, and the critic saw no loss coming (PreFacts,
~/zelda/research/next-version/pre/1b-wrong-door-8x3e.md). The wall opens in 23% of the games, and once it is open he
leaves by it in 7.9%. A training reset starts at the door with the wall shut, so a teacher meets the open hole only after
its own bomb. The wrong exit pays what any does (`exit-wrong`: terminated, -20 and the hearts' price).

**Which moments.** Every visit of the given games to 8x3e by the route's own way in (from S) whose record says Link laid
a bomb is scanned at its decisions on the emulator alone: the N wall open (asm:CurOpenedDoors ``$EE`` bit 3) and Link's
corner in the N half of the floor (Y ``$5D``-``$8D``: ``HOLE``, ``HALF``), not in the hole. Darknuts alive or dead: seven of
the 91 left with all six dead. One decision a visit is taken, drawn alike among the visit's (``--seed``), so the starts are
spread over the moments and the games, those that went on to win and those that left by the hole alike.

**How a start is made** (``scripts/experiments/r44_6x39_clear_starts.py``'s way). The visit's arrival, as
``python -m triforce.arrivals harvest`` makes it, reset exactly in the Darknut task's env, and the visit's recorded
decisions stepped one by one up to the moment, the whole RAM compared with the replay's before each. A visit that differs
anywhere is dropped. The start is the env's snapshot there with its watch: nothing is written into the machine.

**What is written**, phase tracks of kind ``open-wall`` (``env::curriculum`` "Phase starts"):
``<OUT>/darknut/d3first_8_3es_0~phase-wall<seed>v<visit>/0000.state``, ``entry.state`` (the arrival: the room's entry
facts for the env) and ``trajectory.json`` (``source``: the game, the visit, the frame, Link's place, the Darknuts alive,
and how the visit ended in the game). ``<OUT>/open_wall_starts.json``: what was built from what, what was dropped and why,
and the counts by ending, by Darknuts alive and by distance. The folder is an input of a trajectories snapshot
(``scripts/experiments/r40_tracks.py audit``, then ``compose --add``), never ``triforce/states``. A task draws them with
``specialists/d3first/_open_wall_starts.yaml``.

    triforce job run --agent A --task T --subtask open-wall --desc "..." --timeout 30m -- \\
        .venv/bin/python scripts/open_wall_starts.py SET.jsonl [SET.jsonl ...] --out DIR [--seed 8303] [--jobs 8]

(SET: whole games training may learn from, ``scripts/training_set.py``.)"""
import argparse
import json
import random
import sys
import tempfile
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

FAMILY, KEY, DOOR, PHASE = 'darknut', 'darknut@d3first', 'd3first_8_3es_0', 'open-wall'
LEVEL, ROOM, ENTRY = 8, 0x3E, 'S'
TAG = '~phase-wall'
LINK_X, LINK_Y, OPENED_DOORS, OBJ_TYPE = 0x70, 0x84, 0xEE, 0x34F
OBJ_HEALTH, OBJ_SPAWN = 0x485, 0x405
NORTH = 0x08                        # $EE's bit of the N door
DARKNUTS = (0x0B, 0x0C)             # red, blue
HOLE = (0x78, 0x5D)                 # Link's corner on the floor right below the N hole
HALF = 0x8D                         # the middle of the floor's Y range, $5D-$BD


def darknuts_alive(ram) -> int:
    """Darknuts alive: their type in the slot, health left, no death sparkle (asm:ObjMetastate `$10` and up)."""
    return sum(ram[OBJ_TYPE + s] in DARKNUTS and ram[OBJ_HEALTH + s] >> 4 > 0 and ram[OBJ_SPAWN + s] < 0x10
               for s in range(1, 12))


def distance(ram) -> int:
    """Pixels from Link's corner to the hole's foot, the larger of the two axes."""
    return max(abs(int(ram[LINK_X]) - HOLE[0]), abs(int(ram[LINK_Y]) - HOLE[1]))


def by_the_open_wall(ram) -> bool:
    """The moment: the N wall open and Link in the N half of the room, not in the hole."""
    return bool(ram[OPENED_DOORS] & NORTH) and HOLE[1] <= ram[LINK_Y] <= HALF


def visits(run: dict) -> list:
    """The indices of the run's visits to 8x3e by the route's way in on which Link laid a bomb."""
    from triforce.arrivals import run_arrivals              # pylint: disable=import-outside-toplevel
    found, _ = run_arrivals(run['rooms'])
    return [a['record']['index'] for a in found
            if a['room'] == (LEVEL, ROOM, False) and a['entry'] == ENTRY and a['record'].get('bombs_used')]


def recorded(replay, index: int) -> tuple:
    """(the ROOM event, the visit's record, its end frame, its decisions [(frame, label)]) of the run's room ``index``."""
    events = replay.events()
    room = [e for e in events if e['type'] == 'room'][index]
    visit = [e for e in events if e['type'] == 'visit'][index]
    if visit['record']['index'] != index:
        raise ValueError(f"the replay's visit {index} is recorded as {visit['record']['index']}")
    labels = [c['chosen'][0] for c in replay.choices(1)]
    frames = replay.decisions()['frame'].tolist()
    return room, visit['record'], visit['frame'], [(f, a) for f, a in zip(frames, labels)
                                                   if room['frame'] <= f < visit['frame']]


def build_visit(path: Path, seed: int, index: int, out: Path, draw: int) -> dict:
    """The start of one visit written under ``out``: its row of the summary (``written`` the track, ``none`` for a
    visit without the moment, ``dropped`` why)."""
    from triforce import _native                            # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import task_yaml             # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist        # pylint: disable=import-outside-toplevel
    data = path.read_bytes()
    room, record, end, decisions = recorded(_native.Replay(data), index)
    row = {'seed': seed, 'visit': index, 'outcome': record['outcome']}
    if (room['level'], room['room'], room['in_cave']) != (LEVEL, ROOM, False):
        raise ValueError(f'{path.name}: room {index} is not 8x3e')
    player = _native.ReplayPlayer(data)
    player.seek(decisions[0][0])
    rams = []
    for frame, _ in decisions:
        player.step(frame - player.frame)
        rams.append(bytes(player.ram()))
    row['wall_open'] = any(ram[OPENED_DOORS] & NORTH for ram in rams)
    moments = [k for k, ram in enumerate(rams) if by_the_open_wall(ram)]
    if not moments:
        return {**row, 'none': 'the wall open, never in the N half after' if row['wall_open'] else 'the wall shut'}
    at = random.Random(f'{draw}:{seed}:{index}').choice(moments)
    arrival = next((a for a in _native.replay_arrivals(data) if a['index'] == index), None)
    if arrival is None or arrival['entry'] != ENTRY or arrival['family'] != FAMILY:
        return {**row, 'dropped': 'no arrival of the visit (replay_arrivals)'}
    fields = load_specialist(task_yaml(KEY)).to_dict()
    fields.update(ram_randomization={}, curriculum={'enabled': False})
    env = _native.Env(_native.SpecialistConfig.from_json(json.dumps(fields)), strict_actions=False, explicit_starts=True,
                      exact_starts=True)
    with tempfile.TemporaryDirectory(prefix='open-wall-') as folder:
        start = Path(folder) / f"{DOOR[:-2]}_h{seed}_{index}.state"        # its door, as harvested
        start.write_bytes(arrival['state'])
        env.reset(seed=1, options={'start_state': str(start)})
    entry = env.snapshot()
    for k, (frame, action) in enumerate(decisions[:at + 1]):
        ours = bytes(env.state.ram)
        if ours != rams[k]:
            changed = [hex(i) for i in range(len(ours)) if ours[i] != rams[k][i]][:12]
            return {**row, 'dropped': f'diverged before decision {k} (frame {frame}): {changed}'}
        if k == at:
            break
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return {**row, 'dropped': f"the env's episode ended before the moment ({info.get('ending')})"}
    ram = rams[at]
    name = f'{DOOR}{TAG}{seed:04d}v{index}'
    source = {'replay': path.name, 'seed': seed, 'visit': index, 'arrival_frame': arrival['captured'],
              'entry_frame': room['frame'], 'frame': decisions[at][0], 'decision': at, 'moments': len(moments),
              'link': [ram[LINK_X], ram[LINK_Y]], 'distance': distance(ram), 'darknuts': darknuts_alive(ram),
              'outcome': record['outcome'], 'frames_to_the_visits_end': end - decisions[at][0],
              'checked': f'RAM equal to the replay before each of the {at + 1} decisions'}
    track = out / name
    track.mkdir()                                   # one visit, one folder: never written over
    (track / '0000.state').write_bytes(env.snapshot().state_file())
    (track / 'entry.state').write_bytes(entry.state_file())
    hearts = (ram[0x66F] & 0x0F) + (1.0 if ram[0x670] >= 0x80 else 0.5 if ram[0x670] else 0.0)
    (track / 'trajectory.json').write_text(json.dumps({
        'start_state': DOOR, 'success': True, 'phase': PHASE, 'ending': None, 'steps': 1, 'actions': [],
        'health': hearts, 'source': source,
        'crafted': (f"8x3e with its N wall open (scripts/open_wall_starts.py): game {seed} ({path.name}), visit "
                    f"{index}, frame {source['frame']}, its arrival reset exactly and its {at} recorded decisions "
                    f"replayed, the machine checked against the replay's at each; {source['darknuts']} Darknuts alive, "
                    f"Link at ({ram[LINK_X]:02X},{ram[LINK_Y]:02X}); in the game the visit ended {record['outcome']}; "
                    f"nothing written after the reset")}, indent=1), encoding='utf-8')
    return {**row, 'written': name, **{k: source[k] for k in ('link', 'distance', 'darknuts', 'frame')}}


def _build(args) -> dict:
    """``build_visit`` in a worker: a failure of one visit is that visit's ``dropped`` row."""
    path, seed, index, out, draw = args
    try:
        return build_visit(path, seed, index, out, draw)
    except Exception as error:                      # pylint: disable=broad-except
        return {'seed': seed, 'visit': index, 'dropped': f'{type(error).__name__}: {error}'}


def summary_of(rows: list) -> dict:
    written = [r for r in rows if 'written' in r]
    tally = lambda key, among: dict(sorted(Counter(str(r[key]) for r in among).items()))
    return {'visits_with_a_bomb': len(rows), 'wall_opened': sum(bool(r.get('wall_open')) for r in rows),
            'written': len(written), 'none': tally('none', [r for r in rows if 'none' in r]),
            'dropped': [r for r in rows if 'dropped' in r],
            'by_ending': tally('outcome', written), 'by_darknuts': tally('darknuts', written),
            'by_distance': dict(sorted(Counter(8 * (r['distance'] // 8) for r in written).items()))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('sets', nargs='+', type=Path, metavar='SET.jsonl')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=8303, help="draws each visit's moment")
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args(argv)
    from triforce import jobs                               # pylint: disable=import-outside-toplevel
    from triforce.provenance import code_commit             # pylint: disable=import-outside-toplevel
    from triforce.visit_index import SetFiles               # pylint: disable=import-outside-toplevel
    from training_set import allowed                        # pylint: disable=import-outside-toplevel,import-error
    jobs.require_job()
    started = time.time()
    tracks = args.out / FAMILY
    tracks.mkdir(parents=True, exist_ok=True)
    if any(tracks.iterdir()):
        raise SystemExit(f'{tracks} is not empty: a build is made in one go')
    work, seeds, entered = [], set(), 0
    for records in args.sets:
        files = SetFiles(records)
        for run in files.runs():
            seed = int(run['seed'])
            if seed in seeds:
                raise SystemExit(f'two games of seed {seed}: a start is named by its game')
            if not allowed(seed):
                raise SystemExit(f'{records} holds seed {seed}, a measured game: take the training seeds out of the set '
                                 f'first (scripts/training_set.py)')
            seeds.add(seed)
            entered += any((r['level'], r['room']) == (LEVEL, f'0x{ROOM:02x}') for r in run['rooms'])
            work += [(files.replay(seed), seed, index, tracks, args.seed) for index in visits(run)]
    print(f'{len(seeds)} games, {entered} entered 8x3e, {len(work)} visits with a bomb laid; {time.time() - started:.0f} s',
          flush=True)
    rows = []
    with Pool(args.jobs) as pool:
        for row in pool.imap_unordered(_build, work):
            rows.append(row)
            jobs.progress(len(rows), len(work), 'visits')
    rows.sort(key=lambda r: (r['seed'], r['visit']))
    summary = {'kind': 'open-wall-starts', 'phase': PHASE, 'door': DOOR, 'sets': [str(s) for s in args.sets],
               'games': len(seeds), 'games_entering': entered, 'seed': args.seed, 'commit': code_commit(),
               **summary_of(rows)}
    (args.out / 'open_wall_starts.json').write_text(json.dumps({**summary, 'rows': rows}, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))
    return 0 if summary['written'] else 1


if __name__ == '__main__':
    sys.exit(main())
