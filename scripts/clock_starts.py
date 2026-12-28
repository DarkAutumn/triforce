#!/usr/bin/env python3
"""7x0d's starts under the clock (2.1.0.0): the Wallmaster room at the first decision after Link took a clock while
Wallmasters were still in the wall, each a moment of real play.

**Why.** Under the clock the hands stop in the wall, so the room is never clear (``GameView.clock_strands``,
~/zelda/2.0.3.0-clocks.md section 4). The objective is then out by the W door and in again, and no network has
learnt it: a training reset draws such a moment about 3 times in 1,000 visits.
``specialists/d3first/_clock_starts.yaml`` draws these.

**Which moments.** Runs of 7x0d from whole games' arrivals (``eval-chain --from 7_0dw_0 --arrivals SET --stop-at
7:0x29 --replays``): in every run whose replay holds the retreat as an objective, the first decision with it. The
runs' own seeds and the games their arrivals come from must both be the training's (``scripts/training_set.py``);
each run gives one start.

**How a start is made** (``scripts/open_wall_starts.py``'s way). The run's start (its arrival with the run's
own draws in it: the random state, the drop counters), reset exactly in the Wallmaster task's env, and the run's
recorded decisions stepped one by one up to the moment, the whole RAM compared with the replay's before each. A run
that differs anywhere is dropped. The start is the env's snapshot there with its watch: nothing else is written
into the machine.

**What is written**, phase tracks of kind ``clock`` (``env::curriculum`` "Phase starts"):
``<OUT>/wallmaster/d3first_7_0dw_0~phase-clock<seed>/0000.state``, ``entry.state`` (the arrival: the room's entry
facts for the env) and ``trajectory.json`` (``source``: the run, the arrival, the frame, Link's place, the hands
left, how the run ended). ``<OUT>/clock_starts.json``: what was built from what, and what was dropped and why. The
folder is an input of a trajectories snapshot (``scripts/experiments/r40_tracks.py audit``, then ``compose --add``),
never ``triforce/states``.

    triforce job run --agent A --task T --subtask clock --desc "..." --timeout 30m -- \\
        .venv/bin/python scripts/clock_starts.py REPLAYS_DIR [REPLAYS_DIR ...] --harvest SET --out DIR"""
import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

FAMILY, KEY, DOOR, PHASE = 'wallmaster', 'wallmaster@d3first', 'd3first_7_0dw_0', 'clock'
LEVEL, ROOM, ENTRY = 7, 0x0D, 'W'
TAG = '~phase-clock'
BACK = '7:0x0c'                     # the retreat's room, as a replay's targets name it
LINK_X, LINK_Y, OBJ_TYPE, OBJ_STATE, OBJ_SPAWN, INV_CLOCK = 0x70, 0x84, 0x34F, 0xAC, 0x405, 0x66C
WALLMASTER = 0x27
ARRIVAL = re.compile(r'^d3first_7_0dw_h(\d+)_\d+$')


def hands(ram) -> dict:
    """The Wallmasters left: ``waiting`` in the wall (state 0) and ``out`` of it, the dying ones not counted."""
    states = [ram[OBJ_STATE + s] for s in range(1, 12)
              if ram[OBJ_TYPE + s] == WALLMASTER and ram[OBJ_SPAWN + s] < 0x10]
    return {'waiting': states.count(0), 'out': len(states) - states.count(0)}


def moment(targets: list, frames: list):
    """The index of the first decision that has the clock's retreat as its objective, None without one."""
    first = next((t['frame'] for t in targets if t['retreats'] == [BACK] and not t['next_rooms']), None)
    return None if first is None else next((k for k, frame in enumerate(frames) if frame >= first), None)


def build(path: Path, seed: int, harvest: Path, out: Path) -> dict:
    """The start of one run written under ``out``: its row of the summary (``written`` the track, ``none`` for a run
    without the moment, ``dropped`` why)."""
    from triforce import _native                            # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import task_yaml             # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist        # pylint: disable=import-outside-toplevel
    replay = _native.Replay(path.read_bytes())
    arrival = replay.source['name']
    row = {'seed': seed, 'arrival': arrival, 'ending': path.stem.split('-', 1)[1]}
    frames = replay.decisions()['frame'].tolist()
    at = moment(replay.targets(), frames)
    if at is None:
        return {**row, 'none': 'no retreat'}
    actions = [choice['chosen'][0] for choice in replay.choices(1)]
    states = harvest / FAMILY
    player = _native.ReplayPlayer(path.read_bytes(), str(states))
    player.step(1)                                  # the run's own draws (random state, drop counters) enter here
    start = player.save_state()
    rams = []
    for frame in frames[:at + 1]:
        player.step(frame - player.frame)
        rams.append(bytes(player.ram()))
    fields = load_specialist(task_yaml(KEY)).to_dict()
    fields.update(ram_randomization={}, curriculum={'enabled': False})
    env = _native.Env(_native.SpecialistConfig.from_json(json.dumps(fields)), strict_actions=False,
                      explicit_starts=True, exact_starts=True)
    with tempfile.TemporaryDirectory(prefix='clock-') as folder:
        state = Path(folder) / f'{arrival}.state'
        state.write_bytes(start)
        env.reset(seed=1, options={'start_state': str(state)})
    entry = env.snapshot()
    for k, ram in enumerate(rams):
        ours = bytes(env.state.ram)
        if ours != ram:
            changed = [hex(i) for i in range(len(ours)) if ours[i] != ram[i]][:12]
            return {**row, 'dropped': f'diverged before decision {k} (frame {frames[k]}): {changed}'}
        if k == at:
            break
        _, _, terminated, truncated, info = env.step(actions[k])
        if terminated or truncated:
            return {**row, 'dropped': f"the env's episode ended before the moment ({info.get('ending')})"}
    ram = rams[at]
    if not ram[INV_CLOCK] or (ram[0x10], ram[0xEB]) != (LEVEL, ROOM):
        return {**row, 'dropped': 'not under the clock in 7x0d'}
    left = hands(ram)
    source = {'replay': path.name, 'seed': seed, 'arrival': arrival, 'frame': frames[at], 'decision': at,
              'link': [ram[LINK_X], ram[LINK_Y]], **left, 'ending': row['ending'],
              'checked': f'RAM equal to the replay before each of the {at + 1} decisions'}
    name = f'{DOOR}{TAG}{seed}'
    track = out / name
    track.mkdir()                                   # one run, one folder: never written over
    (track / '0000.state').write_bytes(env.snapshot().state_file())
    (track / 'entry.state').write_bytes(entry.state_file())
    hearts = (ram[0x66F] & 0x0F) + (1.0 if ram[0x670] >= 0x80 else 0.5 if ram[0x670] else 0.0)
    (track / 'trajectory.json').write_text(json.dumps({
        'start_state': DOOR, 'success': True, 'phase': PHASE, 'ending': None, 'steps': 1, 'actions': [],
        'health': hearts, 'source': source,
        'crafted': (f"7x0d just after the clock (scripts/clock_starts.py): arrival {arrival} reset exactly and the "
                    f"{at} recorded decisions of run {seed} replayed, the machine checked against the replay's at "
                    f"each; {left['waiting']} Wallmasters in the wall, {left['out']} out; nothing written after the "
                    f"reset")},
        indent=1), encoding='utf-8')
    return {**row, 'written': name, **{k: source[k] for k in ('link', 'waiting', 'out', 'frame')}}


def refuse_measured(path: Path, arrival: str):
    """Stops the build at a run whose arrival is not of 7x0d's door and of a game training may learn from."""
    from training_set import allowed                        # pylint: disable=import-outside-toplevel,import-error
    named = ARRIVAL.match(arrival)
    if not named or not allowed(int(named.group(1))):
        raise SystemExit(f'{path.name} starts at {arrival}: no 7x0d arrival of a training game')


def _build(args) -> dict:
    """``build`` in a worker: a failure of one run is that run's ``dropped`` row."""
    path, seed, harvest, out = args
    try:
        return build(path, seed, harvest, out)
    except Exception as error:                      # pylint: disable=broad-except
        return {'seed': seed, 'dropped': f'{type(error).__name__}: {error}'}


def summary_of(rows: list) -> dict:
    written = [r for r in rows if 'written' in r]
    tally = lambda key: dict(sorted(Counter(str(r[key]) for r in written).items()))
    return {'runs': len(rows), 'written': len(written), 'none': sum('none' in r for r in rows),
            'dropped': [r for r in rows if 'dropped' in r], 'arrivals': len({r['arrival'] for r in written}),
            'by_ending': tally('ending'), 'by_waiting': tally('waiting'), 'by_out': tally('out')}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('replays', nargs='+', type=Path, metavar='REPLAYS_DIR')
    parser.add_argument('--harvest', required=True, type=Path, help="the arrivals' harvested snapshot folder")
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args(argv)
    from triforce import _native, jobs                      # pylint: disable=import-outside-toplevel
    from triforce.provenance import code_commit             # pylint: disable=import-outside-toplevel
    from training_set import allowed                        # pylint: disable=import-outside-toplevel,import-error
    jobs.require_job()
    work = {}
    for path in (p for folder in args.replays for p in sorted(folder.glob('*.tfreplay'))):
        seed = int(path.name.split('-')[0])
        if not allowed(seed):
            raise SystemExit(f'{path} is of seed {seed}, a measured game')
        if seed in work:
            raise SystemExit(f'two runs of seed {seed}: a start is named by its run')
        refuse_measured(path, _native.Replay(path.read_bytes()).source.get('name', ''))
        work[seed] = (path, seed, args.harvest, args.out / FAMILY)
    tracks = args.out / FAMILY
    tracks.mkdir(parents=True, exist_ok=True)
    if any(tracks.iterdir()):
        raise SystemExit(f'{tracks} is not empty: a build is made in one go')
    rows = []
    with Pool(args.jobs) as pool:
        for row in pool.imap_unordered(_build, work.values()):
            rows.append(row)
            jobs.progress(len(rows), len(work), 'runs')
    rows.sort(key=lambda r: r['seed'])
    summary = {'kind': 'clock-starts', 'phase': PHASE, 'door': DOOR, 'replays': [str(p) for p in args.replays],
               'harvest': str(args.harvest), 'commit': code_commit(), **summary_of(rows)}
    (args.out / 'clock_starts.json').write_text(json.dumps({**summary, 'rows': rows}, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))
    return 0 if summary['written'] else 1


if __name__ == '__main__':
    sys.exit(main())
