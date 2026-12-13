"""2.0.4.0 (the 6x39 fix, plan item 81; `~/zelda/research/6x39.md`): 6x39's clear starts, the machine at the moment
of the clear in 2.0.3.0's own whole games, filed as T4's one-point phase tracks (`scripts/phase_starts.py`) for the
vire task (the walkers group's `vire@d3first`).

**Why.** In 2.0.3.0's 1000 fresh games 25 visits to 6:0x39 (the Room of No Drops: five Vires, in N, out by the E
shutter) took over 30 s and 5 were stuck, against none of 2.0.2.0's; every long one is long after the clear. The
network's way out of the room is "E to the wall, then N": right below the door, a trap above it (X `$D0`, Y
`$5D-$84`), where it presses N and S in turn whatever the target says. The teacher `gen3-walkers/s1` has the habit:
its only walk out of a clear in training is the curriculum track's, which reaches the door from below. These starts
put Link at the clear where real games left him (above the door, on the W side above the door's row, below it ...),
so the teacher learns the walk out from there. The owner (Dec 9): real states only, no Link written onto the wall.

**Which visits.** Every visit of the given replays to 6x39 entered from N (from 6:0x29, the step that fights it:
`d3first_6_39n_0`; a re-entry from another side is no such visit), its clear the first TARGETS record of the visit
whose objective is MOVE, and how long it took after that to leave (the visit's next ROOM or VISIT event): all the
visits that took more than `--slow` frames after it (2.0.3.0's fresh games: 71), and `--random` of the others drawn
with `--seed`.

**How a start is made.** The visit's arrival, as `python -m triforce.arrivals harvest` makes it
(`_native.replay_arrivals`: the machine before the room was made, the bombs and keys the visit's record says Link
carried in), reset exactly in the vire task's env (`exact_starts`, no draws, the curriculum off), then the recorded
decisions of the visit stepped one by one. Before each decision the env's whole RAM is compared with the replay's own
machine at that decision's frame (`ReplayPlayer`): a visit whose play differs anywhere is dropped (`diverged`). The
clear is T4's rule (`phase_starts.find_clear`'s, read from the env's state): the first decision after a monster of the
room was seen alive where none is left and no death sparkle runs. Its state is the env's snapshot there, with its
watch: the game's own machine, nothing written into it.

**What is written** (T4's format): `<OUT>/vire/d3first_6_39n_0~phase-game<seed>v<visit>/0000.state` (the clear; the
tag is not `~phase-clear*`, which `scripts/phase_starts.py` clears out of its `--out` before writing the walk's),
`entry.state` (the arrival as the env's reset left it: the room's entry facts, the bag, for the env) and
`trajectory.json` (`start_state` the door's seed state, `success: true`, `phase: "clear"`, `after` T4's kinds
(`shutter`), `steps: 1`, `actions: []`, `health`, `source`: the replay, the visit, the frames, Link's square at the
clear, the decisions checked). `<OUT>/clear_starts.json`: what was built from what, and what was dropped and why.
The folder is an input of a trajectories snapshot (`scripts/experiments/r40_tracks.py audit`, then `compose --add`),
never `triforce/states`; a training draws it with `curriculum.phase_starts` (`experiments/r44/vire-6x39.yaml`).

    python scripts/experiments/r44_6x39_clear_starts.py OUT [--replays DIR] [--slow 600] [--random 60] [--seed 44]
        [--jobs 8]          (a job; --replays: whole-game replays, default 2.0.3.0's fresh 1000 in the store)
"""
import argparse
import importlib.util
import json
import random
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

from triforce import _native, paths
from triforce.jobs import require_job
from triforce.lab.collect import task_yaml
from triforce.provenance import code_commit
from triforce.specialist import load_specialist

FAMILY, KEY, DOOR = 'vire', 'vire@d3first', 'd3first_6_39n_0'
LEVEL, ROOM, ENTRY = 6, 0x39, 'N'
FROM = (6, 0x29)                  # the room before when 6x39 is entered from N, the route's way
TAG = '~phase-game'
LINK_X, LINK_Y = 0x70, 0x84
ROOT = Path(__file__).resolve().parents[2]


def _phase_starts():
    """T4's `scripts/phase_starts.py` (the clear's kinds, the door's route step)."""
    spec = importlib.util.spec_from_file_location('phase_starts', ROOT / 'scripts' / 'phase_starts.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def visits(path: Path) -> list:
    """The replay's visits to 6x39 entered from N: ``{seed, file, index, entry, clear, exit, post}`` (``clear``: the
    frame of the visit's first MOVE objective, None when it has none; ``post``: frames from it to the visit's end)."""
    recording = _native.Replay(path.read_bytes())
    events, objectives = recording.events(), recording.targets()
    rooms = [e for e in events if e['type'] == 'room']
    out = []
    for i, event in enumerate(events):
        if event['type'] != 'room' or (event['level'], event['room'], event.get('in_cave')) != (LEVEL, ROOM, False):
            continue
        before = [e for e in rooms if e['frame'] < event['frame']]
        if not before or (before[-1]['level'], before[-1]['room'], before[-1].get('in_cave')) != (*FROM, False):
            continue
        end = next((e['frame'] for e in events[i + 1:] if e['type'] in ('room', 'visit')), recording.frames)
        record = next((e['record'] for e in events[i + 1:] if e['type'] == 'visit'), None)
        targets = [t for t in objectives if event['frame'] <= t['frame'] < end]
        clear = next((t['frame'] for t in targets if t['objective'] == 'MOVE'), None)
        out.append({'seed': int(recording.meta.get('seed') or path.name[:8]), 'file': str(path),
                    'index': record['index'] if record else None, 'entry': event['frame'], 'clear': clear,
                    'exit': end, 'post': None if clear is None else end - clear})
    return out


def choose(rows: list, slow: int, extra: int, seed: int) -> list:
    """Every visit over ``slow`` frames after its clear, and ``extra`` of the others drawn with ``seed``."""
    cleared = [r for r in rows if r['clear'] is not None and r['index'] is not None]
    long = [dict(r, chosen='slow') for r in cleared if r['post'] > slow]
    rest = sorted((r for r in cleared if r['post'] <= slow), key=lambda r: (r['seed'], r['entry']))
    drawn = random.Random(seed).sample(rest, min(extra, len(rest)))
    return sorted(long + [dict(r, chosen='random') for r in drawn], key=lambda r: (r['seed'], r['entry']))


def exact_env():
    """The vire task's env as a reset of an exact machine: no draws (``ram_randomization`` empty, ``exact_starts``),
    no curriculum, lenient actions (the recorded decisions are stepped as they were taken), and BOOMERANG as the
    replays played it (2.0.3.0's, on: the 2.0.5.0 task's `boomerang: false` takes the boomerang off B, a memory edit
    the recording never made, so the machine would part from the game's)."""
    fields = load_specialist(task_yaml(KEY)).to_dict()
    fields.update(ram_randomization={}, curriculum={'enabled': False})
    fields['items'] = {**fields.get('items', {}), 'boomerang': True}
    config = _native.SpecialistConfig.from_json(json.dumps(fields))
    return _native.Env(config, strict_actions=False, explicit_starts=True, exact_starts=True)


def hearts(r: bytes) -> float:
    return (r[0x66F] & 0x0F) + (1.0 if r[0x670] >= 0x80 else 0.5 if r[0x670] else 0.0)


def build_one(visit: dict, out: Path) -> dict:
    """One visit's clear start written under ``out`` (``out/<door>~phase-game<seed>v<visit>``): the row of
    ``clear_starts.json`` (``written`` the track's name, else ``dropped`` why)."""
    row = {k: visit[k] for k in ('seed', 'file', 'index', 'entry', 'clear', 'exit', 'post', 'chosen')}
    data = Path(visit['file']).read_bytes()
    arrival = next((a for a in _native.replay_arrivals(data) if a['index'] == visit['index']), None)
    if arrival is None or arrival['entry'] != ENTRY or arrival['family'] != FAMILY:
        return {**row, 'dropped': 'no arrival of the visit (replay_arrivals)'}
    recording = _native.Replay(data)
    frames = recording.decisions()['frame'].tolist()
    labels = [c['chosen'][0] for c in recording.choices(1)]
    mine = [(f, a) for f, a in zip(frames, labels) if visit['entry'] <= f < visit['exit']]
    env = exact_env()
    with tempfile.TemporaryDirectory(prefix='r44-6x39-') as folder:
        start = Path(folder) / f"{DOOR[:-2]}_h{visit['seed']}_{visit['index']}.state"   # its door, as harvested
        start.write_bytes(arrival['state'])
        env.reset(seed=1, options={'start_state': str(start)})
    entry = env.snapshot()
    player = _native.ReplayPlayer(data)
    seen, clear_at = False, None
    for n, (frame, action) in enumerate(mine):
        if n == 0:
            player.seek(frame)
        elif player.frame < frame:
            player.step(frame - player.frame)
        game, ours = bytes(player.ram()), bytes(env.state.ram)
        if game != ours:
            changed = [hex(k) for k in range(len(game)) if game[k] != ours[k]][:12]
            return {**row, 'dropped': f'diverged before decision {n} (frame {frame}): {changed}'}
        room = env.state.room
        if not room['all_dead']:
            seen = True
        elif seen and room['enemies_dying'] == 0:
            clear_at = (n, frame)
            break
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return {**row, 'dropped': f"the env's episode ended before the clear ({info.get('ending')})"}
    if clear_at is None:
        return {**row, 'dropped': 'no clear among the visit\'s decisions'}
    phase = _phase_starts()
    kinds = phase.after_clear(env.state.room, phase.door_steps('d3first')[DOOR])
    ram = bytes(env.state.ram)
    if tuple(env.state.full_location) != (LEVEL, ROOM, False) or kinds != ['shutter']:
        return {**row, 'dropped': f'not 6x39 with its shutter to leave by at the clear ({kinds})'}
    name = f"{DOOR}{TAG}{visit['seed']}v{visit['index']}"
    track = out / name
    track.mkdir(parents=True)                       # one visit, one folder: never written over
    (track / '0000.state').write_bytes(env.snapshot().state_file())
    (track / 'entry.state').write_bytes(entry.state_file())
    source = {'replay': Path(visit['file']).name, 'seed': visit['seed'], 'visit': visit['index'],
              'chosen': visit['chosen'], 'arrival_frame': arrival['captured'], 'entry_frame': visit['entry'],
              'objective_move_frame': visit['clear'], 'clear_frame': clear_at[1], 'decision': clear_at[0],
              'link': [ram[LINK_X], ram[LINK_Y]], 'post_clear_frames': visit['post'],
              'checked': f'RAM equal to the replay before each of the {clear_at[0] + 1} decisions'}
    (track / 'trajectory.json').write_text(json.dumps({
        'start_state': DOOR, 'success': True, 'phase': 'clear', 'after': kinds, 'ending': None, 'steps': 1,
        'actions': [], 'health': hearts(ram), 'source': source,
        'crafted': (f"2.0.4.0 (6x39.md, item 81): the clear of 6x39 in 2.0.3.0's game {visit['seed']} "
                    f"({Path(visit['file']).name}, visit {visit['index']}, frame {clear_at[1]}), its arrival reset "
                    f"exactly and its {clear_at[0]} recorded decisions replayed, the machine checked against the "
                    f"replay's at each; Link at ({ram[LINK_X]:02X},{ram[LINK_Y]:02X}); "
                    f"{visit['post']} frames to leave in the game (scripts/experiments/r44_6x39_clear_starts.py)")},
        indent=1))
    return {**row, 'written': name, 'link': source['link'], 'clear_frame': clear_at[1]}


def _build(args):
    """``build_one`` in a worker: any failure of one visit is that visit's ``dropped`` row, so the summary is written."""
    visit, out = args
    try:
        return build_one(visit, out)
    except Exception as error:      # pylint: disable=broad-except
        return {**{k: visit[k] for k in ('seed', 'file', 'index', 'chosen')},
                'dropped': f'{type(error).__name__}: {error}'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--replays', type=Path, default=None)
    parser.add_argument('--slow', type=int, default=600)
    parser.add_argument('--random', type=int, default=60)
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    require_job()
    replays = args.replays or paths.version_replays('2.0.3.0', '1000') / 'route-po-fresh'
    files = sorted(replays.glob('*.tfreplay'))
    if not files:
        raise SystemExit(f'no replay in {replays}')
    t0 = time.time()
    with Pool(args.jobs) as pool:
        found = [v for rows in pool.imap(visits, files, chunksize=8) for v in rows]
    chosen = choose(found, args.slow, args.random, args.seed)
    print(f'{len(found)} visits of 6x39 in {len(files)} replays; {len(chosen)} chosen '
          f"({sum(v['chosen'] == 'slow' for v in chosen)} slow); {time.time() - t0:.0f} s", flush=True)
    tracks = args.out / FAMILY
    tracks.mkdir(parents=True, exist_ok=True)
    if any(tracks.glob(f'{DOOR}{TAG}*')):
        raise SystemExit(f'{tracks} already holds clear starts: write to an empty folder')
    rows = []
    with Pool(args.jobs) as pool:
        for row in pool.imap_unordered(_build, [(v, tracks) for v in chosen]):
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ('seed', 'chosen', 'written', 'link', 'dropped')}), flush=True)
    rows.sort(key=lambda r: r['seed'])
    summary = {'replays': str(replays), 'visits': len(found), 'slow': args.slow, 'random': args.random,
               'seed': args.seed, 'written': sum('written' in r for r in rows),
               'dropped': sum('dropped' in r for r in rows), 'commit': code_commit(), 'door': DOOR, 'family': FAMILY,
               'rows': rows}
    (args.out / 'clear_starts.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    sys.exit(main())
