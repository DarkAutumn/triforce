"""A long run of whole games that stops each game at its first cheated item (the owner, Dec 24: "I want any uncheated
wins saved to disk, I want any deaths, stuck, or runs that cheat any item to be stopped [...] Do mark what rooms we
died, stuck, or cheated items in. I want statistics at the end along with a collection of completed games").

    .venv/bin/python scripts/clean_games.py start OUT --team NAME [--first-seed 7000] [--runs 25000] [--chunk 2500]
                                                  [--lanes 2] [--parallel N] [--max-room-steps 1000] [--dry-run]
    .venv/bin/python scripts/clean_games.py status OUT
    .venv/bin/python scripts/clean_games.py report OUT
    .venv/bin/python scripts/clean_games.py play OUT --first SEED            (what ``start`` queues, one a chunk)
    .venv/bin/python scripts/clean_games.py finish OUT                       (and after them)
    .venv/bin/python scripts/clean_games.py stored OUT JSONL=REPLAYS ...     (games already played, cut the same way)
    .venv/bin/python scripts/clean_games.py prove OUT STORED                 (OUT's games against ``stored``'s)

``start`` writes ``OUT/run.json`` (the team, seeds, chunks and limits) and queues every unfinished chunk that has no job
yet, ``--lanes`` at a time (each waits for the one a lane before it: ``triforce job run --after``). **It is also how a
run goes on** after a crash, a reboot or a stop: run it again with OUT alone. A chunk plays only the seeds it has no
record of, so at most the games in progress are played again.

A game is played from console power on (the seed's frame rule) by ``runner.Runner`` with its limits: ``stop_on_cheat``
(it ends on the action whose record would count a cheated bomb, key or rupee) and ``max_room_steps`` (it ends stuck on
that many actions in one room). What is kept:

- ``OUT/wins/29m58s155_seed06799.tfreplay``: every win (nothing cheated, or it had been stopped), named by its time on
  the speedrun board's clock (``win_time``), so names sort by time;
- ``OUT/games/<first seed>.jsonl``: a slim record a game (``slim``: how, where and when it ended, and a row a room
  visit, ``VISIT``), a few KB instead of a chain record's 0.4 MB or more, with ``<first seed>.meta.json``, what played;
- ``OUT/report/``: ``report.md``, its histograms (SVG), ``runs.csv`` and ``rooms.csv`` (``clean_report.py``).

``finish``, queued behind the chunks, plays every win back on the emulator (``check_win``: the end it recorded), gives
those the time measured there whose name is a frame off (``retime``) and writes the report; ``report`` alone writes it
again, or for the games there are so far.

``stored`` cuts games played without the limits where these would have ended: at the first cheated item, or on the
limit's action in a room. The action and frame come from the game's replay (CHEATS and DECISIONS). What the record says
of the room it is cut in is of the whole visit, so its hearts, hits and bombs out are left empty there (None), but for a
cheated bomb: the bag was empty, so Link had laid what he came in with (a drop he took in that room first is missed).
"""
import argparse
import bisect
import fcntl
import json
import multiprocessing
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import clean_report  # noqa: E402  pylint: disable=wrong-import-position
import full_runs  # noqa: E402  pylint: disable=wrong-import-position

from triforce.board import NES_FPS  # noqa: E402  pylint: disable=wrong-import-position
from triforce.cli import CHAIN_GAMES  # noqa: E402  pylint: disable=wrong-import-position

ROUTE = 'd3first'
# A room visit's row in a slim record. ``drops``: bomb drops taken; ``laid``: bombs laid, ``cheated`` of them (or of
# the keys or rupees spent) cheated; ``bombs_in`` and ``bombs_out``: Link's own; ``step``: the route's, None off it.
VISIT = ('step', 'room', 'outcome', 'steps', 'frames', 'health_in', 'health_out', 'bombs_in', 'bombs_out', 'drops',
         'laid', 'cheated', 'hits')
ITEMS = ('bombs', 'keys', 'rupees')
# Of the visit a stored game is cut in, what holds up to the cut.
UP_TO_THE_CUT = ('step', 'room', 'outcome', 'steps', 'frames', 'health_in', 'bombs_in', 'cheated')
# What must be the same for a chunk to be gone on with: who plays and what (never the commit: a document changes it).
SAME = ('route', 'power_on', 'max_steps', 'stop_on_cheat', 'max_room_steps', 'data')


# ------------------------------------------------------------------------------------------------ slim records

def visit_row(room: dict) -> list:
    """``VISIT`` of a chain's room record."""
    cheated = sum(room.get(f'cheated_{item}') or 0 for item in ITEMS)
    return [room['step'], full_runs.room_key(room), room['outcome'], room['steps'], room['frames'], room['health_in'],
            room['health_out'], room['bombs_in'], room['bombs_out'], room['bomb_picked_up'], room['bombs_used'], cheated,
            room['hits']]


def slim(run: dict) -> dict:
    """A run's slim record from its chain record (``RunResult.to_dict``), played with the limits: ``end`` is win, cheat,
    death, or ``full_runs.ending``'s kind of any other end; ``step`` and ``room`` where it ended; ``item`` and ``count``
    the first cheated item's."""
    rooms = [room for room in run['rooms'] if room['outcome'] != 'milestone']
    last = rooms[-1] if rooms else None
    record = {'seed': run['seed'], 'end': full_runs.ending(run), 'reason': run['reason'], 'frames': run['frames'],
              'steps': run['steps'], 'wrong_exits': run['wrong_exits'], 'retreats': run['retreats'],
              'step': last and last['step'], 'room': last and full_runs.room_key(last)}
    if last is not None and last['outcome'] == 'cheated':
        item = next(item for item in ITEMS if last[f'cheated_{item}'])
        record.update(end='cheat', item=item, count=last[f'cheated_{item}'])
    return {**record, 'visits': [visit_row(room) for room in rooms]}


def cut(run: dict, cheats: list, decided: list, limit: int) -> dict:
    """The slim record a stored run (its chain record, played to the end without the limits) would have under them.
    ``cheats``: [(frame, item, count)] and ``decided``: the frame of each decision, both the run's own frames
    (``timeline``)."""
    played = run['steps']
    ends = []       # (actions, order: a cheat comes before the limit on the same action, kind)
    if cheats:
        ends.append((bisect.bisect_left(decided, cheats[0][0]), 0, 'cheat'))
    before = 0
    for room in run['rooms']:
        # A visit of exactly the limit's actions left on the last one, or the run ended there by its own end.
        if room['steps'] > limit:
            ends.append((before + limit, 1, 'room-limit'))
            break
        before += room['steps']
    if not ends:
        return slim(run)
    steps, _, kind = min(ends)
    before, frames, rooms = 0, 0, []
    for room in run['rooms']:
        rooms.append(room)
        if before + room['steps'] >= steps:
            break
        before += room['steps']
        frames += room['frames']
    last = rooms[-1]
    frame = cheats[0][0] if kind == 'cheat' else decided[steps]
    row = dict.fromkeys(VISIT)
    row.update(step=last['step'], room=full_runs.room_key(last), steps=steps - before, frames=frame - frames,
               health_in=last['health_in'], bombs_in=last['bombs_in'], outcome='stuck', cheated=0)
    record = {'seed': run['seed'], 'end': kind, 'reason': f"cut from a game of {played} actions: {run['reason']}",
              'frames': frame, 'steps': steps, 'step': row['step'], 'room': row['room']}
    if kind == 'cheat':
        _, item, count = cheats[0]
        record.update(item=item, count=count)
        row.update(outcome='cheated', cheated=count)
        if item == 'bombs':
            row.update(bombs_out=0, drops=0, laid=last['bombs_in'] + count)
    return {**record, 'visits': [visit_row(room) for room in rooms[:-1]] + [list(row.values())]}


def timeline(data: bytes) -> tuple:
    """(cheats, decided) of a stored game's replay for ``cut``, in the run's frames (the replay's less those before the
    models took over)."""
    from triforce import _native
    replay = _native.Replay(data)
    start = next(event['frame'] for event in replay.events() if event['type'] == 'control')
    return ([(frame - start, item, count) for frame, item, count in replay.cheats()],
            [int(frame) - start for frame in replay.decisions()['frame']])


# ------------------------------------------------------------------------------------------------ a run's folder

def read_games(path: Path, repair: bool = False) -> list:
    """A chunk's slim records. A line cut short by a crash ends the file; ``repair`` takes it off."""
    if not path.is_file():
        return []
    data = path.read_bytes()
    whole = data[:data.rfind(b'\n') + 1]
    if repair and len(whole) < len(data):
        os.truncate(path, len(whole))
    return [json.loads(line) for line in whole.splitlines()]


def load(out: Path) -> list:
    """Every record of the run, by seed; a seed recorded twice is an error."""
    records = [record for path in sorted((out / 'games').glob('*.jsonl')) for record in read_games(path)]
    twice = [seed for seed, n in Counter(record['seed'] for record in records).items() if n > 1]
    if twice:
        raise SystemExit(f"clean_games: {out}: seeds recorded twice: {sorted(twice)[:10]}")
    return sorted(records, key=lambda record: record['seed'])


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def read_spec(out: Path) -> dict:
    try:
        return json.loads((out / 'run.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise SystemExit(f"clean_games: {out} is no run (no run.json): start it") from None


def chunks(spec: dict) -> list:
    """[(first seed, games)] of the run."""
    end = spec['first_seed'] + spec['runs']
    return [(first, min(spec['chunk'], end - first)) for first in range(spec['first_seed'], end, spec['chunk'])]


# ------------------------------------------------------------------------------------------------------ playing

def win_time(frames: int, seed: int) -> dict:
    """What a win's record says of its ``frames`` on the speedrun board's clock, and its file's name by them."""
    seconds = round(frames / NES_FPS, 3)
    minutes, milliseconds = divmod(round(seconds * 1000), 60_000)
    return {'board_frames': frames, 'seconds': seconds,
            'file': f'{minutes}m{milliseconds // 1000:02d}s{milliseconds % 1000:03d}_seed{seed:05d}.tfreplay'}


def file_win(data: bytes, record: dict, wins: Path) -> dict:
    """Writes a win's replay, named by its time as far as its run says it; what its record keeps of it.  The clock
    starts on the first frame Link can be controlled, 2 before the models take over, and stops on Zelda's touch, 1
    before the run's last frame, but 2 before it in about one win in 20: the game goes on once Link's own timer has
    run out (asm:Zelda_State1WaitForEnding reads slot 0's, not Zelda's). ``finish`` measures it (``check_win``)."""
    timed = win_time(record['frames'] + 1, record['seed'])
    tmp = wins / f".{timed['file']}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, wins / timed['file'])
    return timed


def check_win(name: str) -> tuple:
    """(file name, its frames on the board's clock, None or what is wrong) of a win's replay played on the emulator,
    start to end: it must end in the memory it recorded. The clock: ``board.board_span``'s two marks, looked for where
    the run starts (that function gives up 60,000 frames in, and a late seed waits longer than that for its name)."""
    from triforce import _native
    path = Path(name)
    data = path.read_bytes()
    replay, player = _native.Replay(data), _native.ReplayPlayer(data)
    control = next(event['frame'] for event in replay.events() if event['type'] == 'control')
    marks = []
    for begin, reached in ((control - 60, lambda ram: (ram[0x12], ram[0x10], ram[0xEB]) == (5, 0, 0x77)),
                           (replay.frames - 4000,
                            lambda ram: (ram[0x10], ram[0xEB], ram[0xAD], ram[0xAC]) == (9, 0x32, 1, 0x40))):
        player.seek(begin)
        if reached(player.ram()):
            return path.name, None, f'the mark after frame {begin} was reached before it'
        while not reached(player.ram()):
            if not player.step(1):
                return path.name, None, f'no mark of the clock after frame {begin}'
        marks.append(player.frame)
    while player.step(1000):
        pass
    if bytes(player.ram()) != bytes(replay.end_ram()):
        return path.name, None, 'its end is not the recorded one'
    return path.name, marks[1] - marks[0], None


def played_by(provenance: dict) -> dict:
    """What a chunk's ``meta.json`` must agree on to be gone on with."""
    return {**{key: provenance.get(key) for key in SAME},
            'models': {model['name']: [model['hash'], model['act'], model['config_sha256']]
                       for model in provenance['models']}}


def cmd_play(args) -> int:
    """Plays the seeds of one chunk that have no record yet."""
    from triforce import jobs
    jobs.require_job()
    from triforce import build, registry, replay
    from triforce.cli import check_power_on_seeds
    from triforce.runner import ChainPool, Route, Runner, check_team
    stale = build.problem()
    if stale:
        raise SystemExit(f"clean_games: the built module is not this checkout's build: {stale}")
    out, spec = args.out.resolve(), read_spec(args.out)
    count = dict(chunks(spec)).get(args.first)
    if count is None:
        raise SystemExit(f"clean_games: seed {args.first} begins no chunk of {out}")
    games, wins = out / 'games' / f'{args.first:05d}.jsonl', out / 'wins'
    for folder in (games.parent, wins):
        folder.mkdir(parents=True, exist_ok=True)
    with open(games, 'ab') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"clean_games: another process plays {games}")
            return 0
        done = read_games(games, repair=True)
        seen = {record['seed'] for record in done}
        seeds = [seed for seed in range(args.first, args.first + count)
                 if seed not in seen and (args.seeds is None or seed in args.seeds)]
        jobs.progress(len(done), count, 'games', force=True)
        if not seeds:
            print(f"clean_games: {games}: all {count} games are recorded")
            return 0
        route = Route.load(ROUTE, power_on={})
        check_power_on_seeds(route.power_on, range(spec['first_seed'], spec['first_seed'] + spec['runs']), False)
        registry.use_team(spec['team'])
        runner = Runner(route=ROUTE, parallel=spec['parallel'], limits=spec['limits'])
        check_team(route, runner.policies)
        provenance = runner.provenance(route)
        meta_path = games.with_suffix('.meta.json')
        meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else None
        if meta is not None and played_by(meta['provenance']) != played_by(provenance):
            raise SystemExit(f"clean_games: {games} was played by other networks, limits or data ({meta_path}): "
                             "its games and these would not be one run's")
        write_json(meta_path, {'provenance': provenance, 'codes': [*(meta or {}).get('codes', []), provenance['code']]})
        record = replay.record_options(runner.record_meta(route))
        errors = 0

        def keep(slimmed: dict):
            nonlocal errors
            errors += slimmed['end'] == 'error'
            lock.write((json.dumps({**slimmed, 'at': int(time.time())}, separators=(',', ':')) + '\n').encode())
            lock.flush()
            done.append(slimmed)
            jobs.progress(len(done), count, 'games')

        with runner.pool(route, seeds, record=record) as pool:
            pool.play()
            idle = False
            while not idle:
                idle = pool.pool.wait_idle(timeout=0.1)
                events = pool.poll_events()     # a run and its recording always come together (pool.rs)
                recordings = {event['job']: event['data'] for event in events if event['type'] == 'replay'}
                for _, result in ChainPool.results(events):
                    slimmed = slim(result.to_dict())
                    if slimmed['end'] == 'win':
                        slimmed.update(file_win(recordings[result.seed], slimmed, wins))
                    keep(slimmed)
        ends = Counter(record['end'] for record in done)
        print(f"clean_games: {games}: {len(done)} games: {', '.join(f'{k} {n}' for k, n in ends.most_common())}")
        return 1 if errors else 0


# ------------------------------------------------------------------------------------------------- the whole run

def live_chunks(out: Path) -> dict:
    """{first seed: job id} of the run's chunks waiting or playing in the machine's queue."""
    from triforce import jobqueue
    connection = jobqueue.reporter()
    if connection is None:
        return {}
    try:
        rows = jobqueue.read_jobs(connection, "status IN ('queued', 'running')")
    finally:
        connection.close()
    found = {}
    for row in rows:
        command = row.get('command') or []
        if 'play' in command and str(out) in command and '--first' in command:
            found[int(command[command.index('--first') + 1])] = str(row['id'])
    return found


def cmd_start(args) -> int:
    """Queues the run's unfinished chunks."""
    out = args.out.resolve()
    if (out / 'run.json').is_file():
        spec = read_spec(out)
        asked = {'team': args.team, 'first_seed': args.first_seed, 'runs': args.runs, 'chunk': args.chunk}
        differ = [key for key, value in asked.items() if value is not None and value != spec[key]]
        if args.max_room_steps not in (None, spec['limits']['max_room_steps']):
            differ.append('max_room_steps')
        if differ:
            raise SystemExit(f"clean_games: {out} was started with other settings ({', '.join(differ)}); it goes on "
                             "with its own (give OUT alone), or start another folder")
        spec['parallel'] = args.parallel or spec['parallel']
    else:
        if args.team is None:
            raise SystemExit("clean_games: a new run needs --team")
        spec = {'team': args.team, 'route': ROUTE, 'first_seed': 7000 if args.first_seed is None else args.first_seed,
                'runs': args.runs or 25000, 'chunk': args.chunk or 2500, 'parallel': args.parallel or CHAIN_GAMES,
                'limits': {'stop_on_cheat': True, 'max_room_steps': args.max_room_steps or 1000}}
    # The queue's CLI is main's, whichever tree plays; ``list`` marks the jobs a reboot killed as ended.
    subprocess.run([args.triforce, 'job', 'list'], check=True, stdout=subprocess.DEVNULL)
    live, waiting = live_chunks(out), []
    for first, count in chunks(spec):
        recorded = len(read_games(out / 'games' / f'{first:05d}.jsonl'))
        if recorded < count and first not in live:
            waiting.append((first, count - recorded))
    print(f"{out}: {spec['runs']} games of {spec['team']} from seed {spec['first_seed']}, limits {spec['limits']}, "
          f"{spec['parallel']} side by side; {len(live)} chunks in the queue, {len(waiting)} to queue")
    if not args.dry_run:
        write_json(out / 'run.json', spec)
    lanes = list(live.values())
    for first, count in waiting:
        lanes.append(queue(args, f'{first:05d}', lanes[-args.lanes:][:1] if len(lanes) >= args.lanes else [],
                           f"{count} whole games of {spec['team']}, each stopped at its first cheat, seeds {first}+",
                           'play', str(out), '--first', str(first)))
    if waiting:
        queue(args, 'finish', lanes, f"The clean wins of {spec['runs']} games of {spec['team']} checked, and the report",
              'finish', str(out))
    return 0


def queue(args, name: str, after: list, what: str, *command) -> str:
    """Queues ``command`` of this script behind the jobs ``after`` (or prints it: ``--dry-run``); its job id."""
    line = [args.triforce, 'job', 'run', '--detach', '--agent', args.agent, '--task', args.task, '--subtask',
            f'clean-{name}', '--desc', what, '--timeout', args.timeout,
            *(['--after', ','.join(after)] if after else []), '--', sys.executable, str(Path(__file__).resolve()),
            *command]
    if args.dry_run:
        print(shlex.join(line))
        return f'JOB-{name}'
    job = subprocess.run(line, check=True, stdout=subprocess.PIPE, text=True).stdout.split()[-1]
    print(f"  {name}: job #{job}")
    return job


def retime(out: Path, measured: dict) -> dict:
    """Gives the wins whose clock ``check_win`` measured otherwise (``measured``: seed -> frames) their time, in the
    file's name and in the record: {old file name: new}. The new name is there before the record says it and the old
    one until after, so a crash between loses no replay."""
    renamed = {}
    for path in sorted((out / 'games').glob('*.jsonl')):
        records, moved = read_games(path), {}
        for record in records:
            frames = measured.get(record['seed'], record.get('board_frames'))
            if frames != record.get('board_frames'):
                old = record['file']
                record.update(win_time(frames, record['seed']))
                moved[old] = record['file']
                if not (out / 'wins' / moved[old]).exists():
                    os.link(out / 'wins' / old, out / 'wins' / moved[old])
        if moved:
            tmp = path.with_name(f'.{path.name}.tmp')
            tmp.write_text(''.join(json.dumps(record, separators=(',', ':')) + '\n' for record in records),
                           encoding='utf-8')
            os.replace(tmp, path)
            for old in moved:
                (out / 'wins' / old).unlink()
            renamed.update(moved)
    return renamed


def cmd_finish(args) -> int:
    """Checks and times every win that has not been (``check_win``; ``OUT/checked.json``) and writes the report."""
    from triforce import jobs
    jobs.require_job()
    path = args.out / 'checked.json'
    checked = set(json.loads(path.read_text(encoding='utf-8'))) if path.is_file() else set()
    wins = {record['file']: record for record in load(args.out)
            if record['end'] == 'win' and record['file'] not in checked}
    wrong, measured = [], {}
    with multiprocessing.get_context('spawn').Pool(args.parallel) as pool:
        work = [str(args.out / 'wins' / name) for name in wins]
        for index, (name, frames, problem) in enumerate(pool.imap_unordered(check_win, work), 1):
            if problem is not None:
                wrong.append(f'{name}: {problem}')
            elif frames != wins[name]['board_frames']:
                measured[wins[name]['seed']] = frames
            else:
                checked.add(name)
                write_json(path, sorted(checked))
            jobs.progress(index, len(work), 'wins')
    renamed = retime(args.out, measured)
    write_json(path, sorted(checked | set(renamed.values())))
    print(f"{len(checked) + len(renamed)} wins play back on the emulator to their last recorded state; "
          f"{len(renamed)} of them renamed to the time measured there")
    for line in wrong:
        print(f"WRONG {line}")
    return cmd_report(args) or (1 if wrong else 0)


def cmd_status(args) -> int:
    """How far the run is: its chunks, how the games ended, the best wins, the speed and the time left."""
    out, spec = args.out.resolve(), read_spec(args.out)
    live, records = live_chunks(out), load(out)
    done, total = len(records), spec['runs']
    print(f"{out}: {done} of {total} games ({100 * done / total:.1f}%), team {spec['team']}, limits {spec['limits']}")
    for first, count in chunks(spec):
        played = sum(first <= record['seed'] < first + count for record in records)
        job = f'job #{live[first]}' if first in live else 'done' if played == count else 'NOT IN THE QUEUE'
        print(f"  seeds {first}-{first + count - 1}: {played}/{count}  {job}")
    if not records:
        return 0
    ends = Counter(clean_report.group(record['end']) for record in records)
    print('  ends: ' + ', '.join(f"{name} {n} ({100 * n / done:.1f}%)" for name, n in ends.most_common()))
    wins = sorted((record for record in records if record['end'] == 'win'), key=lambda record: record['seconds'])
    if wins:
        print('  best wins: ' + ', '.join(record['file'].split('.')[0] for record in wins[:5]))
    now = time.time()
    recent = sum(record['at'] > now - 1200 for record in records)
    if recent and done < total:
        since = min(1200.0, now - min(record['at'] for record in records) + 1)
        rate = recent / since
        print(f"  speed: {rate:.2f} games a second over the last {since / 60:.0f} minutes; about "
              f"{(total - done) / rate / 3600:.1f} hours left")
    return 0


def cmd_report(args) -> int:
    """Writes ``OUT/report/``."""
    print(clean_report.write(args.out, load(args.out), read_spec(args.out)))
    return 0


# -------------------------------------------------------------------------------------- games already played

def cut_line(job: tuple) -> dict:
    """One stored game's slim record under ``limit`` (``cut``)."""
    line, replays, limit = job
    run = json.loads(line)
    path, = Path(replays).glob(f"{run['seed']:08d}-*.tfreplay")
    record = cut(run, *timeline(path.read_bytes()), limit)
    if record['end'] == 'win':
        record.update(win_time(record['frames'] + 1, run['seed']), file=path.name)
    return record


def cmd_stored(args) -> int:
    """Cuts stored games as this run would have ended them: a folder ``report`` and ``prove`` read as a run's."""
    from triforce import jobs
    jobs.require_job()
    records = []
    with multiprocessing.get_context('spawn').Pool(args.parallel) as pool:
        for source in args.games:
            path, _, replays = source.partition('=')
            with open(path, encoding='utf-8') as lines:
                work = ((line, replays, args.max_room_steps) for line in lines)
                for record in pool.imap_unordered(cut_line, work, chunksize=4):
                    records.append(record)
                    jobs.progress(len(records), None, 'games')
    records.sort(key=lambda record: record['seed'])
    out = args.out
    (out / 'games').mkdir(parents=True, exist_ok=True)
    (out / 'games' / 'stored.jsonl').write_text(
        ''.join(json.dumps(record, separators=(',', ':')) + '\n' for record in records), encoding='utf-8')
    write_json(out / 'run.json', {'team': args.team, 'route': ROUTE, 'runs': len(records), 'stored': args.games,
                                  'first_seed': records[0]['seed'],
                                  'limits': {'stop_on_cheat': True, 'max_room_steps': args.max_room_steps}})
    print(f"{len(records)} stored games cut into {out}")
    return 0


def differences(played: dict, stored: dict) -> list:
    """What differs between a game played with the limits and the stored one cut by them (``cut``)."""
    found = [f"{key} {played.get(key)} (stored {stored.get(key)})"
             for key in ('end', 'item', 'count', 'step', 'room', 'steps', 'frames')
             if played.get(key) != stored.get(key)]
    if len(played['visits']) != len(stored['visits']):
        return [*found, f"{len(played['visits'])} visits (stored {len(stored['visits'])})"]
    is_cut = stored['reason'].startswith('cut from')
    for index, (mine, theirs) in enumerate(zip(played['visits'], stored['visits'])):
        names = UP_TO_THE_CUT if is_cut and index == len(stored['visits']) - 1 else VISIT
        mine, theirs = dict(zip(VISIT, mine)), dict(zip(VISIT, theirs))
        found += [f"visit {index} {name} {mine[name]} (stored {theirs[name]})"
                  for name in names if mine[name] != theirs[name]]
    return found


def cmd_prove(args) -> int:
    """Compares every game of OUT with the stored one of its seed: the same end, room, step, action, frame and visits;
    a win's inputs the stored replay's, byte for byte (``--replays``)."""
    from triforce import _native, jobs
    jobs.require_job()
    stored = {record['seed']: record for record in load(args.stored)}
    counts, wrong, wins = Counter(), 0, 0
    records = load(args.out)
    for record in records:
        found = differences(record, stored[record['seed']])
        if record['end'] == 'win':
            wins += 1
            path, = args.replays.glob(f"{record['seed']:08d}-*.tfreplay")
            mine = _native.Replay((args.out / 'wins' / record['file']).read_bytes())
            if mine.inputs().tobytes() != _native.Replay(path.read_bytes()).inputs().tobytes():
                found.append('the inputs differ')
        kind = record['end'] + (f" {record['item']}" if record['end'] == 'cheat' else '')
        counts[kind, not found] += 1
        wrong += bool(found)
        if found:
            print(f"seed {record['seed']}: {'; '.join(found[:6])}")
    print('| end | games | the same as stored |\n|---|---|---|')
    for kind in sorted({kind for kind, _ in counts}):
        print(f"| {kind} | {counts[kind, True] + counts[kind, False]} | {counts[kind, True]} |")
    print(f"{len(records)} games, {wrong} differ; {wins} wins with the stored inputs")
    return 1 if wrong else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='clean_games.py', description=__doc__.split('\n\n', maxsplit=1)[0])
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {}
    for name, run in (('start', cmd_start), ('play', cmd_play), ('finish', cmd_finish), ('status', cmd_status),
                      ('report', cmd_report), ('stored', cmd_stored), ('prove', cmd_prove)):
        commands[name] = sub.add_parser(name, help=run.__doc__.split('\n')[0])
        commands[name].add_argument('out', type=Path, help="the run's folder")
        commands[name].set_defaults(run=run)
    start = commands['start']
    start.add_argument('--team', default=None, help="the store's team that plays (a new run)")
    start.add_argument('--first-seed', type=int, default=None, help="default 7000")
    start.add_argument('--runs', type=int, default=None, help="games in all (default 25000)")
    start.add_argument('--chunk', type=int, default=None, help="games a job (default 2500)")
    start.add_argument('--max-room-steps', type=int, default=None,
                       help="actions in one room that end a game stuck (default 1000)")
    start.add_argument('--parallel', type=int, default=None,
                       help=f"games side by side in a job (default {CHAIN_GAMES}, eval-chain's)")
    start.add_argument('--lanes', type=int, default=2, help="jobs at once (default 2)")
    start.add_argument('--timeout', default='3h', help="each job's limit (default 3h); a job stopped there is resumed")
    start.add_argument('--agent', default='Run25k')
    start.add_argument('--task', default='2.0.6.0')
    start.add_argument('--triforce', default=str(ROOT.parent / 'triforce' / '.venv' / 'bin' / 'triforce'),
                       help="the queue's command line (main's)")
    start.add_argument('--dry-run', action='store_true', help="print the jobs, write and queue nothing")
    commands['play'].add_argument('--first', type=int, required=True, help="the chunk's first seed")
    commands['play'].add_argument('--seeds', type=lambda text: {int(seed) for seed in text.split(',')}, default=None,
                                  metavar='SEED,...', help="only these of the chunk (a proof on chosen games)")
    commands['finish'].add_argument('--parallel', type=int, default=os.cpu_count(), help="wins checked at once")
    stored = commands['stored']
    stored.add_argument('games', nargs='+', metavar='JSONL=REPLAYS', help="a chain's records and its replays' folder")
    stored.add_argument('--max-room-steps', type=int, default=1000)
    stored.add_argument('--team', default='stored games')
    stored.add_argument('--parallel', type=int, default=4)
    prove = commands['prove']
    prove.add_argument('stored', type=Path, help="the folder ``stored`` wrote")
    prove.add_argument('--replays', type=Path, required=True, help="the stored games' replays")
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == '__main__':
    sys.exit(main())
