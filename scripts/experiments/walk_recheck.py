"""2.0.5.1 (Data2051): does this checkout's code still make the walk's doors?

    python scripts/experiments/walk_recheck.py run --out DIR [--carry DIR] [--script STEP=FILE ...] [--doors NAME,...]
                                                   [--jobs 6]
    python scripts/experiments/walk_recheck.py table DIR [--against LABEL=DIR ...] [--md FILE]

A walked door (``triforce/states/<ns>_walk.json``) is the pre-entry frame the walk's explorer reached from the door
before it, the machine carried on (``entry_states.walk``). The walk is seeded by the route step and the attempt, so
the same code makes the same door from the same carried machine. A change of the play code (the executor, a macro,
the objectives, a mask) may make another: the explorer's way through the room changes, or the frames a play takes.

``run`` (a job) crosses every room of the record again, each on its own: ``entry_states.walk_crossing`` with the
walk's own settings (the ``--attempts``, ``--iterations`` and ``--patience`` of the walk or resumption that made the
door, read from the record; ``--script`` as the walk had it) from the carried machine of the door before it, and the
door written as the walk writes it (the carried frame, then the file with Link's hearts filled). The carried machine
is the walk's own file where ``--carry`` holds it (``<walk's out>/carry``); else it is rebuilt from the door's
state file by writing back the two heart bytes the record holds (the walk's one write). A door no walk can make (a
``how`` naming a model: Ganon's exit, played by a team) is listed and not crossed. Each door is crossed from the
record's source, never from this run's own door before it: one door that moves does not move the ones after it.

Per door, in ``DIR/doors.jsonl``: the file's SHA-256 beside the record's (``same``), the crossing's ``how``, steps,
attempt and hearts, the door's facts that differ from the record's (``door_facts``, bombs, keys, rupees), and the
memory the game holds (``$0000-$07FF`` and the cartridge's ``$6000-$7FFF``): its hash (``memory``) and the bytes that
differ from the recorded state file's (``ram``). A file holds the whole machine (the processor, the picture and sound
chips, the session's watch), so a door made from a rebuilt source or by another build of the emulator can hold the
record's memory in another file: ``memory_same`` says so. ``DIR/states/`` and ``DIR/carry/`` keep the files.

``table`` prints the doors that differ from the record, and with ``--against`` (the same run from another checkout:
the code before a change) the doors the two codes make differently. Read-only on the checkout; run it with the venv
of the checkout whose code is asked:

    triforce job run --agent A --task T --subtask walk-recheck --desc '...' --timeout 3h -- \
      .venv/bin/python scripts/experiments/walk_recheck.py run --out target/walk-recheck/head --carry CARRY
"""
import argparse
import hashlib
import json
import os
import shlex
import sys
from multiprocessing import get_context

from triforce import entry_states as es
from triforce import jobs
from triforce._native import Game
from triforce.paths import STATES_DIR

ROUTE = 'd3first'
MEMORY = [*range(0x800), *range(0x6000, 0x8000)]


def sha256(path: str) -> str:
    """A file's SHA-256."""
    with open(path, 'rb') as file:
        return hashlib.sha256(file.read()).hexdigest()


def settings(record: dict, door: dict) -> dict:
    """The walk settings a door was made under: the command of its walk, or of the last resumption at or before the
    step it was crossed from."""
    walk = record['walks'][door['walk']]
    command = walk['command']
    for resumed in walk.get('resumed', []):
        if resumed['start_step'] <= door['from_step']:
            command = resumed['command']
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--iterations', type=int, default=3000)
    parser.add_argument('--patience', type=int, default=200)
    parser.add_argument('--attempts', type=int, default=6)
    parser.add_argument('--parallel', type=int, default=3)
    known, _ = parser.parse_known_args(shlex.split(command))
    return vars(known)


def source_of(record: dict, door: dict, carry: str, out: str) -> tuple:
    """(the carried machine the door is crossed from, 'carry' | 'rebuilt' | 'boot'): the walk's own carried file,
    else the source door's state file with the record's heart bytes written back, else the walk's power-on."""
    steps = es.route_steps(ROUTE)
    if door['from_step'] == 0:
        boot = record['walks'][door['walk']]['boot']
        return es.walk_boot(out, boot['name'], boot['delay'], route=ROUTE), 'boot'
    name = es.walk_state_name(steps[door['from_step']])
    if carry and os.path.exists(os.path.join(carry, name)):
        return os.path.join(carry, name), 'carry'
    before = record['doors'][name]
    game = Game(seed=0, states_dir=str(STATES_DIR), route=ROUTE)
    game.load(os.path.join(str(STATES_DIR), name), randomize_rng=False, fresh_room=False, controllable=True)
    game.write(es.CONTAINERS_ADDR, before['hearts'][0])
    game.write(es.CONTAINERS_ADDR + 1, before['hearts'][1])
    path = os.path.join(out, 'sources', name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    game.save_state_file(path)
    return path, 'rebuilt'


def memory_of(path: str) -> list:
    """The memory of a state file as saved (no frame run)."""
    game = Game(seed=0, states_dir=str(STATES_DIR), route=ROUTE)
    game.load(path, randomize_rng=False, fresh_room=False, controllable=True)
    return [game.read(address) for address in MEMORY]


def cross(args) -> dict:
    """One door of the record crossed again (module doc): its row."""
    name, record, carry, out, scripts = args
    door = record['doors'][name]
    steps, rooms = es.route_steps(ROUTE), es.route_rooms(ROUTE)
    step, target = steps[door['from_step']], steps[door['route_step']]
    row = {'door': name, 'route_step': door['route_step'], 'from_step': door['from_step'],
           'recorded_how': door['how'], 'recorded_sha256': door['sha256']}
    if door['how'] not in ('explorer', 'sparkle', 'script', 'explorer, hearts filled'):
        return {**row, 'skipped': f"made by {door['how']}, no walk crossing"}
    source, kind = source_of(record, door, carry, out)
    how = settings(record, door)
    clips = False if step.way == 'plain' else None      # a stretch's plain way is walked with clips off
    pre_entry, stats = es.walk_crossing(step, target, source, ROUTE, rooms, how['iterations'], how['patience'],
                                        how['attempts'], str(STATES_DIR), clips,
                                        os.path.join(out, 'fights', name), how['parallel'],
                                        scripts.get(step.index))
    row.update(source=kind, settings=how, how=stats.get('how'), steps=stats.get('steps'),
               attempt=stats.get('attempt'), attempts=stats.get('attempts'), env_steps=stats.get('env_steps'),
               health=stats.get('health'), failures=stats.get('failures'))
    if pre_entry is None:
        return {**row, 'failed': True, 'same': False}
    game = Game(seed=0, states_dir=str(STATES_DIR), route=ROUTE)
    state = game.restore(pre_entry)
    carried, path = os.path.join(out, 'carry', name), os.path.join(out, 'states', name)
    for folder in (os.path.dirname(carried), os.path.dirname(path)):
        os.makedirs(folder, exist_ok=True)
    game.save_state_file(carried)
    facts = {**es.door_facts(game), 'bombs': state.bombs, 'keys': state.keys, 'rupees': state.purse}
    es.refill_hearts(game)
    game.save_state_file(path)
    row['sha256'] = sha256(path)
    row['same'] = row['sha256'] == door['sha256']
    row['facts'] = {key: [door.get(key), value] for key, value in facts.items() if door.get(key) != value}
    if carry and os.path.exists(os.path.join(carry, name)):
        row['carry_same'] = sha256(carried) == sha256(os.path.join(carry, name))
    old, new = memory_of(os.path.join(str(STATES_DIR), name)), memory_of(path)
    row['memory'] = hashlib.sha256(bytes(new)).hexdigest()
    row['memory_same'] = old == new
    row['ram'] = {f"${address:04X}": [a, b] for address, a, b in zip(MEMORY, old, new) if a != b}
    return row


def run(args) -> int:
    """``run``: every door of the record (or ``--doors``), ``--jobs`` at a time."""
    jobs.require_job()
    record = es.read_walk_record(ROUTE, str(STATES_DIR))
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    scripts = {}
    for item in args.script:
        index, path = item.split('=', 1)
        with open(path, encoding='utf-8') as file:
            scripts[int(index)] = json.load(file)
    names = sorted(record['doors'], key=lambda n: record['doors'][n]['route_step'])
    if args.doors:
        wanted = {n if n.endswith('.state') else f'{ROUTE}_{n}_0.state' for n in args.doors.split(',')}
        missing = wanted - set(names)
        if missing:
            raise SystemExit(f"no such door in the walk record: {sorted(missing)}")
        names = [n for n in names if n in wanted]
    done_path = os.path.join(out, 'doors.jsonl')
    done = set()
    if os.path.exists(done_path):
        with open(done_path, encoding='utf-8') as file:
            done = {json.loads(line)['door'] for line in file if line.strip()}
    work = [(name, record, args.carry, out, scripts) for name in names if name not in done]
    with get_context('spawn').Pool(args.jobs) as pool, open(done_path, 'a', encoding='utf-8') as file:
        for count, row in enumerate(pool.imap_unordered(cross, work), 1):
            file.write(json.dumps(row) + '\n')
            file.flush()
            verdict = row.get('skipped') or verdict_of(row)
            print(f"{row['route_step']:3} {row['door']}: {verdict}", flush=True)
            jobs.progress(count, len(work), 'doors')
    return 0


def read_rows(folder: str) -> dict:
    """A run's rows by door."""
    with open(os.path.join(folder, 'doors.jsonl'), encoding='utf-8') as file:
        return {row['door']: row for row in map(json.loads, file)}


def verdict_of(row: dict) -> str:
    """A crossed door against the record: the same file, the same memory in another file, another door, or none."""
    if row.get('failed'):
        return 'FAILED'
    return 'same file' if row['same'] else 'same memory' if row['memory_same'] else 'DIFFERS'


def table(args) -> int:
    """``table``: the doors a run makes differently from the record, and from each ``--against`` run (there by file,
    both runs' sources being the same files or rebuilt alike)."""
    rows = read_rows(args.folder)
    others = {label: read_rows(folder) for label, folder in (item.split('=', 1) for item in args.against)}
    crossed = [r for r in rows.values() if 'skipped' not in r]
    count = lambda verdict: sum(verdict_of(r) == verdict for r in crossed)
    lines = [f"# The walk's doors crossed again: {args.folder}", '',
             f"{len(rows)} doors of the record: {len(crossed)} crossed, {count('same file')} byte for byte the "
             f"record's file, {count('same memory')} the record's memory in another file, {count('DIFFERS')} another "
             f"door, {count('FAILED')} not crossed; {len(rows) - len(crossed)} made by no walk crossing.", '']
    for label, other in others.items():
        both = [d for d in rows if d in other and 'skipped' not in rows[d]]
        apart = [d for d in both if rows[d].get('sha256') != other[d].get('sha256')]
        lines += [f"Against {label}: {len(both)} doors crossed by both, {len(both) - len(apart)} the same file, "
                  f"{len(apart)} differ.", '']
    head = ['step', 'door', 'source', 'record', 'now (how, steps, attempt)', 'against the record',
            'facts that differ (record → now)', 'memory bytes'] + [f'same file as {label}' for label in others]
    lines += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for row in sorted(rows.values(), key=lambda r: r['route_step']):
        apart = [label for label, other in others.items()
                 if row['door'] in other and other[row['door']].get('sha256') != row.get('sha256')]
        if 'skipped' in row:
            cells = [row['route_step'], row['door'], '', row['recorded_how'], row['skipped'], '', '', '']
        elif verdict_of(row) in ('same file', 'same memory') and not apart:
            continue
        else:
            facts = '; '.join(f"{key} {old} → {new}" for key, (old, new) in (row.get('facts') or {}).items())
            now = 'FAILED' if row.get('failed') else f"{row['how']}, {row['steps']}, {row['attempt']}"
            cells = [row['route_step'], row['door'], row['source'], row['recorded_how'], now, verdict_of(row),
                     facts, len(row.get('ram') or {}) or '']
        cells += ['' if row['door'] not in other or 'skipped' in row else
                  'yes' if other[row['door']].get('sha256') == row.get('sha256') else 'NO' for other in others.values()]
        lines.append('| ' + ' | '.join(str(c) for c in cells) + ' |')
    text = '\n'.join(lines) + '\n'
    if args.md:
        with open(args.md, 'w', encoding='utf-8') as file:
            file.write(text)
    print(text)
    return 0


def main(argv=None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    runner = sub.add_parser('run')
    runner.add_argument('--out', required=True)
    runner.add_argument('--carry', default=None, help="the walk's own carried states (<walk's out>/carry)")
    runner.add_argument('--script', action='append', default=[], metavar='STEP=FILE')
    runner.add_argument('--doors', default=None, help="only these doors (3_7cs or file names), comma separated")
    runner.add_argument('--jobs', type=int, default=6, help="doors crossed side by side (each up to 3 threads)")
    tabler = sub.add_parser('table')
    tabler.add_argument('folder')
    tabler.add_argument('--against', action='append', default=[], metavar='LABEL=DIR')
    tabler.add_argument('--md', default=None)
    args = parser.parse_args(argv)
    return run(args) if args.command == 'run' else table(args)


if __name__ == '__main__':
    sys.exit(main())
