"""The hearts and bombs Link arrives with at each door during chain runs: the fitted table a training reset draws
from (``ram_randomization.chain_hp`` and ``chain_bombs``).

    python -m triforce.chain_hp --model NAME [--route d3first] [CHAINS.jsonl ...] [--out FILE]
    python -m triforce.chain_hp CHAINS.jsonl ... [--route ROUTE] [--out triforce/chain_hp.json]

A fit is a job of the machine's queue (``jobs.require_job``; it reads every chain file given): ``triforce job run
--agent A --task T --subtask S --desc '...' --timeout 20m -- python -m triforce.chain_hp ...``; the chain files read
of the total are its progress.

**With ``--model``** (2.0.3.0; the owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games
by default, a task differing only for a stated reason") the table is keyed by door and says what it was fitted
from. The chains are the named model's whole games from console power on (default: the landed version NAME's
official measurement, ``<store>/replays/NAME/1000/chains/route-po.jsonl``; a chain that starts from a saved state
or stops early is refused: M24, the scopes from saved states brought 8 bombs to Digdogger where the whole game
brings 4). An arrival is a room of the route entered by the route's own exit from the room before; it is filed
under its door (``arrivals.door_of_step``: the room, the side and the route visit, as a start state's name spells
them: ``7_1cw``, ``9_27n``), with the hearts (``health_in``) and the bombs (``bombs_in`` and a route grant's) that
run held, index for index. A room entered from two sides has an entry a side (M22: the table by room gave Patra's
9:0x27 one profile for both). ``provenance`` records the model, the route, the date, the code, each chain file
(name, SHA-256, runs, seeds, the version and networks that played it) and the identity the fit was made under (the
route's steps, the walk). The native loader (``env::config::ArrivalTable``) refuses a task that names another model
as the source of its arrivals (``arrivals_from``), and ``table_problems`` (the preflight reports) says when the
route or the walk has changed since.

**Without ``--model``** the table is the old one: hearts by room (``"<level>:0x<room>[:cave]"``), no bombs and no
provenance, as ``triforce/chain_hp.json`` (round 30's) and ``triforce/chain_hp.d3first.json`` (Teach61's refit of
Dec 2) still are. A run's first room is its start state (the game start or ``--from``), not an arrival, so it is
left out.

A specialist with ``ram_randomization.chain_hp: p`` draws its reset hearts from its start door's arrivals in a share
``p`` of seed resets, and with ``chain_bombs: p`` its bombs, both from one arrival (the native
``env::start_states::ram_randomization_values``; a config that draws and has no door or room profiled with
``MIN_CHAIN_SAMPLES`` arrivals is refused); the other resets keep the ``hp`` / ``full_hp`` and ``bombs`` draws, so
training still sees full health (sword beams) and the whole range.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import jobs
from .events import write_json_atomic

PROFILE_PATH = os.path.join(os.path.dirname(__file__), 'chain_hp.json')
FORMAT = 2


class TableError(Exception):
    """A table that can't be fitted from what was given (the message says why)."""


def build_profile(paths: Iterable[str]) -> Dict[str, List[float]]:
    """The old format. Room key -> sorted list of the hearts Link entered it with, over every run in the chain jsonl
    files (each run's first room, its start state, excluded)."""
    profile: Dict[str, List[float]] = {}
    paths = list(paths)
    for done, path in enumerate(paths, 1):
        with open(path, encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                for room in json.loads(line)['rooms'][1:]:
                    key = f"{room['level']}:{room['room']}" + (':cave' if room['in_cave'] else '')
                    profile.setdefault(key, []).append(float(room['health_in']))
        jobs.progress(done, len(paths), 'files')
    return {key: sorted(values) for key, values in sorted(profile.items())}


def whole_game(provenance: dict) -> Optional[str]:
    """Why a chain file's provenance (its ``.meta.json``) is no whole game from console power on (None: it is)."""
    if provenance.get('power_on') is None:
        return f"it starts from {provenance.get('start_from') or 'the start state'}, not console power on"
    cut = [key for key in ('checkpoint', 'stop_at', 'stop_step') if provenance.get(key) is not None]
    return f"it is cut short ({', '.join(cut)})" if cut else None


def door_arrivals(paths: Iterable[str], route: str) -> Dict[str, dict]:
    """Door -> ``{'hearts': [...], 'bombs': [...]}``, one of each an arrival, sorted by hearts then bombs: every room
    of ``route`` a run of the chain files entered by the route's own exit from the room before (the visit before ended
    ``exit-correct`` and the room is its route step's)."""
    from ._native import route_steps            # pylint: disable=import-outside-toplevel
    from .arrivals import bag, door_of_step     # pylint: disable=import-outside-toplevel
    steps = route_steps(route)
    doors: Dict[str, list] = {}
    paths = list(paths)
    for done, path in enumerate(paths, 1):
        with open(path, encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                rooms = json.loads(line)['rooms']
                for before, room in zip(rooms, rooms[1:]):
                    step = room.get('step')
                    if before.get('outcome') != 'exit-correct' or step is None or step >= len(steps):
                        continue
                    at = steps[step]
                    if (at['level'], at['room'], at['in_cave']) != (room['level'], int(room['room'], 16),
                                                                    room['in_cave']):
                        continue
                    bombs = min(max(bag(room), 0), 255)
                    doors.setdefault(door_of_step(at), []).append((float(room['health_in']), bombs))
        jobs.progress(done, len(paths), 'files')
    return {door: {'hearts': [h for h, _ in sorted(pairs)], 'bombs': [b for _, b in sorted(pairs)]}
            for door, pairs in sorted(doors.items())}


def chain_record(path: str) -> dict:
    """What a chain file is, for the table's provenance: its name, SHA-256, runs and seeds, and the version, code,
    game data and networks that played it (its ``.meta.json``). Raises ``TableError`` for a file without the sidecar
    or that is no whole game from power on."""
    meta = Path(f'{path}.meta.json')
    if not meta.is_file():
        raise TableError(f"{path} has no provenance sidecar ({meta.name}): nothing says what played it")
    sidecar = json.loads(meta.read_text(encoding='utf-8'))
    provenance = sidecar['provenance']
    why = whole_game(provenance)
    if why:
        raise TableError(f"{path}: {why}; the table is fitted from whole games (M24: a saved state's bag is not the "
                         f"bag real play brings)")
    seeds = sorted(s for b in sidecar.get('batches') or [] for s in (b['first_seed'], b['first_seed'] + b['runs'] - 1))
    networks = sorted((m.get('name'), f"{m.get('family')}/{m.get('run')}", m.get('checkpoint_sha1'))
                      for m in provenance.get('models') or [])
    return {'file': Path(path).name, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'runs': sum(b['runs'] for b in sidecar.get('batches') or []),
            'first_seed': seeds[0] if seeds else None, 'last_seed': seeds[-1] if seeds else None,
            'route': provenance.get('route'), 'version': provenance.get('version'), 'code': provenance.get('code'),
            'data': provenance.get('data'),
            'networks_sha256': hashlib.sha256(json.dumps(networks).encode()).hexdigest()}


def fit(model: str, route: str, chains: List[str]) -> dict:
    """The table of format 2 for ``route`` from ``model``'s whole games ``chains`` (module doc)."""
    from .arrivals import code, identity        # pylint: disable=import-outside-toplevel
    records = [chain_record(path) for path in chains]
    other = sorted({str(r['route']) for r in records} - {route})
    if other:
        raise TableError(f"the chains played {other}, not route {route}")
    doors = door_arrivals(chains, route)
    if not doors:
        raise TableError("the chains hold no arrival on the route's steps")
    return {'format': FORMAT,
            'provenance': {'model': model, 'route': route, 'fitted': time.strftime('%Y-%m-%d'), 'code': code(),
                           'chains': records, 'identity': identity(route),
                           'arrivals': sum(len(door['hearts']) for door in doors.values())},
            'doors': doors}


def table_problems(table: dict, named: Optional[str], route: str) -> List[str]:
    """What a preflight asks about a fitted table (the file's JSON) for a training on ``route`` whose tasks name
    ``named`` as the model their arrivals come from (None: none named): the old format (hearts by room, no bombs,
    nothing said about what it was fitted from), another model, a route or a walk that changed since the fit."""
    from .arrivals import identity, stale       # pylint: disable=import-outside-toplevel
    if 'doors' not in table:
        return ["the old format: hearts by room (a room entered from two sides has one profile), no bombs, and "
                "nothing says which model's play it was fitted from"
                + (f"; the tasks name {named!r}, so they draw nothing from it (their `chain_hp` and `chain_bombs` "
                   f"wait for `python -m triforce.chain_hp --model {named}`; the `hp` and `bombs` draws stand)"
                   if named else '')]
    provenance = table.get('provenance') or {}
    problems = []
    if named is not None and provenance.get('model') != named:
        problems.append(f"fitted from {provenance.get('model')!r}, and the tasks name {named!r}")
    if provenance.get('route') != route:
        problems.append(f"fitted on route {provenance.get('route')!r}, not {route!r}")
    changed = [words for words in stale(provenance.get('identity') or {}, identity(route))
               if words != 'the state file format']
    if changed:
        problems.append(f"fitted under another {' and '.join(changed)} than this checkout's")
    return problems


def main(argv=None):
    """Command line."""
    parser = argparse.ArgumentParser(prog='python -m triforce.chain_hp', description=__doc__.split('\n\n')[0])
    parser.add_argument('chains', nargs='*', help="chain run jsonl files (with --model, default: the landed "
                                                  "version's whole games from power on)")
    parser.add_argument('--model', default=None,
                        help="the model whose whole games the chains are (a landed version: 2.0.2.0): the table is "
                             "keyed by door, holds bombs and records what it was fitted from")
    parser.add_argument('--route', default=None,
                        help="the route the chains played (phase X: a route with a start-state namespace NS writes "
                             "triforce/chain_hp.NS.json, the profile its states' trainings read); with --model "
                             "default the main route")
    parser.add_argument('--out', default=None, help="default triforce/chain_hp.json (or the route's, --route)")
    args = parser.parse_args(argv)
    if args.model is not None and args.route is None:
        from .registry import MAIN_ROUTE    # pylint: disable=import-outside-toplevel
        args.route = MAIN_ROUTE
    if args.model is not None and not args.chains:
        from . import paths                 # pylint: disable=import-outside-toplevel
        from .arrivals import WHOLE         # pylint: disable=import-outside-toplevel
        args.chains = [str(paths.version_replays(args.model, '1000') / 'chains' / f'{WHOLE}.jsonl')]
    if not args.chains:
        parser.error("name the chain files (or --model, a landed version)")
    missing = [path for path in args.chains if not os.path.isfile(path)]
    if missing:
        parser.error(f"no such chain file: {', '.join(missing)}")
    jobs.require_job()
    if args.out is None:
        from ._native import route_namespace  # pylint: disable=import-outside-toplevel
        namespace = route_namespace(args.route) if args.route else None
        args.out = PROFILE_PATH if namespace is None else f'{os.path.splitext(PROFILE_PATH)[0]}.{namespace}.json'
    if args.model is None:
        profile = build_profile(args.chains)
        # Atomically: every training, eval and chain process parses this file at startup.
        write_json_atomic(args.out, profile, indent=1)
        for key, values in profile.items():
            print(f"{key:12} {len(values):5} visits  mean {sum(values) / len(values):.2f} hearts")
        return 0
    try:
        table = fit(args.model, args.route, args.chains)
    except TableError as error:
        parser.exit(2, f"python -m triforce.chain_hp: error: {error}\n")
    write_json_atomic(args.out, table, indent=1)
    for door, arrivals in table['doors'].items():
        hearts, bombs = arrivals['hearts'], arrivals['bombs']
        print(f"{door:12} {len(hearts):5} arrivals  mean {sum(hearts) / len(hearts):.2f} hearts  "
              f"{sum(bombs) / len(bombs):.2f} bombs")
    print(f"{args.out}: {table['provenance']['arrivals']} arrivals of {args.model} at {len(table['doors'])} doors of "
          f"{args.route}")
    return 0


if __name__ == '__main__':
    main()
