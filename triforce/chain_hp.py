"""The hearts and bombs Link arrives with at each door during chain runs: the fitted table a training reset draws
from (``ram_randomization.chain_hp`` and ``chain_bombs``).

    python -m triforce.chain_hp --model NAME [--route d3first] [CHAINS.jsonl ...] [--out FILE]
    python -m triforce.chain_hp CHAINS.jsonl ... [--route ROUTE] [--out triforce/chain_hp.json]
    python -m triforce.chain_hp --relay DIR [--out FILE]
    python -m triforce.chain_hp --stamp TABLE --why TEXT [--out FILE]

A fit is a job of the machine's queue (``jobs.require_job``; it reads every chain file given): ``triforce job run
--agent A --task T --subtask S --desc '...' --timeout 20m -- python -m triforce.chain_hp ...``; the chain files read
of the total are its progress.

**With ``--model``** (2.0.3.0; the owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games
by default, a task differing only for a stated reason") the table is keyed by door and says what it was fitted
from. The chains are the named model's whole games from console power on (default: the landed version NAME's
official measurement, ``<store>/replays/NAME/1000/chains/route-po.jsonl``; a chain that starts from a saved state
or stops early is refused: M24, the scopes from saved states brought 8 bombs to Digdogger where the whole game
brings 4). An arrival is a room entered by the route's own exit from the room before; its door is what the run's
own record says (``arrivals.run_arrivals``: the room, the side Link crossed into it from the room before, the visit
counted along the run, as a start state's name spells them: ``7_1cw``, ``9_27n``), never the door today's route has
at the step number the record holds, and it is filed under today's door where the chains' route and today's agree
(``arrivals.RouteMap``: the numbers may shift by a constant; from the first place the two routes part, the chains
played another road, so every later arrival is left out and today's doors from there on are ``unfitted``), with
the hearts (``health_in``) and the bombs (``bombs_in`` and a route grant's) that run held, index for index. What
was left out is printed and kept, by reason, in ``provenance.mapping`` (with the shift, the route change and the
unfitted doors with why). A room entered from two sides has an entry a side (M22: the table by room gave Patra's
9:0x27 one profile for both). ``provenance`` records the model, the route, the date, the code, each chain file
(name, SHA-256, runs, seeds, the version and networks that played it) and the identity the fit was made under (the
route's steps, the walk). The native loader (``env::config::ArrivalTable``) refuses a task that names another model
as the source of its arrivals (``arrivals_from``); ``triforce.inputs.check_arrival_table`` refuses a training that
draws from a table that is not there, of the old format, of another model or of another route's steps, or that
falls back at a seed door neither the table nor the task declares; and ``table_problems`` (the preflight reports)
says when the route or the walk has changed since.

**With ``--relay``** the same table is fitted from a relay's folder (``triforce.relay``): a route no network was trained
for has no plain whole games, and its arrivals come from legs, each game going on from one that finished the leg before.
Every game names its parent there, and each line is walked back to console power on before anything is fitted; the
arrivals of lines that start at the walk's state behind a stopped door are left out and their doors declared
``unfitted``. At most 300 arrivals a door are kept, by a hash of seed and room.

**With ``--stamp``** a fitted table is taken over onto a walk made since: the route walked again under another timing, say,
which changes no step and nothing Link holds. The steps must still be the ones it was fitted on, or it is refused; the
identity becomes today's, and ``provenance.stamped`` keeps each earlier one with the date and ``--why``.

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
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import jobs
from .events import write_json_atomic

PROFILE_PATH = os.path.join(os.path.dirname(__file__), 'chain_hp.json')
FORMAT = 2


class TableError(Exception):
    """A table that can't be fitted from what was given (the message says why)."""


def table_path(namespace: Optional[str]) -> str:
    """The fitted table a training on a route of start-state namespace ``namespace`` draws (None: bare names,
    ``triforce/chain_hp.json``; else ``triforce/chain_hp.<ns>.json``, the native loader's ``namespace_file``)."""
    return PROFILE_PATH if namespace is None else f'{os.path.splitext(PROFILE_PATH)[0]}.{namespace}.json'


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


def door_arrivals(paths: Iterable[str], route: str) -> tuple:
    """(door -> ``{'hearts': [...], 'bombs': [...]}``, one of each an arrival, sorted by hearts then bombs; how they
    were placed, ``arrivals.RouteMap.describe``): every arrival of the chain files' runs, keyed by the run's own
    record (``arrivals.run_arrivals``: the room, the side Link crossed into it, the visit counted along the run; an
    arrival is a room entered by the route's own exit from the room before) and filed under today's door of
    ``route`` where the chains' route and today's agree (``arrivals.RouteMap``); every other is left out, counted by
    reason. Never by the step number alone: the chains may have played the route as it was (2.0.2.0's whole games
    numbered 292 steps; route65's has 275)."""
    from .arrivals import RouteMap, bag, run_arrivals    # pylint: disable=import-outside-toplevel
    found, left_out = [], Counter()
    paths = list(paths)
    for done, path in enumerate(paths, 1):
        with open(path, encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                arrivals, dropped = run_arrivals(json.loads(line)['rooms'])
                left_out.update(dropped)
                found += [{'step': a['step'], 'room': a['room'], 'entry': a['entry'], 'visit': a['visit'],
                           'pair': (float(a['record']['health_in']), min(max(bag(a['record']), 0), 255))}
                          for a in arrivals]
        jobs.progress(done, len(paths), 'files')
    mapping = RouteMap(route, found)
    doors: Dict[str, list] = {}
    for arrival in found:
        door, why = mapping.place(arrival)
        if why:
            left_out[why] += 1
        else:
            doors.setdefault(door, []).append(arrival['pair'])
    return ({door: {'hearts': [h for h, _ in sorted(pairs)], 'bombs': [b for _, b in sorted(pairs)]}
             for door, pairs in sorted(doors.items())}, mapping.describe(left_out))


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
    doors, mapping = door_arrivals(chains, route)
    if not doors:
        raise TableError(f"no arrival of the chains falls on route {route} as it is today: {placing(mapping)}")
    return {'format': FORMAT,
            'provenance': {'model': model, 'route': route, 'fitted': time.strftime('%Y-%m-%d'), 'code': code(),
                           'chains': records, 'identity': identity(route),
                           'arrivals': sum(len(door['hearts']) for door in doors.values()), 'mapping': mapping},
            'doors': doors}


def fit_relay(root) -> dict:
    """The table of format 2 from the relay in folder ``root`` (module doc): the arrivals of its games whose line of
    parents goes back to console power on, at most ``arrivals.PER_DOOR`` a door. Every other door of the route is
    declared unfitted, with why; so is one whose arrivals descend from fewer than ``MIN_CHAIN_SAMPLES`` parents, for
    those hold a handful of bags many times over. Raises ``TableError`` where a line of parents has a gap, and for a
    relay still being played: its doors to come would pass for doors with a reason."""
    from ._native import MIN_CHAIN_SAMPLES, route_steps     # pylint: disable=import-outside-toplevel
    from .arrivals import PER_DOOR, bag, chosen, code, door_of_step, identity  # pylint: disable=import-outside-toplevel
    from .relay import Relay, RelayError        # pylint: disable=import-outside-toplevel
    try:
        relay = Relay(root)
        provenance = relay.provenance()
    except RelayError as error:
        raise TableError(str(error)) from error
    if provenance['finished'] is None:
        raise TableError(f"{root} isn't finished (`python -m triforce.relay show` has its table so far)")
    if provenance['identity'] != identity(relay.route):
        raise TableError(f"{root} was played on another route, walk or state format than this checkout's")
    placed, mapping = relay.placed()
    found: Dict[str, dict] = {}
    lines: Dict[str, set] = {}
    behind: Dict[str, str] = {}
    for row in placed:
        if row['behind'] is not None:
            behind.setdefault(row['door'], row['behind'])
            continue
        record = row['record']
        pair = (float(record['health_in']), min(max(bag(record), 0), 255))
        found.setdefault(row['door'], {})[(row['seed'], record['index'])] = pair
        lines.setdefault(row['door'], set()).add(row['line'])
    doors, unfitted = {}, {}
    for door in dict.fromkeys(door_of_step(step) for step in route_steps(relay.route)[1:]):
        pairs = found.get(door, {})
        if len(lines.get(door, ())) >= MIN_CHAIN_SAMPLES:
            kept = sorted(pairs[key] for key in chosen(sorted(pairs), PER_DOOR))
            doors[door] = {'hearts': [h for h, _ in kept], 'bombs': [b for _, b in kept]}
        elif door in behind:
            unfitted[door] = f"no arrival of an unbroken game: the relay's games are behind the stopped door {behind[door]}"
        else:
            unfitted[door] = (f"{len(pairs)} arrivals of unbroken games from {len(lines.get(door, ()))} parents, fewer "
                              f"than {MIN_CHAIN_SAMPLES}")
    if not doors:
        raise TableError(f"no door of {root} has the arrivals of {MIN_CHAIN_SAMPLES} unbroken games")
    provenance['parents'] = {door: len(lines[door]) for door in sorted(doors)}
    return {'format': FORMAT,
            'provenance': {'model': relay.state['model'], 'route': relay.route, 'fitted': time.strftime('%Y-%m-%d'),
                           'code': code(), 'relay': provenance, 'identity': identity(relay.route),
                           'arrivals': sum(len(door['hearts']) for door in doors.values()),
                           'mapping': {**mapping, 'unfitted': {**mapping['unfitted'], **unfitted}}},
            'doors': dict(sorted(doors.items()))}


def stamp(table: dict, why: str) -> dict:
    """The fitted ``table`` under today's identity of its route (module doc); raises ``TableError`` where the route's
    steps are no longer those it was fitted on, or nothing changed."""
    from .arrivals import IDENTITY_WORDS, code, identity, stale     # pylint: disable=import-outside-toplevel
    provenance = table.get('provenance') or {}
    if 'doors' not in table or not {'identity', 'route'} <= provenance.keys():
        raise TableError("the old format says nothing of the route and the walk it was fitted on")
    today = identity(provenance['route'])
    changed = stale(provenance['identity'], today)
    if IDENTITY_WORDS['route_steps_sha256'] in changed:
        raise TableError(f"the steps of {provenance['route']} changed since the fit: fit it again")
    if not changed:
        raise TableError("it is of today's route and walk already")
    # A relay begun before it said its console timing played the first (``Relay.check_timing``).
    if 'relay' in provenance:
        provenance = {**provenance, 'relay': {'timing': 'V1', **provenance['relay']}}
    before = {'identity': provenance['identity'], 'until': time.strftime('%Y-%m-%d'), 'why': why, 'code': code()}
    return {**table, 'provenance': {**provenance, 'identity': today,
                                    'stamped': [*provenance.get('stamped', []), before]}}


def placing(mapping: dict) -> str:
    """A table's or a fit's placing (``arrivals.RouteMap.describe``) in words: the arrivals left out by reason, the
    shift and the route change."""
    left = '; '.join(f"{n} {why}" for why, n in mapping['left_out'].items()) or 'none'
    change = mapping['route_change']
    return (f"left out {sum(mapping['left_out'].values())} rooms entered ({left})"
            + (f"; the step numbers shifted by {mapping['offset']}" if mapping['offset'] else '')
            + (f"; the route changed at the chains' step {change['step']} ({change['door']}, where today's route "
               f"enters {change['today'] or 'nothing'}): {len(mapping['unfitted'])} of today's doors unfitted"
               if change else ''))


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
    parser.add_argument('--relay', default=None, metavar='DIR',
                        help="fit from a relay's folder (triforce.relay): the arrivals of its games whose line of "
                             "parents goes back to console power on; its model and route are the folder's")
    parser.add_argument('--stamp', default=None, metavar='TABLE',
                        help="take a fitted table over onto the walk made since (the route's steps must be the same)")
    parser.add_argument('--why', default=None, help="with --stamp: why the arrivals still hold")
    args = parser.parse_args(argv)
    if args.stamp is not None:
        if not args.why or args.relay or args.model or args.route or args.chains:
            parser.error("--stamp takes the table and --why, and nothing else but --out")
        try:
            table = stamp(json.loads(Path(args.stamp).read_text(encoding='utf-8')), args.why)
        except TableError as error:
            parser.exit(2, f"python -m triforce.chain_hp: error: {args.stamp}: {error}\n")
        write_json_atomic(args.out or args.stamp, table, indent=1)
        print(f"{args.out or args.stamp}: of today's walk")
        return 0
    if args.relay is not None and (args.model is not None or args.route is not None or args.chains):
        parser.error("--relay says which model, route and games: name none beside it")
    if args.model is not None and args.route is None:
        from .registry import MAIN_ROUTE    # pylint: disable=import-outside-toplevel
        args.route = MAIN_ROUTE
    if args.model is not None and not args.chains:
        from . import paths                 # pylint: disable=import-outside-toplevel
        from .arrivals import WHOLE         # pylint: disable=import-outside-toplevel
        args.chains = [str(paths.version_replays(args.model, '1000') / 'chains' / f'{WHOLE}.jsonl')]
    if not args.chains and args.relay is None:
        parser.error("name the chain files (or --model, a landed version, or --relay)")
    missing = [path for path in args.chains if not os.path.isfile(path)]
    if missing:
        parser.error(f"no such chain file: {', '.join(missing)}")
    jobs.require_job()
    from ._native import route_namespace  # pylint: disable=import-outside-toplevel
    if args.relay is None and args.model is None:
        args.out = args.out or table_path(route_namespace(args.route) if args.route else None)
        profile = build_profile(args.chains)
        # Atomically: every training, eval and chain process parses this file at startup.
        write_json_atomic(args.out, profile, indent=1)
        for key, values in profile.items():
            print(f"{key:12} {len(values):5} visits  mean {sum(values) / len(values):.2f} hearts")
        return 0
    try:
        table = fit(args.model, args.route, args.chains) if args.relay is None else fit_relay(args.relay)
    except TableError as error:
        parser.exit(2, f"python -m triforce.chain_hp: error: {error}\n")
    args.model, args.route = table['provenance']['model'], table['provenance']['route']
    args.out = args.out or table_path(route_namespace(args.route))
    write_json_atomic(args.out, table, indent=1)
    for door, arrivals in table['doors'].items():
        hearts, bombs = arrivals['hearts'], arrivals['bombs']
        print(f"{door:12} {len(hearts):5} arrivals  mean {sum(hearts) / len(hearts):.2f} hearts  "
              f"{sum(bombs) / len(bombs):.2f} bombs")
    print(f"{args.out}: {table['provenance']['arrivals']} arrivals of {args.model} at {len(table['doors'])} doors of "
          f"{args.route}; {placing(table['provenance']['mapping'])}")
    for door, why in table['provenance']['mapping']['unfitted'].items():
        print(f"{door:12} unfitted: {why}")
    return 0


if __name__ == '__main__':
    main()
