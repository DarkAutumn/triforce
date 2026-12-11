"""A landed version's replays in the shared store (the owner, Nov 29: "Instead of ~/triforce-runs, shouldn't these
replays be in the same folder structure we use for the rest? [...] put the best runs there and the golden").

    triforce land replays VERSION --team TEAM --agent A [--runs N] [--golden PATH] [--measurement DIR ...]
                                  [--also DIR ...] [--keep-work] [--plan]
    triforce land products VERSION --measurement DIR ... --out DIR [--models-dir DIR]
    triforce land file VERSION [--golden PATH] [--measurement DIR ...] [--products DIR] [--also DIR ...]
                               [--repo DIR] [--docs DIR]
    triforce land verify VERSION
    triforce replays [VERSION] [--json]

**Where** (``paths.version_replays``, filed by ``store.file_replays``): ``~/triforce-shared/replays/<VERSION>/``

    best/   the best whole run, and the golden run when one was adopted: each ``<name>.tfreplay``
            (``replay.archive_name`` under the landing's version, the name it has in git's ``replays/``) with
            ``<name>.json`` beside it (kind, seed or the golden's segment seeds, board time, cheated items, source);
            an ``--also`` folder as ``best/<folder>/``
            (other runs worth watching: 2.0.1.0's zero-cheat wins under 37 minutes)
    1000/   the official measurement (the part keeps its name whatever its size): ``<set>/`` every game's replay,
            ``chains/<set>.jsonl`` with its ``.meta.json`` (and ``.stats.json``), ``notes/`` the measurement
            folders' own files (comparisons); before Dec 18 also segment chains
    stats/  what the landing reports, from the official sets alone (``land_products``, since Dec 18): the dungeon
            table, zelda-map's room statistics, the record, the speed card, ``kept/`` (best, worst, stuck)
    250/    the 250-run test of a version landed before Dec 18 (``scripts/full_runs.py runs250``)

Each part is filed once, read-only, indexed in ``store.db`` (table ``replays``).  The version is the landing's own
argument, never a replay's META: 2.0.1.0's golden and best run said 2.0.0.16 (recorded in a worktree before the
VERSION bump), so they were not archived as 2.0.1.0's.

**The best whole run** (the owner, Nov 22: "Best is defined as 'fewest cheated items, completed in the fewest
frames' in that order"): among the measurement's whole games that won, the fewest cheated items (bombs, keys and
rupees together), then the fewest frames (a chain record's ``frames``: the board's time within a frame), then the
lowest seed.  The whole games are the chains with no stop from console power on; a measurement without one (2.0.1.1's,
before the decision of Nov 28 that official measurements play from power on) gives its whole route from the start
state.  A measurement with a whole game from power on that no run won has no best run (never the start state's).

**The measurement** (``measurement_chains``; the owner, Dec 18: "drop the 250 runs and the 18x1000 segmented runs.
With 5000 total games, you should be able to pull room/route statistics from those"): the two official sets, the
whole game from power on, ``route-po`` on seeds 0 to N-1 and ``route-po-fresh`` on the N seeds after them, ``--act
model --clips on``, every game recorded.  N is ``--runs``: 1000, a candidate's size; the final accepted model's sets
are 2,500 games each (the owner, Dec 14: "ONLY for the final accepted model. This should help us get more replays to
mine from"): ``--runs 2500``, seeds 0-2499 and 2500-4999.  No segment chain and no 250-run test is played: what they
gave comes from the sets (``land_products``).  The segment chains stay a tool (``segment_chains``: ``triforce
arrivals``, ``triforce eval-batch --chains``), as ``scripts/full_runs.py runs250`` does.

``replays`` (run from a shell in the checkout whose code lands: it queues and waits) adopts ``--golden`` (optional:
the owner, Dec 13, dropped the golden race from the process; versions landed before keep theirs) and
``--measurement`` when given; otherwise it queues the two sets (``triforce job run -- triforce eval-batch``),
detached, into ``<checkout>/target/land/<VERSION>/``.  Then ``land products`` (a job: it reads every game) writes the
products into the work folder's ``stats/``.  Each queued job's unit is kept in that folder's ``units.json`` as it
starts, so running it again (after its shell died, or after a piece failed) waits on the jobs still running and
queues only a piece with neither its output nor a live job.  It prints the ``triforce job wait`` line before it
blocks; then it queues ``land file`` and waits; then removes the work folder it made (``--keep-work`` keeps it) and
prints the lookup.  ``file`` (a job of the queue: copies and hashes gigabytes) verifies what is filed, picks the best
run, files ``1000/``, ``best/`` and ``stats/`` (each part once: a filing stopped after ``1000/`` is finished from the
filed ``1000/``), then, whenever ``best/`` is filed, writes its best run (and golden, if any) into ``--repo``
(default this checkout's ``replays/``; ``git add``ed: commit them) and archives them to the backup
(``scripts/archive_replays.py --version``), and whenever ``stats/`` is filed, writes its record into ``--docs``
(default this checkout's ``docs/runs250/``, ``git add``ed) and archives its other kept runs (``--kind kept``); all
idempotent, and a failed archive is a failed ``file``.  ``verify`` re-hashes every filed part against its row and
names anything else in the version's folder.  ``triforce replays`` prints where each landed version's best run
(board time, cheated items), golden (if any), measurement, products and 250 folder (before Dec 18) are.
"""

import argparse
import functools
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import paths

ROUTE = 'd3first'
RUNS = 1000                 # the official sets' games unless --runs (the final model's: 2500)
WHOLE = 'route-po'          # the measurement's whole game from power on, seeds 0 to N-1
FRESH = 'route-po-fresh'    # the official fresh set: the N seeds after WHOLE's
PRODUCTS = 'stats'          # the landing's products (``land_products``): the store's part and the work folder
TASK = 'Land'
UNITS = 'units.json'        # a landing's queued jobs: piece -> detached unit
RULE = ("the whole games that won: fewest cheated items (bombs, keys, rupees and candles), then fewest frames, then "
        "the lowest seed")
DETACHED = re.compile(r'detached as (\S+);')


class LandError(RuntimeError):
    """A landing refused: a folder that is not a measurement, a golden race that did not win, a part half filed."""


# ------------------------------------------------------------------------------------------------ the measurement

PLAY = ('--act', 'model', '--clips', 'on')


def measurement_chains(runs: int = RUNS, route: str = ROUTE) -> list[tuple[str, list[str]]]:
    """(set, ``eval-chain`` arguments) of the official measurement (module doc): the two whole-game sets from power
    on of ``runs`` games each, seeds 0 to ``runs`` - 1 and the ``runs`` after."""
    whole = ['--runs', str(runs), *PLAY, '--route', route, '--power-on']
    return [(WHOLE, whole), (FRESH, [*whole, '--first-seed', str(runs)])]


def segment_chains(route: str = ROUTE, runs: int = RUNS) -> list[tuple[str, list[str]]]:
    """(segment, ``eval-chain`` arguments) of each segment of the route's table (``eval_batch.route_segments``) from
    its start state to the next checkpoint (``golden.checkpoints``: the step out of the next triforce; the last two to
    the end), ``runs`` runs each, in route order: no longer a landing's (Dec 18), a tool's (``triforce arrivals``)."""
    # pylint: disable=import-outside-toplevel
    from ._native import route_steps
    from .eval_batch import route_segments
    from .golden import checkpoints
    from .room_stats import state_step
    plan, cuts = list(route_steps(route)), checkpoints(route)
    chains = []
    for item in route_segments(route).segments.split():
        name, _, start = item.partition(':')
        stop = next((cut for cut in cuts if cut > state_step(plan, start)), None)
        chains.append((name, ['--runs', str(runs), *PLAY, '--route', route,
                              *(['--from', start] if start != 'start' else []),
                              *(['--stop-at', f'step:{stop}'] if stop is not None else [])]))
    return chains


def _thousands(runs: int) -> str:
    """A chain's runs in a job's name: 1000 -> ``1k``, 2500 -> ``2.5k``."""
    return f"{runs / 1000:g}k"


def cheats(record: dict) -> dict:
    """The cheated items a chain record's rooms used, per item (``_native.CHEAT_ITEMS``) and ``total``."""
    from ._native import CHEAT_ITEMS  # pylint: disable=import-outside-toplevel
    items = {item: sum(room.get(f'cheated_{item}') or 0 for room in record.get('rooms') or []) for item in CHEAT_ITEMS}
    return {**items, 'total': sum(items.values())}


@dataclass(frozen=True)
class Segment:
    """One chain of a measurement: its name, its folder of replays and its records (``eval-chain``'s JSON lines;
    the ``.meta.json`` beside them)."""
    name: str
    replays: Path
    chain: Path

    @property
    def meta(self) -> Path:
        return self.chain.with_name(self.chain.name + '.meta.json')

    @property
    def stats(self) -> Path:
        """The records' statistics (``<output>.stats.json``) beside the file a link names."""
        real = self.chain.resolve()
        return real.with_name(real.name + '.stats.json')

    @functools.cached_property
    def provenance(self) -> dict:
        return json.loads(self.meta.read_text(encoding='utf-8'))['provenance']

    @functools.cached_property
    def runs(self) -> list[dict]:
        """Each run's seed, result, frames and cheated items (the records are read a line at a time: a whole game's
        are hundreds of megabytes)."""
        found = []
        with open(self.chain, encoding='utf-8') as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    found.append({'seed': record['seed'], 'result': record.get('result'),
                                  'frames': record.get('frames'), 'cheated': cheats(record)})
        return found

    def files(self) -> list[Path]:
        return sorted(self.replays.glob('*.tfreplay'))

    def replay_of(self, seed: int) -> Path:
        found = sorted(self.replays.glob(f'{seed:08d}-*.tfreplay'))
        if len(found) != 1:
            raise LandError(f"{self.replays}: {len(found)} replays of seed {seed}")
        return found[0]

    def start(self) -> Optional[str]:
        """``power-on`` or ``start-state`` for a whole game (no start state named, no stop), else None."""
        prov = self.provenance
        if prov.get('start_from') is not None or prov.get('stop_step') is not None or \
                prov.get('stop_at') is not None:
            return None
        return 'power-on' if prov.get('power_on') else 'start-state'


def read_measurement(folders) -> tuple[dict, dict]:
    """(segment name -> ``Segment``, note name -> file) of one or more measurement folders (a filed ``1000/`` too):
    each sub-folder holding replays is a segment; its records are ``chains/<segment>.jsonl`` or
    ``chains/<tag>-<segment>.jsonl`` (the longest segment name the file's name ends with; a link is followed); a
    folder's own files are notes.  LandError for a segment without records or with two, records of no segment, a
    segment in two folders, a name in two folders' notes, or a segment whose replays and records differ in count."""
    segments, notes = {}, {}
    for folder in map(Path, folders):
        if not folder.is_dir():
            raise LandError(f"{folder} is not a folder")
        dirs = {d.name: d for d in sorted(folder.iterdir())
                if d.is_dir() and d.name != 'chains' and any(d.glob('*.tfreplay'))}
        chains = folder / 'chains'
        found = {}
        for path in sorted(chains.glob('*.jsonl')) if chains.is_dir() else []:
            stem = path.name[:-len('.jsonl')]
            names = [name for name in dirs if stem == name or stem.endswith(f'-{name}')]
            if not names:
                raise LandError(f"{path}: the records of no segment folder of {folder}")
            name = max(names, key=len)
            if name in found:
                raise LandError(f"{found[name]} and {path}: two records of segment {name}")
            found[name] = path
        for name, replays in dirs.items():
            if name not in found:
                raise LandError(f"{replays}: no records (chains/{name}.jsonl or chains/<tag>-{name}.jsonl)")
            if name in segments:
                raise LandError(f"segment {name} is in {segments[name].replays.parent} and in {folder}")
            segment = Segment(name, replays, found[name])
            if not segment.meta.is_file():
                raise LandError(f"{segment.chain}: no {segment.meta.name} beside it")
            if len(segment.files()) != len(segment.runs):
                raise LandError(f"{replays}: {len(segment.files())} replays of {len(segment.runs)} runs")
            segments[name] = segment
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            if path.name in notes:
                raise LandError(f"{notes[path.name]} and {path}: two notes named {path.name}")
            notes[path.name] = path
    if not segments:
        raise LandError(f"no segment (a folder of replays with its records) in {', '.join(map(str, folders))}")
    return segments, notes


def pick_best(segments: dict) -> dict:
    """The best whole run (module doc): segment, seed, frames, cheated items, ``start`` (power-on or start-state),
    ``wins`` (of the whole games), ``replay``.  LandError when the measurement has no whole game or none of those
    from its start (power on when it has one) won."""
    wholes = {}
    for segment in segments.values():
        start = segment.start()
        if start is not None:
            wholes.setdefault(start, []).append(segment)
    start = 'power-on' if 'power-on' in wholes else 'start-state'
    if start not in wholes:
        raise LandError("the measurement has no whole game (a chain from power on or the route's start, no stop)")
    wins = [(segment, run) for segment in wholes[start] for run in segment.runs if run['result'] == 'success']
    if not wins:
        raise LandError(f"no whole game from {start} won ({', '.join(s.name for s in wholes[start])})")
    segment, run = min(wins, key=lambda pair: (pair[1]['cheated']['total'], pair[1]['frames'], pair[1]['seed']))
    return {'segment': segment.name, 'seed': run['seed'], 'chain_frames': run['frames'], 'cheated': run['cheated'],
            'start': start, 'wins': len(wins), 'replay': segment.replay_of(run['seed'])}


def golden_file(path) -> Path:
    """The golden race's replay: ``path`` itself, or the one ``golden-*-win.tfreplay`` in the folder ``path``."""
    path = Path(path)
    if path.is_file():
        return path
    found = sorted(path.glob('golden-*-win.tfreplay')) if path.is_dir() else []
    if len(found) != 1:
        raise LandError(f"{path}: {len(found)} winning golden replays (golden-*-win.tfreplay): a race that ran out "
                        f"of time won nothing; name the file, or race again")
    return found[0]


def replay_record(path: Path, version: str, kind: str, **fields) -> tuple[str, dict]:
    """(file name, the JSON beside it) of the replay at ``path`` landed as ``version``'s ``kind`` (golden, best):
    its name (``replay.archive_name`` with ``version``), SHA-1, frames, the board's frames and time, cheated items
    (its rooms'), the version its META says, where it came from, and ``fields``.  LandError for a golden that is not
    a golden race's or did not win."""
    # pylint: disable=import-outside-toplevel
    from . import _native
    from .board import board_time, clock
    from .replay import archive_info, archive_name, cheated
    data = path.read_bytes()
    info = archive_info(data, version)
    if kind == 'golden' and (info['kind'] != 'golden' or info['ending'] != 'win'):
        raise LandError(f"{path} is not a winning golden race ({info['kind']}, {info['ending']})")
    timed = board_time(data)
    if kind == 'golden':
        fields = {'seeds': [part.get('seed') for part in _native.Replay(data).meta.get('segments') or []], **fields}
    name = archive_name(info) + '.tfreplay'
    return name, {'version': version, 'kind': kind, 'file': name, 'sha1': hashlib.sha1(data).hexdigest(), **fields,
                  'frames': info['frames'], 'board_frames': timed['played_frames'],
                  'board_time': clock(timed['seconds']), 'ended_the_game': timed['ending'] == 'end',
                  'cheated': cheated(data), 'route': info['route'], 'networks': info['networks'],
                  'code': info['code'], 'meta_version': timed['version'], 'source': str(path.resolve())}


# ------------------------------------------------------------------------------------------------------- filing

def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise LandError(f"git {' '.join(args[:2])} in {repo} failed (exit {error.returncode}): "
                        f"{error.stderr.strip()}") from None


def _in_git(repo: Path) -> bool:
    return subprocess.run(['git', '-C', str(repo), 'rev-parse', '--is-inside-work-tree'], capture_output=True,
                          text=True, check=False).stdout.strip() == 'true'


def check_in(repo: Path, named: dict, dry: bool = False) -> list[Path]:
    """Writes each ``name -> source`` into ``repo`` (git's ``replays/``) and ``git add``s them (in a git work tree);
    a file already there with the same bytes is left as it is, one with other bytes refuses (LandError) before
    anything is written (``dry``: only that check).  A failed ``git add`` is a LandError."""
    targets = [(Path(repo) / name, Path(source)) for name, source in named.items()]
    for target, source in targets:
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise LandError(f"{target} exists with other bytes than {source}")
    if dry:
        return []
    Path(repo).mkdir(parents=True, exist_ok=True)
    for target, source in targets:
        if not target.exists():
            shutil.copyfile(source, target)
    if _in_git(Path(repo)):
        _git(Path(repo), 'add', '--', *(str(target) for target, _ in targets))
    return [target for target, _ in targets]


def measurement_files(segments: dict, notes: dict) -> tuple[dict, dict]:
    """(relative path -> source, the row's info) of ``1000/``."""
    files, info = {}, {}
    for name, segment in sorted(segments.items()):
        for path in segment.files():
            files[f'{name}/{path.name}'] = path
        files[f'chains/{name}.jsonl'] = segment.chain
        files[f'chains/{name}.jsonl.meta.json'] = segment.meta
        if segment.stats.is_file():
            files[f'chains/{name}.jsonl.stats.json'] = segment.stats
        prov = segment.provenance
        info[name] = {'runs': len(segment.runs), 'won': sum(run['result'] == 'success' for run in segment.runs),
                      'from': prov.get('start_from') or ('power on' if prov.get('power_on') else 'start'),
                      'stop_step': prov.get('stop_step'), 'whole': segment.start()}
    for name, path in notes.items():
        files[f'notes/{name}'] = path
    return files, {'segments': info}


def tree_files(folder: Path, under: str) -> dict:
    """Every file of ``folder`` (links followed) as ``<under>/<relative path>``."""
    return {f'{under}/{path.relative_to(folder)}': path for path in sorted(folder.rglob('*')) if path.is_file()}


def products_files(folder: Path, version: str) -> tuple[dict, dict]:
    """(relative path -> source, the row's info) of ``stats/`` from a ``land products`` folder (``land_products``);
    LandError for a folder that is not one, or another version's."""
    from .land_products import MANIFEST  # pylint: disable=import-outside-toplevel
    folder = Path(folder)
    manifest_path = folder / MANIFEST
    if not manifest_path.is_file():
        raise LandError(f"{folder}: no {MANIFEST} (`triforce land products {version} --out {folder}` writes it)")
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('version') != version:
        raise LandError(f"{manifest_path}: the products of {manifest.get('version')}, not {version}")
    files = {str(path.relative_to(folder)): path for path in sorted(folder.rglob('*')) if path.is_file()}
    return files, {key: manifest.get(key) for key in ('games', 'won', 'sets', 'best', 'kept')}


def also_files(also) -> dict:
    """``best/<folder>/...`` of each ``--also`` folder; LandError for two folders of one name."""
    files, names = {}, set()
    for folder in map(Path, also):
        if folder.name in names:
            raise LandError(f"two --also folders named {folder.name}: each is filed as best/{folder.name}/")
        names.add(folder.name)
        files.update(tree_files(folder, folder.name))
    return files


def file_version(version: str, golden=None, measurement=(), products=None, also=(), repo: Optional[Path] = None,
                 archive: bool = True, docs: Optional[Path] = None) -> dict:
    """Files ``version``'s parts (module doc) that are not filed, after verifying those that are; returns
    {part: 'filed' | 'verified'}.  ``best/`` needs the measurement: ``measurement``, else the filed ``1000/`` (a
    filing stopped between the two); ``golden`` is optional; ``products`` (a ``land products`` folder) is filed as
    ``stats/`` when its best run is the one filed.  Whenever ``best/`` is filed, its best run (and golden) go into
    ``repo`` (git's ``replays/``, default this checkout's) and, with ``archive``, to the backup; whenever ``stats/``
    is, its record goes into ``docs`` (default this checkout's ``docs/runs250/``) and its other kept runs, with
    ``archive``, to the backup: LandError when an archive fails."""
    from . import store  # pylint: disable=import-outside-toplevel
    store.check_version(version)
    rows = {row['part']: row for row in store.version_replays(version)}
    filed = set(rows)
    if 'best' in filed and '1000' not in filed:
        raise LandError(f"{version}: its best replays are filed without its 1000-run measurement: ask the lead (a "
                        f"filed part is never changed; `triforce-lead delete replays {version}/best`)")
    problems = store.verify_replays(version, strays=False) if filed else []
    if problems:
        raise LandError(f"{version}'s filed replays are not as filed: {'; '.join(problems)}")
    repo = Path(repo) if repo is not None else paths.checkout() / 'replays'
    docs = Path(docs) if docs is not None else paths.checkout() / 'docs' / 'runs250'
    done = {part: 'verified' for part in filed}
    plan = {}                       # part -> (files, info, source), everything read and checked before any filing
    best_seed = rows['best']['info']['best']['seed'] if 'best' in filed else None
    filed_sets = (rows['1000']['info'].get('segments') or {}) if '1000' in filed else {}
    sets = {name: (s['runs'], s['won']) for name, s in filed_sets.items() if s.get('whole') == 'power-on'}
    if 'best' not in filed:
        if '1000' in filed:
            measurement = [paths.version_replays(version, '1000')]
        elif not measurement:
            raise LandError(f"{version}: its 1000-run measurement is needed (--measurement)")
        segments, notes = read_measurement(measurement)
        best = pick_best(segments)
        best_seed = best['seed']
        sets = {name: (len(s.runs), sum(run['result'] == 'success' for run in s.runs))
                for name, s in segments.items() if s.start() == 'power-on'}
        golden_path = golden_file(golden) if golden is not None else None
        golden_name, golden_record = (replay_record(golden_path, version, 'golden') if golden_path is not None
                                      else (None, None))
        best_name, best_record = replay_record(
            best['replay'], version, 'best', seed=best['seed'], segment=best['segment'], start=best['start'],
            chain_frames=best['chain_frames'], wins=best['wins'], rule=RULE,
            in_1000=f"1000/{best['segment']}/{best['replay'].name}")
        if best_record['cheated'] != best['cheated']:
            raise LandError(f"{best['replay']}: its rooms' cheated items {best_record['cheated']} are not its "
                            f"record's {best['cheated']}")
        replays = {best_name: best['replay'], **({golden_name: golden_path} if golden_path is not None else {})}
        check_in(repo, replays, dry=True)
        if '1000' not in filed:
            files, info = measurement_files(segments, notes)
            plan['1000'] = (files, {**info, 'best': best['segment']},
                            ' '.join(str(Path(folder).resolve()) for folder in measurement))
        files = {best_name: best['replay'], best_name[:-len('.tfreplay')] + '.json': _json(best_record),
                 **also_files(also)}
        info = {'best': best_record, 'also': [Path(f).name for f in also]}
        if golden_path is not None:
            files.update({golden_name: golden_path, golden_name[:-len('.tfreplay')] + '.json': _json(golden_record)})
            info['golden'] = golden_record
        plan['best'] = (files, info, ' '.join(str(path.resolve()) for path in replays.values()))
    if products is not None and PRODUCTS not in filed:
        files, info = products_files(Path(products), version)
        if (info['best'] or {}).get('seed') != best_seed:
            raise LandError(f"{products}: the products' best run is seed {(info['best'] or {}).get('seed')}, the "
                            f"landing's {best_seed}: products of another measurement")
        read = {s['name']: (s['runs'], s['won']) for s in info['sets'] or []}
        if read != sets:
            raise LandError(f"{products}: the products read the sets {read}, the measurement holds {sets} "
                            f"(games and wins): products of another measurement")
        check_in(docs, {f'{version}.json': Path(products) / 'record.json'}, dry=True)
        plan[PRODUCTS] = (files, info, str(Path(products).resolve()))
    for part, (files, info, source) in plan.items():
        store.file_replays(version, part, files, info, source=source)
        done[part] = 'filed'
    if 'best' in done:
        publish(version, repo, archive)
    if PRODUCTS in done:
        publish_products(version, docs, archive)
    return done


def publish(version: str, repo: Path, archive: bool = True) -> list[Path]:
    """``version``'s filed best run and golden, if any (``best/``), into ``repo`` (``check_in``) and, with
    ``archive``, the
    backup (``scripts/archive_replays.py --version``); both idempotent.  LandError when the archive fails."""
    from . import store  # pylint: disable=import-outside-toplevel
    row = next(row for row in store.version_replays(version) if row['part'] == 'best')
    named = {row['info'][kind]['file']: Path(row['path']) / row['info'][kind]['file'] for kind in ('golden', 'best')
             if kind in row['info']}
    staged = check_in(repo, named)
    if archive:
        code = subprocess.run([sys.executable, str(paths.checkout() / 'scripts' / 'archive_replays.py'), '--version',
                               version, *map(str, named.values())], check=False).returncode
        if code:
            raise LandError(f"archiving {version}'s best replays to the backup failed (exit {code}); "
                            f"`triforce land file {version}` again archives them")
    return staged


def publish_products(version: str, docs: Path, archive: bool = True) -> list[Path]:
    """``version``'s filed record (``stats/record.json``) into ``docs`` as ``<version>.json`` (``check_in``: the
    long-term record ``full_runs.py analyze`` compares) and, with ``archive``, its kept runs but the best (archived
    with ``best/``) to the backup (``archive_replays.py --kind kept --label <reasons>``); both idempotent.  LandError
    when an archive fails."""
    from . import store  # pylint: disable=import-outside-toplevel
    row = next(row for row in store.version_replays(version) if row['part'] == PRODUCTS)
    folder = Path(row['path'])
    staged = check_in(docs, {f'{version}.json': folder / 'record.json'})
    for kept in (row['info'].get('kept') or []) if archive else []:
        if kept['reasons'] == ['best']:
            continue
        code = subprocess.run([sys.executable, str(paths.checkout() / 'scripts' / 'archive_replays.py'), '--kind',
                               'kept', '--label', '_'.join(kept['reasons']), '--version', version,
                               str(folder / kept['file'])], check=False).returncode
        if code:
            raise LandError(f"archiving {version}'s kept run {kept['file']} to the backup failed (exit {code}); "
                            f"`triforce land file {version}` again archives it")
    return staged


def _json(value: dict) -> bytes:
    return (json.dumps(value, indent=2) + '\n').encode()


# ------------------------------------------------------------------------------------------------------ lookup

def describe(rows: list[dict]) -> dict:
    """A version's filed parts (``store.version_replays``) as the lookup prints them: the best run's and golden's
    (a version landed before Dec 13) paths and records, the measurement, products and 250 (before Dec 18) folders."""
    by_part = {row['part']: row for row in rows}
    out = {'version': rows[0]['version'], 'folder': str(Path(rows[0]['path']).parent)}
    if 'best' in by_part:
        best = by_part['best']
        for kind in ('golden', 'best'):
            if kind not in best['info']:
                continue
            record = best['info'][kind]
            out[kind] = {**record, 'path': str(Path(best['path']) / record['file'])}
        out['also'] = [str(Path(best['path']) / name) for name in best['info'].get('also') or []]
    for part in ('1000', PRODUCTS, '250'):
        if part in by_part:
            out[part] = {'path': by_part[part]['path'], 'files': by_part[part]['files'], **by_part[part]['info']}
    return out


def _cheated(record: dict) -> str:
    cheated = record['cheated']
    items = ', '.join(f'{item} {count}' for item, count in cheated.items() if item != 'total' and count)
    return f"{cheated['total']} cheated" + (f" ({items})" if items else '')


def lookup_lines(found: dict) -> list[str]:
    lines = [f"{found['version']}  {found['folder']}"]
    if 'best' in found:
        best = found['best']
        if 'golden' in found:
            golden = found['golden']
            lines.append(f"  golden  {golden['board_time']:>10}  {_cheated(golden)}  {golden['path']}")
        lines.append(f"  best    {best['board_time']:>10}  {_cheated(best)}, seed {best['seed']} of {best['segment']} "
                     f"(from {best['start']})  {best['path']}")
        lines += [f"  also    {path}" for path in found['also']]
    if '1000' in found:
        segments = found['1000']['segments']
        whole = ', '.join(f"{name} {s['won']} of {s['runs']} won" for name, s in segments.items() if s['whole'])
        lines.append(f"  1000    {found['1000']['path']}  ({len(segments)} chains; whole game: {whole})")
    if PRODUCTS in found:
        stats = found[PRODUCTS]
        lines.append(f"  stats   {stats['path']}  ({stats['won']} of {stats['games']} won; the dungeon table, room "
                     f"statistics, record, speed card, kept runs)")
    if '250' in found:
        lines.append(f"  250     {found['250']['path']}  ({found['250']['won']} of {found['250']['runs']} won)")
    return lines


def show(version: Optional[str] = None, as_json: bool = False) -> int:
    """Prints where ``version``'s replays are (``lookup_lines``; None: every landed version's); MissingError for a
    version with none."""
    from . import store  # pylint: disable=import-outside-toplevel
    rows = store.version_replays(store.check_version(version) if version else None)
    if version and not rows:
        raise store.MissingError(f"no replays of {version} in {paths.replays_dir()} (`triforce replays` lists the "
                                 f"landed versions)")
    versions = {}
    for row in rows:
        versions.setdefault(row['version'], []).append(row)
    found = [describe(parts) for parts in versions.values()]
    if as_json:
        print(json.dumps(found[0] if version else found, indent=2))
        return 0
    if not version:
        print(f"landed versions' replays in {paths.replays_dir()}:")
    for item in found:
        print('\n'.join(lookup_lines(item)))
    return 0


# ------------------------------------------------------------------------------------------- landing a version

def _triforce() -> list[str]:
    """This checkout's ``triforce`` (its interpreter's ``triforce.cli``, never another on ``PATH``)."""
    return [sys.executable, '-m', 'triforce.cli']


def _detached(command: list[str]) -> str:
    """Starts a detached queue job (``triforce job ... --detach``); its unit's name (also when its job had not joined
    the line by the call's end, ``job.DETACH_LATE_CODE``: the unit goes on, and ``_wait`` follows it)."""
    from .job import DETACH_LATE_CODE  # pylint: disable=import-outside-toplevel
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    sys.stderr.write(done.stderr)
    unit = DETACHED.search(done.stderr)
    if done.returncode not in (0, DETACH_LATE_CODE) or unit is None:
        raise LandError(f"queueing failed (exit {done.returncode}): {shlex.join(command)}")
    return unit.group(1)


def _wait(units: list[str]) -> int:
    if not units:
        return 0
    print(f"land: waiting for {len(units)} job(s); if this shell stops they go on: triforce job wait "
          f"{' '.join(units)}", file=sys.stderr, flush=True)
    return subprocess.run([*_triforce(), 'job', 'wait', *units], check=False).returncode


def read_units(work: Path) -> dict:
    """The units a landing queued into ``work`` (``UNITS``): piece -> detached unit."""
    path = work / UNITS
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def _unit_active(unit: str) -> bool:
    from .job import unit_active  # pylint: disable=import-outside-toplevel
    return unit_active(unit)


def queue_commands(args, version: str, work: Path) -> list[tuple[str, list[str]]]:
    """(piece, the detached queue command) of each set of ``version``'s measurement whose records are not in
    ``work``."""
    from .job import fit_description  # pylint: disable=import-outside-toplevel
    job = [*_triforce(), 'job']
    pieces = []
    for name, chain in measurement_chains(args.runs):
        output = work / 'chains' / f'{name}.jsonl'
        if output.exists():
            continue
        spec = f"{name}: {shlex.join([*chain, '--replays', str(work / name), '--output', str(output)])}"
        pieces.append((name, [*job, 'run', '--agent', args.agent, '--task', TASK, '--subtask',
                              f'{version}-{_thousands(args.runs)}-{name}',
                              '--desc', fit_description(f"{version}'s official measurement: {name}, {args.runs} "
                                                        f"whole games from power on."),
                              '--detach', '--', *_triforce(), 'eval-batch', f'land-{version}-{name}', '--team',
                              args.team, '--chain', spec]))
    return pieces


def products_command(args, version: str, measurement: list, out: Path) -> list[str]:
    """The detached queue command of ``land products`` reading ``measurement`` into ``out``."""
    from .job import fit_description  # pylint: disable=import-outside-toplevel
    return [*_triforce(), 'job', 'run', '--agent', args.agent, '--task', TASK, '--subtask', f'{version}-products',
            '--desc', fit_description(f"{version}'s dungeon table, room statistics, record, speed card and kept runs "
                                      f"from its official sets."),
            '--timeout', args.products_timeout, '--detach', '--', *_triforce(), 'land', 'products', version,
            '--measurement', *map(str, measurement), '--out', str(out)]


def _products_of(out: Path, measurement: list) -> bool:
    """Whether ``out`` holds finished products (``land_products.MANIFEST``) of exactly ``measurement``."""
    from .land_products import MANIFEST  # pylint: disable=import-outside-toplevel
    path = out / MANIFEST
    if not path.is_file():
        return False
    read = json.loads(path.read_text(encoding='utf-8')).get('measurement')
    return read == [str(Path(folder).resolve()) for folder in measurement]


def _this_checkout():
    """LandError unless the shell is in the checkout whose code runs (``paths.checkout``): the chains and the filing
    run this one, and the replays are staged in this one's git."""
    from .job import git_root  # pylint: disable=import-outside-toplevel
    here = git_root(Path.cwd().resolve())
    if here is None or here.resolve() != paths.checkout().resolve():
        raise LandError(f"run `triforce land` from the checkout whose code lands ({paths.checkout()}), not from "
                        f"{here or Path.cwd()}: its chains and git's replays/ must be one checkout's")


def cmd_land(args) -> int:
    """``triforce land replays`` (module doc)."""
    # pylint: disable=import-outside-toplevel,too-many-branches
    from . import store
    from .job import fit_description
    version = store.check_version(args.version)
    _this_checkout()
    filed = {row['part'] for row in store.version_replays(version)}
    record = paths.checkout() / 'docs' / 'runs250' / f'{version}.json'
    if PRODUCTS not in filed and '250' not in filed and record.exists():
        raise LandError(f"{record} exists (a 250 test's record of {version}?): the landing commits its own record "
                        f"there; move it away first")
    work = paths.scratch('land', version)
    golden, measurement = args.golden, list(args.measurement or [])
    wanted = set()
    if '1000' not in filed and not measurement:
        wanted |= {name for name, _ in measurement_chains(args.runs)}
    units = read_units(work)
    if wanted:
        if args.team is None:
            raise LandError("--team: the team whose measurement is queued (or adopt it with --measurement)")
        chains = work / '1000'
        live = {piece: unit for piece, unit in units.items() if piece in wanted and _unit_active(unit)}
        pieces = [(piece, command) for piece, command in queue_commands(args, version, chains)
                  if piece in wanted and piece not in live]
        if args.plan:
            for piece, unit in live.items():
                print(f"# {piece}: running as {unit}")
            for piece, command in pieces:
                print(f"# {piece}\n{shlex.join(command)}")
        else:
            work.mkdir(parents=True, exist_ok=True)
            for piece, command in pieces:
                shutil.rmtree(chains / piece, ignore_errors=True)      # a failed run's replays: played again
                units[piece] = _detached(command)
                (work / UNITS).write_text(json.dumps(units, indent=1) + '\n', encoding='utf-8')
            code = _wait([*live.values(), *(units[piece] for piece, _ in pieces)])
            if code:
                raise LandError(f"a piece of {version}'s landing failed (exit {code}); what is done is in {work} "
                                f"(run this again: a piece with its output or a running job is not queued again)")
        measurement = [chains]
    reading = measurement or [paths.version_replays(version, '1000')]
    products = None
    if PRODUCTS not in filed and '250' not in filed:        # a version landed before Dec 18 keeps its 250/
        products = work / PRODUCTS
        live = units.get(PRODUCTS) if units.get(PRODUCTS) and _unit_active(units[PRODUCTS]) else None
        done = not live and _products_of(products, reading)
        if args.plan:
            print(f"# {PRODUCTS}: running as {live}" if live else f"# {PRODUCTS}: done in {products}" if done else
                  f"# {PRODUCTS}\n{shlex.join(products_command(args, version, reading, products))}")
        elif not done:
            if not live:
                shutil.rmtree(products, ignore_errors=True)     # a failed reading's, or another measurement's
                work.mkdir(parents=True, exist_ok=True)
                units[PRODUCTS] = live = _detached(products_command(args, version, reading, products))
                (work / UNITS).write_text(json.dumps(units, indent=1) + '\n', encoding='utf-8')
            code = _wait([live])
            if code:
                raise LandError(f"reading {version}'s official sets failed (exit {code}); what is done is in {work} "
                                f"(run this again)")
            if not _products_of(products, reading):
                raise LandError(f"{products}: the products of another measurement than {' '.join(map(str, reading))} "
                                f"(a job of an earlier run): run this again to read this one")
    if args.plan:
        if not wanted and products is None:
            print(f"land: nothing to queue for {version} but the filing")
        return 0
    command = [*_triforce(), 'job', 'run', '--agent', args.agent, '--task', TASK, '--subtask', f'{version}-file',
               '--desc', fit_description(f"Files {version}'s best run, official sets and their products in the "
                                         f"store."),
               '--timeout', args.file_timeout, '--detach', '--', *_triforce(), 'land', 'file', version,
               '--repo', str(paths.checkout() / 'replays'), '--docs', str(paths.checkout() / 'docs' / 'runs250'),
               *(['--golden', str(golden)] if golden is not None else []),
               *(['--measurement', *map(str, measurement)] if measurement else []),
               *(['--products', str(products)] if products is not None else []),
               *(['--also', *map(str, args.also)] if args.also else [])]
    code = _wait([_detached(command)])
    made = bool(wanted) or products is not None
    if code:
        raise LandError(f"filing {version} failed (exit {code})" + (f"; the work is kept in {work}" if made else ''))
    if made and not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return show(version)


def cmd_products(args) -> int:
    """``triforce land products`` (a job of the queue: it reads every game of the sets)."""
    # pylint: disable=import-outside-toplevel
    from . import store
    from .jobs import require_job
    from .land_products import products
    require_job()
    manifest = products(store.check_version(args.version), args.measurement, args.out, args.models_dir)
    print(f"land: {args.version}'s products from {manifest['games']} games ({manifest['won']} won) in {args.out}: "
          f"{', '.join(manifest['files'])}")
    return 0


def cmd_file(args) -> int:
    """``triforce land file`` (a job of the queue)."""
    from .jobs import require_job  # pylint: disable=import-outside-toplevel
    require_job()
    repo = args.repo or paths.checkout() / 'replays'
    done = file_version(args.version, args.golden, args.measurement or [], args.products, args.also or [], repo,
                        docs=args.docs)
    print(f"land: {args.version}: " + ', '.join(f'{part} {what}' for part, what in done.items()))
    if 'best' in done and _in_git(repo):
        print(f"land: the best replays are in {repo} ({_git(repo, 'rev-parse', '--abbrev-ref', 'HEAD')})"
              + (f" and the record in {args.docs or paths.checkout() / 'docs' / 'runs250'}" if PRODUCTS in done
                 else '') + ", git added: commit them")
    return show(args.version)


def cmd_verify(args) -> int:
    from . import store  # pylint: disable=import-outside-toplevel
    version = store.check_version(args.version)
    rows = store.version_replays(version)
    if not rows:
        raise store.MissingError(f"no replays of {version} in {paths.replays_dir()}")
    problems = store.verify_replays(version)
    for row in rows:
        print(f"{version} {row['part']}: {row['files']} files, {row['bytes']} bytes")
    print('\n'.join(problems) if problems else f"{version}: every part as filed")
    return 1 if problems else 0


def main(argv=None) -> int:
    """``triforce land ...``."""
    parser = argparse.ArgumentParser(prog='triforce land', description=__doc__.split('\n\n', maxsplit=1)[0])
    sub = parser.add_subparsers(dest='command', required=True)
    land = sub.add_parser('replays', help="land a version's replays: queue (or adopt) its official measurement, "
                                          "then file them in the store")
    land.add_argument('version')
    land.add_argument('--team', default=None, help="the store's team the version plays (to queue its races)")
    land.add_argument('--agent', required=True, help="the queue's agent of the jobs")
    land.add_argument('--file-timeout', default='90m', help="the filing job's --timeout (default 90m)")
    land.add_argument('--products-timeout', default='4h', help="the products job's --timeout (default 4h)")
    land.add_argument('--keep-work', action='store_true', help="keep the work folder of queued pieces once filed")
    land.add_argument('--plan', action='store_true', help="print the queue commands; queue nothing")
    land.add_argument('--runs', type=int, default=RUNS,
                      help=f"games in each official whole-game set from power on (default {RUNS}, a candidate's; the "
                           f"final accepted model's: 2500)")
    products = sub.add_parser('products', help="the dungeon table, room statistics, record, speed card and kept runs "
                                               "of a measurement's official sets, into a folder (a job of the queue)")
    products.add_argument('version')
    products.add_argument('--measurement', type=Path, nargs='+', required=True,
                          help="the measurement's folders: <set>/ replays, chains/ records (a filed 1000/ too)")
    products.add_argument('--out', type=Path, required=True, help="the folder written (refused if it holds anything)")
    products.add_argument('--models-dir', default=None,
                          help="models root of the room scope's evaluations (default the current team's)")
    file_ = sub.add_parser('file', help="file a version's adopted pieces (a job of the queue)")
    file_.add_argument('version')
    file_.add_argument('--repo', type=Path, default=None,
                       help="git's replays/ the best run (and golden) go into (default this checkout's)")
    file_.add_argument('--docs', type=Path, default=None,
                       help="where the record goes as <VERSION>.json (default this checkout's docs/runs250/)")
    file_.add_argument('--products', type=Path, default=None, help="a `land products` folder, filed as stats/")
    for parser_ in (land, file_):
        parser_.add_argument('--golden', type=Path, default=None,
                             help="a golden race's replay (or its folder), optional")
        parser_.add_argument('--measurement', type=Path, nargs='+', default=None,
                             help="the official sets' folders: <set>/ replays, chains/ records")
        parser_.add_argument('--also', type=Path, nargs='+', default=None,
                             help="folders filed as best/<folder>/ (other runs worth watching)")
    verify = sub.add_parser('verify', help="re-hash a version's filed replays against their rows")
    verify.add_argument('version')
    args = parser.parse_args(argv)
    return _run({'replays': cmd_land, 'products': cmd_products, 'file': cmd_file, 'verify': cmd_verify}[args.command],
                args, 'land')


def lookup_main(argv=None) -> int:
    """``triforce replays [VERSION]``."""
    parser = argparse.ArgumentParser(prog='triforce replays', description="Where a landed version's replays are: "
                                     "its best whole run, its golden run (if any), its official sets, their "
                                     "products, its 250-run test (before Dec 18) "
                                     "(the shared store's replays/; triforce land).")
    parser.add_argument('version', nargs='?', help="one version (default: every landed version)")
    parser.add_argument('--json', action='store_true')
    return _run(lambda args: show(args.version, args.json), parser.parse_args(argv), 'replays')


def _run(command, args, name: str) -> int:
    from . import store  # pylint: disable=import-outside-toplevel
    try:
        return command(args)
    except (LandError, store.StoreError, paths.MissingError) as error:
        print(f"triforce {name}: error: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
