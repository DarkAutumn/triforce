"""A landed version's replays in the shared store (the owner, Nov 29: "Instead of ~/triforce-runs, shouldn't these
replays be in the same folder structure we use for the rest? [...] put the best runs there and the golden").

    triforce land replays VERSION --team TEAM --agent A [--runs N] [--golden PATH] [--measurement DIR ...]
                                  [--runs250 DIR] [--also DIR ...] [--keep-work] [--plan]
    triforce land file VERSION [--golden PATH] [--measurement DIR ...] [--runs250 DIR] [--also DIR ...]
                               [--repo DIR]
    triforce land verify VERSION
    triforce replays [VERSION] [--json]

**Where** (``paths.version_replays``, filed by ``store.file_replays``): ``~/triforce-shared/replays/<VERSION>/``

    best/   the best whole run, and the golden run when one was adopted: each ``<name>.tfreplay``
            (``replay.archive_name`` under the landing's version, the name it has in git's ``replays/``) with
            ``<name>.json`` beside it (kind, seed or the golden's segment seeds, board time, cheated items, source);
            an ``--also`` folder as ``best/<folder>/``
            (other runs worth watching: 2.0.1.0's zero-cheat wins under 37 minutes)
    1000/   the official measurement (the part keeps its name whatever its size): ``<segment>/`` every run's replay,
            ``chains/<segment>.jsonl`` with its ``.meta.json`` (and ``.stats.json``), ``notes/`` the measurement
            folders' own files (comparisons)
    250/    the 250-run test (``scripts/full_runs.py runs250``): ``runs250.json`` (its record, as in
            ``docs/runs250/``), ``kept/`` (its best, worst and stuck runs by its own ranking), ``runs.jsonl`` with
            its meta, ``timing.json``, ``route.json``

Each part is filed once, read-only, indexed in ``store.db`` (table ``replays``).  The version is the landing's own
argument, never a replay's META: 2.0.1.0's golden and best run said 2.0.0.16 (recorded in a worktree before the
VERSION bump), so they were not archived as 2.0.1.0's.

**The best whole run** (the owner, Nov 22: "Best is defined as 'fewest cheated items, completed in the fewest
frames' in that order"): among the measurement's whole games that won, the fewest cheated items (bombs, keys and
rupees together), then the fewest frames (a chain record's ``frames``: the board's time within a frame), then the
lowest seed.  The whole games are the chains with no stop from console power on; a measurement without one (2.0.1.1's,
before the decision of Nov 28 that official measurements play from power on) gives its whole route from the start
state.  A measurement with a whole game from power on that no run won has no best run (never the start state's).

**The measurement** (``measurement_chains``): every segment of the route's table (``eval_batch.route_segments``)
from its start to the next checkpoint (``golden.checkpoints``: the step out of the next triforce; the last two to
the end), 1000 runs each (seeds 0-999), and the official sets, the whole game from power on: ``route-po`` on seeds
0 to N-1 and ``route-po-fresh`` on the N seeds after them (2.0.4.0's: 0-999 and 1000-1999), ``--act model --clips
on``.  N is ``--runs``: 1000, the candidates' size; the final accepted model's sets are 2,500 games each (the owner,
Dec 14: "ONLY for the final accepted model. This should help us get more replays to mine from"): ``--runs 2500``.

``replays`` (run from a shell in the checkout whose code lands: it queues and waits) adopts ``--golden`` (optional:
the owner, Dec 13, dropped the golden race from the process; versions landed before keep theirs) and
``--measurement`` when given; otherwise it queues the 20 chains
(``triforce job run -- triforce eval-batch``), detached, into ``<checkout>/target/land/<VERSION>/``.  Each queued
job's unit is kept in that folder's ``units.json`` as it starts, so running it again (after its shell died, or after
a piece failed) waits on the jobs still running and queues only a piece with neither its output nor a live job.  It
prints the ``triforce job wait`` line before it blocks; then it queues ``land file`` and waits; then removes the work
folder it made (``--keep-work`` keeps it) and prints the lookup.  ``file`` (a job of the queue: copies and hashes
gigabytes) verifies what is filed, picks the best run, files ``1000/``, ``best/`` and ``250/`` (each part once: a
filing stopped after ``1000/`` is finished from the filed ``1000/``), then, whenever ``best/`` is filed, writes its
best run (and golden, if any) into ``--repo`` (default this checkout's ``replays/``; ``git add``ed: commit them) and
archives them to the backup (``scripts/archive_replays.py --version``); both are idempotent, and a failed archive is a
failed ``file``.  ``verify`` re-hashes every filed part against its row and names anything else in the version's
folder.  ``triforce replays`` prints where each landed version's best run (board time, cheated items), golden (if
any), 1000-run folder and 250 folder are.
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
RUNS = 1000                 # a segment's runs, and the official sets' unless --runs (the final model's: 2500)
WHOLE = 'route-po'          # the measurement's whole game from power on, seeds 0 to N-1
FRESH = 'route-po-fresh'    # the official fresh set: the N seeds after WHOLE's
TASK = 'Land'
UNITS = 'units.json'        # a landing's queued jobs: piece -> detached unit
RULE = ("the whole games that won: fewest cheated items (bombs, keys and rupees), then fewest frames, then the "
        "lowest seed")
RUNS250_FILES = ('runs250.json', 'runs.jsonl', 'runs.jsonl.meta.json', 'runs.jsonl.stats.json', 'timing.json',
                 'route.json')
RUNS250_RULE = ("full_runs.py's: best and worst by furthest step, then fewest bombs and keys, then rupees, then "
                "frames; stuck runs in different rooms (not the landing's best whole run)")
DETACHED = re.compile(r'detached as (\S+);')


class LandError(RuntimeError):
    """A landing refused: a folder that is not a measurement, a golden race that did not win, a part half filed."""


# ------------------------------------------------------------------------------------------------ the measurement

def measurement_chains(route: str = ROUTE, runs: int = RUNS, sets: Optional[int] = None) -> list[tuple[str, list[str]]]:
    """(segment, ``eval-chain`` arguments) of the official measurement (module doc): each segment of ``runs`` runs,
    in route order, then the two whole-game sets from power on of ``sets`` games each (default ``runs``)."""
    # pylint: disable=import-outside-toplevel
    from ._native import route_steps
    from .eval_batch import route_segments
    from .golden import checkpoints
    from .room_stats import state_step
    plan, cuts = list(route_steps(route)), checkpoints(route)
    play = ['--act', 'model', '--route', route, '--clips', 'on']
    chains = []
    for item in route_segments(route).segments.split():
        name, _, start = item.partition(':')
        stop = next((cut for cut in cuts if cut > state_step(plan, start)), None)
        chains.append((name, ['--runs', str(runs), *play, *(['--from', start] if start != 'start' else []),
                              *(['--stop-at', f'step:{stop}'] if stop is not None else [])]))
    sets = runs if sets is None else sets
    whole = ['--runs', str(sets), *play, '--power-on']
    return [*chains, (WHOLE, whole), (FRESH, [*whole, '--first-seed', str(sets)])]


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


def runs250_files(folder: Path, version: str) -> tuple[dict, dict]:
    """(relative path -> source, the row's info) of ``250/`` from a ``full_runs.py runs250`` folder."""
    folder = Path(folder)
    record_path = folder / 'runs250.json'
    if not record_path.is_file():
        raise LandError(f"{folder}: no runs250.json (`scripts/full_runs.py stats {folder}` writes it)")
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if record.get('version') != version:
        print(f"land: {record_path} says version {record.get('version')}; filed as {version}'s", file=sys.stderr)
    files = {name: folder / name for name in RUNS250_FILES if (folder / name).is_file()}
    if (folder / 'kept').is_dir():
        files.update(tree_files(folder / 'kept', 'kept'))
    return files, {'runs': (record.get('seeds') or {}).get('runs'), 'won': record.get('won'),
                   'endings': record.get('endings'), 'record_version': record.get('version'),
                   'team': record.get('team_name'), 'kept_rule': RUNS250_RULE,
                   'kept': [(k.get('replay'), k.get('reasons')) for k in record.get('kept') or []]}


def also_files(also) -> dict:
    """``best/<folder>/...`` of each ``--also`` folder; LandError for two folders of one name."""
    files, names = {}, set()
    for folder in map(Path, also):
        if folder.name in names:
            raise LandError(f"two --also folders named {folder.name}: each is filed as best/{folder.name}/")
        names.add(folder.name)
        files.update(tree_files(folder, folder.name))
    return files


def file_version(version: str, golden=None, measurement=(), runs250=None, also=(), repo: Optional[Path] = None,
                 archive: bool = True) -> dict:
    """Files ``version``'s parts (module doc) that are not filed, after verifying those that are; returns
    {part: 'filed' | 'verified'}.  ``best/`` needs the measurement: ``measurement``, else the filed ``1000/`` (a
    filing stopped between the two); ``golden`` is optional.  Whenever ``best/`` is filed, its best run (and golden)
    go into
    ``repo`` (git's ``replays/``, default this checkout's) and, with ``archive``, to the backup: LandError when the
    archive fails."""
    from . import store  # pylint: disable=import-outside-toplevel
    store.check_version(version)
    filed = {row['part'] for row in store.version_replays(version)}
    if 'best' in filed and '1000' not in filed:
        raise LandError(f"{version}: its best replays are filed without its 1000-run measurement: ask the lead (a "
                        f"filed part is never changed; `triforce-lead delete replays {version}/best`)")
    problems = store.verify_replays(version, strays=False) if filed else []
    if problems:
        raise LandError(f"{version}'s filed replays are not as filed: {'; '.join(problems)}")
    repo = Path(repo) if repo is not None else paths.checkout() / 'replays'
    done = {part: 'verified' for part in filed}
    plan = {}                       # part -> (files, info, source), everything read and checked before any filing
    if 'best' not in filed:
        if '1000' in filed:
            measurement = [paths.version_replays(version, '1000')]
        elif not measurement:
            raise LandError(f"{version}: its 1000-run measurement is needed (--measurement)")
        segments, notes = read_measurement(measurement)
        best = pick_best(segments)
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
    if runs250 is not None and '250' not in filed:
        plan['250'] = (*runs250_files(Path(runs250), version), str(Path(runs250).resolve()))
    for part, (files, info, source) in plan.items():
        store.file_replays(version, part, files, info, source=source)
        done[part] = 'filed'
    if 'best' in done:
        publish(version, repo, archive)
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


def _json(value: dict) -> bytes:
    return (json.dumps(value, indent=2) + '\n').encode()


# ------------------------------------------------------------------------------------------------------ lookup

def describe(rows: list[dict]) -> dict:
    """A version's filed parts (``store.version_replays``) as the lookup prints them: the best run's and golden's
    (a version landed before Dec 13) paths and records, the 1000 and 250 folders."""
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
    for part in ('1000', '250'):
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
    """Starts a detached queue job (``triforce job ... --detach``); its unit's name."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    sys.stderr.write(done.stderr)
    unit = DETACHED.search(done.stderr)
    if done.returncode or unit is None:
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
    """(piece, the detached queue command) of each chain of ``version``'s measurement whose records are not in
    ``work``."""
    from .job import fit_description  # pylint: disable=import-outside-toplevel
    job = [*_triforce(), 'job']
    pieces = []
    for name, chain in measurement_chains(sets=args.runs):
        output = work / 'chains' / f'{name}.jsonl'
        if output.exists():
            continue
        runs = int(chain[chain.index('--runs') + 1])
        spec = f"{name}: {shlex.join([*chain, '--replays', str(work / name), '--output', str(output)])}"
        pieces.append((name, [*job, 'run', '--agent', args.agent, '--task', TASK, '--subtask',
                              f'{version}-{_thousands(runs)}-{name}',
                              '--desc', fit_description(f"{version}'s official measurement: {name}, {runs} runs."),
                              '--detach', '--', *_triforce(), 'eval-batch', f'land-{version}-{name}', '--team',
                              args.team, '--chain', spec]))
    return pieces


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
    # pylint: disable=import-outside-toplevel
    from . import store
    from .job import fit_description
    version = store.check_version(args.version)
    _this_checkout()
    filed = {row['part'] for row in store.version_replays(version)}
    work = paths.scratch('land', version)
    golden, measurement = args.golden, list(args.measurement or [])
    wanted = set()
    if '1000' not in filed and not measurement:
        wanted |= {name for name, _ in measurement_chains(sets=args.runs)}
    if wanted:
        if args.team is None:
            raise LandError("--team: the team whose measurement is queued (or adopt it with --measurement)")
        chains = work / '1000'
        units = read_units(work)
        live = {piece: unit for piece, unit in units.items() if piece in wanted and _unit_active(unit)}
        pieces = [(piece, command) for piece, command in queue_commands(args, version, chains)
                  if piece in wanted and piece not in live]
        if args.plan:
            for piece, unit in live.items():
                print(f"# {piece}: running as {unit}")
            for piece, command in pieces:
                print(f"# {piece}\n{shlex.join(command)}")
            return 0
        work.mkdir(parents=True, exist_ok=True)
        for piece, command in pieces:
            shutil.rmtree(chains / piece, ignore_errors=True)      # a failed run's replays: played again
            units[piece] = _detached(command)
            (work / UNITS).write_text(json.dumps(units, indent=1) + '\n', encoding='utf-8')
        code = _wait([*live.values(), *(units[piece] for piece, _ in pieces)])
        if code:
            raise LandError(f"a piece of {version}'s landing failed (exit {code}); what is done is in {work} "
                            f"(run this again: a piece with its output or a running job is not queued again)")
        measurement = measurement or ([chains] if '1000' not in filed else [])
    elif args.plan:
        print(f"land: nothing to queue for {version} but the filing")
        return 0
    command = [*_triforce(), 'job', 'run', '--agent', args.agent, '--task', TASK, '--subtask', f'{version}-file',
               '--desc', fit_description(f"Files {version}'s best run, 1000-run measurement and 250 test in "
                                         f"the store."),
               '--timeout', args.file_timeout, '--detach', '--', *_triforce(), 'land', 'file', version,
               '--repo', str(paths.checkout() / 'replays'),
               *(['--golden', str(golden)] if golden is not None else []),
               *(['--measurement', *map(str, measurement)] if measurement else []),
               *(['--runs250', str(args.runs250)] if args.runs250 else []),
               *(['--also', *map(str, args.also)] if args.also else [])]
    code = _wait([_detached(command)])
    if code:
        raise LandError(f"filing {version} failed (exit {code})" + (f"; the work is kept in {work}" if wanted else ''))
    if wanted and not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return show(version)


def cmd_file(args) -> int:
    """``triforce land file`` (a job of the queue)."""
    from .jobs import require_job  # pylint: disable=import-outside-toplevel
    require_job()
    repo = args.repo or paths.checkout() / 'replays'
    done = file_version(args.version, args.golden, args.measurement or [], args.runs250, args.also or [], repo)
    print(f"land: {args.version}: " + ', '.join(f'{part} {what}' for part, what in done.items()))
    if 'best' in done and _in_git(repo):
        print(f"land: the best replays are in {repo} ({_git(repo, 'rev-parse', '--abbrev-ref', 'HEAD')}), "
              f"git added: commit them")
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
    land.add_argument('--keep-work', action='store_true', help="keep the work folder of queued pieces once filed")
    land.add_argument('--plan', action='store_true', help="print the queue commands; queue nothing")
    land.add_argument('--runs', type=int, default=RUNS,
                      help=f"games in each official whole-game set from power on (default {RUNS}, a candidate's; the "
                           f"final accepted model's: 2500)")
    file_ = sub.add_parser('file', help="file a version's adopted pieces (a job of the queue)")
    file_.add_argument('version')
    file_.add_argument('--repo', type=Path, default=None,
                       help="git's replays/ the best run (and golden) go into (default this checkout's)")
    for parser_ in (land, file_):
        parser_.add_argument('--golden', type=Path, default=None,
                             help="a golden race's replay (or its folder), optional")
        parser_.add_argument('--measurement', type=Path, nargs='+', default=None,
                             help="the 1000-run measurement's folders: <segment>/ replays, chains/ records")
        parser_.add_argument('--runs250', type=Path, default=None, help="the 250-run test's folder")
        parser_.add_argument('--also', type=Path, nargs='+', default=None,
                             help="folders filed as best/<folder>/ (other runs worth watching)")
    verify = sub.add_parser('verify', help="re-hash a version's filed replays against their rows")
    verify.add_argument('version')
    args = parser.parse_args(argv)
    return _run({'replays': cmd_land, 'file': cmd_file, 'verify': cmd_verify}[args.command], args, 'land')


def lookup_main(argv=None) -> int:
    """``triforce replays [VERSION]``."""
    parser = argparse.ArgumentParser(prog='triforce replays', description="Where a landed version's replays are: "
                                     "its best whole run, its golden run (if any), its 1000-run measurement, its "
                                     "250-run test "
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
