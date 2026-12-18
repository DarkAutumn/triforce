"""What a landing reports, from its two official sets alone (the owner, Dec 18: "drop the 250 runs and the 18x1000
segmented runs. With 5000 total games, you should be able to pull room/route statistics from those, and the extra
250 runs are not needed...you can pull the games and data from the 5000").

    triforce land products VERSION --measurement DIR ... --out DIR [--models-dir DIR]     (a job of the queue)

Reads the whole-game sets from power on of a measurement (``land.read_measurement``: ``route-po`` and
``route-po-fresh``, a filed ``1000/`` too) and writes into ``--out`` (filed by ``land file --products`` as the store's
``replays/<VERSION>/stats/``):

- ``dungeons.json``, ``dungeons.md``: the dungeon-by-dungeon table (``room_stats.dungeon_table``): the whole game,
  then each segment of the route's table (the way to the first dungeon, each dungeon from its entrance, the leg after
  it from its triforce's exit), each to the next one's start: the games that entered it, those that finished it, the
  rate with its standard error, where the others ended, and per room its deaths, stucks and hits and hearts lost a
  visit.  **A segment's rate is conditional on entering it, as a whole game plays it**: over the games that reached
  its start step, each with the health, items, time and frame rule it arrived with.  The segment chains before Dec 18
  started every run from one saved state at the segment's start (its one arrival: full health or not as that state
  was) and counted every run; the whole games' rate is over fewer games (those that got there; Dungeon 9's are the
  games that survived eight dungeons) and includes how the games arrive.
- ``room-stats.json``: zelda-map's room statistics (``room_stats.build_whole``: every scope of the route's table from
  the games that reached its start; the room scope of the team's evaluations), ``zelda-map.py``'s default.
- ``record.json``: the record the 250-run test wrote (``scripts/full_runs.py``'s ``summarize``: endings, triforce
  rates, deaths and stucks per room and step, hits and hearts lost per visit, every game's cheated items and ending,
  the median frames to each triforce), over every game of the sets; ``test`` is ``official-sets`` and ``sets`` names
  them.  Its ``kept`` are this folder's ``kept/``; it has no ``bomb_metrics`` (a replay of every game: run
  ``python -m triforce.bomb_metrics`` on the replays when wanted).  ``land file`` commits it as
  ``docs/runs250/<VERSION>.json``, beside the 250 tests of the versions before, for ``full_runs.py analyze``.
- ``speed.json``, ``speed.md``: the speed card (``run_stats.speed_card``) of every game together and of each set.
- ``kept/``: the best run (the landing's rule, ``land.RULE``: fewest cheated items, then fewest frames, the one
  ``best/`` files), the worst (``full_runs.worst``: least far, then most cheated, then most frames) and up to 3 runs
  that ended stuck, each in a different room (``full_runs.keep``), each ``<reasons>_<replay name>``.
- ``products.json`` (``MANIFEST``): the version, the sets read (name, first seed, games, won), the best run and the
  kept runs, the files.
"""

import importlib.util
import json
import shutil
import time
from pathlib import Path

from . import paths, room_stats
from .events import write_json_atomic
from .land import FRESH, RULE, WHOLE, LandError, pick_best, read_measurement

MANIFEST = 'products.json'
RECORD = 'record.json'


def full_runs():
    """This checkout's ``scripts/full_runs.py`` (the 250 test's record; a script, so an old tree's copy plays alone)."""
    spec = importlib.util.spec_from_file_location('full_runs', paths.checkout() / 'scripts' / 'full_runs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _played_by(segment) -> tuple:
    """What played a set: its route, clips switch and every network (slot and checkpoint SHA-1)."""
    prov = segment.provenance
    return (prov.get('route'), prov.get('clips'),
            tuple(sorted((m.get('name'), m.get('checkpoint_sha1')) for m in prov.get('models') or [])))


def official_sets(measurement) -> list:
    """The measurement's official sets (``WHOLE`` and ``FRESH``: whole games from power on; ``land.Segment``s), by
    first seed.  LandError without one, with another set of whole games from power on (pooled it would change every
    number), with sets that share a seed or that another team, route or clips switch played."""
    segments, _ = read_measurement(measurement)
    wholes = [s for s in segments.values() if s.start() == 'power-on']
    other = [s.name for s in wholes if s.name not in (WHOLE, FRESH)]
    if other:
        raise LandError(f"{', '.join(other)}: whole games from power on beside the official sets {WHOLE} and {FRESH}")
    sets = sorted(wholes, key=lambda s: min(run['seed'] for run in s.runs))
    if not sets:
        raise LandError(f"{', '.join(map(str, measurement))}: no set of whole games from power on")
    seeds = [run['seed'] for s in sets for run in s.runs]
    if len(set(seeds)) != len(seeds):
        raise LandError(f"{', '.join(s.name for s in sets)}: sets that share seeds")
    if len({_played_by(s) for s in sets}) > 1:
        raise LandError(f"{', '.join(s.name for s in sets)}: played by different teams, routes or clips switches")
    return sets


def kept_runs(fr, records: list, route: dict, best_seed: int) -> list:
    """[{seed, reasons}]: the landing's best run, then ``full_runs.keep``'s worst and stuck runs (its own best left
    out: the landing's rule decides it), a run kept for two reasons once."""
    scores = [fr.score(record, route) for record in records]
    kept = {best_seed: ['best']}
    for item in fr.keep(records, scores):
        reasons = [reason for reason in item['reasons'] if reason != 'best']
        if reasons:
            kept.setdefault(item['seed'], []).extend(reasons)
    return [{'seed': seed, 'reasons': reasons} for seed, reasons in kept.items()]


def speed(sets: list, version: str) -> dict:
    """The speed card of every game together and of each set (``run_stats.speed_card``)."""
    from . import run_stats  # pylint: disable=import-outside-toplevel
    stats = []
    for s in sets:
        one = run_stats.speed_source(str(s.chain))
        one['id'], one['name'] = None, f"{version} {s.name}"
        stats.append(one)
    joined = run_stats.join_sets(stats, f"{version} ({' + '.join(s.name for s in sets)})")
    cards = {'all': run_stats.speed_card(joined), 'sets': {s.name: run_stats.speed_card(one)
                                                           for s, one in zip(sets, stats)}}
    text = '\n\n'.join([run_stats.speed_text(cards['all']), *(run_stats.speed_text(card)
                                                               for card in cards['sets'].values())])
    return {**cards, 'text': text + '\n'}


def products(version: str, measurement, out, models_dir=None) -> dict:
    """Writes ``version``'s products (module doc) from ``measurement``'s official sets into ``out`` (made; LandError
    when it holds anything); returns the manifest."""
    # pylint: disable=too-many-locals
    from . import _native  # pylint: disable=import-outside-toplevel
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise LandError(f"{out} holds files: the products go into an empty folder")
    sets = official_sets(measurement)
    best = pick_best({s.name: s for s in sets})
    runs, sources, route, team = room_stats.read_whole([s.chain for s in sets])
    out.mkdir(parents=True, exist_ok=True)
    title = f"{version}, {len(runs)} whole games from power on ({', '.join(s.name for s in sets)})"

    stats = room_stats.build_whole(runs, sources, route, team, models_dir, tag=f'{version}-official')
    write_json_atomic(out / room_stats.LANDED, stats, indent=1)
    table = room_stats.dungeon_table(runs, route, stats['scopes'])
    write_json_atomic(out / 'dungeons.json', {'version': version, 'route': route, 'games': len(runs),
                                              'sets': [s.name for s in sets], 'rows': table}, indent=1)
    (out / 'dungeons.md').write_text(room_stats.dungeon_markdown(table, title), encoding='utf-8')
    del stats

    fr = full_runs()
    facts = fr.route_facts(list(_native.route_steps(route)))
    meta = json.loads(sets[0].meta.read_text(encoding='utf-8'))
    record = fr.summarize(runs, meta, facts)
    replay_of = {run['seed']: s for s in sets for run in s.runs}
    kept = kept_runs(fr, runs, facts, best['seed'])
    scores = {seed: fr.score(next(r for r in runs if r['seed'] == seed), facts) for seed in (k['seed'] for k in kept)}
    (out / 'kept').mkdir()
    for item in kept:
        replay = replay_of[item['seed']].replay_of(item['seed'])
        item['file'] = f"kept/{'_'.join(item['reasons'])}_{replay.name}"
        shutil.copy2(replay, out / item['file'])
        score = scores[item['seed']]
        item.update({'set': replay_of[item['seed']].name, 'ending': score['reason'],
                     'furthest_step': score['furthest_step'], 'frames': score['frames'],
                     'cheated_bombs_keys': score['cheated_bombs_keys'], 'cheated_rupees': score['cheated_rupees']})
    won = record['won']
    record.update({
        'test': 'official-sets', 'version': version, 'team_name': None, 'lane': None,
        'commit': ((meta.get('manifest') or {}).get('code') or {}).get('commit'),
        'sets': [{'name': s.name, 'first_seed': min(r['seed'] for r in s.runs), 'runs': len(s.runs),
                  'won': sum(r['result'] == 'success' for r in s.runs)} for s in sets],
        'kept': [{**item, 'replay': Path(item['file']).name} for item in kept], 'bomb_metrics': None})
    (out / RECORD).write_text(fr.dump(record), encoding='utf-8')
    del runs

    cards = speed(sets, version)
    (out / 'speed.md').write_text(cards.pop('text'), encoding='utf-8')
    write_json_atomic(out / 'speed.json', cards, indent=1)

    files = sorted(str(path.relative_to(out)) for path in out.rglob('*') if path.is_file())
    manifest = {'version': version, 'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'route': route,
                'measurement': [str(Path(folder).resolve()) for folder in measurement],
                'games': len(replay_of), 'won': won, 'sets': record['sets'],
                'best': {'seed': best['seed'], 'set': best['segment'], 'cheated': best['cheated'],
                         'chain_frames': best['chain_frames'], 'rule': RULE},
                'kept': kept, 'files': [*files, MANIFEST]}
    write_json_atomic(out / MANIFEST, manifest, indent=1)
    return manifest
