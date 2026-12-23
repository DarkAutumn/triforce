"""A training's health as it trains (HealthWatch, Dec 11; docs/lab.md "A training's health as it trains").

    python -m triforce.lab.watch RUN [--follow [--interval 60]] [--json]
    python -m triforce.lab.watch --probe RUN@itN [RUN@itN ...] [--parallel 16] [--episodes N]    (a queue job)

The owner, Dec 11: "Yes to a health check flag every so many iterations. Early is good [...] Should it be a regular
check in case of collapse?"  One check at every saved checkpoint covers both: a room the run never learned and a late
collapse.  ``lab.train`` runs it at each numbered checkpoint from the metrics it logged (no evaluation, no file read
but the resumed run's): a ``HEALTH:`` line in its log, the job's ``health`` for ``triforce job wait`` and ``list``,
and ``health.json``'s ``watch`` beside ``lab.health``'s verdicts.  It never stops the training, but for a run frozen
on the KL rollback (``Watcher.frozen``, asked after every iteration: ``lab.health``'s FROZEN, which ``lab.train``
stops on).  RUN (a run dir or a store run ``FAMILY/RUN``, live or finished, from any checkout) is judged the same way
from its ``metrics.jsonl``; ``--follow`` prints each new checkpoint's line as the run saves it.

**From the training's metrics** (every (family, start room, entry): ``room/<room>/<entry>/...``):

- **NEVER-LEARNED**: from iteration ``NEVER_ITERATIONS`` (300), the room's starts over the last ``NEVER_WINDOW``
  (100) iterations, its room starts and its curriculum starts together (a room its curriculum still brings in is
  learning; one whose tracks fail too is not), at least ``NEVER_EPISODES`` of them, with an upper Wilson bound (z
  ``health.Z``) under ``NEVER_SUCCESS`` (0.05), when no window of its room starts so far (``health.windows``) reached
  ``NEVER_BEST`` (0.10) (one that had is a collapse).  The line names the ending its room starts keep meeting where
  the run logs them (``.../ending/<name>``, since HealthWatch).  ``gen4-wizzrobe/s2``'s 9x10 S (it walked back out
  the door it came in) is flagged at it342, its first checkpoint past 300; every room that learned later reached 0.10
  first (gen4-boss-gleeok/s1's 4x13 W: its tracks won 0.13-0.20 throughout).
- **COLLAPSE**: ``lab.health``'s success rule (its windows, best-so-far lower bound, z 2.5, 0.15 below) by room and
  entry, not by room (the room's entries summed hide one entry's fall).
- ``lab.health``'s own flags (long tails, aimless, after the kill, curriculum tracks, starved families) at the
  checkpoint, its success flags where no entry of the room is flagged; the run's own (``health.RUN_WIDE``: the
  rollback COLLAPSE and FROZEN) first in the line.

A run still training is judged against its planned length (``health.planned_iterations``): its first 30% sets no
level, as the finished run's ``health.json`` will judge it (judged on its rows so far, the early checkpoints of
healthy runs read as collapsed: rooms/s2 at it184, overworld/s2 at it228).

**From a probe** (the lead, Dec 11, for this probe only over the Nov 26 rule of no evaluation while a training runs):
the act mode's collapses never show in training's sampled success (gen4-overworld/s2's ``start``, read 92, 100, 39,
33, 30 over its last checkpoints, trained at 1.00; Gohma's 88 at it720).  ``--probe RUN@itN`` plays a checkpoint in
the project's act mode (``registry.act_mode``) on every seed start state of the run's tasks, the same states and
seed (``PROBE_SEED``) every time, ``probe_episodes`` a state (``PROBE_BUDGET`` episodes a run spread over its states,
``PROBE_MIN`` to ``PROBE_MAX`` each), as its own queue job (never in the trainer's process), files the result with
the run (the store's ``outputs``, kind ``PROBE_KIND``; a run outside the store: ``<run>/probes/``) and judges it:

- **PROBE-COLLAPSE**: a state whose upper Wilson bound (z ``PROBE_Z`` 2.0) is under the best lower bound of the run's
  earlier probes.

Calibrated on the seed-2000 reads of 40 checkpoint sets (gen48's ``target/s1run/reads``, 100 a state, cut to the
probe's counts); the healthy runs' reads flag nothing.  Every ``HEALTH:`` line says when a checkpoint's probe is due
and the command."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from . import health

WATCH_SCHEMA = 1
NEVER_ITERATIONS = 300      # NEVER-LEARNED: judged from this iteration ...
NEVER_WINDOW = 100          # ... over the room's starts of this many iterations
NEVER_EPISODES = 100        # ... holding at least these (room and curriculum starts)
NEVER_SUCCESS = 0.05        # ... flagged with their success's upper bound below this
NEVER_BEST = 0.10           # ... unless a window of its room starts reached this before (then a collapse)
PROBE_SEED = 2000           # every probe of every run: the reads' seed
PROBE_Z = 2.0
PROBE_BUDGET = 1000         # a probe's episodes, spread over the run's seed states ...
PROBE_MIN = 30              # ... at least this many a state ...
PROBE_MAX = 100             # ... at most this many
PROBE_KIND = 'watch-probe'  # the store's kind of a filed probe
PROBES_DIR = 'probes'       # a probe of a run outside the store: <run>/probes/itNNNNNN.json
NEVER, COLLAPSE, LAB, PROBE = 'never-learned', 'collapse', 'lab.health', 'probe-collapse'
SHOWN = 4                   # flags a HEALTH line spells out


def settings() -> dict:
    return {'schema': WATCH_SCHEMA, 'never_iterations': NEVER_ITERATIONS, 'never_window': NEVER_WINDOW,
            'never_episodes': NEVER_EPISODES, 'never_success': NEVER_SUCCESS, 'never_best': NEVER_BEST,
            'z': health.Z, 'probe_seed': PROBE_SEED, 'probe_z': PROBE_Z, 'probe_budget': PROBE_BUDGET,
            'probe_min': PROBE_MIN, 'probe_max': PROBE_MAX}


# ------------------------------------------------------------------------------------------------ the metrics

def _subject(entry: health.Entry) -> health.Subject:
    return health.Subject(entry.family, entry.room, entry.episodes, {'success': entry.successes},
                          {'success': entry.episodes})


def judge_never(entry: health.Entry, track: Optional[health.Track], found: health.Windows, index: int,
                iterations: np.ndarray) -> Optional[dict]:
    """The room entry's NEVER-LEARNED row at ``index`` (the module docstring), None where it is not judged (too early,
    too few starts)."""
    at = int(iterations[index])
    if at < NEVER_ITERATIONS:
        return None
    start = int(np.searchsorted(iterations, at - NEVER_WINDOW, side='right'))
    room = float(entry.episodes[start:index + 1].sum())
    won = float(entry.successes[start:index + 1].sum())
    tracked = float(track.episodes[start:index + 1].sum()) if track is not None else 0.0
    won += float(track.successes[start:index + 1].sum()) if track is not None else 0.0
    total = room + tracked
    if total < NEVER_EPISODES:
        return None
    _, upper = (float(b[0]) for b in health.wilson(np.array([won]), np.array([total])))
    rates = found.value('success')[:index + 1]
    usable = found.episodes[:index + 1] >= health.MIN_EPISODES
    best = float(np.nanmax(rates[usable])) if usable.any() else 0.0
    row = {'kind': NEVER, 'family': entry.family, 'room': entry.room, 'value': round(won / total, 4),
           'bound': round(upper, 4), 'episodes': round(total, 1), 'room_episodes': round(room, 1),
           'curriculum_episodes': round(tracked, 1), 'best': round(best, 4),
           'window': [int(iterations[start]), at], 'flagged': upper < NEVER_SUCCESS and best < NEVER_BEST}
    endings = {name: float(counts[start:index + 1].sum()) for name, counts in entry.endings.items()}
    failed = {name: n for name, n in endings.items() if n > 0 and name not in ('exit-correct', 'success')}
    if room > 0 and failed:
        name = max(failed, key=failed.get)
        row['ending'] = {'name': name, 'share': round(failed[name] / room, 4)}
    return row


def flag_text(entry: dict) -> str:
    """One watch flag as text."""
    where = f"{entry['family']} {entry['room']}".strip()
    if entry['kind'] == NEVER:
        ending = entry.get('ending')
        ends = f"; its room starts end {ending['name']} {ending['share']:.2f}" if ending else ''
        return (f"NEVER-LEARNED {where}: success {entry['value']:.3f} (upper {entry['bound']:.3f}) of "
                f"{entry['episodes']:.0f} starts ({entry['room_episodes']:.0f} room, {entry['curriculum_episodes']:.0f}"
                f" curriculum) it{entry['window'][0]}-{entry['window'][1]}, best window {entry['best']:.2f}{ends}")
    if entry['kind'] == COLLAPSE:
        return f"COLLAPSE {health.flag_text(entry)}"
    if entry['kind'] == PROBE:
        return (f"PROBE-COLLAPSE {where}: {entry['successes']}/{entry['n']} (upper {entry['bound']:.2f}) < best "
                f"{entry['level']:.2f} (it{entry['best_iteration']}: {entry['best_successes']}/{entry['best_n']})")
    return f"lab.health {health.flag_text(entry)}"


def judge_metrics(series: health.Series, checkpoints: Iterable[int], judged: dict,
                  planned: Optional[int] = None) -> dict:
    """Each checkpoint's watch flags from the training's metrics (``judged``: ``health.judge_run``'s verdicts of the
    same checkpoints): {iteration: {'flags', 'never_judged': the room entries NEVER-LEARNED judged, 'lab': the
    ``lab.health`` verdict (True, False, None)}}."""
    iterations = series.iterations
    first = health.burn_in_index(len(iterations), planned)
    tracks = {(t.family, t.room): t for t in series.tracks}
    prepared = [(entry, health.windows(_subject(entry))) for entry in series.entries]
    result = {}
    for checkpoint in sorted(set(int(c) for c in checkpoints)):
        index = int(np.searchsorted(iterations, checkpoint, side='right')) - 1
        flags, never = [], 0
        for entry, found in prepared if index >= 0 else ():
            if not entry.episodes[:index + 1].any():
                continue
            row = judge_never(entry, tracks.get((entry.family, entry.room)), found, index, iterations)
            never += row is not None
            if row is not None and row['flagged']:
                flags.append(row)
            level = health.levels(found, index, first=first)
            for row in health.judge_subject(_subject(entry), found, level, index, iterations) or []:
                if row['flagged']:
                    flags.append({**row, 'kind': COLLAPSE})
        verdict = judged['checkpoints'].get(checkpoint) or {}
        fallen = {(f['family'], f['room'].split('/')[0]) for f in flags if f['kind'] == COLLAPSE}
        lab = [{**row, 'kind': LAB} for row in verdict.get('flags') or []
               if row['metric'] != 'success' or (row['family'], row['room']) not in fallen]
        flags = ([row for row in lab if row['metric'] in health.RUN_WIDE] + flags
                 + [row for row in lab if row['metric'] not in health.RUN_WIDE])
        for row in flags:
            row['text'] = flag_text(row)
        result[checkpoint] = {'flags': flags, 'never_judged': never, 'lab': verdict.get('healthy')}
    return result


# ------------------------------------------------------------------------------------------------ the probe

def run_name(run_dir: Path) -> str:
    """A run's name in the lines: its store identity (``FAMILY/RUN``), else its folder."""
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    if paths.store_exists():
        found = store.run_of_path(run_dir)
        if found is not None:
            return found.identity
    return str(run_dir)


def probe_command(name: str, iteration: int) -> str:
    return f"python -m triforce.lab.watch --probe {name}@it{iteration}"


def run_tasks(run_dir: Path) -> dict:
    """The policy keys a run trained, each with the yaml its manifest records (``run.json``'s ``manifest.task``: a
    ``--task KEY=PATH`` override too), None where it records none."""
    record = json.loads((Path(run_dir) / 'run.json').read_text(encoding='utf-8'))
    tasks = ((record.get('manifest') or {}).get('task') or {}).get('tasks') or {}
    keys = record.get('families') or list(tasks)
    if not keys:
        raise ValueError(f"{run_dir}: run.json names no families")
    return {key: (tasks.get(key) or {}).get('yaml') for key in keys}


def probe_tasks(run_dir: Path, states_dir=None) -> list:
    """(key, task config, its seed start states) of every family the run trained: the yaml it trained on, found from
    this checkout (a path relative to it, or absolute), else the key's task here (``lab.collect.task_yaml``, the
    reads')."""
    from .. import paths                       # pylint: disable=import-outside-toplevel
    from ..specialist import load_specialist   # pylint: disable=import-outside-toplevel
    from .collect import task_yaml              # pylint: disable=import-outside-toplevel
    found = []
    for key, yaml in run_tasks(run_dir).items():
        trained = None if yaml is None else paths.ROOT / yaml
        config = load_specialist(str(trained) if trained is not None and trained.is_file() else task_yaml(key))
        states = sorted(Path(p).stem for p in config.resolve_start_states(None if states_dir is None
                                                                            else str(states_dir)))
        found.append((key, config, states))
    return found


def probe_episodes(states: int) -> int:
    """A probe's episodes a state for a run of ``states`` seed states."""
    return int(min(PROBE_MAX, max(PROBE_MIN, math.ceil(PROBE_BUDGET / max(states, 1)))))


def checkpoint_path(run_dir: Path, iteration: int) -> Path:
    """A probe's checkpoint: the numbered one, else the ended run's own ``ckpt.pt`` at its final iteration."""
    numbered = Path(run_dir) / 'checkpoints' / f'it{iteration:06d}' / 'ckpt.pt'
    if numbered.is_file():
        return numbered
    final = Path(run_dir) / 'ckpt.pt'
    if (Path(run_dir) / 'train_summary.json').is_file() and final.is_file():
        info = json.loads((Path(run_dir) / 'train_summary.json').read_text(encoding='utf-8'))
        if info.get('iterations') == iteration:
            return final
    raise FileNotFoundError(f"{run_dir}: no checkpoint of it{iteration} (checkpoints/it{iteration:06d}/ckpt.pt)")


def play_probe(run_dir: Path, iteration: int, parallel: int = 16, episodes: Optional[int] = None, states_dir=None,
               log: Callable[[str], None] = print) -> dict:
    """Plays a checkpoint's probe (the module docstring): per family and state its episodes, successes and
    endings."""
    from .. import registry                        # pylint: disable=import-outside-toplevel
    from ..evaluate import evaluate_specialist     # pylint: disable=import-outside-toplevel
    checkpoint = checkpoint_path(run_dir, iteration)
    tasks = probe_tasks(run_dir, states_dir)
    each = episodes or probe_episodes(sum(len(states) for _, _, states in tasks))
    began = time.time()
    families = {}
    for key, config, states in tasks:
        log(f"[watch] probe {key} it{iteration}: {len(states)} states x {each}")
        result = evaluate_specialist(config, checkpoint, episodes_per_state=each, parallel=parallel, seed=PROBE_SEED,
                                     states_dir=states_dir)
        found = {}
        for record in result['records']:
            state = found.setdefault(record['start_state'], {'n': 0, 'successes': 0, 'endings': {}})
            state['n'] += 1
            state['successes'] += bool(record['success'])
            if not record['success']:
                state['endings'][record['ending']] = state['endings'].get(record['ending'], 0) + 1
        families[key] = dict(sorted(found.items()))
    return {'schema': WATCH_SCHEMA, 'run': run_name(run_dir), 'iteration': iteration, 'checkpoint': str(checkpoint),
            'checkpoint_sha1': registry.checkpoint_sha1(checkpoint), 'act': registry.act_mode(checkpoint),
            'seed': PROBE_SEED, 'episodes_per_state': each, 'seconds': round(time.time() - began, 1),
            'families': families}


def file_probe(run_dir: Path, result: dict, probes_dir: Optional[Path] = None) -> Path:
    """Files a probe with its run: the store's ``outputs`` (kind ``PROBE_KIND``, this job's folder) for a store run,
    else ``<run>/probes/itNNNNNN.json``; with ``probes_dir`` (``--probes-dir``: a trial that leaves the store alone)
    ``probes_dir/<run>/itNNNNNN.json`` only."""
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    from ..events import write_json_atomic  # pylint: disable=import-outside-toplevel
    name = f"it{result['iteration']:06d}.json"
    stored = store.run_of_path(run_dir) if paths.store_exists() and probes_dir is None else None
    if stored is None:
        path = (_trial_dir(run_dir, probes_dir) if probes_dir is not None else Path(run_dir) / PROBES_DIR) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, result)
        return path
    path = store.job_folder('watch-probe') / PROBE_KIND / stored.family / stored.name / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, result)
    store.file_output(path, PROBE_KIND, run=stored.identity, name=f'{stored.identity}/{name}')
    return path


def _trial_dir(run_dir: Path, probes_dir: Path) -> Path:
    return Path(probes_dir) / run_name(run_dir).strip('/').replace('/', '__')


def probe_results(run_dir: Path, probes_dir: Optional[Path] = None) -> dict:
    """A run's filed probes by iteration (the latest filed of an iteration wins; ``probes_dir``'s over the
    filed)."""
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    files = sorted((Path(run_dir) / PROBES_DIR).glob('it*.json'))
    stored = store.run_of_path(run_dir) if paths.store_exists() else None
    if stored is not None:
        files += [store.root() / row['path'] for row in store.outputs(run=stored.identity, kind=PROBE_KIND)]
    if probes_dir is not None:
        files += sorted(_trial_dir(run_dir, probes_dir).glob('it*.json'))
    found = {}
    for path in files:
        try:
            result = json.loads(Path(path).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        found[int(result['iteration'])] = result
    return dict(sorted(found.items()))


def judge_probes(results: dict) -> dict:
    """Each probe's verdict against the run's earlier probes: {iteration: {'state': 'flagged' | 'healthy' | 'first'
    (nothing earlier to compare), 'flags', 'states', 'episodes_per_state'}}."""
    best: dict = {}             # (family, state) -> (lower bound, iteration, successes, n)
    out = {}
    for iteration, result in sorted(results.items()):
        flags, compared, states = [], 0, 0
        for family, found in result['families'].items():
            for state, counts in found.items():
                states += 1
                n, won = counts['n'], counts['successes']
                if not n:
                    continue
                lower, upper = (float(b[0]) for b in health.wilson(np.array([won]), np.array([n]), PROBE_Z))
                level = best.get((family, state))
                if level is not None:
                    compared += 1
                    if upper < level[0]:
                        flags.append({'kind': PROBE, 'family': family, 'room': state, 'successes': won, 'n': n,
                                      'bound': round(upper, 4), 'level': round(level[0], 4),
                                      'best_iteration': level[1], 'best_successes': level[2], 'best_n': level[3],
                                      'endings': counts.get('endings') or {}})
                if level is None or lower > level[0]:
                    best[(family, state)] = (lower, iteration, won, n)
        for row in flags:
            row['text'] = flag_text(row)
        out[iteration] = {'state': 'flagged' if flags else 'healthy' if compared else 'first', 'flags': flags,
                          'states': states, 'episodes_per_state': result.get('episodes_per_state')}
    return out


# ------------------------------------------------------------------------------------------------ the verdicts

def watch_run(run_dir: Path, series: health.Series, judged: Optional[dict] = None,
              probes_dir: Optional[Path] = None) -> dict:
    """``health.json``'s ``watch`` for a run (``judged``: ``health.judge_run``'s, judged now when None): every
    checkpoint ``judged`` holds, its flags from the metrics and its probe (``probe_results``)."""
    judged = health.judge_run(run_dir, series=series) if judged is None else judged
    metrics = judge_metrics(series, judged['checkpoints'], judged, judged.get('planned'))
    probes = judge_probes(probe_results(run_dir, probes_dir))
    checkpoints = {}
    for iteration, found in metrics.items():
        probe = probes.get(iteration)
        flags = found['flags'] + (probe['flags'] if probe else [])
        state = ('flagged' if flags else 'unjudged' if found['lab'] is None and not found['never_judged']
                 else 'healthy')
        checkpoints[iteration] = {'state': state, 'flags': flags, 'lab': found['lab'],
                                  'never_judged': found['never_judged'], 'probe': probe}
    return {'schema': WATCH_SCHEMA, 'settings': settings(), 'name': run_name(run_dir), 'planned': judged.get('planned'),
            'final': judged['final'], 'numbered': judged['numbered'], 'checkpoints': checkpoints}


def line(watched: dict, iteration: int, due: bool = True) -> str:
    """A checkpoint's ``HEALTH:`` line: its state, its first flags, and its probe (its verdict; without one, with
    ``due``, that it is due and the command, and the last earlier probe's verdict)."""
    found = watched['checkpoints'][iteration]
    name = watched['name']
    text = f"HEALTH: {name} it{iteration}: {found['state'].upper() if found['state'] == 'flagged' else found['state']}"
    if found['flags']:
        text += ': ' + '; '.join(f['text'] for f in found['flags'][:SHOWN])
        if len(found['flags']) > SHOWN:
            text += f"; ... {len(found['flags']) - SHOWN} more"
    else:
        lab = {True: 'healthy', False: 'flagged', None: "no level yet (the run's first 30%)"}[found['lab']]
        never = (f"{found['never_judged']} room entries judged" if found['never_judged']
                 else f"judged from it{NEVER_ITERATIONS}")
        text += f" (lab.health {lab}; never-learned: {never})"
    probe = found['probe']
    if probe is None and due:
        text += f" | probe due: {probe_command(name, iteration)}"
        earlier = [it for it, other in watched['checkpoints'].items() if it < iteration and other['probe']]
        if earlier:
            last = watched['checkpoints'][max(earlier)]['probe']
            text += f" | last probe it{max(earlier)}: {last['state'].upper() if last['flags'] else last['state']}"
            text += f" ({last['flags'][0]['text']})" if last['flags'] else ''
    elif probe is None:
        text += ' | no probe'
    elif probe['state'] != 'flagged':
        text += f" | probe it{iteration}: {probe['state']} ({probe['states']} states x {probe['episodes_per_state']})"
    return text


def report(watched: dict) -> str:
    """Every checkpoint's line (a probe due only at the last numbered one), then each flag past a line's first."""
    lines = []
    last = max(watched['numbered'], default=None)
    for iteration, found in sorted(watched['checkpoints'].items()):
        lines.append(line(watched, iteration, due=iteration == last))
        for flag in found['flags'][SHOWN:]:
            lines.append(f"    {flag['text']}")
    return '\n'.join(lines)


def record(watched: dict, iteration: int) -> dict:
    """The job's ``health`` (``jobs.report_health``): the checkpoint's line and state."""
    found = watched['checkpoints'][iteration]
    return {'run': watched['name'], 'iteration': iteration, 'state': found['state'], 'flags': len(found['flags']),
            'line': line(watched, iteration), 'ts': time.time()}


def keyed(watched: dict) -> dict:
    """JSON keys are strings."""
    return {**watched, 'checkpoints': {str(k): v for k, v in watched['checkpoints'].items()}}


# ------------------------------------------------------------------------------------------------ the training

class Watcher:
    """``lab.train``'s side: the logged metrics as columns (``health.Columns``; a resumed run's file read once),
    and at each saved checkpoint the run judged (``watch_run``), its ``HEALTH:`` line printed, the job's ``health``
    reported and ``health.json`` written with ``watch``.  Whatever fails is printed: the training goes on.  After
    every iteration ``frozen`` says whether the run is stuck on the KL rollback."""

    def __init__(self, run_dir: Path, log: Callable[[str], None] = print):
        self.run_dir = Path(run_dir)
        self.log = log
        self.columns = health.Columns()
        self.told_frozen = False        # the streak running now was judged and its HEALTH: line printed
        metrics = self.run_dir / 'metrics.jsonl'
        try:
            if metrics.is_file():
                self.columns.read(metrics)
        except (OSError, ValueError) as error:
            self.log(f"HEALTH: {self.run_dir}: its metrics.jsonl unread ({type(error).__name__}: {error}); the check "
                     f"starts from this process's iterations")
            self.columns = health.Columns()

    def add(self, iteration: int, metrics: dict):
        self.columns.add(iteration, metrics)

    def checkpoint(self, iteration: int) -> Optional[dict]:
        """The check at a saved checkpoint (the numbered one just written): its line, the job's report and
        ``health.json``; None when it failed (printed)."""
        from ..jobs import report_health  # pylint: disable=import-outside-toplevel
        try:
            series = health.series_of(self.columns)
            judged = health.judge_run(self.run_dir, series=series)
            watched = watch_run(self.run_dir, series, judged)
            iteration = iteration if iteration in watched['checkpoints'] else judged['final']
            self.log(line(watched, iteration))
            report_health(record(watched, iteration))
            health.write_health(self.run_dir, {**judged, 'watch': keyed(watched)})
            return watched
        except Exception as error:  # pylint: disable=broad-except
            self.log(f"HEALTH: {self.run_dir} it{iteration}: not judged ({type(error).__name__}: {error}); the "
                     f"training goes on")
            return None

    def frozen(self, iteration: int, judged: bool = False) -> Optional[str]:
        """``lab.health``'s FROZEN flag as text while the run's last ``health.ROLLBACK_STREAK`` updates or more were
        all rolled back (a resumed run's earlier rows counted), else None.  The iteration a streak gets there the run
        is judged as at a checkpoint (``checkpoint``: its ``HEALTH:`` line, the job's report, ``health.json``),
        unless this iteration's checkpoint just was (``judged``).  The count is the rows' own
        (``health.trailing_rollbacks``): a judgement that fails is printed and the flag still returned."""
        count, first = health.trailing_rollbacks(self.columns)
        if count < health.ROLLBACK_STREAK:
            self.told_frozen = False
            return None
        if not self.told_frozen and not judged:
            self.checkpoint(iteration)
        self.told_frozen = True
        numbered, _ = health.run_checkpoints(self.run_dir)
        return health.flag_text(health.frozen_flag(count, first, iteration, numbered))

    def series(self) -> health.Series:
        return health.series_of(self.columns)


# ------------------------------------------------------------------------------------------------ the command

def resolve(text: str) -> tuple[Path, Optional[int]]:
    """``RUN`` or ``RUN@itN`` (a run dir or a store run): (the run dir, the iteration or None)."""
    from ..store import split_checkpoint  # pylint: disable=import-outside-toplevel
    name, iteration = split_checkpoint(text)
    if iteration == 'latest':
        raise SystemExit(f"{text}: name the checkpoint (@itN)")
    run_dir, _ = health.locate(health.resolve_run(name))
    return run_dir, iteration


def judge_path(run_dir: Path, probes_dir: Optional[Path] = None) -> dict:
    columns = health.Columns()
    columns.read(run_dir / 'metrics.jsonl')
    return watch_run(run_dir, health.series_of(columns), probes_dir=probes_dir)


def follow(run_dir: Path, interval: float, probes_dir: Optional[Path] = None, out=print) -> int:
    """``--follow``: each checkpoint's line as the run saves it (and again when its probe is filed), until the run
    ends."""
    columns = health.Columns()
    shown: dict = {}
    while True:
        ended = (run_dir / 'train_summary.json').is_file()
        columns.read(run_dir / 'metrics.jsonl')
        watched = watch_run(run_dir, health.series_of(columns), probes_dir=probes_dir)
        for iteration, found in sorted(watched['checkpoints'].items()):
            if iteration == watched['final'] and not ended and iteration not in watched['numbered']:
                continue            # the rolling ckpt.pt of a run still training: judged at its numbered ones
            key = (found['state'], len(found['flags']), (found['probe'] or {}).get('state'))
            if shown.get(iteration) != key:
                shown[iteration] = key
                out(line(watched, iteration, due=iteration == max(watched['numbered'], default=None)))
                sys.stdout.flush()
        if ended:
            return 0
        time.sleep(interval)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.lab.watch', description=__doc__.split('\n\n')[0])
    parser.add_argument('run', nargs='*', help="a run dir or a store run FAMILY/RUN (with --probe: RUN@itN)")
    parser.add_argument('--follow', action='store_true', help="print each new checkpoint's line until the run ends")
    parser.add_argument('--interval', type=float, default=60.0, help="--follow: seconds between looks")
    parser.add_argument('--json', action='store_true', help="print the watch's verdicts as JSON")
    parser.add_argument('--probe', action='store_true',
                        help="play each RUN@itN's probe (a queue job), file it with the run and judge it")
    parser.add_argument('--parallel', type=int, default=16, help="--probe: the games played side by side")
    parser.add_argument('--episodes', type=int, help="--probe: episodes a state (default: probe_episodes)")
    parser.add_argument('--states-dir', help="--probe: where the seed states resolve")
    parser.add_argument('--probes-dir', type=Path,
                        help="a trial: --probe writes there (DIR/FAMILY__RUN/itNNNNNN.json) instead of filing with "
                             "the run, and the report reads it beside the filed probes")
    args = parser.parse_args(argv)
    if not args.run:
        parser.error("name a run")
    if args.probe:
        return probe_main(args)
    if len(args.run) != 1:
        parser.error("one run at a time (--probe takes several RUN@itN)")
    run_dir, _ = resolve(args.run[0])
    if args.follow:
        return follow(run_dir, args.interval, args.probes_dir)
    watched = judge_path(run_dir, args.probes_dir)
    print(json.dumps(keyed(watched), indent=1) if args.json else report(watched))
    return 1 if any(f['state'] == 'flagged' for f in watched['checkpoints'].values()) else 0


def probe_main(args) -> int:
    """``--probe``: each RUN@itN played, filed and judged; its line printed and reported to the job (exit 0: a flag
    is the line's and the job's ``health``, not a failed job)."""
    from ..jobs import report_health, require_job  # pylint: disable=import-outside-toplevel
    require_job()
    targets = [resolve(text) for text in args.run]
    for text, (_, iteration) in zip(args.run, targets):
        if iteration is None:
            raise SystemExit(f"{text}: --probe takes RUN@itN")
    for run_dir, iteration in targets:
        result = play_probe(run_dir, iteration, args.parallel, args.episodes, args.states_dir,
                            log=lambda text: print(text, file=sys.stderr, flush=True))
        path = file_probe(run_dir, result, args.probes_dir)
        print(f"[watch] probe it{iteration} ({result['seconds']:.0f} s, {result['episodes_per_state']} a state) "
              f"filed: {path}", file=sys.stderr, flush=True)
    for run_dir in dict.fromkeys(run_dir for run_dir, _ in targets):
        watched = judge_path(run_dir, args.probes_dir)
        for iteration in sorted(it for found_dir, it in targets if found_dir == run_dir):
            found = watched['checkpoints'][iteration]
            print(line(watched, iteration), flush=True)
            for flag in found['flags'][SHOWN:]:
                print(f"    {flag['text']}")
            report_health(record(watched, iteration))
    return 0


if __name__ == '__main__':
    sys.exit(main())
