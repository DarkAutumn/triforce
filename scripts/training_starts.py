#!/usr/bin/env python3
"""What a family's training starts hold, beside what chain runs bring to the same doors (docs/training-preflight.md).

For every start state of a task (a door: room, side, visit) it prints the hearts the reset draws (exactly, from the
task's effective ``ram_randomization`` and the state's heart containers: ``hp``, ``full_hp``, ``chain_hp`` with the
fitted table of that code, and, for a finished run, the share of the door's starts that were curriculum
points, which never draw the table), the bombs a seed start holds (``bombs``/``bombs_share`` over the state's own,
``chain_bombs`` from the table, ``room_bombs``, ``room_bomb_counts``) and the kills ``room_kills`` stages; then, for
each set of chain files, the
hearts, bombs and living monsters Link arrived with at that door, and the hearts a visit lost there. A "look" note
marks a training row whose draw leaves arrivals out (the arrivals' share at 2 hearts or less 15 points above the
draw's, 10%+ of arrivals under the draw's lowest hearts, a different number of heart containers, bombs two or more
from the arrivals' on average where the task may use them: M24), a door that draws
from the fitted table where the table's entries for the door sit far from the arrivals either way (their mean a
heart or more away, or their full-health share 20 points away: the table is a fixed file, made from older chains), or
one that stages kills
where the chains always meet the room full. The notes say where to look; they are not rules: a task may deviate
from the arrivals for a reason it states.

**The start rules (2.0.3.0; the owner, Dec 3)** are rules, and the report says so for the task files of the running
checkout (``tree:``): an **error** is a staged kill without its evidence, a hearts or bombs draw that differs from
the generation's default without a reason (``triforce.starts``), or a harvested folder the task may not draw
(``triforce.arrivals.harvest_problems``); the report then ends with exit status 1. A staged kill with its evidence
and a draw with its reason are printed as notes, and so is what the fitted table says about itself (the old format,
another model than the tasks' ``arrivals_from``, a route or walk changed since the fit).

Read-only. Run it from the checkout whose code trains (its venv: the state loader, the route and the task loader are
that code's), through the queue (it loads every start state once):

    triforce job run --priority 1 --agent A --task T --subtask starts --desc '...' --timeout 20m -- \\
      .venv/bin/python scripts/training_starts.py report --preset 2.0.2.0 \\
      --train new=tree:. --family boss-gleeok@d3first --out target/preflight/gleeok.md

Sources:
- ``--train LABEL=store:NAME/RUN[,NAME/RUN...]``: finished runs; each run's recorded task (``run.json``'s
  ``manifest.task``), its code's start states and fitted table (read from git at the recorded commit), and its
  per-door episode counts (``metrics.jsonl``; for a ``-itNNNNNN`` checkpoint run, its parent's up to that iteration).
- ``--train LABEL=tree:.``: the task files of the running checkout as they would train now (``--family`` keys,
  default every ``specialists/<route>/*.yaml``), its start states and table. No episode counts: the curriculum share
  is unknown, so the hearts are a seed start's draw. Another checkout's path is refused (the task loader is the
  running checkout's): run its own venv there.
- ``--arrivals LABEL=FILE[,FILE...]`` (globs allowed), ``LABEL=preset:VERSION`` or ``LABEL=whole:VERSION`` (a
  landed version's whole games from power on, ``<store>/replays/VERSION/1000/chains/route-po.jsonl``: what real play
  brings, M24): chain jsonl files
  (``eval-batch --chain`` / ``eval-chain`` output); every room a run entered by the route's own exit is an arrival,
  keyed to its door by what the run's own record says and placed on today's route (``triforce.arrivals.RouteMap``:
  chains of an older route are filed where the two routes agree, never by the step number alone; the rest are left
  out and counted by reason). A part that matches no file stops the report.
- ``--preset VERSION``: a version's teachers (``--train``) and its teachers' step-1 chains in the store
  (``--arrivals``), ``preflight_presets.py``.
"""

import argparse
import fnmatch
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from preflight_presets import ROUTE, RUNS as STORE, SHIPS, chain_files
from triforce.arrivals import door_of_step     # a route step's door as a start state's stem names it: '7_1bw'
from triforce.arrivals import RouteMap, run_arrivals

ROOT = Path(__file__).resolve().parent.parent
MIN_CHAIN_SAMPLES = 5                     # crates/env/src/start_states.rs
CHAIN_MEAN_GAP = 1.0                      # hearts: a chain_hp draw this far from the arrivals' mean is a look
CHAIN_FULL_GAP = 0.20                     # and a full-health share this far from theirs
BOMBS_MEAN_GAP = 2.0                      # bombs: a draw this far from the arrivals' mean is a look (M24)


# ------------------------------------------------------------------------------------------------ doors and names

STATE_NAME = re.compile(r'^(?:[a-z][a-z0-9-]*_)?(\d)_([0-9a-f]{2})(n|s|e|w|c|r|cave)(?:_v(\d+))?_(\d+)$')


def door_of_state(name: str):
    """'d3first_7_1bw_0' -> ('7_1bw', level, room, side); None for a name that is not a door's."""
    match = STATE_NAME.match(name)
    if match is None:
        return None
    level, room, side, visit = int(match[1]), int(match[2], 16), match[3], int(match[4] or 1)
    return f"{level}_{room:02x}{side}" + (f"_v{visit}" if visit > 1 else ''), level, room, side


def metrics_room(step: dict) -> str:
    """The door's key in a run's per-room metrics: '7:0x1b/W', '0:0x2f:cave/S', '0:0x0f/cave'."""
    return f"{step['level']}:0x{step['room']:02x}" + (':cave' if step['in_cave'] else '') + f"/{step['entry']}"


def staged_kills(spec: dict, level: int, room: int, entry: str):
    """``room_kills``' range for a start into (level, room) from ``entry`` (a key naming the side first), and the
    share of resets that stage it; None when the door stages nothing."""
    found = None
    for key, rng in (spec.get('room_kills') or {}).items():
        parts = [p.strip() for p in key.strip('()').split(',')]
        if int(parts[0]) != level or int(parts[1], 16) != room:
            continue
        if len(parts) > 2:
            if parts[2].upper() == entry.upper():
                found = rng
                break
        elif found is None:
            found = rng
    if found is None:
        return None
    share = spec.get('room_kills_share')
    return tuple(found), 1.0 if share is None else share


def room_value(table: dict, level: int, room: int, entry: str):
    """A ``room_bombs`` / ``room_bomb_counts`` / ``room_low_hearts`` value for the door (a key naming the side first)."""
    plain = None
    for key, value in (table or {}).items():
        parts = [p.strip() for p in key.strip('()').split(',')]
        if int(parts[0]) != level or int(parts[1], 16) != room:
            continue
        if len(parts) > 2:
            if parts[2].upper() == entry.upper():
                return value
        else:
            plain = value
    return plain


# ------------------------------------------------------------------------------------------------ the draws

def hearts_draw(spec: dict, max_health: int, chain: list, curriculum: float) -> dict:
    """Half hearts -> probability of a reset's health (``start_states::ram_randomization_values``): ``chain_hp`` from
    the door's profile (seed starts only), else ``full_hp`` at full and the rest uniform below, else uniform."""
    total = 2 * max_health
    hp = spec.get('hp')
    if hp is None:
        return {total: 1.0}
    bound = lambda b: 1.0 if b == 'max' else float(b)
    low, high = max(1, round(bound(hp[0]) * total)), max(1, round(bound(hp[1]) * total))

    def plain():
        full = spec.get('full_hp')
        if full is not None and high >= total:
            if low >= total:
                return {total: 1.0}
            out = {h: (1 - full) / (total - low) for h in range(low, total)}
            out[total] = full
            return out
        return {h: 1 / (high - low + 1) for h in range(low, high + 1)}

    base = plain()
    p = spec.get('chain_hp') or 0.0
    seed = dict(base)
    if p and chain and len(chain) >= MIN_CHAIN_SAMPLES:
        seed = {h: (1 - p) * v for h, v in base.items()}
        for sample in chain:
            h = min(max(1, round(2 * sample)), total)
            seed[h] = seed.get(h, 0.0) + p / len(chain)
    out = defaultdict(float)
    for h, v in seed.items():
        out[h] += (1 - curriculum) * v
    for h, v in base.items():
        out[h] += curriculum * v
    return dict(out)


def bombs_draw(spec: dict, own: int, level: int, room: int, entry: str, table: list = None) -> dict:
    """Bombs -> probability at a seed start: ``room_bomb_counts`` (one of the counts), else ``room_bombs`` (its range,
    a ``room_bombs_share`` of resets) over the fitted table's bombs at the door (``table``, a ``chain_bombs`` share of
    resets) over the ``bombs`` draw (a ``bombs_share`` of resets) over the state's own."""
    counts = room_value(spec.get('room_bomb_counts'), level, room, entry)
    if counts:
        return {c: 1 / len(counts) for c in counts}
    out = defaultdict(float)
    rng, share = spec.get('bombs'), spec.get('bombs_share')
    share = 1.0 if share is None else share
    if rng:
        for b in range(rng[0], rng[1] + 1):
            out[b] += share / (rng[1] - rng[0] + 1)
        out[own] += 1 - share
    else:
        out[own] += 1.0
    fitted = spec.get('chain_bombs') or 0.0
    if fitted and table and len(table) >= MIN_CHAIN_SAMPLES:
        out = defaultdict(float, {b: (1 - fitted) * v for b, v in out.items()})
        for b in table:
            out[b] += fitted / len(table)
    room_rng = room_value(spec.get('room_bombs'), level, room, entry)
    if room_rng:
        rs = spec.get('room_bombs_share')
        rs = 1.0 if rs is None else rs
        out = defaultdict(float, {b: (1 - rs) * v for b, v in out.items()})
        for b in range(room_rng[0], room_rng[1] + 1):
            out[b] += rs / (room_rng[1] - room_rng[0] + 1)
    return dict(out)


def low_hearts_draw(dist: dict, bombs: dict, low: dict, seed: float) -> tuple:
    """(half hearts -> probability, bombs -> probability) with a room's ``room_low_hearts`` entry over ``dist`` and
    ``bombs`` (``start_states::apply_low_hearts``): its ``share`` of the seed resets (``seed``: the seed starts' share
    of the door's resets) at its hearts (half-heart steps, each as likely) and its bombs, together."""
    p = low['share'] * seed
    lo, hi = round(2 * low['hearts'][0]), round(2 * low['hearts'][1])
    hearts = defaultdict(float, {h: (1 - p) * v for h, v in dist.items()})
    for h in range(lo, hi + 1):
        hearts[h] += p / (hi - lo + 1)
    bag = defaultdict(float, {b: (1 - p) * v for b, v in bombs.items()})
    bag[low['bombs']] += p
    return dict(hearts), dict(bag)


# ------------------------------------------------------------------------------------------------ sources

def git(*args) -> str:
    return subprocess.run(['git', '-C', str(ROOT), *args], check=True, capture_output=True, text=True).stdout


class Code:
    """A commit's (or a checkout's) start states and fitted table (``triforce/chain_hp.<route>.json``)."""

    def __init__(self, commit=None, tree=None, cache=None):
        self.commit, self.tree, self.cache = commit, tree, cache
        if tree is not None:
            self.names = sorted(p.stem for p in (Path(tree) / 'triforce/states').glob('*.state'))
            path = Path(tree) / f'triforce/chain_hp.{ROUTE}.json'
            self.profile = json.loads(path.read_text()) if path.is_file() else {}
        else:
            listing = git('ls-tree', '--name-only', commit, 'triforce/states/').split()
            self.names = sorted(Path(p).stem for p in listing if p.endswith('.state'))
            try:
                self.profile = json.loads(git('show', f'{commit}:triforce/chain_hp.{ROUTE}.json'))
            except subprocess.CalledProcessError:
                self.profile = {}
        self.loaded = {}

    def table(self, door: str, room_key: str, named: str = None) -> tuple:
        """(hearts, bombs) the fitted table holds for a start at ``door``: the door's own arrivals in a table keyed
        by door (2.0.3.0, ``triforce.chain_hp --model``), else the room's hearts in one of the old format, which holds
        no bombs (None); (None, None) for a door or room it lacks, and for a task that names the model its arrivals
        come from (``named``, its ``arrivals_from``) unless the table is keyed by door and fitted from that model
        (before the refit such a task draws nothing from the table: ``env::config::GameData::arrivals``)."""
        if 'doors' in self.profile:
            if named is not None and (self.profile.get('provenance') or {}).get('model') != named:
                return None, None
            entry = self.profile['doors'].get(door)
            return (entry['hearts'], entry['bombs']) if entry else (None, None)
        return (None, None) if named is not None else (self.profile.get(room_key), None)

    def resolve(self, patterns) -> list:
        """The route's states a task's ``start_states`` globs name (``config::resolve_start_states``)."""
        prefix = f'{ROUTE}_'
        out = set()
        for pattern in patterns:
            name = pattern if pattern.startswith(prefix) else prefix + pattern
            out.update(n for n in self.names if fnmatch.fnmatchcase(n, name))
        return sorted(out)

    def state(self, game, name: str):
        """(heart containers, bombs) of a start state file as saved."""
        if name not in self.loaded:
            if self.tree is not None:
                path = Path(self.tree) / 'triforce/states' / f'{name}.state'
            else:
                path = Path(self.cache) / self.commit[:12] / f'{name}.state'
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    data = subprocess.run(['git', '-C', str(ROOT), 'show', f'{self.commit}:triforce/states/{name}.state'],
                                          check=True, capture_output=True).stdout
                    path.write_bytes(data)
            s = game.load(str(path), randomize_rng=False, fresh_room=False)
            self.loaded[name] = (s.max_health, s.bombs)
        return self.loaded[name]


def store_tasks(spec: str, cache):
    """(key, effective task, Code, per-door episode counts or None, source name) of every task of the runs named."""
    codes = {}
    for ref in spec.split(','):
        run = STORE / ref
        record = json.loads((run / 'run.json').read_text())
        manifest = record['manifest']
        commit = manifest['code']['commit']
        code = codes.setdefault(commit, Code(commit=commit, cache=cache))
        # A numbered checkpoint made a run (`NAME/RUN-itNNNNNN`) trained in its parent, up to its iteration.
        checkpoint = record.get('checkpoint') or {}
        metrics = STORE / checkpoint['parent'] / 'metrics.jsonl' if checkpoint else run / 'metrics.jsonl'
        counts = run_counts(metrics, checkpoint.get('iteration'))
        for key, task in manifest['task']['tasks'].items():
            yield key, task['effective'], code, counts.get(key, {}), ref


def run_counts(path: Path, upto=None) -> dict:
    """key -> metrics door -> [episodes, curriculum episodes] over the run (to iteration ``upto`` when given)."""
    out = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    pattern = re.compile(r'^family/(.+?)/room/(.+)/(episodes|curriculum_episodes)$')
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            if upto is not None and row.get('iteration', 0) > upto:
                break
            for k, v in row.items():
                m = pattern.match(k)
                if m and v is not None:
                    out[m[1]][m[2]][0 if m[3] == 'episodes' else 1] += v
    return out


def running_checkout() -> Path:
    """The checkout whose ``triforce`` package this process imports (its venv's editable install)."""
    import triforce   # pylint: disable=import-outside-toplevel
    return Path(triforce.__file__).resolve().parent.parent


def tree_tasks(path: str, families, data: dict):
    """The checkout's tasks as they would train now, from the snapshots ``data`` names (``--data``) (``lab.collect``: the route part's yaml, the route's states), and
    its room teachers' (``triforce/groups.yaml``'s room members: the group's task file), each cut by ``room_task`` as
    ``lab.train --group`` cuts it (a room member to its room, a family member without the rooms other teachers hold)."""
    if Path(path).resolve() != running_checkout():
        raise SystemExit(f"tree:{path}: this process loads tasks with {running_checkout()}'s code; run that "
                         f"checkout's own venv from inside it (tree:.)")
    from triforce import registry                            # pylint: disable=import-outside-toplevel
    from triforce.lab import groups                          # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import room_task, route_only, task_yaml, with_data   # pylint: disable=import-outside-toplevel
    from triforce.paths import ROOT                          # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist          # pylint: disable=import-outside-toplevel
    rooms = {key: str(ROOT / group.tasks[key]) if key in group.tasks else task_yaml(key)
             for group in groups.load().values() for key in group.members if groups.member_room(key)}
    beside = {key: list(group.rooms_elsewhere) for group in groups.load().values() for key in group.members}
    if not families:
        families = [f'{p.stem}@{ROUTE}' for p in sorted((Path(path) / 'specialists' / ROUTE).glob('*.yaml'))
                    if not p.stem.startswith('_')] + list(rooms)
    code = Code(tree=path)
    for key in map(registry.canonical_policy, families):
        config = with_data(load_specialist(rooms.get(key) or task_yaml(key)), data)
        config = route_only(config.replace(curriculum={'enabled': False}), ROUTE)
        config = room_task(config, key, [key, *beside.get(key, ())])
        yield key, config.to_dict(), code, None, f'tree:{path}'


def arrivals(files) -> tuple:
    """door -> list of arrival records, each run's arrivals keyed by its own record (``run_arrivals``) and placed on
    today's route (``RouteMap``); plus the rooms left out, by reason."""
    found, left_out = [], Counter()
    for path in files:
        with open(path) as file:
            for line in file:
                if line.strip():
                    runs, dropped = run_arrivals(json.loads(line)['rooms'])
                    found += runs
                    left_out.update(dropped)
    mapping = RouteMap(ROUTE, found)
    doors = defaultdict(list)
    for arrival in found:
        door, why = mapping.place(arrival)
        if why:
            left_out[why] += 1
        else:
            doors[door].append(arrival['record'])
    return doors, left_out


# ------------------------------------------------------------------------------------------------ the report

def share(dist: dict, test) -> float:
    return sum(v for k, v in dist.items() if test(k))


def pct(x) -> str:
    return '–' if x is None else f'{100 * x:.0f}%'


def train_row(dist: dict, bombs: dict, max_health: int) -> dict:
    """The columns of a draw (half hearts -> p)."""
    total = 2 * max_health
    return {'max': max_health, 'le1': share(dist, lambda h: h <= 2), 'le2': share(dist, lambda h: h <= 4),
            'half': share(dist, lambda h: h <= total / 2), 'full': share(dist, lambda h: h >= total),
            'mean': sum(h * v for h, v in dist.items()) / 2, 'min': min(h for h, v in dist.items() if v > 0) / 2,
            'b0': share(bombs, lambda b: b == 0), 'bmean': sum(b * v for b, v in bombs.items())}


def arrival_row(visits: list) -> dict:
    hearts = [v['health_in'] for v in visits]
    maxes = Counter(v['max_health'] for v in visits)
    n = len(hearts)
    alive = [v['goal_alive_in'] for v in visits if v.get('goal_alive_in') is not None]
    return {'n': n, 'max': maxes.most_common(1)[0][0], 'le1': sum(h <= 1 for h in hearts) / n,
            'le2': sum(h <= 2 for h in hearts) / n,
            'half': sum(h <= v['max_health'] / 2 for h, v in zip(hearts, visits)) / n,
            'full': sum(h >= v['max_health'] for h, v in zip(hearts, visits)) / n, 'mean': statistics.mean(hearts),
            'hearts': hearts, 'b0': sum(v['bombs_in'] == 0 for v in visits) / n,
            'bmean': statistics.mean(v['bombs_in'] for v in visits), 'alive': alive,
            'lost': statistics.mean(max(0.0, v['health_in'] - v['health_out']) for v in visits)}


def looks(train: dict, arrived: dict, label: str, staged, chain, bag: bool = True) -> list:
    """Where the training draw leaves out what the chains of ``label`` bring (see the module docstring); ``chain``:
    (the share of this door's resets drawn from the fitted table, the table's hearts at the door clamped to
    the containers) or None when it draws none; ``bag``: the task may use bombs (not ``items.bombs: never``), so the
    bombs a start holds matter."""
    if arrived['n'] < 20:
        return []
    out = []
    if arrived['max'] != train['max']:
        out.append(f"{label}: arrives with {arrived['max']} containers, the state holds {train['max']}")
    if arrived['le2'] - train['le2'] >= 0.15:
        out.append(f"{label}: {pct(arrived['le2'])} arrive at ≤2♥, the draw {pct(train['le2'])}")
    below = sum(h < train['min'] for h in arrived['hearts']) / arrived['n']
    if below >= 0.10:
        out.append(f"{label}: {pct(below)} arrive under the draw's lowest {train['min']:g}♥")
    if chain:
        share_, samples = chain
        mean = statistics.mean(samples)
        full = sum(s >= train['max'] for s in samples) / len(samples)
        if abs(mean - arrived['mean']) >= CHAIN_MEAN_GAP or abs(full - arrived['full']) >= CHAIN_FULL_GAP:
            out.append(f"{label}: {pct(share_)} of resets from the chain_hp table, whose {len(samples)} entries "
                       f"here average {mean:.1f}♥ ({pct(full)} full); arrivals {arrived['mean']:.1f}♥ "
                       f"({pct(arrived['full'])} full)")
    if staged and arrived['alive']:
        most = max(arrived['alive'])
        full = sum(a == most for a in arrived['alive']) / len(arrived['alive'])
        if most > 0 and full >= 0.9:
            out.append(f"{label}: stages kills, but {pct(full)} of arrivals meet all {most} alive")
    if bag and abs(arrived['bmean'] - train['bmean']) >= BOMBS_MEAN_GAP:
        out.append(f"{label}: arrives with {arrived['bmean']:.1f} bombs on average ({pct(arrived['b0'])} with none), "
                   f"the draw {train['bmean']:.1f} ({pct(train['b0'])})")
    return out


def draws_table(effective: dict) -> bool:
    spec = effective.get('ram_randomization') or {}
    return bool(spec.get('chain_hp') or spec.get('chain_bombs'))


def table_notes_of(code: Code, effective: dict) -> list:
    """What the checkout's fitted table says about itself for a task that draws from it
    (``triforce.chain_hp.table_problems``: the old format, another model than the task names, a route or walk changed
    since the fit)."""
    from triforce.chain_hp import table_problems     # pylint: disable=import-outside-toplevel
    return table_problems(code.profile, effective.get('arrivals_from'), ROUTE)


def start_rules(key: str, effective: dict) -> tuple:
    """(errors, notes) of the 2.0.3.0 start rules for the task ``key`` of the running checkout as it loads now
    (``effective``: its resolved config): its staged kills, the draws that differ from its generation's, the store
    snapshot it names (an error when the store lacks it) and the harvested folder it draws. A key without a
    generation block (no ``specialists/<route>/_generation.yaml``) is held to the staged-kill and harvest rules only."""
    from triforce import starts                                  # pylint: disable=import-outside-toplevel
    from triforce.arrivals import harvest_model, harvest_problems, read_manifest   # pylint: disable=import-outside-toplevel
    from triforce.inputs import named_snapshot_missing           # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import task_yaml                   # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist              # pylint: disable=import-outside-toplevel
    errors, notes = [], []
    missing = named_snapshot_missing(key, effective.get('harvested_snapshot'))
    if missing is not None:
        errors.append(f"- {missing}")
    for entry in starts.staged(effective):
        what = f"{key}: stages {entry['range'][0]}-{entry['range'][1]} kills at `{entry['room']}`"
        if entry['evidence']:
            notes.append(f"- {what}; evidence: {entry['evidence']}")
        else:
            errors.append(f"- {what} without `room_kills_evidence` (staged kills are off by default; an entry names "
                          f"the run or job in which a from-scratch teacher failed the room without it)")
    route = key.partition('[')[0].partition('@')[2]        # a room slot's key (family@route[ROOM]): its route
    if route and starts.generation_file(route).is_file():
        defaults = starts.generation_defaults(route)
        for override in starts.draw_overrides(effective, defaults):
            what = (f"{key}: draws `{override['setting']}: {json.dumps(override['value'])}`, the generation "
                    f"`{json.dumps(override['default'])}`")
            if override['reason']:
                notes.append(f"- {what}; reason: {override['reason']}")
            else:
                errors.append(f"- {what}, and gives no reason (`ram_randomization.reasons.{override['setting']}`)")
        for setting in starts.idle_reasons(effective, defaults):
            notes.append(f"- {key}: gives a reason for `{setting}`, which it draws as the generation does: remove it")
        # A warning, not an error: a task that sets a share of 1.0 itself (the generation's is 0.5: the owner, Dec 4,
        # question 28) has a reason for it, which the rule above already asks for.
        for hidden in starts.hidden_overrides(effective, defaults):
            notes.append(f"- {key}: **`{hidden['setting']}: {json.dumps(hidden['value'])}` is hidden by "
                         f"`{hidden['share']}: 1.0`**: once the table is fitted it is drawn only at doors with fewer "
                         f"than {MIN_CHAIN_SAMPLES} arrivals, so its reason ({hidden['reason'] or 'none given'}) no "
                         f"longer describes the task's starts")
    if (effective.get('harvested_fraction') or 0) > 0 and missing is None:
        task = load_specialist(task_yaml(key)).replace(harvested_snapshot=effective.get('harvested_snapshot'))
        folder = Path(task.harvested_dir()).parent
        problems = harvest_problems(folder, harvest_model(effective), effective.get('state_routes'))
        errors += [f"- {key}: harvested_fraction {effective['harvested_fraction']}: {problem}" for problem in problems]
        manifest = read_manifest(folder)
        if not problems:
            notes.append(f"- {key}: {effective['harvested_fraction']:.0%} of resets from {folder}"
                         + (f" (arrivals of {manifest.get('model')}, {manifest.get('states')} states)" if manifest
                            else " (no harvest.json: what made it is not recorded)"))
    return errors, notes


def build(args) -> tuple:
    """(the report's markdown, the start-rule errors of the running checkout's task files)."""
    from triforce.lab.collect import data_options            # pylint: disable=import-outside-toplevel
    from triforce._native import Game, route_steps   # pylint: disable=import-outside-toplevel
    steps = {s['index']: s for s in route_steps(ROUTE)}
    by_door = {door_of_step(s): s for s in steps.values()}
    game = Game(seed=0)
    cache = Path(args.cache)
    train, arrive = [], []
    for preset in args.preset:
        train.append((preset, f"store:{','.join(SHIPS[preset])}"))
        arrive.append((preset, f'preset:{preset}'))
    train += [tuple(t.split('=', 1)) for t in args.train]
    arrive += [tuple(a.split('=', 1)) for a in args.arrivals]

    arrived = {}
    lines = []
    for label, spec in arrive:
        files = chain_files(spec)
        doors, left_out = arrivals(files)
        if not doors:
            raise SystemExit(f"arrivals {label}: {len(files)} chain files hold no arrival on the route's steps "
                             f"({dict(left_out)})")
        arrived[label] = doors
        lines.append(f"- arrivals `{label}`: {len(files)} chain files, {sum(map(len, doors.values()))} arrivals at "
                     f"{len(doors)} doors" + ("; left out: " + ', '.join(f"{n} {why}" for why, n in
                                                                      sorted(left_out.items()))
                                              if left_out else ''))

    families = defaultdict(list)       # key -> [(label, effective, code, counts, source)]
    for label, spec in train:
        kind, _, rest = spec.partition(':')
        source = store_tasks(rest, cache) if kind == 'store' else tree_tasks(rest, args.family, data_options(args.data))
        for key, effective, code, counts, name in source:
            if args.family and key not in args.family:
                continue
            families[key].append((label, effective, code, counts, name))

    shown_args = [a for i, a in enumerate(sys.argv[1:]) if a != '--out' and (i == 0 or sys.argv[i] != '--out')]
    head = ['# Training starts against chain arrivals', '',
            f"`{' '.join(['scripts/training_starts.py'] + shown_args)}`", ''] + lines + ['']
    out, flagged, compared, uncompared = [], [], 0, []
    ruled = []                         # (key, effective, code) of the running checkout's task files
    head.append("Hearts: the share of starts (training) or arrivals (chains) at 1 heart or less, 2 or less, half the "
                "containers or less, full, and the mean. Training rows are the reset's draw at that door (seed and "
                "curriculum starts mixed by the run's own counts; a `tree:` source: a seed start's draw). ♥ lost: "
                "the hearts a chain visit lost there (mean). Bombs: the share at 0 and the mean (training: a seed "
                "start's; the table's where the task draws `chain_bombs`). Kills: `room_kills` staged (range, share "
                "of the door's resets: seed starts only, so the "
                "task's share times the seed share); chains: the living monsters on the first decision (median, "
                "min-max). Starts: the share of the family's episodes that started at the door (curriculum share in "
                "brackets).")
    head.append('')
    for key in sorted(families):
        entries = families[key]
        out.append(f'## {key}')
        out.append('')
        for label, effective, code, counts, name in entries:
            rr = effective.get('ram_randomization') or {}
            shown = {k: rr[k] for k in ('hp', 'full_hp', 'chain_hp', 'chain_bombs', 'bombs', 'bombs_share',
                                        'room_kills', 'room_kills_share', 'room_bombs', 'room_bomb_counts')
                     if rr.get(k) not in (None, {}, [])}
            items = (effective.get('items') or {}).get('bombs')
            out.append(f"- `{label}` {name} ({'commit ' + code.commit[:8] if code.commit else 'checkout'}): "
                       f"`{json.dumps(shown)}`" + (f", items.bombs `{items}`" if items else '')
                       + (f", harvested_fraction {effective.get('harvested_fraction')}"
                          if effective.get('harvested_fraction') else '')
                       + (f", arrivals_from `{effective.get('arrivals_from')}`"
                          if effective.get('arrivals_from') else '')
                       + (f", harvested_from `{effective.get('harvested_from')}`"
                          if effective.get('harvested_from') else ''))
            if name.startswith('tree:'):
                ruled.append((key, effective, code))
        out.append('')
        out.append('| door | source | starts / n | ♥max | ≤1♥ | ≤2♥ | ≤½ | full | mean♥ | ♥ lost | 0 bombs | bombs | '
                   'kills | look |')
        out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
        doors = {}
        for label, effective, code, counts, name in entries:
            for state in code.resolve(effective.get('start_states') or []):
                parsed = door_of_state(state)
                if parsed is not None:
                    doors.setdefault(parsed[0], []).append((label, effective, code, counts, state))
        for door in sorted(doors, key=lambda d: (by_door[d]['index'] if d in by_door else 999, d)):
            step = by_door.get(door)
            first = True
            rows = []
            for label, effective, code, counts, state in doors[door]:
                if any(r[0] == label for r in rows):
                    continue                 # one row a door a source (its _0/_1/_2 chains draw alike)
                rows.append((label, effective, code, counts, state))
            for label, effective, code, counts, state in rows:
                rr = effective.get('ram_randomization') or {}
                max_health, own_bombs = code.state(game, state)
                level, room = int(door.split('_')[0]), int(door.split('_')[1][:2], 16)
                entry = step['entry'] if step else ''
                room_key = f"{level}:0x{room:02x}" + (':cave' if step and step['in_cave'] else '')
                starts, curriculum = '–', 0.0
                if counts is not None and step is not None:
                    total = sum(c[0] for c in counts.values()) or 1
                    episodes, curr = counts.get(metrics_room(step), (0.0, 0.0))
                    curriculum = curr / episodes if episodes else 0.0
                    starts = f"{pct(episodes / total)} ({pct(curriculum)})"
                profile, table_bombs = code.table(door, room_key, effective.get('arrivals_from'))
                dist = hearts_draw(rr, max_health, profile, curriculum)
                chain = (((rr.get('chain_hp') or 0.0) * (1 - curriculum), [min(s, max_health) for s in profile])
                         if rr.get('chain_hp') and profile and len(profile) >= MIN_CHAIN_SAMPLES and rr.get('hp')
                         else None)
                bombs = bombs_draw(rr, own_bombs, level, room, entry, table_bombs)
                low = room_value(rr.get('room_low_hearts'), level, room, entry)
                if low:
                    dist, bombs = low_hearts_draw(dist, bombs, low, 1 - curriculum)
                t = train_row(dist, bombs, max_health)
                staged = staged_kills(rr, level, room, entry) if level else None
                kills = (f"{staged[0][0]}-{staged[0][1]} in {pct(staged[1] * (1 - curriculum))}" if staged else '')
                bag = (effective.get('items') or {}).get('bombs') != 'never'
                notes = []
                # A version's draw against its own team's arrivals; a source with no chains of its label (a
                # checkout about to train) against every set.
                against = [label] if label in arrived else list(arrived)
                if any(door in arrived[alabel] for alabel in against):
                    compared += 1
                else:
                    uncompared.append(f"{key} `{door}`")
                for alabel in against:
                    if door in arrived[alabel]:
                        notes += looks(t, arrival_row(arrived[alabel][door]), alabel, staged, chain, bag)
                if notes:
                    flagged.append(f"- {key} `{door}`, train `{label}`: " + '; '.join(notes))
                out.append(f"| {door if first else ''} | train `{label}` | {starts} | {t['max']} | {pct(t['le1'])} | "
                           f"{pct(t['le2'])} | {pct(t['half'])} | {pct(t['full'])} | {t['mean']:.1f} | | {pct(t['b0'])} | "
                           f"{t['bmean']:.1f} | {kills} | {'; '.join(notes)} |")
                first = False
            for alabel, doors_arrived in arrived.items():
                if door not in doors_arrived:
                    continue
                a = arrival_row(doors_arrived[door])
                alive = (f"alive {statistics.median(a['alive']):g} ({min(a['alive'])}-{max(a['alive'])})"
                         if a['alive'] else '')
                out.append(f"| | chains `{alabel}` | {a['n']} | {a['max']} | {pct(a['le1'])} | {pct(a['le2'])} | "
                           f"{pct(a['half'])} | {pct(a['full'])} | {a['mean']:.1f} | {a['lost']:.2f} | {pct(a['b0'])} | "
                           f"{a['bmean']:.1f} | "
                           f"{alive} | |")
        out.append('')
    look = ['## Look here', '', f"Every training row whose draw leaves arrivals out (the module docstring's rule), of "
            f"{compared} rows compared with arrivals at their door. A place to ask whether the difference was meant, "
            "not a verdict.", ''] + (flagged or ['Nothing among the rows compared.']) + ['']
    if uncompared:
        look += [f"No chain arrived at {len(uncompared)} training rows' doors, so nothing was compared there: "
                 + ', '.join(uncompared) + '.', '']
    errors, rules = [], []
    if ruled:
        table_notes = sorted({f"- the fitted table `triforce/chain_hp.{ROUTE}.json`: {problem}"
                              for key, effective, code in ruled if draws_table(effective)
                              for problem in table_notes_of(code, effective)})
        notes = list(table_notes)
        for key, effective, _ in ruled:
            task_errors, task_notes = start_rules(key, effective)
            errors += task_errors
            notes += task_notes
        rules = ['## Start rules', '', "The owner's rules of Dec 3 for the task files of this checkout (`tree:`): "
                 "staged kills only with their evidence, a hearts or bombs draw that differs from the generation's "
                 "(`_generation.yaml`) only with its reason, harvested states only of the model the task names. "
                 "**Errors are not questions**: fix the task file, or write the evidence or the reason.", '',
                 f'**Errors ({len(errors)})**', ''] + (errors or ['None.']) + ['', '**Notes**', ''] \
            + (notes or ['None.']) + ['']
    return '\n'.join(head + look + rules + out) + '\n', errors


def report(args) -> str:
    """The report's markdown (``build``'s)."""
    return build(args)[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    rep = sub.add_parser('report', help="the table, every family of the sources")
    rep.add_argument('--preset', action='append', default=[], choices=sorted(SHIPS))
    rep.add_argument('--train', action='append', default=[], metavar='LABEL=store:RUN,...|tree:PATH')
    rep.add_argument('--data', action='append', default=[], metavar='KIND=NAME',
                     help="read a tree's tasks from this store snapshot, as the launch will (lab.train --data)")
    rep.add_argument('--arrivals', action='append', default=[],
                     metavar='LABEL=FILE,...|LABEL=preset:VERSION|LABEL=whole:VERSION')
    rep.add_argument('--family', nargs='*', default=[], metavar='KEY', help="only these policy keys")
    rep.add_argument('--cache', default=str(Path(tempfile.gettempdir()) / 'training-starts'),
                     help="where a commit's start states are written out of git (default: the temp dir)")
    rep.add_argument('--out', default=None, help="write the markdown here (default: stdout)")
    args = parser.parse_args(argv)
    text, errors = build(args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding='utf-8')
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    if errors:
        print(f"training_starts: {len(errors)} start-rule errors (the report's \"Start rules\")", file=sys.stderr)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
