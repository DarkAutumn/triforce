"""What a network was never trained on, found from the network itself, and neutralised where a run asks for it, so that a
training started from it (or a play of it) on other rooms with other items begins as its parent plays.

A network's weights are drawn at random. A weight behind an input that no training row ever lit stays as drawn: the
first time the input is lit, it pushes the network at random. Measured on 2.0.6.0's network
(``~/zelda/research/wand-action``): the ``rod`` and ``book`` columns, on 40% and 31% of the 100% route's doors, change
the best action at 15% of the doors both are lit at; and the codes of 74 of its rooms were never trained.

**How an untrained weight is known** (never a list of names, nor a guess at what a task shows). A network's history is
its run and the runs it was loaded from, one after another (:func:`checkpoints`). A weight is untrained only where every
one of them says so:

- **Against the run before it.** Adam without weight decay leaves a weight whose gradient was always 0 exactly where it
  was: a column or a code (``Network.codes``: a room's, a monster's or an item's vector) equal to the parent's bit for
  bit was not trained in the run, one that differs was. This settles every run but the first.
- **By the optimizer's record,** for the first run: ``exp_avg_sq`` is 0 where no gradient ever came. It also fades to 0
  over some 100,000 updates without the input, so a run longer than :data:`RECORD_SPAN` allows proves nothing by it.
- **By the rows themselves,** for the first run too: a distilled student is saved without its optimizer, but its
  checkpoint names the rows it learned from (``distill.cache``). They settle the codes.
- **By a column's length.** The layers that read the observation start with columns of one length
  (``model.layer_init``: orthogonal, so in a layer no wider than tall each is the square root of 2 long), and training
  moves it. It holds for the whole history and settles the columns where the first run left no record.

Where one run settles nothing (its file or its rows are gone, its record is too long) no code is judged: an untrained
room left random is better than a trained one overwritten. What may be untrained is then named (``unknown``), and so is
what each run was judged by, or what is missing (the report's ``runs``). What a run neutralised as it began is kept in
its checkpoint (``lab.repaired``) and in ``run.json``, and is never judged again.

**What is done** (:func:`repair`, on a copy): an untrained column becomes 0, in every layer that reads it: the input
says nothing until training gives it a meaning (a zero weight learns as any other). An untrained room's code becomes the
average of the trained codes of the rooms its family plays; any other untrained code the average of all trained ones.
On an observation that holds none of them the network computes exactly what it did.

``lab.train --load`` does it for a run whose tasks offer the magic wand (a 100% run) or that asks for it
(``--repair-untrained``). For any other it says what it found and changes nothing. ``python -m triforce.repair CKPT
--plays ROUTE [--out FILE]`` prints what a network would meet untrained in a route's tasks (the preflight's look,
docs/training-preflight.md) and writes the repaired checkpoint; ``--wand SHARE`` makes it a 100% network, which alone
plays tasks that offer the magic wand (docs/wand-action.md): how the first games of the 100% route are played, before
anything trained for it."""

import argparse
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

from . import nets, registry
from .paths import SPECIALISTS_DIR
from .specialist import load_specialist

START_LENGTH = math.sqrt(2)     # ``model.layer_init``'s default ``std``
# float32: drawn or untouched, a column is within 4e-7 (2.0.6.0's network: 2e-7, and its nearest trained one 1e-4 off).
LENGTH_TOLERANCE = 1e-6
ROWS_AT_ONCE = 1 << 20
# The updates, in the record's own time constants (1 / (1 - beta2), 1,000 updates), over which no trace of a gradient can
# fade to 0: e^-40 is 4e-18, and a gradient of 1e-8 leaves 1e-19, 26 orders above float32's smallest number.
RECORD_SPAN = 40


class RepairError(ValueError):
    """The network can't be judged; the message says why."""


@dataclass
class Seen:
    """What some tasks show a network: the columns their start states light by observation key, the ids by key (every
    room of the tasks among them), and the rooms' ids by family."""
    columns: dict[str, set[int]] = field(default_factory=dict)
    ids: dict[str, set[int]] = field(default_factory=dict)
    rooms: dict[str, set[int]] = field(default_factory=dict)


@dataclass
class Untrained:
    """What no training of a network ever touched: the columns by observation key, the ids by the table's key, and the
    columns and ids that may be but can't be judged."""
    columns: dict[str, list[int]]
    codes: dict[str, list[int]]
    unknown: dict[str, list[int]]

    def lit(self, seen: Seen) -> 'Untrained':
        """Of these, what ``seen`` shows."""
        def held(found, shown):
            return {k: kept for k, v in found.items() if (kept := [i for i in v if i in shown.get(k, ())])}
        return Untrained(held(self.columns, seen.columns), held(self.codes, seen.ids),
                         held(self.unknown, {**seen.columns, **seen.ids}))


@dataclass
class Run:
    """One run of a network's history: the file it is read from, its checkpoint (empty: it can't be read, ``why``), and
    what was neutralised as it began (``{'columns': {key: [index]}, 'codes': {key: [id]}}``)."""
    name: str
    checkpoint: dict
    repaired: dict = field(default_factory=dict)
    why: str = ''


@dataclass
class Evidence:
    """What one run says: the columns and the ids it trained by observation key, whether that is all it trained, and
    what it was read from."""
    trained: dict[str, set[int]]
    columns: bool
    codes: bool
    read: str


# ------------------------------------------------------------------------------------------------------- the data

def route_tasks(route: str) -> list:
    """The tasks of ``route`` (``specialists/<route>/*.yaml``)."""
    files = sorted(p for p in (SPECIALISTS_DIR / route).glob('*.yaml') if not p.name.startswith('_'))
    if not files:
        raise RepairError(f"no tasks in {SPECIALISTS_DIR / route}")
    return [load_specialist(str(p)) for p in files]


def room_code(level: int, room: int, in_cave: bool) -> int:
    """The observation's ``room_id`` of a task's room (``env::observation::room_index``; only the overworld's caves have
    codes of their own, a dungeon's cellar has its room's)."""
    return (min(level, 9) * 2 + (in_cave and level == 0)) * 128 + (room & 0x7F)


def room_name(code: int) -> str:
    """``room_code`` read back: ``4:0x20``, ``0:0x2f cave``."""
    level, cave = divmod(code // 128, 2)
    return f"{level}:0x{code % 128:02x}{' cave' if cave else ''}"


def look(tasks: Iterable, states_dir=None) -> Seen:
    """Every start state of ``tasks`` (``SpecialistConfig``), observed as an episode's first decision, and every room the
    tasks play, also those entered on the way."""
    from . import _native                                    # pylint: disable=import-outside-toplevel
    folder = Path(states_dir or _native.paths()['states_dir'])
    seen = Seen()
    for task in tasks:
        family = registry.split_policy(task.name)[0].rpartition('/')[2]
        rooms = {room_code(*room) for room in task.rooms}
        env = _native.Env(task.replace(harvested_fraction=0.0), states_dir=str(folder), seed=0)
        for path in task.resolve_start_states(str(folder)):
            obs, _ = env.reset(options={'start_state': Path(path).stem})
            for key, value in obs.items():
                if value.dtype.kind == 'f':
                    lit = (value.reshape(-1, value.shape[-1]) != 0).any(axis=0).nonzero()[0]
                    seen.columns.setdefault(key, set()).update(int(i) for i in lit)
                elif value.dtype.kind == 'i':
                    seen.ids.setdefault(key, set()).update(int(i) for i in value.reshape(-1))
            rooms.add(int(obs['room_id'][0]))
        seen.rooms.setdefault(family, set()).update(rooms)
        seen.ids.setdefault('room_id', set()).update(rooms)
    return seen


# ---------------------------------------------------------------------------------------------------- the judgement

def checkpoints(path) -> list[Run]:
    """The run whose checkpoint is at ``path`` and its ancestors back to the first: the network a lab run was loaded from
    (``lab.source``), a distilled student's (``distill.init``). One that can't be read ends the line, saying why."""
    line, at = [], str(path)
    while at and at not in [run.name for run in line]:
        try:
            checkpoint = registry.load_checkpoint(at, check_schema=False)
        except Exception as error:                          # pylint: disable=broad-exception-caught
            if not line:
                raise
            return [*line, Run(at, {}, why=f"it can't be read ({type(error).__name__}: {error})")]
        lab, distill = checkpoint.get('lab') or {}, checkpoint.get('distill') or {}
        line.append(Run(at, checkpoint, (checkpoint.get('repair') or {}).get('repaired') or lab.get('repaired') or {}))
        at = lab.get('source') or (distill.get('init') or {}).get('file')
    return line


def _rebuilt(checkpoint: dict):
    """The network of ``checkpoint``, for its layers' names and places alone; None where this code can't build it or it
    doesn't say where its inputs are."""
    try:
        with torch.random.fork_rng(devices=[]):             # its first weights are drawn and thrown away
            network = nets.build(checkpoint['model_config'])
    except Exception:                                       # pylint: disable=broad-exception-caught
        return None
    return network if hasattr(network, 'raw_inputs') else None


def _compared(network, run: Run, parent: Run) -> Optional[dict[str, set[int]]]:
    """The columns and ids that differ between ``run`` (its ``network``) and the run it was loaded from, but for those
    neutralised as it began; None where the two can't be laid side by side."""
    before = _rebuilt(parent.checkpoint) if parent.checkpoint.get('state_dict') else None
    if before is None or not run.checkpoint.get('state_dict'):
        return None
    new, old = run.checkpoint['state_dict'], parent.checkpoint['state_dict']
    places = {(name, key): (start, width) for name, key, start, width in before.raw_inputs()}
    tables = set(before.codes())
    moved: dict[str, set[int]] = {}
    for name, key, start, width in network.raw_inputs():
        now = new[name][:, start:start + width]
        then = torch.zeros_like(now)                        # an input it was given as it began (``widen_tokens``)
        if (name, key) in places:
            at, was = places[name, key]
            then = old[name][:, at:at + was]
        if then.shape != now.shape:
            return None
        moved.setdefault(key, set()).update((now != then).any(0).nonzero()[:, 0].tolist())
    for name, key in network.codes():
        if (name, key) not in tables or old[name].shape != new[name].shape:
            return None
        moved.setdefault(key, set()).update((new[name] != old[name]).any(1).nonzero()[:, 0].tolist())
    for part in run.repaired.values():
        for key, own in part.items():
            moved.get(key, set()).difference_update(own)
    return moved


def _recorded(network, checkpoint: dict) -> Optional[tuple[dict[str, set[int]], int, bool]]:
    """(the columns and the ids a gradient came to by the optimizer's record, its updates, whether nothing can have faded
    from it); None for a checkpoint without its optimizer, or with one of another network's shape."""
    optimizer = checkpoint.get('optimizer') or {}
    if not optimizer.get('state'):
        return None
    index = {name: i for i, (name, _) in enumerate(network.named_parameters())}
    if sum(len(group['params']) for group in optimizer['param_groups']) != len(index):
        return None
    touched: dict[str, set[int]] = {}
    wheres = [(name, key, start, width, 0) for name, key, start, width in network.raw_inputs()]
    for name, key, start, width, other in wheres + [(name, key, None, None, 1) for name, key in network.codes()]:
        entry = optimizer['state'].get(index[name])         # none: no gradient ever came to the weight
        if entry is not None:
            moved = entry['exp_avg_sq'] != 0
            moved = moved.any(1) if other else moved[:, start:start + width].any(0)
            touched.setdefault(key, set()).update(moved.nonzero()[:, 0].tolist())
    updates = max(int(entry['step']) for entry in optimizer['state'].values())
    beta = min(group['betas'][1] for group in optimizer['param_groups'])
    return touched, updates, updates * (1 - beta) <= RECORD_SPAN


def _shown(rows: Path, key: str) -> Optional[set[int]]:
    """The ids of ``key`` in a student's rows (its cache's folder); None where they aren't there."""
    file = rows / f'obs_{key}.npy'
    if not file.is_file():
        return None
    values, ids = np.load(file, mmap_mode='r'), set()
    for at in range(0, len(values), ROWS_AT_ONCE):
        ids.update(int(i) for i in np.unique(values[at:at + ROWS_AT_ONCE]))
    return ids


def evidence(run: Run, parent: Optional[Run]) -> Evidence:
    """What ``run`` trained, by the best witness it left (the module docstring); ``parent`` the run it was loaded from."""
    checkpoint = run.checkpoint
    if not checkpoint:
        return Evidence({}, False, False, f"nothing: {run.why}")
    if 'repair' in checkpoint:
        return Evidence({}, True, True, "itself: triforce.repair wrote it, no training")
    network = _rebuilt(checkpoint)
    if network is None:
        return Evidence({}, False, False, "nothing: this code can't build its network")
    record = _recorded(network, checkpoint)
    trained = {key: set(ids) for key, ids in record[0].items()} if record else {}
    moved = None if parent is None else _compared(network, run, parent)
    if moved is not None:
        for key, ids in moved.items():
            trained.setdefault(key, set()).update(ids)
        return Evidence(trained, True, True, "the run before it, weight by weight")
    if record and record[2]:
        return Evidence(trained, True, True, f"its optimizer's record ({record[1]:,} updates)")
    rows = (checkpoint.get('distill') or {}).get('cache')
    shown = {key: _shown(Path(rows), key) for _, key in network.codes()} if rows else {}
    if shown and None not in shown.values():
        for key, ids in shown.items():
            trained.setdefault(key, set()).update(ids)
        return Evidence(trained, False, True, f"the rows it learned from ({rows})")
    missing = [f"the rows it learned from are gone ({rows})"] if rows else []
    missing.append(f"its optimizer's record is {record[1]:,} updates long, and what it learned early may have faded from it"
                   if record else "it was saved without its optimizer")
    return Evidence(trained, False, False, f"nothing: {', and '.join(missing)}")


def witnesses(history: list[Run]) -> list[Evidence]:
    """``evidence`` of each run of ``history``."""
    return [evidence(run, parent) for run, parent in zip(history, [*history[1:], None])]


def untrained(network, history: list[Run], said: Optional[list[Evidence]] = None) -> Untrained:
    """What no training of ``network`` ever touched (the module docstring).  ``history``: its run and its ancestors
    (:func:`checkpoints`); ``said``: their ``witnesses``."""
    said = witnesses(history) if said is None else said
    weights = network.state_dict()
    # What is known: trained by some run, or neutralised as one began.
    known: dict[str, set[int]] = {}
    for part in [one.trained for one in said] + [part for run in history for part in run.repaired.values()]:
        for key, ids in part.items():
            known.setdefault(key, set()).update(ids)
    settled = all(one.columns for one in said)
    # A column's verdicts, one a layer that can tell: True where no training touched it.
    verdicts: dict[tuple[str, int], list[bool]] = {}
    drawn: set[tuple[str, int]] = set()         # not 0 everywhere: a column a widening or a repair made is
    widths = {}
    for name, key, start, width in network.raw_inputs():
        weight = weights[name].cpu()
        widths[key] = width
        lengths = weight[:, start:start + width].double().norm(dim=0)
        drawn.update((key, i) for i in lengths.nonzero()[:, 0].tolist())
        tall = weight.shape[0] >= weight.shape[1]           # taller than wide, a column's starting length is known
        if not tall and not settled:
            continue
        fresh = ((lengths - START_LENGTH).abs() < LENGTH_TOLERANCE) | (lengths == 0) | (not tall)
        for i, untouched in enumerate(fresh.tolist()):
            verdicts.setdefault((key, i), []).append(untouched)
    columns: dict[str, list[int]] = {}
    unknown: dict[str, list[int]] = {}
    for key, width in widths.items():
        left = [i for i in range(width) if (key, i) in drawn and i not in known.get(key, ())]
        columns[key] = [i for i in left if (key, i) in verdicts and all(verdicts[key, i])]
        unknown[key] = [i for i in left if (key, i) not in verdicts]
    codes: dict[str, list[int]] = {}
    for name, key in network.codes():
        left = [i for i in range(weights[name].shape[0]) if i not in known.get(key, ())]
        (codes if all(one.codes for one in said) else unknown)[key] = left
    return Untrained({k: v for k, v in columns.items() if v}, codes, {k: v for k, v in unknown.items() if v})


# ------------------------------------------------------------------------------------------------------- the repair

def repair(network, found: Untrained, plays: Seen):
    """A copy of ``network`` with what ``found`` names neutralised (the module docstring) for the tasks ``plays``
    shows.  A room none of them plays, and any other code, gets the average of every trained one."""
    network = copy.deepcopy(network)
    weights = dict(network.named_parameters())
    with torch.no_grad():
        for name, key, start, _ in network.raw_inputs():
            for i in found.columns.get(key, ()):
                weights[name][:, start + i] = 0
        for name, key in network.codes():
            table, fresh = weights[name], set(found.codes.get(key, ()))
            known = [i for i in range(table.shape[0]) if i not in fresh]
            if not fresh or not known:
                continue
            average = table[known].mean(0)
            table[sorted(fresh)] = average
            if key != 'room_id':
                continue
            homes: dict[int, set[int]] = {}
            for rooms in plays.rooms.values():
                for room in rooms & fresh:
                    homes.setdefault(room, set()).update(rooms - fresh)
            for room, family in homes.items():
                if family:
                    table[room] = table[sorted(family)].mean(0)
    return network


def names(found: Untrained) -> dict:
    """``found`` for people and for ``run.json``: the columns and the rooms by name, other ids as they are."""
    from . import observation as o                           # pylint: disable=import-outside-toplevel
    columns = {'link': o.LINK_FEATURES, 'room_state': o.ROOM_STATE_FEATURES, 'history': o.HISTORY_FEATURES,
               'objective': o.OBJECTIVE_FEATURES, 'target': o.TARGET_FEATURES, 'entity_features': o.ENTITY_FEATURES,
               'entity_rel': o.ENTITY_REL_FEATURES, 'entity_contact': o.ENTITY_CONTACT_FEATURES,
               'entity_threat': o.ENTITY_THREAT_FEATURES, 'chase': o.CHASE_FEATURES,
               'entity_chase': o.ENTITY_CHASE_FEATURES, 'entity_shooter': o.ENTITY_SHOOTER_FEATURES,
               'entity_wizzrobe': o.ENTITY_WIZZROBE_FEATURES, 'wand': o.WAND_FEATURES,
               'entity_wand': o.ENTITY_WAND_FEATURES}

    def named(part):
        return {key: [columns[key][i] if key in columns else room_name(i) if key == 'room_id' else i for i in found]
                for key, found in part.items()}
    return {'columns': named(found.columns), 'codes': named(found.codes), 'unknown': named(found.unknown)}


def warm_start(path, network, plays: list, states_dir=None, apply: bool = True, accept: bool = False):
    """(the network a run on the tasks ``plays`` starts from, the report ``run.json`` keeps), before anything is added to
    it. ``path``: ``network``'s checkpoint, whose ancestors are read.

    ``apply``: neutralised, on a copy; refused (``RepairError``) where the history leaves something those tasks show
    unjudged, unless ``accept``. Without it ``network`` itself comes back, untouched, and nothing the history holds can
    stop the run."""
    try:
        if not hasattr(network, 'raw_inputs'):
            raise RepairError("this architecture doesn't say where its inputs are: what it was never trained on can't be "
                              "told")
        history = checkpoints(path)
        said = witnesses(history)
        found = untrained(network, history, said)
        shown = look(plays, states_dir)
        met = found.lit(shown)
    except Exception as error:                              # pylint: disable=broad-exception-caught
        if apply and not accept:
            raise
        return network, {'applied': False, 'error': f"{type(error).__name__}: {error}"}
    report = {'applied': apply, 'runs': [{'run': run.name, 'by': one.read} for run, one in zip(history, said)],
              'met': names(met)}
    if not apply:
        return network, report
    if met.unknown and not accept:
        raise RepairError(f"{describe(report)}\nThis run would start with them at random. Bring back what is missing, or "
                          "accept it (--accept-unjudged)")
    report['repaired'] = {'columns': found.columns, 'codes': found.codes}
    return repair(network, found, shown), report


def applies(configs, asked: bool = False) -> bool:
    """A run on ``configs`` starts from a repaired network: a 100% run's always, any other's when ``asked``."""
    return asked or any(registry.wand_on(config) for config in configs)


def _listed(part: dict) -> str:
    """Columns or codes as text, the longer lists by their count."""
    return '; '.join(f"{key}: {', '.join(map(str, found))}" if len(found) <= 12 else f"{len(found)} of {key}"
                     for key, found in part.items()) or 'none'


def describe(report: dict) -> str:
    """The report as lines for a log."""
    if 'error' in report:
        return f"what the network was never trained on wasn't looked for, and nothing is changed: {report['error']}"
    met = report['met']
    if report['applied']:
        lines = [f"never trained, and these tasks light them: set to 0: {_listed(met['columns'])}",
                 f"never trained, and these tasks show them: set to the average: {_listed(met['codes'])}"]
    else:
        lines = [f"never trained, though these tasks show them, and left as they are (--repair-untrained neutralises "
                 f"them): inputs {_listed(met['columns'])}; codes {_listed(met['codes'])}"]
    if met['unknown']:
        lines.append(f"WARNING: these may never have been trained, which can't be told; left as they are: "
                     f"{_listed(met['unknown'])}")
    return '\n'.join(lines + [f"  {run['run']} judged by {run['by']}" for run in report['runs']])


def main(argv=None):
    """The command (the module docstring)."""
    parser = argparse.ArgumentParser(prog='python -m triforce.repair', description=(__doc__ or '').split('\n\n', maxsplit=1)[0])
    parser.add_argument('checkpoint', help="a checkpoint file or its run's folder")
    parser.add_argument('--plays', required=True, metavar='ROUTE', help="the route whose tasks it will play or train on")
    parser.add_argument('--states-dir', default=None)
    parser.add_argument('--out', default=None, metavar='FILE', help="write the repaired checkpoint here (no optimizer)")
    parser.add_argument('--accept-unjudged', action='store_true', help="write it though something can't be judged")
    parser.add_argument('--wand', type=float, default=None, metavar='SHARE',
                        help="make it a 100%% network: the magic wand's inputs (at 0) and head, the wand in this share "
                             "of the swings it plays wherever a task offers it (docs/wand-action.md 4)")
    args = parser.parse_args(argv)
    network, checkpoint = registry.load_model(args.checkpoint)
    try:
        fixed, report = warm_start(args.checkpoint, network, route_tasks(args.plays), args.states_dir,
                                   accept=args.accept_unjudged or not args.out)
    except RepairError as error:
        parser.error(str(error))
    if args.wand is not None:
        from .lab.recipe import widen_loaded                 # pylint: disable=import-outside-toplevel
        fixed, added = widen_loaded(fixed, 'hitnet', {'tokens': [*network.config.to_dict().get('tokens', ()), 'wand'],
                                                      'wand_share': args.wand})
        if added != ['wand']:
            parser.error(f"--wand: {args.checkpoint} is no hitnet without the wand")
    print(describe(report))
    if args.out:
        # Its history goes on through the network it was made from.
        lab = {**(checkpoint.get('lab') or {}), 'source': str(Path(args.checkpoint).resolve())}
        torch.save({**checkpoint, **registry.schema_numbers(fixed), 'model_config': fixed.config.to_dict(), 'lab': lab,
                    'state_dict': {k: v.detach().cpu() for k, v in fixed.state_dict().items()},
                    'optimizer': None, 'repair': report}, args.out)
        print(f"written: {args.out}")


if __name__ == '__main__':
    main()
