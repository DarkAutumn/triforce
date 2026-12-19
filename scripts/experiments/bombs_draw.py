"""2.0.5.1 (Data2051): the bombs a seed reset draws at every door, beside the bombs a model's whole games brought there.

    python scripts/experiments/bombs_draw.py --table FITTED.json [--rule LABEL=KEY:VALUE,KEY:VALUE ...]
                                             [--doors 5_24e,5_05e,...] [--out FILE.md]

The owner, Dec 18, on the reset's bombs draw: "it should draw closer to 2.0.5.0" (backlog, "the reset's bombs draw
against the no-boomerang economy"). A seed reset's bombs (``env::start_states::ram_randomization_values``, exactly
as ``scripts/training_starts.py`` computes them): a ``chain_bombs`` share the bombs of one arrival of the fitted
table at the door, the rest a ``bombs_share`` share the ``bombs`` range and what is left the walked state's own; a
room's ``room_bombs`` or ``room_bomb_counts`` over that.

Per start door of every task of this checkout (its task files, its walked states): the arrivals of ``--table`` (a
``python -m triforce.chain_hp --model`` fit: every arrival's bombs by door), the draw of the task as it stands
(``today``, with ``--table`` as the fitted table), and the draw under each ``--rule``: the generation's keys named,
set in every task whose own value of that key is the generation's (a task that states its own, with its reason,
keeps it). Each draw with its mean, its share at no bomb and its distance from the arrivals (half the summed
difference of the two distributions: 0 the same, 1 disjoint). Read-only, a few seconds:

    .venv/bin/python scripts/experiments/bombs_draw.py --table triforce/chain_hp.d3first.json \
      --rule proposal=chain_bombs:0.8,bombs_share:1.0 --out target/bombs.md
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import training_starts as ts    # noqa: E402  pylint: disable=wrong-import-position

from triforce._native import Game, route_steps    # noqa: E402  pylint: disable=wrong-import-position

KEYS = ('chain_bombs', 'bombs', 'bombs_share')
BAG = range(9)


def distribution(draw: dict) -> list:
    """Bombs 0-8 -> probability."""
    return [draw.get(b, 0.0) for b in BAG]


def mean(dist: list) -> float:
    return sum(b * p for b, p in enumerate(dist))


def distance(a: list, b: list) -> float:
    """Total variation distance."""
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def parse_rule(text: str) -> tuple:
    """``LABEL=KEY:VALUE,...`` -> (label, {key: value}); a value is YAML (``bombs:[0,8]``, ``bombs_share:null``)."""
    label, settings = text.split('=', 1)
    rule = {}
    for item in settings.split(','):
        key, value = item.split(':', 1)
        if key not in KEYS:
            raise SystemExit(f"--rule {label}: {key} is none of {KEYS}")
        rule[key] = yaml.safe_load(value)
    return label, rule


def rows(table: dict, rules: dict) -> list:
    """A row a (task, door): the arrivals and each draw."""
    root = ts.running_checkout()
    generation = yaml.safe_load((root / 'specialists' / ts.ROUTE / '_generation.yaml').read_text())['ram_randomization']
    by_door = {ts.door_of_step(step): step for step in route_steps(ts.ROUTE)}
    game = Game(seed=0, states_dir=str(root / 'triforce/states'), route=ts.ROUTE)
    out = []
    for key, effective, code, _, _ in ts.tree_tasks(str(root), None):
        spec = effective.get('ram_randomization') or {}
        seen = set()
        for state in code.resolve(effective.get('start_states') or []):
            parsed = ts.door_of_state(state)
            if parsed is None or parsed[0] in seen or parsed[0] not in by_door:
                continue
            door = parsed[0]
            seen.add(door)
            step = by_door[door]
            level, room = int(door.split('_')[0]), int(door.split('_')[1][:2], 16)
            _, own = code.state(game, state)
            fitted = (table['doors'].get(door) or {}).get('bombs')
            low = ts.room_value(spec.get('room_low_hearts'), level, room, step['entry'])

            def draw_of(rule: dict, own=own, level=level, room=room, entry=step['entry'], fitted=fitted, low=low):
                bombs = ts.bombs_draw(rule, own, level, room, entry, fitted)
                return ts.low_hearts_draw({}, bombs, low, 1.0)[1] if low else bombs

            draws = {'today': draw_of(spec)}
            for label, rule in rules.items():
                draws[label] = draw_of({**spec, **{k: v for k, v in rule.items() if spec.get(k) == generation.get(k)}})
            arrived = None
            if fitted:
                counts = Counter(fitted)
                arrived = [counts.get(b, 0) / len(fitted) for b in BAG]
            own_rule = {k: spec.get(k) for k in KEYS if spec.get(k) != generation.get(k)}
            for k in ('room_bomb_counts', 'room_bombs', 'room_low_hearts'):
                value = ts.room_value(spec.get(k), level, room, step['entry'])
                if value:
                    own_rule[k] = value
                    if k == 'room_bombs' and spec.get('room_bombs_share') is not None:
                        own_rule['room_bombs_share'] = spec['room_bombs_share']
            out.append({'task': key.split('@')[0], 'door': door, 'step': step['index'], 'own': own,
                        'n': len(fitted or []), 'arrived': arrived, 'task_rule': own_rule,
                        'bombs_item': (effective.get('items') or {}).get('bombs'),
                        'draws': {label: distribution(draw) for label, draw in draws.items()}})
    return sorted(out, key=lambda r: (r['step'], r['task']))


def cells(dist: list, arrived: list) -> list:
    return [f"{mean(dist):.2f}", f"{100 * dist[0]:.0f}%", '' if arrived is None else f"{distance(dist, arrived):.2f}"]


def report(found: list, labels: list, only: set) -> str:
    """The markdown: the summary by rule, then a row a door."""
    fitted = [r for r in found if r['arrived'] is not None]
    lines = ['# The reset\'s bombs draw beside the arrivals', '',
             f"{len(found)} start doors of {len({r['task'] for r in found})} tasks, {len(fitted)} with arrivals in the "
             f"table. A draw's distance from the arrivals: half the summed difference of the two distributions.", '',
             '| draw | mean gap (bombs) | doors 1+ bombs off | doors 2+ off | mean distance | doors drawing more '
             'than arrives | fewer |', '|---|---:|---:|---:|---:|---:|---:|']
    for label in labels:
        gaps = [mean(r['draws'][label]) - mean(r['arrived']) for r in fitted]
        lines.append(f"| {label} | {sum(abs(g) for g in gaps) / len(gaps):.2f} | {sum(abs(g) >= 1 for g in gaps)} | "
                     f"{sum(abs(g) >= 2 for g in gaps)} | "
                     f"{sum(distance(r['draws'][label], r['arrived']) for r in fitted) / len(fitted):.3f} | "
                     f"{sum(g > 0.25 for g in gaps)} | {sum(g < -0.25 for g in gaps)} |")
    head = ['step', 'door', 'task', 'state\'s own', 'arrivals', 'mean', 'none', 'bombs 0-8 (% of arrivals)']
    for label in labels:
        head += [f'{label}: mean', 'none', 'distance']
    head.append('the task\'s own rule')
    lines += ['', '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in found:
        if only and r['door'] not in only:
            continue
        a = r['arrived']
        row = [r['step'], r['door'], r['task'], r['own'], r['n'],
               '' if a is None else f"{mean(a):.2f}", '' if a is None else f"{100 * a[0]:.0f}%",
               '' if a is None else ' '.join(f"{100 * p:.0f}" for p in a)]
        for label in labels:
            row += cells(r['draws'][label], a)
        row.append(json.dumps(r['task_rule']) if r['task_rule'] else '')
        lines.append('| ' + ' | '.join(str(c) for c in row) + ' |')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--table', required=True, help="a fitted table keyed by door (chain_hp --model)")
    parser.add_argument('--rule', action='append', default=[], metavar='LABEL=KEY:VALUE,...')
    parser.add_argument('--doors', default=None, help="only these doors in the table of rows (the summary is of all)")
    parser.add_argument('--out', default=None)
    parser.add_argument('--json', default=None, help="also write the rows as JSON")
    args = parser.parse_args(argv)
    table = json.loads(Path(args.table).read_text())
    if 'doors' not in table:
        raise SystemExit(f"{args.table} is no table keyed by door (python -m triforce.chain_hp --model)")
    rules = dict(parse_rule(text) for text in args.rule)
    found = rows(table, rules)
    text = report(found, ['today', *rules], set(args.doors.split(',')) if args.doors else set())
    if args.out:
        Path(args.out).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps(found, indent=1))
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
