#!/usr/bin/env python3
"""The games of a measured set that training may learn from, as a set of their own (Dec 25, for the generation after
2.0.6.0).

A game a training starts from or is taught by is no measurement of what it trains. 2.0.6.0's official landing played seeds
0-4999, and picks were read on seeds from 1000 up; 2.0.6.1's played 40000-44999, all of its whole games, so they are split:
40000-42999 teach, 43000-44999 stay for the next version's games paired with its own. Training data comes from ``TRAINING``
(0-999 is where each version's PPO starts were harvested before too).

    triforce job run --agent A --task T --subtask set --desc "..." --timeout 20m -- \\
        .venv/bin/python scripts/training_set.py SET.jsonl [SET.jsonl ...] --out DIR [--seeds 0-999 ...]

Per set (a chain's records with their ``.meta.json`` and replays, as ``triforce.visit_index`` reads them) it writes
``DIR/<name>.jsonl`` (the kept games' lines, byte for byte; ``<name>`` the set's stem, and its first kept seed where two
sets share one), ``DIR/<name>.jsonl.meta.json`` (the set's own provenance and manifest, its ``batches`` and replays the
kept ones, and ``subset``: the source, its SHA-256 and the seeds) and ``DIR/<name>/`` (links to the replays). The data
tools read each as any set: ``arrivals harvest --replays DIR/<name>``, ``chain_hp --model NAME DIR/<name>.jsonl``,
``visit_index build DIR/<name>.jsonl``. A set without a training seed is refused, and so are seeds outside the rule."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# Seeds a training may learn from, inclusive; None: no end.
TRAINING = ((0, 999), (5000, 42999), (45000, None))
RULE = '0-999, 5000-42999 and 45000 up'
SEED = re.compile(rb'"seed": *(\d+)')


def allowed(seed: int) -> bool:
    return any(first <= seed and (last is None or seed <= last) for first, last in TRAINING)


def spans(text: str) -> tuple[int, int]:
    first, _, last = text.partition('-')
    return int(first), int(last or first)


def batches(seeds: list[int]) -> list[dict]:
    """``seeds`` (sorted) as a chain's ``batches``: one a run of consecutive seeds."""
    out = []
    for seed in seeds:
        if out and seed == out[-1]['first_seed'] + out[-1]['runs']:
            out[-1]['runs'] += 1
        else:
            out.append({'first_seed': seed, 'runs': 1, 'finished': True})
    return out


def subset(records: Path, out: Path, wanted: list, taken: set) -> Path:
    """The set of ``records``' games on the training seeds (of ``wanted`` spans, all of them when empty); returns its
    records."""
    from triforce.events import write_json_atomic       # pylint: disable=import-outside-toplevel
    from triforce.visit_index import SetFiles           # pylint: disable=import-outside-toplevel
    files = SetFiles(records)
    if not files.meta:
        raise SystemExit(f"{records} has no .meta.json: nothing says what played it")
    digest, kept = hashlib.sha256(), {}
    with open(files.records, 'rb') as source:
        for line in source:
            digest.update(line)
            if not line.strip():
                continue
            seed = int(SEED.search(line[:400]).group(1))
            if allowed(seed) and (not wanted or any(first <= seed <= last for first, last in wanted)):
                if seed in kept:
                    raise SystemExit(f"{records} holds seed {seed} twice")
                kept[seed] = line
    if not kept:
        raise SystemExit(f"{records} holds no game on a training seed ({RULE}"
                         + (', of those asked for)' if wanted else ')'))
    seeds = sorted(kept)
    name = files.stem if files.stem not in taken else f'{files.stem}-{seeds[0]}'
    if name in taken:
        raise SystemExit(f"{records}: a second set named {name}")
    taken.add(name)
    replays = out / name
    replays.mkdir(parents=True)
    for seed in seeds:
        source = files.replay(seed)
        if json.loads(kept[seed])['seed'] != seed:
            raise SystemExit(f"{records}: a line of seed {seed} says another")
        (replays / source.name).symlink_to(source)
    target = out / f'{name}.jsonl'
    with open(target, 'wb') as written:
        for seed in seeds:
            written.write(kept[seed].rstrip(b'\n') + b'\n')
    meta = json.loads(json.dumps(files.meta))
    meta['batches'] = batches(seeds)
    meta.setdefault('manifest', {}).setdefault('arguments', {})['replays'] = str(replays)
    meta['subset'] = {'of': str(files.records), 'sha256': digest.hexdigest(), 'games': len(seeds),
                      'seeds': [[b['first_seed'], b['first_seed'] + b['runs'] - 1] for b in meta['batches']]}
    write_json_atomic(Path(f'{target}.meta.json'), meta, indent=1)
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('sets', nargs='+', type=Path, metavar='SET.jsonl')
    parser.add_argument('--out', required=True, type=Path, help="a new folder")
    parser.add_argument('--seeds', action='append', default=[], type=spans, metavar='FIRST-LAST',
                        help="only these of the training seeds (repeatable)")
    args = parser.parse_args(argv)
    outside = [f'{first}-{last}' for first, last in args.seeds
               if not any(a <= first and (b is None or last <= b) for a, b in TRAINING)]
    if outside:
        parser.error(f"--seeds {', '.join(outside)}: a training learns from seeds {RULE} only")
    from triforce import jobs                           # pylint: disable=import-outside-toplevel
    jobs.require_job()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    taken: set = set()
    for done, records in enumerate(args.sets, 1):
        target = subset(records, args.out.resolve(), args.seeds, taken)
        meta = json.loads(Path(f'{target}.meta.json').read_text(encoding='utf-8'))
        print(f"{target}: {meta['subset']['games']} games, seeds {meta['subset']['seeds']}", flush=True)
        jobs.progress(done, len(args.sets), 'sets')
    return 0


if __name__ == '__main__':
    sys.exit(main())
