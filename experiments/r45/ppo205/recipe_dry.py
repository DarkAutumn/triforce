"""PPORun1 (2.0.4; carried unchanged into PPOPrep205): a dry `--same-recipe-as` (P7): the manifest lab.train would
record for a command line, without training, and two such manifests compared as `--same-recipe-as` compares them.

    python recipe_dry.py build OUT.json -- LAB_TRAIN_ARGS...   (run from the training worktree, in a queue job)
    python recipe_dry.py compare MINE.json REFERENCE.json [--except KEY,...]

`build` runs `triforce.lab.train.main` up to the point the recipe is built and checked (every refusal lab.train makes
before training: tasks, harvested states, arrival table, rehearsal cache, teachers' health and the allowances) and
stops before the run is allocated, writing the recipe. `compare` prints every difference (`manifest.diff`), then
those left after `--except` (`manifest.same_recipe`): the second list is what lab.train would refuse."""
import json
import sys


class Stop(Exception):
    pass


def build(out, argv):
    from triforce.lab import train
    captured = {}
    real = train.build_recipe

    def keep(*args, **kwargs):
        captured['recipe'] = real(*args, **kwargs)
        return captured['recipe']

    def stop(*_args, **_kwargs):
        raise Stop()
    train.build_recipe, train.announce = keep, stop
    try:
        train.main(argv)
    except Stop:
        pass
    with open(out, 'w', encoding='utf-8') as file:
        json.dump(captured['recipe'], file, indent=1, sort_keys=True, default=str)
    print(f"wrote {out}")


def compare(mine, reference, excepted):
    from triforce import manifest
    a, b = (json.load(open(p, encoding='utf-8')) for p in (mine, reference))
    print(f"every difference, {mine} against {reference}:")
    for d in manifest.diff({k: v for k, v in a.items() if k != 'unknown'}, {k: v for k, v in b.items() if k != 'unknown'}):
        print(f"  {d['path']}: {manifest.short(d['a'])} | {manifest.short(d['b'])}")
    differences, unknown = manifest.same_recipe(a, b, excepted)
    print(f"left after --except {','.join(excepted) or '(nothing)'}: {len(differences)} (unknown {len(unknown)})")
    for d in differences:
        print(f"  {d['path']}: {manifest.short(d['a'])} | {manifest.short(d['b'])}")
    return 1 if differences else 0


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(sys.argv[2], sys.argv[sys.argv.index('--') + 1:])
    else:
        exc = sys.argv[sys.argv.index('--except') + 1].split(',') if '--except' in sys.argv else []
        sys.exit(compare(sys.argv[2], sys.argv[3], exc))
