"""PPOPrep205 (2.0.5.0's PPO arms): 2.0.4's ppo_tasks.py (~/git/triforce-gen48/target/ppo/) for this generation: the
task overlays and the lab.train arguments of one PPO arm.

    python ppo_tasks.py CHECKOUT KEYS OUT HARVEST FRACTION MODEL --team TEAM --cache CACHE --load RUN [--stand-in]
                        [--free KEY,...] [--select FAMILY=LIST;...] [--set FAMILY=JSON;...]
                        [--rehearse-add KEY,...] [--rehearse-drop KEY,...]

Each family of KEYS (comma list of family names) trains its d3first task uncut (every room it plays, M12), a FRACTION
of its resets from HARVEST/<family>/ (a `triforce.arrivals harvest --model MODEL` folder: whole-game arrivals from
power on of the network being trained, its harvest.json naming MODEL; the overlay names it `harvested_from`, so
`inputs.check_harvested` holds the folder to it). The rest of the resets are the task's own seed states and draws.
MODEL must be the --load run (the arm starts from that network's own games) unless --stand-in (the dry run).

Teachers: each key's slot in the store team TEAM (`store.effective_team`; gen5-teachers), the run the team plays.
--free: teacher weight 0 (2.0.4: every arm's keys are free).

--rehearse-keys = the cache's keys whose family is not in KEYS, and every room slot's key whatever its family
(`wallmaster@d3first[7x0d]`, `[1x45]`), plus --rehearse-add, less --rehearse-drop. Refused (M15, P7): a key the
--load run or an ancestor of it trained free (teacher weight 0) that this arm would rehearse: rehearsal pulls it back
to its teacher's labels and undoes the arm that freed it. Free it again (in KEYS) or name it in --rehearse-drop. The
chain is read from each run's run.json (`parent`); it ends at a distilled network (distill.json: stage 2's, which
freed nothing); a run with neither is refused. --load goes into OUT.args, so the training loads the network the guard
read.

--select FAMILY=LIST: that family's harvested pool is only the state files LIST names (absolute paths, one a line, all
in one harvest's FAMILY folder, a harvest of MODEL; `select_arrivals.py` writes them), copied once into OUT's parent as
harvest-<that harvest's name>-<FAMILY>-<LIST's stem>/FAMILY beside its harvest.json (`inputs.check_harvested` reads
the manifest from the folder's parent). A folder already there must hold exactly those states. --set FAMILY=JSON adds
keys to its overlay (nested dicts merged).

With ganon in KEYS, every other family's overlay sets `obs.ganon_masked: true`, ganon.yaml's switch
(`lab.recipe.check_obs_agree`: one network, one observation). Writes OUT/<family>.yaml and OUT.args."""
import json
import shutil
import sys
from pathlib import Path

import yaml

from triforce import paths, store

opt = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
listed = lambda name: [k for k in opt(name, '').split(',') if k]
pairs = lambda name: dict(item.split('=', 1) for item in opt(name, '').split(';') if item)

checkout, out, harvest = Path(sys.argv[1]), Path(sys.argv[3]), Path(sys.argv[4])
fraction, model = float(sys.argv[5]), sys.argv[6]
families = sorted(k for k in sys.argv[2].split(',') if k)
team, cache, load = opt('--team', None), Path(opt('--cache', '')), opt('--load', None)
assert team and load and (cache / 'cache.json').is_file(), '--team TEAM, --load RUN and --cache CACHE are required'
free, add, drop = listed('--free'), listed('--rehearse-add'), listed('--rehearse-drop')
sets, select = pairs('--set'), pairs('--select')
assert set(free) <= set(families), f'--free not in KEYS: {set(free) - set(families)}'
assert set(select) <= set(families) and set(sets) <= set(families), '--select/--set name a family not in KEYS'
manifest = json.loads((harvest / 'harvest.json').read_text())
assert manifest['model'] == model, f"{harvest} is a harvest of {manifest['model']}, not {model}"
assert model == load or '--stand-in' in sys.argv, f"the starts are {model}'s games, the arm loads {load}"
slots = store.effective_team(team)['slots']
out.mkdir(parents=True, exist_ok=True)


def merge(into: dict, extra: dict):
    """``extra``'s keys into ``into``, nested dicts merged."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            merge(into[key], value)
        else:
            into[key] = value


def freed_by(run: str) -> dict:
    """Keys ``run`` and its ``--load`` ancestors trained free (teacher weight 0) -> the run that freed it."""
    freed, seen = {}, set()
    family, _, rid = run.partition('/')
    while family and (family, rid) not in seen:
        seen.add((family, rid))
        folder = paths.runs_dir() / family / rid
        if not (folder / 'run.json').is_file():
            assert (folder / 'distill.json').is_file(), (f"{family}/{rid}: no run.json or distill.json in {folder}: "
                                                        f"its freed keys cannot be read (M15)")
            break
        record = json.loads((folder / 'run.json').read_text())
        weights = (((record.get('manifest') or {}).get('training') or {}).get('teacher') or {}).get('weights') or {}
        for key in record.get('families') or []:
            if weights.get(key) == 0:
                freed.setdefault(key, f'{family}/{rid}')
        parent = record.get('parent') or {}
        family, rid = parent.get('family'), parent.get('run')
    return freed


args, teach = [], []
for family in families:
    folder = harvest / family
    states = sorted(folder.glob('d3first_*.state'))
    assert states, f'no arrivals of {family} in {harvest}'
    if family in select:
        states = sorted(Path(line.strip()) for line in Path(select[family]).read_text().splitlines() if line.strip())
        assert states, f'{select[family]} lists no state'
        source = {s.parent for s in states}
        assert len(source) == 1 and source.pop().name == family, f'{select[family]}: not one harvest\'s {family}/'
        assert all(s.is_file() for s in states), f'{select[family]}: a listed state is missing'
        picked = states[0].parent.parent
        model_of = json.loads((picked / 'harvest.json').read_text())['model']
        assert model_of == model, f"{select[family]}: states of {model_of}'s harvest, not {model}'s"
        folder = out.parent / f"harvest-{picked.name}-{family}-{Path(select[family]).stem}" / family
        if folder.is_dir():
            assert sorted(p.name for p in folder.iterdir()) == [s.name for s in states], f'{folder} differs'
        else:
            folder.mkdir(parents=True)
            shutil.copy2(picked / 'harvest.json', folder.parent / 'harvest.json')
            for state in states:
                shutil.copy2(state, folder / state.name)
    overlay = {'extends': str(checkout / 'specialists' / 'd3first' / f'{family}.yaml'),
               'harvested_states': str(folder), 'harvested_fraction': fraction, 'harvested_from': model}
    merge(overlay, json.loads(sets.get(family, '{}')))
    if 'ganon' in families and family != 'ganon':
        merge(overlay, {'obs': {'ganon_masked': True}})
    path = out / f'{family}.yaml'
    path.write_text(yaml.safe_dump(overlay))
    print(f"# {family}: {len(states)} arrivals at {fraction}" + (f" (selected: {select[family]})"
                                                                 if family in select else ''), file=sys.stderr)
    key = f'{family}@d3first'
    args.append(f'{key}={path}')
    assert key in slots, f'{team} has no slot {key}'
    ckpt = paths.runs_dir() / slots[key]['run'] / 'ckpt.pt'
    assert ckpt.is_file(), ckpt
    teach.append(f'{key}={ckpt}')
keys = json.loads((cache / 'cache.json').read_text())['keys']
assert set(add + drop) <= set(keys), f'not cache keys: {set(add + drop) - set(keys)}'
rehearse = [k for k in keys if ('[' in k or k.split('@')[0] not in families or k in add) and k not in drop]
freed = freed_by(load)
pulled = sorted(k for k in rehearse if k in freed)
assert not pulled, (f"M15: this arm would rehearse keys its --load chain freed, pulling them back to their teachers: "
                    + ', '.join(f'{k} (freed by {freed[k]})' for k in pulled)
                    + ": free them again (KEYS) or name them in --rehearse-drop")
line = f'--load {load} --families ' + ' '.join(args) + ' --teacher ' + ' '.join(teach)
if free:
    line += ' --teacher-weight ' + ' '.join(f'{k}@d3first=0' for k in free)
line += ' --rehearse-keys ' + ' '.join(rehearse)
Path(str(out) + '.args').write_text(line + '\n')
room_slots = [k for k in rehearse if '[' in k]
print(f"# {len(families)} families ({len(free)} free: {free}), {len(rehearse)} rehearsed (room slots: {room_slots})"
      + (f"; freed by the --load chain, all free again here: {sorted(freed)}" if freed else ''), file=sys.stderr)
