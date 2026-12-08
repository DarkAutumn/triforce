"""2.0.3.0 (Stage85, the lead, Dec 7; M28): where `obs.target` is blank at the first decision while the objective has
one. Every walk state of every d3first task, and (with HARVEST) every harvested arrival of each family's folder (at
most PER_DOOR a door), reset in the family's task env (`explicit_starts`, seed 0): blank = no direction (N, S, W, E
all 0) and the distance at its 1.0 ceiling, while the objective block is set. Per door: states, blank, the share;
then the doors blank in arrivals where the walk's state is not (the ones a teacher trained on the walk never met: a
task without a wavefront, `reward.pbrs: false`, is blank everywhere and so in both).
    python scripts/experiments/r42_blank_targets.py [HARVEST_DIR] [PER_DOOR]   (a job, from the checkout's root)"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from triforce import _native
from triforce.jobs import require_job
from triforce.lab.collect import task_yaml
from triforce.paths import STATES_DIR
from triforce.specialist import load_specialist

ROOT = Path.cwd()


def blank(obs) -> bool:
    t = np.asarray(obs['target'])
    return bool(np.asarray(obs['objective']).any()) and not t[:4].any() and t[4] >= 1.0


def main():
    require_job()
    harvest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    per_door = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    rows = []
    for path in sorted((ROOT / 'specialists' / 'd3first').glob('*.yaml')):
        if path.name.startswith('_'):
            continue
        family = path.stem
        config = load_specialist(task_yaml(f'{family}@d3first'))
        env = _native.Env(config, strict_actions=False, explicit_starts=True)
        doors = defaultdict(list)
        for state in config.resolve_start_states(str(STATES_DIR)):
            doors[('walk', Path(state).name.removesuffix('.state').rsplit('_', 1)[0])].append(str(state))
        if harvest is not None:
            for f in sorted((harvest / family).glob('*.state')):
                door = f.name.split('_h')[0]
                if len(doors[('arrivals', door)]) < per_door:
                    doors[('arrivals', door)].append(str(f))
        for (kind, door), states in sorted(doors.items()):
            n = 0
            for state in states:
                obs, _ = env.reset(seed=0, options={'start_state': state})
                n += blank(obs)
            rows.append((family, door, kind, len(states), n))
            if n:
                print(f"| {family} | {door} | {kind} | {len(states)} | {n} ({100 * n / len(states):.0f}%) |", flush=True)
    total = sum(r[3] for r in rows)
    print(f"\n{total} states of {len(rows)} doors read; blank at {sum(r[4] > 0 for r in rows)} doors, "
          f"{sum(r[4] for r in rows)} states (walk {sum(r[4] for r in rows if r[2] == 'walk')}, arrivals "
          f"{sum(r[4] for r in rows if r[2] == 'arrivals')})")
    walk_blank = {(r[0], r[1]) for r in rows if r[2] == 'walk' and r[4]}
    only = [r for r in rows if r[2] == 'arrivals' and r[4] and (r[0], r[1]) not in walk_blank]
    print("blank in arrivals where the walk's state is not: "
          + (', '.join(f"{f} {d} {n}/{s}" for f, d, _, s, n in only) or 'none'))


if __name__ == '__main__':
    main()
