"""The reference sets the preflight scripts compare against (docs/training-preflight.md): each version's stage-1
ships and the step-1 chains its teachers played, all in the shared store, and the expansion of chain-file arguments
that fails loudly when a path matches nothing (an empty comparison reads as "no difference").

Imported by `scripts/training_starts.py`, `scripts/training_inputs.py` and `scripts/room_arrivals.py` (a script's own
folder is on its import path)."""

import glob
import os
from pathlib import Path

from triforce.eval_batch import GAME_START, chain_file

STORE = Path(os.path.expanduser('~/triforce-shared'))
RUNS = STORE / 'runs'
ROUTE = 'd3first'
SCOPES = ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9', GAME_START,
          *'post-d1 post-d2 post-d3 post-d4 post-d5 post-d6 post-d7 post-d8 route'.split()]

# The checkpoints each version's stage 2 copied (Stage52's `target/s52/team.sh` TEACHERS for 2.0.1.0; round41.md
# "The fourteen ships" for 2.0.2.0). A `-itNNNNNN` run is a numbered checkpoint made a store run: its task is its
# parent's, its episodes the parent's up to that iteration.
SHIPS = {
    '2.0.1.0': ['gen1-overworld/s1r2-c2-it000350', 'gen1-walkers/s1r-c2-it000440', 'gen1-darknut/s1r', 'gen1-goriya/s1',
                'gen1-wizzrobe/s1c1368', 'gen1-others/s1r4', 'gen1-rooms/s1r3-c1', 'gen1-boss-manhandla/s1r',
                'gen1-boss-gleeok/s1r-c3', 'gen1-boss-aquamentus/s1r', 'gen1-boss-dodongo/s1r2',
                'gen1-boss-digdogger/s1r3', 'gen1-boss-gohma/s1r', 'gen1-ganon/s1r'],
    '2.0.2.0': ['gen2-overworld/s1b', 'gen2-walkers/s1', 'gen2-darknut/s1', 'gen2-goriya/s1', 'gen2-wizzrobe/s2',
                'gen2-others/s1-c1', 'gen2-rooms/s1', 'gen2-boss-manhandla/s1', 'gen2-boss-gleeok/s1-c3',
                'gen2-boss-aquamentus/s1', 'gen2-boss-dodongo/s1', 'gen2-boss-digdogger/s1-c1', 'gen2-boss-gohma/s1',
                'gen2-ganon/s1'],
}

# The step-1 chains of those teachers (300 runs a scope, seeds 1000-1299; round40.md "Stage 2" §1, round41.md
# "Stage 2" §1), as the store filed them: the job folders and the files' tag. One file a scope, 19 scopes.
CHAINS = {
    '2.0.1.0': (('2567-Stage52-Stage2-teachers-chains-A', '2568-Stage52-Stage2-teachers-chains-B',
                 '2602-Stage52-Stage2-teachers-route'), 's52-teachers'),
    '2.0.2.0': (('3378-Stage60-Stage2-chains-teachers-A', '3379-Stage60-Stage2-chains-teachers-B',
                 '3380-Stage60-Stage2-route-teachers'), 's60-teachers'),
}


def preset_chains(version: str) -> list:
    """The 19 chain files of a version's teachers in the store; exits naming every scope it cannot find."""
    jobs, tag = CHAINS[version]
    found, missing = [], []
    for scope in SCOPES:
        hits = [chain_file(STORE / 'jobs' / job / 'chain', tag, scope) for job in jobs]   # these name it `full`
        hits = [h for h in hits if h.is_file()]
        if len(hits) == 1:
            found.append(str(hits[0]))
        else:
            missing.append(f'{tag}-{scope} ({len(hits)} files)')
    if missing:
        raise SystemExit(f"preset {version}: the store's chain files are not one a scope: {', '.join(missing)}")
    return found


def whole_games(version: str) -> list:
    """The chain file of a landed version's official whole games from console power on (`triforce land`:
    `<store>/replays/VERSION/1000/chains/route-po.jsonl`): what real play brings to every door (M24: a scope from a
    saved state brings that state's bag). Exits when the version has none."""
    path = STORE / 'replays' / version / '1000' / 'chains' / 'route-po.jsonl'
    if not path.is_file():
        raise SystemExit(f"whole:{version}: {path} is missing (the version's 1000 whole games are filed when it lands)")
    return [str(path)]


def chain_files(spec: str) -> list:
    """`FILE[,FILE...]` with globs, `preset:VERSION` or `whole:VERSION`: the files, sorted; exits when any part
    matches no file."""
    if spec.startswith('preset:'):
        return preset_chains(spec[len('preset:'):])
    if spec.startswith('whole:'):
        return whole_games(spec[len('whole:'):])
    files, empty = set(), []
    for part in spec.split(','):
        hits = glob.glob(os.path.expanduser(part))
        if not hits:
            empty.append(part)
        files.update(hits)
    if empty:
        raise SystemExit(f"no chain file matches {', '.join(empty)}: a comparison against nothing would pass")
    return sorted(files)
