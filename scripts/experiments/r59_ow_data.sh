#!/bin/bash
# 2.0.5.0 (Overworld205): the overworld hit rooms' teacher data, recorded by scripts/experiments/r59_ow_hits.py's
# look-ahead rules on the generation's code (the action mask and observation the students train on).
#
#   HARVEST=<harvest folder> OUT=<dir> scripts/experiments/r59_ow_data.sh      # a queue job (triforce job run ...)
#
# OUT/trajectories/<family>/<state>~rule<seed>: unhit rule tracks from the seed state's reset (the start a curriculum
#   track must have: `r40_tracks.py audit`), two in the route's layout and two in the door's other reachable layouts
#   (as the explorer's `~c<cycle>` tracks), for `r40_tracks.py compose --add OUT/trajectories`; the door's old tracks
#   are then removed from the composed folder (0x17's explorer track and round 29's ladder-17 tracks teach the
#   models' line; ~/zelda/research/ow-hits/README.md "The data phase").
# OUT/demos/r59-<rule>-seed.npz: the unhit won runs' rows from the seed state with the task's draws (150 runs);
# OUT/demos/r59-<rule>-arrivals.npz: from HARVEST's arrivals at the door (150 runs; the harvest of the model the
#   generation's `arrivals_from` names).
# OUT/<rule>.<kind>.log and .json: each run's hits, hearts, frames and ending.
set -uo pipefail
source "$(dirname "$0")/../job.sh"
require_job "$0" "$@"
cd "$(dirname "$0")/../.."
: "${HARVEST:?HARVEST=<a harvest folder with <family>/<door>_h*.state>}" "${OUT:?OUT=<output folder>}"
RULES=${RULES:-"ox17-owner dock-55 dock-3f safe-55 safe-38 safe-5d ox27-flush"}
mkdir -p "$OUT/trajectories" "$OUT/demos"
family() { .venv/bin/python - "$1" <<'EOF'
import sys
sys.path.insert(0, 'scripts/experiments')
import r59_ow_hits
from triforce import entry_states
print(entry_states.route_steps('d3first')[r59_ow_hits.STEPS[sys.argv[1]]].specialist)
EOF
}
for rule in $RULES; do
  fam=$(family "$rule") || exit 1
  echo "$rule tracks-route --hearts reset --layout route --runs 8 --first-seed 1100 --per-state 2 --max-loss 0 --tracks $OUT/trajectories/$fam"
  echo "$rule tracks-valid --hearts reset --layout valid --runs 8 --first-seed 1200 --per-state 2 --max-loss 0 --tracks $OUT/trajectories/$fam"
  echo "$rule seed --hearts family --runs 150 --first-seed 2000 --out $OUT/demos/r59-$rule-seed.npz"
  echo "$rule arrivals --arrivals $HARVEST --hearts own --runs 150 --first-seed 3000 --out $OUT/demos/r59-$rule-arrivals.npz"
done | xargs -P "${PAR:-12}" -L 1 bash -c '
  rule=$0 kind=$1; shift 1
  .venv/bin/python scripts/experiments/r59_ow_hits.py $rule "$@" --stats "'"$OUT"'/$rule.$kind.json" \
    > "'"$OUT"'/$rule.$kind.log" 2>&1 || echo "FAILED $rule $kind"'
