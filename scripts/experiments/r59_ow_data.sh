#!/bin/bash
# 2.0.5.0 (Overworld205): the overworld hit rooms' teacher data, recorded by scripts/experiments/r59_ow_hits.py's
# look-ahead rules on the generation's code (the action mask and observation the students train on).
#
#   HARVEST=<harvest folder> OUT=<dir> scripts/experiments/r59_ow_data.sh      # a queue job (triforce job run ...)
#
# OUT/trajectories/<family>/<state>~rule<seed>: four unhit rule tracks a door in the route's layout, from the seed
#   state's reset (the start a curriculum track must have: `r40_tracks.py audit`), for `r40_tracks.py compose --add
#   OUT/trajectories`; the door's old route-layout tracks are then removed from the composed folder (0x17's explorer
#   track and round 29's ladder-17 tracks teach the models' line; ~/zelda/research/ow-hits/README.md "The data
#   phase"). The doors' other-layout tracks (`~c<cycle>`) stay.
# OUT/demos/r59-<rule>-seed.npz: the unhit won runs' rows from the seed state with the task's draws (150 runs);
# OUT/demos/r59-<rule>-arrivals.npz: from HARVEST's arrivals at the door (150 runs; the harvest of the model the
#   generation's `arrivals_from` names: real hearts, bag and entry position).
# OUT/<rule>.<kind>.log and .json: each run's hits, hearts, frames and ending.
# Exits 1 when a rule failed or wrote fewer than four tracks or either demonstration file.
set -uo pipefail
source "$(dirname "$0")/../job.sh"
require_job "$0" "$@"
cd "$(dirname "$0")/../.."
: "${HARVEST:?HARVEST=<a harvest folder with <family>/<door>_h*.state>}" "${OUT:?OUT=<output folder>}"
# ox27-flush is left out: flush with the river 0x27's Zora holds the teacher ~150 frames longer than the models' line
# (~/zelda/research/ow-hits/README.md "The choice for each step"); RULES="... ox27-flush" records it all the same.
RULES=${RULES:-"ox17-owner dock-55 dock-3f safe-55 safe-38 safe-5d"}
mkdir -p "$OUT/trajectories" "$OUT/demos"
# rule -> "family state" (the route step's specialist and seed state, r59_ow_hits.STEPS).
declare -A DOOR
while read -r rule fam state; do DOOR[$rule]="$fam $state"; done < <(.venv/bin/python - $RULES <<'EOF'
import sys
sys.path.insert(0, 'scripts/experiments')
import r59_ow_hits
from triforce import entry_states
steps = entry_states.route_steps('d3first')
for rule in sys.argv[1:]:
    step = steps[r59_ow_hits.STEPS[rule]]
    print(rule, step.specialist, step.filename(0)[:-len('.state')])
EOF
)
for rule in $RULES; do
  [ -n "${DOOR[$rule]:-}" ] || { echo "no route step for $rule" >&2; exit 1; }
done
for rule in $RULES; do
  read -r fam _ <<< "${DOOR[$rule]}"
  echo "$rule tracks --hearts reset --layout route --runs 16 --first-seed 1100 --per-state 4 --max-loss 0 --tracks $OUT/trajectories/$fam"
  echo "$rule seed --hearts family --runs 150 --first-seed 2000 --out $OUT/demos/r59-$rule-seed.npz"
  echo "$rule arrivals --arrivals $HARVEST --hearts own --runs 150 --first-seed 3000 --out $OUT/demos/r59-$rule-arrivals.npz"
done | xargs -P "${PAR:-12}" -L 1 bash -c '
  rule=$0 kind=$1; shift 1
  .venv/bin/python scripts/experiments/r59_ow_hits.py $rule "$@" --stats "'"$OUT"'/$rule.$kind.json" \
    > "'"$OUT"'/$rule.$kind.log" 2>&1 || { echo "FAILED $rule $kind" >&2; exit 1; }'
status=$?
for rule in $RULES; do
  read -r fam state <<< "${DOOR[$rule]}"
  tracks=$(find "$OUT/trajectories/$fam" -maxdepth 1 -name "$state~rule1[1-9]*" -type d 2>/dev/null | wc -l)
  [ "$tracks" -ge 4 ] || { echo "$rule: $tracks tracks of $state, not 4" >&2; status=1; }
  for kind in seed arrivals; do
    [ -f "$OUT/demos/r59-$rule-$kind.npz" ] || { echo "$rule: no $kind demonstrations" >&2; status=1; }
  done
done
exit $status
