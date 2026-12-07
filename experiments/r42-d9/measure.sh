#!/bin/bash
# 2.0.3.0 (D9x86, Dec 7): the Dungeon 9 continuations' measurement, from the frozen worktree WT, as queue jobs.
#   measure.sh WT baseline    gen3-teachers on seeds 1300-1599: D9 from its entrance and from D8's triforce, and the
#                             whole route (its D6 and the reach of 9:0x76): the paired reference for both arms
#   measure.sh WT patra       gen3-teachers + patra@d3first=gen3-patra/c1: the two D9 chains; P11 of c1 beside s1b
#   measure.sh WT wizzrobe    the patra team + @wizzrobe=gen3-wizzrobe/c1 (PATRA=none: without patra c1): the two D9
#                             chains and the whole route; P11 of c1 beside s2 on every start (Dungeon 6's included)
#   measure.sh WT ganon       the team so far + @ganon=gen3-ganon/c2: the two D9 chains; P11 of c2 beside s1-c1
# Chains: 300 runs each, seeds 1300-1599, the models alone, clips on, every run recorded (--replays: the deaths and
# hits read by target/d9x86/hits.py). Judged against 83/300 (9_76s_0) and 65/300 (0_6dc_0) of seeds 1000-1299 and,
# paired, against the baseline's. P11 (docs/training-preflight.md): health, then 100 episodes a start, seed 10000, on
# the family's own task (specialists/d3first/<family>.yaml), the shipped teacher read the same way from WT.
set -e
wt=$1; arm=$2
WT=/home/leculver/git/triforce-$wt
O=/home/leculver/git/triforce-d9x86/target/d9x86/m
J=/home/leculver/git/triforce/.venv/bin/triforce
mkdir -p $O
cd $WT
TEAM=gen3-teachers
# Both of a family's d3first slots: from the route's `own_models_until` (the sword) on, so every Level 9 room, the
# `:late` slot plays (docs/data-layout.md "Which slot plays a room"); `+@GROUP=` fills both, a family override only
# the one it names (patra c1's first chains, Dec 7, named `patra@d3first` alone and played s1b throughout).
[ "${PATRA:-c1}" = c1 ] && [ "$arm" != baseline ] && TEAM="$TEAM+patra@d3first=gen3-patra/c1+patra@d3first:late=gen3-patra/c1"
[ "$arm" = wizzrobe ] || [ "$arm" = ganon ] && [ "${WIZZROBE:-c1}" = c1 ] && TEAM="$TEAM+@wizzrobe=gen3-wizzrobe/c1"
[ "$arm" = ganon ] && TEAM="$TEAM+@ganon=gen3-ganon/c2"
a="--runs 300 --first-seed 1300 --act model --route d3first --parallel 10"
chains=(--chain "d9: $a --from 9_76s_0 --output $O/$arm-d9.jsonl --replays $O/$arm-d9-r"
        --chain "post-d8: $a --from 0_6dc_0 --output $O/$arm-post-d8.jsonl --replays $O/$arm-post-d8-r")
case $arm in baseline|wizzrobe)
  chains+=(--chain "route: $a --state path --output $O/$arm-route.jsonl --replays $O/$arm-route-r");; esac
$J job run --agent D9x86 --task D9 --subtask "chains-$arm" --detach \
  --desc "D9x86: $arm chains on seeds 1300-1599 (D9, post-D8$( [ ${#chains[@]} -gt 4 ] && echo ', whole route'))" -- \
  .venv/bin/triforce eval-batch "d9x86-$arm" --team "$TEAM" --parallel 10 --no-report "${chains[@]}"
read_p11() {   # FAMILY NEW OLD
  for run in $2 $3; do
    $J job run --agent D9x86 --task D9 --subtask "p11-$1-${run//\//-}" --detach \
      --desc "D9x86: P11 read of $run on $1@d3first, 100 a state, seed 10000" -- \
      .venv/bin/python -m triforce.evaluate --specialist specialists/d3first/$1.yaml --checkpoint $run \
      --episodes-per-state 100 --seed 10000 --parallel 8 --output $O/p11-$1-${run//\//-}.json
  done
}
case $arm in
  patra) .venv/bin/python -m triforce.lab.health gen3-patra/c1; read_p11 patra gen3-patra/c1 gen3-others/s1b;;
  wizzrobe) .venv/bin/python -m triforce.lab.health gen3-wizzrobe/c1; read_p11 wizzrobe gen3-wizzrobe/c1 gen3-wizzrobe/s2;;
  ganon) .venv/bin/python -m triforce.lab.health gen3-ganon/c2; read_p11 ganon gen3-ganon/c2 gen3-ganon/s1-c1;;
esac
echo "team: $TEAM; outputs in $O"
