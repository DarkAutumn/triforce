#!/bin/bash
# PPOPrep205: the dry run of every arm's launch on a stand-in network, before 2.0.5.0's student exists (README
# "The dry run"). Nothing trains past one iteration. From this worktree (WT), output under $O (target/ppo-205/dry):
#
#   dry.sh harvest   a stand-in harvest: gen5-teachers' 300 whole games from power on (stage 1's team chains, seeds
#                    1000-1299, their replays) through `triforce.arrivals harvest`, the command the student's takes
#   dry.sh card      (in a queue job) D0's pool, every arm's overlays on that harvest, U on all four families; then
#                    `ppo.sh card`: P7 (plays, starts) for each, the recipe lab.train would record for each s1 and W's
#                    s2, and D0's twin check against D
#   dry.sh first     (in a queue job) each arm's real command line (PAR=8), killed after its first iteration; then the
#                    M15 guard: U from G's interrupted run refused without goriya, accepted with it (and trained one
#                    iteration); a --load with no run.json or distill.json refused
#   dry.sh reads     the judging chain (`ppo.sh arrivals`: 5 fresh-arrival scopes and 4 doors, few runs) played by the
#                    stand-in from the stand-in harvest (a queue job), for arm_read.py to read
#
# The stand-in: s2dry205-one/c1-768 (Stage2Prep205's dry-run student: action schema 5, split_swing stamped, the
# hitnet 768 of groups.yaml), loaded with --load; the harvest is gen5-teachers' (harvested_from gen5-teachers,
# --stand-in), the rehearsal stage 2's real cache (cache2 once it exists, else cache1: the same 35 keys and teachers).
set -e
P=$(dirname "$(readlink -f "$0")")
WT=/home/leculver/git/triforce-ppo-205
O=$WT/target/ppo-205/dry
S2=/home/leculver/git/triforce-s2prep-205/target/s2-205
TCH=/home/leculver/git/triforce-gen53/target/s1run205/chains/gen5-teachers-route-po
[ -n "$CACHE" ] || { CACHE=$S2/data/cache2; [ -f $CACHE/cache.json ] || CACHE=$S2/data/cache1; }
export WT O S2 CACHE AGENT=PPOPrep205 TASK=PPOPrep205-dry STUDENT=s2dry205-one/c1-768 NAME=ppo205dry-one \
  LOAD=s2dry205-one/c1-768 HDIR=$O/arrivals-teachers HALL=$O/arrivals-teachers HMODEL=gen5-teachers HCHAIN=$TCH.jsonl
PPO="bash $P/ppo.sh"
cd $WT
mkdir -p $O
case $1 in
harvest)
  EXPRESS=1 TIMEOUT=1h $PPO job dry-harvest "PPOPrep205: dry run's stand-in harvest, gen5-teachers' 300 whole games" \
    .venv/bin/python -m triforce.arrivals harvest --model gen5-teachers --replays $TCH-r --out $HDIR --jobs 8 ;;
card)
  {
  echo "== stand-in $LOAD, harvest $HDIR ($HMODEL), rehearsal $CACHE"
  $PPO select c1-768
  for a in W G D D0 K; do echo "== tasks $a"; $PPO tasks $a; done
  echo "== tasks U (all four)"; UNION=goriya,boss-digdogger,darknut,gibdo $PPO tasks U
  $PPO card W G D D0 K U
  } 2>&1 | tee $O/card.log ;;
first)
  first() {   # ARM RUN: the arm's command line at PAR=8, stopped (SIGTERM) after its first iteration's line
    local a=$1 r=$2 log=$O/first-$2.log
    PAR=8 $PPO cmd $a $r 10001 >/dev/null
    : > $log; bash -c "exec $(cat $O/tasks/$r.cmd)" > $log 2>&1 &
    local pid=$!
    until grep -q "^\[lab\] iter=1 " $log || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    kill -0 $pid 2>/dev/null && kill -TERM $pid
    local rc=0; wait $pid || rc=$?
    echo "== $r: exit $rc"; grep -E "^\[lab\] (store run|rehearsal|iter=1 )|refused|Error|error" $log | cut -c1-400 || true
  }
  { for a in W G D D0 K; do first $a dry1-${a,,}; done
    echo "== U from G's interrupted run without goriya (M15: must be refused)"
    LOAD=$NAME/dry1-g UNION=boss-digdogger,darknut $PPO tasks U >/dev/null && echo "NOT REFUSED" || echo "refused, as it must be"
    echo "== a --load with no run.json or distill.json (must be refused)"
    LOAD=$NAME/no-such-run UNION=gibdo $PPO tasks U >/dev/null && echo "NOT REFUSED" || echo "refused, as it must be"
    echo "== U from G's interrupted run, goriya free again"
    LOAD=$NAME/dry1-g UNION=goriya,boss-digdogger,darknut,gibdo $PPO tasks U >/dev/null
    grep -o -- "--load [^ ]*" $O/tasks/U.args
    first U dry1-u
  } 2>&1 | tee $O/first.log ;;
reads)
  NAME=s2dry205-one ASET=$HDIR ARUNS=20 DRUNS=40 EXPRESS=1 TIMEOUT=30m $PPO arrivals c1-768 ;;
*) echo "dry.sh harvest|card|first|reads" >&2; exit 2 ;;
esac
