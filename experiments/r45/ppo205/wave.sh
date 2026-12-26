#!/bin/bash
# PPOPrep205: one wave of PPO arms (2.0.4's wave2.sh and solo.sh in one). Never more than two PPO trainings at once,
# across every wave.sh running: each training holds one of two slot locks ($O/logs/train-slot-{1,2}.lock) from its
# launch to its end, so a wave started while another trains waits for a free slot.
#
#   wave.sh ARM "DESC"                    one arm alone: seeds 10001 and 10002 side by side, s2 --same-recipe-as s1
#   wave.sh ARM TWIN "DESC" "TWIN_DESC"  an arm and its twin: ARM-s1 and TWIN-s1 side by side (TWIN
#                                         --same-recipe-as ARM-s1 --except $P/<twin>-except.txt), each s1's end
#                                         launching its s2 (seed 10002; the twin's s2 also --same-recipe-as ARM-s1)
#
# For every run: lab.watch --follow into reads/, the probes at it10, 30, 50, 70, 90 and 100 (priority 1, one at a time
# across runs: flock), then `ppo.sh done` (health, watch, the 300-run chains, the fresh-arrival scopes and doors). Run
# under nohup from anywhere, with ppo.sh's environment (WT required; FROM for U); the arms' overlays first (`ppo.sh
# tasks ARM`: they hold --load). The arm items are never linked to jobs (2.0.4: a linked job's end checks its item
# off).
P=$(dirname "$(readlink -f "$0")")
O=${O:-/home/leculver/git/triforce-ppo-205/target/ppo-205}
: "${WT:?WT=/home/leculver/git/triforce-genNN wave.sh ...}"
STUDENT=${STUDENT:-gen5-one/c1-768}
NAME=${NAME:-${STUDENT%%/*}}
RUNS=/home/leculver/triforce-shared/runs/$NAME
T=~/git/triforce/.venv/bin/triforce
log() { echo "$(date +%H:%M:%S) $*"; }
export WT O STUDENT NAME
unset ITEM

probes() {   # RUN: the six probes, one short job at a time across every run of the wave
  local r=$1 it
  for it in 10 30 50 70 90 100; do
    until [ -f $RUNS/$r/checkpoints/it$(printf %06d $it)/ckpt.pt ] || [ -f $O/logs/$r.trained ]; do sleep 60; done
    [ -f $RUNS/$r/checkpoints/it$(printf %06d $it)/ckpt.pt ] || { log "$r: no it$it checkpoint"; continue; }
    (
      flock 9
      u=$(bash $P/ppo.sh probe $r $it | grep -o "tfjob[^;]*" | head -1)
      log "probe $r it$it: $u"
      $T job wait $u >/dev/null 2>&1
      grep -h "HEALTH\|PROBE" ~/.local/state/triforce/detached/$u.log | cut -c1-400 >> $O/reads/probes-$r.txt
    ) 9>/tmp/ppo205-probe.lock
  done
}

if [ "$1" = _train ]; then   # (inside a slot) RUN ARM SEED DESC [extra]: launch, write the unit, wait for its end
  r=$2; shift
  u=$(bash $P/ppo.sh train $2 $1 $3 "$4" "${@:5}")
  echo "$u" > $O/logs/$r.unit
  [ -n "$u" ] && $T job wait $u >/dev/null 2>&1
  exit 0
fi

slot() {   # CMD...: run CMD holding one of the two training slots (waits for one; flock -o: CMD's children don't hold it)
  local s rc
  while :; do
    for s in 1 2; do
      rc=0; flock -o -n -E 75 $O/logs/train-slot-$s.lock "$@" || rc=$?
      [ $rc -ne 75 ] && return $rc
    done
    sleep 30
  done
}

run() {   # RUN ARM SEED DESC [extra]: launch in a slot, follow, probe, then measure
  local r=$1 a=$2 seed=$3 d=$4; shift 4
  local u
  rm -f $O/logs/$r.unit
  slot bash $P/wave.sh _train $r $a $seed "$d" "$@" &
  local held=$!
  until [ -f $O/logs/$r.unit ]; do sleep 20; done
  u=$(cat $O/logs/$r.unit)
  log "launched $r: $u"
  [ -n "$u" ] || { log "$r: no unit"; touch $O/logs/$r.trained; return 1; }
  sleep 30; grep -v "^\[health\]" ~/.local/state/triforce/detached/$u.log | tail -5 | cut -c1-300
  until [ -f $RUNS/$r/run.json ] || ! $T job list 2>/dev/null | grep -q "$u\|train-$r"; do sleep 30; done
  (until [ -f $RUNS/$r/metrics.jsonl ] || [ -f $O/logs/$r.trained ]; do sleep 30; done
   cd $WT && .venv/bin/python -m triforce.lab.watch $NAME/$r --follow --interval 120 > $O/reads/watch-follow-$r.txt 2>&1) &
  probes $r &
  wait $held
  touch $O/logs/$r.trained
  log "$r training ended: $(tail -1 ~/.local/state/triforce/detached/$u.log | cut -c1-200)"
  bash $P/ppo.sh done $r $u
  wait
}

started() {   # RUN: wait for its run.json; false when its training ended without one
  until [ -f $RUNS/$1/run.json ] || [ -f $O/logs/$1.trained ]; do sleep 20; done
  [ -f $RUNS/$1/run.json ]
}

if [ $# -le 2 ]; then
  A=$1; b=${A,,}; D=$2
  run $b-s1 $A 10001 "$D, seed 10001" &
  started $b-s1 || { log "$b-s1 never started"; wait; exit 1; }
  run $b-s2 $A 10002 "$D, seed 10002" --same-recipe-as $NAME/$b-s1 &
  wait
  log "arm $A done"
  exit 0
fi
A=$1; TW=$2; D=$3; TD=$4
b=${A,,}; t=${TW,,}
EXC=$(cat $P/$t-except.txt)
run $b-s1 $A 10001 "$D, seed 10001" &
started $b-s1 || { log "$b-s1 never started: no twin"; wait; exit 1; }
run $t-s1 $TW 10001 "$TD, seed 10001" --same-recipe-as $NAME/$b-s1 --except "$EXC" &
( until [ -f $O/logs/$b-s1.trained ]; do sleep 60; done
  run $b-s2 $A 10002 "$D, seed 10002" --same-recipe-as $NAME/$b-s1 ) &
( until [ -f $O/logs/$t-s1.trained ]; do sleep 60; done
  run $t-s2 $TW 10002 "$TD, seed 10002" --same-recipe-as $NAME/$b-s1 --except "$EXC" ) &
wait
log "wave $A/$TW done"
