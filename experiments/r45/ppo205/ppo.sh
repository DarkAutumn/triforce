#!/bin/bash
# PPOPrep205: 2.0.5.0's PPO arms (plan phase ppo; ~/zelda/research/ppo-205/README.md), 2.0.4's ppo.sh and
# train_arm.sh (~/git/triforce-gen48/target/ppo/) for this generation. Every command runs from the frozen worktree WT;
# the files go under O.
#
#   ppo.sh harvest TAG [all|fresh]     TAG's whole-game arrivals from its official replays -> $O/arrivals-TAG[-all|-fresh]:
#                                      (none) seeds 0-999, at most 300 a door (the arms' starts, 2.0.4's harvest);
#                                      `all` the same games, every arrival (D0's pool); `fresh` seeds 1000-1999, every
#                                      arrival (the judging segments and door reads: no arm starts from them)
#   ppo.sh select TAG                  D0's pool -> $O/tasks/d0-pool-TAG.txt: 5x24 E's arrivals with 0-3 bombs (from
#                                      `all`), and at 7x1c W and 7x39 S exactly D's states
#   ppo.sh tasks ARM                   the arm's overlays and arguments (--load included) from FROM's harvest ->
#                                      $O/tasks/ARM/, $O/tasks/ARM.args (ppo_tasks.py: refuses M15's rehearsal)
#   ppo.sh preflight ARM               P7: training_inputs.py --plays (every --families key), training_starts.py report
#   ppo.sh cmd ARM RUN SEED [extra]    the training's command line -> $O/tasks/RUN.cmd (nothing runs)
#   ppo.sh card ARM...                 the P7 card, run inside a queue job (`ppo.sh job card ... bash $P/ppo.sh card G ...`):
#                                      preflight of each arm, the recipe lab.train would record for each ARM-s1 and for
#                                      the first arm's s2 (against its s1, nothing excepted), every refusal before
#                                      training included, without training; with D listed, D-s1 against D0-s1
#                                      (d-except.txt: D is D0's twin)
#   ppo.sh train ARM RUN SEED DESC [extra]   one training seed (a queue job, detached)
#   ppo.sh measure TAG                 $NAME/TAG's 300-run chains, 18 scopes and the whole game, seeds 1000-1299 (3 jobs)
#   ppo.sh arrivals TAG                $NAME/TAG from the student's fresh arrivals: post-d2, d5, post-d5, d7, d8, 300 runs
#                                      each, and the doors 5x65 E, 5x24 E, 7x1b W, 8x3e S, 1000 runs each (1 job)
#   ppo.sh reads TAG [BASE]            TAG against BASE (the student) -> $O/reads/TAG.md: paired.py, rooms.py, and
#                                      arm_read.py on the scopes, the fresh-arrival scopes and the doors (paired ± SE)
#   ppo.sh pick TAG                    TAG's official fresh set against the student's, on 1000-1999 and 1300-1999
#   ppo.sh probe RUN IT                lab.watch --probe $NAME/RUN@itIT (priority 1)
#   ppo.sh done RUN UNIT               wait for the training, its health and watch, then measure and arrivals
#   ppo.sh official TAG FIRST [RUNS]   RUNS (1000) whole games from power on from seed FIRST, replays
#   ppo.sh job SUBTASK DESC CMD...     any other command from WT
#
# The arms (README "The arms"): G goriya; D0 boss-digdogger with 5x24's low-bomb arrivals (the D5 arm); D the same
# with every 5x24 arrival (D0's control, its twin); K darknut (conditional); U the winners' families together
# (UNION=fam,fam...; FROM=the best winning seed; USELECT=FAMILY=LIST when D0's pool carries over). Every arm's families
# are free (teacher weight 0), the rest rehearsed (ppo_tasks.py). W (gibdo) was dropped for 2.0.5.0 (the owner).
#
# Environment: WT (required: the frozen worktree; on the command line, never exported); STUDENT (default
# gen5-one/c1-768: stage 2's pick; NAME is its family, every arm a run of it); FROM (default the student's run id: the
# run an arm loads, whose harvest it starts from; U's best winning seed); S2 (stage 2's folder: the student's official
# sets, chains and cache2); CACHE (default $S2/data/cache2); TEACHERS (gen5-teachers); DEMOS (261214-gen11), TRAJ
# (261214-gen14): the data line of stage 1; O (output root); AGENT (PPORun205); ITEM, SHORT (priority 1), TIMEOUT (the queue).
# The dry run's overrides: LOAD (the stand-in), HDIR/HALL/HMODEL/HCHAIN (a stand-in harvest, its model, its chain),
# NAME, PAR; ASET, ARUNS, DRUNS (`arrivals`' set and runs).
set -e
P=$(dirname "$(readlink -f "$0")")
O=${O:-/home/leculver/git/triforce-ppo-205/target/ppo-205}
S2=${S2:-/home/leculver/git/triforce-s2prep-205/target/s2-205}
STUDENT=${STUDENT:-gen5-one/c1-768}
NAME=${NAME:-${STUDENT%%/*}}
TAG0=${STUDENT#*/}
FROM=${FROM:-$TAG0}
CACHE=${CACHE:-$S2/data/cache2}
TEACHERS=${TEACHERS:-gen5-teachers}
AGENT=${AGENT:-PPORun205}
: "${WT:?run as WT=/home/leculver/git/triforce-genNN ppo.sh ... (on the command line, never exported)}"
cd $WT
mkdir -p $O/chains $O/reads $O/tasks $O/preflight/recipes $O/official $O/logs
PY=.venv/bin/python
T=~/git/triforce/.venv/bin/triforce
J() { $T job run --agent $AGENT --task ${TASK:-2.0.5.0} --subtask "$1" --desc "$2" --detach \
        ${ITEM:+--item $ITEM} ${SHORT:+--priority 1} ${TIMEOUT:+--timeout $TIMEOUT} -- "${@:3}" 2>&1 | tail -3; sleep 3; }
one() { $PY scripts/experiments/r52_one_team.py "$1" --base 2.0.2.0; }    # s2.sh's `one`: the network in every group
# a run's official set (FIRST = 0: the starts' games; 1000: fresh): the student's is stage 2's, an arm's our own
official_of() { [ "$1" = $TAG0 ] && echo $S2/official/$1-$2 || echo $O/official/$1-$2; }
arm_keys() { case $1 in
  G) echo goriya ;; D|D0) echo boss-digdogger ;; K) echo darknut ;;
  U) echo ${UNION:?UNION=family,family,... the winning arms\' families} ;;
  *) echo "unknown arm $1" >&2; exit 2 ;; esac; }
arm_extra() { case $1 in
  D0) echo "--select boss-digdogger=$O/tasks/d0-pool-$FROM.txt" ;;
  U) [ -n "$USELECT" ] && echo "--select $USELECT" ;;
  esac; true; }
# 2.0.4's recipe (README "The recipe"): 100 iterations, the critic at 0.05, rehearsal x3 of stage 2's cache2,
# P20 / 16384, the curriculum off, the tasks' demonstrations off, a checkpoint every 10. --load is the arm's .args'.
cmdline() {   # ARM RUN SEED [extra] -> CMD
  local arm=$1 r=$2 seed=$3; shift 3
  [ -f $O/tasks/$arm.args ] || { echo "no $O/tasks/$arm.args: ppo.sh tasks $arm first" >&2; exit 1; }
  read -ra A < $O/tasks/$arm.args
  CMD=($PY -m triforce.lab.train --name $NAME --run-id $r --team $TEACHERS
       --data trajectories=${TRAJ:-261214-gen14} --data demos=${DEMOS:-261214-gen11}
       --state-route d3first --aux hit=hit:0.5 --try-others 4:0.25
       --rehearse $CACHE --rehearse-coeff 3 --iterations 100
       --parallel ${PAR:-20} --steps-per-update 16384 --no-task-demos --checkpoint-every 10 --teacher-coeff 1.0
       --teacher-hold 100 --teacher-fade 0 --no-curriculum --vf-coeff 0.05 --seed $seed
       ${ALLOW:+--allow-unhealthy-teacher $ALLOW} "${A[@]}" "$@")
  printf '%q ' "${CMD[@]}" > $O/tasks/$r.cmd; echo >> $O/tasks/$r.cmd; }
SCOPES_A='full:-:24 d3:3_7cs_0:24 post-d3:0_74c_0:53 d4:4_71s_0:53 post-d4:0_45c_0:79 d1:1_73s_0:79 post-d1:0_37c_v2_0:105 d2:2_7ds_0:105 post-d2:0_3cc_0:145'
SCOPES_B='d5:5_76s_0:145 post-d5:0_0bc_0:178 d7:7_79s_0:178 post-d7:0_42c_0:213 d6:6_79s_0:213 post-d6:0_22c_0:229 d8:8_7es_0:229 post-d8:0_6dc_0:- d9:9_76s_0:-'
SCOPES_ARR='post-d2:0_3cc_0:145 d5:5_76s_0:145 post-d5:0_0bc_0:178 d7:7_79s_0:178 d8:8_7es_0:229'
DOORS='5_65e 5_24e 7_1bw 8_3es'   # 5x65's first pass (the bag, read only), Digdogger, 7x1b's Goriyas, 8x3e's N exit
chains() {   # scopes runs seed tag [arrivals set] -> --chain arguments (s2.sh's; Dungeon 9's two scopes with replays)
  local out=() suffix= set=$5
  [ -n "$set" ] && suffix=-arrivals
  for s in $1; do IFS=: read f from stop <<<"$s"
    a="--runs $2 --first-seed $3 --act model --route d3first --clips on --parallel 10"
    [ "$from" != - ] && a="$a --from $from"; [ "$stop" != - ] && a="$a --stop-at step:$stop"
    [ -n "$set" ] && a="$a --arrivals $set"
    r=""; case $f in d9|post-d8) r="--state path --replays $O/chains/$4-$f-r";; esac
    out+=(--chain "$f$suffix: $a $r --output $O/chains/$4-$f$suffix.jsonl"); done
  printf '%s\0' "${out[@]}"; }
doors() {   # the door reads: each door from the arrivals there, to the next route step -> door-DOOR:STATE:STEP
  $PY - $DOORS <<'EOF'
import sys
from triforce._native import route_steps
from triforce.arrivals import door_of_step
steps = {door_of_step(s): i for i, s in enumerate(route_steps('d3first'))}
print(' '.join(f"door-{d}:{d}_0:{steps[d] + 1}" for d in sys.argv[1:]))
EOF
}
cmd=$1
case $cmd in
harvest) tag=$2; kind=$3
  first=0; per=300; out=$O/arrivals-$tag
  case $kind in all) per=0; out=$out-all;; fresh) first=1000; per=0; out=$out-fresh;; '') ;; *) echo "harvest TAG [all|fresh]" >&2; exit 2;; esac
  TIMEOUT=${TIMEOUT:-3h} J arrivals-$tag${kind:+-$kind} "PPO: $NAME/$tag's whole-game arrivals from its power-on replays (seeds $first+), $per a door (0: all)" \
    $PY -m triforce.arrivals harvest --model $NAME/$tag --replays $(official_of $tag $first)-r --per-door $per --out $out --jobs 10 ;;
select) tag=$2
  $PY $P/select_arrivals.py ${HALL:-$O/arrivals-$tag-all}/boss-digdogger ${HCHAIN:-$(official_of $tag 0)-route-po.jsonl} \
    --door 5_24e:0-3 --door 7_1cw --door 7_39s --same-as ${HDIR:-$O/arrivals-$tag}/boss-digdogger --out $O/tasks/d0-pool-$tag.txt ;;
tasks) arm=$2; keys=$(arm_keys $arm)
  rm -rf $O/tasks/$arm $O/tasks/$arm.args
  $PY $P/ppo_tasks.py $WT $keys $O/tasks/$arm ${HDIR:-$O/arrivals-$FROM} 0.67 ${HMODEL:-$NAME/$FROM} --team $TEACHERS \
    --cache $CACHE --load ${LOAD:-$NAME/$FROM} ${HMODEL:+--stand-in} --free $keys $(arm_extra $arm)
  cat $O/tasks/$arm/*.yaml ;;
preflight) arm=$2   # the arm's --families -> plays-ARM.md, starts-ARM.md (P7, P1)
  read -ra A < $O/tasks/$arm.args
  plays=(); fams=(); on=
  for x in "${A[@]}"; do case $x in --families) on=1;; --*) on=;; *) [ -n "$on" ] && { plays+=(--plays "$x"); fams+=("${x%%=*}"); };; esac; done
  $PY scripts/training_inputs.py --tree . "${plays[@]}" --out $O/preflight/plays-$arm.md
  # training_starts reads the tree's own task files (not the overlays): its start-rule errors are the tree's default
  # harvested folder's (as in 2.0.4); its P1 tables read the seed share's draws against FROM's whole games
  $PY scripts/training_starts.py report --train new=tree:. --arrivals own=${HCHAIN:-$(official_of $FROM 0)-route-po.jsonl} \
    --family "${fams[@]}" --out $O/preflight/starts-$arm.md || echo "training_starts: start-rule errors of the tree's tasks (above)" ;;
cmd) cmdline "${@:2}"; cat $O/tasks/$3.cmd ;;
card) shift
  for a in "$@"; do echo "== preflight $a"; bash $P/ppo.sh preflight $a; done
  for a in "$@"; do r=${a,,}-s1; cmdline $a $r 10001; echo "== recipe $r"
    $PY $P/recipe_dry.py build $O/preflight/recipes/$r.json -- "${CMD[@]:3}"; done
  a=${1,,}; cmdline $1 $a-s2 10002   # wave.sh adds --same-recipe-as s1; recipe_dry compares the two recipes
  $PY $P/recipe_dry.py build $O/preflight/recipes/$a-s2.json -- "${CMD[@]:3}"
  echo "== $a-s2 against $a-s1 (nothing excepted)"
  $PY $P/recipe_dry.py compare $O/preflight/recipes/$a-s2.json $O/preflight/recipes/$a-s1.json || echo "S2 DIFFERS FROM S1"
  case " $* " in *" D "*)
    echo "== d-s1 against d0-s1 (the twin: refused unless only d-except.txt's keys differ)"
    $PY $P/recipe_dry.py compare $O/preflight/recipes/d-s1.json $O/preflight/recipes/d0-s1.json \
      --except "$(cat $P/d-except.txt)" || echo "D'S TWIN CHECK FAILS";; esac ;;
train) arm=$2; r=$3; seed=$4; d=$5; shift 5
  cmdline $arm $r $seed "$@"
  $T job run --agent $AGENT --task ${TASK:-2.0.5.0} --subtask train-$r --desc "PPO: $d" ${ITEM:+--item $ITEM} --detach \
    --timeout ${TIMEOUT:-4h} -- "${CMD[@]}" 2>&1 | grep -o "tfjob[^;]*" | head -1 ;;
measure) tag=$2; team=$(one $NAME/$tag)
  mapfile -d '' A < <(chains "$SCOPES_A" 300 1000 ppo-$tag)
  mapfile -d '' B < <(chains "$SCOPES_B" 300 1000 ppo-$tag)
  J chains-$tag-A "PPO: $tag on D3-D2 scopes, 300 runs, seeds 1000-1299" $PY -m triforce.cli eval-batch ppo-$tag-A --team "$team" --allow-unplayed --parallel 10 --no-report "${A[@]}"
  J chains-$tag-B "PPO: $tag on D5-D9 scopes, 300 runs, seeds 1000-1299" $PY -m triforce.cli eval-batch ppo-$tag-B --team "$team" --allow-unplayed --parallel 10 --no-report "${B[@]}"
  J route-$tag "PPO: $tag, the whole game from power on, 300 runs, seeds 1000-1299" $PY -m triforce.cli eval-batch ppo-$tag-route --team "$team" --parallel 10 --no-report --chain "route-po: --runs 300 --first-seed 1000 --act model --route d3first --clips on --power-on --parallel 10 --state path --replays $O/chains/ppo-$tag-route-po-r --output $O/chains/ppo-$tag-route-po.jsonl" ;;
arrivals) tag=$2; team=$(one $NAME/$tag); set=${ASET:-$O/arrivals-$TAG0-fresh}   # no arm trained on the fresh set
  mapfile -d '' R < <(chains "$SCOPES_ARR" ${ARUNS:-300} 1000 ppo-$tag $set)
  mapfile -d '' D < <(chains "$(doors)" ${DRUNS:-1000} 1000 ppo-$tag $set)
  J arrivals-$tag "PPO: $tag from $TAG0's fresh arrivals: 5 scopes at ${ARUNS:-300} runs, 4 doors at ${DRUNS:-1000}, seeds 1000+" $PY -m triforce.cli eval-batch ppo-$tag-arr --team "$team" --allow-unplayed --parallel 10 --no-report "${R[@]}" "${D[@]}" ;;
done) R=$2; U=$3
  $T job wait $U >/dev/null 2>&1 || true
  tail -3 ~/.local/state/triforce/detached/$U.log | cut -c1-300
  $PY -m triforce.lab.health $NAME/$R 2>&1 | tail -25 | cut -c1-300 | tee $O/reads/health-$R.txt
  $PY -m triforce.lab.watch $NAME/$R 2>&1 | cut -c1-400 > $O/reads/watch-$R.txt || true
  bash $P/ppo.sh measure $R
  bash $P/ppo.sh arrivals $R ;;
reads) tag=$2; base=${3:-$TAG0}
  bp=$O/chains/ppo-$base; [ -f $bp-d5.jsonl ] || bp=$S2/chains/s2-$base   # the student's chains are stage 2's
  ROOMS='5x65 5x26 5x47 5x05 5x37 5x64 5x24 5x25 7x1b 7x1a 7x19 7x49 7x59 7x29 7x1c 7x39 8x3e 8x4e 8x5e 3x59 3x5b 3x69 3x5c'
  { echo "# $tag beside $base (paired by seed; scopes 300 runs, seeds 1000-1299; doors 1000 runs)"; echo
    echo "## From the student's fresh arrivals (no arm trained on them): the targets and guards"; echo
    python3 $P/arm_read.py $O/chains/ppo-$tag $O/chains/ppo-$base --rooms $ROOMS \
      --scopes post-d2-arrivals d5-arrivals post-d5-arrivals d7-arrivals d8-arrivals \
      $(for d in $DOORS; do echo door-$d-arrivals; done)
    echo "## From the saved states and power on"; echo
    python3 $S2/paired.py $O/chains/ppo-$tag $bp
    python3 $S2/rooms.py $bp $O/chains/ppo-$tag --rooms $ROOMS 1x23 1x44 2x1e 2x5e 3x4d 7x0d
    python3 $P/arm_read.py $O/chains/ppo-$tag $bp --rooms $ROOMS
  } > $O/reads/$tag.md
  echo "wrote $O/reads/$tag.md" ;;
pick) tag=$2   # in-sample guard (M27): the arms were chosen on 1000-1299, so 1300-1999 is read apart
  new=$O/official/$tag-1000-route-po.jsonl; base=$S2/official/$TAG0-1000-route-po.jsonl
  { echo "# $tag's fresh official set against $TAG0's"; echo; echo "## seeds 1000-1999"; echo '```'
    python3 $S2/official.py $new $base --names "$tag" "$TAG0"; echo '```'; echo
    for f in $new $base; do python3 -c "import json,sys; [print(l, end='') for l in open(sys.argv[1]) if json.loads(l)['seed'] >= 1300]" $f > $O/official/.$(basename $f).1300; done
    echo "## seeds 1300-1999 (no arm was chosen or judged on them)"; echo '```'
    python3 $S2/official.py $O/official/.$(basename $new).1300 $O/official/.$(basename $base).1300 --names "$tag" "$TAG0"; echo '```'
  } > $O/reads/$tag-official.md
  echo "wrote $O/reads/$tag-official.md" ;;
probe) R=$2; it=$(printf '%06d' $3)
  SHORT=1 TIMEOUT=${TIMEOUT:-15m} J probe-$R-it$3 "PPO: lab.watch probe of $NAME/$R it$3" \
    $PY -m triforce.lab.watch --probe $NAME/$R@it$it ;;
official) tag=$2; first=$3; runs=${4:-1000}; team=$(one $NAME/$tag)
  J official-$tag-$first "PPO: $tag, whole game from power on, $runs runs, seeds $first+, replays" $PY -m triforce.cli eval-batch ppo-official-$tag-$first --team "$team" --parallel 10 --no-report --chain "route-po: --runs $runs --first-seed $first --act model --route d3first --clips on --power-on --parallel 10 --state path --replays $O/official/$tag-$first-r --output $O/official/$tag-$first-route-po.jsonl" ;;
job) J "$2" "$3" "${@:4}" ;;
*) echo "unknown command $cmd" >&2; exit 2 ;;
esac
