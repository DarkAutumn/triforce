#!/bin/bash
# 2.0.3.0 (D9x86, Dec 7): the Dungeon 9 continuations, from the frozen worktree WT (cut by the lead after d9x86's
# heart table and ow85's `harvested_from`; each task names its harvest by `harvested_snapshot`), one at a time:
#   launch.sh WT patra [--probe]       gen3-patra/c1     patra@d3first alone from gen3-others/s1b, 600 iterations
#   launch.sh WT wizzrobe [--probe]    gen3-wizzrobe/c1  from gen3-wizzrobe/s2, Dungeon 6 kept, 900 iterations
#   launch.sh WT ganon [--probe]       gen3-ganon/c2     from gen3-ganon/s1-c1, 500 iterations (if time remains)
# Each is its teacher's recipe (--same-recipe-as) but for the task (experiments/r42-d9/<arm>.yaml: half the resets
# from gen3-teachers' arrivals), the load, the iterations and the run's tasks named one by one (--families with the
# group file's network, as the group's own run had it). Clips on, no staged kills (the generation), training seeds
# from 10000. --probe runs it in the foreground with a --same-recipe-as that excepts nothing: it is refused before
# anything trains or any run folder is made, and prints every key the run changes from its teacher's (read them
# before the real launch).
set -e
wt=$1; arm=$2; probe=$3
cd /home/leculver/git/triforce-$wt
# The group file's network, its --arch-config in the key order the stage-1 runs recorded (a string compared as such).
NET=(--arch hitnet --aux hit=hit:0.5 --try-others 4:0.25 --state-route d3first
     --arch-config '{"feed": true, "hidden_dim": 768, "room": true, "tokens": ["type", "features", "rel", "threat", "chase", "shooter", "wizzrobe"]}')
# What patra's probe on gen44 listed (the lead, Dec 7): the code and data, the tasks (the group's other families gone,
# the three harvested lines), the load and the iterations, the tasks named one by one instead of the group, the
# network's source (command line, not the group file).
EXCEPT=code,data,task,arguments.load,arguments.iterations,training.iterations,arguments.checkpoint_every,arguments.families,arguments.group,networks.student.sources,networks.warm_start
case $arm in
  patra)    name=gen3-patra; run=c1; key=patra@d3first; load=gen3-others/s1b; seed=10001
            size=(--parallel 10 --steps-per-update 8192 --iterations 600 --checkpoint-every 60)
            EXCEPT=$EXCEPT,arguments.shares
            desc="patra@d3first alone from gen3-others/s1b: hearts priced in L9, half gen3-teachers arrivals, 600 it";;
  wizzrobe) name=gen3-wizzrobe; run=c1; key=wizzrobe@d3first; load=gen3-wizzrobe/s2; seed=10002
            size=(--parallel 20 --steps-per-update 16384 --iterations 900 --checkpoint-every 90)
            desc="wizzrobe from gen3-wizzrobe/s2, D6 kept: hearts priced in L9, half gen3-teachers arrivals, 900 it";;
  ganon)    name=gen3-ganon; run=c2; key=ganon@d3first; load=gen3-ganon/s1-c1; seed=10003
            size=(--parallel 8 --steps-per-update 4096 --iterations 500 --checkpoint-every 50)
            desc="ganon from gen3-ganon/s1-c1: half gen3-teachers arrivals at 9x42, 500 it";;
  *) echo "arm: patra, wizzrobe or ganon"; exit 2;;
esac
cmd=(.venv/bin/python -m triforce.lab.train --name $name --run-id $run --families "$key=experiments/r42-d9/$arm-${run}.yaml"
     --load $load --seed $seed "${NET[@]}" "${size[@]}" --same-recipe-as $load)
if [ "$probe" = --probe ]; then
  /home/leculver/git/triforce/.venv/bin/triforce job run --agent D9x86 --task D9 --subtask "probe-$arm" --priority 1 \
    --timeout 15m --desc "D9x86: recipe probe of $name/$run against $load (refused before training)" -- "${cmd[@]}" --except ''
  exit
fi
/home/leculver/git/triforce/.venv/bin/triforce job run --agent D9x86 --task D9 --subtask "$name-$run" --detach \
  --desc "D9x86: $desc" -- "${cmd[@]}" --except "$EXCEPT"
