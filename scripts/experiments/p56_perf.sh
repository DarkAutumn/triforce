#!/bin/bash
# Perf56 (Nov 28): where a training's time goes, the generation's two lab training kinds at their real shapes, a few
# iterations each, one express job a run, into this worktree's target/p56/models (never the store):
#
#     scripts/experiments/p56_perf.sh REP CONFIG...            (one express job a config)
#     SERIAL=1 scripts/experiments/p56_perf.sh REP CONFIG...   (one job running the configs one after another, in the
#                                                               order given: arms of an A/B meet the same load)
#
# CONFIG: parts joined by +:
#   teacher   a group teacher from scratch: gen1-goriya/s1's recipe (--group goriya, 20 games, 16,384 steps)
#   ppo       a PPO arm: gen1-one/ppo-d7-a9-hold-s2's run.json command (9 families, 20 games, the held teachers,
#             rehearsal x3 from cache2, the hit head, --try-others 4:0.25), loading its --load run's checkpoint
#   sync      measurement: no rollout during the update (TRIFORCE_PPO_SYNC=1): the rollout alone, the update alone
#   old       the update as before Perf56 (TRIFORCE_REHEARSE_STAGED=0 TRIFORCE_PPO_SHARED_HEADS=0); nostage /
#             noshare: one of the two
#   alt       iterations alternate old and new (TRIFORCE_PERF_ALTERNATE=1, odd ones old): both meet the same load
#   pyspy     the job runs under py-spy (every thread, 50 Hz, idle samples kept): target/p56/profiles/<tag>-r<rep>.json
#   KEY=VALUE an environment variable for the run (e.g. TRIFORCE_SERVE_GRAPHS=0)
# ITERATIONS (default 6) iterations a run. Every job is queued detached; the units are printed. Inside a job the
# script runs itself with --run (the trainings in order, no queue).
set -euo pipefail
if [[ ${1:-} == --run ]]; then
    inside=1
    shift
fi
rep=${1:?usage: p56_perf.sh REP CONFIG...}
shift
tree="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$tree"
iterations=${ITERATIONS:-6}
runs=$HOME/triforce-shared/runs
if [[ -z ${inside:-} && -n ${SERIAL:-} ]]; then
    .venv/bin/triforce job run --agent Perf56 --task perf56 --subtask "serial-r$rep" --timeout $(( $# * 8 + 5 ))m \
        --desc "Speed A/B (Perf56): $# lab trainings back to back, $iterations iterations each, models in the worktree" \
        --detach -- env ITERATIONS="$iterations" "$tree/scripts/experiments/p56_perf.sh" --run "$rep" "$@" 2>&1 |
        tail -n 1
    exit 0
fi
n=0
for config in "$@"; do
    n=$((n + 1))
    args=() env=() wrap=() kind=
    IFS=+ read -ra parts <<<"$config"
    for part in "${parts[@]}"; do
        case "$part" in
            teacher) kind=teacher
                     args=(--group goriya --parallel 20 --steps-per-update 16384 --seed 4101) ;;
            ppo) kind=ppo
                 mapfile -t args < <(.venv/bin/python - "$runs" <<'EOF'
import json, sys
runs = sys.argv[1]
command = json.load(open(f'{runs}/gen1-one/ppo-d7-a9-hold-s2/run.json'))['command'][3:]
skip = {'--name': 1, '--run-id': 1, '--team': 1, '--iterations': 1, '--checkpoint-every': 1}
out, i = [], 0
while i < len(command):
    if command[i] in skip:
        i += 2
        continue
    if command[i] == '--load':
        out += ['--load', f'{runs}/{command[i + 1]}/ckpt.pt']
        i += 2
        continue
    out.append(command[i])
    i += 1
print('\n'.join(out))
EOF
) ;;
            sync) env+=(TRIFORCE_PPO_SYNC=1) ;;
            old) env+=(TRIFORCE_REHEARSE_STAGED=0 TRIFORCE_PPO_SHARED_HEADS=0) ;;
            nostage) env+=(TRIFORCE_REHEARSE_STAGED=0) ;;
            noshare) env+=(TRIFORCE_PPO_SHARED_HEADS=0) ;;
            alt) env+=(TRIFORCE_PERF_ALTERNATE=1) ;;
            pyspy) wrap=(py-spy record --nonblocking --threads --idle --rate 50 --format speedscope
                         -o "$tree/target/p56/profiles/${config//+/-}-r$rep.json" --) ;;
            *=*) env+=("$part") ;;
            *) echo "p56_perf.sh: no config $part" >&2; exit 2 ;;
        esac
    done
    [[ -n $kind ]] || { echo "p56_perf.sh: $config names neither teacher nor ppo" >&2; exit 2; }
    mkdir -p "$tree/target/p56/profiles"
    tag=${config//+/-}
    tag=${tag//=/}
    run=r$rep${inside:+-$n}
    command=(${env[@]+env "${env[@]}"} ${wrap[@]+"${wrap[@]}"} .venv/bin/python -m triforce.lab.train
             --name "p56-$tag" --run-id "$run" "${args[@]}" --iterations "$iterations" --save-every 1000
             --models-dir "$tree/target/p56/models")
    if [[ -n ${inside:-} ]]; then
        echo "p56_perf.sh: p56-$tag/$run at $(date +%T), load $(cut -d' ' -f1 /proc/loadavg)"
        "${command[@]}" 2>&1 | grep -v -E '^\[lab\] iter=|no entity_shooter' || true
        continue
    fi
    .venv/bin/triforce job run --agent Perf56 --task perf56 --subtask "$tag-r$rep" --express --timeout 10m \
        --desc "Speed: $kind recipe ($tag), $iterations iterations, models in the worktree." \
        --detach -- "${command[@]}" 2>&1 | tail -n 1
done
