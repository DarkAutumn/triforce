#!/usr/bin/env bash
# GanonScout's read of one arm (Dec 8): every numbered checkpoint from it500 and the final on 100 of 2.0.3.0's
# harvested 9x42 arrivals (seeds 0-99), the 9x42 fight alone (--stop-at 9:0x32), each with the arm's own task file;
# then fight_stats.py over each checkpoint's replays. Pick the best by win rate, then hearts, and read it on 300 with
# read300.
#   read.sh ARM            (open | mask; run under `triforce job run`)
#   read.sh ARM read300 CKPT_DIR_OR_FILE LABEL
set -euo pipefail
arm=$1
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
run=$HOME/triforce-shared/runs/gen-scout-ganon/$arm-s1
out=$root/target/ganon-scout/read/$arm
arrivals=$root/target/ganon-scout/harvest-9x42
mkdir -p "$out"
chain() {   # label checkpoint runs
    rm -rf "$out/$1" "$out/$1.jsonl" "$out/$1.jsonl.meta.json"
    .venv/bin/triforce eval-chain --team 2.0.3.0 --checkpoint "ganon=$2" \
        --specialist-config "specialists/experiments/ganon-scout/$arm.yaml" \
        --from 9_42s_0 --arrivals "$arrivals" --stop-at 9:0x32 --runs "$3" --parallel 8 --act model \
        --output "$out/$1.jsonl" --replays "$out/$1" | tail -2
}
if [ "${2:-}" = read300 ]; then
    chain "$4" "$3" 300
    .venv/bin/python scripts/experiments/ganon_scout/fight_stats.py "$out/$4" --out "$out/$4.stats.json" > "$out/$4.stats.txt"
    exit 0
fi
dirs=()
for ckpt in "$run"/checkpoints/it*; do
    it=$(basename "$ckpt")
    [ "${it#it}" -ge 500 ] || continue
    chain "$it" "$ckpt/ckpt.pt" 100
    dirs+=("$out/$it")
done
chain final "$run/ckpt.pt" 100
dirs+=("$out/final")
.venv/bin/python scripts/experiments/ganon_scout/fight_stats.py "${dirs[@]}" --out "$out/scan.stats.json" > "$out/scan.stats.txt"
