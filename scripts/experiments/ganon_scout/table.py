"""GanonScout's table (Dec 9): fight_stats.py outputs side by side, every row on the same seeds.

    python scripts/experiments/ganon_scout/table.py [--seeds A:B] [--route-spawn] LABEL=STATS_JSON[:DIR_SUFFIX] ...

Each STATS_JSON is a fight_stats.py `--out` file; with several folders in it, `:DIR_SUFFIX` picks the one whose path
ends so (`open/scan.stats.json:it001600`), else every folder in it gets a row. `--seeds A:B` keeps seeds A to B-1
(the seed is the replay's name), so a 100-run scan compares with the first 100 of a 300-run read, and the seeds no
scan chose a checkpoint on (100:300) read the chosen ones without the scan's luck; `--route-spawn` keeps the visits
where Ganon began at the route's spawn ($50,$5D), the only one real whole games give him (eval-chain's start
redraws it per the reset rule).
"""

import argparse
import json
import math
import statistics


def mean_se(values):
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    m = sum(values) / n
    if n < 2:
        return m, math.nan
    return m, statistics.stdev(values) / math.sqrt(n)


def row(label, episodes):
    n = len(episodes)
    won = [e["won"] for e in episodes]
    win, win_se = mean_se([float(w) for w in won])
    lost, lost_se = mean_se([e["hearts_lost"] for e in episodes])
    wins = [e for e in episodes if e["won"]]
    won_lost, _ = mean_se([e["hearts_lost"] for e in wins])
    kills = sorted(e["kill"] for e in wins)
    firsts = sorted(e["first_hit"] for e in episodes if e["first_hit"] is not None)
    opening = sum(e["opening"] for e in episodes)
    fire, _ = mean_se([e["fireball_hits"] for e in episodes])
    touch, _ = mean_se([e["touch_hits"] for e in episodes])
    lock, _ = mean_se([e["lock_rehits"] for e in episodes])
    chain = max((e["lock_chain"] for e in episodes), default=0)
    boomerang = sum(e["boomerang"] for e in episodes)
    camped = sum(e.get("camped_reappears", 0) for e in episodes) / max(1, sum(e.get("reappears", 0) for e in episodes))
    misses, _ = mean_se([e["arrow_misses"] for e in episodes])
    menus, _ = mean_se([e["menus"] for e in episodes])
    return (
        f"| {label} | {n} | {win:.1%} ± {win_se:.1%} | {lost:.2f} ± {lost_se:.2f} | {won_lost:.2f} | "
        f"{statistics.median(kills) if kills else '-'} | {statistics.median(firsts) if firsts else '-'} | "
        f"{opening / n:.0%} | {fire:.2f} | {touch:.2f} | {lock:.2f} | {chain} | {camped:.0%} | {boomerang} | "
        f"{misses:.2f} | {menus:.2f} |"
    )


HEADER = (
    "| arm | visits | won | hearts lost (all) | hearts lost (wins) | kill, frames from control (median) | "
    "first hit (median) | opening | fireball hits | touch hits | lock re-hits | longest lock chain | "
    "reappearances at a camp | boomerang | arrow misses | menus |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", nargs="+", metavar="LABEL=STATS_JSON[:DIR_SUFFIX]")
    parser.add_argument("--seeds", help="A:B, keep seeds A to B-1")
    parser.add_argument("--route-spawn", action="store_true", help="keep visits with Ganon at ($50,$5D) only")
    args = parser.parse_args()
    print(HEADER)
    for spec in args.rows:
        label, _, path = spec.partition("=")
        path, _, suffix = path.partition(":")
        data = json.load(open(path, encoding="utf-8"))
        folders = data.items() if "summary" not in data else [(path, data)]
        for folder, stats in folders:
            if suffix and not folder.endswith(suffix):
                continue
            episodes = stats["episodes"]
            if args.seeds is not None:
                lo, hi = (int(v) for v in args.seeds.split(":"))
                episodes = [e for e in episodes if lo <= int(e["replay"].split("-")[0]) < hi]
            if args.route_spawn:
                episodes = [e for e in episodes if tuple(e["spawn"]) == (0x50, 0x5D)]
            name = label if suffix or len(data) == 1 or "summary" in data else f"{label} {folder.rsplit('/', 1)[-1]}"
            print(row(name, episodes))


if __name__ == "__main__":
    main()
