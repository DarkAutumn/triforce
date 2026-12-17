"""Summarize measure.py's rows: summarize.py FILE.jsonl..."""
import json
import statistics as st
import sys
from collections import Counter


def q(xs):
    xs = sorted(xs)
    if not xs:
        return "-"
    p = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    return f"n {len(xs)} min {xs[0]} p10 {p(.1)} median {st.median(xs)} p90 {p(.9)} max {xs[-1]} mean {st.mean(xs):.1f}"


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    print(f"== {path}: {len(rows)} arrivals, {len(errs)} unreadable replays")
    print("entries", Counter(r["entry"] for r in rows), "spawn", Counter(tuple(r["line"]["start"]["ganon"]) for r in rows if r["line"]))
    print("fc&63 at control spread", len({r["line"]["start"]["fc"] & 63 for r in rows if r["line"]}), "of 64;",
          "Random distinct", len({r["line"]["start"]["rnd"] for r in rows if r["line"]}))
    for who in ("line", "net"):
        rs = [r[who] for r in rows if r.get(who)]
        hits = [x["hit"] for x in rs if x["hit"] is not None]
        print(f"-- {who}: {len(rs)} played; first hit in {len(hits)}; died before hit "
              f"{sum(1 for x in rs if x['died'] and x['hit'] is None)}; left before hit "
              f"{sum(1 for x in rs if x['left'] and x['hit'] is None)}")
        print("   first hit frames:", q(hits))
        print("   hit-frame counts:", sorted(Counter(hits).items())[:12])
        hb = Counter(k for x in rs for _, k in x["hurts_before"])
        print("   hurts before the first hit:", dict(hb), "arrivals hurt:", sum(1 for x in rs if x["hurts_before"]))
    both = [r for r in rows if r.get("net") and r["line"] and r["line"]["hit"] is not None and r["net"]["hit"] is not None]
    d = [r["net"]["hit"] - r["line"]["hit"] for r in both]
    if d:
        print("-- net minus line (frames), both hit:", q(d))
        print("   saved > 0 in", sum(1 for x in d if x > 0), "of", len(d), "; sum", sum(d), "frames")
