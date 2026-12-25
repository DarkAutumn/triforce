"""The table of a ``capture.py --insitu`` run: ``python insitu.py FILE...`` (medians of its middle iterations: not the
first two, not the last, whose update has no rollout beside it, nor a traced one)."""
import json
import statistics
import sys


def main():
    for path in sys.argv[1:]:
        rows = json.loads(open(path, encoding='utf-8').read())
        rows = rows[2:-1] or rows
        print(f"\n{path}: iterations {[r['iteration'] for r in rows]}")

        def mid(values):
            return statistics.median(values)
        for key in ('wall', 'load', 'updates', 'rollout', 'serve_busy', 'cpu', 'gpu_util', 'gpu_watts', 'gpu_mhz'):
            print(f"{key:28s} {mid([r[key] or 0 for r in rows]):9.2f}")
        for name in sorted({k for r in rows for k in r['parts']}):
            parts = [r['parts'].get(name, [0, 0, 0, 0]) for r in rows]
            print(f"{name:28s} wall {mid([p[0] for p in parts]):7.2f}  own CPU {mid([p[1] for p in parts]):6.2f}  "
                  + (f"waiting for a CPU {mid([p[2] for p in parts]):6.2f}  " if len(parts[0]) > 3 else '')
                  + f"calls {mid([p[-1] for p in parts]):.0f}")
        if 'threads' in rows[0]:
            for name in sorted({k for r in rows for k in r['threads']}):
                one = [r['threads'].get(name, [0, 0, 0]) for r in rows]
                if mid([t[1] for t in one]) > 0.2:
                    print(f"thread {name:21s} n {mid([t[0] for t in one]):3.0f}  running {mid([t[1] for t in one]):7.2f}  "
                          f"waiting for a CPU {mid([t[2] for t in one]):7.2f}")


if __name__ == '__main__':
    main()
