"""Perf56 (Nov 28): where the threads of running lab trainings spend their time, from /proc schedstat (read only, no
ptrace; the trainings are not touched). Every WINDOW seconds, for every process whose command line holds MATCH, one
JSON line to OUT: per thread group (by the thread's name: ``pool-*`` the env workers, ``python`` the main thread, the
rest by name) the threads' count and their mean shares of the window running, waiting for a CPU and asleep, the
group's cores in use, and the 1-minute load average.

    python scripts/experiments/p56_threads.py MATCH OUT [--window 10]
"""
import argparse
import json
import os
import re
import time


def group_of(comm: str) -> str:
    if comm.startswith('pool-'):
        return 'pool'
    return re.sub(r'[-_:]?\d+$', '', comm) or comm


def threads(pid: int) -> dict:
    out = {}
    for tid in os.listdir(f'/proc/{pid}/task'):
        try:
            with open(f'/proc/{pid}/task/{tid}/comm', encoding='utf-8') as f:
                comm = f.read().strip()
            with open(f'/proc/{pid}/task/{tid}/schedstat', encoding='ascii') as f:
                run, wait, _ = map(int, f.read().split())
        except OSError:
            continue
        out[tid] = (group_of(comm), run, wait)
    return out


def processes(match: str) -> dict[int, str]:
    out = {}
    for pid in map(int, filter(str.isdigit, os.listdir('/proc'))):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            continue
        if match in cmd and 'p56_threads' not in cmd and 'py-spy' not in cmd.split(' ')[0] and 'python' in cmd:
            name = re.search(r'--name (\S+) --run-id (\S+)', cmd)
            out[pid] = f'{name[1]}/{name[2]}' if name else cmd[:80]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('match')
    parser.add_argument('out')
    parser.add_argument('--window', type=float, default=10.0)
    args = parser.parse_args()
    before = {}
    with open(args.out, 'a', encoding='utf-8') as out:
        while True:
            began = time.monotonic()
            for pid, name in processes(args.match).items():
                try:
                    now = threads(pid)
                except OSError:
                    continue
                last = before.get(pid)
                before[pid] = (began, now)
                if last is None:
                    continue
                window = (began - last[0]) * 1e9
                groups: dict = {}
                for tid, (group, run, wait) in now.items():
                    if tid not in last[1]:
                        continue
                    _, run0, wait0 = last[1][tid]
                    g = groups.setdefault(group, [0, 0.0, 0.0])
                    g[0] += 1
                    g[1] += (run - run0) / window
                    g[2] += (wait - wait0) / window
                row = {'time': round(time.time(), 1), 'run': name, 'load': os.getloadavg()[0], 'groups': {
                    k: {'threads': n, 'running': round(r / n, 3), 'waiting': round(w / n, 3),
                        'asleep': round(max(0.0, 1 - (r + w) / n), 3), 'cores': round(r, 2)}
                    for k, (n, r, w) in sorted(groups.items()) if r + w > 0.01}}
                out.write(json.dumps(row) + '\n')
                out.flush()
            time.sleep(max(0.0, args.window - (time.monotonic() - began)))


if __name__ == '__main__':
    raise SystemExit(main())
