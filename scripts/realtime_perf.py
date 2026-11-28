"""How many games of Zelda play in real time at once: N chain runs of the route, unpaced, the team's networks acting.

    triforce job run --agent A --task T --subtask S --desc '...' --timeout 2h -- \\
        .venv/bin/python scripts/realtime_perf.py --team 2.0.1.2 [--games 1,2,4,...] [--warmup 30] [--seconds 90]

Per N (``--games``, swept in order until the games' mean falls below ``--target`` frames a second, then bisected
between the last N that held it and the first that didn't, until the two are within ``--resolution`` of the lower,
5% by default; ``--resolution 0`` bisects to one game): one chain pool (``runner.ChainPool``) of N envs plays
runs of ``--route`` from its start (clips on, the models' own act modes: ``--act model``; the networks served by the
process's server, on the GPU unless ``$TRIFORCE_SERVE_DEVICE`` says otherwise), unpaced, with seeds enough that no
env runs out: a finished run's env starts the next seed at once. After ``--warmup`` seconds every env's emulated game
frames (``EnvPool.emulated_frames``: the frames its decisions played, no look-ahead), the server's answered rows
(one a decision) and the CPU are read, again ``--seconds`` later, and the pool is closed mid-run. Reported per N:
each game's frames a second (mean, spread), game seconds simulated per wall second (all frames / 60.0988 / wall
seconds), decisions a second, frames a decision, the machine's and this process's CPU, the GPU's utilisation
(``nvidia-smi``, the whole card) and how busy the server thread was. ``--render`` renders every env's frames (a
watched game's cost; chains render nothing); ``--threads`` gives the pool more (or fewer) worker threads than a
chain's min(N, cores). One JSON line per N goes to ``--out``; the table is printed at the end.
A job of the machine's queue (``jobs.require_job``); the measured points are its progress.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NES_FPS = 60.0988               # the NTSC NES's frame rate: a game second
SWEEP = '1,2,4,8,12,16,20,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048'
SEEDS = 100_000                 # seeds a pool holds: far more runs than any window plays


def cpu_times() -> tuple[int, int]:
    """The machine's (busy, total) jiffies over all CPUs (/proc/stat)."""
    with open('/proc/stat', encoding='ascii') as f:
        values = [int(v) for v in f.readline().split()[1:]]
    idle = values[3] + values[4]
    return sum(values) - idle, sum(values)


def rss_mib() -> int:
    """This process's resident memory (/proc/self/status ``VmRSS``), in MiB."""
    with open('/proc/self/status', encoding='ascii') as f:
        return next(int(line.split()[1]) // 1024 for line in f if line.startswith('VmRSS:'))


class GpuSampler:
    """``nvidia-smi``'s whole-card utilisation and memory every half second, kept with their times."""

    def __init__(self):
        self.samples: list[tuple[float, float, float]] = []
        try:
            self.proc = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                          '--format=csv,noheader,nounits', '-lms', '500'],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                util, memory = (float(v) for v in line.split(','))
            except ValueError:
                continue
            self.samples.append((time.monotonic(), util, memory))

    def between(self, start: float, end: float) -> dict:
        inside = [(u, m) for t, u, m in self.samples if start <= t <= end]
        if not inside:
            return {'gpu_util': None, 'gpu_memory_mib': None}
        return {'gpu_util': round(statistics.fmean(u for u, _ in inside), 1),
                'gpu_memory_mib': round(max(m for _, m in inside))}

    def close(self):
        if self.proc is not None:
            self.proc.terminate()


def measure(runner, route, server, games: int, args, gpu: GpuSampler) -> dict:
    """One point: ``games`` envs of ``route``, ``args.warmup`` seconds, then ``args.seconds`` measured."""
    from triforce import jobs  # pylint: disable=import-outside-toplevel
    seeds = range(args.first_seed, args.first_seed + max(SEEDS, games * 100))
    runs = {'ended': 0, 'steps': 0, 'frames': 0}
    measuring = False
    threads = min(games, args.threads or os.cpu_count() or 1)
    with runner.pool(route, seeds, num_envs=games, threads=threads) as chain:
        pool = chain.pool
        if args.render:
            for env in range(games):
                pool.set_render(env, True)

        def drain():
            for _, result in chain.results(chain.poll_events()):
                if measuring:
                    runs['ended'] += 1
                    runs['steps'] += result.steps
                    runs['frames'] += result.frames

        began = time.monotonic()
        chain.play()
        while time.monotonic() - began < args.warmup:
            drain()
            time.sleep(0.2)
        drain()
        measuring = True
        load0 = os.getloadavg()[0]
        frames0 = [pool.emulated_frames(env) for env in range(games)]
        rows0, batches0, busy0 = server.rows, server.batches, server.busy
        cpu0, own0 = cpu_times(), os.times()
        t0 = time.monotonic()
        while (now := time.monotonic()) - t0 < args.seconds:
            drain()
            jobs.progress(round(now - t0), args.seconds, 'seconds', label=f'{games} games')
            time.sleep(0.2)
        frames1 = [pool.emulated_frames(env) for env in range(games)]
        rows1, batches1, busy1 = server.rows, server.batches, server.busy
        cpu1, own1 = cpu_times(), os.times()
        t1 = time.monotonic()
        rss = rss_mib()
        drain()
        load1 = os.getloadavg()[0]
    wall = t1 - t0
    fps = [(b - a) / wall for a, b in zip(frames0, frames1)]
    frames = sum(frames1) - sum(frames0)
    decisions = rows1 - rows0
    own = (own1.user + own1.system) - (own0.user + own0.system)
    return {'games': games, 'threads': threads, 'render': args.render,
            'warmup': args.warmup, 'seconds': round(wall, 2),
            'fps_mean': round(statistics.fmean(fps), 2), 'fps_min': round(min(fps), 2), 'fps_max': round(max(fps), 2),
            'fps_sd': round(statistics.pstdev(fps), 2), 'realtime': statistics.fmean(fps) >= args.target,
            'games_below_target': sum(f < args.target for f in fps),
            'frames': frames, 'game_seconds_per_second': round(frames / NES_FPS / wall, 2),
            'decisions': decisions, 'decisions_per_second': round(decisions / wall, 1),
            'frames_per_decision': round(frames / decisions, 2) if decisions else None,
            'runs_ended': runs['ended'],
            'ended_frames_per_step': round(runs['frames'] / runs['steps'], 2) if runs['steps'] else None,
            'cpu_machine': round(100 * (cpu1[0] - cpu0[0]) / max(1, cpu1[1] - cpu0[1]), 1),
            'cpu_process_cores': round(own / wall, 2),
            'server_busy': round((busy1 - busy0) / wall, 3),
            'batch_rows': round(decisions / (batches1 - batches0), 2) if batches1 > batches0 else None,
            'load': [round(load0, 1), round(load1, 1)], 'rss_mib': rss, **gpu.between(t0, t1)}


def table(points: list[dict], target: float) -> str:
    lines = ['| games | fps a game: mean (min-max, sd) | realtime | games below | game s / wall s | decisions/s '
             '| frames/decision | CPU machine | CPU this process | GPU util | server busy | rows a batch | RSS | load |',
             '|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for p in sorted(points, key=lambda p: (p['render'], p['games'])):
        gpu = '-' if p['gpu_util'] is None else f"{p['gpu_util']:.0f}%"
        label = ' (render)' if p['render'] else ''
        label += f", {p['threads']} threads" if p['threads'] != min(p['games'], os.cpu_count() or 1) else ''
        lines.append(f"| {p['games']}{label} | {p['fps_mean']:,.1f} ({p['fps_min']:,.1f}-"
                     f"{p['fps_max']:,.1f}, {p['fps_sd']:,.1f}) | {'yes' if p['fps_mean'] >= target else 'no'} | "
                     f"{p['games_below_target']} | {p['game_seconds_per_second']:,.1f} | "
                     f"{p['decisions_per_second']:,.0f} | {p['frames_per_decision']} | {p['cpu_machine']:.0f}% | "
                     f"{p['cpu_process_cores']:.1f} cores | {gpu} | {100 * p['server_busy']:.0f}% | {p['batch_rows']} | "
                     f"{p['rss_mib'] / 1024:.1f} GiB | {p['load'][0]}-{p['load'][1]} |")
    return '\n'.join(lines)


def main(argv=None) -> int:
    # pylint: disable=too-many-locals, import-outside-toplevel
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('--team', default='current', help="the store's team (NAME, current, NAME+SLOT=RUN...)")
    parser.add_argument('--route', default=None, help="the route played (default registry.MAIN_ROUTE)")
    parser.add_argument('--games', default=SWEEP, help=f"the N swept, in order (default {SWEEP})")
    parser.add_argument('--no-bisect', action='store_true', help="measure only --games")
    parser.add_argument('--resolution', type=float, default=0.05,
                        help="bisect until the N that held and the N that didn't are within this fraction of the "
                             "first (default 0.05, close enough: the points' noise is about 0.3%%; 0: to one game)")
    parser.add_argument('--target', type=float, default=60.1, help="the frames a second a game must keep on average")
    parser.add_argument('--warmup', type=float, default=30.0, help="seconds played before each measure")
    parser.add_argument('--seconds', type=float, default=90.0, help="seconds measured at each N")
    parser.add_argument('--first-seed', type=int, default=0)
    parser.add_argument('--render', action='store_true', help="render every env's frames (as a watched game)")
    parser.add_argument('--threads', type=int, default=None,
                        help="the pool's worker threads (default min(games, cores), as a chain's)")
    parser.add_argument('--out', default=None,
                        help="JSON lines, one a point (default target/perf/realtime/<team>-<yymmdd-HHMMSS>.jsonl)")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from triforce import jobs
    jobs.require_job()          # the whole machine for minutes: a job of the queue
    from triforce import registry
    from triforce.provenance import code_version
    from triforce.cli import prepare_chain
    from triforce.nets import serve
    route_name = args.route or registry.MAIN_ROUTE
    team = registry.use_team(args.team)
    route, runner = prepare_chain(route_name, act=None)
    served = sum(type(p).__name__ == 'ExternalPolicy' for p in runner.policies.policies)
    server = serve.default_server()
    out = Path(args.out or ROOT / 'target' / 'perf' / 'realtime' /
               f"{args.team.replace('/', '_')}-{time.strftime('%y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    header = {'team': team['name'] if team else None, 'team_sha256': team.get('sha256') if team else None,
              'route': route_name, 'start': route.start_state, 'clips': route.clips, 'act': 'model',
              'acts': sorted(set(runner.policies.acts)), 'policies': len(runner.policies.policies),
              'served': served, 'device': str(server.device), 'graphs': server.graphs, 'half': server.half,
              'code': code_version(), 'cpus': os.cpu_count(), 'target': args.target}
    print(json.dumps(header), flush=True)
    if served != len(runner.policies.policies):
        print(f"note: {len(runner.policies.policies) - served} policies act in Rust, not served: decisions a second "
              "counts the served ones only", flush=True)
    gpu = GpuSampler()
    points: list[dict] = []
    order = [int(n) for n in args.games.split(',')]
    try:
        with out.open('w', encoding='utf-8') as f:
            f.write(json.dumps({'header': header}) + '\n')

            def point(games: int) -> dict:
                p = measure(runner, route, server, games, args, gpu)
                points.append(p)
                f.write(json.dumps(p) + '\n')
                f.flush()
                print(json.dumps(p), flush=True)
                jobs.progress(len(points), None, 'points', force=True)
                return p

            for games in order:
                if not point(games)['realtime']:
                    break
            held = [p['games'] for p in points if p['realtime']]
            failed = [p['games'] for p in points if not p['realtime']]
            if not args.no_bisect and held and failed:
                low, high = max(held), min(g for g in failed if g > max(held))
                while high - low > max(1.0, args.resolution * low):
                    middle = (low + high) // 2
                    if point(middle)['realtime']:
                        low = middle
                    else:
                        high = middle
    finally:
        gpu.close()
    print(f"\n{table(points, args.target)}\n")
    held = [p for p in points if p['realtime']]
    if held:
        best = max(held, key=lambda p: p['games'])
        above = [p['games'] for p in points if not p['realtime'] and p['games'] > best['games']]
        print(f"most games at {args.target} fps or more on average: {best['games']}"
              f"{f' ({min(above)} did not)' if above else ''} "
              f"({best['fps_mean']:.1f} fps a game, {best['game_seconds_per_second']:.1f} game s a wall s, "
              f"{best['decisions_per_second']:,.0f} decisions a second)")
    print(f"points: {out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
