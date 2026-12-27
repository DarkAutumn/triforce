"""The one line with a priority played over the record of the lanes (docs/job-queue.md "Measured"):

    .venv/bin/python scripts/experiments/queue3_sim.py QUEUE.db [--days 14] [--until YYYY-MM-DD]

QUEUE.db: a copy of the queue's file of Dec 26 or before.  Every job of those days that ran joins when it joined,
behind the jobs it was behind, and runs as long as it ran; ``triforce.jobline.decide``, the queue's own code, says when
it starts.  What the record doesn't hold is made up as follows:

- *The number.*  Builds, suites and setups 1; a job that was ``--express`` and is short by its estimate 1 (as if every
  one of them held somebody up) or, second table, 2 like the rest.  The third table is the first design's loads.
- *The load.*  What a job of each kind adds, and what is there without any, fitted on the trainings' samples (the load
  and the jobs running then), smoothed over a minute as the kernel does.
- *A training's speed.*  Steps a second a game at each load, against the same shape's median at a load of 20 to 40.
- *Graphics memory.*  A training its recorded peak and 5%, else the median of those with a peak; a chain, an evaluation
  or a batch 0.8 GB; other jobs none.  The card has 22.5 GB for all.

What it can't say: a job that ran beside fewer others would have been faster, and the agents queue otherwise now."""

import argparse
import collections
import json
import sqlite3
import statistics
import time
from pathlib import Path

import numpy as np

from triforce import gpu, jobline

TICK = 5.0
KINDS = ('train', 'script', 'batch', 'chain', 'eval', 'build', 'suite', 'test', 'setup', 'golden', 'record')
SERVED = ('chain', 'eval', 'batch', 'golden', 'record')


def read(path: Path, days: float, until: float) -> tuple[list[dict], sqlite3.Connection]:
    con = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(row) for row in con.execute(
        "SELECT * FROM jobs WHERE queued_ts >= ? AND queued_ts < ? AND admitted_ts IS NOT NULL "
        "AND finished_ts IS NOT NULL ORDER BY id", (until - days * 86400, until))]
    return rows, con


def loads(con: sqlite3.Connection, since: float) -> dict:
    """{kind: the load a running job of it adds, '': what is there without jobs}, by least squares without negatives."""
    kinds = {row['id']: row['kind'] for row in con.execute("SELECT id, kind FROM jobs")}
    samples = con.execute("SELECT job, load, others FROM speed_samples WHERE load IS NOT NULL AND ts >= ?",
                          (since,)).fetchall()
    left = np.zeros((len(samples), len(KINDS) + 1))
    for index, row in enumerate(samples):
        for job in [row['job'], *json.loads(row['others'] or '[]')]:
            if kinds.get(job) in KINDS:
                left[index, KINDS.index(kinds[job])] += 1
        left[index, -1] = 1
    right = np.array([row['load'] for row in samples])
    kept = list(range(left.shape[1]))
    while True:
        found = np.linalg.lstsq(left[:, kept], right, rcond=None)[0]
        if (found >= 0).all():
            break
        kept = [column for column, value in zip(kept, found) if value >= 0]
    values = dict(zip((*KINDS, ''), np.zeros(len(KINDS) + 1)))
    values.update({(*KINDS, '')[column]: float(value) for column, value in zip(kept, found)})
    return values


def speeds(con: sqlite3.Connection, since: float) -> dict:
    """{load, in tens: a training's steps a second a game there} against its shape's median at a load of 20 to 40."""
    runs = {row['id']: json.loads(row['speed']) for row in con.execute("SELECT id, speed FROM jobs WHERE speed > ''")}
    shapes, beside = collections.defaultdict(lambda: collections.defaultdict(list)), collections.defaultdict(list)
    for row in con.execute("SELECT job, rate, load, others FROM speed_samples WHERE rate > 0 AND load IS NOT NULL "
                           "AND ts >= ?", (since,)):
        run = runs.get(row['job']) or {}
        if run.get('games'):
            shapes[run['shape']][int(row['load'] // 10)].append(
                (row['rate'] / run['games'], min(3, len(json.loads(row['others'] or '[]')))))
    found = collections.defaultdict(list)
    for bands in shapes.values():
        usual = [rate for band in (2, 3) for rate, _ in bands.get(band, ())]
        if len(usual) >= 60:                        # two hours of samples
            middle = statistics.median(usual)
            for band, samples in bands.items():
                found[band] += [rate / middle for rate, _ in samples]
                for rate, others in samples:
                    beside[others].append(rate / middle)
    print('a training\'s speed beside so many other jobs: ' + ', '.join(
        f"{others}{'+' if others == 3 else ''} {statistics.median(rates):.2f}"
        for others, rates in sorted(beside.items())))
    return {band: statistics.median(rates) for band, rates in sorted(found.items()) if len(rates) >= 20}


def cast(rows: list[dict], express: int) -> list[dict]:
    """The recorded jobs as the new line would see them."""
    peaks = [json.loads(row['speed']).get('gpu_peak_mb') for row in rows if row['speed']]
    usual = statistics.median(peak for peak in peaks if peak)
    ids = {row['id'] for row in rows}
    jobs = []
    for row in rows:
        short = (row['estimate'] or row['timeout'] or 1e9) <= 1800
        priority = 1 if row['verb'] in ('build', 'test', 'setup') else express if row['express'] and short else 2
        vram = None
        if row['kind'] == 'train':
            vram = min(19 * 1024.0, 1.05 * ((json.loads(row['speed'] or '{}').get('gpu_peak_mb')) or usual))
        elif row['kind'] in SERVED:
            vram = 0.8 * 1024
        after = [job for job in json.loads(row['after'] or '[]') if job in ids]
        jobs.append({'id': row['id'], 'kind': row['kind'], 'verb': row['verb'], 'priority': priority, 'vram': vram,
                     'gpu_mb': vram, 'estimate': row['estimate'], 'timeout': row['timeout'],
                     'queued_ts': row['queued_ts'], 'status': 'queued', 'after': after or None, 'ready_ts': None, 'place': None,
                     'ran': row['finished_ts'] - row['admitted_ts'],
                     'was': row['admitted_ts'] - (row['ready_ts'] or row['queued_ts'])})
    return jobs


def play(jobs: list[dict], adds: dict, speed: dict, config: jobline.Config) -> dict:
    """Runs the line; each job gets ``admitted_ts``.  Returns the hours at each number of regular jobs, and the load and
    the graphics memory over time."""
    now, coming, live, ends = jobs[0]['queued_ts'], list(jobs), [], {}
    load, last = adds[''], None
    spent = {'hours': 0.0, 'regular': 0.0, 'memory': 0.0, 'over 50': 0.0, 'over 75': 0.0, 'waiting for memory': 0.0,
             'trainings': 0.0, 'speed': 0.0, 'peak': 0.0}
    while coming or live:
        if not live and coming:
            gap = max(0.0, coming[0]['queued_ts'] - now)
            load, now = adds[''] + (load - adds['']) * np.exp(-gap / 60), max(now, coming[0]['queued_ts'])
        while coming and coming[0]['queued_ts'] <= now:
            live.append(coming.pop(0))
        for job in [job for job in live if job['status'] == 'running' and now >= job['admitted_ts'] + job['ran']]:
            job['status'], ends[job['id']] = 'completed', job['admitted_ts'] + job['ran']
        live = [job for job in live if job['status'] != 'completed']
        for job in live:
            if job['after'] and job['ready_ts'] is None and all(other in ends for other in job['after']):
                job['ready_ts'] = max(job['queued_ts'], *(ends[other] for other in job['after']))
        while any(job['status'] == 'queued' for job in live):
            held = sum(job['gpu_mb'] for job in live if job['status'] == 'running' and job['vram'])
            machine = jobline.Machine(load, gpu.Card(now, 24 * 1024, 22.5 * 1024 - held), last)
            found = jobline.decide(config, live, machine, now)
            if found.start is None:
                break
            job = next(job for job in live if job['id'] == found.start)
            job.update(status='running', place=found.place, admitted_ts=now)
            last = now
        running = [job for job in live if job['status'] == 'running']
        target = adds[''] + sum(adds.get(job['kind'], 0.0) for job in running)
        waits = any(job['status'] == 'queued' and not jobline.after_pending(job) for job in live)
        nearest = min([job['admitted_ts'] + job['ran'] for job in running]
                      + ([coming[0]['queued_ts']] if coming else []), default=now + TICK)
        step = TICK if waits else min(2 * TICK, max(1.0, nearest - now))
        trainings, spent['peak'] = sum(job['kind'] == 'train' for job in running), max(spent['peak'], load)
        spent['trainings'] += trainings * step
        spent['speed'] += trainings * step * speed[min(speed, key=lambda band: abs(band - load // 10))]
        if running or waits:
            spent['hours'] += step / 3600
            spent['regular'] += step / 3600 * sum(job['place'].startswith('regular') for job in running)
            spent['memory'] += step / 3600 * sum(job['vram'] or 0 for job in running) / 1024
            spent['waiting for memory'] += step / 3600 * (waits and any(word == 'memory' for word, _ in
                                                                       found.holds.values()))
            for line in (50, 75):
                spent[f'over {line}'] += step / 3600 * (load > line)
        load, now = target + (load - target) * float(np.exp(-step / 60)), now + step
    return spent


def row_text(name: str, waits: list[float]) -> str:
    waits = sorted(waits)
    minutes = [statistics.median(waits), waits[int(0.9 * (len(waits) - 1))], waits[int(0.99 * (len(waits) - 1))],
               waits[-1], sum(waits) / len(waits)]
    return f"| {name} | {len(waits):,} | " + ' | '.join(f'{value / 60:,.0f}' for value in minutes) + ' |'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('db', type=Path)
    parser.add_argument('--days', type=float, default=14)
    parser.add_argument('--until', default=None)
    args = parser.parse_args()
    until = time.time() if args.until is None else time.mktime(time.strptime(args.until, '%Y-%m-%d'))
    rows, con = read(args.db, args.days, until)
    adds = loads(con, until - args.days * 86400)
    print('load added by one job: ' + ', '.join(f"{kind or 'none'} {value:.1f}" for kind, value in adds.items()))
    print(f"{len(rows):,} jobs in {args.days:g} days")
    speed = speeds(con, until - args.days * 86400)
    print('and at a load of: ' + ', '.join(f'{10 * band}+ {value:.2f}' for band, value in speed.items()))
    first = jobline.Config(regular=(None, 50.0, 35.0, 20.0), start_every=60.0)
    for express, config, title in ((1, jobline.Config(), '`--express` jobs 1'),
                                   (2, jobline.Config(), '`--express` jobs 2'),
                                   (1, first, '`--express` jobs 1, slots under 50, 35 and 20, a start a minute')):
        jobs = cast(rows, express)
        spent = play(jobs, adds, speed, config)
        print(f"\n{title}\n\n| Jobs | How many | Median wait (min) | 90% | 99% | Longest | Mean |\n"
              "|---|---|---|---|---|---|---|")
        groups = [('1', lambda job: job['priority'] == 1), ('2', lambda job: job['priority'] == 2),
                  ('trainings', lambda job: job['kind'] == 'train'),
                  ('builds, suites, setups', lambda job: job['verb'] in ('build', 'test', 'setup')),
                  ('over an hour', lambda job: job['ran'] > 3600), ('all', lambda job: True)]
        for name, member in groups:
            ours = [job for job in jobs if member(job)]
            print(row_text(f'{name}: lanes', [job['was'] for job in ours]))
            waits = [job['admitted_ts'] - (job['ready_ts'] or job['queued_ts']) for job in ours]
            print(row_text(f'{name}: line', waits))
        busy = spent['hours']
        print(f"\nover the {busy:,.0f} hours with a job: {spent['regular'] / busy:.1f} regular slots and "
              f"{spent['memory'] / busy:.1f} GB in use, load over 50 {spent['over 50'] / busy:.0%} and over 75 "
              f"{spent['over 75'] / busy:.1%} of the time (at most {spent['peak']:.0f}), a training's speed "
              f"{spent['speed'] / spent['trainings']:.2f}, somebody waiting for memory "
              f"{spent['waiting for memory'] / busy:.0%}")
        worst = sorted(jobs, key=lambda job: (job['ready_ts'] or job['queued_ts']) - job['admitted_ts'])[:5]
        print('longest: ' + ', '.join(
            f"#{job['id']} {job['kind']} {job['priority']} {(job['vram'] or 0) / 1024:.1f} GB "
            f"{(job['admitted_ts'] - (job['ready_ts'] or job['queued_ts'])) / 60:.0f}m" for job in worst))


if __name__ == '__main__':
    main()
