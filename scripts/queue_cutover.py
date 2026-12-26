"""The change from the lanes to the one line with a priority, done once by the lead (docs/job-queue.md "The cutover"):

    .venv/bin/python scripts/queue_cutover.py            # what would be done, and every agent's waiting jobs
    .venv/bin/python scripts/queue_cutover.py --apply    # does it
    .venv/bin/python scripts/queue_cutover.py --finish   # once the last old job has ended: drops the lanes' columns
    .venv/bin/python scripts/queue_cutover.py --undo     # back to the lanes, before --finish

``--apply``, in this order: every agent's waiting jobs as commands to queue them anew, one file an agent; a SIGTERM to
the wrapper of each of them, which ends it ``interrupted`` as any stop does; and only when none is left (else it says
which won't stop, and nothing else has changed: run it again) a copy of ``queue.db`` beside it, the new columns, the
guards that keep any wrapper of older code from joining or starting a job (``jobqueue.GUARDS``), the graphics memory of
the past trainings, and the new ``queues.yaml`` (the old one kept as ``queues.yaml.lanes``). A job that runs goes on:
its old wrapper records its end in the same file. The ids go on and the history stays where it is.

``--undo`` gives the file back to the lanes' code, while no job of the new line is left; not after ``--finish``."""

import argparse
import json
import math
import os
import shlex
import signal
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triforce import job, jobline  # noqa: E402  pylint: disable=wrong-import-position
from triforce import jobqueue as q  # noqa: E402  pylint: disable=wrong-import-position

COPY = 'queue-lanes.db'
KEPT = 'requeue'             # the settings' key of the stopped jobs' ids: a second --apply writes them all again
WAIT_SECONDS = 60.0         # for the stopped wrappers to end


def open_queue(directory: Path) -> sqlite3.Connection:
    """The file as it is, before or after the change."""
    con = q.reporter(directory)
    if con is None:
        raise SystemExit(f"{directory / q.DB_NAME}: there is no queue here (a new one needs no cutover)")
    return con


def old_jobs(con: sqlite3.Connection, status: str) -> list[dict]:
    """The live jobs of the lanes' code: they have no priority."""
    return [old for old in q.read_jobs(con, 'status = ?', (status,)) if old['priority'] is None]


def plan_items(directory: Path) -> dict:
    """{job id: the run plan item it is linked to}, {} without a plan."""
    from triforce import runplan  # pylint: disable=import-outside-toplevel
    try:
        con = runplan.open_readonly(directory)
        try:
            return {int(link['value']): item for state in runplan.load_shown(con) for item, links in state.links.items()
                    for link in links if link['kind'] == 'job' and link['removed_ts'] is None}
        finally:
            con.close()
    except (runplan.Unavailable, OSError, sqlite3.Error):
        return {}


def usual_memory(con: sqlite3.Connection, agent: str) -> float:
    """What ``--vram`` a training of ``agent`` is queued anew with, in GB: the most his last trainings took, else
    anybody's, and a tenth."""
    def most(where: str, *args) -> Optional[float]:
        return con.execute("SELECT MAX(peak) FROM (SELECT json_extract(speed, '$.gpu_peak_mb') AS peak FROM jobs WHERE "
                           f"kind = ? AND peak IS NOT NULL{where} ORDER BY id DESC LIMIT 10)",
                           (q.TRAINING_KIND, *args)).fetchone()[0]
    peak = most(' AND agent = ?', agent) or most('') or 7 * 1024.0
    return math.ceil(peak * 1.1 / 512) / 2


def requeue(con: sqlite3.Connection, agent: str, jobs: list[dict], items: dict, others: dict) -> str:
    """``agent``'s stopped jobs as a shell script that queues them anew, in the order they were queued, each behind the
    new id of the job it was behind.  ``others``: {job id: agent} of everybody's stopped jobs."""
    lines = ['#!/bin/bash',
             f"# {agent}'s waiting jobs of the old queue ({len(jobs)}), to queue anew. Read it first:",
             '# - delete what is no longer needed;',
             '# - give each its --priority: 1 short and somebody waits for it (30 minutes at most), 2 normal, 3 when',
             '#   there is room;',
             "# - take out every --after that was there to take turns: it is only for a job that needs the other's",
             '#   result;',
             "# - a job that uses the graphics card needs --vram, unless it is one of our tools run directly.",
             '# Then run it. It can be run again after a stop: what is queued already is left alone.',
             'set -e', f'T={shlex.quote(str(job.main_cli() or "triforce"))}',
             'IDS=$0.ids; touch "$IDS"',
             'new() { sed -n "s/^$1 //p" "$IDS"; }        # the new id of an old job',
             'queue() {                                   # OLD-ID FOLDER OPTIONS... -- COMMAND...',
             '    if [ -z "$(new "$1")" ]; then',
             '        id=$(cd "$2" && "$T" job run --detach "${@:3}"); echo "$1 $id" >> "$IDS"; echo "#$1 is now #$id"',
             '    fi',
             '}']
    mine = {old['id'] for old in jobs}
    commands = {old['id'] for old in jobs if old['verb'] == 'run'}
    for old in jobs:
        notes = [f"#{old['id']}, {q.duration(old['estimate'])}"]
        if old.get('express'):
            notes.append('was --express')
        named = []
        for other in old.get('after') or []:
            if other in commands:
                named.append(f'$(new {other})')
            elif other in others:
                who = 'yours, below' if other in mine else f"{others[other]}'s, who queues it anew"
                notes.append(f"it waited for #{other} ({who}): put its new id in place of NEW-ID-OF-{other}")
                named.append(f'NEW-ID-OF-{other}')
            else:
                named.append(str(other))
        lines += ['', f"# {'; '.join(notes)}"]
        if old['verb'] != 'run':
            suites, build = (old['subtask'] or '').split('+'), []
            if suites[-1] == 'build':
                suites, build = suites[:-1], ['--build']
            again = {'build': ['build'], 'test': ['test', *suites, *build]}.get(old['verb'])
            if again is None:
                was = shlex.join(old['command'])
                lines.append(f"# a `triforce job {old['verb']}`, to queue by hand; it was: {was}")
            else:
                again = shlex.join([*again, '--agent', old['agent'], '--task', old['task'] or 'x'])
                lines.append(f"# to queue by hand, in {old['cwd']}: triforce job {again}")
            continue
        argv = ['--agent', old['agent'], '--task', old['task'], '--subtask', old['subtask'] or 'x', '--desc',
                old['description'], '--priority', '2']
        if old['kind'] == q.TRAINING_KIND:
            argv += ['--vram', f'{usual_memory(con, agent):g}G']
        if old.get('timeout'):
            argv += ['--timeout', f"{old['timeout']:.0f}s"]
        if old['id'] in items:
            argv += ['--item', str(items[old['id']]), '--answers', str(old['id'])]
        after = '' if not named else f" --after {','.join(named)}{' --after-ok' if old.get('after_ok') else ''}"
        lines.append(f"queue {old['id']} {shlex.quote(old['cwd'])} {shlex.join(argv)}{after} -- "
                     f"{shlex.join(old['command'])}")
    return '\n'.join(lines) + '\n'


def requeue_files(con: sqlite3.Connection, ids: list[int], items: dict) -> dict:
    """{agent: (how many, the script)} of the stopped or waiting jobs ``ids``."""
    jobs = q.read_jobs(con, f"id IN ({', '.join('?' * len(ids))})", ids)
    others, by_agent = {old['id']: old['agent'] for old in jobs}, {}
    for old in jobs:
        by_agent.setdefault(old['agent'], []).append(old)
    return {agent: (len(mine), requeue(con, agent, mine, items, others)) for agent, mine in sorted(by_agent.items())}


def is_wrapper(pid: int) -> bool:
    """Whether ``pid`` is a ``triforce job`` (a pid of an old row may be somebody else's by now)."""
    try:
        words = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')
    except OSError:
        return False
    return 'triforce.job' in words or ('job' in words and any(Path(word).name == 'triforce' for word in words))


def stop(con: sqlite3.Connection, directory: Path, items: dict) -> list[dict]:
    """Stops the wrappers of the waiting jobs as ``kill`` does, those that join meanwhile too, once their files are
    written; returns the jobs still waiting after a minute, or whose wrapper could not be told by its pid.  Each look
    holds the write lock: no job starts between being seen waiting and its signal."""
    signalled: set = set()
    until = time.monotonic() + WAIT_SECONDS
    while True:
        with q.transaction(con, q.LOCKED_SECONDS, print):
            q.sweep(con, directory)
            left = q.read_jobs(con, "status = 'queued'")
            fresh = [old for old in left if old['id'] not in signalled]
            if fresh:
                kept = json.loads((q.setting(con, KEPT) or ('[]', 0))[0])
                ids = sorted({*kept, *(old['id'] for old in fresh)})
                q.set_setting(con, KEPT, json.dumps(ids), time.time())
                for agent, (_, text) in requeue_files(con, ids, items).items():
                    (directory / f'requeue-{q.safe(agent)}.sh').write_text(text, encoding='utf-8')
            for old in reversed(fresh):             # a job behind another before that one, whose end it would see
                signalled.add(old['id'])
                if is_wrapper(old['pid']):
                    os.kill(old['pid'], signal.SIGTERM)
        if not left or time.monotonic() > until:
            return left
        time.sleep(0.5)


def change(con: sqlite3.Connection, directory: Path) -> bool:
    """Makes the change; False when a job joined the old queue meanwhile."""
    copy = directory / COPY
    if not copy.exists():
        with sqlite3.connect(copy) as target:
            con.backup(target)
        print(f"copied the queue to {copy}")
    with q.transaction(con, q.LOCKED_SECONDS, print):
        if con.execute("SELECT 1 FROM jobs WHERE status = 'queued'").fetchone():
            return False
        q.setup(con)
        con.execute("UPDATE jobs SET gpu_peak_mb = json_extract(speed, '$.gpu_peak_mb') "
                    "WHERE speed IS NOT NULL AND gpu_peak_mb IS NULL AND status NOT IN ('queued', 'running')")
    print("changed queue.db: no wrapper of older code joins or starts a job from now on")
    settings = jobline.config_path(directory)
    if settings.is_file():
        settings.rename(settings.with_name(settings.name + '.lanes'))
    settings.write_text(jobline.DEFAULT_TEXT, encoding='utf-8')
    print(f"wrote {settings} (the old one is beside it, .lanes)")
    return True


def apply(con: sqlite3.Connection, directory: Path) -> int:
    items = plan_items(directory)
    while True:
        left = stop(con, directory, items)
        if left:
            print(f"nothing is changed yet: {len(left)} waiting wrappers did not stop. End them by hand, then run this "
                  f"again:" + ''.join(f"\n  {q.label(old)}, pid {old['pid']}" for old in left))
            return 1
        if change(con, directory):
            break
    ids = json.loads((q.setting(con, KEPT) or ('[]', 0))[0])
    print(f"stopped {len(ids)} waiting jobs of the old queue" + (', to queue anew:' if ids else ''))
    for agent, (count, _) in requeue_files(con, ids, items).items():
        print(f"  {agent}: {count} in {directory / f'requeue-{q.safe(agent)}.sh'}")
    return 0


def undo(con: sqlite3.Connection, directory: Path):
    """Gives the file back to the lanes' code."""
    live = [new for new in q.read_jobs(con, "status IN ('queued', 'running')") if new['priority'] is not None]
    if live:
        raise SystemExit(f"{len(live)} jobs of the new line are still there; stop them or let them end first: "
                         f"{', '.join(map(q.label, live))}")
    if 'lane' not in {row['name'] for row in con.execute('PRAGMA table_info(jobs)')}:
        raise SystemExit("the lanes' columns are gone (--finish): there is no way back")
    with q.transaction(con, q.LOCKED_SECONDS, print):
        for name in ('jobs_join', 'jobs_start'):
            con.execute(f'DROP TRIGGER {name}')
        con.execute('PRAGMA user_version = 0')
        con.execute('DELETE FROM settings WHERE key = ?', (KEPT,))
    settings = jobline.config_path(directory)
    settings.unlink(missing_ok=True)
    old = settings.with_name(settings.name + '.lanes')
    if old.is_file():
        old.rename(settings)
    print("the file is the lanes' again; now revert the merge on main (its triforce job refuses the file until then)")


def finish(con: sqlite3.Connection):
    """Drops what only the lanes' code read, once none of its jobs is left."""
    left = [*old_jobs(con, 'queued'), *old_jobs(con, 'running')]
    if left:
        raise SystemExit(f"{len(left)} jobs of the old queue are still there: {', '.join(map(q.label, left))}")
    with q.transaction(con, q.LOCKED_SECONDS, print):
        for table, keep in (('jobs', {'id', *q._COLUMNS}),  # pylint: disable=protected-access
                            ('history', {'job', 'kind', 'work', 'estimate', 'actual', 'status', 'finished_ts'})):
            for row in con.execute(f'PRAGMA table_info({table})').fetchall():
                if row['name'] not in keep:
                    con.execute(f"ALTER TABLE {table} DROP COLUMN {row['name']}")
                    print(f"dropped {table}.{row['name']}")
        con.execute("DELETE FROM settings WHERE key IN ('queues', 'load', 'requeue')")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    what = parser.add_mutually_exclusive_group()
    what.add_argument('--apply', action='store_true', help="make the change (default: only say what it would do)")
    what.add_argument('--finish', action='store_true', help="drop the lanes' columns once their last job has ended")
    what.add_argument('--undo', action='store_true', help="back to the lanes, before --finish")
    args = parser.parse_args(argv)
    directory = q.queue_dir()
    con = open_queue(directory)
    changed = q.version(con) == q.VERSION
    if (args.finish or args.undo) and not changed:
        raise SystemExit("the change is not made yet: --apply first")
    if args.finish:
        finish(con)
        return 0
    if args.undo:
        undo(con, directory)
        return 0
    if changed:
        print("the change is made already")
    elif args.apply:
        if apply(con, directory):
            return 1
    else:
        waiting = [old['id'] for old in old_jobs(con, 'queued')]
        print(f"{len(waiting)} jobs of the old queue wait" + (', to queue anew:' if waiting else ''))
        for _, text in requeue_files(con, waiting, plan_items(directory)).values():
            print(f"\n{text}")
    running = old_jobs(con, 'running')
    print(f"{len(running)} jobs of the old queue run, and run on to their end"
          + ''.join(f"\n  {q.label(old)} {q.tags(old, time.time())}" for old in running))
    return 0


if __name__ == '__main__':
    sys.exit(main())
