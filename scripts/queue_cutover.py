"""The change from the lanes to the one line with a priority, done once by the lead (docs/job-queue.md "The cutover"):

    .venv/bin/python scripts/queue_cutover.py            # what would be done, and every agent's waiting jobs
    .venv/bin/python scripts/queue_cutover.py --apply    # does it
    .venv/bin/python scripts/queue_cutover.py --finish   # once the last old job has ended: drops the lanes' columns

``--apply``: a copy of ``queue.db`` beside it; then, in one transaction, the new columns, the guards that keep any
wrapper of older code from joining or starting a job (``jobqueue.GUARDS``) and the graphics memory of the past
trainings; the new ``queues.yaml`` (the old one kept as ``queues.yaml.lanes``); the list of the waiting jobs, as
commands to queue them anew, one file an agent; and a SIGTERM to the wrapper of each of them, which ends it
``interrupted`` as any stop does.  A job that runs is not touched: its old wrapper records its end in the same file.
The ids go on and the history stays where it is.  Run it again at any time: what is done is left alone."""

import argparse
import os
import shlex
import signal
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triforce import job, jobline  # noqa: E402  pylint: disable=wrong-import-position
from triforce import jobqueue as q  # noqa: E402  pylint: disable=wrong-import-position

COPY = 'queue-lanes.db'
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


def requeue(agent: str, jobs: list[dict], items: dict) -> str:
    """``agent``'s waiting jobs as a shell script that queues them anew, in the order they were queued, each behind the
    new id of the job it was behind."""
    lines = ['#!/bin/bash',
             f"# {agent}'s waiting jobs of the old queue ({len(jobs)}), to queue anew. Read it first: drop what is no",
             '# longer needed, give each its number (1: short and holding somebody up, at most 30 minutes; 2: normal;',
             "# 3: when there is room), and keep --after only where a job needs the other's result.",
             'set -e', f'T={shlex.quote(str(job.main_cli() or "triforce"))}', '']
    waiting = {old['id'] for old in jobs}
    for old in jobs:
        notes = [f"#{old['id']}, {q.duration(old['estimate'])}"]
        if old.get('express'):
            notes.append('was --express')
        if old['kind'] == q.TRAINING_KIND:
            notes.append('a training: --vram 7G, or measure it, unless its setup is on record')
        others = [other for other in old.get('after') or [] if other not in waiting]
        if others:
            notes.append(f"behind {', '.join(f'#{other}' for other in others)}")
        lines.append(f"# {'; '.join(notes)}")
        argv = ['job', old['verb'], '--detach', '--agent', old['agent'], '--task', old['task']]
        if old['verb'] == 'run':
            argv += ['--subtask', old['subtask'] or 'x', '--desc', old['description'], '--priority', '2']
            if old.get('timeout'):
                argv += ['--timeout', f"{old['timeout']:.0f}s"]
            if old['id'] in items:
                argv += ['--item', str(items[old['id']]), '--answers', str(old['id'])]
        text = f'$T {shlex.join(argv)}'
        if old.get('after'):
            named = ','.join(f'$J{other}' if other in waiting else str(other) for other in old['after'])
            text += f" --after {named}{' --after-ok' if old.get('after_ok') else ''}"
        if old['verb'] == 'run':
            text += f" -- {shlex.join(old['command'])}"
        else:
            lines.append(f"# its command was: {shlex.join(old['command'])}")
        lines.append(f"J{old['id']}=$(cd {shlex.quote(old['cwd'])} && {text})")
    return '\n'.join(lines) + '\n'


def is_wrapper(pid: int) -> bool:
    """Whether ``pid`` is a ``triforce job`` (a pid of an old row may be somebody else's by now)."""
    try:
        words = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')
    except OSError:
        return False
    return 'triforce.job' in words or ('job' in words and any(Path(word).name == 'triforce' for word in words))


def stop(directory: Path, jobs: list[dict]) -> list[dict]:
    """Stops the wrappers of the waiting ``jobs`` as ``kill`` does; returns the jobs whose wrapper is still there after
    a minute, or could not be told by its pid."""
    def there(old: dict) -> bool:
        return not q.lock_free(q.lock_path(directory, f"job-{old['id']}"))
    left = [old for old in jobs if there(old)]
    for old in left:
        if is_wrapper(old['pid']):
            os.kill(old['pid'], signal.SIGTERM)
    until = time.monotonic() + WAIT_SECONDS
    while left and time.monotonic() < until:
        time.sleep(0.5)
        left = [old for old in left if there(old)]
    return left


def change(con: sqlite3.Connection, directory: Path):
    copy = directory / COPY
    if not copy.exists():
        with sqlite3.connect(copy) as target:
            con.backup(target)
        print(f"copied the queue to {copy}")
    with q.transaction(con, q.LOCKED_SECONDS, print):
        q.setup(con)
        con.execute("UPDATE jobs SET gpu_peak_mb = json_extract(speed, '$.gpu_peak_mb') "
                    "WHERE speed IS NOT NULL AND gpu_peak_mb IS NULL AND status NOT IN ('queued', 'running')")
    print("changed queue.db: no wrapper of older code joins or starts a job from now on")
    settings = jobline.config_path(directory)
    if settings.is_file():
        settings.rename(settings.with_name(settings.name + '.lanes'))
    settings.write_text(jobline.DEFAULT_TEXT, encoding='utf-8')
    print(f"wrote {settings} (the old one is beside it, .lanes)")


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
        con.execute("DELETE FROM settings WHERE key IN ('queues', 'load')")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    what = parser.add_mutually_exclusive_group()
    what.add_argument('--apply', action='store_true', help="make the change (default: only say what it would do)")
    what.add_argument('--finish', action='store_true', help="drop the lanes' columns once their last job has ended")
    args = parser.parse_args(argv)
    directory = q.queue_dir()
    con = open_queue(directory)
    if args.finish:
        if q.version(con) != q.VERSION:
            raise SystemExit("the change is not made yet: --apply first")
        finish(con)
        return 0
    if args.apply and q.version(con) != q.VERSION:
        change(con, directory)
    waiting, running = old_jobs(con, 'queued'), old_jobs(con, 'running')
    items = plan_items(directory)
    by_agent: dict[str, list] = {}
    for old in waiting:
        by_agent.setdefault(old['agent'], []).append(old)
    print(f"{len(waiting)} jobs of the old queue wait" + (', to queue anew:' if waiting else ''))
    for agent, jobs in sorted(by_agent.items()):
        text = requeue(agent, jobs, items)
        if args.apply:
            path = directory / f'requeue-{q.safe(agent)}.sh'
            path.write_text(text, encoding='utf-8')
            print(f"  {agent}: {len(jobs)} in {path}")
        else:
            print(f"\n{text}")
    print(f"{len(running)} jobs of the old queue run, and run on to their end"
          + ''.join(f"\n  {q.label(old)} {q.tags(old, time.time())}" for old in running))
    if args.apply:
        left = stop(directory, waiting)
        for old in left:
            print(f"  still there: {q.label(old)}, pid {old['pid']} (it can't start its job; end it by hand)")
        print("the waiting wrappers are stopped" if not left else f"{len(left)} waiting wrappers did not stop")
        return 1 if left else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
