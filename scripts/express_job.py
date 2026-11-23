"""A command as one job of the machine's job line, in the express place, for a version whose own chain predates the
express place (the back-test: every past version's 250 test on its own code; ``scripts/full_runs.py runs250`` uses
it when the version's ``eval-chain`` has no ``--express``).

    .venv/bin/python scripts/express_job.py --name NAME --chain-steps N [--private-jobs DIR] -- COMMAND ...

Main's ``triforce/jobs.py`` (copied here as ``scripts/line_jobs.py``, so the entry is the one every checkout's line
reads) registers this process with ``express`` set (``$TRIFORCE_EXPRESS=1``) and its work (``chain_steps``), waits
for the express place, runs COMMAND at the job's priority and marks the entry with its end (``completed`` for exit 0
or 1, the chain's own codes; ``failed``, ``interrupted``).  COMMAND's own registry entry (versions 1.4.1.0 to 1.5.0.0
register their job without a line, as running) goes to ``--private-jobs DIR``, so it holds no place in the machine's
line beside this one.
"""
import argparse
import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location('line_jobs', Path(__file__).resolve().parent / 'line_jobs.py')
jobs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(jobs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('--name', required=True, help="the job's name in the line")
    parser.add_argument('--chain-steps', type=int, required=True, help="its work: runs x route steps played")
    parser.add_argument('--private-jobs', default=None, help="COMMAND's own job registry (kept out of the line)")
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('no COMMAND after --')
    jobs.lower_priority()
    os.environ[jobs.EXPRESS_ENV] = '1'
    job = jobs.register(None, None, args.name, 'chain', amounts=jobs.work(chain_steps=args.chain_steps))

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    status, child = 'failed', None
    try:
        if job is not None:
            job.wait_turn()
        env = {key: value for key, value in os.environ.items() if key != jobs.EXPRESS_ENV}
        if args.private_jobs:
            Path(args.private_jobs).mkdir(parents=True, exist_ok=True)
            env[jobs.JOBS_DIR_ENV] = str(Path(args.private_jobs).resolve())
        child = subprocess.Popen(command, env=env)
        code = child.wait()
        status = 'completed' if code in (0, 1) else 'failed'
        return code
    except KeyboardInterrupt:
        status = 'interrupted'
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        return 130
    finally:
        if job is not None:
            job.finish(status)


if __name__ == '__main__':
    sys.exit(main())
