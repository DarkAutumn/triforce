"""What a job's wrapper does around its command: a systemd unit of its own with the priority's share of the machine
(``enter``), and the graphics memory it takes, measured and on record (``CardWatch``).  docs/job-queue.md."""

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from . import gpu
from . import jobload
from . import jobqueue as q
from .jobs import JOB_ID_ENV

ASK_SECONDS = 10.0
PROC, CGROUPS = Path('/proc'), Path('/sys/fs/cgroup')


def own_unit() -> Optional[str]:
    """The unit this process is in (its cgroup's last name)."""
    try:
        text = (PROC / 'self' / 'cgroup').read_text(encoding='utf-8')
    except OSError:
        return None
    found = re.search(r'^0::.*/([^/\n]+)$', text, flags=re.M)
    return found.group(1) if found else None


def _systemd(command: list[str]) -> Optional[str]:
    """Why ``command`` failed, None when it didn't."""
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=ASK_SECONDS, check=False,
                             stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)
    return None if out.returncode == 0 else out.stderr.strip() or f'exit {out.returncode}'


def enter(name: str, share: int, kind: str = 'tfjob') -> Optional[str]:
    """Gives this process, and so whatever it starts, ``share`` of the processor and the disk (systemd's CPUWeight
    and IOWeight; any program has 100): the kernel divides the machine between units, and niceness counts only inside
    one.  The main process of a unit (a detached job) sets its own unit's; any other moves itself into a new scope,
    ``<kind>-<name>-<pid>``.  Returns why it could not (no systemd user session: it runs all the same), None when it
    did."""
    if os.environ.get('SYSTEMD_EXEC_PID') == str(os.getpid()):
        return _systemd(['systemctl', '--user', 'set-property', '--runtime', own_unit() or '', f'CPUWeight={share}',
                         f'IOWeight={share}'])
    unit = f"{kind}-{re.sub(r'[^A-Za-z0-9_.]+', '-', name)[:80]}-{os.getpid()}.scope"
    failed = _systemd(['busctl', '--user', 'call', 'org.freedesktop.systemd1', '/org/freedesktop/systemd1',
                       'org.freedesktop.systemd1.Manager', 'StartTransientUnit', 'ssa(sv)a(sa(sv))', unit, 'fail', '4',
                       'PIDs', 'au', '1', str(os.getpid()), 'CPUWeight', 't', str(share), 'IOWeight', 't', str(share),
                       'Description', 's', f'triforce {name}', '0'])
    until = time.monotonic() + ASK_SECONDS
    while failed is None and own_unit() != unit:        # systemd moves the process after it has answered
        if time.monotonic() > until:
            return f'{unit} did not start'
        time.sleep(0.01)
    return failed


PLAYER_SHARE = 1000


def stand_out(name: str):
    """Puts a window of the owner's (the players, the training GUI) above everything else that wants the processor, at
    its start: beside jobs of the same share a player's frames came late (docs/job-queue.md "Shares").  Without systemd
    it runs as any program does; inside a job (a benchmark) it keeps the job's."""
    if os.environ.get(JOB_ID_ENV) is None:
        enter(name, PLAYER_SHARE, 'triforce')


# Flags (``jobs.flag``'s shape).
UNDECLARED = 'card-undeclared'
OVER = 'card-over'
# Less than any CUDA context; and one a little larger than ``gpu.CONTEXT_MB`` is no fault of the job's.
SLACK_MB = 128.0


class CardWatch:
    """Measures the graphics memory the job's processes hold (``nvidia-smi``, by its unit's processes): into the row's
    ``gpu_mb`` and ``gpu_peak_mb``, often at first and then every ``seconds``; a red flag, once, for a job that uses the
    card and never said so, or takes more than it asked for."""

    def __init__(self, job_id: int, vram: Optional[float], in_unit: bool, say: Callable[[str], None],
                 directory: Optional[Path] = None, seconds: float = 30.0):
        self.job_id, self.vram, self.say, self.directory, self.seconds = job_id, vram, say, directory, seconds
        self.source = (jobload.source_of(os.getpid(), PROC, CGROUPS) if in_unit
                       else jobload.Source(PROC, root=os.getpid()))
        self.peak: Optional[float] = None
        self.flagged = False

    def look(self) -> Optional[float]:
        card = gpu.read_card()
        if card.free is None or self.source is None:
            return None
        held = card.held(self.source.pids())
        self.peak = max(held, self.peak or 0.0)
        con = q.connect(self.directory)
        try:
            with q.transaction(con, self.seconds):
                q.update(con, self.job_id, gpu_mb=held, gpu_peak_mb=self.peak)
                flag = self._flag(held)
                if flag is not None:
                    (job,) = q.read_jobs(con, 'id = ?', (self.job_id,))
                    q.update(con, self.job_id, flags=[*(job.get('flags') or []), flag])
        finally:
            con.close()
        if flag is not None:
            self.flagged = True
            self.say(f"RED FLAG {flag['code']}: {flag['text']}")
        return held

    def _flag(self, held: float) -> Optional[dict]:
        if self.flagged:
            return None
        if held > SLACK_MB and not self.vram:
            return {'level': 'red', 'code': UNDECLARED,
                    'text': f"it uses {gpu.gigabytes(held)} of graphics memory and asked for none: queue it with "
                            f"--vram"}
        if self.vram and held > self.vram + SLACK_MB:
            return {'level': 'red', 'code': OVER, 'text': f"it asked for {gpu.gigabytes(self.vram)} of graphics memory "
                                                          f"and holds {gpu.gigabytes(held)}"}
        return None

    def run(self, stop: threading.Event):
        """Looks until ``stop`` is set; a look that fails is skipped (the job goes on)."""
        began, pause = time.monotonic(), min(5.0, self.seconds)
        while not stop.wait(pause):
            try:
                self.look()
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            if time.monotonic() - began > 60.0:
                pause = self.seconds
